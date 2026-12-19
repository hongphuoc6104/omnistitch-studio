"""Track A Loss Suite: Unbalanced Sinkhorn OT-CFM, Shortcut Self-Consistency, and L_mvo.

All optical density, optimal transport, homography warping, and loss computations execute
strictly in `float32` (`torch.amp.autocast(..., enabled=False)`):
1. `warp_perspective_3x3_torch`: Differentiable exact `3x3` homogeneous projective warper
   (`AGENTS.md` Invariant #1 — never truncated to `2x3`), pixel-aligned with `cv2.warpPerspective`.
2. `UnbalancedSinkhornOTCoupler`: Log-domain Unbalanced Sinkhorn OT (`eps=0.04, tau=0.30`)
   with a 128-sample detached target queue that relaxes mass conservation so blood clots, thick
   folds, and artifacts receive down-weighted transport mass rather than fake purple nuclei.
3. `compute_shortcut_self_consistency_loss`: Frans et al. (ICLR 2025) Shortcut self-consistency
   `v(x_t, t, 2d, z) == 0.5 * (v(x_t, t, d, z) + v(x_{t+d}, t+d, d, z))` on a shared latent `z`
   to eliminate 1-2 NFE conditional-expectation mode blur.
4. `compute_multiview_overlap_loss` (`L_mvo`): Physical overlap equivariance & posterior
   contraction across CTUMP's 3,376 multi-view overlap pairs `(view_A_vignetted, view_B_center)`
   warped via `3x3` homography — enforcing consistent mean OD where structure is recoverable while
   calibrating posterior epistemic variance against empirical cross-view discrepancy.
5. `compute_glass_and_stray_light_loss`: Clean-glass `CTUMP_SLIDE_I0` zero-OD lock + physical
   dark-fold stray-light OD ceiling `[1.860, 1.667, 1.860]` (`gamma_sl = [0.014, 0.022, 0.014]`).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (
    CTUMP_SLIDE_I0,
    STRAY_LIGHT_OD_CEILING,
    normalize_mag,
)

__all__ = [
    "warp_perspective_3x3_torch",
    "extract_od_structure_descriptor",
    "build_ot_aligned_od_target",
    "UnbalancedSinkhornOTCoupler",
    "MultiScaleConvolutionalSWDLoss",
    "compute_shortcut_self_consistency_loss",
    "compute_multiview_overlap_loss",
    "compute_glass_and_stray_light_loss",
    "TrackABridgeLossSuite",
]


@contextmanager
def _fp32_autocast_off(*tensors: Optional[torch.Tensor]) -> Iterator[None]:
    dev_type = "cpu"
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type in ("cuda", "cpu"):
            dev_type = t.device.type
            break
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        yield


def _ensure_rgb_01(t: torch.Tensor) -> torch.Tensor:
    xf = t.float()
    if xf.ndim == 3:
        xf = xf.unsqueeze(0)
    if float(xf.detach().min().item()) < -0.05:
        xf = xf * 0.5 + 0.5
    return xf[:, :3].clamp(0.0, 1.0)


def warp_perspective_3x3_torch(
    src: torch.Tensor,
    H_src_to_dst: torch.Tensor,
    out_hw: Optional[Tuple[int, int]] = None,
    mode: str = "bilinear",
    border_margin_px: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable FP32 exact `3x3` homogeneous projective warp (`AGENTS.md` Invariant #1).

    Matches `cv2.warpPerspective(src, H_src_to_dst, (W_dst, H_dst))` pixel-center convention:
    for each destination pixel `(x_d, y_d)`, samples source pixel `(x_s, y_s)` where
    `[x_s, y_s, 1]^T ~ H_src_to_dst^{-1} [x_d, y_d, 1]^T`.

    Args:
        src: `(B, C, H_s, W_s)` tensor (or `(C, H_s, W_s)`).
        H_src_to_dst: `(B, 3, 3)` or `(3, 3)` full `3x3` projective homography matrix.
        out_hw: Optional `(H_d, W_d)`; defaults to `(H_s, W_s)`.
        mode: Interpolation mode for `F.grid_sample` (`'bilinear'` or `'nearest'`).
        border_margin_px: Optional interior pixel margin excluded from `valid_mask`.

    Returns:
        `(warped, valid_mask)` where `warped` is `(B, C, H_d, W_d)` and `valid_mask` is
        `(B, 1, H_d, W_d)` FP32 in `{0.0, 1.0}`.
    """
    was_3d = src.ndim == 3
    x = src.unsqueeze(0) if was_3d else src
    bsz, _, hs, ws = x.shape
    hd, wd = (hs, ws) if out_hw is None else (int(out_hw[0]), int(out_hw[1]))

    with _fp32_autocast_off(x, H_src_to_dst):
        xf = x.float()
        H = H_src_to_dst.to(device=xf.device, dtype=torch.float32)
        if H.ndim == 2:
            if H.shape != (3, 3):
                raise ValueError(f"H_src_to_dst must be strictly 3x3 (AGENTS.md Inv. 1), got {tuple(H.shape)}")
            H = H.unsqueeze(0).expand(bsz, 3, 3)
        elif H.ndim == 3:
            if H.shape[-2:] != (3, 3):
                raise ValueError(f"H_src_to_dst must have trailing shape (3, 3), got {tuple(H.shape)}")
            if H.shape[0] == 1 and bsz > 1:
                H = H.expand(bsz, 3, 3)
        else:
            raise ValueError(f"Expected 2D or 3D 3x3 homography, got ndim={H.ndim}")

        H_inv = torch.linalg.inv(H)  # (B, 3, 3)

        ys = torch.arange(hd, device=xf.device, dtype=torch.float32)
        xs = torch.arange(wd, device=xf.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ones = torch.ones_like(grid_x)
        # Homogeneous destination coordinates (1, 3, H_d * W_d)
        dst_h = torch.stack([grid_x, grid_y, ones], dim=0).reshape(1, 3, hd * wd).expand(bsz, 3, hd * wd)

        src_h = torch.bmm(H_inv, dst_h)  # (B, 3, H_d * W_d)
        denom = src_h[:, 2:3, :]
        valid_w = denom.abs() > 1e-6
        safe_denom = torch.where(valid_w, denom, torch.ones_like(denom))
        src_x = (src_h[:, 0:1, :] / safe_denom).view(bsz, hd, wd)
        src_y = (src_h[:, 1:2, :] / safe_denom).view(bsz, hd, wd)

        margin = float(max(0.0, border_margin_px))
        valid_mask = (
            valid_w.view(bsz, 1, hd, wd)
            & (src_x.unsqueeze(1) >= margin)
            & (src_x.unsqueeze(1) <= float(ws - 1) - margin)
            & (src_y.unsqueeze(1) >= margin)
            & (src_y.unsqueeze(1) <= float(hs - 1) - margin)
        ).float()

        norm_x = (2.0 * src_x / float(max(1, ws - 1))) - 1.0 if ws > 1 else torch.zeros_like(src_x)
        norm_y = (2.0 * src_y / float(max(1, hs - 1))) - 1.0 if hs > 1 else torch.zeros_like(src_y)
        sample_grid = torch.stack([norm_x, norm_y], dim=-1)  # (B, H_d, W_d, 2)

        warped = F.grid_sample(
            xf,
            sample_grid,
            mode=mode,
            padding_mode="zeros",
            align_corners=True,
        )
        warped = warped * valid_mask

    if was_3d:
        return warped.squeeze(0), valid_mask.squeeze(0)
    return warped, valid_mask


def extract_od_structure_descriptor(
    conc_2ch: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
    m_lumen: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract compact FP32 OD/structure descriptor `(B, D)` for standalone Unbalanced OT coupling.

    Captures tissue OD mean/std/quantiles, H-to-E chromophore balance, dark-fold excess tail,
    and coarse spatial gradient energy so OT coupling runs self-contained with zero downloads.
    """
    with _fp32_autocast_off(conc_2ch, m_tissue, m_lumen):
        c = conc_2ch.float()
        bsz = c.shape[0]
        ch = c[:, 0:1]
        ce = c[:, 1:2]
        ctot = ch + ce

        if m_tissue is None:
            mt = (ctot > 0.05).float()
        else:
            mt = m_tissue.detach().float().clamp(0.0, 1.0)
            if mt.ndim == 3:
                mt = mt.unsqueeze(1)
        mt_sum = mt.sum(dim=(2, 3)).clamp(min=1.0)  # (B, 1)

        ch_mean = (ch * mt).sum(dim=(2, 3)) / mt_sum
        ce_mean = (ce * mt).sum(dim=(2, 3)) / mt_sum
        ch_var = (((ch - ch_mean.view(bsz, 1, 1, 1)).pow(2)) * mt).sum(dim=(2, 3)) / mt_sum
        ce_var = (((ce - ce_mean.view(bsz, 1, 1, 1)).pow(2)) * mt).sum(dim=(2, 3)) / mt_sum
        ch_std = torch.sqrt(ch_var.clamp(min=0.0) + 1e-6)
        ce_std = torch.sqrt(ce_var.clamp(min=0.0) + 1e-6)

        h_frac = (torch.sigmoid((ch - ce) * 6.0) * mt).sum(dim=(2, 3)) / mt_sum
        dark_frac = ((ctot > 1.85).float() * mt).sum(dim=(2, 3)) / mt_sum
        tis_frac = mt.mean(dim=(2, 3))
        lum_frac = (
            m_lumen.detach().float().clamp(0.0, 1.0).mean(dim=(2, 3))
            if m_lumen is not None
            else torch.zeros_like(tis_frac)
        )

        # Coarse 4x4 spatial OD density layout (flattened 16-d) + local Sobel energy
        coarse = F.adaptive_avg_pool2d(ctot, output_size=(4, 4)).flatten(1)  # (B, 16)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=c.device).view(1, 1, 3, 3)
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=c.device).view(1, 1, 3, 3)
        cp = F.pad(ctot, (1, 1, 1, 1), mode="replicate")
        grad_e = torch.sqrt(F.conv2d(cp, sx).pow(2) + F.conv2d(cp, sy).pow(2) + 1e-8)
        grad_mean = (grad_e * mt).sum(dim=(2, 3)) / mt_sum

        desc = torch.cat(
            [
                ch_mean,
                ce_mean,
                ch_std,
                ce_std,
                h_frac,
                dark_frac,
                tis_frac,
                lum_frac,
                grad_mean,
                coarse,
            ],
            dim=1,
        )
        return desc


@torch.no_grad()
def build_ot_aligned_od_target(
    cond: Dict[str, torch.Tensor],
    c1_coupled: torch.Tensor,
) -> torch.Tensor:
    """Build spatially-aligned 1D-OT joint `(C_H, C_E)` bridge endpoint `(B, 2, H, W)` in FP32.

    Prevents unpaired pixel-wise velocity regression collapse (flat purple blur from subtracting
    unaligned `c1(B)` and `c0(A)` at unrelated coordinates) while preserving exact joint
    `(C_H, C_E)` chromophore pairs of the Unbalanced-Sinkhorn-coupled real H&E patch `y_pi` and
    strict `tau_gate` zero-OD lock on clean glass & open crypt lumens.
    """
    with _fp32_autocast_off(c1_coupled, cond["c0_dry"], cond["tau_gate"]):
        c1_f = c1_coupled.detach().float()
        c0_f = cond["c0_dry"].detach().float()
        tau = cond["tau_gate"].detach().float().clamp(0.0, 1.0)
        s_gland = cond["s_gland"].detach().float()
        dog_band = cond["dog_band"].detach().float()
        bsz, _, h, w = c0_f.shape
        dev = c0_f.device

        # Smooth, dry-grit-free physical nuclear-density cue (sigma >= 1.8, zero 1:1 grit):
        # dark dense nuclei/chromatin peak positively in c0_h, DoG bands, and local optical density.
        score_x_all = (
            1.60 * c0_f[:, 0]
            + 0.55 * dog_band[:, 0]
            + 0.35 * dog_band[:, 1]
            + 0.25 * s_gland[:, 0]
        )

        # Fallback batch-wide real H&E tissue pool in case an individual coupled crop is mostly glass
        batch_tis_y = (c1_f[:, 0] + c1_f[:, 1]) > 0.08
        if int(batch_tis_y.sum().item()) >= 32:
            b_ch = c1_f[:, 0][batch_tis_y]
            b_ce = c1_f[:, 1][batch_tis_y]
        else:
            b_ch = c1_f[:, 0].reshape(-1)
            b_ce = c1_f[:, 1].reshape(-1)

        out = torch.zeros((bsz, 2, h, w), device=dev, dtype=torch.float32)
        for b in range(bsz):
            tau_b = tau[b, 0]
            tis_x = tau_b > 0.35
            n_x = int(tis_x.sum().item())
            if n_x < 16:
                continue

            ch_yb = c1_f[b, 0]
            ce_yb = c1_f[b, 1]
            tis_y = (ch_yb + ce_yb) > 0.08
            if int(tis_y.sum().item()) >= 32:
                vy_h = ch_yb[tis_y]
                vy_e = ce_yb[tis_y]
            else:
                vy_h = b_ch
                vy_e = b_ce

            n_y = int(vy_h.numel())
            if n_y < 8:
                out[b] = c0_f[b] * tau_b.unsqueeze(0)
                continue

            # Sort real H&E tissue pixels jointly along the physical stroma->nucleus optical density
            # axis (vy_h + 0.45 * vy_e): translucent pale rose-pink stroma (C_H~0.07, C_E~0.17) sits
            # at low quantiles and deep dark plum nuclei (C_H~0.45, C_E~0.80) sit at high quantiles.
            s_y = vy_h + 0.45 * vy_e
            ord_y = torch.argsort(s_y)
            if n_y > 4096:
                st = max(1, n_y // 4096)
                ord_y = ord_y[::st]
            ch_sorted = vy_h[ord_y]
            ce_sorted = vy_e[ord_y]
            n_sub = int(ch_sorted.numel())

            sx_vals = score_x_all[b][tis_x]
            ord_x = torch.argsort(sx_vals)
            idx_y = torch.linspace(0.0, float(n_sub - 1), steps=n_x, device=dev).long().clamp(0, n_sub - 1)

            mapped_h = torch.empty_like(sx_vals)
            mapped_e = torch.empty_like(sx_vals)
            mapped_h[ord_x] = ch_sorted[idx_y]
            mapped_e[ord_x] = ce_sorted[idx_y]

            out_h = torch.zeros((h, w), device=dev, dtype=torch.float32)
            out_e = torch.zeros((h, w), device=dev, dtype=torch.float32)
            out_h[tis_x] = mapped_h
            out_e[tis_x] = mapped_e
            out[b, 0] = out_h * tau_b
            out[b, 1] = out_e * tau_b

        return out


class UnbalancedSinkhornOTCoupler(nn.Module):
    """Log-domain Unbalanced Sinkhorn OT coupler (`eps=0.04, tau=0.30`) in OD/feature space.

    Relaxes mass conservation (`tau_ot=0.30`) so high-cost outlier patches (packed blood clots,
    thick tissue folds, debris artifacts) automatically receive down-weighted Sinkhorn marginal
    transport mass rather than being forced into fake purple Hematoxylin nuclei.
    """

    def __init__(
        self,
        eps: float = 0.04,
        tau_ot: float = 0.30,
        queue_size: int = 128,
        n_iters: int = 25,
    ) -> None:
        super().__init__()
        self.eps = float(max(1e-3, eps))
        self.tau_ot = float(max(1e-3, tau_ot))
        self.queue_size = max(0, int(queue_size))
        self.n_iters = max(5, int(n_iters))

        self._q_feat: Optional[torch.Tensor] = None
        self._q_tis: Optional[torch.Tensor] = None
        self._q_lum: Optional[torch.Tensor] = None
        self._q_count: int = 0
        self._q_ptr: int = 0

    def _init_or_check_queue(self, feat_dim: int, device: torch.device) -> None:
        if self.queue_size <= 0:
            return
        if self._q_feat is None or self._q_feat.shape[1] != feat_dim or self._q_feat.device != device:
            self._q_feat = torch.zeros((self.queue_size, feat_dim), device=device, dtype=torch.float32)
            self._q_tis = torch.zeros((self.queue_size,), device=device, dtype=torch.float32)
            self._q_lum = torch.zeros((self.queue_size,), device=device, dtype=torch.float32)
            self._q_count = 0
            self._q_ptr = 0

    @torch.no_grad()
    def _push_queue(self, y_feat: torch.Tensor, rho_tis_y: torch.Tensor, rho_lum_y: torch.Tensor) -> None:
        if self.queue_size <= 0:
            return
        self._init_or_check_queue(y_feat.shape[1], y_feat.device)
        assert self._q_feat is not None and self._q_tis is not None and self._q_lum is not None
        yf = F.normalize(y_feat.detach().float(), p=2, dim=1)
        rt = rho_tis_y.detach().float().reshape(-1)
        rl = rho_lum_y.detach().float().reshape(-1)
        m = yf.shape[0]
        for idx in range(m):
            pos = (self._q_ptr + idx) % self.queue_size
            self._q_feat[pos].copy_(yf[idx])
            self._q_tis[pos] = rt[idx]
            self._q_lum[pos] = rl[idx]
        self._q_ptr = (self._q_ptr + m) % self.queue_size
        self._q_count = min(self.queue_size, self._q_count + m)

    @torch.no_grad()
    def couple_with_weights(
        self,
        x_feat: torch.Tensor,
        y_feat: torch.Tensor,
        rho_tis_x: Optional[torch.Tensor] = None,
        rho_tis_y: Optional[torch.Tensor] = None,
        rho_lum_x: Optional[torch.Tensor] = None,
        rho_lum_y: Optional[torch.Tensor] = None,
        update_queue: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve log-domain Unbalanced Sinkhorn OT returning `(pi_idx, ot_weights, row_mass)`.

        - `pi_idx`: `(B,)` long indices into the live target batch `[0, M_live - 1]`.
        - `ot_weights`: `(B,)` FP32 transport confidence weights in `[0.05, 1.5]` (outliers drop!).
        - `row_mass`: `(B,)` raw unnormalized Sinkhorn source marginal mass per sample.
        """
        with _fp32_autocast_off(x_feat, y_feat):
            xf = F.normalize(x_feat.detach().float().reshape(x_feat.shape[0], -1), p=2, dim=1)
            yf = F.normalize(y_feat.detach().float().reshape(y_feat.shape[0], -1), p=2, dim=1)
            bsz, d_feat = xf.shape
            m_live = yf.shape[0]
            dev = xf.device

            if m_live <= 1:
                zeros_idx = torch.zeros((bsz,), device=dev, dtype=torch.long)
                ones = torch.ones((bsz,), device=dev, dtype=torch.float32)
                return zeros_idx, ones, ones

            rtx = (
                rho_tis_x.detach().float().reshape(bsz, 1).to(dev)
                if rho_tis_x is not None
                else torch.full((bsz, 1), 0.5, device=dev, dtype=torch.float32)
            )
            rlx = (
                rho_lum_x.detach().float().reshape(bsz, 1).to(dev)
                if rho_lum_x is not None
                else torch.zeros((bsz, 1), device=dev, dtype=torch.float32)
            )
            rty_live = (
                rho_tis_y.detach().float().reshape(1, m_live).to(dev)
                if rho_tis_y is not None
                else torch.full((1, m_live), 0.5, device=dev, dtype=torch.float32)
            )
            rly_live = (
                rho_lum_y.detach().float().reshape(1, m_live).to(dev)
                if rho_lum_y is not None
                else torch.zeros((1, m_live), device=dev, dtype=torch.float32)
            )

            self._init_or_check_queue(d_feat, dev)
            if self.queue_size > 0 and self._q_count > 0 and self._q_feat is not None:
                assert self._q_tis is not None and self._q_lum is not None
                q_n = self._q_count
                y_all = torch.cat([yf, self._q_feat[:q_n]], dim=0)
                rty_all = torch.cat([rty_live, self._q_tis[:q_n].view(1, q_n)], dim=1)
                rly_all = torch.cat([rly_live, self._q_lum[:q_n].view(1, q_n)], dim=1)
            else:
                y_all = yf
                rty_all = rty_live
                rly_all = rly_live

            m_tot = y_all.shape[0]
            cos_cost = (1.0 - torch.mm(xf, y_all.t())).clamp(0.0, 2.0)
            tis_cost = 0.5 * (rtx - rty_all).abs()
            lum_cost = 0.5 * (rlx - rly_all).abs()
            cost = cos_cost + tis_cost + lum_cost

            # Exact log-domain Unbalanced Sinkhorn dual iterations (Chizat et al. 2018; eps=0.04, tau_ot=0.30).
            # Dimensionless log-potentials u_tilde = f/eps, v_tilde = g/eps satisfy a strict Banach contraction
            # with factor kappa = tau / (tau + eps) < 1, unconditionally finite and exponentially down-weighting
            # high-cost outliers as row_mass_i ~ exp(-cost_i / (tau + eps)).
            kappa = self.tau_ot / (self.tau_ot + self.eps)
            log_a = -math.log(float(max(1, bsz)))
            log_b = -math.log(float(max(1, m_tot)))
            c_scaled = cost / self.eps
            u = torch.zeros((bsz, 1), device=dev, dtype=torch.float32)
            v = torch.zeros((1, m_tot), device=dev, dtype=torch.float32)

            for _ in range(self.n_iters):
                u = kappa * (log_a - torch.logsumexp(v - c_scaled, dim=1, keepdim=True))
                v = kappa * (log_b - torch.logsumexp(u - c_scaled, dim=0, keepdim=True))

            log_plan_all = u + v - c_scaled
            log_plan_live = log_plan_all[:, :m_live]

            # Diversity-preserving live-batch assignment prevents 1-target collapse
            max_cap = max(1, math.ceil(float(bsz) / float(m_live)))
            counts = [0] * m_live
            pi_list = [0] * bsz
            row_max = log_plan_live.max(dim=1).values
            row_order = torch.argsort(row_max, descending=True).tolist()
            for r in row_order:
                sorted_cols = torch.argsort(log_plan_live[r], descending=True).tolist()
                chosen = sorted_cols[0]
                for c_idx in sorted_cols:
                    if counts[c_idx] < max_cap:
                        chosen = c_idx
                        break
                pi_list[r] = chosen
                counts[chosen] += 1

            pi_idx = torch.tensor(pi_list, device=dev, dtype=torch.long)

            # Unbalanced source marginal mass drops sharply for high-cost outliers (clots/folds)
            log_row_mass = torch.logsumexp(log_plan_all, dim=1)  # (B,)
            row_mass = torch.exp((log_row_mass - log_a).clamp(min=-12.0, max=4.0))
            ref_mass = torch.quantile(row_mass, 0.75).clamp(min=1e-6)
            ot_weights = (row_mass / ref_mass).clamp(0.05, 1.50)

            if update_queue:
                self._push_queue(yf, rty_live.squeeze(0), rly_live.squeeze(0))
            return pi_idx, ot_weights, row_mass


def _make_2d_dct_projection_bank(
    num_projections: int,
    in_channels: int,
    patch_size: int,
    seed: int,
) -> torch.Tensor:
    p = int(patch_size)
    n = torch.arange(p, dtype=torch.float32)
    k = torch.arange(p, dtype=torch.float32).unsqueeze(1)
    dct_1d = torch.cos(math.pi * (n + 0.5) * k / float(p))
    dct_1d[0] *= math.sqrt(1.0 / float(p))
    dct_1d[1:] *= math.sqrt(2.0 / float(p))

    basis_2d: List[torch.Tensor] = []
    for u in range(p):
        for v in range(p):
            basis_2d.append(dct_1d[u][:, None] * dct_1d[v][None, :])
    dct_bank = torch.stack(basis_2d, dim=0)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    mix = torch.randn((num_projections, in_channels, p * p), generator=gen, dtype=torch.float32)
    kernels = torch.einsum("kcb,bhw->kchw", mix, dct_bank)
    norms = kernels.flatten(1).norm(p=2, dim=1).clamp(min=1e-8).view(-1, 1, 1, 1)
    return kernels / norms


class MultiScaleConvolutionalSWDLoss(nn.Module):
    """Multi-scale (`4x4, 8x8, 16x16`) 2D DCT-patch Sliced Wasserstein Distance on `(C_H, C_E)`."""

    def __init__(self, num_projections: int = 32, max_tokens: int = 2048) -> None:
        super().__init__()
        self.num_projections = max(8, int(num_projections))
        self.max_tokens = max(64, int(max_tokens))
        self.scales = (4, 8, 16)
        self.register_buffer(
            "bank_4", _make_2d_dct_projection_bank(self.num_projections, 2, 4, seed=4001), persistent=False
        )
        self.register_buffer(
            "bank_8", _make_2d_dct_projection_bank(self.num_projections, 2, 8, seed=8001), persistent=False
        )
        self.register_buffer(
            "bank_16", _make_2d_dct_projection_bank(self.num_projections, 2, 16, seed=16001), persistent=False
        )

    def _select_tokens(self, proj_map: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        bsz, k_proj, hs, ws = proj_map.shape
        flat = proj_map.permute(0, 2, 3, 1).reshape(bsz * hs * ws, k_proj)
        sel = mask_bool.reshape(bsz * hs * ws)
        tokens = flat[sel] if int(sel.sum().item()) >= 16 else flat
        if tokens.shape[0] > self.max_tokens:
            stride = max(1, tokens.shape[0] // self.max_tokens)
            tokens = tokens[::stride][: self.max_tokens]
        return tokens

    def forward(
        self,
        conc_pred: torch.Tensor,
        conc_tgt: torch.Tensor,
        m_tissue_pred: Optional[torch.Tensor] = None,
        m_tissue_tgt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with _fp32_autocast_off(conc_pred, conc_tgt):
            cp = conc_pred.float()
            ct = conc_tgt.float()
            mp = (
                (cp.detach().sum(dim=1, keepdim=True) > 0.03).float()
                if m_tissue_pred is None
                else m_tissue_pred.detach().float()
            )
            mt = (
                (ct.detach().sum(dim=1, keepdim=True) > 0.03).float()
                if m_tissue_tgt is None
                else m_tissue_tgt.detach().float()
            )
            if mp.ndim == 3:
                mp = mp.unsqueeze(1)
            if mt.ndim == 3:
                mt = mt.unsqueeze(1)

            scale_losses: List[torch.Tensor] = []
            for ksize, bank in zip(self.scales, (self.bank_4, self.bank_8, self.bank_16)):
                if min(cp.shape[-2], cp.shape[-1], ct.shape[-2], ct.shape[-1]) < ksize:
                    continue
                stride = max(1, ksize // 2)
                pad_l = ksize // 2
                pad_r = ksize - 1 - pad_l
                w_proj = bank.to(device=cp.device, dtype=torch.float32)

                proj_p = F.conv2d(F.pad(cp, (pad_l, pad_r, pad_l, pad_r), mode="replicate"), w_proj, stride=stride)
                proj_t = F.conv2d(F.pad(ct, (pad_l, pad_r, pad_l, pad_r), mode="replicate"), w_proj, stride=stride)

                mp_s = F.interpolate(mp, size=proj_p.shape[-2:], mode="area") > 0.35
                mt_s = F.interpolate(mt, size=proj_t.shape[-2:], mode="area") > 0.35

                tok_p = self._select_tokens(proj_p, mp_s)
                tok_t = self._select_tokens(proj_t, mt_s)

                sort_p = torch.sort(tok_p, dim=0).values.t().unsqueeze(0)
                sort_t = torch.sort(tok_t, dim=0).values.t().unsqueeze(0)

                q_len = min(self.max_tokens, max(16, min(sort_p.shape[-1], sort_t.shape[-1])))
                if sort_p.shape[-1] != q_len:
                    sort_p = F.interpolate(sort_p, size=q_len, mode="linear", align_corners=False)
                if sort_t.shape[-1] != q_len:
                    sort_t = F.interpolate(sort_t, size=q_len, mode="linear", align_corners=False)

                scale_losses.append(F.smooth_l1_loss(sort_p, sort_t.detach(), beta=0.04))

            if not scale_losses:
                return cp.sum() * 0.0
            return sum(scale_losses) / float(len(scale_losses))


def compute_shortcut_self_consistency_loss(
    v_2d: torch.Tensor,
    v_step1_ema: torch.Tensor,
    v_step2_ema: torch.Tensor,
    tau_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Frans et al. (ICLR 2025) Shortcut Self-Consistency Loss in FP32.

    Enforces `v_theta(c_t, t, 2d, z) == 0.5 * (v_ema(c_t, t, d, z) + v_ema(c_{t+d}, t+d, d, z))`
    on the same latent trajectory `z`, preventing 1-to-2 NFE conditional-expectation mode blur.
    """
    with _fp32_autocast_off(v_2d, v_step1_ema, v_step2_ema, tau_gate):
        target_2d = 0.5 * (v_step1_ema.detach().float() + v_step2_ema.detach().float())
        pred_2d = v_2d.float()
        if tau_gate is not None:
            gate = tau_gate.detach().float().clamp(0.0, 1.0)
            if gate.ndim == 3:
                gate = gate.unsqueeze(1)
            diff_sq = (pred_2d - target_2d).pow(2) * gate
            denom = (gate.sum() * float(pred_2d.shape[1])).clamp(min=1.0)
            return diff_sq.sum() / denom
        return F.mse_loss(pred_2d, target_2d)


def compute_multiview_overlap_loss(
    mu_a: torch.Tensor,
    var_a: torch.Tensor,
    tau_a: torch.Tensor,
    mu_b: torch.Tensor,
    var_b: torch.Tensor,
    tau_b: torch.Tensor,
    H_a_to_b: torch.Tensor,
    var_eps: float = 1e-4,
    cal_weight: float = 0.25,
    var_equiv_weight: float = 0.15,
    mc_var_a: Optional[torch.Tensor] = None,
    mc_var_b: Optional[torch.Tensor] = None,
    base_var_a: Optional[torch.Tensor] = None,
    base_var_b: Optional[torch.Tensor] = None,
    mc_cal_weight: float = 0.45,
    base_dominance_weight: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-View Physical Overlap Equivariance & Posterior Contraction Loss (`L_mvo`) in FP32.

    Warps view A's posterior OD mean `mu_a`, epistemic variance `var_a`, and trajectory gate
    `tau_a` into view B's frame using exact `3x3` homography `H_a_to_b` (`AGENTS.md` Invariant #1):
    1. `L_mvo_mean`: Enforces consistent mean `(C_H, C_E)` concentrations across overlapping views.
    2. `L_mvo_cal`: Gaussian heteroscedastic NLL `0.5 * [delta_sq_sg / (v_a + v_b + eps) + log(v_a + v_b + eps)]`
       + log-variance equivariance `|log(v_a + eps) - log(v_b + eps)|` — contracting posterior
       variance where tissue is reliably recoverable while calibrating variance upward where
       cross-view discrepancy (vignetting/defocus/ambiguity) is large.
    """
    with _fp32_autocast_off(mu_a, var_a, tau_a, mu_b, var_b, tau_b, H_a_to_b):
        mu_af = mu_a.float()
        var_af = var_a.float().clamp(min=0.0)
        tau_af = tau_a.detach().float().clamp(0.0, 1.0)
        mu_bf = mu_b.float()
        var_bf = var_b.float().clamp(min=0.0)
        tau_bf = tau_b.detach().float().clamp(0.0, 1.0)

        out_hw = (mu_bf.shape[-2], mu_bf.shape[-1])
        mu_a_w, valid_w = warp_perspective_3x3_torch(mu_af, H_a_to_b, out_hw=out_hw, border_margin_px=1.0)
        var_a_w, _ = warp_perspective_3x3_torch(var_af, H_a_to_b, out_hw=out_hw, border_margin_px=1.0)
        tau_a_w, _ = warp_perspective_3x3_torch(tau_af, H_a_to_b, out_hw=out_hw, border_margin_px=1.0)

        m_ov = (valid_w * tau_a_w.clamp(0.0, 1.0) * tau_bf).detach()
        ov_sum = m_ov.sum()
        valid_frac = float(m_ov.mean().item())

        if float(ov_sum.item()) < 8.0:
            zero = (mu_af.sum() + var_af.sum() + mu_bf.sum() + var_bf.sum()) * 0.0
            return zero, {
                "loss_mvo": 0.0,
                "loss_mvo_mean": 0.0,
                "loss_mvo_cal": 0.0,
                "mvo_valid_frac": round(valid_frac, 5),
                "mvo_od_mae": 0.0,
                "mvo_mean_var": 0.0,
            }

        c_dim = float(mu_bf.shape[1])
        denom = (ov_sum * c_dim).clamp(min=1.0)

        # 1. Cross-view mean OD equivariance (Charbonnier)
        diff = mu_a_w - mu_bf
        charb = torch.sqrt(diff * diff + 1e-6)
        l_mean = (charb * m_ov).sum() / denom

        # 2. Posterior contraction & heteroscedastic calibration against empirical cross-view error
        delta_sq_sg = diff.detach().pow(2)
        var_pair = (var_a_w.clamp(min=0.0) + var_bf + float(var_eps)).clamp(min=float(var_eps), max=4.0)
        # Shifted NLL so minimum at var_pair == delta_sq_sg is strictly non-negative (>= 0)
        # 0.5 * [delta_sq / v + log(v) - (1 + log(delta_sq + eps))] >= 0
        target_var = (delta_sq_sg + float(var_eps)).clamp(min=float(var_eps), max=4.0)
        nll_cal = 0.5 * (target_var / var_pair + torch.log(var_pair) - 1.0 - torch.log(target_var))
        l_nll = (nll_cal * m_ov).sum() / denom

        # 3. Cross-view epistemic variance equivariance (log scale)
        log_va = torch.log(var_a_w.clamp(min=0.0) + float(var_eps))
        log_vb = torch.log(var_bf + float(var_eps))
        l_var_eq = ((log_va - log_vb).abs() * m_ov).sum() / denom

        # 4. Direct MC posterior variance calibration & anti-shortcut guard (Bug A1):
        # Prevents deterministic `base_var_od` from absorbing 98% of variance (68.85x gradient
        # shortcut) while starving stochastic `sigma_lat` / `mc_var` to ~0.0005.
        l_mc_cal = mu_af.new_tensor(0.0)
        mc_share = 0.0
        if mc_var_a is not None and mc_var_b is not None:
            mc_aw, _ = warp_perspective_3x3_torch(mc_var_a.float().clamp(min=0.0), H_a_to_b, out_hw=out_hw, border_margin_px=1.0)
            mc_bf = mc_var_b.float().clamp(min=0.0)
            mc_pair = (mc_aw.clamp(min=0.0) + mc_bf + float(var_eps)).clamp(min=float(var_eps), max=4.0)
            mc_nll = 0.5 * (target_var / mc_pair + torch.log(mc_pair) - 1.0 - torch.log(target_var))
            l_mc_nll = (mc_nll * m_ov).sum() / denom
            l_mc_cal = float(mc_cal_weight) * l_mc_nll
            if base_var_a is not None and base_var_b is not None:
                bv_aw, _ = warp_perspective_3x3_torch(
                    base_var_a.float().clamp(min=0.0), H_a_to_b, out_hw=out_hw, border_margin_px=1.0
                )
                bv_bf = base_var_b.float().clamp(min=0.0)
                bv_pair = bv_aw.clamp(min=0.0) + bv_bf
                # Penalize base_var_od exceeding 2x the stochastic MC variance so MC carries real dispersion
                l_base_dom = (F.relu(bv_pair - 2.0 * mc_pair.detach()).pow(2) * m_ov).sum() / denom
                l_mc_cal = l_mc_cal + float(base_dominance_weight) * l_base_dom
            mc_mean = float((((0.5 * (mc_aw.detach() + mc_bf.detach())) * m_ov).sum() / denom).item())
            tot_mean = max(1e-8, float((((0.5 * (var_a_w.detach() + var_bf.detach())) * m_ov).sum() / denom).item()))
            mc_share = mc_mean / tot_mean

        l_cal = l_nll + float(var_equiv_weight) * l_var_eq + l_mc_cal
        loss_mvo = l_mean + float(cal_weight) * l_cal

        od_mae = float(((diff.detach().abs() * m_ov).sum() / denom).item())
        mean_var = float((((0.5 * (var_a_w.detach() + var_bf.detach())) * m_ov).sum() / denom).item())

        return loss_mvo, {
            "loss_mvo": round(float(loss_mvo.detach().item()), 5),
            "loss_mvo_mean": round(float(l_mean.detach().item()), 5),
            "loss_mvo_cal": round(float(l_cal.detach().item()), 5),
            "loss_mvo_mc_cal": round(float(l_mc_cal.detach().item()), 5),
            "mvo_valid_frac": round(valid_frac, 5),
            "mvo_od_mae": round(od_mae, 5),
            "mvo_mean_var": round(mean_var, 6),
            "mvo_mc_var_share": round(mc_share, 5),
        }


def compute_glass_and_stray_light_loss(
    c_h: torch.Tensor,
    c_e: torch.Tensor,
    pred_01: torch.Tensor,
    m_glass: torch.Tensor,
    m_lumen_clean: torch.Tensor,
    v_h: torch.Tensor,
    v_e: torch.Tensor,
    od_ceiling: Tuple[float, float, float] = STRAY_LIGHT_OD_CEILING,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Enforce clean-glass `CTUMP_SLIDE_I0` zero-OD lock + dark-fold stray-light OD ceiling.

    Penalizes:
    1. Any residual `(C_H, C_E)` or RGB deviation from `CTUMP_SLIDE_I0` on clean exterior glass.
    2. Excess staining inside clean open crypt lumens (`m_lumen_clean`).
    3. Per-channel Beer-Lambert RGB OD exceeding physical dark-fold stray-light ceiling
       `[1.860, 1.667, 1.860]` (`gamma_sl = [0.014, 0.022, 0.014]`).
    """
    with _fp32_autocast_off(c_h, c_e, pred_01, m_glass, m_lumen_clean, v_h, v_e):
        ch = c_h.float()
        ce = c_e.float()
        if ch.ndim == 3:
            ch = ch.unsqueeze(1)
        if ce.ndim == 3:
            ce = ce.unsqueeze(1)
        p = _ensure_rgb_01(pred_01)

        mg = m_glass.detach().float().clamp(0.0, 1.0)
        ml = m_lumen_clean.detach().float().clamp(0.0, 1.0)
        if mg.ndim == 3:
            mg = mg.unsqueeze(1)
        if ml.ndim == 3:
            ml = ml.unsqueeze(1)

        i0 = torch.tensor(CTUMP_SLIDE_I0, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
        g_den = mg.sum().clamp(min=1.0)
        l_glass_conc = ((ch.abs() + ce.abs()) * mg).sum() / g_den
        l_glass_rgb = ((p - i0).abs() * mg).sum() / (3.0 * g_den)

        l_den = ml.sum().clamp(min=1.0)
        l_lum_conc = ((F.relu(ch - 0.020) + F.relu(ce - 0.025)) * ml).sum() / l_den
        p_lum = 0.299 * p[:, 0:1] + 0.587 * p[:, 1:2] + 0.114 * p[:, 2:3]
        l_lum_bright = (F.relu(0.90 - p_lum) * ml).sum() / l_den

        # Physical dark-fold stray-light OD ceiling [1.860, 1.667, 1.860]
        vh_v = v_h.detach().float().to(p.device).view(1, 3, 1, 1)
        ve_v = v_e.detach().float().to(p.device).view(1, 3, 1, 1)
        od_rgb = F.relu(ch) * vh_v + F.relu(ce) * ve_v
        ceil_v = torch.tensor(od_ceiling, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
        excess = F.relu(od_rgb - ceil_v)
        l_stray = excess.pow(2).mean() + 0.25 * excess.mean()

        loss_glass = l_glass_conc + l_glass_rgb + 0.65 * (l_lum_conc + l_lum_bright)
        total = loss_glass + 1.5 * l_stray
        return total, {
            "loss_glass_lumen": round(float(loss_glass.detach().item()), 5),
            "loss_stray_light": round(float(l_stray.detach().item()), 5),
        }


class TrackABridgeLossSuite(nn.Module):
    """Unified FP32 Track A Loss Suite (UOT-CFM + Shortcut + L_mvo + Glass/Stray-Light Guard)."""

    def __init__(
        self,
        mag: str = "10X",
        ot_eps: float = 0.04,
        ot_tau: float = 0.30,
        ot_queue_size: int = 128,
        num_swd_projections: int = 32,
        w_vel: float = 1.5,
        w_shortcut: float = 0.6,
        w_mvo: float = 0.8,
        w_od_dist: float = 2.5,
        w_macro: float = 1.0,
        w_glass_stray: float = 2.0,
    ) -> None:
        super().__init__()
        self.mag = normalize_mag(mag)
        self.coupler = UnbalancedSinkhornOTCoupler(
            eps=ot_eps,
            tau_ot=ot_tau,
            queue_size=ot_queue_size,
        )
        self.ms_csw = MultiScaleConvolutionalSWDLoss(num_projections=num_swd_projections, max_tokens=2048)

        self.w_vel = float(w_vel)
        self.w_shortcut = float(w_shortcut)
        self.w_mvo = float(w_mvo)
        self.w_od_dist = float(w_od_dist)
        self.w_macro = float(w_macro)
        self.w_glass_stray = float(w_glass_stray)
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("_lap_k", lap, persistent=False)

    @staticmethod
    def _weighted_charbonnier(
        pred: torch.Tensor,
        target: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
        eps: float = 1e-3,
    ) -> torch.Tensor:
        diff = pred.float() - target.float()
        per_sample = torch.sqrt(diff * diff + eps * eps).mean(dim=(1, 2, 3))
        if sample_weights is not None:
            w = sample_weights.detach().float().reshape(-1)
            return (per_sample * w).sum() / w.sum().clamp(min=1e-6)
        return per_sample.mean()

    @staticmethod
    def _tissue_od_quantile_loss(
        c1_hat: torch.Tensor,
        c1_target: torch.Tensor,
        m_tissue: torch.Tensor,
        m_lumen_clean: torch.Tensor,
    ) -> torch.Tensor:
        ch_p = c1_hat[:, 0:1].float()
        ce_p = c1_hat[:, 1:2].float()
        ch_t = c1_target[:, 0:1].detach().float()
        ce_t = c1_target[:, 1:2].detach().float()

        sel_p = (m_tissue.detach().float() > 0.5) & (m_lumen_clean.detach().float() < 0.5)
        sel_t = (ch_t + ce_t) > 0.08

        if int(sel_p.sum().item()) >= 32 and int(sel_t.sum().item()) >= 32:
            q_probs = torch.linspace(0.02, 0.99, steps=32, device=ch_p.device, dtype=torch.float32)

            def _q32(vals: torch.Tensor) -> torch.Tensor:
                if vals.numel() > 8192:
                    vals = vals[:: max(1, vals.numel() // 8192)]
                sv = torch.sort(vals).values
                n_v = sv.numel()
                idx_f = q_probs * float(max(1, n_v - 1))
                i0 = idx_f.floor().long().clamp(0, n_v - 1)
                i1 = (i0 + 1).clamp(0, n_v - 1)
                frac = idx_f - i0.float()
                return sv[i0] * (1.0 - frac) + sv[i1] * frac

            l_h = (_q32(ch_p[sel_p]) - _q32(ch_t[sel_t])).abs().mean()
            l_e = (_q32(ce_p[sel_p]) - _q32(ce_t[sel_t])).abs().mean()
            l_diff = (_q32((ch_p - ce_p)[sel_p]) - _q32((ch_t - ce_t)[sel_t])).abs().mean()
            l_sum = (_q32((ch_p + ce_p)[sel_p]) - _q32((ch_t + ce_t)[sel_t])).abs().mean()
            return l_h + 1.15 * l_e + 0.7 * l_diff + 0.6 * l_sum
        return (ch_p.mean() - ch_t.mean()).abs() + (ce_p.mean() - ce_t.mean()).abs()

    @staticmethod
    def _macro_gland_envelope_loss(
        c1_hat: torch.Tensor,
        c0_dry: torch.Tensor,
        m_tissue: torch.Tensor,
    ) -> torch.Tensor:
        k_env = min(16, int(c1_hat.shape[-2]), int(c1_hat.shape[-1]))
        if k_env < 4:
            return c1_hat.float().sum() * 0.0
        st_env = max(1, k_env // 2)
        mt = m_tissue.detach().float()
        pred_dens = (0.65 * c1_hat[:, 0:1].float() + 0.35 * c1_hat[:, 1:2].float()) * mt
        src_dens = (0.65 * c0_dry[:, 0:1].detach().float() + 0.35 * c0_dry[:, 1:2].detach().float()) * mt
        ep = F.avg_pool2d(pred_dens, kernel_size=k_env, stride=st_env).flatten(1)
        es = F.avg_pool2d(src_dens, kernel_size=k_env, stride=st_env).flatten(1)
        if ep.shape[1] < 4:
            return c1_hat.float().sum() * 0.0
        ep_c = ep - ep.mean(dim=1, keepdim=True)
        es_c = es - es.mean(dim=1, keepdim=True)
        corr_num = (ep_c * es_c).sum(dim=1)
        corr_den = torch.sqrt((ep_c.pow(2).sum(dim=1) * es_c.pow(2).sum(dim=1)).clamp(min=1e-8))
        return (1.0 - (corr_num / corr_den)).clamp(min=0.0).mean()

    def _od_contrast_sharpness_loss(
        self,
        c_pred: torch.Tensor,
        c_target: torch.Tensor,
        m_tissue: torch.Tensor,
        m_lumen_clean: torch.Tensor,
    ) -> torch.Tensor:
        """Match real H&E Hematoxylin/Eosin Laplacian sharpness, p95-p50 gap, std, and H-dominance."""
        ch_p = c_pred[:, 0:1].float()
        ce_p = c_pred[:, 1:2].float()
        ch_t = c_target[:, 0:1].detach().float()
        ce_t = c_target[:, 1:2].detach().float()

        mp_bin = ((m_tissue.detach().float() > 0.5) & (m_lumen_clean.detach().float() < 0.5)).float()
        mt_bin = ((ch_t + ce_t) > 0.08).float()
        if int(mp_bin.sum().item()) < 64 or int(mt_bin.sum().item()) < 64:
            return ch_p.sum() * 0.0

        # 3x3-eroded interior masks so tissue-to-glass step edges don't dominate Laplacian RMS
        mp_in = (1.0 - F.max_pool2d(1.0 - mp_bin, 3, stride=1, padding=1)).clamp(0.0, 1.0)
        mt_in = (1.0 - F.max_pool2d(1.0 - mt_bin, 3, stride=1, padding=1)).clamp(0.0, 1.0)
        if float(mp_in.sum().item()) < 32.0:
            mp_in = mp_bin
        if float(mt_in.sum().item()) < 32.0:
            mt_in = mt_bin

        lap_k = self._lap_k.to(device=ch_p.device, dtype=torch.float32)
        lap_p = F.conv2d(F.pad(ch_p, (1, 1, 1, 1), mode="reflect"), lap_k)
        lap_t = F.conv2d(F.pad(ch_t, (1, 1, 1, 1), mode="reflect"), lap_k)
        lap_rms_p = torch.sqrt((lap_p.pow(2) * mp_in).sum() / mp_in.sum().clamp(min=1.0) + 1e-6)
        lap_rms_t = torch.sqrt((lap_t.pow(2) * mt_in).sum() / mt_in.sum().clamp(min=1.0) + 1e-6).detach()

        def _gap_and_std(vals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if vals.numel() > 8192:
                vals = vals[:: max(1, vals.numel() // 8192)]
            sv = torch.sort(vals).values
            n_v = sv.numel()
            i50 = int(0.50 * (n_v - 1))
            i95 = int(0.95 * (n_v - 1))
            gap = (sv[i95] - sv[i50]).clamp(min=1e-4)
            std = vals.std(unbiased=False).clamp(min=1e-4)
            return gap, std

        sel_p = mp_bin > 0.5
        sel_t = mt_bin > 0.5
        gap_hp, std_hp = _gap_and_std(ch_p[sel_p])
        gap_ht, std_ht = _gap_and_std(ch_t[sel_t])
        _, std_ep = _gap_and_std(ce_p[sel_p])
        _, std_et = _gap_and_std(ce_t[sel_t])

        hdom_p = torch.sigmoid((ch_p[sel_p] - ce_p[sel_p]) * 6.0).mean()
        hdom_t = torch.sigmoid((ch_t[sel_t] - ce_t[sel_t]) * 6.0).mean().detach()

        dz = 0.05
        l_lap = F.relu((torch.log(lap_rms_p + 1e-4) - torch.log(lap_rms_t + 1e-4)).abs() - dz)
        l_gap = F.relu((torch.log(gap_hp + 1e-4) - torch.log(gap_ht.detach() + 1e-4)).abs() - dz)
        l_std_h = F.relu((torch.log(std_hp + 1e-4) - torch.log(std_ht.detach() + 1e-4)).abs() - dz)
        l_std_e = F.relu((torch.log(std_ep + 1e-4) - torch.log(std_et.detach() + 1e-4)).abs() - dz)
        l_hdom = F.relu((hdom_p - hdom_t).abs() - 0.03)
        return 0.8 * l_lap + 0.8 * l_gap + 0.5 * l_std_h + 0.4 * l_std_e + 1.5 * l_hdom

    def compute_bridge_step_loss(
        self,
        v_gated: torch.Tensor,
        v_target: torch.Tensor,
        t: torch.Tensor,
        c1_raw: torch.Tensor,
        c1_hat: torch.Tensor,
        c1_target: torch.Tensor,
        c0_dry: torch.Tensor,
        pred_01: torch.Tensor,
        m_tissue: torch.Tensor,
        m_glass: torch.Tensor,
        m_lumen_clean: torch.Tensor,
        v_h: torch.Tensor,
        v_e: torch.Tensor,
        ot_weights: Optional[torch.Tensor] = None,
        shortcut_v_2d: Optional[torch.Tensor] = None,
        shortcut_v1_ema: Optional[torch.Tensor] = None,
        shortcut_v2_ema: Optional[torch.Tensor] = None,
        shortcut_tau_gate: Optional[torch.Tensor] = None,
        mvo_loss: Optional[torch.Tensor] = None,
        mvo_metrics: Optional[Dict[str, float]] = None,
        c1_rollout: Optional[torch.Tensor] = None,
        m_tissue_rollout: Optional[torch.Tensor] = None,
        m_lumen_rollout: Optional[torch.Tensor] = None,
        c0_dry_rollout: Optional[torch.Tensor] = None,
        c1_nfe1: Optional[torch.Tensor] = None,
        m_tissue_nfe1: Optional[torch.Tensor] = None,
        m_lumen_nfe1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute full Track A training step loss strictly in FP32."""
        with _fp32_autocast_off(v_gated, v_target, c1_hat, c1_target, pred_01, c1_rollout, c1_nfe1):
            l_vel = self._weighted_charbonnier(v_gated, v_target, sample_weights=ot_weights, eps=1e-3)

            # Supervise distribution/2D-morphology/sharpness directly on the true t=0->1 nfe rollout
            # (zero c_t leakage!) when provided; fallback to c1_hat for unit-test backward compat.
            if c1_rollout is not None:
                c_dist = c1_rollout.float()
                mt_dist = m_tissue_rollout.float() if m_tissue_rollout is not None else m_tissue.float()[: c_dist.shape[0]]
                ml_dist = m_lumen_rollout.float() if m_lumen_rollout is not None else m_lumen_clean.float()[: c_dist.shape[0]]
                c0_mac = c0_dry_rollout.float() if c0_dry_rollout is not None else c0_dry.float()[: c_dist.shape[0]]
                dist_scale = 1.0
            else:
                c_dist = c1_hat.float()
                mt_dist = m_tissue.float()
                ml_dist = m_lumen_clean.float()
                c0_mac = c0_dry.float()
                dist_scale = float(t.detach().float().pow(2).mean().clamp(0.05, 1.0).item())

            l_mscsw = self.ms_csw(c_dist, c1_target, m_tissue_pred=mt_dist)
            l_od_qm = self._tissue_od_quantile_loss(c_dist, c1_target, mt_dist, ml_dist)
            l_od_sharp = self._od_contrast_sharpness_loss(c_dist, c1_target, mt_dist, ml_dist)
            l_od_dist = 0.55 * l_mscsw + 0.65 * l_od_qm + 0.45 * l_od_sharp

            # Anti-collapse anchor on nfe=1 trajectory so d=1.0 can never collapse to zero
            if c1_nfe1 is not None:
                mt_1 = m_tissue_nfe1.float() if m_tissue_nfe1 is not None else m_tissue.float()[: c1_nfe1.shape[0]]
                ml_1 = m_lumen_nfe1.float() if m_lumen_nfe1 is not None else m_lumen_clean.float()[: c1_nfe1.shape[0]]
                l_nfe1_anchor = (
                    0.5 * self._tissue_od_quantile_loss(c1_nfe1, c1_target, mt_1, ml_1)
                    + 0.35 * self._od_contrast_sharpness_loss(c1_nfe1, c1_target, mt_1, ml_1)
                )
            else:
                l_nfe1_anchor = v_gated.float().sum() * 0.0

            l_macro = self._macro_gland_envelope_loss(c_dist, c0_mac, mt_dist)

            # Evaluate stray-light ceiling on un-clamped c1_raw so gradients pull excess OD back inside [1.860, 1.667, 1.860]
            l_gl_sl, gl_metrics = compute_glass_and_stray_light_loss(
                c1_raw[:, 0:1],
                c1_raw[:, 1:2],
                pred_01,
                m_glass,
                m_lumen_clean,
                v_h=v_h,
                v_e=v_e,
            )

            if shortcut_v_2d is not None and shortcut_v1_ema is not None and shortcut_v2_ema is not None:
                l_sc = compute_shortcut_self_consistency_loss(
                    shortcut_v_2d,
                    shortcut_v1_ema,
                    shortcut_v2_ema,
                    tau_gate=shortcut_tau_gate,
                )
            else:
                l_sc = v_gated.float().sum() * 0.0

            l_mvo_val = mvo_loss.float() if mvo_loss is not None else (v_gated.float().sum() * 0.0)

            total = (
                self.w_vel * l_vel
                + self.w_shortcut * l_sc
                + dist_scale * self.w_od_dist * l_od_dist
                + 0.35 * l_nfe1_anchor
                + self.w_macro * l_macro
                + self.w_glass_stray * l_gl_sl
                + self.w_mvo * l_mvo_val
            )

            metrics: Dict[str, float] = {
                "loss_total": round(float(total.detach().item()), 5),
                "loss_vel_uot": round(float(l_vel.detach().item()), 5),
                "loss_shortcut": round(float(l_sc.detach().item()), 5),
                "loss_ms_csw": round(float(l_mscsw.detach().item()), 5),
                "loss_od_qm": round(float(l_od_qm.detach().item()), 5),
                "loss_od_sharp": round(float(l_od_sharp.detach().item()), 5),
                "loss_macro_env": round(float(l_macro.detach().item()), 5),
                "loss_glass_lumen": gl_metrics["loss_glass_lumen"],
                "loss_stray_light": gl_metrics["loss_stray_light"],
                "loss_mvo": round(float(l_mvo_val.detach().item()), 5),
            }
            if mvo_metrics:
                metrics.update(mvo_metrics)
            return total, metrics

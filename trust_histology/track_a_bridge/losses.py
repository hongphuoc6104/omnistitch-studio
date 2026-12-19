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
    _gaussian_blur_2d,
    compute_2d_hessian_eigenvalues,
    normalize_mag,
    project_latent_to_2ch,
)

ALLOWED_OPEN_PFM_TEACHERS: Tuple[str, ...] = ("kaiko_vitb8", "ctranspath")

__all__ = [
    "ALLOWED_OPEN_PFM_TEACHERS",
    "warp_perspective_3x3_torch",
    "extract_od_structure_descriptor",
    "build_ot_aligned_od_target",
    "UnbalancedSinkhornOTCoupler",
    "MultiScaleConvolutionalSWDLoss",
    "compute_anti_worm_morphology_loss",
    "compute_heme_exclusion_loss",
    "compute_ambiguity_diversity_loss",
    "compute_sb_lowpass_kinetic_loss",
    "compute_gi_cytology_safety_loss",
    "compute_shortcut_self_consistency_loss",
    "compute_multiview_overlap_loss",
    "compute_glass_and_stray_light_loss",
    "OptionalOpenPFMSWDLoss",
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
    z_latent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build worm-free, decoupled bi-compartment `(C_H, C_E)` stochastic bridge endpoint in FP32.

    Replaces 1D comonotonic `dog_ridge` sorting (which shattered circular crypts & goblet vacuoles
    into labyrinthine purple worms and bleached white stroma troughs) with:
    1. Continuous eosinophilic lamina propria / cytoplasm sheet transport (`C_E` ranked by smooth
       `s_stroma` over `[0.05, 0.99]` quantiles so interior stroma never drops to white voids).
    2. Compact basophilic nuclear chromatin transport (`C_H` ranked by 2D Hessian-blob & optical
       condensation `s_nuc`, gated by `(1 - m_rbc)` and stromal de-haze `g_nuc` so rose-pink
       stroma accounts for `55-70%` vs `20-32%` dark-plum nuclei).
    3. Intrinsic hemoglobin Q-band routing (`m_rbc`): suppresses `C_H -> 0` and routes erythrocytes
       cleanly to eosinophilic `C_E`.
    4. Optional GENOT-style latent coupling (`z_latent != None`) modulated by optical ambiguity
       `opt_ambiguity`, guaranteeing non-zero `d v_target / d z` so posterior `mc_var` never collapses.
    """
    with _fp32_autocast_off(c1_coupled, cond["c0_dry"], cond["tau_gate"], z_latent):
        c1_f = c1_coupled.detach().float()
        c0_f = cond["c0_dry"].detach().float()
        tau = cond["tau_gate"].detach().float().clamp(0.0, 1.0)
        bsz, _, h, w = c0_f.shape
        dev = c0_f.device

        s_nuc = cond.get("s_nuc")
        if s_nuc is None:
            s_nuc_f = c0_f[:, 0:1]
        else:
            s_nuc_f = s_nuc.detach().float()

        s_stroma = cond.get("s_stroma")
        if s_stroma is None:
            s_stroma_f = c0_f[:, 1:2] + 0.35 * cond["s_gland"][:, 0:1].detach().float()
        else:
            s_stroma_f = s_stroma.detach().float()

        m_rbc = cond.get("m_rbc")
        m_rbc_f = m_rbc.detach().float().clamp(0.0, 1.0) if m_rbc is not None else torch.zeros_like(tau)
        delta_heme = cond.get("delta_heme")
        dh_f = delta_heme.detach().float().clamp(min=0.0) if delta_heme is not None else torch.zeros_like(tau)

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

            ch_sorted = torch.sort(vy_h).values
            ce_sorted = torch.sort(vy_e).values
            if n_y > 4096:
                st = max(1, n_y // 4096)
                ch_sorted = ch_sorted[::st]
                ce_sorted = ce_sorted[::st]
            n_sub = int(ch_sorted.numel())

            # 1. Continuous Eosinophilic Sheet Transport (S_stroma -> Q_{C_E^Y}(u_E), u_E in [0.05, 0.99])
            ss_vals = s_stroma_f[b, 0][tis_x]
            ord_e = torch.argsort(ss_vals)
            u_e = torch.empty_like(ss_vals)
            u_e[ord_e] = torch.linspace(0.05, 0.99, steps=n_x, device=dev, dtype=torch.float32)
            idx_e = (u_e * float(max(1, n_sub - 1))).long().clamp(0, n_sub - 1)
            mapped_e = ce_sorted[idx_e]

            # 2. Compact Basophilic Chromatin Transport (S_nuc -> Q_{C_H^Y}(u_H) with stromal de-haze)
            sn_vals = s_nuc_f[b, 0][tis_x]
            ord_h = torch.argsort(sn_vals)
            u_h = torch.empty_like(sn_vals)
            u_h[ord_h] = torch.linspace(0.0, 1.0, steps=n_x, device=dev, dtype=torch.float32)
            idx_h = (u_h * float(max(1, n_sub - 1))).long().clamp(0, n_sub - 1)

            g_nuc = torch.sigmoid((u_h - 0.52) / 0.08)
            q20_h = float(ch_sorted[int(0.20 * float(max(1, n_sub - 1)))].item())
            h_stroma_floor = min(0.045, q20_h)
            mapped_h = g_nuc * ch_sorted[idx_h] + (1.0 - g_nuc) * h_stroma_floor

            # Mildly moderate extreme Eosin overlap on peak nuclear cores so nuclei read dark-plum
            nuc_core = torch.sigmoid((u_h - 0.76) / 0.07)
            ce_core_cap = ce_sorted[int(0.75 * float(max(1, n_sub - 1)))]
            mapped_e = mapped_e * (1.0 - 0.30 * nuc_core) + torch.minimum(mapped_e, ce_core_cap) * (0.30 * nuc_core)

            out_h = torch.zeros((h, w), device=dev, dtype=torch.float32)
            out_e = torch.zeros((h, w), device=dev, dtype=torch.float32)
            out_h[tis_x] = mapped_h
            out_e[tis_x] = mapped_e

            m_rbc_b = m_rbc_f[b, 0]
            ce_rbc_b = m_rbc_b * (2.2 * dh_f[b, 0]).clamp(0.38, 0.92)
            out[b, 0] = out_h * tau_b * (1.0 - m_rbc_b)
            out[b, 1] = torch.maximum(out_e, ce_rbc_b) * tau_b

        # 3. GENOT-style latent-coupled stochastic target (guarantees d v_target / d z != 0 on tissue)
        if z_latent is not None:
            z_2ch_up = project_latent_to_2ch(z_latent.detach().float(), (h, w))
            a_opt = cond.get("opt_ambiguity")
            if a_opt is None:
                a_opt_f = tau * 0.30
            else:
                a_opt_f = a_opt.detach().float().clamp(0.0, 1.0)
            active_tis = (tau > 0.35).float()
            out = F.relu(
                out * (1.0 + 0.22 * a_opt_f * torch.tanh(z_2ch_up))
                + 0.045 * a_opt_f * z_2ch_up * active_tis
            ) * tau * active_tis
            out = torch.cat([out[:, 0:1] * (1.0 - m_rbc_f), out[:, 1:2]], dim=1)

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
    """4-scale (`4x4, 8x8, 16x16, 32x32`) 2D DCT-patch Sliced Wasserstein Distance on `(C_H, C_E)`.

    Extends fine/nuclear patch matching (`4, 8, 16`) with a crypt-scale `32x32` receptive field
    (`4x4` average pool + `8x8` 2D-DCT bank, `persistent=False`) to preserve circular intestinal
    glands and goblet-cell vacuole clusters while suppressing 1D Turing worm-ridges.
    """

    def __init__(self, num_projections: int = 32, max_tokens: int = 2048) -> None:
        super().__init__()
        self.num_projections = max(8, int(num_projections))
        self.max_tokens = max(64, int(max_tokens))
        self.scales = (4, 8, 16, 32)
        self.register_buffer(
            "bank_4", _make_2d_dct_projection_bank(self.num_projections, 2, 4, seed=4001), persistent=False
        )
        self.register_buffer(
            "bank_8", _make_2d_dct_projection_bank(self.num_projections, 2, 8, seed=8001), persistent=False
        )
        self.register_buffer(
            "bank_16", _make_2d_dct_projection_bank(self.num_projections, 2, 16, seed=16001), persistent=False
        )
        self.register_buffer(
            "bank_32_sub4", _make_2d_dct_projection_bank(self.num_projections, 2, 8, seed=32001), persistent=False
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

    def _swd_from_proj(
        self,
        proj_p: torch.Tensor,
        proj_t: torch.Tensor,
        mp: torch.Tensor,
        mt: torch.Tensor,
    ) -> torch.Tensor:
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

        return F.smooth_l1_loss(sort_p, sort_t.detach(), beta=0.03)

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
            for ksize, bank in zip((4, 8, 16), (self.bank_4, self.bank_8, self.bank_16)):
                if min(cp.shape[-2], cp.shape[-1], ct.shape[-2], ct.shape[-1]) < ksize:
                    continue
                stride = max(1, ksize // 2)
                pad_l = ksize // 2
                pad_r = ksize - 1 - pad_l
                w_proj = bank.to(device=cp.device, dtype=torch.float32)

                proj_p = F.conv2d(F.pad(cp, (pad_l, pad_r, pad_l, pad_r), mode="replicate"), w_proj, stride=stride)
                proj_t = F.conv2d(F.pad(ct, (pad_l, pad_r, pad_l, pad_r), mode="replicate"), w_proj, stride=stride)
                scale_losses.append(self._swd_from_proj(proj_p, proj_t, mp, mt))

            # Crypt-scale 32x32 effective patch SWD via 4x4 pooling + 8x8 2D-DCT bank
            if min(cp.shape[-2], cp.shape[-1], ct.shape[-2], ct.shape[-1]) >= 32:
                cp4 = F.avg_pool2d(cp, kernel_size=4, stride=4)
                ct4 = F.avg_pool2d(ct, kernel_size=4, stride=4)
                w32 = self.bank_32_sub4.to(device=cp.device, dtype=torch.float32)
                proj_p32 = F.conv2d(F.pad(cp4, (4, 3, 4, 3), mode="replicate"), w32, stride=2)
                proj_t32 = F.conv2d(F.pad(ct4, (4, 3, 4, 3), mode="replicate"), w32, stride=2)
                scale_losses.append(self._swd_from_proj(proj_p32, proj_t32, mp, mt))

            if not scale_losses:
                return cp.sum() * 0.0
            return sum(scale_losses) / float(len(scale_losses))


def compute_anti_worm_morphology_loss(
    conc_pred: torch.Tensor,
    conc_target: torch.Tensor,
    tau_gate: torch.Tensor,
    s_nuc: Optional[torch.Tensor] = None,
    mag: str = "10X",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Smooth multiscale differentiable Frangi 1D-ridge & stromal Eosin continuity loss (`L_morph`).

    1. Replaces dead-ReLU `det_concave` (which had zero gradient on `lam1 < 0, lam2 >= 0` ridges)
       with a smooth, strictly-nonzero-gradient multiscale Frangi vesselness / 1D-ridge anisotropy
       penalty across `sigma in {1.5, 2.5, 3.5}` (`10X`) directly penalizing Turing worm-ridges
       (`lam1 < 0, |lam2| << |lam1|`) while sparing compact circular/oval nuclei (`lam2 ~ lam1 < 0`).
    2. Enforces continuous rose-pink eosinophilic lamina propria (`C_E` pixel floor + stromal
       mean anchor) so non-nuclear tissue never bleaches into white voids.
    """
    with _fp32_autocast_off(conc_pred, conc_target, tau_gate, s_nuc):
        ch_p = conc_pred[:, 0:1].float()
        ce_p = conc_pred[:, 1:2].float()
        ch_t = conc_target[:, 0:1].detach().float()
        ce_t = conc_target[:, 1:2].detach().float()
        tau = tau_gate.detach().float().clamp(0.0, 1.0)
        if tau.ndim == 3:
            tau = tau.unsqueeze(1)

        sigmas = (1.5, 2.5, 3.5) if normalize_mag(mag) == "10X" else (2.0, 3.2, 4.5)
        wri_max = torch.zeros_like(ch_p)
        ridge_mag_acc = torch.zeros_like(ch_p)
        for sig in sigmas:
            u_s = _gaussian_blur_2d(ch_p, sigma=sig)
            lam1, lam2, _, _ = compute_2d_hessian_eigenvalues(u_s, sigma=sig)
            neg_lam1 = F.relu(-lam1)
            # Smooth anisotropy ratio: ~1.0 on 1D ridges (lam2 ~= 0), ~0.13 on round nuclei (lam2 ~= lam1)
            rb = lam2 / (neg_lam1 + 0.02)
            aniso = torch.exp(-(rb * rb) / 0.50)
            s_sq = lam1 * lam1 + lam2 * lam2
            struct_strength = 1.0 - torch.exp(-s_sq / (2.0 * 0.12 * 0.12))
            frangi_s = torch.sigmoid((-lam1 - 0.010) / 0.012) * aniso * struct_strength
            wri_max = torch.maximum(wri_max, frangi_s)
            ridge_mag_acc = ridge_mag_acc + neg_lam1 * aniso
        ridge_mag = ridge_mag_acc / float(len(sigmas))

        tis_w = (tau > 0.25).float()
        tis_sum = tis_w.sum()
        if float(tis_sum.item()) >= 32.0:
            wri_mean = (wri_max * tis_w).sum() / tis_sum.clamp(min=1.0)
            rmag_mean = (ridge_mag * tis_w).sum() / tis_sum.clamp(min=1.0)
            # Excess hinge above real 10X H&E baseline (WRI ~ 0.041-0.050): zero blur on round nuclei,
            # strong strictly-nonzero gradient on every 1D worm ridge!
            l_ridge = 2.50 * F.relu(wri_mean - 0.048) + 0.65 * F.relu(rmag_mean - 0.025)
        else:
            wri_mean = ch_p.sum() * 0.0
            l_ridge = ch_p.sum() * 0.0

        # Continuous rose-pink stromal Eosin floor + sheet mean anchor
        tis_y = (ch_t + ce_t) > 0.08
        if int(tis_y.sum().item()) >= 32:
            ce_y_vals = ce_t[tis_y]
            if ce_y_vals.numel() > 8192:
                ce_y_vals = ce_y_vals[:: max(1, ce_y_vals.numel() // 8192)]
            ce_floor = float(torch.quantile(ce_y_vals, 0.22).clamp(0.16, 0.28).item())
            ce_ref_mean = float(ce_y_vals.mean().clamp(0.32, 0.72).item())
        else:
            ce_floor = 0.20
            ce_ref_mean = 0.50

        stroma_base = tau > 0.60
        if s_nuc is not None and int(stroma_base.sum().item()) >= 32:
            sn = s_nuc.detach().float()
            if sn.ndim == 3:
                sn = sn.unsqueeze(1)
            sn_vals = sn[stroma_base]
            if sn_vals.numel() > 8192:
                sn_vals = sn_vals[:: max(1, sn_vals.numel() // 8192)]
            q55_sn = torch.quantile(sn_vals, 0.55)
            stroma_mask = stroma_base & (sn <= q55_sn)
        else:
            stroma_mask = stroma_base

        if int(stroma_mask.sum().item()) >= 16:
            ce_stroma = ce_p[stroma_mask]
            l_stroma = (
                F.relu(ce_floor - ce_stroma).pow(2).mean()
                + 0.75 * F.relu(0.75 * ce_ref_mean - ce_stroma.mean())
            )
        else:
            l_stroma = ce_p.sum() * 0.0

        total = l_ridge + 1.50 * l_stroma
        return total, {
            "loss_morph_ridge": round(float(l_ridge.detach().item()), 5),
            "loss_morph_wri": round(float(wri_mean.detach().item()), 5),
            "loss_morph_stroma": round(float(l_stroma.detach().item()), 5),
        }


def compute_heme_exclusion_loss(
    conc_pred: torch.Tensor,
    delta_heme: Optional[torch.Tensor],
    m_rbc: Optional[torch.Tensor],
) -> torch.Tensor:
    """Differentiable intrinsic hemoglobin Q-band exclusion loss (`L_heme`) in FP32.

    Supervises raw predicted concentrations on high-`delta_heme` anucleate RBC regions to
    suppress nuclear `C_H -> 0` while routing absorption cleanly into eosinophilic `C_E`.
    """
    if delta_heme is None or m_rbc is None:
        return conc_pred.float().sum() * 0.0
    with _fp32_autocast_off(conc_pred, delta_heme, m_rbc):
        ch = conc_pred[:, 0:1].float()
        ce = conc_pred[:, 1:2].float()
        w_rbc = m_rbc.detach().float().clamp(0.0, 1.0)
        dh = delta_heme.detach().float().clamp(min=0.0)
        if w_rbc.ndim == 3:
            w_rbc = w_rbc.unsqueeze(1)
        if dh.ndim == 3:
            dh = dh.unsqueeze(1)
        if float(w_rbc.sum().item()) < 1e-4:
            return ch.sum() * 0.0
        ce_min = (2.0 * dh).clamp(0.30, 0.85)
        per_px = w_rbc * (ch.abs() + 0.5 * F.relu(ce_min - ce))
        return per_px.sum() / (w_rbc.sum() + 1.0)


def compute_ambiguity_diversity_loss(
    c1_z1: torch.Tensor,
    c1_z2: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    opt_ambiguity: torch.Tensor,
    tau_gate: torch.Tensor,
    target_slope: float = 0.14,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Ambiguity-Modulated Mode-Seeking Diversity Hinge (`L_div`, Mao et al. CVPR 2019).

    Prevents strong Foundation-Projected `R3GAN` + `PatchNCE` from collapsing conditional
    stochastic spread `mc_var -> 0` on ambiguous tissue regions (folds, low MTF focus, dense
    parenchyma) while leaving unambiguous crypt walls free to stay crisp.
    """
    with _fp32_autocast_off(c1_z1, c1_z2, z1, z2, opt_ambiguity, tau_gate):
        c1 = c1_z1.float()
        c2 = c1_z2.float()
        tau = tau_gate.detach().float().clamp(0.0, 1.0)
        amb = opt_ambiguity.detach().float().clamp(0.0, 1.0)
        if tau.ndim == 3:
            tau = tau.unsqueeze(1)
        if amb.ndim == 3:
            amb = amb.unsqueeze(1)

        w_tis = (tau > 0.35).float()
        bsz, _, h, w = c1.shape
        # Spatial L2 concentration difference (B, 1, H, W)
        dc_map = torch.sqrt((c1 - c2).pow(2).sum(dim=1, keepdim=True) + 1e-6)
        # Upsample normalized latent distance ||z1 - z2||_2 / sqrt(C_z)
        zf1, zf2 = z1.detach().float(), z2.detach().float()
        c_z = float(max(1, zf1.shape[1]))
        dz_low = torch.sqrt((zf1 - zf2).pow(2).sum(dim=1, keepdim=True) / c_z + 1e-6)
        dz_map = F.interpolate(dz_low, size=(h, w), mode="bilinear", align_corners=False).clamp(min=0.25)

        ratio = dc_map / dz_map
        margin = float(target_slope) * amb
        hinge = F.relu(margin - ratio).pow(2) * w_tis
        denom = w_tis.sum().clamp(min=1.0)
        loss = hinge.sum() / denom
        mean_div = float(((dc_map * w_tis).sum() / denom).detach().item())
        return loss, {
            "loss_div": round(float(loss.detach().item()), 5),
            "div_l2_mean": round(mean_div, 5),
        }


def compute_sb_lowpass_kinetic_loss(
    c1_hat: torch.Tensor,
    d_dry: torch.Tensor,
    c1_real_ref: torch.Tensor,
    tau_gate: torch.Tensor,
    velocities: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Wave-5 Low-Pass Kinetic & `16x16` Dry-Mass Transport Anchor (`L_SB-LP`, zero heuristic bias).

    1. Straightens `2-NFE` bridge path via velocity consistency `0.20 * ||v_0 - v_1||_tau^2`.
    2. Anchors strictly coarse `16x16`-pooled total optical density `(C_H + C_E)` to the
       monotone quantile-mapped coarse `16x16` dry optical mass `P_16(D_dry)` without imposing
       any pixelwise `s_nuc` / `DoG` bias on `4-16 px` crypt walls or nuclei.
    """
    with _fp32_autocast_off(c1_hat, d_dry, c1_real_ref, tau_gate):
        tau = tau_gate.detach().float().clamp(0.0, 1.0)
        if tau.ndim == 3:
            tau = tau.unsqueeze(1)

        # 1. Velocity kinetic straightness across multi-step trajectory
        if velocities is not None and len(velocities) >= 2:
            v0 = velocities[0].float()
            v1 = velocities[-1].float()
            kin_denom = (tau.sum() * float(v0.shape[1])).clamp(min=1.0)
            l_kin = ((v0 - v1).pow(2) * tau).sum() / kin_denom
        else:
            l_kin = c1_hat.float().sum() * 0.0

        # 2. Coarse 16x16 low-pass macro optical-mass conservation
        bsz, _, h, w = c1_hat.shape
        k_lp = min(16, h, w)
        if k_lp >= 4:
            pred_tot = (c1_hat[:, 0:1].float() + c1_hat[:, 1:2].float()) * tau
            dry_f = d_dry.detach().float() * tau
            real_tot = (c1_real_ref[:, 0:1].detach().float() + c1_real_ref[:, 1:2].detach().float())

            p_lp = F.avg_pool2d(pred_tot, kernel_size=k_lp, stride=k_lp)
            d_lp = F.avg_pool2d(dry_f, kernel_size=k_lp, stride=k_lp)
            t_lp = F.avg_pool2d(tau, kernel_size=k_lp, stride=k_lp)
            r_lp = F.avg_pool2d(real_tot, kernel_size=k_lp, stride=k_lp)

            sel_x = t_lp > 0.35
            sel_r = r_lp > 0.12
            if int(sel_x.sum().item()) >= 8 and int(sel_r.sum().item()) >= 8:
                # Affine robust matching of coarse dry mass to real coarse H&E total OD
                dv = d_lp[sel_x]
                rv = r_lp[sel_r]
                d_mu, d_sd = dv.mean(), dv.std(unbiased=False).clamp(min=1e-3)
                r_mu, r_sd = rv.mean(), rv.std(unbiased=False).clamp(min=1e-3)
                d_tgt = ((d_lp - d_mu) * (r_sd / d_sd).clamp(0.25, 4.0) + r_mu).clamp(0.05, 2.20).detach()
                w_lp = sel_x.float()
                l_lp = ((p_lp - d_tgt).pow(2) * w_lp).sum() / w_lp.sum().clamp(min=1.0)
            else:
                l_lp = c1_hat.float().sum() * 0.0
        else:
            l_lp = c1_hat.float().sum() * 0.0

        total = 0.20 * l_kin + 0.35 * l_lp
        return total, {
            "loss_sb_kin": round(float(l_kin.detach().item()), 5),
            "loss_sb_lp": round(float(l_lp.detach().item()), 5),
        }


def compute_gi_cytology_safety_loss(
    conc_pred: torch.Tensor,
    conc_real_ref: torch.Tensor,
    m_tissue: torch.Tensor,
    m_lumen_clean: torch.Tensor,
    mag: str = "10X",
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Lightweight Wave-5 GI Cytology & Anti-Worm Safety Floor (`w_gi`, `w_wri`) in FP32.

    1. Soft upper-tail dark-fold OD cap (`Q96..Q99.5` anchored to real H&E, `OPUS-CRIT-03`).
    2. Pure-Eosin upper-tail preservation (`Q92..Q99` of `relu(C_E - 1.5*C_H)`).
    3. Goblet mucin vacuole clearing (`eps_E = 0.035`, `eps_H = 0.060`).
    4. One-sided Frangi anti-worm safety hinge (`ReLU(WRI - 0.10)^2`, zero blur below `0.10`).
    """
    with _fp32_autocast_off(conc_pred, conc_real_ref, m_tissue, m_lumen_clean):
        ch_p = conc_pred[:, 0:1].float()
        ce_p = conc_pred[:, 1:2].float()
        ch_r = conc_real_ref[:, 0:1].detach().float()
        ce_r = conc_real_ref[:, 1:2].detach().float()
        mt = (m_tissue.detach().float() > 0.5).float()
        ml = m_lumen_clean.detach().float().clamp(0.0, 1.0)
        if mt.ndim == 3:
            mt = mt.unsqueeze(1)
        if ml.ndim == 3:
            ml = ml.unsqueeze(1)

        # Eroded interior tissue mask (5x5) so open glass never leaks gradient
        mt_in = (1.0 - F.max_pool2d(1.0 - mt, kernel_size=5, stride=1, padding=2)).clamp(0.0, 1.0)
        sel_p = mt_in > 0.5
        sel_r = (ch_r + ce_r) > 0.10

        def _band_mean(vals: torch.Tensor, q0: float, q1: float) -> torch.Tensor:
            if vals.numel() > 8192:
                vals = vals[:: max(1, vals.numel() // 8192)]
            sv = torch.sort(vals).values
            n = int(sv.numel())
            i0 = max(0, min(n - 1, int(math.floor(q0 * n))))
            i1 = max(i0 + 1, min(n, int(math.ceil(q1 * n))))
            return sv[i0:i1].mean()

        if int(sel_p.sum().item()) >= 64 and int(sel_r.sum().item()) >= 64:
            od_p = torch.sqrt(ch_p.pow(2) + ce_p.pow(2) + 1e-6)
            od_r = torch.sqrt(ch_r.pow(2) + ce_r.pow(2) + 1e-6)
            fold_cap = _band_mean(od_r[sel_r], 0.96, 0.995).clamp(min=1.05, max=2.10).detach() * 1.05
            l_fold = (F.relu(od_p - fold_cap).pow(2) * mt_in).sum() / mt_in.sum().clamp(min=1.0)

            eos_p = _band_mean(F.relu(ce_p - 1.5 * ch_p)[sel_p], 0.92, 0.99)
            eos_r = _band_mean(F.relu(ce_r - 1.5 * ch_r)[sel_r], 0.92, 0.99).clamp(min=0.08).detach()
            l_eos = F.relu((torch.log(eos_p + 1e-4) - torch.log(eos_r + 1e-4)).abs() - 0.10)
        else:
            l_fold = ch_p.sum() * 0.0
            l_eos = ch_p.sum() * 0.0

        # Goblet mucin vacuole clearing (zero Eosin bleed > 0.035)
        l_gob = ((F.relu(ce_p - 0.035) + 0.5 * F.relu(ch_p - 0.060)) * ml).sum() / (ml.sum() + 32.0)

        # One-sided Frangi anti-worm safety hinge (active only when WRI > 0.10)
        sigmas = (1.5, 2.5, 3.5) if normalize_mag(mag) == "10X" else (2.0, 3.2, 4.5)
        wri_max = torch.zeros_like(ch_p)
        for sig in sigmas:
            u_s = _gaussian_blur_2d(ch_p, sigma=sig)
            lam1, lam2, _, _ = compute_2d_hessian_eigenvalues(u_s, sigma=sig)
            neg_lam1 = F.relu(-lam1)
            rb = lam2 / (neg_lam1 + 0.02)
            aniso = torch.exp(-(rb * rb) / 0.50)
            s_sq = lam1 * lam1 + lam2 * lam2
            struct_strength = 1.0 - torch.exp(-s_sq / (2.0 * 0.12 * 0.12))
            frangi_s = torch.sigmoid((-lam1 - 0.010) / 0.012) * aniso * struct_strength
            wri_max = torch.maximum(wri_max, frangi_s)
        tis_sum = mt_in.sum()
        if float(tis_sum.item()) >= 32.0:
            wri_mean = (wri_max * mt_in).sum() / tis_sum.clamp(min=1.0)
            l_wri = F.relu(wri_mean - 0.10).pow(2)
        else:
            wri_mean = ch_p.sum() * 0.0
            l_wri = ch_p.sum() * 0.0

        total = 1.0 * l_fold + 0.6 * l_eos + 0.8 * l_gob
        return total, l_wri, {
            "loss_gi_safety": round(float(total.detach().item()), 5),
            "loss_gi_wri_hinge": round(float(l_wri.detach().item()), 5),
            "gi_wri": round(float(wri_mean.detach().item()), 5),
        }


class OptionalOpenPFMSWDLoss(nn.Module):
    """Optional frozen open-PFM feature-token Sliced Wasserstein alignment (`LAW-04` compliant).

    Accepts strictly open pathology foundation teachers (`kaiko_vitb8`, `ctranspath`); rejects
    any non-allowlisted external evaluation judge so held-out evaluation remains 100% sealed.
    """

    def __init__(
        self,
        teacher: Optional[nn.Module] = None,
        teacher_name: str = "kaiko_vitb8",
        num_projections: int = 32,
    ) -> None:
        super().__init__()
        clean_name = str(teacher_name).strip().lower()
        if teacher is not None and clean_name not in ALLOWED_OPEN_PFM_TEACHERS:
            raise ValueError(
                f"LAW-04 violation: teacher_name={teacher_name!r} not in allowed open PFMs {ALLOWED_OPEN_PFM_TEACHERS}"
            )
        self.teacher_name = clean_name
        self.teacher = teacher
        self.num_projections = max(8, int(num_projections))
        if self.teacher is not None:
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def forward(self, pred_rgb_01: torch.Tensor, tgt_rgb_01: torch.Tensor) -> torch.Tensor:
        if self.teacher is None:
            return pred_rgb_01.float().sum() * 0.0
        with _fp32_autocast_off(pred_rgb_01, tgt_rgb_01):
            feat_p = self.teacher(pred_rgb_01.float())
            with torch.no_grad():
                feat_t = self.teacher(tgt_rgb_01.detach().float())
            if isinstance(feat_p, dict):
                feat_p = next(iter(feat_p.values()))
            if isinstance(feat_t, dict):
                feat_t = next(iter(feat_t.values()))
            fp = feat_p.float().reshape(-1, feat_p.shape[-1])
            ft = feat_t.detach().float().reshape(-1, feat_t.shape[-1])
            d_feat = fp.shape[-1]
            gen = torch.Generator(device="cpu")
            gen.manual_seed(7001)
            dirs = torch.randn((d_feat, self.num_projections), generator=gen, dtype=torch.float32).to(fp.device)
            dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
            sp = torch.sort(fp @ dirs, dim=0).values.t().unsqueeze(0)
            st = torch.sort(ft @ dirs, dim=0).values.t().unsqueeze(0)
            q_len = max(4, min(sp.shape[-1], st.shape[-1]))
            if sp.shape[-1] != q_len:
                sp = F.interpolate(sp, size=q_len, mode="linear", align_corners=False)
            if st.shape[-1] != q_len:
                st = F.interpolate(st, size=q_len, mode="linear", align_corners=False)
            return F.smooth_l1_loss(sp, st.detach(), beta=0.05)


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
    cal_weight: float = 0.40,
    var_equiv_weight: float = 0.15,
    mc_var_a: Optional[torch.Tensor] = None,
    mc_var_b: Optional[torch.Tensor] = None,
    base_var_a: Optional[torch.Tensor] = None,
    base_var_b: Optional[torch.Tensor] = None,
    mc_cal_weight: float = 0.65,
    base_dominance_weight: float = 0.50,
    mc_floor_weight: float = 0.40,
    beta_nll: float = 0.50,
    num_mc_samples: int = 2,
    border_margin_px: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-View Physical Overlap Equivariance & Decoupled Posterior Calibration (`L_mvo`) in FP32.

    Warps view A's posterior OD mean `mu_a`, epistemic variance `var_a`, and trajectory gate
    `tau_a` into view B's frame using exact `3x3` homography `H_a_to_b` (`AGENTS.md` Invariant #1):
    1. `L_mvo_mean`: Variance-debiased cross-view mean OD equivariance subtracting finite-K MC
       sampling floor `(mc_var_a_w + mc_var_b) / K` so `L_mvo_mean` never crushes stochastic spread.
    2. `L_mvo_cal`: Decoupled `beta-NLL` (`beta=0.5`, Seitzer et al. ICLR 2022) directly on
       stochastic `mc_var` + MC dispersion floor hinge + detached-MC residual calibration for
       `base_var_od` with `base_var <= 1.25 * mc_var` dominance cap (prevents 84x variance collapse).
    """
    with _fp32_autocast_off(mu_a, var_a, tau_a, mu_b, var_b, tau_b, H_a_to_b):
        mu_af = mu_a.float()
        var_af = var_a.float().clamp(min=0.0)
        tau_af = tau_a.detach().float().clamp(0.0, 1.0)
        mu_bf = mu_b.float()
        var_bf = var_b.float().clamp(min=0.0)
        tau_bf = tau_b.detach().float().clamp(0.0, 1.0)

        out_hw = (mu_bf.shape[-2], mu_bf.shape[-1])
        margin = float(max(1.0, min(border_margin_px, 0.25 * float(min(out_hw)))))
        mu_a_w, valid_w = warp_perspective_3x3_torch(mu_af, H_a_to_b, out_hw=out_hw, border_margin_px=margin)
        var_a_w, _ = warp_perspective_3x3_torch(var_af, H_a_to_b, out_hw=out_hw, border_margin_px=margin)
        tau_a_w, _ = warp_perspective_3x3_torch(tau_af, H_a_to_b, out_hw=out_hw, border_margin_px=margin)

        m_ov = (valid_w * tau_a_w.clamp(0.0, 1.0) * tau_bf).detach()
        ov_sum = m_ov.sum()
        valid_frac = float(m_ov.mean().item())

        if float(ov_sum.item()) < 8.0:
            zero = (mu_af.sum() + var_af.sum() + mu_bf.sum() + var_bf.sum()) * 0.0
            return zero, {
                "loss_mvo": 0.0,
                "loss_mvo_mean": 0.0,
                "loss_mvo_cal": 0.0,
                "loss_mvo_mc_cal": 0.0,
                "mvo_valid_frac": round(valid_frac, 5),
                "mvo_od_mae": 0.0,
                "mvo_mean_var": 0.0,
                "mvo_mc_var_share": 0.0,
            }

        c_dim = float(mu_bf.shape[1])
        denom = (ov_sum * c_dim).clamp(min=1.0)

        # Pre-warp MC variance when provided (needed for finite-K mean debiasing & decoupled beta-NLL)
        mc_aw: Optional[torch.Tensor] = None
        mc_bf_t: Optional[torch.Tensor] = None
        if mc_var_a is not None and mc_var_b is not None:
            mc_aw, _ = warp_perspective_3x3_torch(
                mc_var_a.float().clamp(min=0.0), H_a_to_b, out_hw=out_hw, border_margin_px=margin
            )
            mc_bf_t = mc_var_b.float().clamp(min=0.0)

        # 1. Cross-view mean OD equivariance (finite-K variance-debiased Charbonnier)
        diff = mu_a_w - mu_bf
        if mc_aw is not None and mc_bf_t is not None:
            k_eff = float(max(2, int(num_mc_samples)))
            mc_floor_mean = (mc_aw.detach().clamp(min=0.0) + mc_bf_t.detach().clamp(min=0.0)) / k_eff
            delta_sys_sq = F.relu(diff * diff - mc_floor_mean)
            charb = torch.sqrt(delta_sys_sq + 1e-6)
        else:
            charb = torch.sqrt(diff * diff + 1e-6)
        l_mean = (charb * m_ov).sum() / denom

        # 2. Posterior contraction & decoupled heteroscedastic calibration against empirical error
        delta_sq_sg = diff.detach().pow(2)
        target_var = (delta_sq_sg + float(var_eps)).clamp(min=float(var_eps), max=4.0)

        # Cross-view epistemic variance equivariance (log scale)
        log_va = torch.log(var_a_w.clamp(min=0.0) + float(var_eps))
        log_vb = torch.log(var_bf + float(var_eps))
        l_var_eq = ((log_va - log_vb).abs() * m_ov).sum() / denom

        l_mc_cal = mu_af.new_tensor(0.0)
        mc_share = 0.0
        if mc_aw is not None and mc_bf_t is not None:
            mc_pair = (mc_aw.clamp(min=0.0) + mc_bf_t + float(var_eps)).clamp(min=float(var_eps), max=4.0)
            # Primary decoupled beta-NLL (beta=0.5, normalized to physiological OD variance ref 0.04
            # so relative pixel weighting matches Seitzer et al. ICLR 2022 while keeping O(1) scale)
            beta_exp = float(max(0.0, min(1.0, beta_nll)))
            beta_w = (mc_pair.detach() / 0.04).pow(beta_exp).clamp(0.15, 2.5)
            mc_beta_nll = 0.5 * beta_w * (target_var / mc_pair + torch.log(mc_pair) - 1.0 - torch.log(target_var))
            l_mc_nll = (mc_beta_nll * m_ov).sum() / denom
            # Minimum MC dispersion hinge prevents mc_var from collapsing on non-trivial error pixels
            l_mc_floor = (F.relu(0.35 * target_var.clamp(0.002, 0.12) - mc_pair) * m_ov).sum() / denom
            l_mc_cal = float(mc_cal_weight) * l_mc_nll + float(mc_floor_weight) * l_mc_floor

            if base_var_a is not None and base_var_b is not None:
                bv_aw, _ = warp_perspective_3x3_torch(
                    base_var_a.float().clamp(min=0.0), H_a_to_b, out_hw=out_hw, border_margin_px=margin
                )
                bv_bf = base_var_b.float().clamp(min=0.0)
                bv_pair = bv_aw.clamp(min=0.0) + bv_bf
                # Decoupled residual calibration: mc_pair is DETACHED here so base_var_od can NEVER
                # hijack mc_var's gradient shortcut, while capping base_var_od <= 1.25 * mc_var!
                v_tot_dec = (mc_pair.detach() + bv_pair).clamp(min=float(var_eps), max=4.0)
                nll_res = 0.5 * (target_var / v_tot_dec + torch.log(v_tot_dec) - 1.0 - torch.log(target_var))
                l_nll = (nll_res * m_ov).sum() / denom
                l_base_dom = (F.relu(bv_pair - 1.25 * mc_pair.detach()).pow(2) * m_ov).sum() / denom
                l_mc_cal = l_mc_cal + float(base_dominance_weight) * l_base_dom
            else:
                var_pair = (var_a_w.clamp(min=0.0) + var_bf + float(var_eps)).clamp(min=float(var_eps), max=4.0)
                nll_cal = 0.5 * (target_var / var_pair + torch.log(var_pair) - 1.0 - torch.log(target_var))
                l_nll = (nll_cal * m_ov).sum() / denom

            mc_mean = float((((0.5 * (mc_aw.detach() + mc_bf_t.detach())) * m_ov).sum() / denom).item())
            tot_mean = max(1e-8, float((((0.5 * (var_a_w.detach() + var_bf.detach())) * m_ov).sum() / denom).item()))
            mc_share = mc_mean / tot_mean
        else:
            var_pair = (var_a_w.clamp(min=0.0) + var_bf + float(var_eps)).clamp(min=float(var_eps), max=4.0)
            nll_cal = 0.5 * (target_var / var_pair + torch.log(var_pair) - 1.0 - torch.log(target_var))
            l_nll = (nll_cal * m_ov).sum() / denom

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
    """Unified FP32 Wave-4 Track A Loss Suite (UOT-CFM + Shortcut + 4-Scale SWD + Morph + Heme + L_mvo)."""

    def __init__(
        self,
        mag: str = "10X",
        ot_eps: float = 0.04,
        ot_tau: float = 0.30,
        ot_queue_size: int = 128,
        num_swd_projections: int = 32,
        w_vel: float = 1.10,
        w_shortcut: float = 0.60,
        w_mvo: float = 0.85,
        w_od_dist: float = 2.80,
        w_morph: float = 1.60,
        w_heme: float = 1.50,
        w_macro: float = 1.00,
        w_glass_stray: float = 2.00,
        w_pfm: float = 0.0,
        pfm_teacher: Optional[nn.Module] = None,
        pfm_teacher_name: str = "kaiko_vitb8",
    ) -> None:
        super().__init__()
        self.mag = normalize_mag(mag)
        self.coupler = UnbalancedSinkhornOTCoupler(
            eps=ot_eps,
            tau_ot=ot_tau,
            queue_size=ot_queue_size,
        )
        self.ms_csw = MultiScaleConvolutionalSWDLoss(num_projections=num_swd_projections, max_tokens=2048)
        self.pfm_swd = OptionalOpenPFMSWDLoss(
            teacher=pfm_teacher,
            teacher_name=pfm_teacher_name,
            num_projections=num_swd_projections,
        )

        self.w_vel = float(w_vel)
        self.w_shortcut = float(w_shortcut)
        self.w_mvo = float(w_mvo)
        self.w_od_dist = float(w_od_dist)
        self.w_morph = float(w_morph)
        self.w_heme = float(w_heme)
        self.w_macro = float(w_macro)
        self.w_glass_stray = float(w_glass_stray)
        self.w_pfm = float(w_pfm if pfm_teacher is not None else 0.0)

        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("_lap_k", lap, persistent=False)
        angles = torch.arange(16, dtype=torch.float32) * (math.pi / 16.0)
        theta_2d = torch.stack([torch.cos(angles), torch.sin(angles)], dim=0)  # (2, 16)
        self.register_buffer("_theta_2d_swd", theta_2d, persistent=False)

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

    def _tissue_od_quantile_loss(
        self,
        c1_hat: torch.Tensor,
        c1_target: torch.Tensor,
        m_tissue: torch.Tensor,
        m_lumen_clean: torch.Tensor,
    ) -> torch.Tensor:
        """Joint 2D `(C_H, C_E)` 16-angle Sliced Wasserstein + marginal 32-quantile OD alignment."""
        ch_p = c1_hat[:, 0:1].float()
        ce_p = c1_hat[:, 1:2].float()
        ch_t = c1_target[:, 0:1].detach().float()
        ce_t = c1_target[:, 1:2].detach().float()

        sel_p = (m_tissue.detach().float() > 0.5) & (m_lumen_clean.detach().float() < 0.5)
        sel_t = (ch_t + ce_t) > 0.08

        if int(sel_p.sum().item()) >= 32 and int(sel_t.sum().item()) >= 32:
            q_probs = torch.linspace(0.02, 0.99, steps=32, device=ch_p.device, dtype=torch.float32)

            def _q32_cols(mat: torch.Tensor) -> torch.Tensor:
                if mat.shape[0] > 8192:
                    mat = mat[:: max(1, mat.shape[0] // 8192)]
                sv = torch.sort(mat, dim=0).values
                n_v = sv.shape[0]
                idx_f = q_probs * float(max(1, n_v - 1))
                i0 = idx_f.floor().long().clamp(0, n_v - 1)
                i1 = (i0 + 1).clamp(0, n_v - 1)
                frac = (idx_f - i0.float()).unsqueeze(1)
                return sv[i0] * (1.0 - frac) + sv[i1] * frac

            pts_p = torch.stack([ch_p[sel_p], ce_p[sel_p]], dim=1)  # (N_p, 2)
            pts_t = torch.stack([ch_t[sel_t], ce_t[sel_t]], dim=1)  # (N_t, 2)

            # Marginal quantiles on (C_H, C_E) + 16-angle 2D joint chromophore-cloud SWD
            q_marg_p = _q32_cols(pts_p)
            q_marg_t = _q32_cols(pts_t)
            l_h = (q_marg_p[:, 0] - q_marg_t[:, 0]).abs().mean()
            l_e = (q_marg_p[:, 1] - q_marg_t[:, 1]).abs().mean()

            theta = self._theta_2d_swd.to(device=pts_p.device, dtype=torch.float32)
            proj_p = pts_p @ theta  # (N_p, 16)
            proj_t = pts_t @ theta  # (N_t, 16)
            l_2d_swd = (_q32_cols(proj_p) - _q32_cols(proj_t)).abs().mean()

            # Whole-tissue rose-pink Eosin mean anchor (prevents white gaps from diluting C_E)
            all_tis_p = m_tissue.detach().float() > 0.5
            l_ce_sheet = (
                (ce_p[all_tis_p].mean() - ce_t[sel_t].mean()).abs()
                if int(all_tis_p.sum().item()) >= 32
                else ch_p.sum() * 0.0
            )
            return l_h + 1.25 * l_e + 1.35 * l_2d_swd + 0.65 * l_ce_sheet
        return (ch_p.mean() - ch_t.mean()).abs() + (ce_p.mean() - ce_t.mean()).abs()

    @staticmethod
    def _macro_gland_envelope_loss(
        c1_hat: torch.Tensor,
        c0_dry: torch.Tensor,
        m_tissue: torch.Tensor,
        d_dry: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        k_env = min(16, int(c1_hat.shape[-2]), int(c1_hat.shape[-1]))
        if k_env < 4:
            return c1_hat.float().sum() * 0.0
        st_env = max(1, k_env // 2)
        mt = m_tissue.detach().float()
        pred_dens = (0.55 * c1_hat[:, 0:1].float() + 0.45 * c1_hat[:, 1:2].float()) * mt
        if d_dry is not None:
            src_dens = d_dry.detach().float() * mt
        else:
            src_dens = (0.55 * c0_dry[:, 0:1].detach().float() + 0.45 * c0_dry[:, 1:2].detach().float()) * mt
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

        # 3x3-eroded interior masks so tissue-to-glass step edges don't dominate Laplacian RMS,
        # while measuring prediction over full interior tissue so vacuole-rim cliffs cannot bypass
        # the upper LapVar ceiling (<= 1.35x real H&E LapVar -> <= 1.16x RMS).
        mp_full = (m_tissue.detach().float() > 0.5).float()
        mp_full_in = (1.0 - F.max_pool2d(1.0 - mp_full, 3, stride=1, padding=1)).clamp(0.0, 1.0)
        mt_in = (1.0 - F.max_pool2d(1.0 - mt_bin, 3, stride=1, padding=1)).clamp(0.0, 1.0)
        if float(mp_full_in.sum().item()) < 32.0:
            mp_full_in = mp_full
        if float(mt_in.sum().item()) < 32.0:
            mt_in = mt_bin

        lap_k = self._lap_k.to(device=ch_p.device, dtype=torch.float32)

        lap_p = F.conv2d(F.pad(ch_p, (1, 1, 1, 1), mode="reflect"), lap_k)
        lap_t = F.conv2d(F.pad(ch_t, (1, 1, 1, 1), mode="reflect"), lap_k)
        lap_rms_p = torch.sqrt((lap_p.pow(2) * mp_full_in).sum() / mp_full_in.sum().clamp(min=1.0) + 1e-6)
        lap_rms_t = torch.sqrt((lap_t.pow(2) * mt_in).sum() / mt_in.sum().clamp(min=1.0) + 1e-6).detach()

        lap_tot_p_m = F.conv2d(F.pad(ch_p + ce_p, (1, 1, 1, 1), mode="reflect"), lap_k)
        lap_tot_t_m = F.conv2d(F.pad(ch_t + ce_t, (1, 1, 1, 1), mode="reflect"), lap_k)
        lap_tot_rms_p = torch.sqrt((lap_tot_p_m.pow(2) * mp_full_in).sum() / mp_full_in.sum().clamp(min=1.0) + 1e-6)
        lap_tot_rms_t = torch.sqrt((lap_tot_t_m.pow(2) * mt_in).sum() / mt_in.sum().clamp(min=1.0) + 1e-6).detach()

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

        # Two-sided asymmetric LapVar ceiling: gently lifts blur below 0.85x RMS while strongly
        # penalizing over-sharpened violet rims above 1.16x RMS (= 1.35x LapVar)!
        log_r_h = torch.log(lap_rms_p + 1e-4) - torch.log(lap_rms_t + 1e-4)
        log_r_tot = torch.log(lap_tot_rms_p + 1e-4) - torch.log(lap_tot_rms_t + 1e-4)
        l_lap_lo = 0.45 * F.relu(-log_r_h - 0.15)
        l_lap_hi = 2.20 * F.relu(log_r_h - 0.14) + 4.00 * F.relu(log_r_h - 0.22).pow(2)
        l_lap_tot_hi = 1.80 * F.relu(log_r_tot - 0.15) + 3.00 * F.relu(log_r_tot - 0.24).pow(2)

        l_gap = F.relu((torch.log(gap_hp + 1e-4) - torch.log(gap_ht.detach() + 1e-4)).abs() - 0.08)
        l_std_h = F.relu((torch.log(std_hp + 1e-4) - torch.log(std_ht.detach() + 1e-4)).abs() - 0.08)
        l_std_e = F.relu((torch.log(std_ep + 1e-4) - torch.log(std_et.detach() + 1e-4)).abs() - 0.08)
        l_hdom = F.relu((hdom_p - hdom_t).abs() - 0.05)
        return l_lap_lo + l_lap_hi + l_lap_tot_hi + 0.55 * l_gap + 0.40 * l_std_h + 0.45 * l_std_e + 0.65 * l_hdom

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
        m_rbc: Optional[torch.Tensor] = None,
        delta_heme: Optional[torch.Tensor] = None,
        tau_rollout: Optional[torch.Tensor] = None,
        s_nuc_rollout: Optional[torch.Tensor] = None,
        d_dry_rollout: Optional[torch.Tensor] = None,
        m_rbc_rollout: Optional[torch.Tensor] = None,
        delta_heme_rollout: Optional[torch.Tensor] = None,
        tgt_rgb_01: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute full Wave-4 Track A training step loss strictly in FP32."""
        with _fp32_autocast_off(v_gated, v_target, c1_hat, c1_target, pred_01, c1_rollout, c1_nfe1):
            l_vel = self._weighted_charbonnier(v_gated, v_target, sample_weights=ot_weights, eps=1e-3)

            # Supervise distribution/2D-morphology/sharpness directly on the true t=0->1 nfe rollout
            # (zero c_t leakage!) when provided; fallback to c1_hat for unit-test backward compat.
            if c1_rollout is not None:
                c_dist = c1_rollout.float()
                mt_dist = m_tissue_rollout.float() if m_tissue_rollout is not None else m_tissue.float()[: c_dist.shape[0]]
                ml_dist = m_lumen_rollout.float() if m_lumen_rollout is not None else m_lumen_clean.float()[: c_dist.shape[0]]
                c0_mac = c0_dry_rollout.float() if c0_dry_rollout is not None else c0_dry.float()[: c_dist.shape[0]]
                tau_dist = (
                    tau_rollout.float()
                    if tau_rollout is not None
                    else (mt_dist * (1.0 - ml_dist)).clamp(0.0, 1.0)
                )
                dist_scale = 1.0
            else:
                c_dist = c1_hat.float()
                mt_dist = m_tissue.float()
                ml_dist = m_lumen_clean.float()
                c0_mac = c0_dry.float()
                tau_dist = (mt_dist * (1.0 - ml_dist)).clamp(0.0, 1.0)
                dist_scale = float(t.detach().float().pow(2).mean().clamp(0.05, 1.0).item())

            # Exclude clean goblet vacuoles & crypt lumens from Patch-SWD tissue mask so SWD never
            # pulls stain back into unstained mucin vacuoles!
            mt_non_lumen = (mt_dist * (1.0 - ml_dist)).clamp(0.0, 1.0)
            l_mscsw = self.ms_csw(c_dist, c1_target, m_tissue_pred=mt_non_lumen)
            l_od_qm = self._tissue_od_quantile_loss(c_dist, c1_target, mt_dist, ml_dist)
            l_od_sharp = self._od_contrast_sharpness_loss(c_dist, c1_target, mt_dist, ml_dist)
            l_od_dist = 0.95 * l_mscsw + 0.70 * l_od_qm + 0.30 * l_od_sharp

            # Anti-worm 2D Hessian blob isotropy & continuous rose-pink stromal Eosin floor
            l_morph, morph_metrics = compute_anti_worm_morphology_loss(
                c_dist, c1_target, tau_gate=tau_dist, s_nuc=s_nuc_rollout, mag=self.mag
            )

            # Intrinsic hemoglobin Q-band exclusion loss on un-routed raw predictions & rollouts
            l_heme_raw = compute_heme_exclusion_loss(c1_raw, delta_heme=delta_heme, m_rbc=m_rbc)
            if c1_rollout is not None and m_rbc_rollout is not None and delta_heme_rollout is not None:
                l_heme_roll = compute_heme_exclusion_loss(
                    c1_rollout, delta_heme=delta_heme_rollout, m_rbc=m_rbc_rollout
                )
                l_heme = 0.65 * l_heme_raw + 0.35 * l_heme_roll
            else:
                l_heme = l_heme_raw

            # Anti-collapse anchor on nfe=1 trajectory so d=1.0 can never collapse to zero
            if c1_nfe1 is not None:
                mt_1 = m_tissue_nfe1.float() if m_tissue_nfe1 is not None else m_tissue.float()[: c1_nfe1.shape[0]]
                ml_1 = m_lumen_nfe1.float() if m_lumen_nfe1 is not None else m_lumen_clean.float()[: c1_nfe1.shape[0]]
                l_nfe1_anchor = (
                    0.50 * self._tissue_od_quantile_loss(c1_nfe1, c1_target, mt_1, ml_1)
                    + 0.35 * self._od_contrast_sharpness_loss(c1_nfe1, c1_target, mt_1, ml_1)
                )
            else:
                l_nfe1_anchor = v_gated.float().sum() * 0.0

            l_macro = self._macro_gland_envelope_loss(c_dist, c0_mac, mt_non_lumen, d_dry=d_dry_rollout)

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

            if self.w_pfm > 0.0 and tgt_rgb_01 is not None and self.pfm_swd.teacher is not None:
                l_pfm = self.pfm_swd(pred_01, tgt_rgb_01)
            else:
                l_pfm = v_gated.float().sum() * 0.0

            total = (
                self.w_vel * l_vel
                + self.w_shortcut * l_sc
                + dist_scale * self.w_od_dist * l_od_dist
                + 0.35 * l_nfe1_anchor
                + dist_scale * self.w_morph * l_morph
                + self.w_heme * l_heme
                + self.w_macro * l_macro
                + self.w_glass_stray * l_gl_sl
                + self.w_mvo * l_mvo_val
                + self.w_pfm * l_pfm
            )

            metrics: Dict[str, float] = {
                "loss_total": round(float(total.detach().item()), 5),
                "loss_vel_uot": round(float(l_vel.detach().item()), 5),
                "loss_shortcut": round(float(l_sc.detach().item()), 5),
                "loss_ms_csw": round(float(l_mscsw.detach().item()), 5),
                "loss_od_qm": round(float(l_od_qm.detach().item()), 5),
                "loss_od_sharp": round(float(l_od_sharp.detach().item()), 5),
                "loss_morph": round(float(l_morph.detach().item()), 5),
                "loss_morph_ridge": morph_metrics["loss_morph_ridge"],
                "loss_morph_wri": morph_metrics["loss_morph_wri"],
                "loss_morph_stroma": morph_metrics["loss_morph_stroma"],
                "loss_heme": round(float(l_heme.detach().item()), 5),
                "loss_macro_env": round(float(l_macro.detach().item()), 5),
                "loss_glass_lumen": gl_metrics["loss_glass_lumen"],
                "loss_stray_light": gl_metrics["loss_stray_light"],
                "loss_mvo": round(float(l_mvo_val.detach().item()), 5),
                "loss_pfm": round(float(l_pfm.detach().item()), 5),
            }
            if mvo_metrics:
                metrics.update(mvo_metrics)
            return total, metrics

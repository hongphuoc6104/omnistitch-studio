"""FP32-locked shift-tolerant, anti-zebra & Unbalanced OT loss suite for Slot A (`@trainer-1`).

All loss computations run strictly in `float32` (`torch.amp.autocast(..., enabled=False)`,
`CASE-035`) and enforce:
1. `UnbalancedSinkhornCoupler`: log-domain Unbalanced Sinkhorn OT coupling (`eps=0.04, tau=0.30`)
   with a 128-sample detached target feature queue for stable mini-batch flow matching.
2. Anti-Turing-Zebra losses (`#39`, `METHOD_SELECTION.md` §0.2 F7):
   - `MultiScaleConvolutionalSWDLoss` (`4x4, 8x8, 16x16` orthonormal 2D DCT/patch projections on
     `(C_H, C_E)` inside tissue, replacing permutation-invariant pointwise SWD).
   - `compute_hessian_blob_loss` (2D concave nuclear blob determinant penalty killing 1D stripes).
   - `compute_fft_focal_isotropy_loss` (translation-invariant focal log-spectrum + angular isotropy).
3. `compute_glass_and_lumen_loss`: clean slide glass `CTUMP_SLIDE_I0` & open crypt lumen lock.
4. `compute_serial_fuot_wavelet_loss`: strictly `.detach()`ed `g_pair(pair_iou)` confidence gate
   (`CASE-042/043`) + Haar `LL3/LL4` Huber + spatial local Fused Unbalanced Sinkhorn OT.
5. `FrozenOpenPathologyTeacher`: permanently `.eval()` frozen pathology backbone (`0` local network
   downloads when `allow_download=False` per `#29`) providing differentiable `DISTS` and `CCPL`.
6. `SlotALossSuite`: unified step losses for `BeerLambertUOTCFM` (`M2`) and `StegoDCLBeerLambert`
   (`M1`, including Hinge + Lazy R1 every 16 steps + LeCam-EMA regularization).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision import models as tv_models

from tools.vs_bench.data import STUDIO_ROOT, white_balance_he_and_chromatic_mask
from tools.vs_bench.metrics import COLAB_BT_RN50_CANDIDATES, DEFAULT_BT_RN50_WEIGHTS, LUNIT_BT_RN50_RELEASE_URL

from .models import CTUMP_SLIDE_I0, canonicalize_real_he_exterior_glass_fp32, deconvolve_ctump_od

__all__ = [
    "UnbalancedSinkhornCoupler",
    "MultiScaleConvolutionalSWDLoss",
    "compute_hessian_blob_loss",
    "compute_fft_focal_isotropy_loss",
    "compute_glass_and_lumen_loss",
    "compute_serial_fuot_wavelet_loss",
    "FrozenOpenPathologyTeacher",
    "SlotALossSuite",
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


def _gaussian_smooth_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(2.5 * sigma)))
    ksize = 2 * radius + 1
    coords = torch.arange(ksize, device=x.device, dtype=torch.float32) - float(radius)
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum().clamp(min=1e-8)
    c = x.shape[1]
    kh = g.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    kv = g.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kh, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), kv, groups=c)
    return out


class UnbalancedSinkhornCoupler(nn.Module):
    """Log-domain Unbalanced Sinkhorn OT coupler with detached historical target feature queue."""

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

    @staticmethod
    def _build_same_patient_matrix(
        pat_x: Optional[Union[Sequence[Any], torch.Tensor]],
        pat_y: Optional[Union[Sequence[Any], torch.Tensor]],
        bsz: int,
        m_live: int,
        device: torch.device,
    ) -> torch.Tensor:
        if pat_x is None or pat_y is None:
            if bsz == m_live:
                return torch.eye(bsz, device=device, dtype=torch.bool)
            return torch.zeros((bsz, m_live), device=device, dtype=torch.bool)
        if isinstance(pat_x, torch.Tensor) and isinstance(pat_y, torch.Tensor):
            return pat_x.reshape(-1, 1).to(device) == pat_y.reshape(1, -1).to(device)
        lx = [str(v) for v in pat_x]
        ly = [str(v) for v in pat_y]
        mat = [[lx[i] == ly[j] for j in range(min(m_live, len(ly)))] for i in range(min(bsz, len(lx)))]
        out = torch.zeros((bsz, m_live), device=device, dtype=torch.bool)
        if mat and mat[0]:
            out[: len(mat), : len(mat[0])] = torch.tensor(mat, device=device, dtype=torch.bool)
        return out

    @torch.no_grad()
    def couple_with_weights(
        self,
        x_feat: torch.Tensor,
        y_feat: torch.Tensor,
        rho_tis_x: torch.Tensor,
        rho_tis_y: torch.Tensor,
        rho_lum_x: torch.Tensor,
        rho_lum_y: torch.Tensor,
        pat_x: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        pat_y: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        pair_iou: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Solve log-domain Unbalanced Sinkhorn OT returning `(pi_idx, coupling_weights)`."""
        with _fp32_autocast_off(x_feat, y_feat):
            xf = F.normalize(x_feat.detach().float().reshape(x_feat.shape[0], -1), p=2, dim=1)
            yf = F.normalize(y_feat.detach().float().reshape(y_feat.shape[0], -1), p=2, dim=1)
            bsz, d_feat = xf.shape
            m_live = yf.shape[0]
            dev = xf.device

            if m_live <= 1:
                zeros_idx = torch.zeros((bsz,), device=dev, dtype=torch.long)
                ones_w = torch.ones((bsz,), device=dev, dtype=torch.float32)
                return zeros_idx, ones_w

            rtx = rho_tis_x.detach().float().reshape(bsz, 1).to(dev)
            rlx = rho_lum_x.detach().float().reshape(bsz, 1).to(dev)
            rty_live = rho_tis_y.detach().float().reshape(1, m_live).to(dev)
            rly_live = rho_lum_y.detach().float().reshape(1, m_live).to(dev)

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

            # Serial-section same-patient structural affinity bonus (-0.25 when pair_iou >= 0.45)
            same_pat = self._build_same_patient_matrix(pat_x, pat_y, bsz, m_live, dev)
            if pair_iou is not None:
                iou_t = pair_iou.detach().float().to(dev)
                if iou_t.ndim == 1:
                    n_d = min(bsz, m_live, iou_t.numel())
                    iou_mat = torch.zeros((bsz, m_live), device=dev, dtype=torch.float32)
                    diag_idx = torch.arange(n_d, device=dev)
                    iou_mat[diag_idx, diag_idx] = iou_t[:n_d]
                else:
                    iou_mat = iou_t[:bsz, :m_live]
                bonus_mask = same_pat & (iou_mat >= 0.45)
                cost[:, :m_live] = (cost[:, :m_live] - 0.25 * bonus_mask.float()).clamp(min=0.0)

            # Log-domain Unbalanced Sinkhorn dual iterations
            kappa = self.tau_ot / (self.tau_ot + self.eps)
            log_a = -math.log(float(max(1, bsz)))
            log_b = -math.log(float(max(1, m_tot)))
            u = torch.zeros((bsz, 1), device=dev, dtype=torch.float32)
            v = torch.zeros((1, m_tot), device=dev, dtype=torch.float32)

            for _ in range(self.n_iters):
                u = kappa * (log_a - torch.logsumexp((-cost + v) / self.eps, dim=1, keepdim=True))
                v = kappa * (log_b - torch.logsumexp((-cost + u) / self.eps, dim=0, keepdim=True))

            log_plan_live = (u + v[:, :m_live] - cost[:, :m_live]) / self.eps  # (B, M_live)

            # Diversity-preserving assignment across live batch targets (prevents 1-target collapse)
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
            chosen_log_p = log_plan_live.gather(1, pi_idx.unsqueeze(1)).squeeze(1)
            raw_w = torch.exp((chosen_log_p - chosen_log_p.max()).clamp(min=-10.0))
            weights = (raw_w / raw_w.mean().clamp(min=1e-6)).clamp(0.15, 2.5)

            self._push_queue(yf, rho_tis_y, rho_lum_y)
            return pi_idx, weights

    @torch.no_grad()
    def couple_minibatch(
        self,
        x_feat: torch.Tensor,
        y_feat: torch.Tensor,
        rho_tis_x: torch.Tensor,
        rho_tis_y: torch.Tensor,
        rho_lum_x: torch.Tensor,
        rho_lum_y: torch.Tensor,
        pat_x: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        pat_y: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        pair_iou: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pi_idx, _ = self.couple_with_weights(
            x_feat=x_feat,
            y_feat=y_feat,
            rho_tis_x=rho_tis_x,
            rho_tis_y=rho_tis_y,
            rho_lum_x=rho_lum_x,
            rho_lum_y=rho_lum_y,
            pat_x=pat_x,
            pat_y=pat_y,
            pair_iou=pair_iou,
        )
        return pi_idx

    def forward(
        self,
        x_feat: torch.Tensor,
        y_feat: torch.Tensor,
        rho_tis_x: torch.Tensor,
        rho_tis_y: torch.Tensor,
        rho_lum_x: torch.Tensor,
        rho_lum_y: torch.Tensor,
        pat_x: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        pat_y: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        pair_iou: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.couple_with_weights(
            x_feat=x_feat,
            y_feat=y_feat,
            rho_tis_x=rho_tis_x,
            rho_tis_y=rho_tis_y,
            rho_lum_x=rho_lum_x,
            rho_lum_y=rho_lum_y,
            pat_x=pat_x,
            pat_y=pat_y,
            pair_iou=pair_iou,
        )


def _make_2d_dct_projection_bank(
    num_projections: int,
    in_channels: int,
    patch_size: int,
    seed: int,
) -> torch.Tensor:
    """Build unit-norm 2D DCT-structured convolutional projection kernels `(K, C, P, P)`."""
    p = int(patch_size)
    n = torch.arange(p, dtype=torch.float32)
    k = torch.arange(p, dtype=torch.float32).unsqueeze(1)
    dct_1d = torch.cos(math.pi * (n + 0.5) * k / float(p))
    dct_1d[0] *= math.sqrt(1.0 / float(p))
    dct_1d[1:] *= math.sqrt(2.0 / float(p))

    basis_2d: List[torch.Tensor] = []
    for u in range(p):
        for v in range(p):
            b_uv = dct_1d[u][:, None] * dct_1d[v][None, :]
            basis_2d.append(b_uv)
    dct_bank = torch.stack(basis_2d, dim=0)  # (P*P, P, P)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    mix = torch.randn((num_projections, in_channels, p * p), generator=gen, dtype=torch.float32)
    kernels = torch.einsum("kcb,bhw->kchw", mix, dct_bank)
    norms = kernels.flatten(1).norm(p=2, dim=1).clamp(min=1e-8).view(-1, 1, 1, 1)
    return kernels / norms


class MultiScaleConvolutionalSWDLoss(nn.Module):
    """Multi-scale (`4x4, 8x8, 16x16`) DCT-Patch Sliced Wasserstein Distance on `(C_H, C_E)`.

    Breaks spatial permutation invariance of pointwise SWD (`#39` Zebra Stripes root cause) by
    matching 2D local neighborhood stain patterns inside tissue (`m_tissue > 0.35`) in FP32.
    """

    def __init__(self, num_projections: int = 64, max_tokens: int = 4096) -> None:
        super().__init__()
        self.num_projections = max(8, int(num_projections))
        self.max_tokens = max(64, int(max_tokens))
        self.scales = (4, 8, 16)

        self.register_buffer(
            "bank_4",
            _make_2d_dct_projection_bank(self.num_projections, 2, 4, seed=4001),
            persistent=False,
        )
        self.register_buffer(
            "bank_8",
            _make_2d_dct_projection_bank(self.num_projections, 2, 8, seed=8001),
            persistent=False,
        )
        self.register_buffer(
            "bank_16",
            _make_2d_dct_projection_bank(self.num_projections, 2, 16, seed=16001),
            persistent=False,
        )

    def _select_tokens(self, proj_map: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        # proj_map: (B, K, H_s, W_s), mask_bool: (B, 1, H_s, W_s)
        bsz, k_proj, hs, ws = proj_map.shape
        flat = proj_map.permute(0, 2, 3, 1).reshape(bsz * hs * ws, k_proj)
        sel = mask_bool.reshape(bsz * hs * ws)
        if int(sel.sum().item()) >= 16:
            tokens = flat[sel]
        else:
            tokens = flat
        if tokens.shape[0] > self.max_tokens:
            stride = max(1, tokens.shape[0] // self.max_tokens)
            tokens = tokens[::stride][: self.max_tokens]
        return tokens  # (N_tok, K)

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
            if m_tissue_pred is None:
                mp = (cp.detach().sum(dim=1, keepdim=True) > 0.03).float()
            else:
                mp = m_tissue_pred.detach().float()
                if mp.ndim == 3:
                    mp = mp.unsqueeze(1)

            if m_tissue_tgt is None:
                mt = (ct.detach().sum(dim=1, keepdim=True) > 0.03).float()
                if float((mt > 0.35).float().mean().item()) < 0.02:
                    mt = mp
            else:
                mt = m_tissue_tgt.detach().float()
                if mt.ndim == 3:
                    mt = mt.unsqueeze(1)

            banks = (self.bank_4, self.bank_8, self.bank_16)
            scale_losses: List[torch.Tensor] = []

            for ksize, bank in zip(self.scales, banks):
                stride = max(1, ksize // 2)
                pad_l = ksize // 2
                pad_r = ksize - 1 - pad_l
                w_proj = bank.to(device=cp.device, dtype=torch.float32)

                cp_pad = F.pad(cp, (pad_l, pad_r, pad_l, pad_r), mode="replicate")
                ct_pad = F.pad(ct, (pad_l, pad_r, pad_l, pad_r), mode="replicate")
                proj_p = F.conv2d(cp_pad, w_proj, stride=stride)
                proj_t = F.conv2d(ct_pad, w_proj, stride=stride)

                mp_s = F.interpolate(mp, size=(proj_p.shape[-2], proj_p.shape[-1]), mode="area") > 0.35
                mt_s = F.interpolate(mt, size=(proj_t.shape[-2], proj_t.shape[-1]), mode="area") > 0.35

                tok_p = self._select_tokens(proj_p, mp_s)  # (Np, K)
                tok_t = self._select_tokens(proj_t, mt_s)  # (Nt, K)

                sort_p = torch.sort(tok_p, dim=0).values.t().unsqueeze(0)  # (1, K, Np)
                sort_t = torch.sort(tok_t, dim=0).values.t().unsqueeze(0)  # (1, K, Nt)

                q_len = min(self.max_tokens, max(32, min(sort_p.shape[-1], sort_t.shape[-1])))
                if sort_p.shape[-1] != q_len:
                    sort_p = F.interpolate(sort_p, size=q_len, mode="linear", align_corners=False)
                if sort_t.shape[-1] != q_len:
                    sort_t = F.interpolate(sort_t, size=q_len, mode="linear", align_corners=False)

                swd_k = F.smooth_l1_loss(sort_p, sort_t.detach(), beta=0.04)
                scale_losses.append(swd_k)

            return sum(scale_losses) / float(len(scale_losses))


def compute_hessian_blob_loss(
    c_h: torch.Tensor,
    m_tissue: torch.Tensor,
    sigma: float = 2.0,
    tau_h: float = 0.015,
) -> torch.Tensor:
    """Reward 2D round concave nuclear maxima (`det(H) > 0, tr(H) < 0`) & penalize 1D stripes (`det(H) == 0`)."""
    with _fp32_autocast_off(c_h, m_tissue):
        ch = c_h.float()
        if ch.ndim == 3:
            ch = ch.unsqueeze(1)
        mt = m_tissue.detach().float()
        if mt.ndim == 3:
            mt = mt.unsqueeze(1)

        u = _gaussian_smooth_2d(ch, sigma=float(sigma))
        up = F.pad(u, (1, 1, 1, 1), mode="replicate")

        s2 = float(sigma * sigma)
        hxx = s2 * (up[:, :, 1:-1, 2:] - 2.0 * up[:, :, 1:-1, 1:-1] + up[:, :, 1:-1, :-2])
        hyy = s2 * (up[:, :, 2:, 1:-1] - 2.0 * up[:, :, 1:-1, 1:-1] + up[:, :, :-2, 1:-1])
        hxy = (0.25 * s2) * (
            up[:, :, 2:, 2:] - up[:, :, 2:, :-2] - up[:, :, :-2, 2:] + up[:, :, :-2, :-2]
        )

        det_h = hxx * hyy - hxy * hxy
        concave_gate = torch.sigmoid(-(hxx + hyy) / 0.01)
        blob_score = det_h * concave_gate

        with torch.no_grad():
            tis_sel = mt > 0.35
            if int(tis_sel.sum().item()) >= 32:
                vals = u.detach()[tis_sel]
                if vals.numel() > 32768:
                    vals = vals[:: max(1, vals.numel() // 32768)]
                thresh = torch.quantile(vals, 0.65)
                omega_nuc = tis_sel & (u.detach() >= thresh)
                if int(omega_nuc.sum().item()) < 8:
                    omega_nuc = tis_sel
            else:
                omega_nuc = torch.ones_like(tis_sel, dtype=torch.bool)

        pen = F.relu(float(tau_h) - blob_score)
        return pen[omega_nuc].mean()


def compute_fft_focal_isotropy_loss(
    pred_01: torch.Tensor,
    target_01: torch.Tensor,
    m_tissue: torch.Tensor,
) -> torch.Tensor:
    """Compute FP32 translation-invariant 2D-FFT Focal Frequency loss + angular spectral isotropy penalty."""
    with _fp32_autocast_off(pred_01, target_01, m_tissue):
        p = _ensure_rgb_01(pred_01)
        t = _ensure_rgb_01(target_01).to(p.device)
        if t.shape[-2:] != p.shape[-2:]:
            t = F.interpolate(t, size=p.shape[-2:], mode="bilinear", align_corners=False)

        _, _, h, w = p.shape
        wy = torch.hann_window(h, periodic=False, device=p.device, dtype=torch.float32)
        wx = torch.hann_window(w, periodic=False, device=p.device, dtype=torch.float32)
        win = (wy[:, None] * wx[None, :]).view(1, 1, h, w).clamp(min=0.05)

        # Center around slide white so glass borders contribute zero boundary jump
        i0 = torch.tensor(CTUMP_SLIDE_I0, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
        od_p = (i0 - p).clamp(min=-0.1, max=1.0) * win
        od_t = (i0 - t.detach()).clamp(min=-0.1, max=1.0) * win

        fp = torch.fft.rfft2(od_p, norm="ortho")
        ft = torch.fft.rfft2(od_t, norm="ortho")

        amp_p = torch.log1p(torch.sqrt(fp.real * fp.real + fp.imag * fp.imag + 1e-8))
        amp_t = torch.log1p(torch.sqrt(ft.real * ft.real + ft.imag * ft.imag + 1e-8))

        # Smoothed 2D amplitude spectrum (shift-invariant across misaligned/unpaired sections!)
        ap_s = F.avg_pool2d(F.pad(amp_p, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        at_s = F.avg_pool2d(F.pad(amp_t, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

        focal_w = (ap_s - at_s).abs().detach().clamp(min=0.02, max=2.0)
        loss_focal = (focal_w * (ap_s - at_s).pow(2)).mean() / focal_w.mean().clamp(min=1e-4)

        # Angular spectral anisotropy guard in [0.06, 0.38] cycles/px (Gate G2 <= 2.5)
        fy = torch.fft.fftfreq(h, d=1.0, device=p.device, dtype=torch.float32).view(h, 1)
        fx = torch.fft.rfftfreq(w, d=1.0, device=p.device, dtype=torch.float32).view(1, w // 2 + 1)
        rad = torch.sqrt(fy * fy + fx * fx)
        ring = (rad >= 0.06) & (rad <= 0.38) & (fx > 0.0)

        loss_iso = p.sum() * 0.0
        if int(ring.sum().item()) >= 24:
            ang = torch.atan2(fy.expand_as(rad), fx.expand_as(rad))  # (-pi/2, pi/2)
            n_sectors = 12
            sector_idx = (((ang + 0.5 * math.pi) / math.pi) * n_sectors).long().clamp(0, n_sectors - 1)

            pow_p = (fp.real * fp.real + fp.imag * fp.imag).mean(dim=1)  # (B, H, W_r)
            pow_t = (ft.real * ft.real + ft.imag * ft.imag).mean(dim=1)

            sec_p_list: List[torch.Tensor] = []
            sec_t_list: List[torch.Tensor] = []
            for s in range(n_sectors):
                sel = ring & (sector_idx == s)
                if int(sel.sum().item()) >= 2:
                    sec_p_list.append(pow_p[:, sel].mean(dim=1))
                    sec_t_list.append(pow_t[:, sel].mean(dim=1))

            if len(sec_p_list) >= 4:
                sp = torch.stack(sec_p_list, dim=1)  # (B, S)
                st = torch.stack(sec_t_list, dim=1)
                mean_p = sp.mean(dim=1, keepdim=True).clamp(min=1e-6)
                mean_t = st.mean(dim=1, keepdim=True).clamp(min=1e-6)
                norm_sp = sp / mean_p
                norm_st = st / mean_t
                # Smooth max over angular sectors via temperature-scaled logsumexp (calibrated for 10X & 4X #197)
                aniso_p = torch.logsumexp(norm_sp * 4.0, dim=1) / 4.0
                aniso_t = (torch.logsumexp(norm_st * 4.0, dim=1) / 4.0).detach()
                budget = torch.clamp(aniso_t * 1.12, min=1.45, max=6.50)
                loss_iso = F.relu(aniso_p - budget).mean()

        return loss_focal + 0.5 * loss_iso


def compute_glass_and_lumen_loss(
    c_h: torch.Tensor,
    c_e: torch.Tensor,
    pred_01: torch.Tensor,
    m_glass: torch.Tensor,
    m_lumen_clean: torch.Tensor,
) -> torch.Tensor:
    """Lock exterior slide glass to `CTUMP_SLIDE_I0` (`OD=0`) and keep clean crypt lumens open white."""
    with _fp32_autocast_off(c_h, c_e, pred_01, m_glass, m_lumen_clean):
        ch = c_h.float()
        ce = c_e.float()
        if ch.ndim == 3:
            ch = ch.unsqueeze(1)
        if ce.ndim == 3:
            ce = ce.unsqueeze(1)
        p = _ensure_rgb_01(pred_01)

        mg = m_glass.detach().float()
        ml = m_lumen_clean.detach().float()
        if mg.ndim == 3:
            mg = mg.unsqueeze(1)
        if ml.ndim == 3:
            ml = ml.unsqueeze(1)
        mg = mg.clamp(0.0, 1.0)
        ml = ml.clamp(0.0, 1.0)

        i0 = torch.tensor(CTUMP_SLIDE_I0, device=p.device, dtype=torch.float32).view(1, 3, 1, 1)
        g_den = mg.sum().clamp(min=1.0)
        loss_glass_conc = ((ch.abs() + ce.abs()) * mg).sum() / g_den
        loss_glass_rgb = ((p - i0).abs() * mg).sum() / (3.0 * g_den)

        l_den = ml.sum().clamp(min=1.0)
        loss_lum_conc = ((F.relu(ch - 0.020) + F.relu(ce - 0.025)) * ml).sum() / l_den
        p_lum = 0.299 * p[:, 0:1] + 0.587 * p[:, 1:2] + 0.114 * p[:, 2:3]
        loss_lum_bright = (F.relu(0.90 - p_lum) * ml).sum() / l_den

        return loss_glass_conc + loss_glass_rgb + 0.75 * (loss_lum_conc + loss_lum_bright)


def _haar_ll_multilevel(x: torch.Tensor, levels: int) -> torch.Tensor:
    cur = x
    for _ in range(levels):
        _, _, h, w = cur.shape
        ph = h % 2
        pw = w % 2
        if ph or pw:
            cur = F.pad(cur, (0, pw, 0, ph), mode="replicate")
        cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
    return cur


def _extract_coarse_descriptor_grid(rgb_01: torch.Tensor, max_side: int = 16) -> torch.Tensor:
    """Build normalized `(B, C, Gh, Gw)` coarse chromatic + structure descriptor grid."""
    i0 = torch.tensor(CTUMP_SLIDE_I0, device=rgb_01.device, dtype=torch.float32).view(1, 3, 1, 1)
    od = (-torch.log10((rgb_01.clamp(1e-4, 1.0) / i0).clamp(1e-4, 1.0))).clamp(0.0, 3.0)
    lum = 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]
    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=rgb_01.device).view(1, 1, 3, 3)
    sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=rgb_01.device).view(1, 1, 3, 3)
    lp = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    grad = torch.sqrt(F.conv2d(lp, sx).pow(2) + F.conv2d(lp, sy).pow(2) + 1e-8)
    raw = torch.cat([od, grad], dim=1)
    gh = max(2, min(max_side, rgb_01.shape[-2] // 8))
    gw = max(2, min(max_side, rgb_01.shape[-1] // 8))
    return F.interpolate(raw, size=(gh, gw), mode="area")


def compute_serial_fuot_wavelet_loss(
    pred_01: torch.Tensor,
    target_01: torch.Tensor,
    pair_iou: torch.Tensor,
    feat_pred: Optional[torch.Tensor] = None,
    feat_tgt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Serial-section weak supervision (`Haar LL3/LL4 Huber + spatial local FUOT`) in FP32.

    CRITICAL INVARIANT (`CASE-042`, `CASE-043`): `g_pair` MUST be `.detach()`ed so gradients
    never flow backward into `pair_iou` to cheat by shrinking tissue overlap.
    """
    with _fp32_autocast_off(pred_01, target_01, pair_iou):
        p = _ensure_rgb_01(pred_01)
        t = _ensure_rgb_01(target_01).to(p.device)
        if t.shape[-2:] != p.shape[-2:]:
            t = F.interpolate(t, size=p.shape[-2:], mode="bilinear", align_corners=False)

        bsz = p.shape[0]
        iou_vec = pair_iou.float().reshape(-1).to(p.device)
        if iou_vec.numel() == 1 and bsz > 1:
            iou_vec = iou_vec.expand(bsz)
        g_pair = ((iou_vec[:bsz] - 0.45) / 0.30).clamp(0.0, 1.0).pow(2).detach()

        if bool((g_pair <= 1e-8).all().item()):
            return p.sum() * 0.0

        # White-balance target H&E background so gray camera glass never corrupts serial loss (CASE-044)
        with torch.no_grad():
            t_wb, _, _ = white_balance_he_and_chromatic_mask(t)

        # 1. Haar Wavelet LL3 (1/8) and LL4 (1/16) shift-tolerant Huber envelope loss
        ll3_p = _haar_ll_multilevel(p, levels=3)
        ll3_t = _haar_ll_multilevel(t_wb, levels=3)
        ll4_p = _haar_ll_multilevel(p, levels=4)
        ll4_t = _haar_ll_multilevel(t_wb, levels=4)

        wav3 = F.huber_loss(ll3_p, ll3_t, reduction="none", delta=0.08).mean(dim=(1, 2, 3))
        wav4 = F.huber_loss(ll4_p, ll4_t, reduction="none", delta=0.08).mean(dim=(1, 2, 3))
        loss_wav = 0.4 * wav3 + 0.6 * wav4

        # 2. Spatial local Fused Unbalanced Sinkhorn OT (eps=0.05, tau=0.25, radius-gated <= 16x16 grid)
        if feat_pred is not None and feat_tgt is not None:
            gh = max(2, min(16, feat_pred.shape[-2]))
            gw = max(2, min(16, feat_pred.shape[-1]))
            fp_g = F.interpolate(feat_pred.float(), size=(gh, gw), mode="area")
            ft_g = F.interpolate(feat_tgt.detach().float().to(p.device), size=(gh, gw), mode="area")
        else:
            fp_g = _extract_coarse_descriptor_grid(p, max_side=12)
            ft_g = _extract_coarse_descriptor_grid(t_wb, max_side=12)
            gh, gw = fp_g.shape[-2], fp_g.shape[-1]

        fp_n = F.normalize(fp_g.flatten(2).transpose(1, 2), p=2, dim=-1)  # (B, N, C)
        ft_n = F.normalize(ft_g.flatten(2).transpose(1, 2), p=2, dim=-1)  # (B, N, C)
        n_tok = fp_n.shape[1]

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, gh, device=p.device, dtype=torch.float32),
            torch.linspace(0.0, 1.0, gw, device=p.device, dtype=torch.float32),
            indexing="ij",
        )
        coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (N, 2)
        dist_sq = torch.cdist(coords, coords, p=2.0).pow(2)  # (N, N)
        # Gate out implausible cross-slide jumps beyond local serial drift radius (~25% FOV)
        spatial_cost = (2.0 * dist_sq + torch.where(dist_sq > 0.08, 4.0, 0.0)).unsqueeze(0)

        feat_cost = (1.0 - torch.bmm(fp_n, ft_n.transpose(1, 2))).clamp(0.0, 2.0)
        fused_cost = feat_cost + spatial_cost

        # Solve detached Unbalanced Sinkhorn plan P* (envelope theorem gives exact first-order grad)
        with torch.no_grad():
            eps_ot = 0.05
            tau_ot = 0.25
            kappa = tau_ot / (tau_ot + eps_ot)
            log_m = -math.log(float(max(1, n_tok)))
            c_det = fused_cost.detach()
            u = torch.zeros((bsz, n_tok, 1), device=p.device, dtype=torch.float32)
            v = torch.zeros((bsz, 1, n_tok), device=p.device, dtype=torch.float32)
            for _ in range(15):
                u = kappa * (log_m - torch.logsumexp((-c_det + v) / eps_ot, dim=2, keepdim=True))
                v = kappa * (log_m - torch.logsumexp((-c_det + u) / eps_ot, dim=1, keepdim=True))
            plan = torch.exp(((u + v - c_det) / eps_ot).clamp(min=-20.0, max=5.0))
            plan_norm = plan / plan.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)

        loss_fuot = (plan_norm.detach() * feat_cost).sum(dim=(1, 2))
        per_sample = loss_wav + 0.6 * loss_fuot
        return (g_pair * per_sample).mean()


class FrozenOpenPathologyTeacher(nn.Module):
    """Permanently `.eval()` frozen open pathology teacher (`CASE-041`, `0` local downloads `#29`).

    Provides differentiable `FP32` `compute_dists_and_ccpl(pred_01, target_01)` and `encode_pool`.
    """

    def __init__(
        self,
        backend: str = "lunit_bt_rn50",
        allow_download: bool = False,
        device: Any = "cpu",
        weights_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.backend = str(backend).strip().lower()
        self.allow_download = bool(allow_download)
        self.device_obj = torch.device(device)
        self.loaded_source = "uninitialized"

        self.register_buffer(
            "im_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "im_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.resnet: Optional[nn.Module] = None
        self.timm_backbone: Optional[nn.Module] = None

        if self.backend == "ctranspath" and (
            self.allow_download or (weights_path is not None and Path(weights_path).is_file())
        ):
            try:
                import timm  # type: ignore

                hub_id = "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath"
                m = timm.create_model(hub_id, pretrained=(weights_path is None), num_classes=0)
                if weights_path is not None and Path(weights_path).is_file():
                    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
                    m.load_state_dict(sd, strict=False)
                self.timm_backbone = m
                self.loaded_source = f"ctranspath:{hub_id}"
            except Exception:
                self.timm_backbone = None

        # Always initialize Lunit SSL ResNet50 (`bt_rn50_ep200.torch` pre-staged locally) for multi-scale maps
        self._init_lunit_rn50(weights_path if self.backend == "lunit_bt_rn50" else None)

        self.to(self.device_obj)
        super().train(False)
        for p in self.parameters():
            p.requires_grad_(False)

    def _init_lunit_rn50(self, weights_path: Optional[Union[str, Path]]) -> None:
        gen_state = torch.get_rng_state()
        torch.manual_seed(2026)
        rn = tv_models.resnet50(weights=None)
        torch.set_rng_state(gen_state)

        candidates: List[Path] = []
        if weights_path is not None:
            candidates.append(Path(weights_path))
        candidates.append(DEFAULT_BT_RN50_WEIGHTS)
        candidates.append(STUDIO_ROOT / "data" / "external_weights" / "bt_rn50_ep200.torch")
        candidates.extend(COLAB_BT_RN50_CANDIDATES)

        # Strictly respect Rule #29: download ONLY on Colab (/content) when allow_download=True
        if self.allow_download and not any(p.is_file() for p in candidates) and Path("/content").is_dir():
            dl_dst = Path("/content/local_weights/bt_rn50_ep200.torch")
            try:
                dl_dst.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(LUNIT_BT_RN50_RELEASE_URL, str(dl_dst), progress=False)
                candidates.insert(0, dl_dst)
            except Exception:
                pass

        for ckpt_p in candidates:
            if ckpt_p.is_file():
                try:
                    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                except Exception:
                    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    for key in ("state_dict", "model", "teacher", "backbone", "encoder"):
                        if key in ckpt and isinstance(ckpt[key], dict):
                            ckpt = ckpt[key]
                            break
                    cleaned: Dict[str, Any] = {}
                    for k, v in ckpt.items():
                        nk = str(k)
                        for pref in ("module.", "backbone.", "encoder."):
                            if nk.startswith(pref):
                                nk = nk[len(pref) :]
                        if not nk.startswith("fc."):
                            cleaned[nk] = v
                    rn.load_state_dict(cleaned, strict=False)
                    if self.loaded_source == "uninitialized":
                        self.loaded_source = f"lunit_bt_rn50:{ckpt_p.name}"
                    break
        else:
            if self.loaded_source == "uninitialized":
                self.loaded_source = "resnet50_deterministic_offline"

        self.resnet = rn

    def train(self, mode: bool = True) -> "FrozenOpenPathologyTeacher":
        """Override `.train()` to keep teacher permanently locked in `.eval()` (`CASE-041`)."""
        return super().train(False)

    def extract_multiscale_features(self, rgb_01: torch.Tensor) -> List[torch.Tensor]:
        """Extract differentiable FP32 spatial feature pyramid `[f1, f2, f3]` (`1/4, 1/8, 1/16`)."""
        assert self.resnet is not None
        with _fp32_autocast_off(rgb_01):
            x = _ensure_rgb_01(rgb_01)
            t_dev = next(self.resnet.parameters()).device
            x = x.to(device=t_dev, dtype=torch.float32)
            if max(x.shape[-2], x.shape[-1]) > 768:
                scale = 768.0 / float(max(x.shape[-2], x.shape[-1]))
                nh = max(64, int(round(x.shape[-2] * scale)))
                nw = max(64, int(round(x.shape[-1] * scale)))
                x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)

            mean = self.im_mean.to(device=t_dev, dtype=torch.float32)
            std = self.im_std.to(device=t_dev, dtype=torch.float32)
            xn = (x - mean) / std
            h = self.resnet.conv1(xn)
            h = self.resnet.bn1(h)
            h = self.resnet.relu(h)
            h = self.resnet.maxpool(h)
            if x.requires_grad:
                f1 = checkpoint(self.resnet.layer1, h, use_reentrant=False)
                f2 = checkpoint(self.resnet.layer2, f1, use_reentrant=False)
                f3 = checkpoint(self.resnet.layer3, f2, use_reentrant=False)
            else:
                f1 = self.resnet.layer1(h)
                f2 = self.resnet.layer2(f1)
                f3 = self.resnet.layer3(f2)
            return [f1, f2, f3]

    def encode_pool(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized `(B, D)` global pathology embedding in FP32."""
        with _fp32_autocast_off(rgb_01):
            x = _ensure_rgb_01(rgb_01)
            if self.timm_backbone is not None:
                t_dev = next(self.timm_backbone.parameters()).device
                x224 = F.interpolate(
                    x.to(device=t_dev, dtype=torch.float32),
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                )
                xn = (x224 - self.im_mean.to(t_dev)) / self.im_std.to(t_dev)
                emb = self.timm_backbone(xn).reshape(x.shape[0], -1).float()
                return F.normalize(emb, p=2, dim=1)

            assert self.resnet is not None
            t_dev = next(self.resnet.parameters()).device
            xt = x.to(device=t_dev, dtype=torch.float32)
            if max(xt.shape[-2], xt.shape[-1]) > 512:
                xt = F.interpolate(xt, size=(256, 256), mode="area")
            xn = (xt - self.im_mean.to(t_dev)) / self.im_std.to(t_dev)
            h = self.resnet.conv1(xn)
            h = self.resnet.bn1(h)
            h = self.resnet.relu(h)
            h = self.resnet.maxpool(h)
            h = self.resnet.layer1(h)
            h = self.resnet.layer2(h)
            h = self.resnet.layer3(h)
            h = self.resnet.layer4(h)
            pooled = self.resnet.avgpool(h).flatten(1).float()
            return F.normalize(pooled, p=2, dim=1)

    def compute_dists_and_ccpl(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable FP32 `(loss_dists, loss_ccpl)` between `pred_01` and `target_01`."""
        with _fp32_autocast_off(pred_01, target_01):
            p = _ensure_rgb_01(pred_01)
            t = _ensure_rgb_01(target_01).to(p.device)
            with torch.no_grad():
                t_wb, _, _ = white_balance_he_and_chromatic_mask(t)
                r_maps = self.extract_multiscale_features(t_wb)

            p_maps = self.extract_multiscale_features(p)

            dists_terms: List[torch.Tensor] = []
            ccpl_terms: List[torch.Tensor] = []
            c1, c2 = 1e-5, 1e-5

            for layer_idx, (fp, fr_raw) in enumerate(zip(p_maps, r_maps)):
                fr = fr_raw.detach()
                if fr.shape[-2:] != fp.shape[-2:]:
                    fr = F.interpolate(fr, size=fp.shape[-2:], mode="bilinear", align_corners=False)

                # 1. Shift-Tolerant DISTS (Ding et al. TPAMI 2020): texture mean + structure variance/cov
                mu_p = fp.mean(dim=(2, 3), keepdim=True)
                mu_r = fr.mean(dim=(2, 3), keepdim=True)
                var_p = (fp - mu_p).pow(2).mean(dim=(2, 3), keepdim=True)
                var_r = (fr - mu_r).pow(2).mean(dim=(2, 3), keepdim=True)

                # Smooth features slightly before covariance so serial/OT shifts <= 24 px stay tolerant
                fp_low = F.avg_pool2d(F.pad(fp, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
                fr_low = F.avg_pool2d(F.pad(fr, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
                cov_pr = ((fp_low - mu_p) * (fr_low - mu_r)).mean(dim=(2, 3), keepdim=True)

                tex_sim = (2.0 * mu_p * mu_r + c1) / (mu_p * mu_p + mu_r * mu_r + c1)
                var_sim = (2.0 * torch.sqrt((var_p * var_r).clamp(min=0.0) + 1e-10) + c2) / (var_p + var_r + c2)
                cov_sim = (cov_pr + c2) / (torch.sqrt((var_p * var_r).clamp(min=0.0) + 1e-10) + c2)

                dists_l = (1.0 - (0.45 * tex_sim.mean() + 0.40 * var_sim.mean() + 0.15 * cov_sim.mean())).clamp(
                    min=0.0
                )
                dists_terms.append(dists_l)

                # 2. Contextual Co-occurrence Pathology Loss (CCPL): max-cosine contextual feature affinity
                if layer_idx >= 1:
                    fp_u = F.normalize(fp, p=2, dim=1).flatten(2)  # (B, C, HW)
                    fr_u = F.normalize(fr, p=2, dim=1).flatten(2)
                    max_tok = 192
                    if fp_u.shape[-1] > max_tok:
                        fp_u = fp_u[:, :, :: max(1, fp_u.shape[-1] // max_tok)][:, :, :max_tok]
                    if fr_u.shape[-1] > max_tok:
                        fr_u = fr_u[:, :, :: max(1, fr_u.shape[-1] // max_tok)][:, :, :max_tok]

                    sim_mat = torch.bmm(fp_u.transpose(1, 2), fr_u)  # (B, Np, Nr)
                    # Bidirectional nearest contextual pathology token match (coordinate-free!)
                    fwd_match = (1.0 - sim_mat.max(dim=2).values).mean()
                    bwd_match = (1.0 - sim_mat.max(dim=1).values).mean()

                    # Local spatial neighbor contrast distribution consistency
                    if fp.shape[-1] >= 3 and fp.shape[-2] >= 3:
                        dp_x = (fp[:, :, :, 1:] - fp[:, :, :, :-1]).pow(2).mean(dim=(2, 3))
                        dr_x = (fr[:, :, :, 1:] - fr[:, :, :, :-1]).pow(2).mean(dim=(2, 3))
                        contrast_match = F.smooth_l1_loss(dp_x, dr_x, beta=0.05)
                    else:
                        contrast_match = fp.sum() * 0.0

                    ccpl_terms.append(0.5 * (fwd_match + bwd_match) + 0.5 * contrast_match)

            loss_dists = (sum(dists_terms) / float(max(1, len(dists_terms)))).to(p.device)
            loss_ccpl = (sum(ccpl_terms) / float(max(1, len(ccpl_terms)))).to(p.device)
            return loss_dists, loss_ccpl

    def compute_unpaired_fuot_loss(
        self,
        pred_01: torch.Tensor,
        target_clean_01: torch.Tensor,
        tau_ot: float = 0.80,
        eps: float = 0.05,
    ) -> torch.Tensor:
        """Minibatch Unbalanced Sinkhorn OT (`FUOT`, `PIVOT_PLAN.md` §3.3.4) on frozen `Lunit` (`layer2, layer3`) + `CTransPath`.

        Strictly uses open pre-staged `Lunit bt_rn50_ep200` / `CTransPath` (`0%` `Phikon-v2` / `Midnight` / `Lunit-DINO`).
        """
        with _fp32_autocast_off(pred_01, target_clean_01):
            p = _ensure_rgb_01(pred_01)
            t = _ensure_rgb_01(target_clean_01).to(p.device)
            with torch.no_grad():
                r_maps = self.extract_multiscale_features(t)
            p_maps = self.extract_multiscale_features(p)

            fuot_terms: List[torch.Tensor] = []
            kappa = float(tau_ot) / (float(tau_ot) + float(eps))

            # Spatial patch tokens across entire minibatch on layer2 (1/8) and layer3 (1/16)
            for layer_idx in (1, 2):
                fp = F.adaptive_avg_pool2d(p_maps[layer_idx], output_size=(6, 6))
                fr = F.adaptive_avg_pool2d(r_maps[layer_idx].detach(), output_size=(6, 6))
                zp = F.normalize(fp.permute(0, 2, 3, 1).reshape(-1, fp.shape[1]), p=2, dim=-1)  # (B*36, C)
                zr = F.normalize(fr.permute(0, 2, 3, 1).reshape(-1, fr.shape[1]), p=2, dim=-1)
                if zp.shape[0] > 288:
                    zp = zp[:: max(1, zp.shape[0] // 288)][:288]
                if zr.shape[0] > 288:
                    zr = zr[:: max(1, zr.shape[0] // 288)][:288]

                cost = (1.0 - torch.mm(zp, zr.t())).clamp(0.0, 2.0)
                with torch.no_grad():
                    n_p, n_r = cost.shape
                    log_a = -math.log(float(max(1, n_p)))
                    log_b = -math.log(float(max(1, n_r)))
                    c_det = cost.detach()
                    u = torch.zeros((n_p, 1), device=cost.device, dtype=torch.float32)
                    v = torch.zeros((1, n_r), device=cost.device, dtype=torch.float32)
                    for _ in range(15):
                        u = kappa * (log_a - torch.logsumexp((-c_det + v) / float(eps), dim=1, keepdim=True))
                        v = kappa * (log_b - torch.logsumexp((-c_det + u) / float(eps), dim=0, keepdim=True))
                    plan = torch.exp(((u + v - c_det) / float(eps)).clamp(min=-20.0, max=5.0))
                    plan_norm = plan / plan.sum().clamp(min=1e-6)
                fuot_terms.append((plan_norm.detach() * cost).sum())

            # Optional global CTransPath minibatch FUOT when active (10X / Colab)
            if self.timm_backbone is not None and p.shape[0] >= 2:
                t_dev = next(self.timm_backbone.parameters()).device
                p224 = F.interpolate(p.to(t_dev), size=(224, 224), mode="bilinear", align_corners=False)
                p_emb = F.normalize(
                    self.timm_backbone((p224 - self.im_mean.to(t_dev)) / self.im_std.to(t_dev)).reshape(p.shape[0], -1).float(),
                    p=2,
                    dim=1,
                )
                with torch.no_grad():
                    t224 = F.interpolate(t.to(t_dev), size=(224, 224), mode="bilinear", align_corners=False)
                    t_emb = F.normalize(
                        self.timm_backbone((t224 - self.im_mean.to(t_dev)) / self.im_std.to(t_dev)).reshape(t.shape[0], -1).float(),
                        p=2,
                        dim=1,
                    )
                c_g = (1.0 - torch.mm(p_emb, t_emb.t())).clamp(0.0, 2.0)
                with torch.no_grad():
                    ng = c_g.shape[0]
                    la = -math.log(float(ng))
                    ug = torch.zeros((ng, 1), device=c_g.device, dtype=torch.float32)
                    vg = torch.zeros((1, ng), device=c_g.device, dtype=torch.float32)
                    for _ in range(12):
                        ug = kappa * (la - torch.logsumexp((-c_g.detach() + vg) / float(eps), dim=1, keepdim=True))
                        vg = kappa * (la - torch.logsumexp((-c_g.detach() + ug) / float(eps), dim=0, keepdim=True))
                    pg = torch.exp(((ug + vg - c_g.detach()) / float(eps)).clamp(min=-20.0, max=5.0))
                    pg_n = pg / pg.sum().clamp(min=1e-6)
                fuot_terms.append((pg_n.detach() * c_g).sum().to(p.device))

            return (sum(fuot_terms) / float(max(1, len(fuot_terms)))).to(p.device)


class SlotALossSuite(nn.Module):
    """Unified FP32 loss suite for Slot A (`BeerLambert-UOT-CFM` & `Stego-DCL-BeerLambert`)."""

    def __init__(
        self,
        teacher: Optional[FrozenOpenPathologyTeacher] = None,
        mag: str = "10X",
        teacher_backend: str = "lunit_bt_rn50",
        allow_download: bool = False,
        num_swd_projections: int = 64,
        device: Any = "cpu",
    ) -> None:
        super().__init__()
        self.mag = "4X" if "4" in str(mag).upper() else "10X"
        self.teacher = (
            teacher
            if teacher is not None
            else FrozenOpenPathologyTeacher(
                backend=teacher_backend,
                allow_download=allow_download,
                device=device,
            )
        )
        self.ms_csw = MultiScaleConvolutionalSWDLoss(num_projections=num_swd_projections, max_tokens=4096)

        # LeCam-EMA running buffers preventing Discriminator overfitting on 35 train patients
        self.register_buffer("ema_real_logit", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_fake_logit", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("lecam_ready", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def _charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        diff = pred.float() - target.float()
        return torch.sqrt(diff * diff + eps * eps).mean()

    def compute_uot_cfm_step_loss(
        self,
        v_gated: torch.Tensor,
        v_target: torch.Tensor,
        t: torch.Tensor,
        c1_hat: torch.Tensor,
        c1_target: torch.Tensor,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        m_tissue: torch.Tensor,
        m_glass: torch.Tensor,
        m_lumen_clean: torch.Tensor,
        pair_iou: torch.Tensor,
        shortcut_v_2d: Optional[torch.Tensor] = None,
        shortcut_v_target: Optional[torch.Tensor] = None,
        c0_dry: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute `BeerLambert-UOT-CFM` step loss (`METHOD_SELECTION.md` §3.1.4 & `#211` Watchpoint 2).

        Formula:
            `4.0 * Charbonnier_vel + t^2 * [1.2 * DISTS + 1.0 * MS_CSW + 0.8 * CCPL + 0.5 * FFT_Focal + 0.3 * Hessian]`
            `+ 0.5 * Shortcut + 2.0 * GlassLumen + 1.5 * MacroEnv24 + 1.0 * g_pair * SerialFUOT`
        """
        with _fp32_autocast_off(v_gated, pred_01, target_01):
            l_vel = self._charbonnier_loss(v_gated.float(), v_target.float(), eps=1e-3)
            w_t = float(t.float().pow(2).mean().clamp(0.02, 1.0).item())

            l_dists, l_ccpl = self.teacher.compute_dists_and_ccpl(pred_01.float(), target_01.float())
            l_mscsw = self.ms_csw(
                c1_hat.float(),
                c1_target.float(),
                m_tissue_pred=m_tissue.float(),
            )
            l_fft = compute_fft_focal_isotropy_loss(pred_01.float(), target_01.float(), m_tissue.float())
            l_hess = compute_hessian_blob_loss(c1_hat[:, 0:1].float(), m_tissue.float(), sigma=2.0, tau_h=0.030)
            # Biphasic H/E separation, pure-v_H nuclear apex (#251.2: locks theta_H <= 6 deg), tissue-only 1D OD quantile match (#247.1), & 10X Hessian circularity
            mt_mask = m_tissue.float().clamp(0.0, 1.0)
            mt_sum = mt_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
            ch_hat_f = c1_hat[:, 0:1].float()
            ce_hat_f = c1_hat[:, 1:2].float()
            ch_tgt_f = c1_target[:, 0:1].detach().float()
            ce_tgt_f = c1_target[:, 1:2].detach().float()
            # Target tissue mask strictly from target H&E OD (never unpaired source mask, excluding target slide glass per #247.1!)
            mt_tgt = ((ch_tgt_f + ce_tgt_f) > 0.08).float()
            mt_tgt_sum = mt_tgt.sum(dim=(1, 2, 3)).clamp(min=1.0)
            rho_h_ctump = 0.188 if self.mag == "4X" else 0.244
            he_dom_hat = (torch.sigmoid((ch_hat_f - ce_hat_f) * 8.0) * mt_mask).sum(dim=(1, 2, 3)) / mt_sum
            he_dom_tgt = (torch.sigmoid((ch_tgt_f - ce_tgt_f) * 8.0) * mt_tgt).sum(dim=(1, 2, 3)) / mt_tgt_sum
            he_overlap = (torch.minimum(ch_hat_f, ce_hat_f) * mt_mask).sum(dim=(1, 2, 3)) / mt_sum
            # Pure-Hematoxylin nuclear peak & Pure-Eosin stromal apex constraints (#283: locks BOTH theta_H <= 3 deg AND theta_E <= 3 deg & clears lilac haze!)
            nuc_apex = ((ch_hat_f > 0.30) & (ch_hat_f > 1.10 * ce_hat_f) & (mt_mask > 0.35)).float()
            l_h_pure = (F.relu(ce_hat_f - 0.08 * ch_hat_f.detach()) * nuc_apex).sum() / nuc_apex.sum().clamp(min=1.0)
            str_apex = ((ce_hat_f > 0.20) & (ce_hat_f > 1.15 * ch_hat_f) & (mt_mask > 0.35)).float()
            l_e_pure = (F.relu(ch_hat_f - 0.06 * ce_hat_f.detach()) * str_apex).sum() / str_apex.sum().clamp(min=1.0)
            # Tissue-only 32-Quantile OD Matching L_OD_QM (ROUND2_PLAN.md §1.1 M1.c & §2.1 VÁ A2-2: p in [0.02, 0.99], 0% glass!)
            sel_p = (mt_mask > 0.5) & (m_lumen_clean.float() < 0.5)
            sel_t = (ch_tgt_f + ce_tgt_f) > 0.08
            if int(sel_p.sum().item()) >= 64 and int(sel_t.sum().item()) >= 64:
                q_probs = torch.linspace(0.02, 0.99, steps=32, device=ch_hat_f.device, dtype=torch.float32)

                def _q32_and_q98(vals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    if vals.numel() > 16384:
                        vals = vals[:: max(1, vals.numel() // 16384)]
                    sv = torch.sort(vals).values
                    n_v = sv.numel()
                    idx_f = q_probs * float(max(1, n_v - 1))
                    i0_q = idx_f.floor().long().clamp(0, n_v - 1)
                    i1_q = (i0_q + 1).clamp(0, n_v - 1)
                    frac = idx_f - i0_q.float()
                    q32 = sv[i0_q] * (1.0 - frac) + sv[i1_q] * frac
                    idx98 = min(n_v - 1, max(0, int(round(0.98 * float(n_v - 1)))))
                    return q32, sv[idx98]

                qh_p, qh98_p = _q32_and_q98(ch_hat_f[sel_p])
                qh_t, qh98_t = _q32_and_q98(ch_tgt_f[sel_t])
                qe_p, _ = _q32_and_q98(ce_hat_f[sel_p])
                qe_t, _ = _q32_and_q98(ce_tgt_f[sel_t])
                l_od_qm = (
                    (qh_p - qh_t).abs().mean()
                    + (qe_p - qe_t).abs().mean()
                    + 1.5 * (qh98_p - qh98_t).abs()
                )
            else:
                l_od_qm = (
                    ((ch_hat_f * mt_mask).sum(dim=(1, 2, 3)) / mt_sum - (ch_tgt_f * mt_tgt).sum(dim=(1, 2, 3)) / mt_tgt_sum).abs().mean()
                    + ((ce_hat_f * mt_mask).sum(dim=(1, 2, 3)) / mt_sum - (ce_tgt_f * mt_tgt).sum(dim=(1, 2, 3)) / mt_tgt_sum).abs().mean()
                )
            if self.mag == "10X" and ch_hat_f.shape[-2] >= 16 and ch_hat_f.shape[-1] >= 16:
                ch_pad = F.pad(ch_hat_f, (1, 1, 1, 1), mode="replicate")
                hxx = ch_pad[:, :, 1:-1, 2:] - 2.0 * ch_pad[:, :, 1:-1, 1:-1] + ch_pad[:, :, 1:-1, :-2]
                hyy = ch_pad[:, :, 2:, 1:-1] - 2.0 * ch_pad[:, :, 1:-1, 1:-1] + ch_pad[:, :, :-2, 1:-1]
                hxy = 0.25 * (ch_pad[:, :, 2:, 2:] - ch_pad[:, :, 2:, :-2] - ch_pad[:, :, :-2, 2:] + ch_pad[:, :, :-2, :-2])
                l_circ = (((hxx - hyy).pow(2) + 4.0 * hxy.pow(2)) * nuc_apex).sum() / nuc_apex.sum().clamp(min=1.0)
            else:
                l_circ = ch_hat_f.sum() * 0.0
            l_biph = (
                0.5 * (he_dom_hat - rho_h_ctump).abs().mean()
                + 0.5 * F.l1_loss(he_dom_hat, he_dom_tgt)
                + 0.55 * he_overlap.mean()
                + 1.2 * l_h_pure
                + 1.2 * l_e_pure
                + 0.8 * l_circ
            )
            l_gl = compute_glass_and_lumen_loss(
                c1_hat[:, 0:1].float(),
                c1_hat[:, 1:2].float(),
                pred_01.float(),
                m_glass.float(),
                m_lumen_clean.float(),
            )
            l_serial = compute_serial_fuot_wavelet_loss(
                pred_01.float(),
                target_01.float(),
                pair_iou=pair_iou.float(),
            )

            # Coarse >= 24x24 macro gland envelope correlation anchor (#211 Watchpoint 2: preserves G1 macro_corr >= 0.80
            # across unpaired OT couplings while remaining completely blind to 1-4 px dry scattering grit!)
            if c0_dry is not None:
                k_env = min(24, int(c1_hat.shape[-2]), int(c1_hat.shape[-1]))
                st_env = max(1, k_env // 2)
                mt_f = m_tissue.float()
                pred_dens = (0.65 * c1_hat[:, 0:1].float() + 0.35 * c1_hat[:, 1:2].float()) * mt_f
                src_dens = (0.65 * c0_dry[:, 0:1].detach().float() + 0.35 * c0_dry[:, 1:2].detach().float()) * mt_f
                ep = F.avg_pool2d(pred_dens, kernel_size=k_env, stride=st_env).flatten(1)
                es = F.avg_pool2d(src_dens, kernel_size=k_env, stride=st_env).flatten(1)
                if ep.shape[1] >= 4:
                    ep_c = ep - ep.mean(dim=1, keepdim=True)
                    es_c = es - es.mean(dim=1, keepdim=True)
                    corr_num = (ep_c * es_c).sum(dim=1)
                    corr_den = torch.sqrt((ep_c.pow(2).sum(dim=1) * es_c.pow(2).sum(dim=1)).clamp(min=1e-8))
                    l_macro = (1.0 - (corr_num / corr_den)).clamp(min=0.0).mean()
                else:
                    l_macro = v_gated.float().sum() * 0.0
            else:
                l_macro = v_gated.float().sum() * 0.0

            if shortcut_v_2d is not None and shortcut_v_target is not None:
                l_sc = F.mse_loss(shortcut_v_2d.float(), shortcut_v_target.detach().float())
            else:
                l_sc = v_gated.float().sum() * 0.0

            total = (
                4.0 * l_vel
                + w_t * (
                    1.5 * l_dists
                    + 1.5 * l_mscsw
                    + 1.2 * l_ccpl
                    + 0.5 * l_fft
                    + 0.8 * l_hess
                    + 1.5 * l_biph
                )
                + 1.5 * l_od_qm
                + 0.5 * l_sc
                + 2.0 * l_gl
                + 1.5 * l_macro
                + 1.0 * l_serial
            )

            metrics = {
                "loss_total": round(float(total.detach().item()), 5),
                "loss_vel": round(float(l_vel.detach().item()), 5),
                "loss_dists": round(float(l_dists.detach().item()), 5),
                "loss_ms_csw": round(float(l_mscsw.detach().item()), 5),
                "loss_ccpl": round(float(l_ccpl.detach().item()), 5),
                "loss_od_qm": round(float(l_od_qm.detach().item()), 5),
                "loss_fft_iso": round(float(l_fft.detach().item()), 5),
                "loss_hessian": round(float(l_hess.detach().item()), 5),
                "loss_macro_env": round(float(l_macro.detach().item()), 5),
                "loss_shortcut": round(float(l_sc.detach().item()), 5),
                "loss_glass_lumen": round(float(l_gl.detach().item()), 5),
                "loss_serial_fuot": round(float(l_serial.detach().item()), 5),
            }
            return total, metrics

    def compute_stego_dcl_g_step_loss(
        self,
        d_fake_logits: Sequence[torch.Tensor],
        nce_loss: torch.Tensor,
        c_h_pred: torch.Tensor,
        c_e_pred: torch.Tensor,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        m_tissue: torch.Tensor,
        m_glass: torch.Tensor,
        m_lumen_clean: torch.Tensor,
        pair_iou: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute `Stego-DCL-BeerLambert` Generator loss (`METHOD_SELECTION.md` §3.1.4)."""
        with _fp32_autocast_off(pred_01, target_01):
            l_adv = sum(-lg.float().mean() for lg in d_fake_logits) / float(max(1, len(d_fake_logits)))
            l_nce = nce_loss.float()

            with torch.no_grad():
                ch_gt, ce_gt = deconvolve_ctump_od(_ensure_rgb_01(target_01), mag=self.mag)
                conc_gt = torch.cat([ch_gt, ce_gt], dim=1)

            conc_pred = torch.cat([c_h_pred.float(), c_e_pred.float()], dim=1)
            l_mscsw = self.ms_csw(conc_pred, conc_gt, m_tissue_pred=m_tissue.float())
            _, l_ccpl = self.teacher.compute_dists_and_ccpl(pred_01.float(), target_01.float())
            l_fft = compute_fft_focal_isotropy_loss(pred_01.float(), target_01.float(), m_tissue.float())
            l_hess = compute_hessian_blob_loss(c_h_pred.float(), m_tissue.float(), sigma=2.0, tau_h=0.015)
            l_gl = compute_glass_and_lumen_loss(
                c_h_pred.float(),
                c_e_pred.float(),
                pred_01.float(),
                m_glass.float(),
                m_lumen_clean.float(),
            )
            l_serial = compute_serial_fuot_wavelet_loss(
                pred_01.float(),
                target_01.float(),
                pair_iou=pair_iou.float(),
            )

            total = (
                2.0 * l_adv
                + 1.5 * l_nce
                + 2.5 * l_mscsw
                + 1.5 * l_ccpl
                + 1.0 * l_fft
                + 0.5 * l_hess
                + 3.0 * l_gl
                + 1.5 * l_serial
            )

            metrics = {
                "loss_g_total": round(float(total.detach().item()), 5),
                "loss_g_adv": round(float(l_adv.detach().item()), 5),
                "loss_g_nce": round(float(l_nce.detach().item()), 5),
                "loss_g_ms_csw": round(float(l_mscsw.detach().item()), 5),
                "loss_g_ccpl": round(float(l_ccpl.detach().item()), 5),
                "loss_g_fft_iso": round(float(l_fft.detach().item()), 5),
                "loss_g_hessian": round(float(l_hess.detach().item()), 5),
                "loss_g_glass_lumen": round(float(l_gl.detach().item()), 5),
                "loss_g_serial_fuot": round(float(l_serial.detach().item()), 5),
            }
            return total, metrics

    def compute_free_od_cut_g_step_loss(
        self,
        d_fake_logits: Sequence[torch.Tensor],
        nce_x_loss: torch.Tensor,
        nce_y_loss: torch.Tensor,
        c_h_pred: torch.Tensor,
        c_e_pred: torch.Tensor,
        c_h_syn: torch.Tensor,
        c_e_syn: torch.Tensor,
        pred_syn_01: torch.Tensor,
        ch_gt: torch.Tensor,
        ce_gt: torch.Tensor,
        pred_01: torch.Tensor,
        x_raw_01: torch.Tensor,
        target_clean_01: torch.Tensor,
        m_tissue_pred: torch.Tensor,
        m_glass_ext: torch.Tensor,
        pair_iou: Optional[torch.Tensor] = None,
        m_tissue_tgt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute Pivot P2 (`UnshackledFreeODCUT`) Generator loss (`PIVOT_PLAN.md` §3.3 + `@verifier` `#310.3`).

        Strictly separates:
        - `L1 + DISTS` on the stain-blind achromatic synthetic `THÔ` branch `(c_h_syn, c_e_syn, pred_syn_01)` (`0%` RGB hue shortcut!).
        - `loss_nce_y` ONLY on the real H&E branch (`#310.3`).
        - Soft loss-only `L_MTF_rel` on defocused blocks (`0` hard Gaussian output blur!).
        """
        with _fp32_autocast_off(pred_01, target_clean_01, pred_syn_01, x_raw_01):
            l_adv = sum(-6.0 * torch.tanh(lg.float() / 6.0).mean() for lg in d_fake_logits) / float(
                max(1, len(d_fake_logits))
            )
            l_nce_x = nce_x_loss.float()

            ch_gt_f = ch_gt.detach().float()
            ce_gt_f = ce_gt.detach().float()
            conc_gt = torch.cat([ch_gt_f, ce_gt_f], dim=1)

            # 0.0-px Anchor (#310.3): L1 + Lunit-DISTS strictly on stain-blind achromatic PR-DegradNet x_synth + CUT loss_nce_y!
            l_syn_c = F.l1_loss(c_h_syn.float(), ch_gt_f) + F.l1_loss(c_e_syn.float(), ce_gt_f)
            l_syn_dists, _ = self.teacher.compute_dists_and_ccpl(pred_syn_01.float(), target_clean_01.float())
            l_anchor_0px = 1.5 * l_syn_c + 0.5 * nce_y_loss.float() + 0.4 * l_syn_dists

            # Unpaired Minibatch FUOT on frozen Lunit (layer2, layer3) + CTransPath (0% Phikon-v2 / Midnight / Lunit-DINO!)
            l_fuot = self.teacher.compute_unpaired_fuot_loss(
                pred_01.float(),
                target_clean_01.float(),
                tau_ot=0.80,
                eps=0.05,
            )

            # 32-Quantile Biopsy-Hull OD + Biphasic Contrast (C_H - C_E) + Low-Tail Lumen/Goblet Whiteness (C_H + C_E)[:6] + MS-CSW
            ch_p = c_h_pred.float()
            ce_p = c_e_pred.float()
            conc_pred = torch.cat([ch_p, ce_p], dim=1)
            mt_p = m_tissue_pred.float().clamp(0.0, 1.0)
            mt_t = (
                m_tissue_tgt.detach().float().clamp(0.0, 1.0)
                if m_tissue_tgt is not None
                else ((ch_gt_f + ce_gt_f) > 0.02).float()
            )
            l_mscsw = self.ms_csw(conc_pred, conc_gt, m_tissue_pred=mt_p, m_tissue_tgt=mt_t)

            hull_p = mt_p > 0.5
            hull_t = mt_t > 0.5
            q_probs = torch.linspace(0.02, 0.99, steps=32, device=ch_p.device, dtype=torch.float32)

            def _q32(vals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                if vals.numel() > 16384:
                    vals = vals[:: max(1, vals.numel() // 16384)]
                sv = torch.sort(vals).values
                n_v = sv.numel()
                idx_f = q_probs * float(max(1, n_v - 1))
                i0_q = idx_f.floor().long().clamp(0, n_v - 1)
                i1_q = (i0_q + 1).clamp(0, n_v - 1)
                frac = idx_f - i0_q.float()
                q32 = sv[i0_q] * (1.0 - frac) + sv[i1_q] * frac
                idx98 = min(n_v - 1, max(0, int(round(0.98 * float(n_v - 1)))))
                return q32, sv[idx98]

            if int(hull_p.sum().item()) >= 64 and int(hull_t.sum().item()) >= 64:
                qhp, qh98p = _q32(ch_p[hull_p])
                qht, qh98t = _q32(ch_gt_f[hull_t])
                qep, _ = _q32(ce_p[hull_p])
                qet, _ = _q32(ce_gt_f[hull_t])
                tot_p = (ch_p + ce_p)[hull_p]
                tot_t = (ch_gt_f + ce_gt_f)[hull_t]
                qtot_p, _ = _q32(tot_p)
                qtot_t, _ = _q32(tot_t)
                diff_p = (ch_p - ce_p)[hull_p]
                diff_t = (ch_gt_f - ce_gt_f)[hull_t]
                qdiff_p, _ = _q32(diff_p)
                qdiff_t, _ = _q32(diff_t)
                l_od_qm = (
                    (qhp - qht).abs().mean()
                    + (qep - qet).abs().mean()
                    + 1.0 * (qh98p - qh98t).abs()
                    + 1.2 * (qdiff_p - qdiff_t).abs().mean()
                    + 1.5 * (qtot_p[:6] - qtot_t[:6]).abs().mean()
                )
                # Empirical Beer-Lambert polar-angle quantile match (R_H = C_H / (C_H + C_E)) on stained tissue
                stained_p = hull_p & ((ch_p + ce_p) > 0.15)
                stained_t = hull_t & ((ch_gt_f + ce_gt_f) > 0.15)
                if int(stained_p.sum().item()) >= 64 and int(stained_t.sum().item()) >= 64:
                    rh_p = ch_p[stained_p] / (ch_p[stained_p] + ce_p[stained_p] + 1e-3)
                    rh_t = ch_gt_f[stained_t] / (ch_gt_f[stained_t] + ce_gt_f[stained_t] + 1e-3)
                    q_rh_p, _ = _q32(rh_p)
                    q_rh_t, _ = _q32(rh_t)
                    l_od_qm = l_od_qm + 0.85 * (q_rh_p - q_rh_t).abs().mean()
            else:
                l_od_qm = (ch_p.mean() - ch_gt_f.mean()).abs() + (ce_p.mean() - ce_gt_f.mean()).abs()
            l_od_dist = l_od_qm + l_mscsw

            # Soft Loss-Only MTF Defocus Guard (G5) + 0.15 * FFL Spectral Isotropy (G2) (PIVOT_PLAN.md §3.3.5 L248-249)
            lap_k = torch.tensor(
                [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                device=pred_01.device,
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
            lum_x255 = (
                0.299 * x_raw_01[:, 0:1].float()
                + 0.587 * x_raw_01[:, 1:2].float()
                + 0.114 * x_raw_01[:, 2:3].float()
            ) * 255.0
            lum_p255 = (
                0.299 * pred_01[:, 0:1].float()
                + 0.587 * pred_01[:, 1:2].float()
                + 0.114 * pred_01[:, 2:3].float()
            ) * 255.0
            lap_x = F.conv2d(F.pad(lum_x255, (1, 1, 1, 1), mode="replicate"), lap_k)
            lap_p = F.conv2d(F.pad(lum_p255, (1, 1, 1, 1), mode="replicate"), lap_k)
            vx_blk = F.avg_pool2d(F.pad(lap_x * lap_x, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1)
            vp_blk = F.avg_pool2d(F.pad(lap_p * lap_p, (10, 10, 10, 10), mode="replicate"), kernel_size=21, stride=1)

            mtf_terms: List[torch.Tensor] = []
            lap_low, lap_high = (118.0, 240.0) if self.mag == "4X" else (52.0, 152.0)
            for b in range(pred_01.shape[0]):
                t_sel = mt_p[b, 0] > 0.35
                if int(t_sel.sum().item()) >= 32:
                    med_vx = torch.median(vx_blk[b, 0][t_sel]).detach().clamp(min=1.0)
                    med_vp = torch.median(vp_blk[b, 0][t_sel]).clamp(min=1.0)
                    omega_blur = t_sel & (vx_blk[b, 0] < 0.45 * med_vx)
                    if int(omega_blur.sum().item()) >= 8:
                        rel_halluc = F.relu(
                            vp_blk[b, 0][omega_blur] / (med_vp.detach() + 4.0)
                            - 1.10 * vx_blk[b, 0][omega_blur] / (med_vx + 4.0)
                        ).mean()
                    else:
                        rel_halluc = pred_01.float().sum() * 0.0
                    # Gentle log-ratio band barrier keeping 1:1 native LapVar_255 inside clinical target band (G5)
                    band_pen = 0.30 * (
                        F.relu(torch.log((med_vp + 4.0) / (lap_high + 4.0)))
                        + F.relu(torch.log((lap_low + 4.0) / (med_vp + 4.0)))
                    )
                    mtf_terms.append(rel_halluc + band_pen)
            l_blur_rel = (
                sum(mtf_terms) / float(len(mtf_terms))
                if mtf_terms
                else (pred_01.float().sum() * 0.0)
            )
            l_fft = compute_fft_focal_isotropy_loss(pred_01.float(), target_clean_01.float(), mt_p)
            l_mtf_rel = l_blur_rel + 0.15 * l_fft
            l_ext_gl = ((ch_p + ce_p) * m_glass_ext.float()).mean()

            # Exact PIVOT_PLAN.md §3.3 L251 weighting:
            # L_G^P2 = 1.0*L_adv + 0.8*L_NCE + 1.0*L_anchor_0px + 0.8*L_FUOT + 1.2*L_OD_QM32_MSCSW + 0.5*L_MTF_rel
            total = (
                1.0 * l_adv
                + 0.8 * l_nce_x
                + 1.0 * l_anchor_0px
                + 0.8 * l_fuot
                + 1.2 * l_od_dist
                + 0.5 * l_mtf_rel
                + 0.5 * l_ext_gl
            )
            metrics = {
                "loss_g_total": round(float(total.detach().item()), 5),
                "loss_g_adv": round(float(l_adv.detach().item()), 5),
                "loss_g_nce": round(float(l_nce_x.detach().item()), 5),
                "loss_g_anchor_0px": round(float(l_anchor_0px.detach().item()), 5),
                "loss_g_fuot": round(float(l_fuot.detach().item()), 5),
                "loss_g_od_dist": round(float(l_od_dist.detach().item()), 5),
                "loss_g_mtf_rel": round(float(l_mtf_rel.detach().item()), 5),
            }
            return total, metrics

    def compute_free_od_cut_d_step_loss(
        self,
        net_d: nn.Module,
        real_5ch: torch.Tensor,
        fake_5ch: torch.Tensor,
        step: int = 0,
        r1_every: int = 16,
        r1_gamma: float = 0.5,
        lecam_weight: float = 0.30,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute 5-channel `[RGB_m11, C_H, C_E]` Hinge + `LeCam-EMA (w=0.3)` + `Lazy R1 (gamma=0.5)` (`PIVOT_PLAN.md` §3.3.3)."""
        with _fp32_autocast_off(real_5ch, fake_5ch):
            do_r1 = int(r1_every) > 0 and (int(step) % int(r1_every) == 0)
            real_in = real_5ch.detach().float().requires_grad_(True) if do_r1 else real_5ch.detach().float()
            fake_in = fake_5ch.detach().float()

            real_logits = net_d(real_in)
            fake_logits = net_d(fake_in)
            n_sc = float(max(1, len(real_logits)))

            hinge_real = sum(F.relu(1.0 - rl.float()).mean() for rl in real_logits) / n_sc
            hinge_fake = sum(F.relu(1.0 + fl.float()).mean() for fl in fake_logits) / n_sc
            l_hinge = hinge_real + hinge_fake

            r_mean = sum(rl.float().mean() for rl in real_logits) / n_sc
            f_mean = sum(fl.float().mean() for fl in fake_logits) / n_sc

            if bool(self.lecam_ready.item()):
                er = self.ema_real_logit.to(r_mean.device)
                ef = self.ema_fake_logit.to(r_mean.device)
                l_lecam = float(lecam_weight) * (
                    sum(F.relu(rl.float() - ef).pow(2).mean() for rl in real_logits) / n_sc
                    + sum(F.relu(er - fl.float()).pow(2).mean() for fl in fake_logits) / n_sc
                )
            else:
                l_lecam = r_mean * 0.0

            with torch.no_grad():
                if not bool(self.lecam_ready.item()):
                    self.ema_real_logit.fill_(float(r_mean.detach().item()))
                    self.ema_fake_logit.fill_(float(f_mean.detach().item()))
                    self.lecam_ready.fill_(True)
                else:
                    self.ema_real_logit.mul_(0.99).add_(float(r_mean.detach().item()) * 0.01)
                    self.ema_fake_logit.mul_(0.99).add_(float(f_mean.detach().item()) * 0.01)

            if do_r1:
                grad_real = torch.autograd.grad(
                    outputs=[rl.float().sum() for rl in real_logits],
                    inputs=real_in,
                    create_graph=True,
                    only_inputs=True,
                )[0]
                r1_val = grad_real.pow(2).sum(dim=1).mean()
                l_r1 = 0.5 * float(r1_gamma) * float(r1_every) * r1_val
            else:
                l_r1 = l_hinge * 0.0

            total = l_hinge + l_lecam + l_r1
            metrics = {
                "loss_d_total": round(float(total.detach().item()), 5),
                "loss_d_hinge": round(float(l_hinge.detach().item()), 5),
                "loss_d_lecam": round(float(l_lecam.detach().item()), 5),
                "loss_d_r1": round(float(l_r1.detach().item()), 5),
            }
            return total, metrics

    def compute_stego_dcl_d_step_loss(
        self,
        net_d: nn.Module,
        real_he_m11: torch.Tensor,
        fake_he_m11: torch.Tensor,
        step: int = 0,
        r1_every: int = 16,
        r1_gamma: float = 5.0,
        lecam_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute FP32 Discriminator Hinge loss + Lazy R1 every `r1_every` steps + LeCam-EMA."""
        with _fp32_autocast_off(real_he_m11, fake_he_m11):
            # Canonicalize real H&E exterior non-tissue glass to CTUMP_SLIDE_I0 so camera glass cannot shortcut D (CASE-044, #249)
            with torch.no_grad():
                real_01 = (real_he_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
                real_clean_01, _ = canonicalize_real_he_exterior_glass_fp32(real_01)
                real_clean_m11 = (real_clean_01 * 2.0 - 1.0).float()

            do_r1 = int(r1_every) > 0 and (int(step) % int(r1_every) == 0)
            if do_r1:
                real_in = real_clean_m11.detach().requires_grad_(True)
            else:
                real_in = real_clean_m11.detach()

            fake_in = fake_he_m11.detach().float()
            real_logits = net_d(real_in)
            fake_logits = net_d(fake_in)

            n_sc = float(max(1, len(real_logits)))
            hinge_real = sum(F.relu(1.0 - rl.float()).mean() for rl in real_logits) / n_sc
            hinge_fake = sum(F.relu(1.0 + fl.float()).mean() for fl in fake_logits) / n_sc
            l_hinge = hinge_real + hinge_fake

            r_mean = sum(rl.float().mean() for rl in real_logits) / n_sc
            f_mean = sum(fl.float().mean() for fl in fake_logits) / n_sc

            if bool(self.lecam_ready.item()):
                er = self.ema_real_logit.to(r_mean.device)
                ef = self.ema_fake_logit.to(r_mean.device)
                l_lecam = float(lecam_weight) * (
                    sum(F.relu(rl.float() - ef).pow(2).mean() for rl in real_logits) / n_sc
                    + sum(F.relu(er - fl.float()).pow(2).mean() for fl in fake_logits) / n_sc
                )
            else:
                l_lecam = r_mean * 0.0

            with torch.no_grad():
                if not bool(self.lecam_ready.item()):
                    self.ema_real_logit.fill_(float(r_mean.detach().item()))
                    self.ema_fake_logit.fill_(float(f_mean.detach().item()))
                    self.lecam_ready.fill_(True)
                else:
                    self.ema_real_logit.mul_(0.99).add_(float(r_mean.detach().item()) * 0.01)
                    self.ema_fake_logit.mul_(0.99).add_(float(f_mean.detach().item()) * 0.01)

            if do_r1:
                grad_real = torch.autograd.grad(
                    outputs=[rl.float().sum() for rl in real_logits],
                    inputs=real_in,
                    create_graph=True,
                    only_inputs=True,
                )[0]
                # Spatial-size invariant per-pixel RGB squared-gradient R1 penalty
                r1_val = grad_real.pow(2).sum(dim=1).mean()
                l_r1 = 0.5 * float(r1_gamma) * float(r1_every) * r1_val
            else:
                l_r1 = l_hinge * 0.0

            total = l_hinge + l_lecam + l_r1
            metrics = {
                "loss_d_total": round(float(total.detach().item()), 5),
                "loss_d_hinge": round(float(l_hinge.detach().item()), 5),
                "loss_d_lecam": round(float(l_lecam.detach().item()), 5),
                "loss_d_r1": round(float(l_r1.detach().item()), 5),
            }
            return total, metrics

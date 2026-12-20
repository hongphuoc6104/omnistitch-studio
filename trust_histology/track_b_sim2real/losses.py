"""Loss functions, exact planar cubical Betti topology, and 4-way panoptic hallucination audit for Track B.

Includes:
- Stage 1 (`PR-DegradNet v2`): `compute_2d_fft_log_psd_loss`, `TissueStratifiedPatchSWDLoss`,
  hinge GAN losses.
- Stage 2 (`BioSim2Real-PanopticNet`):
  1. `HeteroscedasticBeerLambertODLoss` (calibrated aleatoric OD NLL + glass zero-OD + stray-light ceiling).
  2. `HoVerNeXtInstanceLoss` (`NP` BCE+Dice, `HV` MSE + MSGE spatial Sobel gradient, focal seed/bnd,
     plus explicit `ghost_mask` zero-nucleus anti-phantom penalty).
  3. `EvidentialDirichletLoss` (Sensoy-style digamma risk + annealed KL-to-uniform + explicit
     `uncertain_mask` vacuity supervision).
  4. `DifferentiableBettiGlandLoss` (Dice + lumen-wall enclosure barrier + differentiable
     Euler/hole-persistence surrogate) + exact 2D planar cubical `compute_planar_betti_numbers`.
  5. `MATCHTopoConsistencyLoss` (NeurIPS 2025 dual-level MC-dropout perturbation consistency).
  6. `MultiViewOverlapEquivarianceLoss` (3x3 homography overlap consistency + variance calibration).
- Stage 3 Evaluation:
  - `compute_four_way_panoptic_audit` (dataset-aggregated `mPQ+_6`, `mPQ+_4major`, `2-rare PQ`,
    `bPQ`, `FP_phantom`, `TP_misclass` 6x6 confusion, `ghost_crypt_fp_rate`, `BE_0`, `BE_1`).
  - `compute_hallucination_nonconformity_score` & `calibrate_patient_cluster_conformal`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (
    MAJOR_4_CLASS_INDICES,
    RARE_GRANULOCYTE_INDICES,
    warp_feature_homography_3x3,
)
from .optics_sim2real import (
    CTUMP_OPTICS_PROFILES,
    STRAY_LIGHT_OD_CEILING,
    apply_gaussian_blur,
)


def _dev_type(t: torch.Tensor) -> str:
    return t.device.type if t.device.type in ("cuda", "cpu") else "cpu"


def compute_2d_fft_log_psd_loss(
    synth_01: torch.Tensor,
    real_01: torch.Tensor,
    num_radial_bins: int = 16,
    num_angular_bins: int = 8,
) -> torch.Tensor:
    """Match radial AND angular 2D log power spectral density to real CTUMP dry scatter + chatter."""
    with torch.amp.autocast(device_type=_dev_type(synth_01), enabled=False):
        s_f = synth_01.float()
        r_f = real_01.float()
        lum_s = 0.299 * s_f[:, 0] + 0.587 * s_f[:, 1] + 0.114 * s_f[:, 2]
        lum_r = 0.299 * r_f[:, 0] + 0.587 * r_f[:, 1] + 0.114 * r_f[:, 2]
        lum_s = lum_s - lum_s.mean(dim=(-2, -1), keepdim=True)
        lum_r = lum_r - lum_r.mean(dim=(-2, -1), keepdim=True)

        psd_s = torch.log1p(torch.fft.fftshift(torch.fft.fft2(lum_s), dim=(-2, -1)).abs().pow(2)).mean(dim=0)
        psd_r = torch.log1p(torch.fft.fftshift(torch.fft.fft2(lum_r), dim=(-2, -1)).abs().pow(2)).mean(dim=0)

        h, w = psd_s.shape
        yy = torch.linspace(-1.0, 1.0, h, device=synth_01.device)
        xx = torch.linspace(-1.0, 1.0, w, device=synth_01.device)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        rad = torch.sqrt(gx * gx + gy * gy)
        ang = torch.atan2(gy, gx)  # [-pi, pi]

        r_edges = torch.linspace(0.03, 1.0, num_radial_bins + 1, device=synth_01.device)
        rad_loss = torch.tensor(0.0, device=synth_01.device, dtype=torch.float32)
        valid_r = 0
        for i in range(num_radial_bins):
            ring = (rad >= r_edges[i]) & (rad < r_edges[i + 1])
            if int(ring.sum().item()) > 4:
                rad_loss = rad_loss + F.l1_loss(psd_s[ring].mean(), psd_r[ring].mean())
                rad_loss = rad_loss + 0.4 * F.l1_loss(psd_s[ring].std(), psd_r[ring].std())
                valid_r += 1

        # Angular anisotropy loss in mid-high frequency band [0.15, 0.85] (captures microtome streaks).
        a_edges = torch.linspace(-np.pi, np.pi, num_angular_bins + 1, device=synth_01.device)
        ang_loss = torch.tensor(0.0, device=synth_01.device, dtype=torch.float32)
        valid_a = 0
        mid_band = (rad >= 0.15) & (rad <= 0.85)
        for i in range(num_angular_bins):
            wedge = mid_band & (ang >= a_edges[i]) & (ang < a_edges[i + 1])
            if int(wedge.sum().item()) > 4:
                ang_loss = ang_loss + F.l1_loss(psd_s[wedge].mean(), psd_r[wedge].mean())
                valid_a += 1

        return rad_loss / max(valid_r, 1) + 0.5 * ang_loss / max(valid_a, 1)


def _safe_quantile_1d(vals: torch.Tensor, q: torch.Tensor, max_elems: int = 8192) -> torch.Tensor:
    """Compute quantiles on a 1D FP32 tensor with deterministic stride subsampling for speed & safety."""
    flat = vals.float().reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return torch.zeros_like(q)
    if n > max_elems:
        step = max(1, n // max_elems)
        flat = flat[::step][:max_elems]
    return torch.quantile(flat, q)


def _sobel_grad_mag_torch(x: torch.Tensor) -> torch.Tensor:
    """Compute FP32 Sobel gradient magnitude `||nabla x||_2` for `(B, 1, H, W)` tensor."""
    xf = x.float()
    sx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=xf.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 8.0
    sy = sx.transpose(-1, -2)
    xp = F.pad(xf, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(xp, sx)
    gy = F.conv2d(xp, sy)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def _laplacian_ksize3_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact OpenCV `cv2.Laplacian(..., ksize=3)` stencil `[[2,0,2],[0,-8,0],[2,0,2]]` (Invariant #2)."""
    xf = x.float()
    kern = torch.tensor(
        [[2.0, 0.0, 2.0], [0.0, -8.0, 0.0], [2.0, 0.0, 2.0]],
        device=xf.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    return F.conv2d(F.pad(xf, (1, 1, 1, 1), mode="reflect"), kern)


def compute_stage1_contrast_loss(
    synth_01: torch.Tensor,
    real_01: torch.Tensor,
    synth_mask: Optional[torch.Tensor] = None,
    real_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Match Stage-1 multi-scale high-pass scattering std & 32-quantile dry-OD against real CTUMP THO."""
    with torch.amp.autocast(device_type=_dev_type(synth_01), enabled=False):
        s = synth_01.float().clamp(0.0, 1.0)
        r = real_01.float().clamp(0.0, 1.0)
        lum_s = 0.299 * s[:, 0:1] + 0.587 * s[:, 1:2] + 0.114 * s[:, 2:3]
        lum_r = 0.299 * r[:, 0:1] + 0.587 * r[:, 1:2] + 0.114 * r[:, 2:3]

        ms = torch.ones_like(lum_s) if synth_mask is None else synth_mask.float().clamp(0.0, 1.0)
        mr = torch.ones_like(lum_r) if real_mask is None else real_mask.float().clamp(0.0, 1.0)
        ms_den = ms.sum().clamp(min=1.0)
        mr_den = mr.sum().clamp(min=1.0)

        hp_loss = torch.tensor(0.0, device=s.device, dtype=torch.float32)
        for sigma in (1.2, 3.5):
            hp_s = lum_s - apply_gaussian_blur(lum_s, sigma)
            hp_r = lum_r - apply_gaussian_blur(lum_r, sigma)
            mu_s = (hp_s * ms).sum() / ms_den
            mu_r = (hp_r * mr).sum() / mr_den
            std_s = torch.sqrt(((hp_s - mu_s).pow(2) * ms).sum() / ms_den + 1e-6)
            std_r = torch.sqrt(((hp_r - mu_r).pow(2) * mr).sum() / mr_den + 1e-6)
            hp_loss = hp_loss + F.l1_loss(std_s, std_r)

        od_s = F.relu(-torch.log10(((lum_s + 0.02) / (0.755 + 0.02)).clamp(min=1e-4)))
        od_r = F.relu(-torch.log10(((lum_r + 0.02) / (0.755 + 0.02)).clamp(min=1e-4)))
        sel_s = ms > 0.35
        sel_r = mr > 0.35
        vals_s = od_s[sel_s] if int(sel_s.sum().item()) >= 16 else od_s.reshape(-1)
        vals_r = od_r[sel_r] if int(sel_r.sum().item()) >= 16 else od_r.reshape(-1)
        qs = torch.linspace(0.02, 0.98, 32, device=s.device, dtype=torch.float32)
        w1_od = F.l1_loss(_safe_quantile_1d(vals_s, qs), _safe_quantile_1d(vals_r, qs))
        return hp_loss + w1_od


class MultiScale2DChromaticPatchSWDLoss(nn.Module):
    """Multiscale 2D `(C_H, C_E, 1.5*||nabla C_H||, 1.5*||nabla C_E||)` Patch-SWD + 2D marginals & polarity.

    Replaces weak 1D/RGB SWD on real CTUMP Micro-Pass 2: jointly matches spatial patch structure,
    edge sharpness, and bimodal `(C_H, C_E, C_H - C_E)` polarity against white-balanced real 10X H&E,
    directly penalizing monochromatic muddy purple collapse.
    """

    def __init__(
        self,
        patch_sizes: Tuple[int, ...] = (3, 7, 15),
        num_projections: int = 48,
        num_samples: int = 192,
        grad_weight: float = 1.5,
        marginal_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.patch_sizes = tuple(int(k) for k in patch_sizes)
        self.num_projections = int(num_projections)
        self.num_samples = int(num_samples)
        self.grad_weight = float(grad_weight)
        self.marginal_weight = float(marginal_weight)

    def _build_field(self, c_h: torch.Tensor, c_e: torch.Tensor) -> torch.Tensor:
        ch = c_h.float().clamp(min=0.0, max=3.5)
        ce = c_e.float().clamp(min=0.0, max=3.5)
        gh = self.grad_weight * _sobel_grad_mag_torch(ch)
        ge = self.grad_weight * _sobel_grad_mag_torch(ce)
        return torch.cat([ch, ce, gh, ge], dim=1)

    def _sample_projected_tokens(
        self,
        psi: torch.Tensor,
        mask: Optional[torch.Tensor],
        bank: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        stride = max(1, k // 2)
        proj = F.conv2d(psi, bank, stride=stride)  # (B, M, H', W')
        tokens = proj.permute(0, 2, 3, 1).reshape(-1, bank.shape[0])
        if mask is not None:
            m_pool = F.avg_pool2d(mask.float(), kernel_size=k, stride=stride).reshape(-1)
            fg_idx = torch.nonzero(m_pool >= 0.35, as_tuple=False).squeeze(-1)
            if fg_idx.numel() >= 16:
                tokens = tokens[fg_idx]
        n = int(tokens.shape[0])
        if n > self.num_samples:
            perm = torch.randperm(n, device=tokens.device)[: self.num_samples]
            tokens = tokens[perm]
        return tokens

    def forward(
        self,
        pred_ch: torch.Tensor,
        pred_ce: torch.Tensor,
        target_ch: torch.Tensor,
        target_ce: torch.Tensor,
        pred_mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = pred_ch.device
        psi_p = self._build_field(pred_ch, pred_ce)
        psi_t = self._build_field(target_ch, target_ce).detach()
        min_hw = min(psi_p.shape[-2], psi_p.shape[-1], psi_t.shape[-2], psi_t.shape[-1])

        patch_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        n_scales = 0
        for k in self.patch_sizes:
            if k > min_hw:
                continue
            bank = torch.randn(self.num_projections, 4, k, k, device=device, dtype=torch.float32)
            bank = bank / bank.flatten(1).norm(dim=1).view(self.num_projections, 1, 1, 1).clamp(min=1e-6)
            tok_p = self._sample_projected_tokens(psi_p, pred_mask, bank, k)
            tok_t = self._sample_projected_tokens(psi_t, target_mask, bank, k)
            n = min(int(tok_p.shape[0]), int(tok_t.shape[0]))
            if n < 8:
                continue
            s_p = torch.sort(tok_p[:n], dim=0).values
            s_t = torch.sort(tok_t[:n], dim=0).values
            patch_loss = patch_loss + F.smooth_l1_loss(s_p, s_t, beta=0.03)
            n_scales += 1

        if n_scales > 0:
            patch_loss = patch_loss / float(n_scales)

        # 32-quantile 2D marginals + signed polarity (C_H - C_E) over tissue pixels.
        ch_p = pred_ch.float()
        ce_p = pred_ce.float()
        ch_t = target_ch.float().detach()
        ce_t = target_ce.float().detach()
        if pred_mask is not None and int((pred_mask > 0.35).sum().item()) >= 16:
            sp = pred_mask > 0.35
            vp_h, vp_e = ch_p[sp], ce_p[sp]
        else:
            vp_h, vp_e = ch_p.reshape(-1), ce_p.reshape(-1)
        if target_mask is not None and int((target_mask > 0.35).sum().item()) >= 16:
            st = target_mask > 0.35
            vt_h, vt_e = ch_t[st], ce_t[st]
        else:
            vt_h, vt_e = ch_t.reshape(-1), ce_t.reshape(-1)

        qs = torch.linspace(0.02, 0.98, 32, device=device, dtype=torch.float32)
        l_ch = F.l1_loss(_safe_quantile_1d(vp_h, qs), _safe_quantile_1d(vt_h, qs))
        l_ce = F.l1_loss(_safe_quantile_1d(vp_e, qs), _safe_quantile_1d(vt_e, qs))
        l_pol = F.l1_loss(_safe_quantile_1d(vp_h - vp_e, qs), _safe_quantile_1d(vt_h - vt_e, qs))
        marg_loss = (l_ch + l_ce + l_pol) / 3.0

        total = patch_loss + self.marginal_weight * marg_loss
        return {
            "swd_total": total,
            "swd_patch": patch_loss,
            "swd_marginal": marg_loss,
            "swd_polarity": l_pol,
        }


class PanopticTwoToneChromaticCouplingLoss(nn.Module):
    """Nuclear-coupled 2-tone H&E compartment separation + boundary-gated native 1:1 sharpness transport.

    Enforces:
    - Basophilic dark-plum `C_H` concentrated on predicted/optical nuclei (`M_nuc`, `C_H > C_E`),
    - Translucent rose-pink `C_E` on non-nuclear, non-lumen cytoplasm/stroma (`M_stroma`, `C_H <= 0.10`),
    - Clean pale/white goblet vacuoles & crypt lumina (`M_lum`: `C_H -> 0, C_E -> 0`),
    - Zero Hematoxylin (`C_H -> 0`) on extravasated RBCs (`M_heme`),
    - Boundary-gated native `1:1` log-LapVar sharpness matching real 10X H&E without stromal worm artifacts.
    """

    @staticmethod
    def _optical_chromatin_prior(x_tho_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = x_tho_01.float().clamp(0.0, 1.0)
        lum = 0.299 * xf[:, 0:1] + 0.587 * xf[:, 1:2] + 0.114 * xf[:, 2:3]
        t_clean = F.avg_pool2d(F.pad(lum, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        t_norm = ((t_clean + 0.02) / (0.755 + 0.02)).clamp(0.04, 1.05)
        d_l = F.relu(-torch.log10(t_norm))
        # Strict zero baseline on flat/bright stroma (dog <= 0.025 -> 0.0) so stromal pixels never
        # leak into `M_nuc`, while localized dark chromatin condensations rise smoothly toward 1.0.
        dog_od = apply_gaussian_blur(d_l, 1.0) - apply_gaussian_blur(d_l, 4.0)
        s_nuc_opt = torch.tanh(18.0 * F.relu(dog_od - 0.025))
        return t_norm, d_l, s_nuc_opt

    def forward(
        self,
        mu_ch: torch.Tensor,
        mu_ce: torch.Tensor,
        virt_he_01: torch.Tensor,
        inst_np_logit: torch.Tensor,
        inst_bnd_logit: torch.Tensor,
        gland_logits: torch.Tensor,
        x_tho_01: torch.Tensor,
        target_ch: torch.Tensor,
        target_ce: torch.Tensor,
        target_he_wb_01: torch.Tensor,
        tissue_mask: torch.Tensor,
        target_tissue_mask: torch.Tensor,
        delta_heme_perp: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ch = mu_ch.float()
        ce = mu_ce.float()
        m_tis = tissue_mask.float().clamp(0.0, 1.0).detach()
        m_tgt = target_tissue_mask.float().clamp(0.0, 1.0).detach()

        with torch.no_grad():
            t_norm, d_l, s_nuc_opt = self._optical_chromatin_prior(x_tho_01)
            dog_od = apply_gaussian_blur(d_l, 1.0) - apply_gaussian_blur(d_l, 4.0)
            opt_peak = dog_od + 0.25 * d_l
            p_np = torch.sigmoid(inst_np_logit.float())
            p_gland_int = torch.sigmoid(gland_logits[:, 0:1].float())
            p_gland_lum = torch.sigmoid(gland_logits[:, 1:2].float())
            p_gland_wall = torch.sigmoid(gland_logits[:, 2:3].float())

            # Decouple `m_stroma` from `NP` saturation by intersecting `m_nuc` with local optical
            # chromatin dark-peak quantiles (`top 28%` of `m_tis`) AND quantile-gating `p_np`:
            # `m_nuc` is strictly bounded to `<= 28%` of tissue and `m_stroma` is guaranteed `>= 60%`
            # even if `p_np` drifts toward 1.0!
            sel_tis = m_tis > 0.35
            if int(sel_tis.sum().item()) >= 32:
                q72_opt = _safe_quantile_1d(opt_peak[sel_tis], torch.tensor(0.72, device=ch.device))
                q92_opt = _safe_quantile_1d(opt_peak[sel_tis], torch.tensor(0.92, device=ch.device))
                opt_span = q92_opt - q72_opt
                if float(opt_span.item()) > 1e-4:
                    m_opt_top28 = ((opt_peak - q72_opt) / (0.35 * opt_span).clamp(min=0.005)).clamp(0.0, 1.0)
                else:
                    m_opt_top28 = torch.ones_like(m_tis)
                q72_np = _safe_quantile_1d(p_np[sel_tis], torch.tensor(0.72, device=ch.device))
            else:
                m_opt_top28 = torch.ones_like(m_tis)
                q72_np = torch.tensor(0.25, device=ch.device, dtype=torch.float32)

            thr_np_lo = torch.maximum(torch.tensor(0.25, device=ch.device), q72_np)
            p_np_gate = ((p_np - thr_np_lo) / (1.0 - thr_np_lo).clamp(min=0.05)).clamp(0.0, 1.0)
            p_lum_gate = ((p_gland_lum - 0.30) / 0.35).clamp(0.0, 1.0)
            p_int_gate = ((p_gland_int - 0.25) / 0.40).clamp(0.0, 1.0)
            bright_vac = torch.tanh(18.0 * F.relu(t_norm - 0.94))
            m_lum = (torch.maximum(p_lum_gate, bright_vac * p_int_gate) * m_tis).clamp(0.0, 1.0)
            if delta_heme_perp is not None:
                m_heme = (delta_heme_perp.float() >= 0.05).float() * m_tis
            else:
                m_heme = torch.zeros_like(m_tis)

            # Use `HoVer-NeXt` `p_np_gate` in the healthy density regime; blend optical chromatin peaks
            # if `p_np` collapses (<10%) OR saturates (>35%), ALWAYS intersected with `m_opt_top28`.
            p_np_tis_mean = (p_np * m_tis).sum() / m_tis.sum().clamp(min=1.0)
            w_opt_low = ((0.10 - p_np_tis_mean) / 0.10).clamp(0.0, 1.0) * 0.65
            w_opt_sat = ((p_np_tis_mean - 0.35) / 0.25).clamp(0.0, 1.0) * 0.85
            w_opt = torch.maximum(w_opt_low, w_opt_sat)
            m_nuc = (
                torch.maximum(p_np_gate, w_opt * s_nuc_opt) * m_opt_top28 * m_tis * (1.0 - m_lum) * (1.0 - m_heme)
            ).clamp(0.0, 1.0)
            m_stroma = (m_tis * (1.0 - m_lum) * (1.0 - m_nuc)).clamp(0.0, 1.0)
            tis_den = m_tis.sum().clamp(min=1.0)
            m_stroma_frac = m_stroma.sum() / tis_den
            m_nuc_frac = m_nuc.sum() / tis_den

            sel_t = m_tgt > 0.35
            tgt_ch_v = target_ch.float()[sel_t] if int(sel_t.sum().item()) >= 16 else target_ch.float().reshape(-1)
            tgt_ce_v = target_ce.float()[sel_t] if int(sel_t.sum().item()) >= 16 else target_ce.float().reshape(-1)
            q_e_60 = _safe_quantile_1d(tgt_ce_v, torch.tensor(0.60, device=ch.device))
            q_h_82 = _safe_quantile_1d(tgt_ch_v, torch.tensor(0.82, device=ch.device))
            q_e_floor = (0.95 * q_e_60).clamp(0.32, 0.60)
            q_h_nuc = q_h_82.clamp(0.48, 1.10)

            m_bnd = (
                torch.maximum(
                    torch.sigmoid(inst_bnd_logit.float()),
                    torch.maximum(2.0 * _sobel_grad_mag_torch(p_np), 2.0 * _sobel_grad_mag_torch(p_gland_wall)),
                )
                * m_tis
            ).clamp(0.0, 1.0)
            grad_dl = _sobel_grad_mag_torch(d_l)

        # (a) Strip muddy Hematoxylin haze from eosinophilic stroma/cytoplasm + enforce rose-pink polarity (`C_E > 2*C_H`)
        stroma_den = m_stroma.sum() + 1.0
        l_stroma_h = (
            1.5 * (F.relu(ch - 0.08).pow(2) * m_stroma).sum()
            + 1.0 * (F.relu(ch - 0.50 * ce).pow(2) * m_stroma).sum()
        ) / stroma_den
        # (b) Restore translucent rose-pink Eosin on stroma/cytoplasm (matching real 10X H&E `C_E ~ 0.52-0.58`)
        l_stroma_e = 1.8 * (F.relu(q_e_floor - ce).pow(2) * m_stroma).sum() / stroma_den
        # (c) Crisp dark-plum Hematoxylin dominance on compact nuclei
        l_nuc = (
            (F.relu(q_h_nuc - ch).pow(2) + F.relu(ce - 0.95 * ch).pow(2)) * m_nuc
        ).sum() / (m_nuc.sum() + 1.0)
        # (d) Clean white/pale goblet vacuoles & crypt lumina
        l_lum = 0.75 * (
            (F.relu(ch - 0.04).pow(2) + F.relu(ce - 0.08).pow(2)) * m_lum
        ).sum() / (m_lum.sum() + 1.0)
        # (e) Zero Hematoxylin on extravasated anucleate RBCs
        l_heme = 1.5 * (ch.pow(2) * m_heme).sum() / (m_heme.sum() + 1.0)

        two_tone_total = l_stroma_h + l_stroma_e + l_nuc + l_lum + l_heme

        # Native 1:1 log-LapVar sharpness transport + boundary-gated OD gradient preservation
        v_rgb = virt_he_01.float().clamp(0.0, 1.0)
        t_rgb = target_he_wb_01.float().clamp(0.0, 1.0).detach()
        l_virt_255 = (0.299 * v_rgb[:, 0:1] + 0.587 * v_rgb[:, 1:2] + 0.114 * v_rgb[:, 2:3]) * 255.0
        l_real_255 = (0.299 * t_rgb[:, 0:1] + 0.587 * t_rgb[:, 1:2] + 0.114 * t_rgb[:, 2:3]) * 255.0
        lap_v = _laplacian_ksize3_torch(l_virt_255)
        lap_r = _laplacian_ksize3_torch(l_real_255)

        mv_den = m_tis.sum().clamp(min=1.0)
        mt_den = m_tgt.sum().clamp(min=1.0)
        mu_lv = (lap_v * m_tis).sum() / mv_den
        var_lv = ((lap_v - mu_lv).pow(2) * m_tis).sum() / mv_den
        mu_lr = (lap_r * m_tgt).sum() / mt_den
        var_lr = ((lap_r - mu_lr).pow(2) * m_tgt).sum() / mt_den
        log_ratio = torch.log((var_lv + 1.0) / (var_lr.detach() + 1.0))
        l_lap = F.smooth_l1_loss(log_ratio, torch.zeros_like(log_ratio), beta=0.10)

        grad_od = _sobel_grad_mag_torch(ch + 0.60 * ce)
        l_bnd_grad = 0.40 * (F.relu(1.35 * grad_dl - grad_od) * m_bnd).sum() / (m_bnd.sum() + 1.0)
        sharp_od = l_lap + l_bnd_grad

        return {
            "two_tone_total": two_tone_total,
            "sharp_od": sharp_od,
            "l_stroma_h": l_stroma_h,
            "l_stroma_e": l_stroma_e,
            "l_nuc": l_nuc,
            "l_lum": l_lum,
            "l_heme": l_heme,
            "l_lap": l_lap,
            "m_stroma_frac": m_stroma_frac.detach(),
            "m_nuc_frac": m_nuc_frac.detach(),
        }


class RealDomainNuclearSelfTrainingLoss(nn.Module):
    """Balanced, saturation-proof 3x3 multi-view `NP` self-training + dual-bounded area control.

    Prevents BOTH collapse (`NP -> 0`) and positive self-training runaway (`NP -> 1`):
    1. Asymmetric-safe quantile gates: at most the top `<= 14%` (`p_bar >= max(q86, 0.48)`, NO `0.55`
       upper cap, milder `temperature = 0.75`) receive positive targets (automatically suspended
       whenever `p_tis_mean > max_nuclear_frac`), while at least the bottom `68%` (`p_bar <= q68`)
       plus low local chromatin optical contrast stroma receive strict `0.0` negative supervision.
    2. Dual physiological nuclear-area bounds `[min_nuclear_frac, max_nuclear_frac]` (`[0.10, 0.26]`):
       rescues collapsed tissue (`< 0.10`) via collapse-gated optical birth-persistence AND strongly
       pulls over-saturated predictions (`> 0.26`) back down via quadratic ceiling hinge.
    3. Explicit zero-NP lock on open slide glass (`1 - m_tis`) and extravasated RBCs (`m_heme`).
    """

    def __init__(
        self,
        temperature: float = 0.75,
        min_nuclear_frac: float = 0.10,
        max_nuclear_frac: float = 0.26,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.min_nuclear_frac = float(min_nuclear_frac)
        self.max_nuclear_frac = float(max_nuclear_frac)

    def forward(
        self,
        out_a: Dict[str, torch.Tensor],
        out_b: Dict[str, torch.Tensor],
        H_a_to_b: torch.Tensor,
        x_tho_a_01: torch.Tensor,
        tissue_mask_a: torch.Tensor,
        delta_heme_perp_a: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=_dev_type(x_tho_a_01), enabled=False):
            return self._forward_fp32(
                out_a=out_a,
                out_b=out_b,
                H_a_to_b=H_a_to_b,
                x_tho_a_01=x_tho_a_01,
                tissue_mask_a=tissue_mask_a,
                delta_heme_perp_a=delta_heme_perp_a,
            )

    def _forward_fp32(
        self,
        out_a: Dict[str, torch.Tensor],
        out_b: Dict[str, torch.Tensor],
        H_a_to_b: torch.Tensor,
        x_tho_a_01: torch.Tensor,
        tissue_mask_a: torch.Tensor,
        delta_heme_perp_a: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        z_np_a = out_a["inst_np_logit"].float()
        p_a = torch.sigmoid(z_np_a)
        p_b = torch.sigmoid(out_b["inst_np_logit"].float())
        p_b_w, valid = warp_feature_homography_3x3(p_b, H_a_to_b)

        m_tis = tissue_mask_a.float().clamp(0.0, 1.0).detach()
        m_glass = (1.0 - m_tis).clamp(0.0, 1.0)
        if delta_heme_perp_a is not None:
            m_heme = (delta_heme_perp_a.float() >= 0.05).float().detach()
            m_non_heme = (1.0 - m_heme).clamp(0.0, 1.0)
        else:
            m_heme = torch.zeros_like(m_tis)
            m_non_heme = torch.ones_like(m_tis)
        m_valid = (valid.detach() * m_tis * m_non_heme).clamp(0.0, 1.0)

        p_tis_mean = (p_a * m_valid).sum() / (m_valid.sum() + 1.0)
        p_tis_mean_det = float(p_tis_mean.detach().item())

        with torch.no_grad():
            p_bar = (0.5 * (p_a.detach() + p_b_w.detach())).clamp(1e-5, 1.0 - 1e-5)
            inv_t = 1.0 / max(self.temperature, 0.1)
            p_pow = p_bar.pow(inv_t)
            y_sharp = p_pow / (p_pow + (1.0 - p_bar).pow(inv_t) + 1e-8)

            _, _, s_nuc_opt = PanopticTwoToneChromaticCouplingLoss._optical_chromatin_prior(x_tho_a_01)
            p_lum = torch.sigmoid(out_a["gland_logits"][:, 1:2].float().detach())
            s_nuc_opt = s_nuc_opt * m_valid * (1.0 - p_lum)
            birth_mask = (s_nuc_opt > 0.70).float() * m_valid

            sel = m_valid > 0.5
            if int(sel.sum().item()) >= 32:
                q86 = _safe_quantile_1d(p_bar[sel], torch.tensor(0.86, device=z_np_a.device))
                q68 = _safe_quantile_1d(p_bar[sel], torch.tensor(0.68, device=z_np_a.device))
                # Never cap tau_pos below q86 (eliminates positive-feedback avalanche!);
                # bottom 68% (`p_bar <= q68`) always receives explicit negative stroma supervision.
                tau_pos = torch.maximum(q86, torch.tensor(0.48, device=z_np_a.device))
                tau_neg = q68
            else:
                tau_pos = torch.tensor(0.55, device=z_np_a.device, dtype=torch.float32)
                tau_neg = torch.tensor(0.15, device=z_np_a.device, dtype=torch.float32)

            # Smoothly taper positive self-training to 0 above `max_nuclear_frac` (zero cliff overshoot!)
            pos_gate = max(0.0, min(1.0, (self.max_nuclear_frac + 0.04 - p_tis_mean_det) / 0.06))
            pos_bool = (p_bar >= tau_pos) & (pos_gate > 0.0)
            low_chromatin_stroma = (s_nuc_opt < 0.05) & (p_bar < 0.35)
            neg_bool = ((p_bar <= tau_neg) | low_chromatin_stroma) & (~pos_bool)
            if p_tis_mean_det < self.min_nuclear_frac:
                # Preserve optical chromatin birth candidates during collapse rescue.
                neg_bool = neg_bool & (birth_mask < 0.5)

            pos_mask = m_valid * pos_bool.float()
            neg_mask = m_valid * neg_bool.float()
            # Strict 0.0 negative target on stroma; mildly sharpened target on top <=14% nuclear peaks.
            y_tilde = torch.where(pos_mask > 0.5, y_sharp, torch.zeros_like(y_sharp))
            m_self = (pos_mask + neg_mask).clamp(0.0, 1.0)

        # Class-balanced positive/negative BCE prevents 5:1 stroma area dominance from collapsing NP -> 0,
        # while smoothly suspending `l_pos_bce` when `p_tis_mean > max_nuclear_frac` prevents runaway -> 1!
        bce_map = F.binary_cross_entropy_with_logits(z_np_a, y_tilde, reduction="none")
        pos_sum = pos_mask.sum()
        neg_sum = neg_mask.sum()
        l_pos_bce = (bce_map * pos_mask).sum() / (pos_sum + 1.0) if float(pos_sum.item()) > 0.5 else torch.tensor(0.0, device=z_np_a.device)
        l_neg_bce = (bce_map * neg_mask).sum() / (neg_sum + 1.0) if float(neg_sum.item()) > 0.5 else torch.tensor(0.0, device=z_np_a.device)
        if pos_gate > 0.0 and float(pos_sum.item()) > 0.5:
            base_wp = 0.65 if p_tis_mean_det < 0.15 else 0.58
            w_p = base_wp * pos_gate
            l_self_bce = w_p * l_pos_bce + (1.0 - w_p) * l_neg_bce
        else:
            l_self_bce = l_neg_bce

        # Mild entropy minimization strictly when nuclear area is inside the safe physiological band.
        p_c = p_a.clamp(1e-5, 1.0 - 1e-5)
        ent_map = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
        ent_gate = 0.04 if self.min_nuclear_frac <= p_tis_mean_det <= self.max_nuclear_frac else 0.0
        l_ent = ent_gate * (ent_map * m_self).sum() / (m_self.sum() + 1.0)

        # Explicit zero-NP lock on real open slide glass & extravasated RBCs (prevents glass halo leakage!).
        m_zero_np = ((m_glass > 0.5).float() + m_heme * m_tis).clamp(0.0, 1.0)
        if float(m_zero_np.sum().item()) > 0.5:
            bce_zero = F.binary_cross_entropy_with_logits(z_np_a, torch.zeros_like(z_np_a), reduction="none")
            l_glass_np = (bce_zero * m_zero_np).sum() / (m_zero_np.sum() + 1.0)
        else:
            l_glass_np = torch.tensor(0.0, device=z_np_a.device, dtype=torch.float32)

        # Symmetric dual-wall physiological area control `[min_nuclear_frac, max_nuclear_frac]`:
        # - Lower floor + collapse-gated birth-persistence (holds equilibrium solidly above `0.10`)
        # - Strong upper ceiling quadratic hinge (prevents positive self-training avalanche `> 0.26`!)
        has_tis = (m_valid.sum() >= 32.0).float()
        floor_target = max(self.min_nuclear_frac, 0.14)
        l_floor = has_tis * 20.0 * F.relu(floor_target - p_tis_mean).pow(2)
        collapse_gate = max(0.0, min(1.0, (0.16 - p_tis_mean_det) / 0.06))
        l_birth = 0.65 * collapse_gate * (F.relu(0.65 - p_a).pow(2) * birth_mask).sum() / (birth_mask.sum() + 1.0)
        l_ceil = has_tis * 20.0 * F.relu(p_tis_mean - self.max_nuclear_frac).pow(2)
        l_anti = l_floor + l_birth
        l_bounds = l_anti + l_ceil + 0.35 * l_glass_np

        return {
            "total": l_self_bce + l_ent + l_bounds,
            "self_bce": l_self_bce,
            "entropy": l_ent,
            "anti_collapse": l_anti,
            "upper_ceiling": l_ceil,
            "glass_np": l_glass_np,
            "p_tis_mean": p_tis_mean.detach(),
            "m_self": m_self.detach(),
            "y_tilde": y_tilde.detach(),
        }


class SoftDeadzoneBeerLambertChromatinLoss(nn.Module):
    """Spatially non-thresholding soft-deadzone chromatin sharpness & `H_dom` range guard (Wave-5).

    Replaces hard-quantile spatial posterization with smooth, 5x5-eroded interior-tissue
    statistics (`OPUS-CRIT-03` Smooth-Shifted OD `delta=0.05, softplus beta=25`, detached `I0`,
    rank-band `[0.90..0.98] - [0.45..0.55]`, `0.000000` glass gradient):
    1. Matches EMA-tracked Hematoxylin chromatin Laplacian RMS, rank-band gap, and std to real
       CTUMP H&E strictly outside a `+/- deadzone` (`0.08`) log-ratio tolerance.
    2. Guards global physiological Hematoxylin-dominant fraction `f_Hdom in [0.18, 0.34]` (10X)
       without ever imposing per-pixel spatial contour masks or flat color plateaus!
    """

    def __init__(
        self,
        magnification: str = "10X",
        ema_decay: float = 0.98,
        deadzone: float = 0.08,
        h_dom_tau: float = 0.05,
        min_tissue_px: int = 128,
    ) -> None:
        super().__init__()
        self.magnification = magnification.upper().strip()
        prof = CTUMP_OPTICS_PROFILES.get(self.magnification, CTUMP_OPTICS_PROFILES["10X"])
        v_h = torch.tensor(prof["v_h"], dtype=torch.float32)
        v_e = torch.tensor(prof["v_e"], dtype=torch.float32)
        v_he = F.normalize(torch.stack([v_h, v_e], dim=0), dim=1)
        self.register_buffer("pinv", torch.linalg.pinv(v_he), persistent=False)  # (3, 2)
        self.register_buffer("v_r", F.normalize(torch.linalg.cross(v_he[0], v_he[1]), dim=0), persistent=False)
        self.register_buffer(
            "i0_fallback",
            torch.tensor(prof["i0_he"], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        lap = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("lap_k", lap.view(1, 1, 3, 3), persistent=False)
        self.h_dom_range = (0.14, 0.28) if self.magnification == "4X" else (0.18, 0.34)
        self.ema_decay = float(ema_decay)
        self.deadzone = float(deadzone)
        self.h_dom_tau = float(h_dom_tau)
        self.min_tissue_px = int(min_tissue_px)
        self.register_buffer("ema_lap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_gap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_std_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def _unmix_smooth_od(
        self,
        rgb_01: torch.Tensor,
        m_glass: torch.Tensor,
        i0_ref: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x01 = rgb_01.float().clamp(0.0, 1.0)
        with torch.no_grad():
            if i0_ref is not None:
                i0 = i0_ref.detach().float().clamp(0.50, 0.99)
                if i0.ndim == 1:
                    i0 = i0.view(1, 3, 1, 1)
            else:
                mg = (m_glass.detach().float() > 0.5).float()
                g_cnt = mg.sum(dim=(2, 3), keepdim=True)
                g_mean = (x01.detach() * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
                fallback = self.i0_fallback.to(device=x01.device, dtype=torch.float32)
                i0 = torch.where(g_cnt > 256.0, g_mean, fallback).clamp(0.50, 0.96)
        delta = 0.05
        raw_od = -torch.log10((x01 + delta) / (i0 + delta))
        od = F.softplus(raw_od, beta=25.0)
        c_he = torch.einsum("bchw,ck->bkhw", od, self.pinv.to(device=od.device, dtype=torch.float32)).clamp_min(0.0)
        with torch.no_grad():
            off_cone = torch.einsum(
                "bchw,c->bhw", od.detach(), self.v_r.to(device=od.device, dtype=torch.float32)
            ).abs().unsqueeze(1)
            x01_det = x01.detach()
            x_lum = 0.299 * x01_det[:, 0:1] + 0.587 * x01_det[:, 1:2] + 0.114 * x01_det[:, 2:3]
            i0_lum = 0.299 * i0[:, 0:1] + 0.587 * i0[:, 1:2] + 0.114 * i0[:, 2:3]
            valid_opt = (
                (x01_det.amin(dim=1, keepdim=True) >= 0.05)
                & (x01_det[:, 1:2] <= (i0[:, 1:2] + 0.06))
                & (x_lum <= (i0_lum + 0.08))
                & (off_cone <= 0.22)
            ).float()
        return c_he[:, 0:1], c_he[:, 1:2], valid_opt

    def _compute_stats(
        self,
        c_h: torch.Tensor,
        c_e: torch.Tensor,
        m_tis: torch.Tensor,
        valid_opt: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        mt_bin = (m_tis.detach().float() > 0.5).float()
        if valid_opt is not None:
            mt_bin = mt_bin * (valid_opt.detach().float() > 0.5).float()
        # 5x5 binary erosion prevents Laplacian stencil from touching glass rims or ink edges.
        mt_in = (1.0 - F.max_pool2d(1.0 - mt_bin, kernel_size=5, stride=1, padding=2)).clamp(0.0, 1.0)
        mask_bool = mt_in > 0.5
        if int(mask_bool.sum().item()) < self.min_tissue_px:
            return None
        lap_h = F.conv2d(
            F.pad(c_h.float(), (1, 1, 1, 1), mode="reflect"),
            self.lap_k.to(device=c_h.device, dtype=torch.float32),
        )
        lap_rms = torch.sqrt((lap_h.pow(2) * mt_in).sum() / mt_in.sum().clamp_min(1.0) + 1e-8)
        ch_vals = c_h.float()[mask_bool]
        ce_vals = c_e.float()[mask_bool]
        if ch_vals.numel() > 8192:
            step = max(1, ch_vals.numel() // 8192)
            ch_sub = ch_vals[::step]
        else:
            ch_sub = ch_vals
        ch_sorted, _ = torch.sort(ch_sub)
        n_sub = int(ch_sorted.numel())
        hi_s = int(0.90 * n_sub)
        hi_e = max(hi_s + 1, int(0.98 * n_sub))
        mid_s = int(0.45 * n_sub)
        mid_e = max(mid_s + 1, int(0.55 * n_sub))
        gap_h = (ch_sorted[hi_s:hi_e].mean() - ch_sorted[mid_s:mid_e].mean()).clamp_min(1e-4)
        std_h = ch_vals.std(unbiased=False).clamp_min(1e-4)
        h_dom = torch.sigmoid((ch_vals - ce_vals - 0.05) / self.h_dom_tau).mean()
        return lap_rms, gap_h, std_h, h_dom

    def update_real_stats(
        self,
        real_he_01: torch.Tensor,
        m_tis_real: torch.Tensor,
        m_glass_real: torch.Tensor,
        i0_real: Optional[torch.Tensor] = None,
    ) -> bool:
        dev_type = real_he_01.device.type if real_he_01.device.type in ("cuda", "cpu") else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
            r_h, r_e, r_vopt = self._unmix_smooth_od(real_he_01.detach(), m_glass_real, i0_ref=i0_real)
            st = self._compute_stats(r_h, r_e, m_tis_real, valid_opt=r_vopt)
            if st is None:
                return False
            rlap, rgap, rstd, _ = st
            d = self.ema_decay
            if not bool(self.initialized.item()):
                self.ema_lap_h.copy_(rlap)
                self.ema_gap_h.copy_(rgap)
                self.ema_std_h.copy_(rstd)
                self.initialized.fill_(True)
            else:
                self.ema_lap_h.mul_(d).add_(rlap * (1.0 - d))
                self.ema_gap_h.mul_(d).add_(rgap * (1.0 - d))
                self.ema_std_h.mul_(d).add_(rstd * (1.0 - d))
            return True

    def forward(
        self,
        pred_ch: torch.Tensor,
        pred_ce: torch.Tensor,
        m_tis_fake: torch.Tensor,
        real_he_01: torch.Tensor,
        m_tis_real: torch.Tensor,
        m_glass_real: torch.Tensor,
        i0_real: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = pred_ch.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        self.update_real_stats(real_he_01, m_tis_real, m_glass_real, i0_real=i0_real)
        if not bool(self.initialized.item()):
            return torch.zeros((), device=dev, dtype=torch.float32), {}
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            st = self._compute_stats(pred_ch.float(), pred_ce.float(), m_tis_fake, valid_opt=None)
            if st is None:
                return torch.zeros((), device=dev, dtype=torch.float32), {}
            flap, fgap, fstd, fhdom = st
            dz = self.deadzone
            err_lap = F.relu((torch.log(flap + 1e-5) - torch.log(self.ema_lap_h + 1e-5)).abs() - dz)
            err_gap = F.relu((torch.log(fgap + 1e-5) - torch.log(self.ema_gap_h + 1e-5)).abs() - dz)
            err_std = F.relu((torch.log(fstd + 1e-5) - torch.log(self.ema_std_h + 1e-5)).abs() - dz)
            lo, hi = self.h_dom_range
            err_hdom = F.relu(lo - fhdom) + F.relu(fhdom - hi)
            loss = err_lap + 0.8 * err_gap + 0.5 * err_std + 2.0 * err_hdom
            return loss, {
                "chrom_lap_ratio": float((flap / self.ema_lap_h.clamp_min(1e-5)).detach().item()),
                "chrom_gap_ratio": float((fgap / self.ema_gap_h.clamp_min(1e-5)).detach().item()),
                "chrom_hdom": float(fhdom.detach().item()),
            }


class TissueStratifiedPatchSWDLoss(nn.Module):
    """Fast orthonormal Sliced Wasserstein Distance over foreground tissue patches (zero downloads)."""

    def __init__(self, patch_size: int = 5, num_projections: int = 48, num_samples: int = 256) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.num_projections = int(num_projections)
        self.num_samples = int(num_samples)

    def _sample_patches(self, img_01: torch.Tensor, tissue_mask: Optional[torch.Tensor]) -> torch.Tensor:
        p = self.patch_size
        # Unfold into (B, 3*p*p, L)
        patches = F.unfold(img_01.float(), kernel_size=p, stride=max(1, p // 2))
        patches = patches.transpose(1, 2)  # (B, L, D)
        if tissue_mask is not None:
            m_unf = F.unfold(tissue_mask.float(), kernel_size=p, stride=max(1, p // 2)).mean(dim=1)  # (B, L)
            flat_p = patches.reshape(-1, patches.shape[-1])
            flat_m = m_unf.reshape(-1)
            fg_idx = torch.nonzero(flat_m >= 0.35, as_tuple=False).squeeze(-1)
            if fg_idx.numel() >= 16:
                pool = flat_p[fg_idx]
            else:
                pool = flat_p
        else:
            pool = patches.reshape(-1, patches.shape[-1])

        n = pool.shape[0]
        if n > self.num_samples:
            perm = torch.randperm(n, device=pool.device)[: self.num_samples]
            pool = pool[perm]
        return pool

    def forward(
        self,
        pred_01: torch.Tensor,
        target_01: torch.Tensor,
        pred_mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=_dev_type(pred_01), enabled=False):
            p_s = self._sample_patches(pred_01, pred_mask)
            p_t = self._sample_patches(target_01, target_mask)
            n = min(p_s.shape[0], p_t.shape[0])
            if n < 8:
                return torch.tensor(0.0, device=pred_01.device, dtype=torch.float32)
            p_s = p_s[:n]
            p_t = p_t[:n]

            d = p_s.shape[1]
            proj = torch.randn(d, self.num_projections, device=pred_01.device, dtype=torch.float32)
            proj = proj / proj.norm(dim=0, keepdim=True).clamp(min=1e-6)

            s_proj = torch.sort(p_s @ proj, dim=0).values
            t_proj = torch.sort(p_t @ proj, dim=0).values
            return F.l1_loss(s_proj, t_proj)


def stage1_critic_hinge_loss(
    real_preds: Sequence[torch.Tensor],
    fake_preds: Sequence[torch.Tensor],
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=real_preds[0].device)
    for rp, fp in zip(real_preds, fake_preds):
        loss = loss + (F.relu(1.0 - rp).mean() + F.relu(1.0 + fp).mean())
    return loss / float(len(real_preds))


def stage1_gen_hinge_loss(fake_preds: Sequence[torch.Tensor]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=fake_preds[0].device)
    for fp in fake_preds:
        loss = loss + (-fp.mean())
    return loss / float(len(fake_preds))


class HeteroscedasticBeerLambertODLoss(nn.Module):
    """Calibrated heteroscedastic Gaussian NLL in `(C_H, C_E)` OD space + glass & stray-light locks."""

    def __init__(self, glass_weight: float = 2.0, ceiling_weight: float = 1.0, magnification: str = "10X") -> None:
        super().__init__()
        self.glass_weight = float(glass_weight)
        self.ceiling_weight = float(ceiling_weight)
        self.magnification = magnification.upper().strip()

    def forward(
        self,
        mu_ch: torch.Tensor,
        mu_ce: torch.Tensor,
        logvar_ch: torch.Tensor,
        logvar_ce: torch.Tensor,
        virt_od: torch.Tensor,
        target_ch: torch.Tensor,
        target_ce: torch.Tensor,
        tissue_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=_dev_type(mu_ch), enabled=False):
            m_tis = tissue_mask.float().clamp(0.0, 1.0)
            m_glass = (1.0 - m_tis).clamp(0.0, 1.0)

            inv_var_h = torch.exp(-logvar_ch.float())
            inv_var_e = torch.exp(-logvar_ce.float())
            nll_h = 0.5 * (inv_var_h * (mu_ch.float() - target_ch.float()).pow(2) + logvar_ch.float())
            nll_e = 0.5 * (inv_var_e * (mu_ce.float() - target_ce.float()).pow(2) + logvar_ce.float())
            # Shift by +3.5 so printed NLL stays comfortably non-negative while keeping exact gradients.
            nll_map = nll_h + nll_e + 3.5
            denom = m_tis.sum().clamp(min=1.0)
            loss_nll = (nll_map * m_tis).sum() / denom
            loss_l1 = ((mu_ch.float() - target_ch.float()).abs() + (mu_ce.float() - target_ce.float()).abs()).mul(m_tis).sum() / denom

            # Blank glass neutrality lock: force OD -> 0 on open slide glass.
            loss_glass = ((mu_ch.float().pow(2) + mu_ce.float().pow(2)) * m_glass).sum() / m_glass.sum().clamp(min=1.0)

            # Stray-light OD saturation ceiling [1.860, 1.667, 1.860]: evaluate on un-saturated
            # ideal OD (mu_ch * v_h + mu_ce * v_e) as well as virt_od so gradients actually pull
            # extreme concentrations back below the physical stray-light ceiling.
            prof = CTUMP_OPTICS_PROFILES.get(self.magnification, CTUMP_OPTICS_PROFILES["10X"])
            v_h = torch.tensor(prof["v_h"], device=virt_od.device, dtype=torch.float32)
            v_e = torch.tensor(prof["v_e"], device=virt_od.device, dtype=torch.float32)
            v_h = (v_h / v_h.norm().clamp(min=1e-6)).view(1, 3, 1, 1)
            v_e = (v_e / v_e.norm().clamp(min=1e-6)).view(1, 3, 1, 1)
            ideal_od = mu_ch.float() * v_h + mu_ce.float() * v_e
            ceil = torch.tensor(STRAY_LIGHT_OD_CEILING, device=virt_od.device, dtype=torch.float32).view(1, 3, 1, 1)
            loss_ceil = F.relu(torch.maximum(virt_od.float(), ideal_od) - ceil).pow(2).mean()

            total = loss_nll + 1.5 * loss_l1 + self.glass_weight * loss_glass + self.ceiling_weight * loss_ceil
            return {
                "od_total": total,
                "od_nll": loss_nll,
                "od_l1": loss_l1,
                "od_glass": loss_glass,
                "od_ceil": loss_ceil,
            }


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    t = targets.float()
    inter = (probs * t).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


class HoVerNeXtInstanceLoss(nn.Module):
    """Decoupled HoVer-NeXt nuclear geometry loss (`NP`, `HV` MSE + MSGE, seeds, boundary, anti-phantom)."""

    def __init__(self, phantom_weight: float = 3.0) -> None:
        super().__init__()
        self.phantom_weight = float(phantom_weight)
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        sobel_y = sobel_x.T
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _msge_loss(self, pred_hv: torch.Tensor, target_hv: torch.Tensor, focus_mask: torch.Tensor) -> torch.Tensor:
        """Mean squared spatial gradient error on horizontal & vertical distance maps."""
        sx = self.sobel_x.to(pred_hv.device, dtype=torch.float32)
        sy = self.sobel_y.to(pred_hv.device, dtype=torch.float32)
        px_gx = F.conv2d(F.pad(pred_hv[:, 0:1].float(), (1, 1, 1, 1), mode="reflect"), sx)
        tx_gx = F.conv2d(F.pad(target_hv[:, 0:1].float(), (1, 1, 1, 1), mode="reflect"), sx)
        py_gy = F.conv2d(F.pad(pred_hv[:, 1:2].float(), (1, 1, 1, 1), mode="reflect"), sy)
        ty_gy = F.conv2d(F.pad(target_hv[:, 1:2].float(), (1, 1, 1, 1), mode="reflect"), sy)
        err = (px_gx - tx_gx).pow(2) + (py_gy - ty_gy).pow(2)
        return (err * focus_mask).sum() / focus_mask.sum().clamp(min=1.0)

    def forward(
        self,
        inst_np_logit: torch.Tensor,
        inst_hv: torch.Tensor,
        inst_seed_logit: torch.Tensor,
        inst_bnd_logit: torch.Tensor,
        target_np: torch.Tensor,
        target_hv: torch.Tensor,
        target_seed: Optional[torch.Tensor] = None,
        target_bnd: Optional[torch.Tensor] = None,
        ghost_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=_dev_type(inst_np_logit), enabled=False):
            return self._forward_fp32(
                inst_np_logit, inst_hv, inst_seed_logit, inst_bnd_logit,
                target_np, target_hv, target_seed, target_bnd, ghost_mask,
            )

    def _forward_fp32(
        self,
        inst_np_logit: torch.Tensor,
        inst_hv: torch.Tensor,
        inst_seed_logit: torch.Tensor,
        inst_bnd_logit: torch.Tensor,
        target_np: torch.Tensor,
        target_hv: torch.Tensor,
        target_seed: Optional[torch.Tensor] = None,
        target_bnd: Optional[torch.Tensor] = None,
        ghost_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        t_np = target_np.float().clamp(0.0, 1.0)
        loss_np = F.binary_cross_entropy_with_logits(inst_np_logit.float(), t_np) + _soft_dice_loss(inst_np_logit, t_np)

        fg = (t_np > 0.5).float()
        hv_mse = ((inst_hv.float() - target_hv.float()).pow(2).sum(dim=1, keepdim=True) * (fg + 0.1)).sum() / (
            (fg + 0.1).sum().clamp(min=1.0)
        )
        hv_msge = self._msge_loss(inst_hv, target_hv, fg)

        if target_seed is None:
            # Derive soft nuclear centers from small HV magnitude inside foreground nuclei.
            hv_norm = torch.sqrt(target_hv[:, 0:1].pow(2) + target_hv[:, 1:2].pow(2) + 1e-8)
            t_seed = ((hv_norm < 0.38) & (fg > 0.5)).float()
        else:
            t_seed = target_seed.float()
        if target_bnd is None:
            eroded = -F.max_pool2d(-F.pad(fg, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
            t_bnd = (fg - eroded).clamp(0.0, 1.0)
        else:
            t_bnd = target_bnd.float()

        loss_seed = F.binary_cross_entropy_with_logits(inst_seed_logit.float(), t_seed)
        loss_bnd = F.binary_cross_entropy_with_logits(inst_bnd_logit.float(), t_bnd)

        # Explicit anti-phantom penalty on acellular Ghost Crypts & Anucleate RBC controls!
        # Bug B3 fix: use non-saturating BCE-with-logits instead of weak np_prob^2 MSE whose
        # gradient vanishes near np_prob -> 1.0 (which allowed 45.8% RBC phantom FP).
        if ghost_mask is not None and float(ghost_mask.sum().item()) > 0.5:
            gm = ghost_mask.float().clamp(0.0, 1.0)
            bce_zero = F.binary_cross_entropy_with_logits(
                inst_np_logit.float(),
                torch.zeros_like(gm),
                reduction="none",
            )
            loss_phantom = (bce_zero * gm).sum() / gm.sum().clamp(min=1.0)
        else:
            loss_phantom = torch.tensor(0.0, device=inst_np_logit.device)

        total = loss_np + 1.5 * hv_mse + 1.5 * hv_msge + 0.5 * (loss_seed + loss_bnd) + self.phantom_weight * loss_phantom
        return {
            "inst_total": total,
            "inst_np": loss_np,
            "inst_hv": hv_mse + hv_msge,
            "inst_phantom": loss_phantom,
        }


class EvidentialDirichletLoss(nn.Module):
    """Evidential Deep Learning Dirichlet loss (6-class phenotyping + calibrated epistemic vacuity).

    For foreground pixels with class `y in {1..K}` (0 = background):
    - Minimizes expected cross-entropy `sum_c y_c * (digamma(S) - digamma(alpha_c))`.
    - Penalizes misleading evidence via KL(Dir(alpha_tilde) || Dir(1)) annealed by `kl_weight`.
    - On `uncertain_mask` (e.g. optical defocus OOB), directly pushes evidence `e -> 0` so
      `vacuity u_cell = K / S -> 1.0` instead of overconfident hallucination!
    """

    def __init__(
        self,
        num_classes: int = 6,
        kl_weight: float = 0.15,
        uncertain_weight: float = 1.5,
        bg_vacuity_weight: float = 0.35,
        rare_class_weights: Optional[Sequence[float]] = (1.0, 1.2, 2.0, 1.5, 3.0, 3.0),
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.kl_weight = float(kl_weight)
        self.uncertain_weight = float(uncertain_weight)
        self.bg_vacuity_weight = float(bg_vacuity_weight)
        if rare_class_weights is not None and len(rare_class_weights) == self.num_classes:
            w = torch.tensor([float(v) for v in rare_class_weights], dtype=torch.float32)
        else:
            w = torch.ones(self.num_classes, dtype=torch.float32)
        self.register_buffer("class_weights", w, persistent=False)

    @staticmethod
    def _kl_dirichlet_uniform(alpha: torch.Tensor) -> torch.Tensor:
        k = alpha.shape[1]
        s = alpha.sum(dim=1, keepdim=True)
        ones = torch.ones_like(alpha)
        lgamma_s = torch.lgamma(s)
        lgamma_k = torch.lgamma(torch.tensor(float(k), device=alpha.device, dtype=alpha.dtype))
        sum_lgamma_a = torch.lgamma(alpha).sum(dim=1, keepdim=True)
        term = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(s))).sum(dim=1, keepdim=True)
        return (lgamma_s - lgamma_k - sum_lgamma_a + term).clamp(min=0.0)

    def forward(
        self,
        ct_alpha: torch.Tensor,
        ct_vacuity: torch.Tensor,
        ct_label: torch.Tensor,
        uncertain_mask: Optional[torch.Tensor] = None,
        anneal_factor: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=_dev_type(ct_alpha), enabled=False):
            return self._forward_fp32(
                ct_alpha, ct_vacuity, ct_label, uncertain_mask=uncertain_mask, anneal_factor=anneal_factor
            )

    def _forward_fp32(
        self,
        ct_alpha: torch.Tensor,
        ct_vacuity: torch.Tensor,
        ct_label: torch.Tensor,
        uncertain_mask: Optional[torch.Tensor] = None,
        anneal_factor: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        alpha = ct_alpha.float().clamp(min=1.0)
        # Foreground nuclei have ct_label in 1..K; 0 is background.
        fg = (ct_label > 0) & (ct_label <= self.num_classes)
        if uncertain_mask is not None:
            fg = fg & (uncertain_mask.squeeze(1) < 0.5)

        if int(fg.sum().item()) > 0:
            cls_idx = (ct_label.clamp(min=1, max=self.num_classes) - 1).long()
            y_oh = F.one_hot(cls_idx, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            s = alpha.sum(dim=1, keepdim=True)
            ece = (y_oh * (torch.digamma(s) - torch.digamma(alpha))).sum(dim=1, keepdim=True)
            alpha_tilde = y_oh + (1.0 - y_oh) * alpha
            kl = self._kl_dirichlet_uniform(alpha_tilde)
            cw = self.class_weights.to(device=alpha.device, dtype=torch.float32)
            pix_w = cw[cls_idx].unsqueeze(1) * fg.unsqueeze(1).float()
            loss_edl = ((ece + self.kl_weight * float(anneal_factor) * kl) * pix_w).sum() / pix_w.sum().clamp(min=1.0)
        else:
            loss_edl = torch.tensor(0.0, device=alpha.device)

        if uncertain_mask is not None and float(uncertain_mask.sum().item()) > 0.5:
            um = uncertain_mask.float().clamp(0.0, 1.0)
            # Push vacuity u_cell -> 1.0 (zero spurious evidence) on physically unrecoverable defocus/ghost/RBC!
            loss_unc = ((1.0 - ct_vacuity.float()).pow(2) * um).sum() / um.sum().clamp(min=1.0)
        else:
            loss_unc = torch.tensor(0.0, device=alpha.device)

        # Bug B1 fix: supervise acellular background (ct_label == 0: stroma, glass, un-nucleated regions)
        # toward high epistemic vacuity so ct_vacuity cleanly separates real nuclei from background!
        bg = (ct_label == 0).unsqueeze(1).float()
        if uncertain_mask is not None:
            bg = bg * (1.0 - uncertain_mask.float().clamp(0.0, 1.0))
        if self.bg_vacuity_weight > 0.0 and float(bg.sum().item()) > 0.5:
            loss_bg_unc = ((1.0 - ct_vacuity.float()).pow(2) * bg).sum() / bg.sum().clamp(min=1.0)
        else:
            loss_bg_unc = torch.tensor(0.0, device=alpha.device)

        return {
            "edl_total": loss_edl + self.uncertain_weight * loss_unc + self.bg_vacuity_weight * loss_bg_unc,
            "edl_cls": loss_edl,
            "edl_unc": loss_unc,
            "edl_bg_unc": loss_bg_unc,
        }


def compute_planar_betti_numbers(binary_mask: np.ndarray) -> Tuple[int, int]:
    """Exact planar cubical Betti numbers `(beta_0, beta_1)` on a 2D binary mask.

    - `beta_0`: Number of 4-connected foreground components.
    - `beta_1`: Number of enclosed 8-connected background holes (not touching image border).
    """
    fg = (binary_mask > 0).astype(np.uint8)
    n_fg, _ = cv2.connectedComponents(fg, connectivity=4)
    beta_0 = max(0, int(n_fg) - 1)

    bg = (1 - fg).astype(np.uint8)
    n_bg, labels_bg = cv2.connectedComponents(bg, connectivity=8)
    if n_bg <= 1:
        return beta_0, 0
    border_labels = set(np.unique(labels_bg[0, :]).tolist())
    border_labels.update(np.unique(labels_bg[-1, :]).tolist())
    border_labels.update(np.unique(labels_bg[:, 0]).tolist())
    border_labels.update(np.unique(labels_bg[:, -1]).tolist())
    border_labels.discard(0)
    total_bg_comps = set(range(1, int(n_bg)))
    enclosed_holes = total_bg_comps - border_labels
    return beta_0, len(enclosed_holes)


class DifferentiableBettiGlandLoss(nn.Module):
    """SparseBM-inspired differentiable topological gland & lumen loss (`interior`, `lumen`, `wall`).

    Combines pixelwise BCE+Dice with:
    1. Lumen-Wall Enclosure Barrier: penalizes predicted lumen pixels whose immediate neighborhood
       lacks a closed epithelial gland wall (prevents spurious open-glass lumens & broken crypt loops).
    2. Differentiable Soft Euler / Multi-Threshold Persistence Filtration Loss: computes differentiable
       2D cubical Euler characteristic `chi(P_t) = V - E + F` across filtration thresholds `t in {0.25, 0.50, 0.75}`
       and matches predicted vs ground-truth filtration curves (exact `beta_0 - beta_1` topology gradient!).
    """

    def __init__(self, topo_weight: float = 0.25, enclosure_weight: float = 0.50) -> None:
        super().__init__()
        self.topo_weight = float(topo_weight)
        self.enclosure_weight = float(enclosure_weight)

    @staticmethod
    def _soft_cubical_euler_density(prob: torch.Tensor) -> torch.Tensor:
        """Exact normalized 2D cubical Euler characteristic `(V - E_h - E_v + F) / (H * W)`.

        Bug B5 fix: divides V, E_h, E_v, and F by the IDENTICAL `H * W` denominator (instead of
        `.mean()` over mismatched sizes `HW`, `H(W-1)`, `(H-1)W`, `(H-1)(W-1)`), eliminating the
        `-2.43e-5` bias on binary `256x256` rings and yielding exact `chi / (H*W)`.
        """
        h, w = prob.shape[-2], prob.shape[-1]
        area = float(max(1, h * w))
        v = prob.sum(dim=(1, 2, 3))
        e_h = (prob[:, :, :, :-1] * prob[:, :, :, 1:]).sum(dim=(1, 2, 3))
        e_v = (prob[:, :, :-1, :] * prob[:, :, 1:, :]).sum(dim=(1, 2, 3))
        faces = (
            prob[:, :, :-1, :-1]
            * prob[:, :, :-1, 1:]
            * prob[:, :, 1:, :-1]
            * prob[:, :, 1:, 1:]
        ).sum(dim=(1, 2, 3))
        return (v - e_h - e_v + faces) / area

    def forward(
        self,
        gland_logits: torch.Tensor,
        target_gland: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=_dev_type(gland_logits), enabled=False):
            return self._forward_fp32(gland_logits, target_gland)

    def _forward_fp32(
        self,
        gland_logits: torch.Tensor,
        target_gland: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # target_gland: (B, 3, H, W) = [interior, lumen, wall]
        t = target_gland.float().clamp(0.0, 1.0)
        loss_seg = F.binary_cross_entropy_with_logits(gland_logits.float(), t) + _soft_dice_loss(gland_logits, t)

        probs = torch.sigmoid(gland_logits.float())
        p_lumen = probs[:, 1:2]
        p_wall = probs[:, 2:3]

        # 1. Enclosure barrier: a lumen boundary pixel must touch an epithelial wall.
        # Bug B5 fix: normalize by lumen_rim mass (not whole HxW image) so barrier has real gradient.
        dilated_lumen = F.max_pool2d(F.pad(p_lumen, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        lumen_rim = (dilated_lumen - p_lumen).clamp(min=0.0)
        rim_sum = lumen_rim.sum()
        if float(rim_sum.detach().item()) > 1e-4:
            loss_enclosure = (lumen_rim * (1.0 - p_wall)).sum() / rim_sum.clamp(min=1.0)
        else:
            loss_enclosure = (lumen_rim * (1.0 - p_wall)).mean()

        # 2. Multi-threshold soft cubical Euler filtration matching on gland wall (beta_0 - beta_1!).
        loss_euler = torch.tensor(0.0, device=gland_logits.device)
        for thr in (0.30, 0.50, 0.70):
            p_filt = torch.sigmoid((p_wall - thr) * 12.0)
            t_filt = torch.sigmoid((t[:, 2:3] - thr) * 12.0)
            loss_euler = loss_euler + F.l1_loss(
                self._soft_cubical_euler_density(p_filt),
                self._soft_cubical_euler_density(t_filt),
            )
        loss_euler = loss_euler / 3.0

        total = loss_seg + self.enclosure_weight * loss_enclosure + self.topo_weight * loss_euler * 10.0
        return {
            "gland_total": total,
            "gland_seg": loss_seg,
            "gland_topo": loss_enclosure + loss_euler * 10.0,
        }


class MATCHTopoConsistencyLoss(nn.Module):
    """NeurIPS 2025 MATCH-inspired dual-level MC-dropout topological consistency on unlabeled CTUMP THO."""

    def forward(
        self,
        out_pass1: Dict[str, torch.Tensor],
        out_pass2: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=_dev_type(out_pass1["inst_np_logit"]), enabled=False):
            np1 = torch.sigmoid(out_pass1["inst_np_logit"].float())
            np2 = torch.sigmoid(out_pass2["inst_np_logit"].float())
            gl1 = torch.sigmoid(out_pass1["gland_logits"].float())
            gl2 = torch.sigmoid(out_pass2["gland_logits"].float())

            # Pixel + soft Euler topology persistence across two stochastic dropout/photometric passes.
            l_pix = F.mse_loss(np1, np2) + F.mse_loss(gl1, gl2)
            e1 = DifferentiableBettiGlandLoss._soft_cubical_euler_density(gl1[:, 2:3])
            e2 = DifferentiableBettiGlandLoss._soft_cubical_euler_density(gl2[:, 2:3])
            l_topo = F.l1_loss(e1, e2) * 10.0
            # Semantic cell-type JS-like symmetric KL consistency.
            p1 = out_pass1["ct_prob"].float().clamp(1e-5, 1.0)
            p2 = out_pass2["ct_prob"].float().clamp(1e-5, 1.0)
            l_ct = 0.5 * (
                (p1 * (p1.log() - p2.log())).sum(dim=1).mean()
                + (p2 * (p2.log() - p1.log())).sum(dim=1).mean()
            )
            return l_pix + 0.5 * l_topo + 0.25 * l_ct


class MultiViewOverlapEquivarianceLoss(nn.Module):
    """Physical Multi-View Overlap Equivariance (`L_mvo_equiv`) via strict 3x3 projective homography.

    Enforces that overlapping views `(view_A, view_B, H_A_to_B)` of the EXACT SAME physical cell
    produce consistent mean OD chromophores, nuclear probabilities, Jacobian-covariant `HV`
    distance vectors, and cell types, while calibrating `stain_aleatoric_std` via heteroscedastic
    Gaussian overlap NLL against empirical cross-view divergence.
    """

    @staticmethod
    def _project_hv_covariant_3x3(
        hv_b_warped: torch.Tensor,
        H_a_to_b: torch.Tensor,
    ) -> torch.Tensor:
        """Transform warped `HV` vectors from View B tangent basis into View A via local 2x2 Jacobian."""
        b, _, h, w = hv_b_warped.shape
        device = hv_b_warped.device
        H = H_a_to_b.unsqueeze(0).expand(b, -1, -1) if H_a_to_b.ndim == 2 else H_a_to_b
        H_f = H.to(device=device, dtype=torch.float32)
        H_inv = torch.linalg.inv(H_f)  # H_b_to_a maps View B pixel coords -> View A pixel coords

        yy = torch.arange(h, device=device, dtype=torch.float32)
        xx = torch.arange(w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        ones = torch.ones_like(gx)
        coords_a = torch.stack([gx, gy, ones], dim=-1).view(1, h * w, 3).expand(b, -1, -1)

        # Corresponding coordinates in B for each pixel in A
        proj_b = torch.bmm(coords_a, H_f.transpose(1, 2))
        wb = proj_b[..., 2]
        safe_wb = torch.where(wb.abs() < 1e-6, torch.full_like(wb, 1e-6), wb)
        xb = proj_b[..., 0] / safe_wb
        yb = proj_b[..., 1] / safe_wb

        # Exact analytical 2x2 Jacobian of H_b_to_a(xb, yb) = (u/w_a, v/w_a)
        h00 = H_inv[:, 0:1, 0]
        h01 = H_inv[:, 0:1, 1]
        h02 = H_inv[:, 0:1, 2]
        h10 = H_inv[:, 1:2, 0]
        h11 = H_inv[:, 1:2, 1]
        h12 = H_inv[:, 1:2, 2]
        h20 = H_inv[:, 2:3, 0]
        h21 = H_inv[:, 2:3, 1]
        h22 = H_inv[:, 2:3, 2]

        u = h00 * xb + h01 * yb + h02
        v = h10 * xb + h11 * yb + h12
        wa = h20 * xb + h21 * yb + h22
        wa_sq = torch.where(wa.abs() < 1e-6, torch.full_like(wa, 1e-6), wa).pow(2)

        j00 = (h00 * wa - u * h20) / wa_sq
        j01 = (h01 * wa - u * h21) / wa_sq
        j10 = (h10 * wa - v * h20) / wa_sq
        j11 = (h11 * wa - v * h21) / wa_sq
        # Scale-normalize the 2x2 Jacobian to preserve unit [-1, 1] HV vector magnitudes
        j_scale = torch.sqrt(0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11) + 1e-8)
        j00 = (j00 / j_scale).view(b, 1, h, w)
        j01 = (j01 / j_scale).view(b, 1, h, w)
        j10 = (j10 / j_scale).view(b, 1, h, w)
        j11 = (j11 / j_scale).view(b, 1, h, w)

        vx = hv_b_warped[:, 0:1].float()
        vy = hv_b_warped[:, 1:2].float()
        vx_a = (j00 * vx + j01 * vy).clamp(-1.0, 1.0)
        vy_a = (j10 * vx + j11 * vy).clamp(-1.0, 1.0)
        return torch.cat([vx_a, vy_a], dim=1)

    def forward(
        self,
        out_a: Dict[str, torch.Tensor],
        out_b: Dict[str, torch.Tensor],
        H_a_to_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=_dev_type(out_a["inst_np_logit"]), enabled=False):
            # Warp B's predictions into A's coordinate frame via exact 3x3 projective homography.
            np_a = torch.sigmoid(out_a["inst_np_logit"].float())
            np_b_w, valid = warp_feature_homography_3x3(torch.sigmoid(out_b["inst_np_logit"].float()), H_a_to_b)

            hv_a = out_a["inst_hv"].float()
            hv_b_raw, _ = warp_feature_homography_3x3(out_b["inst_hv"].float(), H_a_to_b)
            hv_b_w = self._project_hv_covariant_3x3(hv_b_raw, H_a_to_b)

            od_a = torch.cat([out_a["stain_mu_ch"].float(), out_a["stain_mu_ce"].float()], dim=1)
            od_b = torch.cat([out_b["stain_mu_ch"].float(), out_b["stain_mu_ce"].float()], dim=1)
            od_b_w, _ = warp_feature_homography_3x3(od_b, H_a_to_b)

            ct_a = out_a["ct_prob"].float().clamp(1e-5, 1.0)
            ct_b_w, _ = warp_feature_homography_3x3(out_b["ct_prob"].float(), H_a_to_b)
            ct_b_w = ct_b_w.clamp(1e-5, 1.0)

            denom = valid.sum().clamp(min=1.0)
            diff_np = ((np_a - np_b_w).abs() * valid).sum() / denom
            fg_hv_w = torch.maximum(np_a, np_b_w).detach().clamp(min=0.05) * valid
            diff_hv = ((hv_a - hv_b_w).pow(2).sum(dim=1, keepdim=True) * fg_hv_w).sum() / fg_hv_w.sum().clamp(min=1.0)

            diff_od_map = (od_a - od_b_w).abs().mean(dim=1, keepdim=True)
            diff_od = (diff_od_map * valid).sum() / denom
            kl_ct = ((ct_a * (ct_a.log() - ct_b_w.log())).sum(dim=1, keepdim=True) * valid).sum() / denom

            # Heteroscedastic Gaussian overlap NLL calibrating stain_aleatoric_std against cross-view OD discrepancy.
            std_a = out_a["stain_aleatoric_std"].float()
            std_b_w, _ = warp_feature_homography_3x3(out_b["stain_aleatoric_std"].float(), H_a_to_b)
            var_sum = (std_a.pow(2) + std_b_w.pow(2) + 1e-4).clamp(min=1e-4)
            nll_map = 0.5 * (diff_od_map.detach().pow(2) / var_sum + torch.log(var_sum)) + 4.6
            cal_loss = (nll_map * valid).sum() / denom

            return {
                "mvo_total": diff_np + 0.5 * diff_hv + 1.5 * diff_od + 0.5 * kl_ct + 0.25 * cal_loss,
                "mvo_np": diff_np,
                "mvo_hv": diff_hv,
                "mvo_od": diff_od,
                "mvo_ct": kl_ct,
                "mvo_cal": cal_loss,
                "delta_overlap_mean": diff_od.detach(),
            }


def compute_four_way_panoptic_audit(
    pred_inst_map: np.ndarray,
    pred_type_map: np.ndarray,
    gt_inst_map: np.ndarray,
    gt_type_map: np.ndarray,
    pred_gland_wall: Optional[np.ndarray] = None,
    gt_gland_wall: Optional[np.ndarray] = None,
    ghost_mask: Optional[np.ndarray] = None,
    num_classes: int = 6,
    iou_thresh: float = 0.5,
) -> Dict[str, object]:
    """Exact 4-Way Panoptic Hallucination Decomposition & Stratified `mPQ+` Evaluator.

    Separates every predicted cell instance into:
    1. `TP_correct`: Matched GT nucleus (IoU > 0.5) AND correct semantic cell class.
    2. `FP_phantom`: Unmatched predicted nucleus (hallucinated out of stroma/ghost crypt/RBC).
    3. `TP_misclass`: Matched GT nucleus (IoU > 0.5) with wrong cell class (6x6 confusion matrix).
    4. Morphometric/Topological distortion: `1 - SQ`, `BE_0`, `BE_1`, `Gland Dice`.
    """
    pred_ids = [int(i) for i in np.unique(pred_inst_map) if i > 0]
    gt_ids = [int(i) for i in np.unique(gt_inst_map) if i > 0]

    def _inst_class(inst_map: np.ndarray, type_map: np.ndarray, oid: int) -> int:
        vals = type_map[inst_map == oid]
        vals = vals[(vals > 0) & (vals <= num_classes)]
        if vals.size == 0:
            return 1
        bc = np.bincount(vals.astype(np.int64))
        return int(np.argmax(bc))

    pred_masks = {pid: (pred_inst_map == pid) for pid in pred_ids}
    gt_masks = {gid: (gt_inst_map == gid) for gid in gt_ids}
    pred_cls = {pid: _inst_class(pred_inst_map, pred_type_map, pid) for pid in pred_ids}
    gt_cls = {gid: _inst_class(gt_inst_map, gt_type_map, gid) for gid in gt_ids}

    # Binary IoU matching (unique 1-to-1 greedy above iou_thresh; guaranteed unique for IoU > 0.5).
    matched_pairs: List[Tuple[int, int, float]] = []
    matched_p = set()
    matched_g = set()
    for pid in pred_ids:
        pm = pred_masks[pid]
        best_gid = -1
        best_iou = 0.0
        for gid in gt_ids:
            if gid in matched_g:
                continue
            gm = gt_masks[gid]
            inter = int(np.logical_and(pm, gm).sum())
            if inter == 0:
                continue
            union = int(np.logical_or(pm, gm).sum())
            iou = inter / max(union, 1)
            if iou > best_iou:
                best_iou = iou
                best_gid = gid
        if best_gid != -1 and best_iou > iou_thresh:
            matched_pairs.append((pid, best_gid, best_iou))
            matched_p.add(pid)
            matched_g.add(best_gid)

    tp_bin = len(matched_pairs)
    fp_bin = len(pred_ids) - tp_bin
    fn_bin = len(gt_ids) - tp_bin
    iou_sum_bin = sum(x[2] for x in matched_pairs)
    dq_bin = tp_bin / max(tp_bin + 0.5 * fp_bin + 0.5 * fn_bin, 1e-12)
    sq_bin = iou_sum_bin / max(tp_bin, 1)
    bpq = dq_bin * sq_bin

    # Confusion matrix & class-level aggregated mPQ+ (dataset-level formula avoiding 0/0 instability).
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    tp_correct = 0
    tp_misclass = 0
    cls_tp = np.zeros(num_classes, dtype=np.int64)
    cls_fp = np.zeros(num_classes, dtype=np.int64)
    cls_fn = np.zeros(num_classes, dtype=np.int64)
    cls_iou = np.zeros(num_classes, dtype=np.float64)

    for pid, gid, iou in matched_pairs:
        pc = pred_cls[pid] - 1
        gc = gt_cls[gid] - 1
        confusion[gc, pc] += 1
        if pc == gc:
            tp_correct += 1
            cls_tp[gc] += 1
            cls_iou[gc] += iou
        else:
            tp_misclass += 1
            cls_fp[pc] += 1
            cls_fn[gc] += 1

    for pid in pred_ids:
        if pid not in matched_p:
            cls_fp[pred_cls[pid] - 1] += 1
    for gid in gt_ids:
        if gid not in matched_g:
            cls_fn[gt_cls[gid] - 1] += 1

    per_class_pq: List[float] = []
    for c in range(num_classes):
        denom = cls_tp[c] + 0.5 * cls_fp[c] + 0.5 * cls_fn[c]
        per_class_pq.append(float(cls_iou[c] / denom) if denom > 0 else 0.0)

    present_classes = [c for c in range(num_classes) if (cls_tp[c] + cls_fp[c] + cls_fn[c]) > 0]
    mpq_plus_6 = float(np.mean([per_class_pq[c] for c in present_classes])) if present_classes else 0.0
    major_present = [c for c in MAJOR_4_CLASS_INDICES if c in present_classes]
    rare_present = [c for c in RARE_GRANULOCYTE_INDICES if c in present_classes]
    mpq_plus_4major = float(np.mean([per_class_pq[c] for c in major_present])) if major_present else 0.0
    mpq_plus_2rare = float(np.mean([per_class_pq[c] for c in rare_present])) if rare_present else 0.0

    # Ghost-crypt / negative-control phantom rate.
    ghost_fp_rate = 0.0
    if ghost_mask is not None and int((ghost_mask > 0.5).sum()) > 0:
        gm_bool = ghost_mask > 0.5
        ghost_fp_rate = float(np.logical_and(pred_inst_map > 0, gm_bool).sum() / gm_bool.sum())

    # Gland Dice & exact Betti errors.
    gland_dice = 0.0
    be_0, be_1 = 0, 0
    if pred_gland_wall is not None and gt_gland_wall is not None:
        pg = (pred_gland_wall > 0.5).astype(np.uint8)
        gg = (gt_gland_wall > 0.5).astype(np.uint8)
        inter = int(np.logical_and(pg, gg).sum())
        gland_dice = float((2.0 * inter + 1e-5) / (int(pg.sum()) + int(gg.sum()) + 1e-5))
        pb0, pb1 = compute_planar_betti_numbers(pg)
        gb0, gb1 = compute_planar_betti_numbers(gg)
        be_0 = abs(pb0 - gb0)
        be_1 = abs(pb1 - gb1)

    return {
        "bPQ": float(bpq),
        "DQ": float(dq_bin),
        "SQ": float(sq_bin),
        "mPQ_plus_6": float(mpq_plus_6),
        "mPQ_plus_4major": float(mpq_plus_4major),
        "mPQ_plus_2rare": float(mpq_plus_2rare),
        "per_class_pq": per_class_pq,
        "tp_correct": int(tp_correct),
        "fp_phantom": int(fp_bin),
        "tp_misclass": int(tp_misclass),
        "fn_missed": int(fn_bin),
        "phantom_rate": float(fp_bin / max(len(pred_ids), 1)),
        "ghost_crypt_fp_rate": float(ghost_fp_rate),
        "confusion_6x6": confusion.tolist(),
        "gland_dice": float(gland_dice),
        "BE_0": int(be_0),
        "BE_1": int(be_1),
        "BE_total": int(be_0 + be_1),
    }


def compute_hallucination_nonconformity_score(
    ct_vacuity: torch.Tensor,
    stain_aleatoric_std: torch.Tensor,
    delta_mvo: Optional[torch.Tensor] = None,
    pfm_ood_residual: Optional[torch.Tensor] = None,
    weights: Tuple[float, float, float, float] = (0.35, 0.25, 0.25, 0.15),
) -> torch.Tensor:
    """Composite per-pixel hallucination non-conformity score `s(i)` for conformal risk control."""
    w1, w2, w3, w4 = weights
    score = w1 * ct_vacuity.float().clamp(0.0, 1.0) + w2 * stain_aleatoric_std.float().clamp(0.0, 2.0)
    if delta_mvo is not None:
        score = score + w3 * delta_mvo.float().clamp(0.0, 2.0)
    if pfm_ood_residual is not None:
        score = score + w4 * pfm_ood_residual.float().clamp(0.0, 2.0)
    return score


def calibrate_patient_cluster_conformal(
    patient_scores: Sequence[np.ndarray],
    patient_errors: Sequence[np.ndarray],
    alpha: float = 0.05,
    max_loss: float = 1.0,
) -> Dict[str, float]:
    """Finite-sample Patient-Cluster Conformal Risk Control (Angelopoulos et al. CRC on clusters).

    Each patient `p = 1..n` has a vector of tile/cell scores `s_p` and bounded hallucination losses
    `L_p in [0, max_loss]`. Selects the largest acceptance threshold `tau_hat` such that:
        (sum_p R_p(tau) + max_loss) / (n + 1) <= alpha
    where `R_p(tau) = mean(L_p * 1{s_p <= tau})`.
    """
    n_patients = len(patient_scores)
    if n_patients == 0:
        raise ValueError("Need at least 1 calibration patient cluster.")

    all_s = np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in patient_scores])
    if all_s.size == 0 or not bool(np.isfinite(all_s).all()):
        raise ValueError("patient_scores must be non-empty and finite")
    cand_taus = np.unique(np.concatenate([[0.0], np.quantile(all_s, np.linspace(0.0, 1.0, 201))]))

    # Reject-all default strictly below every score: with too few patients
    # (max_loss / (n + 1) > alpha) no threshold is certifiable, and the old `0.0` default silently
    # ACCEPTED every zero-score tile while reporting an uncertified bound.
    best_tau = min(-1e9, float(np.nextafter(float(np.min(all_s)), -np.inf)) - 1.0)
    best_emp_risk = 0.0
    best_cov = 0.0
    feasible = False

    for tau in cand_taus:
        cluster_risks = []
        cluster_covs = []
        for s_p, e_p in zip(patient_scores, patient_errors):
            s_arr = np.asarray(s_p, dtype=np.float64).ravel()
            e_arr = np.clip(np.asarray(e_p, dtype=np.float64).ravel(), 0.0, max_loss)
            acc = s_arr <= tau
            cluster_risks.append(float(np.mean(e_arr * acc)))
            cluster_covs.append(float(np.mean(acc)))
        crc_upper = (float(np.sum(cluster_risks)) + max_loss) / float(n_patients + 1)
        if crc_upper <= alpha + 1e-12:
            feasible = True
            best_tau = float(tau)
            best_emp_risk = float(np.mean(cluster_risks))
            best_cov = float(np.mean(cluster_covs))

    # Compute exact tie-averaged Risk-Coverage Area (AURC) across sorted scores.
    all_e = np.concatenate([np.clip(np.asarray(e, dtype=np.float64).ravel(), 0.0, max_loss) for e in patient_errors])
    order = np.argsort(all_s, kind="mergesort")
    s_sorted = all_s[order]
    sorted_e = all_e[order].copy()
    i = 0
    n_tot = len(sorted_e)
    while i < n_tot:
        j = i + 1
        while j < n_tot and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            sorted_e[i:j] = float(np.mean(sorted_e[i:j]))
        i = j
    cum_risk = np.cumsum(sorted_e) / np.arange(1, n_tot + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))

    return {
        "tau_hat": best_tau,
        "empirical_cluster_risk": best_emp_risk,
        "crc_upper_bound": float((best_emp_risk * n_patients + max_loss) / (n_patients + 1)),
        "accepted_coverage": best_cov,
        "aurc": aurc,
        "n_calibration_patients": float(n_patients),
        "feasible": float(feasible),
        "min_achievable_alpha": float(max_loss / float(n_patients + 1)),
    }

"""CTU-HistoSynth v9.0 — Generative & Shift-Invariant Pathology Loss Suite.

Strict invariants enforced across all losses:
1. ZERO rule-based tinting on raw THO (x_m11) intensity/Z-score.
2. ZERO same-coordinate (y, x) comparisons between unpaired rec and gt.
3. Beer-Lambert optical density deconvolution aligned with NeuralBeerLambertHead.
4. Shift-invariant 5D Sliced Wasserstein, Discriminator Feature Matching,
   and ResNet50 DISTS + Gram + Non-Local Optimal-Transport losses.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

logger = logging.getLogger(__name__)

# Beer-Lambert stain absorption vectors and slide illuminant matching NeuralBeerLambertHead
_V_H = (0.68, 0.92, 0.28)
_V_E = (0.07, 0.88, 0.36)
_I_0 = (0.968, 0.966, 0.972)

_DEFAULT_BT_RN50_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "external_weights" / "bt_rn50_ep200.torch"
)
_ABS_BT_RN50_PATH = _DEFAULT_BT_RN50_PATH

# Precompute 2x3 Moore-Penrose pseudoinverse of M = [v_h, v_e]
_STAIN_M = torch.tensor(
    [
        [_V_H[0], _V_E[0]],
        [_V_H[1], _V_E[1]],
        [_V_H[2], _V_E[2]],
    ],
    dtype=torch.float32,
)
_STAIN_PINV = torch.linalg.pinv(_STAIN_M)  # (2, 3)


def _make_inverted_log_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
    """Create zero-mean, positive-lobe-normalized inverted LoG kernel for nuclear puncta."""
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    r2 = xx * xx + yy * yy
    s2 = sigma * sigma
    gauss = torch.exp(-r2 / (2.0 * s2))
    kernel = -(r2 - 2.0 * s2) / (2.0 * math.pi * (s2 ** 2)) * gauss
    kernel = kernel - kernel.mean()
    pos_sum = kernel.clamp(min=0.0).sum()
    if pos_sum > 0.0:
        kernel = kernel / pos_sum
    return kernel.view(1, 1, kernel_size, kernel_size)


_INV_LOG_K5 = _make_inverted_log_kernel(5, 1.1)
_INV_LOG_K7 = _make_inverted_log_kernel(7, 1.5)


def deconvolve_he_concentrations(
    rgb_01: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deconvolve RGB [0, 1] (B, 3, H, W) into non-negative Hematoxylin d_h and Eosin d_e."""
    if rgb_01.ndim != 4 or rgb_01.shape[1] != 3:
        raise ValueError(f"Expected (B, 3, H, W) rgb_01 tensor, got {tuple(rgb_01.shape)}")

    device = rgb_01.device
    dtype = rgb_01.dtype
    i_0 = torch.tensor(_I_0, device=device, dtype=dtype).view(1, 3, 1, 1)
    pinv = _STAIN_PINV.to(device=device, dtype=dtype)

    safe_rgb = rgb_01.clamp(min=1e-4, max=1.0)
    od = torch.clamp(-torch.log(safe_rgb / i_0), min=0.0)
    conc = torch.einsum("sc,bchw->bshw", pinv, od)
    d_h = torch.clamp(conc[:, 0:1], min=0.0)
    d_e = torch.clamp(conc[:, 1:2], min=0.0)
    return d_h, d_e


def _white_balance_gt_01(gt_01: torch.Tensor) -> torch.Tensor:
    """Safely normalize bright slide background to 0.965 only when glass is actually present."""
    b, c, h, w = gt_01.shape
    stride = 4 if min(h, w) >= 512 else (2 if min(h, w) >= 128 else 1)
    sub = gt_01[:, :, ::stride, ::stride].reshape(b, c, -1)
    bg_q95 = torch.quantile(sub.float(), 0.95, dim=2, keepdim=True).to(dtype=gt_01.dtype)
    bg_lum = (0.299 * bg_q95[:, 0:1] + 0.587 * bg_q95[:, 1:2] + 0.114 * bg_q95[:, 2:3]).view(b, 1, 1, 1)
    i_0 = torch.tensor(_I_0, device=gt_01.device, dtype=gt_01.dtype).view(1, 3, 1, 1)
    # Never boost dense-tissue GT crops whose q95 is below bright glass (>= 0.68)
    raw_scale = (i_0 / bg_q95.view(b, c, 1, 1).clamp(min=0.65)).clamp(0.85, 1.40)
    scale = torch.where(bg_lum >= 0.68, raw_scale, torch.ones_like(raw_scale))
    return (gt_01 * scale).clamp(0.0, 1.0)


def _rgb_luminance(rgb_01: torch.Tensor) -> torch.Tensor:
    """Compute Rec.601 luminance (B, 1, H, W) from RGB [0, 1]."""
    return (
        0.299 * rgb_01[:, 0:1]
        + 0.587 * rgb_01[:, 1:2]
        + 0.114 * rgb_01[:, 2:3]
    )


def _compute_stain_spatial_features(
    rgb_01: torch.Tensor,
    m_tissue: torch.Tensor,
    detach_inputs: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 5D feature map [d_h, d_e, lap_h, grad_e, lum] and closed tissue mask."""
    if detach_inputs:
        rgb_01 = rgb_01.detach()
    d_h, d_e = deconvolve_he_concentrations(rgb_01)

    k5 = _INV_LOG_K5.to(device=d_h.device, dtype=d_h.dtype)
    k7 = _INV_LOG_K7.to(device=d_h.device, dtype=d_h.dtype)
    lap_5 = F.conv2d(F.pad(d_h, (2, 2, 2, 2), mode="reflect"), k5)
    lap_7 = F.conv2d(F.pad(d_h, (3, 3, 3, 3), mode="reflect"), k7)
    lap_h = 0.5 * (lap_5 + lap_7)

    # Local 5x5 gradient magnitude on Eosin concentration (smooth pink stroma vs crisp edges)
    de_pad = F.pad(d_e, (0, 1, 0, 1), mode="replicate")
    dx = de_pad[:, :, :-1, 1:] - de_pad[:, :, :-1, :-1]
    dy = de_pad[:, :, 1:, :-1] - de_pad[:, :, :-1, :-1]
    grad_mag = torch.sqrt(dx * dx + dy * dy + 1e-6)
    grad_e = F.avg_pool2d(
        F.pad(grad_mag, (2, 2, 2, 2), mode="reflect"),
        kernel_size=5,
        stride=1,
        padding=0,
    )

    lum = _rgb_luminance(rgb_01)

    # Morphological closing on tissue mask captures internal white goblet vacuoles & crypt lumens
    # without expanding exterior tissue boundaries onto empty slide glass.
    mt = m_tissue.to(device=rgb_01.device, dtype=rgb_01.dtype).clamp(0.0, 1.0)
    mt_dil = F.max_pool2d(mt, kernel_size=9, stride=1, padding=4)
    mt_closed = -F.max_pool2d(-mt_dil, kernel_size=9, stride=1, padding=4)
    mt_eff = torch.maximum(mt, mt_closed)

    feats_5d = torch.cat([d_h, d_e, lap_h, grad_e, lum], dim=1)
    return feats_5d, mt_eff, d_h, d_e


def _sample_canonical_he_5d(
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample canonical diagnostic H&E 5D distribution: nuclei (28%), stroma (65%), lumens (7%)."""
    n_nuc = max(1, int(round(0.28 * num_samples)))
    n_lum = max(1, int(round(0.07 * num_samples)))
    n_str = max(1, num_samples - n_nuc - n_lum)

    def _randn(n: int, mean: float, std: float, lo: float, hi: float) -> torch.Tensor:
        return (mean + std * torch.randn(n, device=device, dtype=dtype)).clamp(lo, hi)

    # 1. Crisp deep blue-violet Hematoxylin nuclei
    nuc = torch.stack(
        [
            _randn(n_nuc, 1.65, 0.25, 0.95, 2.50),
            _randn(n_nuc, 0.10, 0.05, 0.00, 0.30),
            _randn(n_nuc, 0.20, 0.07, 0.07, 0.40),
            _randn(n_nuc, 0.05, 0.03, 0.00, 0.18),
            _randn(n_nuc, 0.24, 0.06, 0.10, 0.42),
        ],
        dim=1,
    )
    # 2. Smooth warm pink Eosin stroma (never over-saturated crimson)
    str_px = torch.stack(
        [
            _randn(n_str, 0.08, 0.05, 0.00, 0.28),
            _randn(n_str, 0.78, 0.16, 0.38, 1.25),
            _randn(n_str, -0.02, 0.04, -0.20, 0.12),
            _randn(n_str, 0.06, 0.03, 0.01, 0.18),
            _randn(n_str, 0.66, 0.06, 0.48, 0.82),
        ],
        dim=1,
    )
    # 3. Open white goblet cell vacuoles & crypt lumens
    lum_px = torch.stack(
        [
            _randn(n_lum, 0.02, 0.02, 0.00, 0.08),
            _randn(n_lum, 0.03, 0.03, 0.00, 0.10),
            _randn(n_lum, 0.00, 0.02, -0.08, 0.08),
            _randn(n_lum, 0.02, 0.02, 0.00, 0.10),
            _randn(n_lum, 0.94, 0.03, 0.86, 0.98),
        ],
        dim=1,
    )
    return torch.cat([nuc, str_px, lum_px], dim=0)


def _sample_tissue_vectors(
    feats_5d: torch.Tensor,
    mask: torch.Tensor,
    max_points: int = 4096,
) -> Optional[torch.Tensor]:
    """Gather up to max_points 5D vectors from valid tissue pixels (mask > 0.35)."""
    valid = (mask[:, 0] > 0.35)
    coords = torch.nonzero(valid, as_tuple=False)
    n_valid = coords.shape[0]
    if n_valid < 8:
        return None
    if n_valid > max_points:
        perm = torch.randperm(n_valid, device=feats_5d.device)[:max_points]
        coords = coords[perm]
    b_idx, y_idx, x_idx = coords[:, 0], coords[:, 1], coords[:, 2]
    return feats_5d[b_idx, :, y_idx, x_idx]  # (N, 5)


def compute_joint_stain_spatial_swd_loss(
    rec_m11: torch.Tensor,
    gt_m11: torch.Tensor,
    m_t_rec: torch.Tensor,
    m_t_gt: torch.Tensor,
    stain_conc: Optional[torch.Tensor] = None,
    num_projections: int = 64,
    num_quantiles: int = 64,
) -> torch.Tensor:
    """5D Sliced Wasserstein Distance on [d_h, d_e, lap_h, grad_e, lum] + mutual exclusivity + glass."""
    rec_01 = (rec_m11 + 1.0) * 0.5
    with torch.no_grad():
        gt_01 = (gt_m11 + 1.0) * 0.5
        gt_wb_01 = _white_balance_gt_01(gt_01)
        gt_5d, mt_gt_eff, _, _ = _compute_stain_spatial_features(
            gt_wb_01, m_t_gt, detach_inputs=True
        )

    rec_5d, mt_rec_eff, d_h_rec, d_e_rec = _compute_stain_spatial_features(
        rec_01, m_t_rec, detach_inputs=False
    )

    rec_vecs = _sample_tissue_vectors(rec_5d, mt_rec_eff, max_points=4096)
    if rec_vecs is not None:
        with torch.no_grad():
            gt_vecs = _sample_tissue_vectors(gt_5d, mt_gt_eff, max_points=4096)
            n_target = rec_vecs.shape[0]
            if gt_vecs is not None and gt_vecs.shape[0] >= 16:
                n_gt = max(1, int(round(0.75 * n_target)))
                n_canon = max(1, n_target - n_gt)
                idx_gt = torch.randint(
                    0, gt_vecs.shape[0], (n_gt,), device=rec_vecs.device
                )
                canon_vecs = _sample_canonical_he_5d(
                    n_canon, device=rec_vecs.device, dtype=rec_vecs.dtype
                )
                tgt_vecs = torch.cat([gt_vecs[idx_gt], canon_vecs], dim=0)
            else:
                tgt_vecs = _sample_canonical_he_5d(
                    n_target, device=rec_vecs.device, dtype=rec_vecs.dtype
                )

        # Random 5D unit projections
        proj = torch.randn(5, num_projections, device=rec_vecs.device, dtype=rec_vecs.dtype)
        proj = F.normalize(proj, dim=0, eps=1e-6)

        rec_proj = torch.sort(rec_vecs @ proj, dim=0).values  # (N_r, P)
        tgt_proj = torch.sort(tgt_vecs @ proj, dim=0).values  # (N_t, P)

        # Interpolate both sorted projections onto num_quantiles uniform quantiles
        rec_q = F.interpolate(
            rec_proj.t().unsqueeze(1),
            size=num_quantiles,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        tgt_q = F.interpolate(
            tgt_proj.t().unsqueeze(1),
            size=num_quantiles,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        loss_swd = F.l1_loss(rec_q, tgt_q)
    else:
        loss_swd = rec_m11.sum() * 0.0

    # Stain mutual exclusivity & zero empty-glass dye regularizers
    if stain_conc is not None:
        c_h = stain_conc[:, 0:1]
        c_e = stain_conc[:, 1:2]
    else:
        c_h = d_h_rec
        c_e = d_e_rec

    mt_raw = m_t_rec.to(device=c_h.device, dtype=c_h.dtype).clamp(0.0, 1.0)
    mutual_excl = (c_h * c_e) / (c_h + c_e + 0.15)
    loss_excl = (mutual_excl * mt_raw).sum() / (mt_raw.sum() + 1e-6)

    glass_mask = (1.0 - mt_raw).clamp(0.0, 1.0)
    loss_glass_dye = ((c_h + c_e) * glass_mask).sum() / (glass_mask.sum() + 1e-6)

    return loss_swd + 0.5 * loss_excl + 0.5 * loss_glass_dye


def compute_multiscale_gan_d_loss(
    d_real_logits: List[torch.Tensor],
    d_fake_logits: List[torch.Tensor],
) -> torch.Tensor:
    """Hinge + LSGAN hybrid discriminator loss across all pyramid scales."""
    if not d_real_logits or len(d_real_logits) != len(d_fake_logits):
        raise ValueError("d_real_logits and d_fake_logits must be non-empty and match in length.")

    total = d_real_logits[0].new_zeros(())
    for r_logit, f_logit in zip(d_real_logits, d_fake_logits):
        hinge = 0.5 * (F.relu(1.0 - r_logit).mean() + F.relu(1.0 + f_logit).mean())
        lsgan = 0.5 * (((r_logit - 1.0) ** 2).mean() + (f_logit ** 2).mean())
        total = total + (0.5 * hinge + 0.5 * lsgan)
    return total / float(len(d_real_logits))


def compute_multiscale_gan_g_and_fm_loss(
    d_fake_logits: List[torch.Tensor],
    d_fake_feats: List[List[torch.Tensor]],
    d_real_feats: List[List[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generator Hinge+LSGAN adversarial loss + Shift-Invariant Discriminator Feature Matching."""
    if not d_fake_logits:
        raise ValueError("d_fake_logits must be non-empty.")

    loss_g = d_fake_logits[0].new_zeros(())
    for f_logit in d_fake_logits:
        hinge_g = -f_logit.mean()
        lsgan_g = 0.5 * ((f_logit - 1.0) ** 2).mean()
        loss_g = loss_g + (0.5 * hinge_g + 0.5 * lsgan_g)
    loss_g = loss_g / float(len(d_fake_logits))

    # Shift-invariant feature matching: spatial mean, std, and channel Gram correlations
    loss_fm = d_fake_logits[0].new_zeros(())
    pair_count = 0
    for scale_fake, scale_real in zip(d_fake_feats, d_real_feats):
        for f_fake, f_real in zip(scale_fake, scale_real):
            f_r = f_real.detach()
            mu_f = f_fake.mean(dim=(2, 3))
            mu_r = f_r.mean(dim=(2, 3))
            std_f = torch.sqrt(f_fake.var(dim=(2, 3), unbiased=False) + 1e-6)
            std_r = torch.sqrt(f_r.var(dim=(2, 3), unbiased=False) + 1e-6)

            # Channel Gram correlation matrix across flattened spatial tokens
            ff_flat = F.normalize(f_fake.flatten(2), dim=2, eps=1e-6)
            fr_flat = F.normalize(f_r.flatten(2), dim=2, eps=1e-6)
            gram_f = torch.bmm(ff_flat, ff_flat.transpose(1, 2))
            gram_r = torch.bmm(fr_flat, fr_flat.transpose(1, 2))

            loss_fm = loss_fm + (
                F.l1_loss(mu_f, mu_r)
                + F.l1_loss(std_f, std_r)
                + F.l1_loss(gram_f, gram_r)
            )
            pair_count += 1

    if pair_count > 0:
        loss_fm = loss_fm / float(pair_count)
    return loss_g, loss_fm


def compute_r1_gradient_penalty(
    netD: nn.Module,
    real_m11: torch.Tensor,
) -> torch.Tensor:
    """Standard R1 gradient penalty (0.5 * ||grad_x D(x)||^2) on real H&E patches."""
    real_in = real_m11.detach().clone().requires_grad_(True)
    d_out = netD(real_in)
    if isinstance(d_out, tuple):
        logits = d_out[0]
    else:
        logits = d_out
    if not isinstance(logits, (list, tuple)):
        logits = [logits]

    logit_sum = sum(l.sum() for l in logits)
    total_logits = max(1, sum(l.numel() for l in logits))
    grad = torch.autograd.grad(
        outputs=logit_sum,
        inputs=real_in,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    # Average squared gradient norm per patch logit so R1 is resolution-invariant across patch sizes
    grad_norm_sq = grad.float().pow(2).sum() / float(total_logits)
    return (0.5 * grad_norm_sq).to(dtype=real_m11.dtype)


def compute_coarse_structural_nce_loss(
    netG: nn.Module,
    x_m11: torch.Tensor,
    rec_m11: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
    num_patches: int = 256,
    tau: float = 0.07,
) -> torch.Tensor:
    """Coarse PatchNCE strictly at 1/4 and 1/8 encoder scales inside tissue mask."""
    _, _, h_in, w_in = x_m11.shape
    roi_limit = 1024
    if max(h_in, w_in) > roi_limit:
        ch, cw = min(roi_limit, h_in), min(roi_limit, w_in)
        y0 = int(torch.randint(0, max(1, h_in - ch + 1), (1,), device=rec_m11.device).item()) if h_in > ch else 0
        x0 = int(torch.randint(0, max(1, w_in - cw + 1), (1,), device=rec_m11.device).item()) if w_in > cw else 0
        x_m11 = x_m11[:, :, y0 : y0 + ch, x0 : x0 + cw]
        rec_m11 = rec_m11[:, :, y0 : y0 + ch, x0 : x0 + cw]
        if m_tissue is not None:
            m_tissue = m_tissue[:, :, y0 : y0 + ch, x0 : x0 + cw]
        _, _, h_in, w_in = x_m11.shape
    with torch.no_grad():
        feats_x = netG.encode_coarse_features(x_m11.detach())
    feats_rec = netG.encode_coarse_features(rec_m11)

    total_nce = rec_m11.new_zeros(())
    num_scales = len(feats_rec)
    for f_x, f_rec in zip(feats_x, feats_rec):
        _, c, hf, wf = f_rec.shape
        if hf > max(1, (h_in + 3) // 4) or wf > max(1, (w_in + 3) // 4):
            raise ValueError(
                f"Coarse NCE requires strictly <=1/4 resolution features, got {(hf, wf)} for input {(h_in, w_in)}"
            )

        q_map = F.normalize(F.instance_norm(f_rec), dim=1, eps=1e-6)
        k_map = F.normalize(F.instance_norm(f_x.detach()), dim=1, eps=1e-6)

        b = q_map.shape[0]
        if m_tissue is not None:
            mt_s = F.interpolate(
                m_tissue.to(device=q_map.device, dtype=q_map.dtype),
                size=(hf, wf),
                mode="area",
            )
        else:
            mt_s = torch.ones((b, 1, hf, wf), device=q_map.device, dtype=q_map.dtype)

        q_flat = q_map.permute(0, 2, 3, 1).reshape(b, hf * wf, c)
        k_flat = k_map.permute(0, 2, 3, 1).reshape(b, hf * wf, c)
        m_flat = mt_s.reshape(b, hf * wf)

        scale_loss = rec_m11.new_zeros(())
        valid_batches = 0
        for bi in range(b):
            valid_idx = torch.nonzero(m_flat[bi] > 0.35, as_tuple=False).squeeze(1)
            if valid_idx.numel() < 2:
                valid_idx = torch.arange(hf * wf, device=q_map.device)
            k_sample = min(num_patches, valid_idx.numel())
            if k_sample < 2:
                continue
            perm = torch.randperm(valid_idx.numel(), device=q_map.device)[:k_sample]
            chosen = valid_idx[perm]

            q_pts = q_flat[bi, chosen]  # (K, C)
            k_pts = k_flat[bi, chosen]  # (K, C)
            logits = torch.matmul(q_pts, k_pts.t()) / tau
            labels = torch.arange(k_sample, device=logits.device)
            scale_loss = scale_loss + F.cross_entropy(logits, labels)
            valid_batches += 1

        if valid_batches > 0:
            total_nce = total_nce + (scale_loss / float(valid_batches))

    return total_nce / float(max(1, num_scales))


def compute_macro_envelope_and_glass_loss(
    rec_m11: torch.Tensor,
    x_m11: torch.Tensor,
    m_glass: torch.Tensor,
    m_tissue: torch.Tensor,
) -> torch.Tensor:
    """Enforce clean white slide glass (0.965) and 32x32 normalized macro tissue density envelope."""
    rec_01 = (rec_m11 + 1.0) * 0.5
    x_01 = (x_m11.detach() + 1.0) * 0.5

    mg = (m_glass.to(device=rec_01.device, dtype=rec_01.dtype) > 0.5).to(dtype=rec_01.dtype)
    if mg.sum() > 0:
        loss_glass = (torch.abs(rec_01 - 0.965) * mg).sum() / (mg.sum() * rec_01.shape[1] + 1e-6)
    else:
        loss_glass = rec_01.sum() * 0.0

    mt = m_tissue.to(device=rec_01.device, dtype=rec_01.dtype).clamp(0.0, 1.0)
    lum_rec = _rgb_luminance(rec_01)
    lum_x = _rgb_luminance(x_01)

    dens_rec = (1.0 - lum_rec) * mt
    dens_x = (1.0 - lum_x) * mt

    _, _, h, w = dens_rec.shape
    k = min(32, h, w)
    stride = max(1, k // 2)
    env_rec = F.avg_pool2d(dens_rec, kernel_size=k, stride=stride)
    env_x = F.avg_pool2d(dens_x, kernel_size=k, stride=stride)
    env_mask = (F.avg_pool2d(mt, kernel_size=k, stride=stride) > 0.10).to(dtype=rec_01.dtype)

    if env_mask.sum() >= 2:
        denom = env_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        mu_r = (env_rec * env_mask).sum(dim=(2, 3), keepdim=True) / denom
        mu_x = (env_x * env_mask).sum(dim=(2, 3), keepdim=True) / denom
        std_r = torch.sqrt(((env_rec - mu_r) ** 2 * env_mask).sum(dim=(2, 3), keepdim=True) / denom + 1e-6)
        std_x = torch.sqrt(((env_x - mu_x) ** 2 * env_mask).sum(dim=(2, 3), keepdim=True) / denom + 1e-6)

        z_rec = (env_rec - mu_r) / (std_r + 0.02)
        z_x = (env_x - mu_x) / (std_x + 0.02)
        loss_env = (F.smooth_l1_loss(z_rec, z_x, reduction="none") * env_mask).sum() / (
            env_mask.sum() + 1e-6
        )
    else:
        loss_env = rec_01.sum() * 0.0

    return loss_glass + 0.5 * loss_env


class ShiftInvariantPathologyTeacher(nn.Module):
    """Frozen ResNet50 pathology feature extractor (Barlow Twins bt_rn50_ep200 if present)."""

    def __init__(self, weights_path: Optional[str] = None) -> None:
        super().__init__()
        backbone = tv_models.resnet50(weights=None)
        self.loaded_source = "random_init"

        candidate_paths = []
        if weights_path is not None:
            candidate_paths.append(Path(weights_path))
        candidate_paths.extend([_DEFAULT_BT_RN50_PATH, _ABS_BT_RN50_PATH])

        loaded_local = False
        for ckpt_path in candidate_paths:
            if ckpt_path.is_file():
                try:
                    try:
                        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    except Exception:
                        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict):
                        for key in ("state_dict", "model", "teacher", "backbone", "encoder"):
                            if key in ckpt and isinstance(ckpt[key], dict):
                                ckpt = ckpt[key]
                                break
                        cleaned = {}
                        for k, v in ckpt.items():
                            nk = k
                            for prefix in ("module.", "backbone.", "encoder."):
                                if nk.startswith(prefix):
                                    nk = nk[len(prefix):]
                            if not nk.startswith("fc."):
                                cleaned[nk] = v
                        backbone.load_state_dict(cleaned, strict=False)
                        self.loaded_source = f"bt_rn50:{ckpt_path.name}"
                        loaded_local = True
                        break
                except Exception as exc:
                    logger.warning("Failed loading teacher weights %s: %s", ckpt_path, exc)

        if not loaded_local:
            # Attempt automatic download of Lunit-IO TCGA H&E Barlow Twins ResNet50
            dl_target = Path("/tmp/bt_rn50_ep200.torch")
            if not dl_target.is_file():
                try:
                    import urllib.request
                    url = (
                        "https://github.com/lunit-io/benchmark-ssl-pathology/releases/"
                        "download/pretrained-weights/bt_rn50_ep200.torch"
                    )
                    urllib.request.urlretrieve(url, str(dl_target))
                except Exception:
                    pass
            if dl_target.is_file() and dl_target.stat().st_size > 1_000_000:
                try:
                    ckpt = torch.load(dl_target, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict):
                        for key in ("state_dict", "model", "teacher", "backbone", "encoder"):
                            if key in ckpt and isinstance(ckpt[key], dict):
                                ckpt = ckpt[key]
                                break
                        cleaned = {}
                        for k, v in ckpt.items():
                            nk = k
                            for prefix in ("module.", "backbone.", "encoder."):
                                if nk.startswith(prefix):
                                    nk = nk[len(prefix):]
                            if not nk.startswith("fc."):
                                cleaned[nk] = v
                        backbone.load_state_dict(cleaned, strict=False)
                        self.loaded_source = f"bt_rn50:{dl_target.name}"
                        loaded_local = True
                except Exception:
                    pass

        if not loaded_local:
            try:
                backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
                self.loaded_source = "imagenet_default"
            except Exception:
                self.loaded_source = "random_init"

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "ShiftInvariantPathologyTeacher":
        """Keep frozen teacher permanently in eval mode so BatchNorm stats never drift."""
        return super().train(False)

    def forward(self, img_m11: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, _, h, w = img_m11.shape
        if max(h, w) > 1536:
            scale = 1536.0 / float(max(h, w))
            nh = max(32, int(round(h * scale)))
            nw = max(32, int(round(w * scale)))
            img_m11 = F.interpolate(img_m11, size=(nh, nw), mode="bilinear", align_corners=False)
        img_01 = (img_m11 + 1.0) * 0.5
        mean = self.mean.to(device=img_01.device, dtype=img_01.dtype)
        std = self.std.to(device=img_01.device, dtype=img_01.dtype)
        x = (img_01 - mean) / std

        use_bf16 = bool(x.is_cuda and torch.cuda.is_bf16_supported())
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            f1 = self.layer1(x)
            f2 = self.layer2(f1)
            f3 = self.layer3(f2)
        return {"layer1": f1.float(), "layer2": f2.float(), "layer3": f3.float()}


def _masked_mean_std(
    feat: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute tissue-masked per-channel mean and std (B, C) and effective binary mask."""
    b, _, hf, wf = feat.shape
    m_down = F.interpolate(
        mask.to(device=feat.device, dtype=feat.dtype),
        size=(hf, wf),
        mode="area",
    )
    w = (m_down > 0.35).to(dtype=feat.dtype)
    # Fallback to all pixels for any batch item with empty tissue mask
    empty_b = w.sum(dim=(2, 3), keepdim=True) < 1.0
    if empty_b.any():
        w = torch.where(empty_b, torch.ones_like(w), w)

    w_sum = w.sum(dim=(2, 3)).clamp(min=1.0)  # (B, 1)
    mu = (feat * w).sum(dim=(2, 3)) / w_sum
    var = (((feat - mu[:, :, None, None]) ** 2) * w).sum(dim=(2, 3)) / w_sum
    std = torch.sqrt(var + 1e-6)
    return mu, std, w


def _non_local_ot_best_match(
    f_rec: torch.Tensor,
    f_gt: torch.Tensor,
    w_rec: torch.Tensor,
    w_gt: torch.Tensor,
    max_tokens: int = 2048,
) -> torch.Tensor:
    """Shift-invariant best-match cosine loss across all tissue tokens in rec and gt."""
    b, c, _, _ = f_rec.shape
    loss_ot = f_rec.new_zeros(())
    for bi in range(b):
        idx_r = torch.nonzero(w_rec[bi, 0] > 0.5, as_tuple=False)
        idx_g = torch.nonzero(w_gt[bi, 0] > 0.5, as_tuple=False)
        if idx_r.shape[0] == 0 or idx_g.shape[0] == 0:
            continue

        if idx_r.shape[0] > max_tokens:
            perm_r = torch.randperm(idx_r.shape[0], device=f_rec.device)[:max_tokens]
            idx_r = idx_r[perm_r]
        if idx_g.shape[0] > max_tokens:
            perm_g = torch.randperm(idx_g.shape[0], device=f_gt.device)[:max_tokens]
            idx_g = idx_g[perm_g]

        tok_r = F.normalize(f_rec[bi, :, idx_r[:, 0], idx_r[:, 1]].t(), dim=1, eps=1e-6)  # (Nr, C)
        tok_g = F.normalize(f_gt[bi, :, idx_g[:, 0], idx_g[:, 1]].t(), dim=1, eps=1e-6)  # (Ng, C)

        sim = torch.matmul(tok_r, tok_g.t())  # (Nr, Ng)
        fwd = (1.0 - sim.max(dim=1).values).mean()
        rev = (1.0 - sim.max(dim=0).values).mean()
        loss_ot = loss_ot + (0.7 * fwd + 0.3 * rev)

    return loss_ot / float(max(1, b))


def compute_pathology_gram_ot_loss(
    teacher: ShiftInvariantPathologyTeacher,
    rec_m11: torch.Tensor,
    gt_m11: torch.Tensor,
    m_t_rec: torch.Tensor,
    m_t_gt: torch.Tensor,
) -> torch.Tensor:
    """Tissue-masked DISTS + Gram correlation (layer1-3) + Non-Local OT cosine (layer2-3)."""
    feats_rec = teacher(rec_m11)
    with torch.no_grad():
        feats_gt = teacher(gt_m11)

    total_dists_gram = rec_m11.new_zeros(())
    total_ot = rec_m11.new_zeros(())
    layers = ("layer1", "layer2", "layer3")

    for name in layers:
        f_r = feats_rec[name]
        f_g = feats_gt[name].detach()

        mu_r, std_r, w_r = _masked_mean_std(f_r, m_t_rec)
        mu_g, std_g, w_g = _masked_mean_std(f_g, m_t_gt)

        # DISTS similarity on tissue-masked channel mean & std
        dists_mu = (1.0 - (2.0 * mu_r * mu_g + 1e-6) / (mu_r * mu_r + mu_g * mu_g + 1e-6)).mean()
        dists_std = (1.0 - (2.0 * std_r * std_g + 1e-6) / (std_r * std_r + std_g * std_g + 1e-6)).mean()
        stat_l1 = F.l1_loss(mu_r, mu_g) + F.l1_loss(std_r, std_g)

        # Tissue-masked channel Gram correlation (shift-invariant)
        fr_masked = F.normalize((f_r * w_r).flatten(2), dim=2, eps=1e-6)
        fg_masked = F.normalize((f_g * w_g).flatten(2), dim=2, eps=1e-6)
        gram_r = torch.bmm(fr_masked, fr_masked.transpose(1, 2))
        gram_g = torch.bmm(fg_masked, fg_masked.transpose(1, 2))
        loss_gram = F.l1_loss(gram_r, gram_g)

        total_dists_gram = total_dists_gram + (0.5 * (dists_mu + dists_std) + 0.5 * stat_l1 + loss_gram)

        if name in ("layer2", "layer3"):
            total_ot = total_ot + _non_local_ot_best_match(f_r, f_g, w_r, w_g)

    return (total_dists_gram / float(len(layers))) + (total_ot / 2.0)


__all__ = [
    "ShiftInvariantPathologyTeacher",
    "compute_coarse_structural_nce_loss",
    "compute_joint_stain_spatial_swd_loss",
    "compute_macro_envelope_and_glass_loss",
    "compute_multiscale_gan_d_loss",
    "compute_multiscale_gan_g_and_fm_loss",
    "compute_pathology_gram_ot_loss",
    "compute_r1_gradient_penalty",
    "deconvolve_he_concentrations",
]

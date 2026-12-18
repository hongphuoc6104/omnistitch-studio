"""Anti-Hallucination & Optical Resolution Verification Metrics for 4X->10X (2.5x) SR.

Implements ``docs_nckh/research/he_cut/SR_TEAM_4_ANTI_HALLUCINATION_EVAL.md``:
1. Phase-Aligned Cross-Image Fourier Ring Correlation (``compute_cross_frc``):
   - 2-DOF lossless Fourier phase ramp estimated once on the shared 4X low-pass band
     (``estimate_shared_lowpass_subpixel_shift``, Guizar-Sicairos local DFT refinement).
   - 1/7 & exact van Heel & Schatz (2005) 1/2-bit cutoffs, ``frc_sr_band_auc``, and
     ``frc_hf_halluc_excess`` (catches unsharp masking & dry Mie-grit amplification).
2. Beer-Lambert Biological Morphometry Parity (``compute_morphometry_parity``):
   - Locked to empirical CTU_P 10X_H&E Macenko vectors (``DATA_REPORT.md`` §7):
     nuclear fraction abs error & signed bias, 32x32 meso-grid nuclear density correlation,
     ±2 px tolerant nuclear Dice, and internal crypt-lumen/goblet white-area Dice & corr.
3. 1:1 Native Tissue LapVar Ratio + 4X PSF Optical Re-projection & NanoJ-SQUIRREL RSE/RSP
   (``compute_optical_reproj_and_lapvar``, ``evaluate_isotopic_triplet``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks

# Empirical CTU_P 10X_H&E Macenko SVD stain vectors (DATA_REPORT.md §7, theta_HE = 38.09 deg)
CTUP_10X_V_H: Tuple[float, float, float] = (0.6545, 0.6515, 0.3837)
CTUP_10X_V_E: Tuple[float, float, float] = (0.2141, 0.9750, 0.0588)


def _as_rgb01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    out = arr.astype(np.float32)
    if float(out.max()) > 2.0:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def _tukey_1d(n: int, alpha: float = 0.25) -> np.ndarray:
    if n <= 1 or alpha <= 0.0:
        return np.ones(max(1, n), dtype=np.float64)
    if alpha >= 1.0:
        return np.hanning(n).astype(np.float64)
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    lo = x < (0.5 * alpha)
    hi = x > (1.0 - 0.5 * alpha)
    w[lo] = 0.5 * (1.0 + np.cos(2.0 * math.pi / alpha * (x[lo] - 0.5 * alpha)))
    w[hi] = 0.5 * (1.0 + np.cos(2.0 * math.pi / alpha * (x[hi] - 1.0 + 0.5 * alpha)))
    return w


def estimate_frame_i0_rgb(rgb_01: np.ndarray, m_glass: Optional[np.ndarray] = None) -> np.ndarray:
    """Estimate RAW clean-glass incident RGB ``I_0`` in ``[0.45, 1.0]^3`` without altering pixels."""
    luma = 0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]
    chroma = rgb_01.max(axis=-1) - rgb_01.min(axis=-1)
    if m_glass is not None and int((m_glass > 0.5).sum()) >= 32:
        sel = m_glass > 0.5
    else:
        q92, q995 = np.percentile(luma, [92.0, 99.5])
        sel = (luma >= q92) & (luma <= q995 + 1e-5) & (chroma < 0.14)
        if int(sel.sum()) < 16:
            sel = luma >= np.percentile(luma, 95.0)
    i0 = np.median(rgb_01[sel], axis=0).astype(np.float64)
    return np.clip(i0, 0.45, 1.0)


def _od_norm_map(rgb_01: np.ndarray, m_glass: Optional[np.ndarray] = None) -> np.ndarray:
    i0 = estimate_frame_i0_rgb(rgb_01, m_glass)
    od10 = np.maximum(-np.log10(np.clip(rgb_01.astype(np.float64), 1.0 / 255.0, 1.0) / i0[None, None, :]), 0.0)
    return np.linalg.norm(od10, axis=-1)


def estimate_shared_lowpass_subpixel_shift(
    img_a_01: np.ndarray,
    img_c_01: np.ndarray,
    m_glass: Optional[np.ndarray] = None,
    lp_cutoff_cyc_px: float = 0.16,
    max_shift_px: float = 4.0,
) -> Tuple[float, float]:
    """Estimate 2-DOF rigid turret micro-shift ``(dy, dx)`` exclusively on shared 4X low-pass band."""
    s1 = _od_norm_map(_as_rgb01(img_a_01), m_glass)
    s2 = _od_norm_map(_as_rgb01(img_c_01), m_glass)
    h, w = s1.shape
    win = np.outer(_tukey_1d(h, 0.25), _tukey_1d(w, 0.25))
    w_sum = float(win.sum()) + 1e-12
    u1 = win * (s1 - float((win * s1).sum()) / w_sum)
    u2 = win * (s2 - float((win * s2).sum()) / w_sum)

    f1 = np.fft.fft2(u1)
    f2 = np.fft.fft2(u2)
    fy = np.fft.fftfreq(h, d=1.0)[:, None]
    fx = np.fft.fftfreq(w, d=1.0)[None, :]
    fr = np.sqrt(fy * fy + fx * fx)
    lp_w2 = np.exp(-((fr / max(lp_cutoff_cyc_px, 1e-3)) ** 4))

    cross = (f1 * np.conj(f2)) * lp_w2
    corr = np.fft.fftshift(np.real(np.fft.ifft2(cross)))
    cy, cx = h // 2, w // 2
    rad = min(int(math.ceil(max_shift_px)), cy - 2, cx - 2)
    if rad < 1:
        return 0.0, 0.0
    sub = corr[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    dy0 = float((cy - rad + iy) - cy)
    dx0 = float((cx - rad + ix) - cx)

    offsets = np.linspace(-0.75, 0.75, 31, dtype=np.float64)
    cand_y = dy0 + offsets
    cand_x = dx0 + offsets
    ey = np.exp(1j * 2.0 * math.pi * np.outer(cand_y, fy[:, 0]))
    ex = np.exp(1j * 2.0 * math.pi * np.outer(fx[0, :], cand_x))
    surf = np.real(ey @ cross @ ex)
    sy_i, sx_i = np.unravel_index(int(np.argmax(surf)), surf.shape)
    dy, dx = float(cand_y[sy_i]), float(cand_x[sx_i])
    norm = math.hypot(dy, dx)
    if norm > max_shift_px and norm > 1e-9:
        dy *= max_shift_px / norm
        dx *= max_shift_px / norm
    return dy, dx


def compute_cross_frc(
    img_pred: np.ndarray,
    img_ref: np.ndarray,
    m_glass: Optional[np.ndarray] = None,
    pixel_size_um: float = 0.85,
    tukey_alpha: float = 0.25,
    align_shift: Optional[Tuple[float, float]] = None,
    sr_band: Tuple[float, float] = (0.16, 0.45),
) -> Dict[str, float]:
    """Compute Cross-Image FRC (1/7 & 1/2-bit cutoffs, SR-band AUC, HF Hallucination Excess)."""
    s1 = _od_norm_map(_as_rgb01(img_pred), m_glass)
    s2 = _od_norm_map(_as_rgb01(img_ref), m_glass)
    h, w = s1.shape
    L = min(h, w)
    r_max = L // 2
    if r_max < 6:
        raise ValueError(f"Crop too small for FRC: {(h, w)}")

    dy, dx = (float(align_shift[0]), float(align_shift[1])) if align_shift is not None else (0.0, 0.0)
    win = np.outer(_tukey_1d(h, tukey_alpha), _tukey_1d(w, tukey_alpha))
    w_sum = float(win.sum()) + 1e-12
    u1 = win * (s1 - float((win * s1).sum()) / w_sum)
    u2 = win * (s2 - float((win * s2).sum()) / w_sum)

    F1_u = np.fft.fft2(u1)
    if abs(dy) > 1e-6 or abs(dx) > 1e-6:
        fy_u = np.fft.fftfreq(h, d=1.0)[:, None]
        fx_u = np.fft.fftfreq(w, d=1.0)[None, :]
        phase = np.exp(1j * 2.0 * math.pi * (fy_u * dy + fx_u * dx))
        if h % 2 == 0:
            phase[h // 2, :] = 1.0
        if w % 2 == 0:
            phase[:, w // 2] = 1.0
        F1_u = F1_u * phase

    F1 = np.fft.fftshift(F1_u)
    F2 = np.fft.fftshift(np.fft.fft2(u2))
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=1.0))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=1.0))[None, :]
    ring_idx = np.rint(np.sqrt(fy * fy + fx * fx) * float(L)).astype(np.int32)

    valid = (ring_idx >= 1) & (ring_idx <= r_max)
    rf = ring_idx[valid]
    num_r = np.bincount(rf, weights=np.real(F1[valid] * np.conj(F2[valid])), minlength=r_max + 1)[1 : r_max + 1]
    p1_r = np.bincount(rf, weights=np.abs(F1[valid]) ** 2, minlength=r_max + 1)[1 : r_max + 1]
    p2_r = np.bincount(rf, weights=np.abs(F2[valid]) ** 2, minlength=r_max + 1)[1 : r_max + 1]
    n_r = np.bincount(rf, minlength=r_max + 1)[1 : r_max + 1].astype(np.float64)

    frc_raw = np.clip(num_r / np.sqrt(np.maximum(p1_r * p2_r, 1e-20)), -1.0, 1.0)
    frc_sm = frc_raw.copy()
    if frc_sm.size >= 3:
        frc_sm[1:-1] = 0.25 * frc_raw[:-2] + 0.50 * frc_raw[1:-1] + 0.25 * frc_raw[2:]

    freqs = np.arange(1, r_max + 1, dtype=np.float64) / float(L)
    thr_1_7 = np.full_like(freqs, 1.0 / 7.0)
    sqrt_n = np.sqrt(np.maximum(n_r, 1.0))
    thr_half_bit = (0.2071 + 1.9102 / sqrt_n) / (1.2071 + 0.9102 / sqrt_n)

    def _first_crossing(curve: np.ndarray, thr: np.ndarray, start_idx: int = 2) -> float:
        diff = curve - thr
        s = min(start_idx, len(diff) - 1)
        if diff[s] < 0.0:
            return 0.0
        for i in range(s + 1, len(diff)):
            if diff[i] < 0.0:
                d0, d1 = float(diff[i - 1]), float(diff[i])
                return float(freqs[i - 1] + (d0 / max(d0 - d1, 1e-12)) * (freqs[i] - freqs[i - 1]))
        return 0.50

    f_1_7 = _first_crossing(frc_sm, thr_1_7)
    f_hb = _first_crossing(frc_sm, thr_half_bit)

    band_sel = (freqs >= sr_band[0]) & (freqs <= sr_band[1])
    sr_auc = float(np.mean(np.maximum(frc_raw[band_sel], 0.0))) if bool(band_sel.any()) else 0.0

    hf_sel = (freqs >= 0.20) & (freqs <= 0.45)
    if bool(hf_sel.any()):
        pred_hf_power = float(np.sum(p1_r[hf_sel]))
        ref_hf_power = float(np.sum(p2_r[hf_sel]))
        ref_total_power = float(np.sum(p2_r))
        parseval_floor = 1e-5 * float(h * w) * float(h * w)
        hf_denom = max(ref_hf_power, 1e-4 * ref_total_power, parseval_floor)
        incoh_power = float(np.sum(p1_r[hf_sel] * (1.0 - np.maximum(frc_raw[hf_sel], 0.0) ** 2)))
        hf_halluc = float(incoh_power / hf_denom)
        hf_power_ratio = float(pred_hf_power / hf_denom)
        # 1.0-offset-corrected incoherent HF excess above matched real-10X spectrum (NX9 GATE-CAL-02):
        # Strictly above 4X Nyquist (0.20 cyc/px), a faithful spectrum-matched SR model has
        # incoh_power / ref_hf_power ~= 1.0 (excess == 0.0), while ringing/checkerboard pushes > 0.35.
        hf_power_excess = float(max(0.0, hf_halluc - 1.0))
    else:
        hf_halluc = 0.0
        hf_power_ratio = 0.0
        hf_power_excess = 0.0

    max_res_um = float(pixel_size_um) * float(L)
    res_1_7_um = min(max_res_um, float(pixel_size_um) / max(f_1_7, 1e-4)) if f_1_7 > 0.0 else max_res_um
    res_hb_um = min(max_res_um, float(pixel_size_um) / max(f_hb, 1e-4)) if f_hb > 0.0 else max_res_um
    return {
        "frc_f_1_7_cyc_px": round(f_1_7, 4),
        "frc_res_1_7_um": round(res_1_7_um, 3),
        "frc_f_half_bit_cyc_px": round(f_hb, 4),
        "frc_res_half_bit_um": round(res_hb_um, 3),
        "frc_sr_band_auc": round(sr_auc, 4),
        "frc_hf_halluc_excess": round(hf_halluc, 4),
        "frc_hf_power_ratio": round(hf_power_ratio, 4),
        "frc_hf_power_excess": round(hf_power_excess, 4),
    }


def cohort_frc_hf_power_excess(frc_hf_halluc_values: Sequence[float]) -> float:
    """Jensen-unbiased cohort-level 1.0-offset SR HF power excess (NX9/Wave-5.4).

    Applying the convex ReLU ``max(0, x - 1.0)`` *before* cohort averaging introduces
    strict upward Jensen bias (``E[max(0, X - 1)] >= max(0, E[X] - 1)``) whenever
    sparse glass-edge crops spike ``hf_halluc`` while the cohort mean stays <= 1.0.
    Computes ``max(0.0, mean(finite_values) - 1.0)`` directly on the cohort mean.
    """
    clean = [float(v) for v in frc_hf_halluc_values if v is not None and math.isfinite(float(v))]
    if not clean:
        return 0.0
    return float(max(0.0, float(np.mean(clean)) - 1.0))


def compute_morphometry_parity(
    img_pred: np.ndarray,
    img_ref: np.ndarray,
    m_tissue: Optional[np.ndarray] = None,
    m_glass: Optional[np.ndarray] = None,
    v_h: Sequence[float] = CTUP_10X_V_H,
    v_e: Sequence[float] = CTUP_10X_V_E,
    shift_tol_px: int = 2,
) -> Dict[str, float]:
    """Beer-Lambert Nuclear Fraction Parity & Crypt Lumen / Goblet White-Area Dice/Correlation."""
    p01 = _as_rgb01(img_pred)
    r01 = _as_rgb01(img_ref)
    if m_tissue is None or m_glass is None:
        t_ref = torch.from_numpy(r01.transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            mg_t, mt_t = compute_adaptive_tissue_glass_masks(t_ref)
        if m_glass is None:
            m_glass = mg_t[0, 0].numpy()
        if m_tissue is None:
            m_tissue = mt_t[0, 0].numpy()
    else:
        if m_tissue.dtype == np.uint8:
            m_tissue = m_tissue.astype(np.float32) / 255.0
        if m_glass.dtype == np.uint8:
            m_glass = m_glass.astype(np.float32) / 255.0

    vh = np.asarray(v_h, dtype=np.float64)
    vh = vh / np.linalg.norm(vh)
    ve = np.asarray(v_e, dtype=np.float64)
    ve = ve / np.linalg.norm(ve)
    M_pinv = np.linalg.pinv(np.stack([vh, ve], axis=1))

    def _deconv(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        i0 = estimate_frame_i0_rgb(rgb, m_glass)
        trans = np.clip(rgb.astype(np.float64) / i0[None, None, :], 1.0 / 255.0, 1.2)
        od10 = np.maximum(-np.log10(np.clip(trans, 1.0 / 255.0, 1.0)), 0.0)
        od_norm = np.linalg.norm(od10, axis=-1)
        conc = np.maximum(np.einsum("sc,hwc->hws", M_pinv, od10), 0.0)
        return conc[..., 0], conc[..., 1], od_norm, trans

    ch_p, ce_p, od_p, tr_p = _deconv(p01)
    ch_r, ce_r, od_r, tr_r = _deconv(r01)

    t_bin = m_tissue > 0.5
    if int(t_bin.sum()) < 32:
        t_bin = np.ones(p01.shape[:2], dtype=bool)
    t_cnt = float(t_bin.sum())

    nuc_p = t_bin & (od_p > 0.15) & (ch_p > ce_p)
    nuc_r = t_bin & (od_r > 0.15) & (ch_r > ce_r)
    fh_p = float(nuc_p.sum()) / t_cnt
    fh_r = float(nuc_r.sum()) / t_cnt

    def _tol_dice(mask_a: np.ndarray, mask_b: np.ndarray, tol: int) -> float:
        denom = float(mask_a.sum() + mask_b.sum())
        if denom < 1.0:
            return 1.0
        if tol <= 0:
            return 2.0 * float((mask_a & mask_b).sum()) / denom
        k = 2 * tol + 1
        ta = torch.from_numpy(mask_a.astype(np.float32))[None, None]
        tb = torch.from_numpy(mask_b.astype(np.float32))[None, None]
        da = F.max_pool2d(ta, k, stride=1, padding=tol)[0, 0].numpy() > 0.5
        db = F.max_pool2d(tb, k, stride=1, padding=tol)[0, 0].numpy() > 0.5
        return float(((mask_a & db).sum() + (mask_b & da).sum()) / denom)

    nuc_tol_dice = _tol_dice(nuc_p, nuc_r, int(shift_tol_px))

    k_grid = min(32, p01.shape[0], p01.shape[1])
    gp = F.avg_pool2d(
        torch.from_numpy((ch_p * t_bin).astype(np.float32))[None, None], k_grid, max(1, k_grid // 2)
    ).reshape(-1).numpy()
    gr = F.avg_pool2d(
        torch.from_numpy((ch_r * t_bin).astype(np.float32))[None, None], k_grid, max(1, k_grid // 2)
    ).reshape(-1).numpy()
    gp_c, gr_c = gp - gp.mean(), gr - gr.mean()
    den_n = float(np.sqrt((gp_c ** 2).sum() * (gr_c ** 2).sum()))
    r_nuc_32 = float((gp_c * gr_c).sum() / den_n) if den_n > 1e-10 else 1.0

    mt_t = torch.from_numpy(t_bin.astype(np.float32))[None, None]
    mt_dil = F.max_pool2d(mt_t, kernel_size=25, stride=1, padding=12)
    mt_env = (-F.max_pool2d(-mt_dil, kernel_size=25, stride=1, padding=12))[0, 0].numpy() > 0.5
    mg_t = torch.from_numpy((m_glass > 0.5).astype(np.float32))[None, None]
    mg_ext = (1.0 - F.max_pool2d(1.0 - mg_t, kernel_size=25, stride=1, padding=12))[0, 0].numpy() > 0.5
    mt_env = mt_env & (~mg_ext)

    def _white_maps(od_n: np.ndarray, tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lt = 0.299 * tr[..., 0] + 0.587 * tr[..., 1] + 0.114 * tr[..., 2]
        ct = tr.max(axis=-1) - tr.min(axis=-1)
        w_bin = mt_env & (od_n < 0.16) & (lt > 0.80) & (ct < 0.14)
        w_cont = np.clip((lt - 0.65) / 0.35, 0.0, 1.0) * mt_env
        return w_bin, w_cont

    wb_p, wc_p = _white_maps(od_p, tr_p)
    wb_r, wc_r = _white_maps(od_r, tr_r)
    white_dice = _tol_dice(wb_p, wb_r, 0)
    white_dice_tol2 = _tol_dice(wb_p, wb_r, int(shift_tol_px))

    k_w = min(8, p01.shape[0], p01.shape[1])
    wp = F.avg_pool2d(torch.from_numpy(wc_p.astype(np.float32))[None, None], k_w, max(1, k_w // 2)).reshape(-1).numpy()
    wr = F.avg_pool2d(torch.from_numpy(wc_r.astype(np.float32))[None, None], k_w, max(1, k_w // 2)).reshape(-1).numpy()
    wp_c, wr_c = wp - wp.mean(), wr - wr.mean()
    den_w = float(np.sqrt((wp_c ** 2).sum() * (wr_c ** 2).sum()))
    white_corr = float((wp_c * wr_c).sum() / den_w) if den_w > 1e-10 else 1.0

    return {
        "f_h_pred": round(fh_p, 4),
        "f_h_ref": round(fh_r, 4),
        "nuclear_frac_abs_err": round(abs(fh_p - fh_r), 4),
        "nuclear_frac_signed_bias": round(fh_p - fh_r, 4),
        "nuclear_density_corr_32": round(r_nuc_32, 4),
        "nuclear_dice_tol2": round(nuc_tol_dice, 4),
        "white_area_dice": round(white_dice, 4),
        "white_area_dice_tol2": round(white_dice_tol2, 4),
        "white_area_corr_8": round(white_corr, 4),
    }


def compute_optical_reproj_and_lapvar(
    img_pred_10x: np.ndarray,
    img_ref_10x: Optional[np.ndarray] = None,
    img_4x_champ: Optional[np.ndarray] = None,
    m_tissue_10x: Optional[np.ndarray] = None,
    sigma_10x: float = 1.10,
    scale: float = 2.5,
    real_10x_tissue_lapvar_ref: float = 51.87,
) -> Dict[str, float]:
    """1:1 native Tissue_LapVar_Ratio + 4X PSF optical re-projection error & NanoJ-SQUIRREL RSE/RSP."""
    p01 = _as_rgb01(img_pred_10x)
    if m_tissue_10x is None:
        with torch.no_grad():
            _, mt = compute_adaptive_tissue_glass_masks(torch.from_numpy(p01.transpose(2, 0, 1)).unsqueeze(0))
        t_mask = mt[0, 0].numpy() > 0.5
    else:
        t_mask = (m_tissue_10x > 127) if m_tissue_10x.dtype == np.uint8 else (m_tissue_10x > 0.5)
    if int(t_mask.sum()) < 16:
        t_mask = np.ones(p01.shape[:2], dtype=bool)

    def _tissue_lapvar_255(rgb01: np.ndarray) -> float:
        gray255 = (0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]).astype(np.float64) * 255.0
        lap = cv2.Laplacian(gray255, cv2.CV_64F)
        return float(lap[t_mask].var())

    lap_p = _tissue_lapvar_255(p01)
    out: Dict[str, float] = {
        "tissue_lap_var_1to1": round(lap_p, 4),
        "tissue_lap_var_ratio_vs_real10x": round(lap_p / max(real_10x_tissue_lapvar_ref, 1e-6), 4),
    }

    t_p = torch.from_numpy(p01.transpose(2, 0, 1)).unsqueeze(0).float()
    h10, w10 = int(t_p.shape[-2]), int(t_p.shape[-1])
    lr_hw = (max(1, int(round(h10 / scale))), max(1, int(round(w10 / scale))))
    rad = max(1, int(math.ceil(2.5 * sigma_10x)))
    coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / max(sigma_10x, 1e-4)) ** 2)
    k1d = k1d / k1d.sum()
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 2 * rad + 1, 2 * rad + 1).expand(3, 1, -1, -1)

    def _h4x(x: torch.Tensor) -> torch.Tensor:
        xb = F.conv2d(F.pad(x, (rad, rad, rad, rad), mode="reflect"), k2d, groups=3)
        return F.interpolate(xb, size=lr_hw, mode="area")

    p_lr = _h4x(t_p)

    if img_ref_10x is not None:
        r01 = _as_rgb01(img_ref_10x)
        lap_r = _tissue_lapvar_255(r01)
        out["tissue_lap_var_arm_c"] = round(lap_r, 4)
        out["tissue_lap_var_ratio_vs_arm_c"] = round(lap_p / max(lap_r, 1e-6), 4)
        r_lr = _h4x(torch.from_numpy(r01.transpose(2, 0, 1)).unsqueeze(0).float())
        reproj_cross = round(float(F.l1_loss(p_lr, r_lr).item()), 5)
        out["reproj_4x_vs_arm_c_l1"] = reproj_cross
        out["reproj_4x_cross_capture_l1"] = reproj_cross

    if img_4x_champ is not None:
        c4_01 = _as_rgb01(img_4x_champ)
        t_4 = torch.from_numpy(c4_01.transpose(2, 0, 1)).unsqueeze(0).float()
        if t_4.shape[-2:] != lr_hw:
            t_4 = F.interpolate(t_4, size=lr_hw, mode="area")
        reproj_same = round(float(F.l1_loss(p_lr, t_4).item()), 5)
        out["reproj_4x_vs_4x_champ_l1"] = reproj_same
        out["reproj_4x_same_capture_l1"] = reproj_same
        out["squirrel_rse_4x"] = round(float(torch.sqrt(F.mse_loss(p_lr, t_4)).item()), 5)
        a = p_lr.reshape(-1) - p_lr.mean()
        b = t_4.reshape(-1) - t_4.mean()
        rsp = float((a * b).sum().item() / max(math.sqrt(float((a * a).sum() * (b * b).sum())), 1e-12))
        out["squirrel_rsp_4x"] = round(rsp, 5)
    return out


def evaluate_isotopic_triplet(
    arm_a_10x: np.ndarray,
    arm_b_10x: np.ndarray,
    arm_c_10x: np.ndarray,
    pred_4x_native: Optional[np.ndarray] = None,
    m_tissue_10x: Optional[np.ndarray] = None,
    m_glass_10x: Optional[np.ndarray] = None,
    pixel_size_um: float = 0.85,
) -> Dict[str, Any]:
    """Full Q1 evaluation on one co-registered ``(Arm A, Arm B, Arm C)`` triplet at 10X pitch."""
    dy_a, dx_a = estimate_shared_lowpass_subpixel_shift(arm_a_10x, arm_c_10x, m_glass=m_glass_10x)
    dy_b, dx_b = estimate_shared_lowpass_subpixel_shift(arm_b_10x, arm_c_10x, m_glass=m_glass_10x)
    frc_ac = compute_cross_frc(arm_a_10x, arm_c_10x, m_glass=m_glass_10x, pixel_size_um=pixel_size_um, align_shift=(dy_a, dx_a))
    frc_bc = compute_cross_frc(arm_b_10x, arm_c_10x, m_glass=m_glass_10x, pixel_size_um=pixel_size_um, align_shift=(dy_b, dx_b))
    morph_ac = compute_morphometry_parity(arm_a_10x, arm_c_10x, m_tissue=m_tissue_10x, m_glass=m_glass_10x)
    morph_bc = compute_morphometry_parity(arm_b_10x, arm_c_10x, m_tissue=m_tissue_10x, m_glass=m_glass_10x)
    opt_a = compute_optical_reproj_and_lapvar(arm_a_10x, arm_c_10x, pred_4x_native, m_tissue_10x)
    opt_b = compute_optical_reproj_and_lapvar(arm_b_10x, arm_c_10x, pred_4x_native, m_tissue_10x)

    return {
        "sr_capture_mode": "cross_capture",
        "shared_lowpass_shift_px": [round(dy_a, 3), round(dx_a, 3)],
        "arm_a_shift_px": [round(dy_a, 3), round(dx_a, 3)],
        "arm_b_shift_px": [round(dy_b, 3), round(dx_b, 3)],
        "arm_a": {"frc_vs_c": frc_ac, "morph_vs_c": morph_ac, "optics": opt_a},
        "arm_b": {"frc_vs_c": frc_bc, "morph_vs_c": morph_bc, "optics": opt_b},
        "sr_gain_b_minus_a": {
            "delta_frc_f_1_7_cyc_px": round(frc_bc["frc_f_1_7_cyc_px"] - frc_ac["frc_f_1_7_cyc_px"], 4),
            "delta_frc_f_half_bit_cyc_px": round(frc_bc["frc_f_half_bit_cyc_px"] - frc_ac["frc_f_half_bit_cyc_px"], 4),
            "res_improvement_half_bit_um": round(frc_ac["frc_res_half_bit_um"] - frc_bc["frc_res_half_bit_um"], 3),
            "delta_frc_sr_band_auc": round(frc_bc["frc_sr_band_auc"] - frc_ac["frc_sr_band_auc"], 4),
            "delta_frc_hf_power_excess": round(
                frc_bc["frc_hf_power_excess"] - frc_ac["frc_hf_power_excess"], 4
            ),
            "delta_white_area_dice_tol2": round(
                morph_bc["white_area_dice_tol2"] - morph_ac["white_area_dice_tol2"], 4
            ),
        },
    }

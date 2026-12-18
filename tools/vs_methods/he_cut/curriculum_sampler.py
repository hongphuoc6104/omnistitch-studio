"""Patient-balanced, dual-Nyquist-gated & histology-stratified curriculum sampler for HE-CUT.

Standalone, zero-extra-dependency sampling & bank-profiling module designed from cohort-wide
data forensics across CTU_P ``4X``, ``10X``, and ``4X_THÔ <-> 10X_THÔ`` SR banks (strictly
calibrated on ``train``/``val``, never ``test``; ``LAW-01..07``):

1. **Patient Dominance Rebalancing (``1 / N_p^alpha``, default ``alpha = 0.5``)**:
   Corrects severe patient frame skew (``22x-36x`` max/min; Gini ``0.45-0.53``) so dominant
   biopsies cannot monopolize minibatch gradients, increasing effective patient count
   ``N_eff`` by ``+64%..+120%`` while avoiding overfitting on 1-frame patients.
2. **Dual Spectral-Spatial Gate (True-Nyquist ``[0.35, 0.50] cyc/px`` + Eroded-Tissue 1:1
   LapVar + Nuclear Band ``[0.15, 0.35) cyc/px``)**:
   - Catches hidden ``0.70x`` (``2688x1512 -> 3840x2160``) upscaled frames from raw pixels
     even when filename/sidecar resolution flags are missing (``4X`` & ``10X`` H&E and
     ``4X_THÔ`` inputs in ``2.5x`` SR pairs).
   - Catches native-sensor optical defocus where thermal read noise keeps ``[0.35, 0.50]``
     elevated while nuclear-band energy and eroded-tissue 1:1 ``LapVar`` collapse
     (``AGENTS.md`` Invariant #2).
   - Evaluates focus strata independently for ``dense`` (``tissue_frac >= 0.50``) vs
     ``border`` (``tissue_frac < 0.50``) with a per-patient retention floor so mucosal-glass
     border crops are never cannibalized.
3. **Histology-Stratified Rebalancing & Annealed Hard-Negative Curriculum**:
   Decomposes each crop into 7 gastrointestinal biopsy compartments (``goblet_gland``,
   ``dense_inflam``, ``muscularis_fibrous``, ``mucosal_border``, ``tissue_fold``,
   ``generic_stroma``, ``glass_diluted``) and smoothly cosine-anneals sampling from clean
   dense diagnostic anchors (early steps) toward hard mucosal borders, goblet mucin
   vacuoles, dense inflammatory/lymphoid foci, muscularis bundles, thick folds, and
   illumination/anisotropy outliers (late steps), with optional Winsorized Online
   Hard-Example Mining (``OnlineHardExampleTracker``).
4. **Streaming-Safe & Multi-Worker-Safe Integration**:
   Profiles ``.npy`` memmaps in bounded chunks (``AGENTS.md`` Invariant #3), stores zero
   color-altered pixels (``AGENTS.md`` Invariant #4), and shares curriculum step state via
   ``torch`` shared memory so ``DataLoader(num_workers > 0)`` workers stay synchronized.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from tools.vs_bench.data import (
    compute_adaptive_tissue_glass_masks,
    white_balance_he_and_chromatic_mask,
)

from .patch_bank import BankDataset, _npy_shape

# Ordered canonical gastrointestinal biopsy strata
HISTOLOGY_STRATA: Tuple[str, ...] = (
    "generic_stroma",
    "goblet_gland",
    "dense_inflam",
    "muscularis_fibrous",
    "mucosal_border",
    "tissue_fold",
    "glass_diluted",
)
STRATUM_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(HISTOLOGY_STRATA)}

# Empirical CTU_P Macenko Beer-Lambert stain basis (DATA_REPORT.md §7)
_MACENKO_BASIS: Dict[str, np.ndarray] = {
    "4X": np.array([[0.6872, 0.6128, 0.3902], [0.1515, 0.9877, 0.0376]], dtype=np.float64),
    "10X": np.array([[0.6545, 0.6515, 0.3837], [0.2141, 0.9750, 0.0588]], dtype=np.float64),
}
_MACENKO_PINV: Dict[str, np.ndarray] = {
    mag: np.linalg.pinv(vec.T) for mag, vec in _MACENKO_BASIS.items()
}

# Physical defaults calibrated strictly on CTU_P train/val native 1:1 sensor statistics
_DEFAULT_NYQUIST_FLOOR: Dict[Tuple[str, str], float] = {
    ("4X", "he"): 0.00105,
    ("4X", "tho"): 0.00120,
    ("10X", "he"): 0.00075,
    ("10X", "tho"): 0.00120,
    ("SR_4X_10X", "sr_pair"): 0.00090,
}
_DEFAULT_LAP_FLOOR: Dict[Tuple[str, str], float] = {
    ("4X", "he"): 45.0,
    ("4X", "tho"): 22.0,
    ("10X", "he"): 25.0,
    ("10X", "tho"): 25.0,
    ("SR_4X_10X", "sr_pair"): 25.0,
}
_DEFAULT_NUCLEAR_FLOOR: Dict[Tuple[str, str], float] = {
    ("4X", "he"): 0.0090,
    ("4X", "tho"): 0.0110,
    ("10X", "he"): 0.0080,
    ("10X", "tho"): 0.0140,
    ("SR_4X_10X", "sr_pair"): 0.0080,
}

# Target stratum mix at curriculum start (progress=0.0: clean foundation) vs end (progress=1.0: hard cases)
DEFAULT_EARLY_STRATA_MIX: Dict[str, float] = {
    "generic_stroma": 0.28,
    "goblet_gland": 0.30,
    "dense_inflam": 0.15,
    "muscularis_fibrous": 0.07,
    "mucosal_border": 0.14,
    "tissue_fold": 0.04,
    "glass_diluted": 0.02,
}
DEFAULT_LATE_STRATA_MIX: Dict[str, float] = {
    "generic_stroma": 0.14,
    "goblet_gland": 0.28,
    "dense_inflam": 0.18,
    "muscularis_fibrous": 0.10,
    "mucosal_border": 0.20,
    "tissue_fold": 0.09,
    "glass_diluted": 0.01,
}


# =============================================================================
# 1. 1:1 Sensor Forensics & Histological Stratification Primitives
# =============================================================================
@dataclass(frozen=True)
class CropForensics:
    """1:1 native-resolution quality, optical, and histological archetype measurements."""

    tissue_frac: float
    lap_var_tissue: float
    nyquist_energy: float
    nuclear_band_energy: float
    angular_anisotropy: float
    glass_i0_luma: float
    wb_green_cast: float
    green_clip_frac: float
    h_dominant_frac: float
    vacuole_lumen_frac: float
    vacuole_count: int
    structure_coherence: float
    fold_sat_frac: float
    stratum_id: int
    difficulty: float

    @property
    def stratum(self) -> str:
        return HISTOLOGY_STRATA[self.stratum_id]


def compute_radial_fft_metrics_1to1(gray_u8_or_f32: np.ndarray) -> Tuple[float, float, float]:
    """Compute exact 1:1 2D Hann-windowed radial FFT metrics without resampling.

    Returns:
        ``(nuclear_band_energy, nyquist_energy, angular_anisotropy)`` where:
        - ``nuclear_band_energy``: power fraction in ``[0.15, 0.35) cyc/px`` over ``[0.02, 0.50]``
        - ``nyquist_energy``: power fraction in ``[0.35, 0.50] cyc/px`` over ``[0.02, 0.50]``
        - ``angular_anisotropy``: 12-sector max/min power ratio in ``[0.10, 0.40] cyc/px``
    """
    arr = np.asarray(gray_u8_or_f32, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 16:
        return 0.0, 0.0, 1.0
    h, w = int(arr.shape[0]), int(arr.shape[1])
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    centered = (arr - float(arr.mean())) * (wy[:, None] * wx[None, :])
    spec = np.abs(np.fft.rfft2(centered)) ** 2

    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    fr = np.sqrt(fx * fx + fy * fy)

    valid = (fr >= 0.02) & (fr <= 0.50)
    tot = float(spec[valid].sum())
    if tot <= 1e-12:
        return 0.0, 0.0, 1.0

    nuc = float(spec[(fr >= 0.15) & (fr < 0.35)].sum()) / tot
    nyq = float(spec[(fr >= 0.35) & (fr <= 0.50)].sum()) / tot

    band = (fr >= 0.10) & (fr <= 0.40)
    ang = np.arctan2(fy, fx) % np.float32(math.pi)
    edges = np.linspace(0.0, math.pi, 13, dtype=np.float32)
    sector_means: List[float] = []
    for k in range(12):
        mask = band & (ang >= edges[k]) & (ang < edges[k + 1])
        if np.any(mask):
            sector_means.append(float(spec[mask].mean()))
    if len(sector_means) >= 2:
        aniso = float(max(sector_means) / max(min(sector_means), 1e-12))
        aniso = min(aniso, 100.0)
    else:
        aniso = 1.0
    return float(nuc), float(nyq), float(aniso)


def compute_eroded_tissue_laplacian_var_1to1(
    crop_u8: np.ndarray,
    tissue_mask_bool: np.ndarray,
    erode_px: int = 2,
) -> float:
    """1:1 native-sensor Laplacian variance strictly inside eroded tissue (Invariant #2)."""
    m = np.asarray(tissue_mask_bool, dtype=np.uint8)
    if erode_px > 0 and min(m.shape) >= (2 * erode_px + 3):
        k = 2 * int(erode_px) + 1
        m_er = cv2.erode(m, np.ones((k, k), dtype=np.uint8), iterations=1)
        if int(m_er.sum()) >= 64:
            m = m_er
    if int(m.sum()) < 32:
        return 0.0
    gray = (
        0.299 * crop_u8[..., 0].astype(np.float64)
        + 0.587 * crop_u8[..., 1].astype(np.float64)
        + 0.114 * crop_u8[..., 2].astype(np.float64)
    )
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[m > 0].var())


def _batch_tissue_masks(
    crops_u8: np.ndarray,
    is_he: bool,
    device: torch.device,
) -> np.ndarray:
    """Compute boolean foreground tissue masks ``(B, H, W)`` matching ``patch_bank.py``."""
    b, h, w = int(crops_u8.shape[0]), int(crops_u8.shape[1]), int(crops_u8.shape[2])
    if b == 0:
        return np.empty((0, h, w), dtype=bool)
    t = torch.from_numpy(np.ascontiguousarray(crops_u8)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    ds = 4 if min(h, w) >= 128 else 1
    t_sm = torch.nn.functional.avg_pool2d(t, ds) if ds > 1 else t
    with torch.no_grad():
        if is_he:
            _, m_tis, _ = white_balance_he_and_chromatic_mask(t_sm)
            flat_max = m_tis.amax(dim=(1, 2, 3))
            if bool((flat_max < 0.05).any().item()):
                _, m_adp = compute_adaptive_tissue_glass_masks(t_sm)
                m_tis = torch.where((flat_max < 0.05).view(-1, 1, 1, 1), m_adp, m_tis)
        else:
            _, m_tis = compute_adaptive_tissue_glass_masks(t_sm)
        if ds > 1:
            m_full = torch.nn.functional.interpolate(m_tis, size=(h, w), mode="nearest")
        else:
            m_full = m_tis
    return (m_full[:, 0] > 0.35).cpu().numpy()


def analyze_crop_forensics(
    crop_u8: np.ndarray,
    *,
    mag: str = "10X",
    domain: str = "he",
    tissue_mask_bool: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> CropForensics:
    """Run full 1:1 optical, spectral, and GI histological archetype analysis on one RGB crop."""
    mag_u = str(mag).upper()
    dom_l = str(domain).lower()
    is_he = dom_l == "he"
    if crop_u8.ndim != 3 or crop_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB crop, got shape={crop_u8.shape}")

    h, w = int(crop_u8.shape[0]), int(crop_u8.shape[1])
    if tissue_mask_bool is None:
        dev = device if device is not None else torch.device("cpu")
        tm = _batch_tissue_masks(crop_u8[None], is_he=is_he, device=dev)[0]
    else:
        tm = np.asarray(tissue_mask_bool, dtype=bool)

    tf = float(tm.mean())
    gray_f32 = (
        0.299 * crop_u8[..., 0].astype(np.float32)
        + 0.587 * crop_u8[..., 1].astype(np.float32)
        + 0.114 * crop_u8[..., 2].astype(np.float32)
    )
    lap_tis = compute_eroded_tissue_laplacian_var_1to1(crop_u8, tm, erode_px=2)
    nuc_e, nyq_e, aniso = compute_radial_fft_metrics_1to1(gray_f32)

    # Estimate local glass I0 RGB & green cast.
    # On 100%-tissue H&E crops (<32 exterior glass px), first check interior achromatic bright
    # pockets (crypt lumina / goblet mucin vacuoles); if none exist (solid pink stroma/muscle),
    # fall back to an achromatic gray white-point so Eosin is not subtracted out.
    gm = ~tm
    if int(gm.sum()) >= 32:
        i0_rgb = np.median(crop_u8[gm].astype(np.float64), axis=0)
    else:
        chroma_u8 = crop_u8.max(axis=-1).astype(np.int16) - crop_u8.min(axis=-1).astype(np.int16)
        achrom_bright = (chroma_u8 <= 18) & (gray_f32 >= 125.0)
        if is_he and int(achrom_bright.sum()) >= 32:
            i0_rgb = np.median(crop_u8[achrom_bright].astype(np.float64), axis=0)
        else:
            flat_rgb = crop_u8.reshape(-1, 3).astype(np.float64)
            i0_rgb = np.percentile(flat_rgb, 95.0, axis=0)
            if is_he and float(i0_rgb.max() - i0_rgb.min()) > 22.0:
                i0_anchor = max(float(i0_rgb[0]), float(i0_rgb[2]), 162.0 if mag_u == "4X" else 182.0)
                i0_rgb = np.array([i0_anchor, i0_anchor, i0_anchor], dtype=np.float64)
    i0_luma = float(0.299 * i0_rgb[0] + 0.587 * i0_rgb[1] + 0.114 * i0_rgb[2])
    wb_green_cast = float(i0_rgb[1] - 0.5 * (i0_rgb[0] + i0_rgb[2]))

    if int(tm.sum()) < 32 or tf < 0.12:
        return CropForensics(
            tissue_frac=tf,
            lap_var_tissue=lap_tis,
            nyquist_energy=nyq_e,
            nuclear_band_energy=nuc_e,
            angular_anisotropy=aniso,
            glass_i0_luma=i0_luma,
            wb_green_cast=wb_green_cast,
            green_clip_frac=0.0,
            h_dominant_frac=0.0,
            vacuole_lumen_frac=0.0,
            vacuole_count=0,
            structure_coherence=0.0,
            fold_sat_frac=0.0,
            stratum_id=STRATUM_TO_ID["glass_diluted"],
            difficulty=0.25,
        )

    # Morphological & optical compartment features (2x stride on >=256px for speed; LapVar & FFT stayed 1:1!)
    step = 2 if min(h, w) >= 256 else 1
    c_sub = crop_u8[::step, ::step].astype(np.float64)
    tm_sub = tm[::step, ::step]
    lum_sub = 0.299 * c_sub[..., 0] + 0.587 * c_sub[..., 1] + 0.114 * c_sub[..., 2]
    hs, ws = int(tm_sub.shape[0]), int(tm_sub.shape[1])

    green_clip_frac = float((crop_u8[..., 1][tm] <= 2).mean()) if is_he else 0.0

    h_dom = 0.0
    if is_he:
        i0_safe = np.maximum(i0_rgb, 35.0)
        od = np.maximum(-np.log10(np.clip(c_sub, 1.0, 255.0) / i0_safe[None, None, :]), 0.0)
        pinv = _MACENKO_PINV["4X" if mag_u == "4X" else "10X"]
        conc = np.maximum(od @ pinv.T, 0.0)
        ch, ce = conc[..., 0], conc[..., 1]
        h_dom = float((ch[tm_sub] > ce[tm_sub]).mean())
        od_norm = np.linalg.norm(od, axis=-1)
        # True thick tissue fold saturation: all RGB channels dark (not just G==0 from intense Eosin)
        fold_mask = (c_sub[..., 0] < 38.0) & (c_sub[..., 1] < 18.0) & (c_sub[..., 2] < 48.0) & tm_sub
        fold_sat_frac = float(fold_mask.sum()) / max(1.0, float(tm_sub.sum()))
        chroma_sub = c_sub.max(axis=-1) - c_sub.min(axis=-1)
        clear_cond = (
            ((~tm_sub) | ((od_norm < 0.14) & (chroma_sub <= 28.0)))
            & (lum_sub > 0.78 * max(i0_luma, 60.0))
        )
    else:
        fold_mask = (lum_sub < 0.30 * max(i0_luma, 60.0)) & tm_sub
        fold_sat_frac = float(fold_mask.sum()) / max(1.0, float(tm_sub.sum()))
        clear_cond = (~tm_sub) & (lum_sub > 0.80 * max(i0_luma, 60.0))

    # Intra-tissue goblet mucin vacuoles / clear crypt lumina strictly enclosed inside tissue
    k_sz = 21 if step == 2 else 15
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    closed = cv2.morphologyEx(tm_sub.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
    vac_bin = (closed & clear_cond).astype(np.uint8)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(vac_bin, connectivity=4)
    vac_area = 0
    vac_count = 0
    min_vac_area = 6 if step == 2 else 12
    max_vac_area = int(0.25 * hs * ws)
    for cid in range(1, n_lbl):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        interior = (x0 > 0) and (y0 > 0) and (x0 + bw < ws) and (y0 + bh < hs)
        if interior and (min_vac_area <= area <= max_vac_area):
            vac_area += area
            vac_count += 1
    vac_frac = float(vac_area) / max(1.0, float(hs * ws))

    # Structure-tensor coherence for muscularis mucosae / aligned fibrous bundles
    lum_f32 = (lum_sub / 255.0).astype(np.float32)
    ix = cv2.Sobel(lum_f32, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(lum_f32, cv2.CV_32F, 0, 1, ksize=3)
    jxx = float((ix[tm_sub] ** 2).mean())
    jyy = float((iy[tm_sub] ** 2).mean())
    jxy = float((ix[tm_sub] * iy[tm_sub]).mean())
    coherence = float(math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / (jxx + jyy + 1e-12))

    # Assign GI histological stratum (goblet crypts with basophilic rims take precedence over
    # pure inflammatory sheets unless Hematoxylin dominance is extreme >= 0.45)
    if tf < 0.50:
        stratum = "mucosal_border"
    elif fold_sat_frac >= 0.07:
        stratum = "tissue_fold"
    elif (vac_count >= 3 and vac_frac >= 0.018) and ((not is_he) or (0.05 <= h_dom < 0.45)):
        stratum = "goblet_gland"
    elif is_he and h_dom >= 0.28:
        stratum = "dense_inflam"
    elif (not is_he) and (float((lum_sub[tm_sub] < 0.52 * max(i0_luma, 60.0)).mean()) >= 0.45):
        stratum = "dense_inflam"
    elif coherence >= 0.26 and vac_frac < 0.025 and ((not is_he) or h_dom < 0.18):
        stratum = "muscularis_fibrous"
    else:
        stratum = "generic_stroma"

    # Continuous curriculum difficulty in [0, 1]:
    # low = clean dense generic stroma; high = borders, goblet vacuoles, dense inflam, folds, extreme I0/aniso
    border_term = 1.0 if tf < 0.50 else max(0.0, (0.75 - tf) / 0.25) * 0.4
    vac_term = min(1.0, vac_frac / 0.08)
    fold_term = min(1.0, fold_sat_frac / 0.12)
    inflam_term = min(1.0, max(0.0, (h_dom - 0.18) / 0.22)) if is_he else 0.0
    i0_ref = 158.0 if mag_u == "4X" else 185.0
    i0_outlier_term = min(1.0, abs(i0_luma - i0_ref) / 45.0)
    aniso_term = min(1.0, max(0.0, (aniso - 2.2) / 3.5))
    diff = (
        0.26 * border_term
        + 0.22 * vac_term
        + 0.20 * fold_term
        + 0.14 * inflam_term
        + 0.10 * i0_outlier_term
        + 0.08 * aniso_term
    )
    difficulty = float(max(0.0, min(1.0, diff)))

    return CropForensics(
        tissue_frac=tf,
        lap_var_tissue=lap_tis,
        nyquist_energy=nyq_e,
        nuclear_band_energy=nuc_e,
        angular_anisotropy=aniso,
        glass_i0_luma=i0_luma,
        wb_green_cast=wb_green_cast,
        green_clip_frac=green_clip_frac,
        h_dominant_frac=h_dom,
        vacuole_lumen_frac=vac_frac,
        vacuole_count=vac_count,
        structure_coherence=coherence,
        fold_sat_frac=fold_sat_frac,
        stratum_id=STRATUM_TO_ID[stratum],
        difficulty=difficulty,
    )


# =============================================================================
# 2. Bank Profile Container & Streaming Memmap Profiler
# =============================================================================
@dataclass
class BankCurriculumProfile:
    """Compact per-crop forensic arrays for one memmap bank (zero PII, cacheable `.npz`)."""

    n: int
    mag: str
    domain: str
    split: str
    tissue_frac: np.ndarray          # (N,) float32
    lap_var_tissue: np.ndarray       # (N,) float32
    nyquist_energy: np.ndarray       # (N,) float32
    nuclear_band_energy: np.ndarray  # (N,) float32
    angular_anisotropy: np.ndarray   # (N,) float32
    glass_i0_luma: np.ndarray        # (N,) float32
    h_dominant_frac: np.ndarray      # (N,) float32
    vacuole_lumen_frac: np.ndarray   # (N,) float32
    fold_sat_frac: np.ndarray        # (N,) float32
    stratum_ids: np.ndarray          # (N,) int32
    difficulty: np.ndarray           # (N,) float32
    is_native: np.ndarray            # (N,) uint8 (1=native 3840, 0=upscaled 2688)
    patient_ids: np.ndarray          # (N,) int32 (-1 if unknown; anonymized ordinal index)

    def save(self, path: Union[str, Path]) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp.npz")
        np.savez_compressed(
            str(tmp),
            meta=np.asarray([json.dumps({"n": self.n, "mag": self.mag, "domain": self.domain, "split": self.split})]),
            tissue_frac=self.tissue_frac.astype(np.float32),
            lap_var_tissue=self.lap_var_tissue.astype(np.float32),
            nyquist_energy=self.nyquist_energy.astype(np.float32),
            nuclear_band_energy=self.nuclear_band_energy.astype(np.float32),
            angular_anisotropy=self.angular_anisotropy.astype(np.float32),
            glass_i0_luma=self.glass_i0_luma.astype(np.float32),
            h_dominant_frac=self.h_dominant_frac.astype(np.float32),
            vacuole_lumen_frac=self.vacuole_lumen_frac.astype(np.float32),
            fold_sat_frac=self.fold_sat_frac.astype(np.float32),
            stratum_ids=self.stratum_ids.astype(np.int32),
            difficulty=self.difficulty.astype(np.float32),
            is_native=self.is_native.astype(np.uint8),
            patient_ids=self.patient_ids.astype(np.int32),
        )
        os.replace(tmp, dst)
        return dst

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BankCurriculumProfile":
        with np.load(str(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"][0]))
            return cls(
                n=int(meta["n"]),
                mag=str(meta["mag"]),
                domain=str(meta["domain"]),
                split=str(meta["split"]),
                tissue_frac=z["tissue_frac"].astype(np.float32),
                lap_var_tissue=z["lap_var_tissue"].astype(np.float32),
                nyquist_energy=z["nyquist_energy"].astype(np.float32),
                nuclear_band_energy=z["nuclear_band_energy"].astype(np.float32),
                angular_anisotropy=z["angular_anisotropy"].astype(np.float32),
                glass_i0_luma=z["glass_i0_luma"].astype(np.float32),
                h_dominant_frac=z["h_dominant_frac"].astype(np.float32),
                vacuole_lumen_frac=z["vacuole_lumen_frac"].astype(np.float32),
                fold_sat_frac=z["fold_sat_frac"].astype(np.float32),
                stratum_ids=z["stratum_ids"].astype(np.int32),
                difficulty=z["difficulty"].astype(np.float32),
                is_native=z["is_native"].astype(np.uint8),
                patient_ids=z["patient_ids"].astype(np.int32),
            )

    def summary(self) -> Dict[str, Any]:
        strata_hist = {
            HISTOLOGY_STRATA[sid]: int((self.stratum_ids == sid).sum())
            for sid in range(len(HISTOLOGY_STRATA))
        }
        valid_pats = self.patient_ids[self.patient_ids >= 0]
        pat_counts = list(Counter(valid_pats.tolist()).values()) if valid_pats.size else []
        return {
            "n": self.n,
            "mag": self.mag,
            "domain": self.domain,
            "split": self.split,
            "native_frac": round(float(self.is_native.mean()), 4) if self.n else 0.0,
            "border_frac": round(float((self.tissue_frac < 0.50).mean()), 4) if self.n else 0.0,
            "lap_var_tissue_median": round(float(np.median(self.lap_var_tissue)), 3) if self.n else 0.0,
            "nyquist_energy_median": round(float(np.median(self.nyquist_energy)), 6) if self.n else 0.0,
            "difficulty_median": round(float(np.median(self.difficulty)), 4) if self.n else 0.0,
            "n_patients": len(pat_counts),
            "patient_n_eff_raw": round(effective_patient_count(pat_counts), 2) if pat_counts else 0.0,
            "strata_counts": strata_hist,
        }


def encode_patient_ids(patient_hashes: Optional[Sequence[Union[str, int]]], n: int) -> np.ndarray:
    """Convert arbitrary patient hashes/IDs to anonymized compact int32 ordinals (``-1`` if absent)."""
    if patient_hashes is None:
        return np.full((n,), -1, dtype=np.int32)
    if len(patient_hashes) != n:
        raise ValueError(f"patient_hashes length {len(patient_hashes)} != bank length {n}")
    mapping: Dict[str, int] = {}
    out = np.empty((n,), dtype=np.int32)
    for i, ph in enumerate(patient_hashes):
        key = str(ph)
        if key not in mapping:
            mapping[key] = len(mapping)
        out[i] = mapping[key]
    return out


def infer_sr_patient_ids_from_meta(meta_path: Union[str, Path], n_expected: int) -> Optional[np.ndarray]:
    """Reconstruct approximate per-crop patient ordinals from ``{split}_sr_meta.json`` when lengths match."""
    mp = Path(meta_path)
    if not mp.is_file():
        return None
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None
    pairs = meta.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        return None
    expanded: List[str] = []
    for entry in pairs:
        ph = str(entry.get("patient_hash", ""))
        cnt = int(entry.get("crops", 0))
        if ph and cnt > 0:
            expanded.extend([ph] * cnt)
    if len(expanded) == n_expected:
        return encode_patient_ids(expanded, n_expected)
    # If blur QC pruned & stride-sampled keep_idx, scale proportionally as a fallback only if exact match fails
    return None


def profile_memmap_bank(
    npy_path: Union[str, Path],
    *,
    mag: str,
    domain: str,
    split: str = "train",
    is_native_flags: Optional[np.ndarray] = None,
    patient_hashes: Optional[Sequence[Union[str, int]]] = None,
    chunk_size: int = 64,
    device: Optional[torch.device] = None,
    cache_path: Optional[Union[str, Path]] = None,
) -> BankCurriculumProfile:
    """Stream through a memmapped ``(N, H, W, 3)`` uint8 ``.npy`` bank and extract 1:1 forensics."""
    src = Path(npy_path)
    shape = _npy_shape(src)
    n = int(shape[0])
    mag_u = str(mag).upper()
    dom_l = str(domain).lower()

    if cache_path is not None and Path(cache_path).is_file():
        cached = BankCurriculumProfile.load(cache_path)
        if cached.n == n and cached.mag == mag_u and cached.domain == dom_l:
            return cached

    if n == 0:
        empty_f = np.empty((0,), dtype=np.float32)
        return BankCurriculumProfile(
            n=0,
            mag=mag_u,
            domain=dom_l,
            split=split,
            tissue_frac=empty_f,
            lap_var_tissue=empty_f,
            nyquist_energy=empty_f,
            nuclear_band_energy=empty_f,
            angular_anisotropy=empty_f,
            glass_i0_luma=empty_f,
            h_dominant_frac=empty_f,
            vacuole_lumen_frac=empty_f,
            fold_sat_frac=empty_f,
            stratum_ids=np.empty((0,), dtype=np.int32),
            difficulty=empty_f,
            is_native=np.empty((0,), dtype=np.uint8),
            patient_ids=np.empty((0,), dtype=np.int32),
        )

    dev = device if device is not None else torch.device("cpu")
    is_he = dom_l == "he"

    # Load optional sidecars from bank directory if not supplied explicitly
    if is_native_flags is None and is_he:
        side_nat = src.parent / f"{split}_he_is_native.npy"
        if side_nat.is_file():
            arr_nat = np.load(str(side_nat)).reshape(-1)
            if arr_nat.shape[0] == n:
                is_native_flags = (arr_nat > 0).astype(np.uint8)
    nat_arr = (
        (np.asarray(is_native_flags).reshape(-1) > 0).astype(np.uint8)
        if is_native_flags is not None and len(is_native_flags) == n
        else np.ones((n,), dtype=np.uint8)
    )

    if patient_hashes is None:
        side_pat = src.parent / f"{split}_{dom_l}_patient_hashes.npy"
        if side_pat.is_file():
            arr_pat = np.load(str(side_pat), allow_pickle=False).reshape(-1)
            if arr_pat.shape[0] == n:
                patient_hashes = arr_pat.tolist()
    pat_ids = encode_patient_ids(patient_hashes, n)

    tissue_frac = np.zeros(n, dtype=np.float32)
    lap_var_tissue = np.zeros(n, dtype=np.float32)
    nyquist_energy = np.zeros(n, dtype=np.float32)
    nuclear_band_energy = np.zeros(n, dtype=np.float32)
    angular_anisotropy = np.zeros(n, dtype=np.float32)
    glass_i0_luma = np.zeros(n, dtype=np.float32)
    h_dominant_frac = np.zeros(n, dtype=np.float32)
    vacuole_lumen_frac = np.zeros(n, dtype=np.float32)
    fold_sat_frac = np.zeros(n, dtype=np.float32)
    stratum_ids = np.zeros(n, dtype=np.int32)
    difficulty = np.zeros(n, dtype=np.float32)

    mm = np.load(str(src), mmap_mode="r")
    cs = max(1, int(chunk_size))
    try:
        for s in range(0, n, cs):
            e = min(n, s + cs)
            blk = np.array(mm[s:e], dtype=np.uint8, copy=True)
            masks = _batch_tissue_masks(blk, is_he=is_he, device=dev)
            for j in range(e - s):
                f = analyze_crop_forensics(
                    blk[j],
                    mag=mag_u,
                    domain=dom_l,
                    tissue_mask_bool=masks[j],
                    device=dev,
                )
                idx = s + j
                tissue_frac[idx] = f.tissue_frac
                lap_var_tissue[idx] = f.lap_var_tissue
                nyquist_energy[idx] = f.nyquist_energy
                nuclear_band_energy[idx] = f.nuclear_band_energy
                angular_anisotropy[idx] = f.angular_anisotropy
                glass_i0_luma[idx] = f.glass_i0_luma
                h_dominant_frac[idx] = f.h_dominant_frac
                vacuole_lumen_frac[idx] = f.vacuole_lumen_frac
                fold_sat_frac[idx] = f.fold_sat_frac
                stratum_ids[idx] = f.stratum_id
                difficulty[idx] = f.difficulty
    finally:
        del mm

    profile = BankCurriculumProfile(
        n=n,
        mag=mag_u,
        domain=dom_l,
        split=split,
        tissue_frac=tissue_frac,
        lap_var_tissue=lap_var_tissue,
        nyquist_energy=nyquist_energy,
        nuclear_band_energy=nuclear_band_energy,
        angular_anisotropy=angular_anisotropy,
        glass_i0_luma=glass_i0_luma,
        h_dominant_frac=h_dominant_frac,
        vacuole_lumen_frac=vacuole_lumen_frac,
        fold_sat_frac=fold_sat_frac,
        stratum_ids=stratum_ids,
        difficulty=difficulty,
        is_native=nat_arr,
        patient_ids=pat_ids,
    )
    if cache_path is not None:
        profile.save(cache_path)
    return profile


# =============================================================================
# 3. Patient Balance, Dual Nyquist-Focus Gate, Strata & Annealed Curriculum
# =============================================================================
@dataclass
class CurriculumWeightConfig:
    """Hyperparameters governing patient balancing, dual gating, and curriculum annealing."""

    # Patient rebalancing: w_p = 1 / (N_p ** patient_power); 0.5 == 1/sqrt(N_p)
    patient_power: float = 0.5
    max_patient_boost: float = 6.0

    # Dual Spectral-Spatial Gate (True-Nyquist + Eroded-Tissue Focus + Nuclear Band)
    enable_nyquist_gate: bool = True
    nyquist_min_energy: Optional[float] = None  # None -> physical default by (mag, domain)
    nyquist_relative_floor: float = 0.35        # Also flag crops < 35% of cohort median Nyquist
    upscaled_weight: float = 0.0                # 0.0 drops hidden/flagged 0.70x upscaled crops
    focus_drop_pct: float = 18.0                # Stratified bottom quantile dropped in dense & border separately
    abs_min_lap_tissue: Optional[float] = None  # None -> physical default by (mag, domain)
    nuclear_band_floor: Optional[float] = None  # None -> physical default by (mag, domain)
    min_patient_keep_frac: float = 0.50         # Protect rare patients from ever being wiped out
    focus_soft_gamma: float = 0.30              # Continuous sharpness boost exponent

    # Histology-Stratified Mix & Annealed Curriculum Schedule
    warmup_frac: float = 0.15                   # First 15% steps stay at early clean foundation mix
    ramp_frac: float = 0.65                     # Ramp smoothly from warmup_frac -> warmup_frac + ramp_frac
    early_strata_mix: Optional[Mapping[str, float]] = None
    late_strata_mix: Optional[Mapping[str, float]] = None
    max_stratum_boost: float = 4.0              # Cap rare-stratum upsampling to avoid memorization
    difficulty_beta_start: float = -0.6         # Mild clean-tissue preference early
    difficulty_beta_end: float = 1.25           # Hard-negative focus (borders/goblet/folds/outliers) late

    # Online Hard-Example Mining (Winsorized anti-noise guard)
    ohem_max_mix: float = 0.30
    ohem_ema_decay: float = 0.90
    ohem_max_boost: float = 3.0


def effective_patient_count(weights_or_counts: Sequence[float]) -> float:
    """Inverse Herfindahl index ``N_eff = 1 / sum(p_k^2)`` measuring effective patient diversity."""
    arr = np.asarray(weights_or_counts, dtype=np.float64)
    arr = arr[arr > 0.0]
    if arr.size == 0:
        return 0.0
    p = arr / float(arr.sum())
    return float(1.0 / max(float((p * p).sum()), 1e-12))


def cosine_curriculum_phase(
    progress: float,
    warmup_frac: float = 0.15,
    ramp_frac: float = 0.65,
) -> float:
    """Smooth ``[0.0, 1.0]`` cosine annealing phase from clean foundation -> hard mastery."""
    p = float(max(0.0, min(1.0, progress)))
    w = float(max(0.0, min(0.95, warmup_frac)))
    r = float(max(1e-6, ramp_frac))
    if p <= w:
        return 0.0
    if p >= w + r:
        return 1.0
    u = (p - w) / r
    return float(0.5 * (1.0 - math.cos(math.pi * u)))


def compute_patient_balance_weights(
    patient_ids: np.ndarray,
    *,
    patient_power: float = 0.5,
    max_patient_boost: float = 6.0,
    active_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-crop patient balance weights ``w_i = (N_ref / N_{p(i)})^alpha``.

    When ``patient_power == 0.5``, each crop from a patient with ``N_p`` active crops gets
    weight proportional to ``1 / sqrt(N_p)``, so that patient's aggregate mass scales as
    ``sqrt(N_p)``. Unknown patient IDs (``< 0``) receive neutral weight ``1.0``.
    """
    pids = np.asarray(patient_ids, dtype=np.int32).reshape(-1)
    n = int(pids.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    alpha = float(max(0.0, min(1.0, patient_power)))
    valid_mask = pids >= 0
    if active_mask is not None:
        am = np.asarray(active_mask, dtype=bool).reshape(-1)
        if am.shape[0] != n:
            raise ValueError(f"active_mask length {am.shape[0]} != patient_ids length {n}")
        count_mask = valid_mask & am
    else:
        count_mask = valid_mask
    if alpha <= 0.0 or not np.any(count_mask):
        return np.ones((n,), dtype=np.float64)

    uniq, counts = np.unique(pids[count_mask], return_counts=True)
    if uniq.size <= 1:
        return np.ones((n,), dtype=np.float64)

    n_med = float(np.median(counts))
    cap = max(1.0, float(max_patient_boost))
    per_pat_w = np.clip(np.power(n_med / counts.astype(np.float64), alpha), 1.0 / cap, cap)
    lut = {int(u): float(pw) for u, pw in zip(uniq.tolist(), per_pat_w.tolist())}
    w = np.ones((n,), dtype=np.float64)
    for i in np.flatnonzero(valid_mask).tolist():
        w[i] = lut.get(int(pids[i]), 1.0)
    mean_ref = float(w[count_mask].mean()) if np.any(count_mask) else float(w.mean())
    return w / max(mean_ref, 1e-12)


def compute_dual_nyquist_focus_gate(
    profile: BankCurriculumProfile,
    cfg: CurriculumWeightConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply Dual Spectral-Spatial Gate (True-Nyquist + Stratified Eroded-Tissue Focus).

    Returns:
        ``(quality_weights, gate_stats)`` where rejected crops have weight ``0.0`` (or
        ``cfg.upscaled_weight`` for soft-downweighted upscaled crops) and passing crops have
        continuous sharpness weights in ``[0.6, 1.8]``.
    """
    n = int(profile.n)
    if n == 0:
        return np.empty((0,), dtype=np.float64), {"n": 0, "kept": 0}

    key = (profile.mag.upper(), profile.domain.lower())
    nyq = profile.nyquist_energy.astype(np.float64)
    nuc = profile.nuclear_band_energy.astype(np.float64)
    lv = profile.lap_var_tissue.astype(np.float64)
    tf = profile.tissue_frac.astype(np.float64)
    is_border = tf < 0.50
    is_native = profile.is_native.astype(bool)

    # --- Gate 1: True-Nyquist Spectral Gate (catches hidden 2688x1512 upscaled frames) ---
    nyq_pass = np.ones(n, dtype=bool)
    nyq_thr_used = 0.0
    if cfg.enable_nyquist_gate:
        abs_nyq = (
            float(cfg.nyquist_min_energy)
            if cfg.nyquist_min_energy is not None
            else _DEFAULT_NYQUIST_FLOOR.get(key, 0.0008)
        )
        # Use q75 (75% breakdown point) rather than median so even >50% upscaled contamination
        # (like CTU_P 4X train H&E at 50.88% 2688x1512) stays anchored in the native cluster.
        non_glass = tf >= 0.12
        ref_pool = nyq[non_glass] if np.any(non_glass) else nyq
        q75_nyq = float(np.percentile(ref_pool, 75.0))
        rel_nyq = float(cfg.nyquist_relative_floor) * q75_nyq
        nyq_thr_used = min(abs_nyq, rel_nyq) if q75_nyq > 0.0 else abs_nyq
        if q75_nyq >= 1.5 * abs_nyq:
            nyq_thr_used = max(abs_nyq, rel_nyq)
        nyq_pass = (nyq >= nyq_thr_used) & is_native
        # Safety: never allow Nyquist gate alone to empty a bank (<15% surviving)
        if float(nyq_pass.mean()) < 0.15 and np.any(is_native):
            fallback_thr = float(np.percentile(nyq[is_native], 25.0))
            nyq_pass = (nyq >= fallback_thr) & is_native
            nyq_thr_used = fallback_thr

        # Patient-level Nyquist consensus guard: if >=4 crops belong to a patient and <20% pass
        # True-Nyquist (e.g., 1 flat-glass noise fluke on a 100%-2688x1512 slide), reject the fluke
        # so patient-balance raking cannot amplify a single upscaled glass crop.
        pids_nyq = profile.patient_ids
        if np.any(pids_nyq >= 0):
            for u_pid in np.unique(pids_nyq[pids_nyq >= 0]).tolist():
                p_idx = np.flatnonzero(pids_nyq == u_pid)
                if p_idx.size >= 4 and float(nyq_pass[p_idx].mean()) < 0.20:
                    nyq_pass[p_idx] = False

    # --- Gate 2: Stratified Eroded-Tissue Focus + Nuclear-Band Gate (protects borders) ---
    abs_lap = (
        float(cfg.abs_min_lap_tissue)
        if cfg.abs_min_lap_tissue is not None
        else _DEFAULT_LAP_FLOOR.get(key, 25.0)
    )
    abs_nuc = (
        float(cfg.nuclear_band_floor)
        if cfg.nuclear_band_floor is not None
        else _DEFAULT_NUCLEAR_FLOOR.get(key, 0.008)
    )

    focus_pass = np.ones(n, dtype=bool)
    stratum_thrs: Dict[str, float] = {}
    drop_q = float(max(0.0, min(50.0, cfg.focus_drop_pct)))
    for label, flag in (("dense", False), ("border", True)):
        # Compute focus threshold within Nyquist-passing crops of each stratum
        idx = np.flatnonzero((is_border == flag) & nyq_pass)
        if idx.size < 2:
            idx = np.flatnonzero(is_border == flag)
        if idx.size < 2:
            continue
        q_lap = float(np.percentile(lv[idx], drop_q))
        # Cap hard floor at stratum median so no stratum loses >50%
        med_lap = float(np.percentile(lv[idx], 50.0))
        eff_lap = min(max(q_lap, abs_lap), med_lap)
        # Nuclear band acts as secondary rescue/check for optical defocus when LapVar is borderline
        med_nuc = float(np.percentile(nuc[idx], 50.0))
        eff_nuc = min(abs_nuc, 0.60 * med_nuc) if med_nuc > 0.0 else 0.0
        # Keep if clearly sharp OR borderline-sharp with strong nuclear-band energy
        pass_mask = (lv[idx] >= eff_lap) & ((nuc[idx] >= eff_nuc) | (lv[idx] >= 1.35 * eff_lap))
        # Never drop more than 50% of stratum
        if int(pass_mask.sum()) < max(1, idx.size // 2):
            order = np.argsort(-lv[idx], kind="mergesort")
            pass_mask = np.zeros(idx.size, dtype=bool)
            pass_mask[order[: max(1, idx.size // 2)]] = True
        focus_pass[idx] = pass_mask
        stratum_thrs[f"lap_thr_{label}"] = round(eff_lap, 3)

    keep_mask = nyq_pass & focus_pass

    # --- Per-patient survival floor protection ---
    rescued = 0
    pids = profile.patient_ids
    if np.any(pids >= 0) and cfg.min_patient_keep_frac > 0.0:
        by_pat: Dict[int, List[int]] = defaultdict(list)
        for i, pid in enumerate(pids.tolist()):
            if pid >= 0:
                by_pat[pid].append(i)
        for pid, idxs in by_pat.items():
            arr = np.asarray(idxs, dtype=np.int64)
            # Per-patient focus rescue applies strictly within Nyquist-passing crops when
            # Nyquist gating is active, so a 100%-upscaled 0.70x patient is never resurrected
            # when upscaled_weight == 0.0; in full-cohort mode (enable_nyquist_gate=False),
            # all patients (including 2688x1512) are protected equally.
            if cfg.enable_nyquist_gate:
                pool = arr[nyq_pass[arr]]
            elif cfg.upscaled_weight > 0.0:
                pool = arr
            else:
                pool = arr[is_native[arr]]
            if pool.size == 0:
                if cfg.upscaled_weight <= 0.0 and cfg.enable_nyquist_gate:
                    continue
                pool = arr
            min_keep = max(1, int(math.ceil(pool.size * float(cfg.min_patient_keep_frac))))
            cur_keep = int(keep_mask[pool].sum())
            if cur_keep < min_keep:
                # Rank by combined normalized Nyquist + tissue LapVar
                score = lv[pool] / max(float(np.median(lv[pool])), 1e-6) + nyq[pool] / max(float(np.median(nyq[pool])), 1e-6)
                order_desc = pool[np.argsort(-score, kind="mergesort")]
                need = order_desc[:min_keep]
                rescued += int((~keep_mask[need]).sum())
                keep_mask[need] = True

    if not np.any(keep_mask):
        keep_mask[:] = True

    # Continuous sharpness importance weight in [0.60, 1.80]
    w_qual = np.zeros(n, dtype=np.float64)
    kept_lv = lv[keep_mask]
    med_lv = max(1e-6, float(np.median(kept_lv)))
    if cfg.focus_soft_gamma > 0.0:
        w_qual[keep_mask] = np.clip(np.power(np.maximum(lv[keep_mask], 1e-6) / med_lv, float(cfg.focus_soft_gamma)), 0.60, 1.80)
    else:
        w_qual[keep_mask] = 1.0

    # Soft weight for flagged upscaled crops if configured (>0)
    if cfg.upscaled_weight > 0.0:
        soft_up = (~nyq_pass) & focus_pass
        w_qual[soft_up] = float(cfg.upscaled_weight) * 0.60

    stats = {
        "n": n,
        "kept": int(keep_mask.sum()),
        "kept_frac": round(float(keep_mask.mean()), 4),
        "nyquist_pass_frac": round(float(nyq_pass.mean()), 4),
        "nyquist_thr": round(nyq_thr_used, 6),
        "focus_pass_frac": round(float(focus_pass.mean()), 4),
        "border_kept_frac": round(float(keep_mask[is_border].mean()), 4) if np.any(is_border) else 1.0,
        "dense_kept_frac": round(float(keep_mask[~is_border].mean()), 4) if np.any(~is_border) else 1.0,
        "rescued_for_patient_floor": int(rescued),
        **stratum_thrs,
    }
    return w_qual, stats


def compute_curriculum_weights(
    profile: BankCurriculumProfile,
    progress: float = 0.0,
    cfg: Optional[CurriculumWeightConfig] = None,
    *,
    ohem_weights: Optional[np.ndarray] = None,
    precomputed_pat_weights: Optional[np.ndarray] = None,
    precomputed_qual_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute normalized per-crop sampling probabilities at curriculum ``progress in [0, 1]``.

    Combines four orthogonal factors:
    1. Patient dominance balance ``1 / N_p^alpha`` (default ``1 / sqrt(N_p)``)
    2. Dual True-Nyquist + Stratified Eroded-Tissue Focus Gate
    3. Cosine-annealed Histology-Stratified Rebalancing across the 7 GI strata
    4. Cosine-annealed Hard-Example Difficulty Tilt + optional Winsorized OHEM
    """
    c = cfg if cfg is not None else CurriculumWeightConfig()
    n = int(profile.n)
    if n == 0:
        return np.empty((0,), dtype=np.float64), {"n": 0, "progress": float(progress)}

    phase = cosine_curriculum_phase(progress, warmup_frac=c.warmup_frac, ramp_frac=c.ramp_frac)

    if precomputed_qual_weights is not None:
        w_qual = np.asarray(precomputed_qual_weights, dtype=np.float64)
        gate_stats: Dict[str, Any] = {}
    else:
        w_qual, gate_stats = compute_dual_nyquist_focus_gate(profile, c)

    w_pat = (
        np.asarray(precomputed_pat_weights, dtype=np.float64)
        if precomputed_pat_weights is not None
        else compute_patient_balance_weights(
            profile.patient_ids,
            patient_power=c.patient_power,
            max_patient_boost=c.max_patient_boost,
            active_mask=(w_qual > 0.0),
        )
    )

    base = np.maximum(0.0, w_pat * w_qual)
    if float(base.sum()) <= 0.0:
        base = np.ones(n, dtype=np.float64)

    # --- 3 & 4. Joint Histology-Stratified + Annealed Difficulty + Patient IPF Raking ---
    early_mix = dict(DEFAULT_EARLY_STRATA_MIX)
    if c.early_strata_mix:
        early_mix.update({str(k): float(v) for k, v in c.early_strata_mix.items()})
    late_mix = dict(DEFAULT_LATE_STRATA_MIX)
    if c.late_strata_mix:
        late_mix.update({str(k): float(v) for k, v in c.late_strata_mix.items()})

    target_mix = np.zeros(len(HISTOLOGY_STRATA), dtype=np.float64)
    for sid, sname in enumerate(HISTOLOGY_STRATA):
        target_mix[sid] = (1.0 - phase) * max(0.0, early_mix.get(sname, 0.0)) + phase * max(
            0.0, late_mix.get(sname, 0.0)
        )

    beta = (1.0 - phase) * float(c.difficulty_beta_start) + phase * float(c.difficulty_beta_end)
    diff = np.clip(profile.difficulty.astype(np.float64), 0.0, 1.0)
    w_diff = np.exp(beta * (diff - 0.5))

    sids = profile.stratum_ids
    comb = base * w_diff
    cap_s = max(1.0, float(c.max_stratum_boost))
    cap_p = max(1.0, float(c.max_patient_boost))

    # Precompute target patient marginal T_p ~ N_{p,active}^{1 - alpha} for 2-pass IPF raking
    pids = profile.patient_ids
    active_pat = (pids >= 0) & (comb > 0.0)
    has_pat_rake = (float(c.patient_power) > 0.0) and bool(np.any(active_pat))
    pat_groups: List[Tuple[np.ndarray, float]] = []
    if has_pat_rake:
        u_pids, u_cnts = np.unique(pids[active_pat], return_counts=True)
        if u_pids.size >= 2:
            raw_t = np.power(u_cnts.astype(np.float64), 1.0 - float(max(0.0, min(1.0, c.patient_power))))
            raw_t = raw_t / max(float(raw_t.sum()), 1e-12)
            for pid_val, tp in zip(u_pids.tolist(), raw_t.tolist()):
                pat_groups.append((np.flatnonzero((pids == pid_val) & (comb > 0.0)), float(tp)))
        else:
            has_pat_rake = False

    n_passes = 2 if has_pat_rake else 1
    for _ in range(n_passes):
        # Stratum marginal projection
        cur_mass = np.zeros(len(HISTOLOGY_STRATA), dtype=np.float64)
        for sid in range(len(HISTOLOGY_STRATA)):
            cur_mass[sid] = float(comb[sids == sid].sum())
        tot_cur = float(cur_mass.sum())
        present = cur_mass > 0.0
        t_present = target_mix * present
        if float(t_present.sum()) > 0.0 and tot_cur > 0.0:
            t_present = t_present / float(t_present.sum())
            emp_frac = cur_mass / tot_cur
            s_mult = np.ones(len(HISTOLOGY_STRATA), dtype=np.float64)
            for sid in range(len(HISTOLOGY_STRATA)):
                if present[sid]:
                    s_mult[sid] = float(np.clip(t_present[sid] / max(emp_frac[sid], 1e-9), 1.0 / cap_s, cap_s))
            comb = comb * s_mult[sids]

        # Patient marginal projection (keeps 1/N_p^alpha guarantee intact despite strata-patient correlation)
        if has_pat_rake:
            tot_cur = float(comb.sum())
            if tot_cur > 0.0:
                for p_idx, tp in pat_groups:
                    cur_p = float(comb[p_idx].sum()) / tot_cur
                    if cur_p > 0.0:
                        pm = float(np.clip(tp / cur_p, 1.0 / cap_p, cap_p))
                        comb[p_idx] *= pm

    # --- Optional Winsorized Online Hard-Example Mining blend ---
    if ohem_weights is not None and len(ohem_weights) == n and c.ohem_max_mix > 0.0:
        ow = np.asarray(ohem_weights, dtype=np.float64)
        ow = np.where(np.isfinite(ow) & (ow > 0.0), ow, 1.0)
        ohem_alpha = float(c.ohem_max_mix) * phase
        if ohem_alpha > 0.0:
            comb = comb * ((1.0 - ohem_alpha) + ohem_alpha * ow)

    tot = float(comb.sum())
    probs = (comb / tot) if tot > 0.0 else (np.ones(n, dtype=np.float64) / float(n))

    eff_strata = {
        HISTOLOGY_STRATA[sid]: round(float(probs[sids == sid].sum()), 4)
        for sid in range(len(HISTOLOGY_STRATA))
    }
    pat_mass: Dict[int, float] = defaultdict(float)
    for pid, pr in zip(profile.patient_ids.tolist(), probs.tolist()):
        if pid >= 0:
            pat_mass[pid] += pr
    n_eff_pat = effective_patient_count(list(pat_mass.values())) if pat_mass else 0.0

    diag = {
        "n": n,
        "progress": round(float(progress), 4),
        "phase": round(phase, 4),
        "difficulty_beta": round(beta, 4),
        "expected_difficulty": round(float((probs * diff).sum()), 4),
        "expected_lap_var_tissue": round(float((probs * profile.lap_var_tissue).sum()), 3),
        "expected_nyquist_energy": round(float((probs * profile.nyquist_energy).sum()), 6),
        "patient_n_eff_weighted": round(n_eff_pat, 2),
        "effective_strata_mix": eff_strata,
        **gate_stats,
    }
    return probs, diag


# =============================================================================
# 4. Winsorized Online Hard-Example Mining Tracker (Anti-Noise OHEM Guard)
# =============================================================================
class OnlineHardExampleTracker:
    """EMA per-crop loss tracker with Winsorized clamping to prevent noisy-label hijacking."""

    def __init__(
        self,
        n: int,
        *,
        ema_decay: float = 0.90,
        max_boost: float = 3.0,
        min_weight: float = 0.50,
    ) -> None:
        self.n = int(n)
        self.ema_decay = float(max(0.0, min(0.999, ema_decay)))
        self.max_boost = float(max(1.0, max_boost))
        self.min_weight = float(max(0.1, min(1.0, min_weight)))
        self._ema = np.zeros(self.n, dtype=np.float64)
        self._seen = np.zeros(self.n, dtype=bool)

    def update(self, indices: Sequence[int], losses: Sequence[float]) -> None:
        if len(indices) != len(losses):
            raise ValueError(f"Mismatched OHEM lengths: {len(indices)} vs {len(losses)}")
        for idx_raw, val_raw in zip(indices, losses):
            idx = int(idx_raw)
            val = float(val_raw)
            if not (0 <= idx < self.n) or not math.isfinite(val) or val < 0.0:
                continue
            if not self._seen[idx]:
                self._ema[idx] = val
                self._seen[idx] = True
            else:
                self._ema[idx] = self.ema_decay * self._ema[idx] + (1.0 - self.ema_decay) * val

    def weights(self) -> np.ndarray:
        """Return Winsorized relative hardness weights in ``[min_weight, max_boost]``."""
        if self.n == 0 or int(self._seen.sum()) < 4:
            return np.ones(self.n, dtype=np.float64)
        seen_vals = self._ema[self._seen]
        # Winsorize at [q05, q95] so extreme corrupted/artifact outliers cannot hijack sampling
        lo = float(np.percentile(seen_vals, 5.0))
        hi = float(np.percentile(seen_vals, 95.0))
        med = max(float(np.median(seen_vals)), 1e-8)
        clipped = np.clip(self._ema, lo, max(hi, lo + 1e-8))
        rel = np.ones(self.n, dtype=np.float64)
        rel[self._seen] = np.clip(clipped[self._seen] / med, self.min_weight, self.max_boost)
        return rel

    def state_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "ema_decay": self.ema_decay,
            "max_boost": self.max_boost,
            "min_weight": self.min_weight,
            "ema": self._ema.tolist(),
            "seen": self._seen.astype(np.uint8).tolist(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state.get("n", -1)) != self.n:
            return
        self._ema = np.asarray(state["ema"], dtype=np.float64)
        self._seen = np.asarray(state["seen"], dtype=np.uint8) > 0


# =============================================================================
# 5. PyTorch Samplers & Drop-In Datasets (Unpaired Bank + Paired SR Bank)
# =============================================================================
class CurriculumSampler(Sampler[int]):
    """Step-aware PyTorch Sampler implementing patient-balanced, stratified curriculum + OHEM.

    Drop-in compatible with ``DataLoader(dataset, batch_size=..., sampler=sampler)`` for
    ``SRPairedBankDataset`` and any indexed memmap dataset.
    """

    def __init__(
        self,
        profile: BankCurriculumProfile,
        *,
        num_samples: Optional[int] = None,
        cfg: Optional[CurriculumWeightConfig] = None,
        seed: int = 2026,
        replacement: bool = True,
    ) -> None:
        if profile.n <= 0:
            raise ValueError("Cannot build CurriculumSampler on an empty BankCurriculumProfile")
        self.profile = profile
        self.cfg = cfg if cfg is not None else CurriculumWeightConfig()
        self.num_samples = int(num_samples) if num_samples is not None else int(profile.n)
        self.seed = int(seed)
        self.replacement = bool(replacement)
        self._epoch = 0
        self._progress = 0.0

        self._qual_w, self.gate_stats = compute_dual_nyquist_focus_gate(profile, self.cfg)
        self._pat_w = compute_patient_balance_weights(
            profile.patient_ids,
            patient_power=self.cfg.patient_power,
            max_patient_boost=self.cfg.max_patient_boost,
            active_mask=(self._qual_w > 0.0),
        )
        self.ohem = OnlineHardExampleTracker(
            profile.n,
            ema_decay=self.cfg.ohem_ema_decay,
            max_boost=self.cfg.ohem_max_boost,
        )
        self._probs, self.last_diag = compute_curriculum_weights(
            self.profile,
            progress=0.0,
            cfg=self.cfg,
            precomputed_pat_weights=self._pat_w,
            precomputed_qual_weights=self._qual_w,
        )

    @property
    def progress(self) -> float:
        return self._progress

    def set_progress(self, progress: float) -> Dict[str, Any]:
        """Update curriculum progress in ``[0.0, 1.0]`` and refresh sampling probabilities."""
        self._progress = float(max(0.0, min(1.0, progress)))
        self._probs, self.last_diag = compute_curriculum_weights(
            self.profile,
            progress=self._progress,
            cfg=self.cfg,
            ohem_weights=self.ohem.weights(),
            precomputed_pat_weights=self._pat_w,
            precomputed_qual_weights=self._qual_w,
        )
        return self.last_diag

    def set_step(self, step: int, total_steps: int) -> Dict[str, Any]:
        """Convenience step-based curriculum updater."""
        p = float(step) / max(1.0, float(total_steps))
        return self.set_progress(p)

    def update_losses(self, indices: Sequence[int], losses: Sequence[float]) -> None:
        """Feed per-sample losses to the Winsorized OHEM tracker."""
        self.ohem.update(indices, losses)

    def current_probabilities(self) -> np.ndarray:
        return self._probs.copy()

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        self._epoch += 1
        rng = np.random.default_rng(self.seed + self._epoch * 1000003)
        p = self._probs
        if self.replacement:
            idx = rng.choice(self.profile.n, size=self.num_samples, replace=True, p=p)
        else:
            n_nonzero = int((p > 0.0).sum())
            k = min(self.num_samples, n_nonzero)
            idx = rng.choice(self.profile.n, size=k, replace=False, p=p)
        return iter(idx.tolist())


class CurriculumBankDataset(BankDataset):
    """Drop-in ``BankDataset`` upgrade with patient-balanced, dual-gated, annealed curriculum.

    Uses PyTorch shared-memory CDF buffers so calling ``dataset.set_step(it, total_iters)``
    in the training loop immediately updates sampling distributions across ``num_workers > 0``
    DataLoader workers without restarting the iterator.
    """

    def __init__(
        self,
        bank_dir: str,
        split: str,
        crop: int,
        *,
        mag: str = "10X",
        profile_a: Optional[BankCurriculumProfile] = None,
        profile_b: Optional[BankCurriculumProfile] = None,
        cfg_a: Optional[CurriculumWeightConfig] = None,
        cfg_b: Optional[CurriculumWeightConfig] = None,
        dual_he_hf_stream: bool = False,
        cfg_b_hf: Optional[CurriculumWeightConfig] = None,
        return_indices: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
        **bank_kwargs: Any,
    ) -> None:
        self.dual_he_hf_stream = bool(dual_he_hf_stream)
        he_native_only_flag = bool(bank_kwargs.get("he_native_only", False))
        eff_up_w = 0.0 if he_native_only_flag else float(bank_kwargs.get("he_upscaled_weight", 1.0))
        if self.dual_he_hf_stream:
            # Dual-stream frequency decoupling (TRAP-FD-01): parent BankDataset keeps full memmap
            # accessible while two independent shared-memory CDFs drive "B" (all 30/30 patients,
            # LF/color/global) and "B_hf" (strictly native 3840x2160, 16/16 patients, HF wavelet).
            parent_kwargs = dict(bank_kwargs)
            parent_kwargs["he_native_only"] = False
            parent_kwargs["he_upscaled_weight"] = 1.0
            super().__init__(bank_dir=bank_dir, split=split, crop=crop, **parent_kwargs)
        else:
            super().__init__(bank_dir=bank_dir, split=split, crop=crop, **bank_kwargs)
        self.mag = str(mag).upper()
        self.return_indices = bool(return_indices)

        # Default THÔ config: keep all frames' optical realism (mild focus gate, full patient + strata balance)
        if cfg_a is None:
            cfg_a = CurriculumWeightConfig(
                patient_power=0.5,
                enable_nyquist_gate=False,  # Keep raw THÔ domain distribution realistic (incl. 2688 if inference sees it)
                upscaled_weight=1.0,
                focus_drop_pct=5.0,
                abs_min_lap_tissue=10.0,
                focus_soft_gamma=0.15,
            )
        # Default H&E config (TRAP-FD-04 fix: respect he_native_only=False -> keep 100% of patients!)
        if cfg_b is None:
            if self.dual_he_hf_stream:
                cfg_b = CurriculumWeightConfig(
                    patient_power=0.5,
                    enable_nyquist_gate=False,
                    upscaled_weight=1.0,
                    focus_drop_pct=15.0,
                    focus_soft_gamma=0.15,
                )
            else:
                cfg_b = CurriculumWeightConfig(
                    patient_power=0.5,
                    enable_nyquist_gate=(he_native_only_flag or eff_up_w < 0.999),
                    upscaled_weight=eff_up_w,
                    focus_drop_pct=20.0,
                    focus_soft_gamma=0.30,
                )
        if cfg_b_hf is None and self.dual_he_hf_stream:
            cfg_b_hf = CurriculumWeightConfig(
                patient_power=0.5,
                enable_nyquist_gate=True,
                upscaled_weight=0.0,
                focus_drop_pct=20.0,
                focus_soft_gamma=0.35,
            )
        self.cfg_a = cfg_a
        self.cfg_b = cfg_b
        self.cfg_b_hf = cfg_b_hf

        cdir = Path(cache_dir) if cache_dir is not None else None
        self.profile_a = (
            profile_a
            if profile_a is not None
            else profile_memmap_bank(
                self.dir / f"{split}_tho.npy",
                mag=self.mag,
                domain="tho",
                split=split,
                device=device,
                cache_path=(cdir / f"curriculum_profile_{split}_tho.npz") if cdir else None,
            )
        )
        self.profile_b = (
            profile_b
            if profile_b is not None
            else profile_memmap_bank(
                self.dir / f"{split}_he.npy",
                mag=self.mag,
                domain="he",
                split=split,
                device=device,
                cache_path=(cdir / f"curriculum_profile_{split}_he.npz") if cdir else None,
            )
        )
        if self.profile_a.n != self.n_a or self.profile_b.n != self.n_b:
            raise ValueError(
                f"Profile length mismatch: tho=({self.profile_a.n} vs {self.n_a}), "
                f"he=({self.profile_b.n} vs {self.n_b})"
            )

        self._qual_w_a, self.gate_stats_a = compute_dual_nyquist_focus_gate(self.profile_a, self.cfg_a)
        self._qual_w_b, self.gate_stats_b = compute_dual_nyquist_focus_gate(self.profile_b, self.cfg_b)
        self._pat_w_a = compute_patient_balance_weights(
            self.profile_a.patient_ids,
            patient_power=self.cfg_a.patient_power,
            max_patient_boost=self.cfg_a.max_patient_boost,
            active_mask=(self._qual_w_a > 0.0),
        )
        self._pat_w_b = compute_patient_balance_weights(
            self.profile_b.patient_ids,
            patient_power=self.cfg_b.patient_power,
            max_patient_boost=self.cfg_b.max_patient_boost,
            active_mask=(self._qual_w_b > 0.0),
        )

        self.ohem_a = OnlineHardExampleTracker(
            self.n_a, ema_decay=self.cfg_a.ohem_ema_decay, max_boost=self.cfg_a.ohem_max_boost
        )
        self.ohem_b = OnlineHardExampleTracker(
            self.n_b, ema_decay=self.cfg_b.ohem_ema_decay, max_boost=self.cfg_b.ohem_max_boost
        )

        # Optional native-3840 HF stream reading the exact same train_he.npy memmap (0 extra disk)
        self._qual_w_b_hf: Optional[np.ndarray] = None
        self._pat_w_b_hf: Optional[np.ndarray] = None
        self.gate_stats_b_hf: Dict[str, Any] = {}
        self.ohem_b_hf: Optional[OnlineHardExampleTracker] = None
        self._shared_cdf_b_hf: Optional[torch.Tensor] = None
        self.last_diag_b_hf: Dict[str, Any] = {}
        if self.dual_he_hf_stream and self.cfg_b_hf is not None:
            self._qual_w_b_hf, self.gate_stats_b_hf = compute_dual_nyquist_focus_gate(
                self.profile_b, self.cfg_b_hf
            )
            self._pat_w_b_hf = compute_patient_balance_weights(
                self.profile_b.patient_ids,
                patient_power=self.cfg_b_hf.patient_power,
                max_patient_boost=self.cfg_b_hf.max_patient_boost,
                active_mask=(self._qual_w_b_hf > 0.0),
            )
            self.ohem_b_hf = OnlineHardExampleTracker(
                self.n_b,
                ema_decay=self.cfg_b_hf.ohem_ema_decay,
                max_boost=self.cfg_b_hf.ohem_max_boost,
            )
            self._shared_cdf_b_hf = torch.zeros(self.n_b, dtype=torch.float64).share_memory_()

        # Shared-memory CDFs so multi-worker DataLoaders immediately see step updates
        self._shared_cdf_a = torch.zeros(self.n_a, dtype=torch.float64).share_memory_()
        self._shared_cdf_b = torch.zeros(self.n_b, dtype=torch.float64).share_memory_()
        self._shared_progress = torch.zeros(1, dtype=torch.float64).share_memory_()
        self.last_diag_a: Dict[str, Any] = {}
        self.last_diag_b: Dict[str, Any] = {}
        self.set_progress(0.0)

    def set_progress(self, progress: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Update curriculum phase in ``[0.0, 1.0]`` (safe across DataLoader workers)."""
        p = float(max(0.0, min(1.0, progress)))
        probs_a, diag_a = compute_curriculum_weights(
            self.profile_a,
            progress=p,
            cfg=self.cfg_a,
            ohem_weights=self.ohem_a.weights(),
            precomputed_pat_weights=self._pat_w_a,
            precomputed_qual_weights=self._qual_w_a,
        )
        probs_b, diag_b = compute_curriculum_weights(
            self.profile_b,
            progress=p,
            cfg=self.cfg_b,
            ohem_weights=self.ohem_b.weights(),
            precomputed_pat_weights=self._pat_w_b,
            precomputed_qual_weights=self._qual_w_b,
        )
        cdf_a = np.cumsum(probs_a)
        cdf_a[-1] = 1.0
        cdf_b = np.cumsum(probs_b)
        cdf_b[-1] = 1.0
        self._shared_cdf_a.copy_(torch.from_numpy(cdf_a))
        self._shared_cdf_b.copy_(torch.from_numpy(cdf_b))

        if (
            self.dual_he_hf_stream
            and self.cfg_b_hf is not None
            and self._shared_cdf_b_hf is not None
            and self.ohem_b_hf is not None
        ):
            probs_b_hf, diag_b_hf = compute_curriculum_weights(
                self.profile_b,
                progress=p,
                cfg=self.cfg_b_hf,
                ohem_weights=self.ohem_b_hf.weights(),
                precomputed_pat_weights=self._pat_w_b_hf,
                precomputed_qual_weights=self._qual_w_b_hf,
            )
            cdf_b_hf = np.cumsum(probs_b_hf)
            cdf_b_hf[-1] = 1.0
            self._shared_cdf_b_hf.copy_(torch.from_numpy(cdf_b_hf))
            self.last_diag_b_hf = diag_b_hf

        self._shared_progress[0] = p
        self.last_diag_a = diag_a
        self.last_diag_b = diag_b
        return diag_a, diag_b

    def set_step(self, step: int, total_steps: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return self.set_progress(float(step) / max(1.0, float(total_steps)))

    def update_losses(
        self,
        *,
        idx_a: Optional[Sequence[int]] = None,
        loss_a: Optional[Sequence[float]] = None,
        idx_b: Optional[Sequence[int]] = None,
        loss_b: Optional[Sequence[float]] = None,
        idx_b_hf: Optional[Sequence[int]] = None,
        loss_b_hf: Optional[Sequence[float]] = None,
    ) -> None:
        if idx_a is not None and loss_a is not None:
            self.ohem_a.update(idx_a, loss_a)
        if idx_b is not None and loss_b is not None:
            self.ohem_b.update(idx_b, loss_b)
        if idx_b_hf is not None and loss_b_hf is not None and self.ohem_b_hf is not None:
            self.ohem_b_hf.update(idx_b_hf, loss_b_hf)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._open()
        assert self._a is not None and self._b is not None
        eff_idx = int(idx) + self.offset
        mix = ((self.seed * 1000003) ^ (eff_idx * 2654435761)) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(mix)

        cdf_a = self._shared_cdf_a.numpy()
        cdf_b = self._shared_cdf_b.numpy()
        a_idx = min(int(np.searchsorted(cdf_a, float(rng.random()), side="right")), self.n_a - 1)
        b_idx = min(int(np.searchsorted(cdf_b, float(rng.random()), side="right")), self.n_b - 1)

        out: Dict[str, Any] = {
            "A": self._crop(self._a[a_idx], rng, is_tho=True),
            "B": self._crop(self._b[b_idx], rng, is_tho=False),
        }
        if self.dual_he_hf_stream and self._shared_cdf_b_hf is not None:
            cdf_hf = self._shared_cdf_b_hf.numpy()
            b_hf_idx = min(int(np.searchsorted(cdf_hf, float(rng.random()), side="right")), self.n_b - 1)
            out["B_hf"] = self._crop(self._b[b_hf_idx], rng, is_tho=False)
            if self.return_indices:
                out["idx_b_hf"] = int(b_hf_idx)
        if self.return_indices:
            out["idx_a"] = int(a_idx)
            out["idx_b"] = int(b_idx)
        return out


def build_sr_curriculum_profile(
    sr_bank_dir: Union[str, Path],
    split: str = "train",
    *,
    patient_hashes: Optional[Sequence[Union[str, int]]] = None,
    chunk_size: int = 32,
    device: Optional[torch.device] = None,
    cache_path: Optional[Union[str, Path]] = None,
) -> BankCurriculumProfile:
    """Build a joint ``4X_THÔ <-> 10X_H&E`` curriculum profile for ``SRPairedBankDataset``.

    Crucially checks **4X_THÔ True-Nyquist energy** to catch hidden ``2688x1512`` double-blurred
    4X inputs (which turn ``2.50x`` SR into ``3.57x`` degraded blur) while deriving histological
    strata, goblet vacuoles, and 1:1 focus from the paired ``10X`` Teacher H&E target!
    """
    root = Path(sr_bank_dir)
    p_x4 = root / f"{split}_sr_x4x.npy"
    p_y10 = root / f"{split}_sr_y10x_he.npy"
    if not p_x4.is_file() or not p_y10.is_file():
        raise FileNotFoundError(f"Missing SR pair bank files under {root} for split={split!r}")

    n = int(_npy_shape(p_y10)[0])
    if cache_path is not None and Path(cache_path).is_file():
        cached = BankCurriculumProfile.load(cache_path)
        if cached.n == n and cached.mag == "SR_4X_10X":
            return cached

    # Resolve patient hashes from explicit arg, sidecar, or sr_meta.json
    pat_ids: Optional[np.ndarray] = None
    if patient_hashes is not None:
        pat_ids = encode_patient_ids(patient_hashes, n)
    else:
        side_pat = root / f"{split}_sr_patient_hashes.npy"
        if side_pat.is_file():
            arr_p = np.load(str(side_pat), allow_pickle=False).reshape(-1)
            if arr_p.shape[0] == n:
                pat_ids = encode_patient_ids(arr_p.tolist(), n)
        if pat_ids is None:
            pat_ids = infer_sr_patient_ids_from_meta(root / f"{split}_sr_meta.json", n)
    if pat_ids is None:
        pat_ids = np.full((n,), -1, dtype=np.int32)

    prof_y10 = profile_memmap_bank(
        p_y10,
        mag="10X",
        domain="he",
        split=split,
        chunk_size=chunk_size,
        device=device,
    )
    prof_x4 = profile_memmap_bank(
        p_x4,
        mag="4X",
        domain="tho",
        split=split,
        chunk_size=chunk_size,
        device=device,
    )

    # Combine: 4X True-Nyquist catches double-upscaled 2688x1512 4X inputs (via both physical
    # floor and breakdown-proof q75 relative floor); 10X H&E supplies histological strata & focus.
    nyq4 = prof_x4.nyquist_energy.astype(np.float64)
    abs_nyq4 = _DEFAULT_NYQUIST_FLOOR[("4X", "tho")] * 0.75
    q75_nyq4 = float(np.percentile(nyq4, 75.0)) if n > 0 else 0.0
    thr_nyq4 = max(abs_nyq4, 0.35 * q75_nyq4) if q75_nyq4 >= 1.5 * abs_nyq4 else min(abs_nyq4, 0.35 * q75_nyq4)
    is_nat_4x = (nyq4 >= thr_nyq4).astype(np.uint8)
    if int(is_nat_4x.sum()) == 0 and n > 0:
        is_nat_4x[:] = 1
    nyq_joint = np.minimum(prof_x4.nyquist_energy, prof_y10.nyquist_energy * 1.45).astype(np.float32)

    joint = BankCurriculumProfile(
        n=n,
        mag="SR_4X_10X",
        domain="sr_pair",
        split=split,
        tissue_frac=prof_y10.tissue_frac,
        lap_var_tissue=prof_y10.lap_var_tissue,
        nyquist_energy=nyq_joint,
        nuclear_band_energy=prof_y10.nuclear_band_energy,
        angular_anisotropy=np.maximum(prof_x4.angular_anisotropy, prof_y10.angular_anisotropy),
        glass_i0_luma=prof_x4.glass_i0_luma,
        h_dominant_frac=prof_y10.h_dominant_frac,
        vacuole_lumen_frac=prof_y10.vacuole_lumen_frac,
        fold_sat_frac=prof_y10.fold_sat_frac,
        stratum_ids=prof_y10.stratum_ids,
        difficulty=np.clip(0.65 * prof_y10.difficulty + 0.35 * prof_x4.difficulty, 0.0, 1.0).astype(np.float32),
        is_native=is_nat_4x,
        patient_ids=pat_ids,
    )
    if cache_path is not None:
        joint.save(cache_path)
    return joint


class IndexedDatasetWrapper(Dataset):
    """Lightweight wrapper adding ``index`` key to any dict-returning Dataset for OHEM tracking."""

    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.base[idx]
        if isinstance(item, dict):
            out = dict(item)
            out["index"] = int(idx)
            return out
        return {"sample": item, "index": int(idx)}


# =============================================================================
# 6. CLI Bank Profiling & Curriculum Diagnostics
# =============================================================================
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Profile HE-CUT / SR memmap bank and preview patient-balanced curriculum weights"
    )
    ap.add_argument("--bank-dir", required=True, help="Directory containing {split}_{domain}.npy or SR memmaps")
    ap.add_argument("--mag", choices=["4X", "10X", "SR"], required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--domain", choices=["he", "tho", "sr_pair"], default="he")
    ap.add_argument("--allow-sealed-test", action="store_true", default=False)
    ap.add_argument("--out-cache", default="", help="Optional .npz cache output path")
    ap.add_argument("--patient-power", type=float, default=0.5)
    ap.add_argument("--focus-drop-pct", type=float, default=20.0)
    ap.add_argument("--chunk-size", type=int, default=64)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    a = build_argparser().parse_args(argv)
    if a.split == "test" and not a.allow_sealed_test:
        raise SystemExit("Refusing to profile sealed 'test' split without --allow-sealed-test (LAW-01).")

    bank_dir = Path(a.bank_dir)
    cache_p = Path(a.out_cache) if a.out_cache else None
    if a.mag == "SR" or a.domain == "sr_pair":
        prof = build_sr_curriculum_profile(bank_dir, split=a.split, chunk_size=a.chunk_size, cache_path=cache_p)
    else:
        prof = profile_memmap_bank(
            bank_dir / f"{a.split}_{a.domain}.npy",
            mag=a.mag,
            domain=a.domain,
            split=a.split,
            chunk_size=a.chunk_size,
            cache_path=cache_p,
        )

    cfg = CurriculumWeightConfig(
        patient_power=float(a.patient_power),
        focus_drop_pct=float(a.focus_drop_pct),
    )
    _, diag_early = compute_curriculum_weights(prof, progress=0.0, cfg=cfg)
    _, diag_late = compute_curriculum_weights(prof, progress=1.0, cfg=cfg)
    report = {
        "profile": prof.summary(),
        "curriculum_early_p0": diag_early,
        "curriculum_late_p1": diag_late,
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()

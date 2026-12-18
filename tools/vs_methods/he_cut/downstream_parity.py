"""Clinical Diagnostic & Downstream Morphometry Parity Gate (IDEA-DT-01 / IDEA-DT-02).

Objective, label-free quantitative clinical quality gate comparing ``Virtual H&E``
against ``Real Lab H&E`` across both **paired/aligned** evaluations (e.g., 4X->10X
2.5x Super-Resolution vs. 10X Teacher, Live-View Student vs. Teacher, or 3x3 ECC
quasi-paired ROIs) and **unpaired patient-clustered cohort** evaluations.

Three core verification pillars (100% pure NumPy/OpenCV/stdlib; 1:1 native sensor
resolution per Invariant #2; Beer-Lambert H&E stain fidelity per Invariant #4;
streaming image/memmap I/O per Invariant #3):

1. **Beer-Lambert Nuclear Morphometry Parity**:
   - Unmixes base-10 Optical Density into Hematoxylin (``C_H``) and Eosin (``C_E``)
     anchored to empirical brightfield Macenko vectors without white-balancing away
     native gray slide glass.
   - Multi-scale Difference-of-Gaussians prominence + geodesic h-maxima watershed
     nuclear segmentation at native 1:1 resolution.
   - Measures ``nuclear_density_rel_err``, two-sample KS statistic on nuclear areas
     (``nuclear_area_ks_stat``) + normalized Wasserstein-1, ``chromatin_rim_contrast_ratio``,
     physiological ``H/E`` ratio parity, cobalt-blue artifact fraction, and tissue-fold
     optical density saturation.
2. **Goblet-Cell & Glandular Mucin Clearing Index**:
   - Directly quantifies mucin vacuole optical clarity and glandular crypt boundary
     crispness: ``mucin_vacuole_clearing_score`` (transmittance clarity, achromatic
     purity, epithelial rim contrast, intra-vacuole cleanliness) and
     ``glandular_boundary_gradient_ratio`` (1:1 Scharr OD + H-E interface gradient
     along crypt walls & basement membranes).
3. **Clinical Quality Gate Verdict (``PASS_CLINICAL_STUDIO`` vs ``NEEDS_WAVE5_REFINEMENT``)**:
   - Track-specific clinical acceptance profiles for ``10X``, ``4X``, ``SR_25X``
     (``4X->10X 2.5x SR``), and ``LIVE_VIEW_STUDENT``, plus aggregate multi-track
     readiness gating and standalone CLI:
     ``python3 -m tools.vs_methods.he_cut.downstream_parity``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .unpaired_prdc_topo import (
    compute_cross_patient_prdc_auth,
    compute_persistence_wasserstein1d,
    compute_planar_cubical_betti1_loops,
    compute_prototype_jsd,
    debiased_unbalanced_sinkhorn,
    detect_rbc_mask_from_tho,
    extract_rbc_eosin_fidelity,
)

VERDICT_PASS = "PASS_CLINICAL_STUDIO"
VERDICT_REFINE = "NEEDS_WAVE5_REFINEMENT"

VALID_IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# Empirical brightfield GI H&E Macenko SVD stain vectors & native gray-glass anchors
MACENKO_PROFILES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "10X": {
        "v_h": (0.6545, 0.6515, 0.3837),
        "v_e": (0.2141, 0.9750, 0.0588),
        "i0_ref": (0.706, 0.718, 0.706),
    },
    "4X": {
        "v_h": (0.6872, 0.6128, 0.3902),
        "v_e": (0.1515, 0.9877, 0.0376),
        "i0_ref": (0.617, 0.629, 0.623),
    },
}

PROFILE_ALIASES: Dict[str, str] = {
    "10x": "10X",
    "10x_he": "10X",
    "4x": "4X",
    "4x_he": "4X",
    "sr": "SR_25X",
    "sr_25x": "SR_25X",
    "sr25x": "SR_25X",
    "4x_to_10x_sr": "SR_25X",
    "4x->10x": "SR_25X",
    "2.5x": "SR_25X",
    "live": "LIVE_VIEW_STUDENT",
    "live_view": "LIVE_VIEW_STUDENT",
    "live_view_student": "LIVE_VIEW_STUDENT",
    "student": "LIVE_VIEW_STUDENT",
    "student_10x": "LIVE_VIEW_STUDENT",
    "repatto": "LIVE_VIEW_STUDENT",
    "webgpu": "LIVE_VIEW_STUDENT",
}


@dataclass(frozen=True)
class ClinicalGateProfile:
    """Strict quantitative clinical quality gate thresholds for a model track."""

    name: str
    optical_mag: str  # "10X" or "4X"
    max_nuclear_density_rel_err: float
    max_nuclear_area_ks_stat: float
    chromatin_rim_contrast_range: Tuple[float, float]
    max_he_ratio_rel_err: float
    min_mucin_vacuole_clearing_score: float
    mucin_vacuole_clearing_ratio_range: Tuple[float, float]
    glandular_boundary_gradient_ratio_range: Tuple[float, float]
    max_cobalt_artifact_frac: float = 0.0005
    max_tissue_fold_sat_excess: float = 0.06
    max_glass_luma_err: float = 0.035
    tissue_lap_var_ratio_range: Tuple[float, float] = (0.85, 1.25)
    max_betti1_glass_artifact_per_img: float = 0.10
    max_false_purple_rbc_frac: float = 0.05
    min_rbc_eosin_dominance: float = 3.5
    min_cp_precision: float = 0.80
    min_cp_coverage: float = 0.75
    cp_density_range: Tuple[float, float] = (0.75, 1.35)
    min_auth_pct: float = 0.70
    max_uot_sinkhorn: float = 0.18
    max_kid_phikon_v2: Optional[float] = None
    max_kid_phikon_v2_test: Optional[float] = None
    max_kid_phikon_v2_floor: Optional[float] = None
    max_kid_phikon_v2_abs_cap: Optional[float] = None
    kid_oracle_multiplier: Optional[float] = None
    kid_oracle_rack_margin: float = 0.0025
    min_paired_nuclear_dice_tol2: Optional[float] = None
    max_frc_hf_halluc_excess: Optional[float] = None
    max_frc_hf_halluc_excess_same_capture: Optional[float] = None
    max_frc_hf_power_excess: Optional[float] = None
    min_frc_sr_band_auc: Optional[float] = None
    min_delta_frc_sr_band_auc: Optional[float] = None
    max_reproj_4x_l1: Optional[float] = None
    max_reproj_4x_cross_capture_l1: Optional[float] = None
    min_squirrel_rsp_4x: Optional[float] = None
    min_nuclear_density_corr_32: Optional[float] = None
    min_white_area_dice_tol2: Optional[float] = None
    min_fps: Optional[float] = None
    min_fps_720p: Optional[float] = None
    min_fps_1080p_eager: Optional[float] = None
    min_fps_1080p_deployed: Optional[float] = None
    max_tile_384_ms: Optional[float] = None


CLINICAL_GATE_PROFILES: Dict[str, ClinicalGateProfile] = {
    "10X": ClinicalGateProfile(
        name="10X",
        optical_mag="10X",
        max_nuclear_density_rel_err=0.15,
        max_nuclear_area_ks_stat=0.12,
        chromatin_rim_contrast_range=(0.85, 1.20),
        max_he_ratio_rel_err=0.18,
        min_mucin_vacuole_clearing_score=0.55,
        mucin_vacuole_clearing_ratio_range=(0.88, 1.25),
        glandular_boundary_gradient_ratio_range=(0.85, 1.22),
        max_cobalt_artifact_frac=0.0005,
        max_tissue_fold_sat_excess=0.05,
        max_glass_luma_err=0.030,
        tissue_lap_var_ratio_range=(0.88, 1.20),
        max_betti1_glass_artifact_per_img=0.10,
        max_false_purple_rbc_frac=0.05,
        min_rbc_eosin_dominance=2.2,
        min_cp_precision=0.85,
        min_cp_coverage=0.80,
        cp_density_range=(0.80, 1.30),
        min_auth_pct=0.70,
        max_uot_sinkhorn=0.15,
        max_kid_phikon_v2=0.0105,
        max_kid_phikon_v2_test=0.0090,
        max_kid_phikon_v2_floor=0.0075,
        max_kid_phikon_v2_abs_cap=0.0125,
        kid_oracle_multiplier=1.45,
        kid_oracle_rack_margin=0.0025,
    ),
    "4X": ClinicalGateProfile(
        name="4X",
        optical_mag="4X",
        max_nuclear_density_rel_err=0.22,
        max_nuclear_area_ks_stat=0.18,
        chromatin_rim_contrast_range=(0.75, 1.28),
        max_he_ratio_rel_err=0.20,
        min_mucin_vacuole_clearing_score=0.48,
        mucin_vacuole_clearing_ratio_range=(0.85, 1.25),
        glandular_boundary_gradient_ratio_range=(0.78, 1.25),
        max_cobalt_artifact_frac=0.0005,
        max_tissue_fold_sat_excess=0.06,
        max_glass_luma_err=0.040,
        tissue_lap_var_ratio_range=(0.75, 1.25),
        max_betti1_glass_artifact_per_img=0.10,
        max_false_purple_rbc_frac=0.05,
        min_rbc_eosin_dominance=2.0,
        min_cp_precision=0.80,
        min_cp_coverage=0.75,
        cp_density_range=(0.75, 1.35),
        min_auth_pct=0.70,
        max_uot_sinkhorn=0.18,
        max_kid_phikon_v2=0.0175,
        max_kid_phikon_v2_test=0.0155,
        max_kid_phikon_v2_floor=0.0135,
        max_kid_phikon_v2_abs_cap=0.0200,
        kid_oracle_multiplier=1.30,
        kid_oracle_rack_margin=0.0030,
    ),
    "SR_25X": ClinicalGateProfile(
        name="SR_25X",
        optical_mag="10X",
        max_nuclear_density_rel_err=0.18,
        max_nuclear_area_ks_stat=0.15,
        chromatin_rim_contrast_range=(0.82, 1.22),
        max_he_ratio_rel_err=0.18,
        min_mucin_vacuole_clearing_score=0.54,
        mucin_vacuole_clearing_ratio_range=(0.86, 1.25),
        glandular_boundary_gradient_ratio_range=(0.82, 1.25),
        max_cobalt_artifact_frac=0.0005,
        max_tissue_fold_sat_excess=0.05,
        max_glass_luma_err=0.035,
        tissue_lap_var_ratio_range=(0.85, 1.25),
        max_betti1_glass_artifact_per_img=0.10,
        max_false_purple_rbc_frac=0.05,
        min_rbc_eosin_dominance=2.2,
        min_cp_precision=0.82,
        min_cp_coverage=0.78,
        cp_density_range=(0.75, 1.35),
        min_auth_pct=0.70,
        max_uot_sinkhorn=0.16,
        max_kid_phikon_v2=0.0120,
        max_kid_phikon_v2_test=0.0105,
        max_kid_phikon_v2_floor=0.0095,
        max_kid_phikon_v2_abs_cap=0.0145,
        kid_oracle_multiplier=1.50,
        kid_oracle_rack_margin=0.0030,
        min_paired_nuclear_dice_tol2=0.65,
        max_frc_hf_halluc_excess=1.35,
        max_frc_hf_halluc_excess_same_capture=0.35,
        max_frc_hf_power_excess=0.35,
        min_frc_sr_band_auc=0.18,
        min_delta_frc_sr_band_auc=0.003,
        max_reproj_4x_l1=0.030,
        max_reproj_4x_cross_capture_l1=0.125,
        min_squirrel_rsp_4x=0.85,
        min_nuclear_density_corr_32=0.72,
        min_white_area_dice_tol2=0.68,
    ),
    "LIVE_VIEW_STUDENT": ClinicalGateProfile(
        name="LIVE_VIEW_STUDENT",
        optical_mag="10X",
        max_nuclear_density_rel_err=0.22,
        max_nuclear_area_ks_stat=0.16,
        chromatin_rim_contrast_range=(0.75, 1.25),
        max_he_ratio_rel_err=0.18,
        min_mucin_vacuole_clearing_score=0.52,
        mucin_vacuole_clearing_ratio_range=(0.85, 1.25),
        glandular_boundary_gradient_ratio_range=(0.82, 1.22),
        max_cobalt_artifact_frac=0.0005,
        max_tissue_fold_sat_excess=0.05,
        max_glass_luma_err=0.040,
        tissue_lap_var_ratio_range=(0.75, 1.25),
        max_betti1_glass_artifact_per_img=0.10,
        max_false_purple_rbc_frac=0.05,
        min_rbc_eosin_dominance=2.2,
        min_cp_precision=0.80,
        min_cp_coverage=0.75,
        cp_density_range=(0.75, 1.35),
        min_auth_pct=0.70,
        max_uot_sinkhorn=0.18,
        max_kid_phikon_v2=0.0125,
        max_kid_phikon_v2_test=0.0110,
        max_kid_phikon_v2_floor=0.0105,
        max_kid_phikon_v2_abs_cap=0.0160,
        kid_oracle_multiplier=1.60,
        kid_oracle_rack_margin=0.0035,
        min_paired_nuclear_dice_tol2=0.62,
        min_fps=30.0,
        min_fps_720p=30.0,
        min_fps_1080p_eager=18.0,
        min_fps_1080p_deployed=30.0,
        max_tile_384_ms=5.0,
    ),
}


def compute_disjoint_patient_oracle_kid(
    real_feats: np.ndarray,
    real_patients: Sequence[Any],
    *,
    max_exact_patients: int = 12,
    n_mc_splits: int = 200,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Self-calibrating Real-vs-Real Disjoint-Patient Split Oracle KID floor (NX9 GATE-CAL-01).

    Computes the patient-balanced unbiased U-statistic cubic polynomial KID across disjoint
    patient bipartitions ``(P_A, P_B)`` (``P_A ∩ P_B = ∅``). Eliminates the ``~0.000``
    pooled-patch split illusion caused by sharing identical patients across both halves.
    """
    x = np.asarray(real_feats, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 4 or x.shape[1] < 2:
        return {"applicable": False, "reason": "insufficient_features", "n_patients": 0, "oracle_kid_median": None}
    if not bool(np.all(np.isfinite(x))):
        raise ValueError("real_feats contains non-finite (NaN/Inf) entries")
    pids = np.asarray([str(p) for p in real_patients])
    if len(pids) != x.shape[0]:
        raise ValueError(f"real_patients length ({len(pids)}) != real_feats rows ({x.shape[0]})")

    uniq = np.unique(pids)
    c = int(len(uniq))
    if c < 4:
        return {"applicable": False, "reason": "need_at_least_4_patients", "n_patients": c, "oracle_kid_median": None}

    n_samples = int(len(pids))
    adj_same_rate = float(np.mean(pids[:-1] == pids[1:])) if n_samples >= 2 else 1.0
    lag_c_repeat = float(np.mean(pids[:-c] == pids[c:])) if n_samples > c else 0.0
    # Wave-5.4 (#730.2a): Reject synthetic modulo-C round-robin fake patient IDs (e.g. PAT_{i%5+1})
    # which destroy inter-patient variance and collapse disjoint-patient oracle KID to ~0.0.
    if (float(n_samples) / float(c)) >= 10.0 and adj_same_rate < 0.25:
        return {
            "applicable": False,
            "reason": "suspected_round_robin_fake_patient_ids",
            "n_patients": c,
            "n_samples": n_samples,
            "adj_same_patient_rate": round(adj_same_rate, 4),
            "lag_c_repeat_rate": round(lag_c_repeat, 4),
            "oracle_kid_median": None,
        }

    d = float(x.shape[1])
    kmat = (x @ x.T / d + 1.0) ** 3
    idx_by_p = [np.flatnonzero(pids == u) for u in uniq]
    bmat = np.array([[float(kmat[np.ix_(a, b)].mean()) for b in idx_by_p] for a in idx_by_p], dtype=np.float64)

    def _split_kid(ca: Tuple[int, ...], cb: Tuple[int, ...]) -> float:
        a = np.asarray(ca, dtype=np.int64)
        b = np.asarray(cb, dtype=np.int64)
        ma = a[:, None] != a[None, :]
        mb = b[:, None] != b[None, :]
        t_aa = float(bmat[np.ix_(a, a)][ma].mean())
        t_bb = float(bmat[np.ix_(b, b)][mb].mean())
        t_ab = float(bmat[np.ix_(a, b)].mean())
        return float(t_aa + t_bb - 2.0 * t_ab)

    half = c // 2
    vals: List[float] = []
    if c <= int(max_exact_patients):
        seen = set()
        for comb in combinations(range(c), half):
            comp = tuple(i for i in range(c) if i not in comb)
            key = (min(comb, comp), max(comb, comp))
            if key in seen:
                continue
            seen.add(key)
            vals.append(_split_kid(comb, comp))
    else:
        rng = np.random.default_rng(int(seed))
        for _ in range(max(10, int(n_mc_splits))):
            perm = rng.permutation(c)
            vals.append(_split_kid(tuple(int(i) for i in perm[:half]), tuple(int(i) for i in perm[half:])))

    arr = np.asarray(vals, dtype=np.float64)
    return {
        "applicable": True,
        "n_patients": c,
        "n_samples": n_samples,
        "adj_same_patient_rate": round(adj_same_rate, 4),
        "n_bipartitions": int(len(vals)),
        "exact_enumeration": bool(c <= int(max_exact_patients)),
        "oracle_kid_median": round(max(0.0, float(np.median(arr))), 6),
        "oracle_kid_mean": round(max(0.0, float(np.mean(arr))), 6),
        "oracle_kid_p90": round(max(0.0, float(np.percentile(arr, 90.0))), 6),
        "oracle_kid_raw_median": round(float(np.median(arr)), 6),
    }


def resolve_effective_kid_threshold(
    prof: ClinicalGateProfile,
    *,
    eval_split: str = "val",
    oracle_kid_median: Optional[float] = None,
) -> Dict[str, Any]:
    """Resolve effective ``KID_PhikonV2`` ceiling from disjoint-patient oracle or split fallback.

    Monotonic safety invariant (Wave-5.4 / #730.2a):
        ``eff = min(abs_cap, max(static_split_ceiling, mult * oracle_kid_median + rack_margin))``
    Adaptive oracle calibration may loosen the ceiling (up to ``abs_cap``) for genuinely
    high-variance patient cohorts, but NEVER tightens below the empirically calibrated
    ``static_split_ceiling`` (``val`` or ``test``).
    """
    split_norm = str(eval_split or "val").strip().lower()
    if split_norm not in ("val", "test"):
        raise ValueError(f"eval_split must be 'val' or 'test', got {eval_split!r}")

    static_val = prof.max_kid_phikon_v2
    if static_val is None:
        return {"threshold": None, "source": "disabled", "eval_split": split_norm, "oracle_kid_median": None}

    static_base = (
        float(prof.max_kid_phikon_v2_test)
        if (split_norm == "test" and prof.max_kid_phikon_v2_test is not None)
        else float(static_val)
    )

    if (
        oracle_kid_median is not None
        and math.isfinite(float(oracle_kid_median))
        and prof.kid_oracle_multiplier is not None
    ):
        oracle_v = max(0.0, float(oracle_kid_median))
        raw_lim = float(prof.kid_oracle_multiplier) * oracle_v + float(prof.kid_oracle_rack_margin)
        prof_floor = float(prof.max_kid_phikon_v2_floor) if prof.max_kid_phikon_v2_floor is not None else 0.0
        lo = max(static_base, prof_floor)
        hi = float(prof.max_kid_phikon_v2_abs_cap) if prof.max_kid_phikon_v2_abs_cap is not None else float("inf")
        eff = round(min(hi, max(lo, raw_lim)), 6)
        return {
            "threshold": eff,
            "source": "disjoint_patient_oracle" if raw_lim > lo else f"static_{split_norm}_floor_clamped",
            "eval_split": split_norm,
            "oracle_kid_median": round(oracle_v, 6),
            "static_split_ceiling": static_base,
            "multiplier": float(prof.kid_oracle_multiplier),
            "rack_margin": float(prof.kid_oracle_rack_margin),
            "floor": lo,
            "abs_cap": hi if math.isfinite(hi) else None,
        }

    if split_norm == "test" and prof.max_kid_phikon_v2_test is not None:
        return {
            "threshold": float(prof.max_kid_phikon_v2_test),
            "source": "static_test_c6",
            "eval_split": split_norm,
            "oracle_kid_median": None,
            "abs_cap": prof.max_kid_phikon_v2_abs_cap,
        }

    return {
        "threshold": float(static_val),
        "source": "static_val_c5",
        "eval_split": split_norm,
        "oracle_kid_median": None,
        "abs_cap": prof.max_kid_phikon_v2_abs_cap,
    }


def resolve_profile(profile: str) -> ClinicalGateProfile:
    """Resolve canonical clinical gate profile from name or alias."""
    key = PROFILE_ALIASES.get(str(profile).strip().lower(), str(profile).strip().upper())
    if key not in CLINICAL_GATE_PROFILES:
        valid = ", ".join(sorted(CLINICAL_GATE_PROFILES.keys()))
        raise ValueError(f"Unknown clinical gate profile {profile!r}. Choose from: {valid}")
    return CLINICAL_GATE_PROFILES[key]


# =============================================================================
# 1. Image Loading, Native Gray-Glass Masking & Beer-Lambert OD Unmixing
# =============================================================================
def _as_rgb01(img: np.ndarray) -> np.ndarray:
    """Validate and normalize an ``(H, W, 3)`` RGB image into float32 ``[0, 1]``."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}")
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError(f"Image too small for 1:1 morphometry: {arr.shape[:2]}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    out = arr.astype(np.float32)
    if out.size and float(np.nanmax(out)) > 2.0:
        out = out / 255.0
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _luma(rgb_01: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb_01[..., 0].astype(np.float32)
        + 0.587 * rgb_01[..., 1].astype(np.float32)
        + 0.114 * rgb_01[..., 2].astype(np.float32)
    )


def estimate_tissue_and_glass_masks(
    rgb_01: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Native 1:1 adaptive brightfield tissue & gray-glass separation.

    Respects un-white-balanced gray slide glass (luma ~ 0.50..0.95) and excludes
    black ``(0, 0, 0)`` warped WSI margins so empty border regions never trigger
    false tissue pixels.

    Returns:
        ``(m_glass, m_tissue)`` boolean masks of shape ``(H, W)``.
    """
    p01 = _as_rgb01(rgb_01)
    h, w = p01.shape[:2]
    lum = _luma(p01)
    chroma = (p01.max(axis=-1) - p01.min(axis=-1)).astype(np.float32)

    if valid_mask is not None:
        v_mask = np.asarray(valid_mask, dtype=bool)
        if v_mask.shape != (h, w):
            raise ValueError(f"valid_mask shape {v_mask.shape} != image shape {(h, w)}")
    else:
        # Exclude pure-black WSI warp borders (RGB ~ (0, 0, 0))
        v_mask = lum > 0.025

    k_std = min(31, (min(h, w) // 2) * 2 - 1)
    k_std = max(3, k_std if k_std % 2 == 1 else k_std - 1)
    mean_l = cv2.boxFilter(lum, cv2.CV_32F, (k_std, k_std), borderType=cv2.BORDER_REFLECT)
    mean_l2 = cv2.boxFilter(lum * lum, cv2.CV_32F, (k_std, k_std), borderType=cv2.BORDER_REFLECT)
    local_std = np.sqrt(np.maximum(mean_l2 - mean_l * mean_l, 0.0))

    # Estimate bright neutral glass luminance quantile robustly inside valid canvas
    valid_vals = lum[v_mask]
    if valid_vals.size < 32:
        return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)

    neutral = v_mask & (chroma < 0.095) & (lum > 0.42)
    if int(neutral.sum()) >= 64:
        g_ref = float(np.percentile(lum[neutral], 88.0))
    else:
        g_ref = float(np.percentile(valid_vals, 95.0))
    g_ref = max(0.48, min(0.98, g_ref))

    # Glass: near g_ref brightness, low chromaticity, smooth locally
    raw_glass = (
        v_mask
        & (lum >= g_ref - 0.14)
        & (chroma < 0.095)
        & ((local_std < 0.036) | (lum >= 0.88))
    )

    # Refine glass via small morphological opening so isolated bright mucin pixels don't shatter mask
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_glass = cv2.morphologyEx(raw_glass.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
    m_glass = m_glass & v_mask

    # Tissue is valid non-glass pixels (either chromatic H&E or optically denser than glass)
    m_tissue = v_mask & (~m_glass) & ((chroma >= 0.055) | (lum < g_ref - 0.075) | (local_std >= 0.030))
    return m_glass, m_tissue


def estimate_incident_i0(
    rgb_01: np.ndarray,
    m_glass: Optional[np.ndarray] = None,
    mag: str = "10X",
) -> np.ndarray:
    """Estimate frame incident glass illumination ``I_0`` in ``[0.45, 1.0]^3``."""
    p01 = _as_rgb01(rgb_01)
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    ref_i0 = np.asarray(MACENKO_PROFILES[mag_key]["i0_ref"], dtype=np.float64)

    lum = _luma(p01)
    chroma = p01.max(axis=-1) - p01.min(axis=-1)
    min_px = max(32, int(0.015 * p01.shape[0] * p01.shape[1]))

    if m_glass is not None and int(np.asarray(m_glass, dtype=bool).sum()) >= min_px:
        sel = np.asarray(m_glass, dtype=bool)
        i0 = np.median(p01[sel], axis=0).astype(np.float64)
        return np.clip(i0, 0.45, 1.0)

    # Dense tissue fallback: high-luma low-chroma pixels (e.g., clean crypt lumen / edge)
    q92, q995 = np.percentile(lum, [92.0, 99.5])
    sel = (lum >= q92) & (lum <= q995 + 1e-5) & (chroma < 0.11) & (lum > 0.45)
    if int(sel.sum()) >= 32:
        i0 = np.median(p01[sel], axis=0).astype(np.float64)
        return np.clip(i0, 0.45, 1.0)

    return ref_i0.copy()


def deconvolve_beer_lambert_od(
    rgb_01: np.ndarray,
    mag: str = "10X",
    m_glass: Optional[np.ndarray] = None,
    m_tissue: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Beer-Lambert base-10 OD unmixing into Hematoxylin ``C_H``, Eosin ``C_E``, and residuals."""
    p01 = _as_rgb01(rgb_01)
    if m_glass is None or m_tissue is None:
        auto_g, auto_t = estimate_tissue_and_glass_masks(p01)
        if m_glass is None:
            m_glass = auto_g
        if m_tissue is None:
            m_tissue = auto_t
    else:
        m_glass = np.asarray(m_glass, dtype=bool)
        m_tissue = np.asarray(m_tissue, dtype=bool)

    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    spec = MACENKO_PROFILES[mag_key]
    vh = np.asarray(spec["v_h"], dtype=np.float64)
    vh = vh / np.linalg.norm(vh)
    ve = np.asarray(spec["v_e"], dtype=np.float64)
    ve = ve / np.linalg.norm(ve)
    M = np.stack([vh, ve], axis=1)  # (3, 2)
    M_pinv = np.linalg.pinv(M)  # (2, 3)

    i0 = estimate_incident_i0(p01, m_glass=m_glass, mag=mag_key)
    trans = np.clip(p01.astype(np.float64) / i0[None, None, :], 1.0 / 255.0, 1.25)
    od10 = np.maximum(-np.log10(np.clip(trans, 1.0 / 255.0, 1.0)), 0.0)
    od_norm = np.linalg.norm(od10, axis=-1)

    conc = np.maximum(np.einsum("sc,hwc->hws", M_pinv, od10), 0.0)
    c_h = conc[..., 0].astype(np.float32)
    c_e = conc[..., 1].astype(np.float32)

    recon = c_h[..., None].astype(np.float64) * vh[None, None, :] + c_e[..., None].astype(np.float64) * ve[None, None, :]
    off_cone = np.linalg.norm(od10 - recon, axis=-1).astype(np.float32)

    # FAIL-06 cobalt-blue / neon off-cone emission detector (strictly outside passive H&E cone)
    # Normal dark Hematoxylin has B < 0.75 * I0_B (passive absorption); FAIL-06 neon cobalt blobs
    # emit/transmit B >= 0.90 * I0_B while crushing R & G, violating passive Beer-Lambert optics.
    r, g, b = p01[..., 0], p01[..., 1], p01[..., 2]
    b_rel = b / max(float(i0[2]), 0.45)
    cobalt_mask = (b_rel > 0.90) & ((b - np.maximum(r, g)) > 0.35) & (off_cone > 0.12)
    cobalt_frac = float(cobalt_mask.mean())

    # Tissue-fold OD over-saturation (muddy collapsed purple-black regions)
    t_cnt = int(m_tissue.sum())
    if t_cnt > 0:
        fold_sat = m_tissue & ((od_norm > 1.35) | ((c_h > 1.15) & (np.minimum(np.minimum(r, g), b) < 0.06)))
        fold_sat_frac = float(fold_sat.sum()) / float(t_cnt)
        off_cone_mean = float(off_cone[m_tissue].mean())
    else:
        fold_sat_frac = 0.0
        off_cone_mean = 0.0

    return {
        "c_h": c_h,
        "c_e": c_e,
        "od10": od10.astype(np.float32),
        "od_norm": od_norm.astype(np.float32),
        "off_cone": off_cone,
        "off_cone_mean": off_cone_mean,
        "trans": trans.astype(np.float32),
        "i0_rgb": i0,
        "m_glass": m_glass,
        "m_tissue": m_tissue,
        "cobalt_artifact_frac": cobalt_frac,
        "tissue_fold_saturation_frac": fold_sat_frac,
    }


def _scharr_grad_mag(arr: np.ndarray) -> np.ndarray:
    """Native 1:1 rotationally isotropic Scharr gradient magnitude (normalized by 1/32)."""
    f = arr.astype(np.float32)
    gx = cv2.Scharr(f, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REFLECT) / 32.0
    gy = cv2.Scharr(f, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REFLECT) / 32.0
    return np.hypot(gx, gy)


# =============================================================================
# 2. Pillar 1: Multi-Scale Beer-Lambert Nuclear Morphometry
# =============================================================================
def extract_nuclear_morphometry(
    rgb_01: np.ndarray,
    mag: str = "10X",
    od_bundle: Optional[Dict[str, Any]] = None,
    return_mask: bool = False,
) -> Dict[str, Any]:
    """Extract multi-scale Beer-Lambert nuclear morphometry & chromatin rim contrast at 1:1."""
    p01 = _as_rgb01(rgb_01)
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    od = od_bundle if od_bundle is not None else deconvolve_beer_lambert_od(p01, mag=mag_key)

    c_h: np.ndarray = od["c_h"]
    c_e: np.ndarray = od["c_e"]
    od_norm: np.ndarray = od["od_norm"]
    m_tissue: np.ndarray = od["m_tissue"]
    m_glass: np.ndarray = od["m_glass"]

    # Erode tissue mask so 1:1 Laplacian / gradients never straddle glass edges
    k_erode = np.ones((3, 3), dtype=np.uint8)
    mt_in = cv2.erode(m_tissue.astype(np.uint8), k_erode, iterations=1) > 0
    if int(mt_in.sum()) < 64:
        mt_in = m_tissue.copy()
    tissue_px = int(mt_in.sum())

    # Native 1:1 eroded tissue Laplacian variance (Invariant #2)
    gray255 = _luma(p01).astype(np.float64) * 255.0
    lap = cv2.Laplacian(gray255, cv2.CV_64F)
    tissue_lap_var = float(lap[mt_in].var()) if tissue_px >= 16 else 0.0
    glass_px = int(m_glass.sum())
    glass_luma = float(np.median(_luma(p01)[m_glass])) if glass_px >= 32 else None

    if tissue_px < 128:
        res: Dict[str, Any] = {
            "tissue_px": tissue_px,
            "glass_px": glass_px,
            "glass_luma": glass_luma,
            "tissue_lap_var_1to1": tissue_lap_var,
            "nuclear_count": 0,
            "nuclear_density_per_100k_px": 0.0,
            "nuclear_areas_px": np.empty((0,), dtype=np.float32),
            "nuclear_area_median_px": 0.0,
            "nuclear_circularity_median": 0.0,
            "chromatin_rim_contrast": 0.0,
            "chromatin_rim_step": 0.0,
            "chromatin_rim_grad": 0.0,
            "chromatin_rim_lap_rms": 0.0,
            "ch_dynamic_gap": 0.0,
            "he_ratio": 0.0,
            "h_dominant_frac": 0.0,
            "cobalt_artifact_frac": float(od["cobalt_artifact_frac"]),
            "tissue_fold_saturation_frac": float(od["tissue_fold_saturation_frac"]),
            "off_cone_mean": float(od["off_cone_mean"]),
        }
        if return_mask:
            res["nuclear_mask"] = np.zeros(p01.shape[:2], dtype=bool)
        return res

    # Physiological H/E balance inside stained tissue
    ch_vals = c_h[mt_in]
    ce_vals = c_e[mt_in]
    he_ratio = float(ch_vals.sum()) / max(float(ce_vals.sum()), 1e-6)
    stained = mt_in & (od_norm > 0.10)
    if int(stained.sum()) >= 32:
        h_dom_frac = float((c_h[stained] > c_e[stained]).mean())
    else:
        h_dom_frac = float((ch_vals > ce_vals).mean())

    ch_q50 = float(np.percentile(ch_vals, 50.0))
    ch_q95 = float(np.percentile(ch_vals, 95.0))
    ch_dyn_gap = max(0.0, ch_q95 - ch_q50)

    # Magnification-calibrated multi-scale DoG nuclear prominence bank
    if mag_key == "4X":
        sigmas = (0.65, 1.15, 1.80)
        area_min, area_max = 4.0, 75.0
        abs_ch_thr = 0.14
        prom_thr = 0.025
        min_dist_px = 0.75
        h_min = 0.04
        collar_outer_k = 5
        open_iter = 0
    else:
        sigmas = (1.00, 1.80, 3.00)
        area_min, area_max = 12.0, 260.0
        abs_ch_thr = 0.15
        prom_thr = 0.030
        min_dist_px = 1.10
        h_min = 0.045
        collar_outer_k = 7
        open_iter = 1

    # Multi-scale Hematoxylin prominence (detects both small lymphocytes & large epithelial nuclei)
    prom_ms = np.zeros_like(c_h, dtype=np.float32)
    for s in sigmas:
        fg_s = cv2.GaussianBlur(c_h, (0, 0), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT)
        bg_s = cv2.GaussianBlur(c_h, (0, 0), sigmaX=2.6 * s, sigmaY=2.6 * s, borderType=cv2.BORDER_REFLECT)
        prom_ms = np.maximum(prom_ms, np.maximum(0.0, fg_s - bg_s))

    ch_smooth = cv2.GaussianBlur(c_h, (3, 3), sigmaX=0.8, borderType=cv2.BORDER_REFLECT)
    q_ch = float(np.percentile(ch_smooth[mt_in], 70.0))
    nuc_cand = (
        mt_in
        & (ch_smooth > max(abs_ch_thr, q_ch * 0.90))
        & (prom_ms > prom_thr)
        & ((c_h > 0.78 * c_e) | (prom_ms > 2.2 * prom_thr))
    ).astype(np.uint8) * 255

    if open_iter > 0:
        k_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        nuc_cand = cv2.morphologyEx(nuc_cand, cv2.MORPH_OPEN, k_ell, iterations=open_iter)

    grad_ch = _scharr_grad_mag(c_h)
    nuc_fg_px = int((nuc_cand > 0).sum())
    if nuc_fg_px < int(area_min):
        res = {
            "tissue_px": tissue_px,
            "glass_px": glass_px,
            "glass_luma": glass_luma,
            "tissue_lap_var_1to1": tissue_lap_var,
            "nuclear_count": 0,
            "nuclear_density_per_100k_px": 0.0,
            "nuclear_areas_px": np.empty((0,), dtype=np.float32),
            "nuclear_area_median_px": 0.0,
            "nuclear_circularity_median": 0.0,
            "chromatin_rim_contrast": 0.10 * ch_dyn_gap,
            "chromatin_rim_step": 0.0,
            "chromatin_rim_grad": 0.0,
            "chromatin_rim_lap_rms": 0.0,
            "ch_dynamic_gap": ch_dyn_gap,
            "he_ratio": he_ratio,
            "h_dominant_frac": h_dom_frac,
            "cobalt_artifact_frac": float(od["cobalt_artifact_frac"]),
            "tissue_fold_saturation_frac": float(od["tissue_fold_saturation_frac"]),
            "off_cone_mean": float(od["off_cone_mean"]),
        }
        if return_mask:
            res["nuclear_mask"] = np.zeros(p01.shape[:2], dtype=bool)
        return res

    # Topographic prominence + distance relief with geodesic h-maxima watershed splitting
    dist = cv2.distanceTransform(nuc_cand, cv2.DIST_L2, 5)
    prom_scale = max(1e-4, float(np.percentile(prom_ms[nuc_cand > 0], 98.0)))
    dist_scale = max(1e-4, float(dist.max()))
    relief = (
        0.55 * np.clip(prom_ms / prom_scale, 0.0, 1.0)
        + 0.45 * np.clip(dist / dist_scale, 0.0, 1.0)
    ) * (nuc_cand > 0).astype(np.float32)
    relief_sm = cv2.GaussianBlur(relief, (3, 3), 0.75, borderType=cv2.BORDER_REFLECT)

    rec = np.maximum(0.0, relief_sm - h_min)
    k3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(32):
        nxt = np.minimum(cv2.dilate(rec, k3), relief_sm)
        if float(np.max(np.abs(nxt - rec))) < 1e-5:
            rec = nxt
            break
        rec = nxt

    peaks = (
        (nuc_cand > 0)
        & (dist >= min_dist_px)
        & (rec > 0.04)
        & (rec >= cv2.dilate(rec, k3) - 1e-5)
    ).astype(np.uint8)
    n_markers, markers = cv2.connectedComponents(peaks)

    if n_markers > 1:
        topo_u8 = np.clip(np.round((1.0 - np.clip(relief_sm, 0.0, 1.0)) * 255.0), 0.0, 255.0).astype(np.uint8)
        ws_bgr = cv2.cvtColor(topo_u8, cv2.COLOR_GRAY2BGR)
        markers_ws = np.zeros_like(markers, dtype=np.int32)
        markers_ws[nuc_cand == 0] = 1
        markers_ws[markers > 0] = markers[markers > 0] + 1
        cv2.watershed(ws_bgr, markers_ws)
        active_labels = markers_ws * (nuc_cand > 0).astype(np.int32)
        max_lbl = int(n_markers + 1)
    else:
        n_cc, cc_map = cv2.connectedComponents(nuc_cand)
        active_labels = np.where(cc_map > 0, cc_map + 1, 0).astype(np.int32)
        max_lbl = int(n_cc + 1)

    # Fast sorted pixel extraction per basin label (avoids re-merging adjacent nuclei)
    fg_ys, fg_xs = np.nonzero(active_labels > 1)
    areas: List[float] = []
    circs: List[float] = []
    valid_mask = np.zeros(p01.shape[:2], dtype=bool)

    if fg_ys.size > 0:
        fg_lbls = active_labels[fg_ys, fg_xs]
        order = np.argsort(fg_lbls, kind="mergesort")
        fg_lbls_s = fg_lbls[order]
        fg_ys_s = fg_ys[order]
        fg_xs_s = fg_xs[order]
        uniq_lbls, start_idx, counts = np.unique(fg_lbls_s, return_index=True, return_counts=True)
        h_img, w_img = active_labels.shape

        for u_lbl, s_i, cnt_px in zip(uniq_lbls, start_idx, counts):
            lbl_int = int(u_lbl)
            if lbl_int <= 1 or lbl_int > max_lbl:
                continue
            area_px = float(cnt_px)
            if area_px < area_min or area_px > area_max:
                continue
            ys_l = fg_ys_s[s_i : s_i + cnt_px]
            xs_l = fg_xs_s[s_i : s_i + cnt_px]
            valid_mask[ys_l, xs_l] = True
            areas.append(area_px)

            # Circularity on local ROI via exact contour perimeter
            y0, y1 = max(0, int(ys_l.min()) - 2), min(h_img, int(ys_l.max()) + 3)
            x0, x1 = max(0, int(xs_l.min()) - 2), min(w_img, int(xs_l.max()) + 3)
            sub_u8 = (active_labels[y0:y1, x0:x1] == lbl_int).astype(np.uint8) * 255
            cs, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                c_best = max(cs, key=cv2.contourArea)
                perim = float(cv2.arcLength(c_best, True))
                c_area = max(float(cv2.contourArea(c_best)), 1.0)
                if perim > 1e-4:
                    circ = float(np.clip(4.0 * math.pi * c_area / (perim * perim), 0.0, 1.0))
                    circs.append(circ)

    # Chromatin rim contrast: nuclear core/rim C_H step + rim |grad(C_H)| + 1:1 chromatin Laplacian RMS
    lap_ch = cv2.Laplacian(c_h.astype(np.float32), cv2.CV_32F, borderType=cv2.BORDER_REFLECT)
    if bool(valid_mask.any()):
        vm_u8 = valid_mask.astype(np.uint8)
        dil_1 = cv2.dilate(vm_u8, k3, iterations=1) > 0
        ero_1 = cv2.erode(vm_u8, k3, iterations=1) > 0
        rim_ring = dil_1 & (~ero_1) & mt_in
        k_col = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (collar_outer_k, collar_outer_k))
        collar = (cv2.dilate(vm_u8, k_col, iterations=1) > 0) & (~dil_1) & mt_in
        if int(collar.sum()) >= 16:
            rim_step = float(np.median(c_h[valid_mask]) - np.median(c_h[collar]))
        else:
            rim_step = float(np.median(c_h[valid_mask]) - ch_q50)
        rim_step = max(0.0, rim_step)
        rim_grad = float(np.median(grad_ch[rim_ring])) if int(rim_ring.sum()) >= 8 else float(np.median(grad_ch[valid_mask]))
        nuc_support = (valid_mask | rim_ring) & mt_in
        rim_lap_ch = float(np.sqrt(np.mean(lap_ch[nuc_support] ** 2))) if bool(nuc_support.any()) else 0.0
    else:
        rim_step = 0.0
        rim_grad = 0.0
        rim_lap_ch = 0.0

    chromatin_rim_contrast = 0.35 * rim_step + 0.30 * (2.5 * rim_grad) + 0.25 * (1.5 * rim_lap_ch) + 0.10 * ch_dyn_gap
    areas_arr = np.asarray(areas, dtype=np.float32)
    n_nuc = int(areas_arr.size)
    density = float(n_nuc) / (float(tissue_px) / 100_000.0)

    res = {
        "tissue_px": tissue_px,
        "glass_px": glass_px,
        "glass_luma": glass_luma,
        "tissue_lap_var_1to1": tissue_lap_var,
        "nuclear_count": n_nuc,
        "nuclear_density_per_100k_px": density,
        "nuclear_areas_px": areas_arr,
        "nuclear_area_median_px": float(np.median(areas_arr)) if n_nuc else 0.0,
        "nuclear_circularity_median": float(np.median(circs)) if circs else 0.0,
        "chromatin_rim_contrast": float(chromatin_rim_contrast),
        "chromatin_rim_step": float(rim_step),
        "chromatin_rim_grad": float(rim_grad),
        "chromatin_rim_lap_rms": float(rim_lap_ch),
        "ch_dynamic_gap": float(ch_dyn_gap),
        "he_ratio": float(he_ratio),
        "h_dominant_frac": float(h_dom_frac),
        "cobalt_artifact_frac": float(od["cobalt_artifact_frac"]),
        "tissue_fold_saturation_frac": float(od["tissue_fold_saturation_frac"]),
        "off_cone_mean": float(od["off_cone_mean"]),
    }
    if return_mask:
        res["nuclear_mask"] = valid_mask
    return res


# =============================================================================
# 3. Pillar 2: Goblet-Cell & Glandular Mucin Clearing Index
# =============================================================================
def extract_goblet_glandular_metrics(
    rgb_01: np.ndarray,
    mag: str = "10X",
    od_bundle: Optional[Dict[str, Any]] = None,
    return_masks: bool = False,
) -> Dict[str, Any]:
    """Measure goblet-cell mucin vacuole optical clearing & glandular boundary sharpness at 1:1.

    Directly quantifies:
    - ``mucin_vacuole_clearing_score`` in ``[0, 1]``: optical transparency, achromatic
      purity, vacuole-to-epithelial-collar OD contrast, and intra-vacuole cleanliness of
      goblet vacuoles & internal crypt lumens (excluding exterior background slide glass).
    - ``glandular_boundary_gradient``: 1:1 Scharr gradient magnitude of total OD and
      H-E stain polarity along crypt/vacuole apical walls & epithelium-stroma interfaces.
    """
    p01 = _as_rgb01(rgb_01)
    mag_key = "4X" if str(mag).upper() == "4X" else "10X"
    od = od_bundle if od_bundle is not None else deconvolve_beer_lambert_od(p01, mag=mag_key)

    c_h: np.ndarray = od["c_h"]
    c_e: np.ndarray = od["c_e"]
    od_norm: np.ndarray = od["od_norm"]
    trans: np.ndarray = od["trans"]
    m_tissue: np.ndarray = od["m_tissue"]
    m_glass: np.ndarray = od["m_glass"]

    h, w = p01.shape[:2]
    if mag_key == "4X":
        close_r = 7
        vac_area_min, vac_area_max = 6.0, 420.0
        collar_r = 3
        wall_dil = 3
        he_sigma = 1.0
        min_circ, min_sol = 0.28, 0.50
    else:
        close_r = 16
        vac_area_min, vac_area_max = 20.0, 2400.0
        collar_r = 5
        wall_dil = 5
        he_sigma = 2.0
        min_circ, min_sol = 0.30, 0.55

    # Build intra-tissue envelope excluding exterior open slide glass
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    m_closed = cv2.morphologyEx(m_tissue.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0

    # Exterior glass = glass components connected to frame border OR very large open glass pools
    ext_glass = np.zeros((h, w), dtype=bool)
    if bool(m_glass.any()):
        n_g, g_lbls, g_stats, _ = cv2.connectedComponentsWithStats(m_glass.astype(np.uint8), connectivity=4)
        border_lbls = set(np.unique(g_lbls[0, :])) | set(np.unique(g_lbls[-1, :])) | set(np.unique(g_lbls[:, 0])) | set(np.unique(g_lbls[:, -1]))
        border_lbls.discard(0)
        large_thr = int(vac_area_max * 2.5)
        for lbl in range(1, n_g):
            if lbl in border_lbls or int(g_stats[lbl, cv2.CC_STAT_AREA]) > large_thr:
                ext_glass[g_lbls == lbl] = True

    m_env = m_closed & (~ext_glass)
    env_px = int(m_env.sum())
    if env_px < 128:
        out: Dict[str, Any] = {
            "env_px": env_px,
            "vacuole_count": 0,
            "has_vacuoles": False,
            "vacuole_density_per_100k_px": 0.0,
            "vacuole_area_frac": 0.0,
            "mucin_vacuole_clearing_score": None,
            "mucin_transmittance_clarity": None,
            "mucin_achromatic_purity": None,
            "mucin_rim_contrast": None,
            "mucin_internal_cleanliness": None,
            "glandular_boundary_gradient": 0.0,
            "lumen_wall_gradient": 0.0,
            "basement_interface_gradient": 0.0,
        }
        if return_masks:
            out["vacuole_mask"] = np.zeros((h, w), dtype=bool)
            out["boundary_band_mask"] = np.zeros((h, w), dtype=bool)
        return out

    # Relative transmittance luma & chromaticity inside intra-tissue envelope
    luma_t = 0.299 * trans[..., 0] + 0.587 * trans[..., 1] + 0.114 * trans[..., 2]
    chroma_t = trans.max(axis=-1) - trans.min(axis=-1)

    # Candidate internal clear pockets (generous enough to catch partially muddy vacuoles too!)
    vac_cand = (m_env & (od_norm < 0.30) & (luma_t > 0.66)).astype(np.uint8)
    if mag_key != "4X":
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        vac_cand = cv2.morphologyEx(vac_cand, cv2.MORPH_OPEN, k3)

    n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(vac_cand, connectivity=4)
    k_col_in = np.ones((3, 3), dtype=np.uint8)
    k_col_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))

    vac_mask = np.zeros((h, w), dtype=bool)
    vac_scores: List[float] = []
    vac_weights: List[float] = []
    t_clears: List[float] = []
    p_achroms: List[float] = []
    c_rims: List[float] = []
    s_cleans: List[float] = []

    for lbl in range(1, n_cc):
        area = float(cc_stats[lbl, cv2.CC_STAT_AREA])
        if area < vac_area_min or area > vac_area_max:
            continue
        x0 = int(cc_stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(cc_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])

        pad = collar_r + 2
        ry0, ry1 = max(0, y0 - pad), min(h, y0 + bh + pad)
        rx0, rx1 = max(0, x0 - pad), min(w, x0 + bw + pad)
        comp_sub = (cc_lbls[ry0:ry1, rx0:rx1] == lbl).astype(np.uint8)

        # Geometry check: compact rounded mucin droplet or crypt lumen
        cs, _ = cv2.findContours(comp_sub * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c_best = max(cs, key=cv2.contourArea)
        perim = float(cv2.arcLength(c_best, True))
        c_area = max(float(cv2.contourArea(c_best)), 1.0)
        hull_area = max(float(cv2.contourArea(cv2.convexHull(c_best))), 1.0)
        solidity = c_area / hull_area
        circ = (4.0 * math.pi * c_area / (perim * perim)) if perim > 1e-4 else 0.0
        if solidity < min_sol or circ < min_circ:
            continue

        # Stained epithelial collar verification (rejects cracks / open exterior glass)
        dil_out = cv2.dilate(comp_sub, k_col_out, iterations=1) > 0
        dil_in = cv2.dilate(comp_sub, k_col_in, iterations=1) > 0
        ring = dil_out & (~dil_in)
        ring_px = int(ring.sum())
        if ring_px < 8:
            continue

        env_sub = m_env[ry0:ry1, rx0:rx1]
        tis_sub = m_tissue[ry0:ry1, rx0:rx1]
        od_sub = od_norm[ry0:ry1, rx0:rx1]
        ch_sub = chroma_t[ry0:ry1, rx0:rx1]

        ring_tis_frac = float((ring & tis_sub).sum()) / float(ring_px)
        if ring_tis_frac < 0.50:
            continue

        comp_bool = comp_sub > 0
        od_int_mean = float(od_sub[comp_bool].mean())
        od_ring_mean = float(od_sub[ring & env_sub].mean()) if bool((ring & env_sub).any()) else float(od_sub[ring].mean())
        od_step = od_ring_mean - od_int_mean
        if od_step < 0.055:
            continue

        # Four physical components of optical mucin vacuole clearing (calibrated to GI brightfield H&E)
        t_clear = float(np.clip(1.0 - od_int_mean / 0.48, 0.0, 1.0))
        p_achrom = float(np.clip(1.0 - float(ch_sub[comp_bool].mean()) / 0.42, 0.0, 1.0))
        c_rim = float(np.clip(od_step / 0.32, 0.0, 1.0))
        s_clean = float(np.clip(1.0 - float(od_sub[comp_bool].std()) / 0.16, 0.0, 1.0))
        score = 0.35 * t_clear + 0.25 * p_achrom + 0.25 * c_rim + 0.15 * s_clean

        vac_mask[ry0:ry1, rx0:rx1] |= comp_bool
        vac_scores.append(score)
        vac_weights.append(math.sqrt(area))
        t_clears.append(t_clear)
        p_achroms.append(p_achrom)
        c_rims.append(c_rim)
        s_cleans.append(s_clean)

    # 1:1 Glandular boundary gradient sharpness (crypt/vacuole apical walls + basement membrane interface)
    grad_od = _scharr_grad_mag(od_norm)
    grad_he = _scharr_grad_mag(c_h - c_e)

    mt_eroded = cv2.erode(m_tissue.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    if int(mt_eroded.sum()) < 32:
        mt_eroded = m_tissue.copy()

    # Band A: Apical walls around verified goblet vacuoles & crypt lumens
    k_wall = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wall_dil, wall_dil))
    if bool(vac_mask.any()):
        v_u8 = vac_mask.astype(np.uint8)
        lumen_wall = (cv2.dilate(v_u8, k_wall, iterations=1) > 0) & (cv2.erode(v_u8, np.ones((3, 3), dtype=np.uint8), iterations=1) == 0)
        lumen_wall = lumen_wall & m_env
    else:
        lumen_wall = np.zeros((h, w), dtype=bool)

    # Band B: Basement-membrane / epithelium-stroma H-E polarity transition inside eroded tissue
    diff_he = cv2.GaussianBlur((c_h - c_e).astype(np.float32), (0, 0), sigmaX=he_sigma, borderType=cv2.BORDER_REFLECT)
    k3_sq = np.ones((3, 3), dtype=np.uint8)
    epi_hi = cv2.dilate((diff_he > 0.03).astype(np.uint8), k3_sq, iterations=1) > 0
    str_lo = cv2.dilate((diff_he < -0.03).astype(np.uint8), k3_sq, iterations=1) > 0
    basement_band = epi_hi & str_lo & mt_eroded

    boundary_band = lumen_wall | basement_band

    def _band_grad(mask_b: np.ndarray) -> float:
        if int(mask_b.sum()) < 16:
            return 0.0
        return float(np.median(grad_od[mask_b]) + 0.50 * np.median(grad_he[mask_b]))

    lumen_wall_grad = _band_grad(lumen_wall)
    basement_grad = _band_grad(basement_band)
    if int(boundary_band.sum()) >= 16:
        gland_grad = _band_grad(boundary_band)
    elif int(mt_eroded.sum()) >= 32:
        gland_grad = float(np.percentile(grad_od[mt_eroded], 75.0) + 0.50 * np.percentile(grad_he[mt_eroded], 75.0))
    else:
        gland_grad = 0.0

    n_vac = len(vac_scores)
    if n_vac > 0:
        w_arr = np.asarray(vac_weights, dtype=np.float64)
        w_sum = max(float(w_arr.sum()), 1e-9)
        mvcs = float(np.dot(vac_scores, w_arr) / w_sum)
        tc_agg = float(np.dot(t_clears, w_arr) / w_sum)
        pa_agg = float(np.dot(p_achroms, w_arr) / w_sum)
        cr_agg = float(np.dot(c_rims, w_arr) / w_sum)
        sc_agg = float(np.dot(s_cleans, w_arr) / w_sum)
    else:
        mvcs = None
        tc_agg = None
        pa_agg = None
        cr_agg = None
        sc_agg = None

    vac_area_frac = float(vac_mask.sum()) / float(env_px)
    vac_density = float(n_vac) / (float(env_px) / 100_000.0)

    out = {
        "env_px": env_px,
        "vacuole_count": n_vac,
        "has_vacuoles": bool(n_vac > 0),
        "vacuole_density_per_100k_px": vac_density,
        "vacuole_area_frac": vac_area_frac,
        "mucin_vacuole_clearing_score": mvcs,
        "mucin_transmittance_clarity": tc_agg,
        "mucin_achromatic_purity": pa_agg,
        "mucin_rim_contrast": cr_agg,
        "mucin_internal_cleanliness": sc_agg,
        "glandular_boundary_gradient": float(gland_grad),
        "lumen_wall_gradient": float(lumen_wall_grad),
        "basement_interface_gradient": float(basement_grad),
    }
    if return_masks:
        out["vacuole_mask"] = vac_mask
        out["boundary_band_mask"] = boundary_band
    return out


# =============================================================================
# 4. Exact Pure-NumPy Statistics (KS, Wasserstein-1, Patient-Cluster TOST)
# =============================================================================
def ks_2samp_stat(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic ``sup_x |F_a(x) - F_b(x)|`` in ``[0, 1]``."""
    a = np.sort(np.asarray(sample_a, dtype=np.float64))
    b = np.sort(np.asarray(sample_b, dtype=np.float64))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 and b.size == 0:
        return 0.0
    if a.size == 0 or b.size == 0:
        return 1.0
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / float(a.size)
    cdf_b = np.searchsorted(b, grid, side="right") / float(b.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def wasserstein_1d(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Exact 1D Earth Mover's / Wasserstein-1 distance ``integral |F_a(x) - F_b(x)| dx``."""
    a = np.sort(np.asarray(sample_a, dtype=np.float64))
    b = np.sort(np.asarray(sample_b, dtype=np.float64))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0 if (a.size == 0 and b.size == 0) else float("inf")
    all_vals = np.sort(np.concatenate([a, b]))
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    cdf_a = np.searchsorted(a, all_vals[:-1], side="right") / float(a.size)
    cdf_b = np.searchsorted(b, all_vals[:-1], side="right") / float(b.size)
    return float(np.sum(np.abs(cdf_a - cdf_b) * deltas))


def patient_cluster_tost(
    pred_by_patient: Mapping[str, Sequence[float]],
    real_by_patient: Mapping[str, Sequence[float]],
    rel_margin: float = 0.20,
    n_boot: int = 200,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Patient-clustered bootstrap Two One-Sided Tests (TOST, alpha=0.05 via 90% CI)."""
    p_means = [float(np.mean(v)) for v in pred_by_patient.values() if len(v) > 0]
    r_means = [float(np.mean(v)) for v in real_by_patient.values() if len(v) > 0]
    n_p, n_r = len(p_means), len(r_means)
    if n_p < 2 or n_r < 2:
        return {
            "applicable": False,
            "n_patients_pred": n_p,
            "n_patients_real": n_r,
            "rel_margin": float(rel_margin),
            "tost_equivalent": None,
        }
    p_arr = np.asarray(p_means, dtype=np.float64)
    r_arr = np.asarray(r_means, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    boots = np.empty(max(10, int(n_boot)), dtype=np.float64)
    for i in range(boots.size):
        pb = p_arr[rng.integers(0, n_p, size=n_p)].mean()
        rb = r_arr[rng.integers(0, n_r, size=n_r)].mean()
        boots[i] = (pb - rb) / max(abs(rb), 1e-8)
    lo90, hi90 = float(np.percentile(boots, 5.0)), float(np.percentile(boots, 95.0))
    pt_rel = float((p_arr.mean() - r_arr.mean()) / max(abs(r_arr.mean()), 1e-8))
    return {
        "applicable": True,
        "n_patients_pred": n_p,
        "n_patients_real": n_r,
        "rel_diff_point": round(pt_rel, 4),
        "rel_diff_ci90": [round(lo90, 4), round(hi90, 4)],
        "rel_margin": float(rel_margin),
        "tost_equivalent": bool(lo90 >= -rel_margin and hi90 <= rel_margin),
    }


def _tolerant_dice(mask_a: np.ndarray, mask_b: np.ndarray, tol_px: int = 2) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    denom = float(a.sum() + b.sum())
    if denom < 1.0:
        return 1.0
    if tol_px <= 0:
        return float(2.0 * (a & b).sum() / denom)
    k = 2 * int(tol_px) + 1
    ker = np.ones((k, k), dtype=np.uint8)
    da = cv2.dilate(a.astype(np.uint8), ker, iterations=1) > 0
    db = cv2.dilate(b.astype(np.uint8), ker, iterations=1) > 0
    return float(((a & db).sum() + (b & da).sum()) / denom)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    if xa.size < 2 or xb.size != xa.size:
        return 0.0
    xa_c = xa - xa.mean()
    xb_c = xb - xb.mean()
    den = math.sqrt(float((xa_c * xa_c).sum() * (xb_c * xb_c).sum()))
    if den < 1e-12:
        return 1.0 if float(np.max(np.abs(xa - xb))) < 1e-6 else 0.0
    return float(np.clip((xa_c * xb_c).sum() / den, -1.0, 1.0))


def infer_anonymous_patient_id(name: str, default_id: str = "cohort_default") -> str:
    """Extract anonymous patient token (e.g. ``PAT_11`` or 6-hex hash) with zero PII."""
    stem = Path(str(name)).stem
    m_pat = re.search(r"(PAT_\d+)", stem, flags=re.IGNORECASE)
    if m_pat:
        return m_pat.group(1).upper()
    m_val = re.search(r"(val\d*x?_\d+_[0-9a-f]{6})", stem, flags=re.IGNORECASE)
    if m_val:
        return m_val.group(1).lower()
    m_hex = re.search(r"([0-9a-f]{6,12})", stem, flags=re.IGNORECASE)
    if m_hex:
        return f"uid_{m_hex.group(1).lower()}"
    return default_id


# =============================================================================
# 5. Core Evaluator (Paired & Unpaired Cohort) + Clinical Quality Gate Verdict
# =============================================================================
def _weighted_or_patient_aggregate(
    values: Sequence[float],
    patient_ids: Optional[Sequence[str]] = None,
) -> float:
    """Compute patient-balanced mean when multiple anonymous patients are supplied."""
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return 0.0
    if patient_ids is None or len(patient_ids) != len(values):
        return float(np.median(arr))
    by_pat: Dict[str, List[float]] = defaultdict(list)
    for pid, v in zip(patient_ids, values):
        if v is not None and math.isfinite(float(v)):
            by_pat[str(pid)].append(float(v))
    if len(by_pat) <= 1:
        return float(np.median(arr))
    pat_meds = [float(np.median(vs)) for vs in by_pat.values() if vs]
    return float(np.mean(pat_meds))


def evaluate_downstream_parity(
    pred_images: Iterable[np.ndarray],
    real_images: Iterable[np.ndarray],
    *,
    profile: str = "10X",
    mode: str = "unpaired",
    pred_patient_ids: Optional[Sequence[str]] = None,
    real_patient_ids: Optional[Sequence[str]] = None,
    pred_tho_images: Optional[Iterable[np.ndarray]] = None,
    pred_rbc_masks: Optional[Iterable[Optional[np.ndarray]]] = None,
    pred_feats: Optional[np.ndarray] = None,
    real_feats: Optional[np.ndarray] = None,
    train_feats: Optional[np.ndarray] = None,
    train_patient_ids: Optional[Sequence[str]] = None,
    real_strata: Optional[Sequence[str]] = None,
    prdc_k: int = 5,
    compute_topology: bool = True,
    external_metrics: Optional[Mapping[str, Any]] = None,
    shift_tol_px: int = 2,
    seed: int = 2026,
    eval_split: str = "val",
    sr_capture_mode: str = "auto",
    real_feat_patient_ids: Optional[Sequence[str]] = None,
    paired_domains: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run full Nuclear, Goblet-Mucin, Betti-1 Topology, HC-04 RBC & CP-PRDC/UOT Clinical Gate.

    Args:
        pred_images: Iterable of ``(H, W, 3)`` Virtual H&E RGB arrays (streamed one-by-one).
        real_images: Iterable of ``(H, W, 3)`` Real Lab H&E RGB arrays.
        profile: Clinical gate track (``10X``, ``4X``, ``SR_25X``, ``LIVE_VIEW_STUDENT``).
        mode: ``"paired"`` (1-to-1 aligned images) or ``"unpaired"`` (patient-clustered cohort).
        pred_patient_ids: Optional anonymous patient UIDs aligned with ``pred_images``.
        real_patient_ids: Optional anonymous patient UIDs aligned with ``real_images``.
        pred_tho_images: Optional paired raw ``THÔ`` RGB arrays aligned with ``pred_images``
            for HC-04 heme Q-band extravasated RBC Eosin fidelity verification.
        pred_rbc_masks: Optional explicit boolean RBC masks aligned with ``pred_images``.
        pred_feats: Optional ``(N_g, D)`` pathology foundation-model embeddings (e.g. Phikon-v2)
            for Cross-Patient LOO-kNN PRDC + Authenticity + Debiased Unbalanced Sinkhorn.
        real_feats: Optional ``(N_r, D)`` real H&E foundation-model embeddings.
        train_feats: Optional ``(N_t, D)`` train real H&E embeddings for ``auth_pct``.
        train_patient_ids: Optional anonymous patient UIDs aligned with ``train_feats``.
        real_strata: Optional anatomical stratum labels aligned with ``real_feats``.
        prdc_k: Neighborhood order ``k`` for Cross-Patient PRDC (default 5).
        compute_topology: If True, computes 1:1 2D planar cubical Betti-1 crypt/glass loops.
        external_metrics: Optional dict merging tournament/SR/edge metrics
            (e.g., ``kid_phikon_v2``, ``frc_sr_band_auc``, ``frc_hf_halluc_excess``,
            ``reproj_4x_l1``, ``fps``).
        shift_tol_px: Spatial shift tolerance (px) for paired nuclear/vacuole Dice.
        seed: Deterministic seed for patient-clustered TOST bootstrap.

    Returns:
        Structured dict with ``verdict`` (``PASS_CLINICAL_STUDIO`` or
        ``NEEDS_WAVE5_REFINEMENT``), full morphometry, goblet-clearing, Betti-1 topology,
        HC-04 RBC fidelity, optional CP-PRDC/UOT manifold parity, and Wave-5 diagnostics.
    """
    prof = resolve_profile(profile)
    mag_key = prof.optical_mag
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("paired", "unpaired"):
        raise ValueError(f"mode must be 'paired' or 'unpaired', got {mode!r}")

    tho_iter = iter(pred_tho_images) if pred_tho_images is not None else None
    rbc_mask_iter = iter(pred_rbc_masks) if pred_rbc_masks is not None else None
    topo_min_pers = 0.14 if mag_key == "4X" else 0.16

    def _run_stream(
        imgs: Iterable[np.ndarray],
        keep_spatial: bool,
        run_rbc: bool,
    ) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, np.ndarray]],
        List[Dict[str, float]],
        List[np.ndarray],
        List[Dict[str, Any]],
        int,
    ]:
        nucs: List[Dict[str, Any]] = []
        gobs: List[Dict[str, Any]] = []
        spatial: List[Dict[str, np.ndarray]] = []
        topos: List[Dict[str, float]] = []
        dgms: List[np.ndarray] = []
        rbcs: List[Dict[str, Any]] = []
        total_px = 0
        for img in imgs:
            rgb01 = _as_rgb01(img)
            total_px += int(rgb01.shape[0] * rgb01.shape[1])
            od = deconvolve_beer_lambert_od(rgb01, mag=mag_key)
            nm = extract_nuclear_morphometry(rgb01, mag=mag_key, od_bundle=od, return_mask=keep_spatial)
            gm = extract_goblet_glandular_metrics(rgb01, mag=mag_key, od_bundle=od, return_masks=keep_spatial)
            if compute_topology:
                phi_gland = od["c_h"] + 0.35 * od["c_e"]
                dgm, topo_st = compute_planar_cubical_betti1_loops(
                    phi_gland,
                    min_persistence=topo_min_pers,
                    m_glass=od["m_glass"],
                    m_tissue=od["m_tissue"],
                )
                topos.append(topo_st)
                dgms.append(dgm)
            if run_rbc:
                tho_im = next(tho_iter, None) if tho_iter is not None else None
                rmask = next(rbc_mask_iter, None) if rbc_mask_iter is not None else None
                rbc_st = extract_rbc_eosin_fidelity(
                    od["c_h"],
                    od["c_e"],
                    rbc_mask=rmask,
                    tho_rgb_01=tho_im,
                    he_rgb_01=rgb01 if (rmask is None and tho_im is None) else None,
                    m_tissue=od["m_tissue"],
                    m_glass=od["m_glass"],
                    mag=mag_key,
                )
                rbcs.append(rbc_st)
            if keep_spatial:
                spatial.append(
                    {
                        "nuclear_mask": nm.pop("nuclear_mask"),
                        "vacuole_mask": gm.pop("vacuole_mask"),
                        "boundary_band_mask": gm.pop("boundary_band_mask"),
                        "c_h": od["c_h"],
                        "od_norm": od["od_norm"],
                    }
                )
            nucs.append(nm)
            gobs.append(gm)
        return nucs, gobs, spatial, topos, dgms, rbcs, total_px

    is_paired = mode_norm == "paired"
    pred_nucs, pred_gobs, pred_sp, pred_topos, pred_dgms, pred_rbcs, pred_total_pixels = _run_stream(
        pred_images, keep_spatial=is_paired, run_rbc=True
    )
    real_nucs, real_gobs, real_sp, real_topos, real_dgms, _, _ = _run_stream(
        real_images, keep_spatial=is_paired, run_rbc=False
    )

    if not pred_nucs or not real_nucs:
        raise ValueError(f"Both pred_images ({len(pred_nucs)}) and real_images ({len(real_nucs)}) must be non-empty")
    if is_paired and len(pred_nucs) != len(real_nucs):
        raise ValueError(f"Paired mode requires equal counts: pred={len(pred_nucs)} vs real={len(real_nucs)}")

    # Aggregate Nuclear Morphometry
    p_dens = [r["nuclear_density_per_100k_px"] for r in pred_nucs]
    r_dens = [r["nuclear_density_per_100k_px"] for r in real_nucs]
    dens_pred = _weighted_or_patient_aggregate(p_dens, pred_patient_ids)
    dens_real = _weighted_or_patient_aggregate(r_dens, real_patient_ids)
    nuclear_density_rel_err = abs(dens_pred - dens_real) / max(dens_real, 1e-6) if dens_real > 0 else (0.0 if dens_pred == 0 else 1.0)
    nuclear_density_signed_rel = (dens_pred - dens_real) / max(dens_real, 1e-6) if dens_real > 0 else 0.0

    areas_pred = np.concatenate([r["nuclear_areas_px"] for r in pred_nucs]) if pred_nucs else np.empty((0,), dtype=np.float32)
    areas_real = np.concatenate([r["nuclear_areas_px"] for r in real_nucs]) if real_nucs else np.empty((0,), dtype=np.float32)
    area_ks = ks_2samp_stat(areas_pred, areas_real)
    area_w1 = wasserstein_1d(areas_pred, areas_real)
    real_area_iqr = float(np.percentile(areas_real, 75.0) - np.percentile(areas_real, 25.0)) if areas_real.size >= 4 else 1.0
    area_w1_norm = float(area_w1 / max(real_area_iqr, 1.0)) if math.isfinite(area_w1) else 1.0
    area_med_pred = float(np.median(areas_pred)) if areas_pred.size else 0.0
    area_med_real = float(np.median(areas_real)) if areas_real.size else 0.0

    circ_pred = _weighted_or_patient_aggregate([r["nuclear_circularity_median"] for r in pred_nucs if r["nuclear_count"] > 0])
    circ_real = _weighted_or_patient_aggregate([r["nuclear_circularity_median"] for r in real_nucs if r["nuclear_count"] > 0])

    crc_pred = _weighted_or_patient_aggregate([r["chromatin_rim_contrast"] for r in pred_nucs], pred_patient_ids)
    crc_real = _weighted_or_patient_aggregate([r["chromatin_rim_contrast"] for r in real_nucs], real_patient_ids)
    crc_ratio = crc_pred / max(crc_real, 1e-6) if crc_real > 1e-6 else (1.0 if crc_pred <= 1e-6 else 2.0)

    he_pred = _weighted_or_patient_aggregate([r["he_ratio"] for r in pred_nucs], pred_patient_ids)
    he_real = _weighted_or_patient_aggregate([r["he_ratio"] for r in real_nucs], real_patient_ids)
    he_ratio_rel_err = abs(he_pred - he_real) / max(he_real, 1e-6) if he_real > 1e-6 else 0.0

    hdom_pred = _weighted_or_patient_aggregate([r["h_dominant_frac"] for r in pred_nucs], pred_patient_ids)
    hdom_real = _weighted_or_patient_aggregate([r["h_dominant_frac"] for r in real_nucs], real_patient_ids)

    lap_pred = _weighted_or_patient_aggregate([r["tissue_lap_var_1to1"] for r in pred_nucs], pred_patient_ids)
    lap_real = _weighted_or_patient_aggregate([r["tissue_lap_var_1to1"] for r in real_nucs], real_patient_ids)
    tissue_lap_ratio = lap_pred / max(lap_real, 1e-6) if lap_real > 1e-6 else 1.0

    cobalt_pred = float(np.mean([r["cobalt_artifact_frac"] for r in pred_nucs]))
    cobalt_real = float(np.mean([r["cobalt_artifact_frac"] for r in real_nucs]))
    fold_sat_pred = float(np.mean([r["tissue_fold_saturation_frac"] for r in pred_nucs]))
    fold_sat_real = float(np.mean([r["tissue_fold_saturation_frac"] for r in real_nucs]))
    fold_sat_excess = max(0.0, fold_sat_pred - fold_sat_real)
    off_cone_pred = float(np.mean([r["off_cone_mean"] for r in pred_nucs]))
    off_cone_real = float(np.mean([r["off_cone_mean"] for r in real_nucs]))

    p_gl = [r["glass_luma"] for r in pred_nucs if r["glass_luma"] is not None]
    r_gl = [r["glass_luma"] for r in real_nucs if r["glass_luma"] is not None]
    glass_luma_pred = float(np.median(p_gl)) if p_gl else None
    glass_luma_real = float(np.median(r_gl)) if r_gl else None
    glass_luma_err = (
        abs(glass_luma_pred - glass_luma_real)
        if (glass_luma_pred is not None and glass_luma_real is not None)
        else None
    )

    # Aggregate Goblet-Cell & Glandular Mucin Clearing Index
    p_mvcs_vals = [g["mucin_vacuole_clearing_score"] for g in pred_gobs if g["mucin_vacuole_clearing_score"] is not None]
    r_mvcs_vals = [g["mucin_vacuole_clearing_score"] for g in real_gobs if g["mucin_vacuole_clearing_score"] is not None]
    p_mvcs_pids = (
        [pid for pid, g in zip(pred_patient_ids, pred_gobs) if g["mucin_vacuole_clearing_score"] is not None]
        if pred_patient_ids is not None
        else None
    )
    r_mvcs_pids = (
        [pid for pid, g in zip(real_patient_ids, real_gobs) if g["mucin_vacuole_clearing_score"] is not None]
        if real_patient_ids is not None
        else None
    )

    has_real_vacuoles = len(r_mvcs_vals) > 0
    has_pred_vacuoles = len(p_mvcs_vals) > 0
    mvcs_pred = _weighted_or_patient_aggregate(p_mvcs_vals, p_mvcs_pids) if has_pred_vacuoles else 0.0
    mvcs_real = _weighted_or_patient_aggregate(r_mvcs_vals, r_mvcs_pids) if has_real_vacuoles else 0.0
    if has_real_vacuoles:
        mvcs_ratio = mvcs_pred / max(mvcs_real, 1e-6)
    else:
        mvcs_ratio = 1.0 if not has_pred_vacuoles else 1.0

    vac_frac_pred = _weighted_or_patient_aggregate([g["vacuole_area_frac"] for g in pred_gobs], pred_patient_ids)
    vac_frac_real = _weighted_or_patient_aggregate([g["vacuole_area_frac"] for g in real_gobs], real_patient_ids)

    gbg_pred = _weighted_or_patient_aggregate([g["glandular_boundary_gradient"] for g in pred_gobs], pred_patient_ids)
    gbg_real = _weighted_or_patient_aggregate([g["glandular_boundary_gradient"] for g in real_gobs], real_patient_ids)
    gbg_ratio = gbg_pred / max(gbg_real, 1e-6) if gbg_real > 1e-6 else (1.0 if gbg_pred <= 1e-6 else 2.0)

    # Spatial Paired Metrics (when mode == "paired")
    paired_spatial: Optional[Dict[str, float]] = None
    if is_paired:
        nuc_dices: List[float] = []
        vac_dices: List[float] = []
        ch_corrs: List[float] = []
        grad_corrs: List[float] = []
        for sp_p, sp_r in zip(pred_sp, real_sp):
            if sp_p["c_h"].shape != sp_r["c_h"].shape:
                raise ValueError(
                    f"Paired mode requires identical image shapes: pred={sp_p['c_h'].shape} vs real={sp_r['c_h'].shape}"
                )
            nuc_dices.append(_tolerant_dice(sp_p["nuclear_mask"], sp_r["nuclear_mask"], tol_px=shift_tol_px))
            vac_dices.append(_tolerant_dice(sp_p["vacuole_mask"], sp_r["vacuole_mask"], tol_px=shift_tol_px))
            ch_corrs.append(_pearson_corr(sp_p["c_h"], sp_r["c_h"]))
            grad_corrs.append(_pearson_corr(_scharr_grad_mag(sp_p["od_norm"]), _scharr_grad_mag(sp_r["od_norm"])))
        paired_spatial = {
            "paired_nuclear_dice_tol2": round(float(np.mean(nuc_dices)), 4),
            "paired_vacuole_dice_tol2": round(float(np.mean(vac_dices)), 4),
            "paired_ch_corr": round(float(np.mean(ch_corrs)), 4),
            "paired_boundary_grad_corr": round(float(np.mean(grad_corrs)), 4),
        }

    # Patient-clustered TOST Equivalence (when anonymous patient IDs span >= 2 patients)
    patient_tost: Dict[str, Any] = {"applicable": False}
    if pred_patient_ids is not None and real_patient_ids is not None:
        p_by_pat_d: Dict[str, List[float]] = defaultdict(list)
        r_by_pat_d: Dict[str, List[float]] = defaultdict(list)
        p_by_pat_g: Dict[str, List[float]] = defaultdict(list)
        r_by_pat_g: Dict[str, List[float]] = defaultdict(list)
        for pid, r in zip(pred_patient_ids, pred_nucs):
            p_by_pat_d[str(pid)].append(r["nuclear_density_per_100k_px"])
        for pid, r in zip(real_patient_ids, real_nucs):
            r_by_pat_d[str(pid)].append(r["nuclear_density_per_100k_px"])
        for pid, g in zip(pred_patient_ids, pred_gobs):
            p_by_pat_g[str(pid)].append(g["glandular_boundary_gradient"])
        for pid, g in zip(real_patient_ids, real_gobs):
            r_by_pat_g[str(pid)].append(g["glandular_boundary_gradient"])
        patient_tost = {
            "applicable": len(p_by_pat_d) >= 2 and len(r_by_pat_d) >= 2,
            "nuclear_density_tost": patient_cluster_tost(
                p_by_pat_d, r_by_pat_d, rel_margin=prof.max_nuclear_density_rel_err + 0.05, seed=seed
            ),
            "glandular_boundary_tost": patient_cluster_tost(
                p_by_pat_g, r_by_pat_g, rel_margin=0.22, seed=seed + 1
            ),
        }

    nuclear_parity = {
        "nuclear_count_pred_total": int(areas_pred.size),
        "nuclear_count_real_total": int(areas_real.size),
        "nuclear_density_pred_per_100k_px": round(dens_pred, 3),
        "nuclear_density_real_per_100k_px": round(dens_real, 3),
        "nuclear_density_rel_err": round(nuclear_density_rel_err, 4),
        "nuclear_density_signed_rel_bias": round(nuclear_density_signed_rel, 4),
        "nuclear_area_median_pred_px": round(area_med_pred, 2),
        "nuclear_area_median_real_px": round(area_med_real, 2),
        "nuclear_area_ks_stat": round(area_ks, 4),
        "nuclear_area_w1_norm": round(area_w1_norm, 4),
        "nuclear_circularity_pred": round(circ_pred, 4),
        "nuclear_circularity_real": round(circ_real, 4),
        "chromatin_rim_contrast_pred": round(crc_pred, 4),
        "chromatin_rim_contrast_real": round(crc_real, 4),
        "chromatin_rim_contrast_ratio": round(crc_ratio, 4),
        "he_ratio_pred": round(he_pred, 4),
        "he_ratio_real": round(he_real, 4),
        "he_ratio_rel_err": round(he_ratio_rel_err, 4),
        "h_dominant_frac_pred": round(hdom_pred, 4),
        "h_dominant_frac_real": round(hdom_real, 4),
    }

    goblet_glandular_parity = {
        "has_real_vacuoles": has_real_vacuoles,
        "has_pred_vacuoles": has_pred_vacuoles,
        "vacuole_count_pred_total": int(sum(g["vacuole_count"] for g in pred_gobs)),
        "vacuole_count_real_total": int(sum(g["vacuole_count"] for g in real_gobs)),
        "vacuole_area_frac_pred": round(vac_frac_pred, 5),
        "vacuole_area_frac_real": round(vac_frac_real, 5),
        "mucin_vacuole_clearing_score": round(mvcs_pred, 4),
        "mucin_vacuole_clearing_score_real": round(mvcs_real, 4),
        "mucin_vacuole_clearing_ratio": round(mvcs_ratio, 4),
        "glandular_boundary_gradient_pred": round(gbg_pred, 5),
        "glandular_boundary_gradient_real": round(gbg_real, 5),
        "glandular_boundary_gradient_ratio": round(gbg_ratio, 4),
    }

    stain_safety = {
        "tissue_lap_var_pred_1to1": round(lap_pred, 3),
        "tissue_lap_var_real_1to1": round(lap_real, 3),
        "tissue_lap_var_ratio": round(tissue_lap_ratio, 4),
        "cobalt_artifact_frac_pred": round(cobalt_pred, 6),
        "cobalt_artifact_frac_real": round(cobalt_real, 6),
        "tissue_fold_saturation_frac_pred": round(fold_sat_pred, 5),
        "tissue_fold_saturation_frac_real": round(fold_sat_real, 5),
        "tissue_fold_saturation_excess": round(fold_sat_excess, 5),
        "off_cone_mean_pred": round(off_cone_pred, 5),
        "off_cone_mean_real": round(off_cone_real, 5),
        "glass_luma_pred": round(glass_luma_pred, 4) if glass_luma_pred is not None else None,
        "glass_luma_real": round(glass_luma_real, 4) if glass_luma_real is not None else None,
        "glass_luma_err": round(glass_luma_err, 4) if glass_luma_err is not None else None,
    }

    # Aggregate 2D Planar Cubical Betti-1 Crypt & Glass Topology Parity
    topology_parity: Optional[Dict[str, Any]] = None
    if compute_topology and pred_topos and real_topos:
        b1_p_100k = _weighted_or_patient_aggregate([t["betti1_crypt_per_100k_px"] for t in pred_topos], pred_patient_ids)
        b1_r_100k = _weighted_or_patient_aggregate([t["betti1_crypt_per_100k_px"] for t in real_topos], real_patient_ids)
        b1_ratio = b1_p_100k / max(b1_r_100k, 1e-6) if b1_r_100k > 1e-6 else (1.0 if b1_p_100k <= 1e-6 else 2.0)
        p_dgm_cat = np.concatenate(pred_dgms, axis=0) if any(len(d) > 0 for d in pred_dgms) else np.zeros((0, 3), dtype=np.float32)
        r_dgm_cat = np.concatenate(real_dgms, axis=0) if any(len(d) > 0 for d in real_dgms) else np.zeros((0, 3), dtype=np.float32)
        topology_parity = {
            "betti1_crypt_count_pred_total": int(sum(t["betti1_crypt_count"] for t in pred_topos)),
            "betti1_crypt_count_real_total": int(sum(t["betti1_crypt_count"] for t in real_topos)),
            "betti1_crypt_per_100k_pred": round(b1_p_100k, 3),
            "betti1_crypt_per_100k_real": round(b1_r_100k, 3),
            "betti1_crypt_density_ratio": round(b1_ratio, 4),
            "betti1_total_persistence_pred": round(float(np.median([t["betti1_total_persistence"] for t in pred_topos])), 4),
            "betti1_total_persistence_real": round(float(np.median([t["betti1_total_persistence"] for t in real_topos])), 4),
            "betti1_glass_artifact_mean_pred": round(float(np.mean([t["betti1_glass_artifact_count"] for t in pred_topos])), 4),
            "betti1_glass_artifact_mean_real": round(float(np.mean([t["betti1_glass_artifact_count"] for t in real_topos])), 4),
            "betti1_wasserstein1d": round(compute_persistence_wasserstein1d(p_dgm_cat, r_dgm_cat), 5),
        }

    # Aggregate HC-04 Extravasated RBC Eosin Fidelity
    active_rbcs = [r for r in pred_rbcs if r["has_rbc_regions"]]
    if active_rbcs:
        rbc_w = np.asarray([float(r["rbc_px"]) for r in active_rbcs], dtype=np.float64)
        rbc_w_sum = max(float(rbc_w.sum()), 1.0)
        rbc_px_total = int(rbc_w_sum)
        rbc_source = str(active_rbcs[0]["rbc_source"])
        rbc_dom = float(np.dot([float(r["rbc_eosin_dominance"]) for r in active_rbcs], rbc_w) / rbc_w_sum)
        rbc_fp = float(np.dot([float(r["false_purple_rbc_frac"]) for r in active_rbcs], rbc_w) / rbc_w_sum)
        rbc_area_frac = float(rbc_px_total) / float(max(pred_total_pixels, 1))
        # Minimum sample-size guard for heuristic Q-band / H&E proxy RBC detectors (Wave-5.4 / #730.2d):
        # Prevents tiny stray detections (<0.05% area on multi-tile cohorts, e.g., 500 px / 107.9M px)
        # from falsely vetoing clean cohorts while preserving strict fail-closed rejection on genuine
        # extravasated RBC clusters (>= max(1500, 0.05% total px) on cohorts, >= 128 px on <=512^2 tiles,
        # and always active on explicit_mask).
        if rbc_source in ("tho_heme_qband", "he_eosin_rbc_proxy"):
            if pred_total_pixels <= 512 * 512:
                min_rbc_px_req = max(128, int(0.0005 * pred_total_pixels))
            else:
                min_rbc_px_req = max(1500, int(0.0005 * pred_total_pixels))
            rbc_sample_sufficient = bool(rbc_px_total >= min_rbc_px_req)
        else:
            min_rbc_px_req = 1
            rbc_sample_sufficient = True
        rbc_eosin_parity: Dict[str, Any] = {
            "has_rbc_regions": True,
            "rbc_source": rbc_source,
            "rbc_px_total": rbc_px_total,
            "total_eval_pixels": int(pred_total_pixels),
            "rbc_area_frac": round(rbc_area_frac, 6),
            "min_rbc_px_required": int(min_rbc_px_req),
            "rbc_sample_sufficient": rbc_sample_sufficient,
            "rbc_eosin_dominance": round(rbc_dom, 4),
            "false_purple_rbc_frac": round(rbc_fp, 5),
        }
    else:
        rbc_eosin_parity = {
            "has_rbc_regions": False,
            "rbc_source": str(pred_rbcs[0]["rbc_source"]) if pred_rbcs else "none",
            "rbc_px_total": 0,
            "total_eval_pixels": int(pred_total_pixels),
            "rbc_area_frac": 0.0,
            "min_rbc_px_required": 0,
            "rbc_sample_sufficient": False,
            "rbc_eosin_dominance": None,
            "false_purple_rbc_frac": None,
        }

    # Optional Unpaired Manifold Parity (Cross-Patient LOO-kNN PRDC + AuthPct + Debiased UOT)
    unpaired_manifold_parity: Optional[Dict[str, Any]] = None
    if pred_feats is not None and real_feats is not None:
        pf_arr = np.asarray(pred_feats, dtype=np.float64)
        rf_arr = np.asarray(real_feats, dtype=np.float64)
        p_pids_feat = pred_patient_ids if (pred_patient_ids is not None and len(pred_patient_ids) == len(pf_arr)) else None
        r_pids_feat = real_patient_ids if (real_patient_ids is not None and len(real_patient_ids) == len(rf_arr)) else None
        prdc_res = compute_cross_patient_prdc_auth(
            rf_arr,
            pf_arr,
            real_patients=r_pids_feat,
            gen_patients=p_pids_feat,
            k=int(prdc_k),
            train_feats=train_feats,
            train_patients=train_patient_ids,
            real_strata=real_strata,
        )
        # Patient-equalized weights for Debiased Unbalanced Sinkhorn
        wa_u = None
        wb_u = None
        if p_pids_feat is not None:
            uniq_p, inv_p, cnt_p = np.unique(np.asarray(p_pids_feat), return_inverse=True, return_counts=True)
            wa_u = 1.0 / (float(len(uniq_p)) * cnt_p[inv_p].astype(np.float64))
        if r_pids_feat is not None:
            uniq_r, inv_r, cnt_r = np.unique(np.asarray(r_pids_feat), return_inverse=True, return_counts=True)
            wb_u = 1.0 / (float(len(uniq_r)) * cnt_r[inv_r].astype(np.float64))
        uot_val = debiased_unbalanced_sinkhorn(pf_arr, rf_arr, a=wa_u, b=wb_u)
        prdc_res["uot_sinkhorn_divergence"] = round(uot_val, 5)
        unpaired_manifold_parity = prdc_res

    # Optional Real-vs-Real Disjoint-Patient Split Oracle KID calibration (GATE-CAL-01)
    kid_oracle_report: Optional[Dict[str, Any]] = None
    ext_with_oracle: Dict[str, Any] = dict(external_metrics) if external_metrics else {}
    if real_feats is not None:
        rf_for_oracle = np.asarray(real_feats, dtype=np.float64)
        r_pids_oracle = (
            real_feat_patient_ids
            if (real_feat_patient_ids is not None and len(real_feat_patient_ids) == len(rf_for_oracle))
            else (
                real_patient_ids
                if (real_patient_ids is not None and len(real_patient_ids) == len(rf_for_oracle))
                else None
            )
        )
        if r_pids_oracle is not None:
            kid_oracle_report = compute_disjoint_patient_oracle_kid(rf_for_oracle, r_pids_oracle, seed=seed)
            if (
                kid_oracle_report.get("applicable")
                and kid_oracle_report.get("oracle_kid_median") is not None
                and "kid_oracle_disjoint_median" not in ext_with_oracle
            ):
                ext_with_oracle["kid_oracle_disjoint_median"] = float(kid_oracle_report["oracle_kid_median"])

    gate = evaluate_clinical_gate(
        profile=prof.name,
        nuclear_parity=nuclear_parity,
        goblet_glandular_parity=goblet_glandular_parity,
        stain_safety=stain_safety,
        paired_spatial=paired_spatial,
        topology_parity=topology_parity,
        rbc_eosin_parity=rbc_eosin_parity,
        unpaired_manifold_parity=unpaired_manifold_parity,
        external_metrics=ext_with_oracle,
        eval_split=eval_split,
        sr_capture_mode=sr_capture_mode,
        paired_domains=paired_domains,
    )

    return {
        "schema_version": "he_cut_downstream_parity_v1",
        "profile": prof.name,
        "optical_mag": mag_key,
        "mode": mode_norm,
        "paired_domains": gate.get("paired_domains"),
        "eval_split": str(eval_split).strip().lower(),
        "sr_capture_mode": gate.get("sr_capture_mode"),
        "n_pred": len(pred_nucs),
        "n_real": len(real_nucs),
        "verdict": gate["verdict"],
        "passed_checks": gate["passed_checks"],
        "total_checks": gate["total_checks"],
        "checks": gate["checks"],
        "failed_checks": gate["failed_checks"],
        "recommendations": gate["recommendations"],
        "kid_calibration": gate.get("kid_calibration"),
        "kid_oracle_disjoint": kid_oracle_report,
        "nuclear_parity": nuclear_parity,
        "goblet_glandular_parity": goblet_glandular_parity,
        "stain_safety": stain_safety,
        "topology_parity": topology_parity,
        "rbc_eosin_parity": rbc_eosin_parity,
        "unpaired_manifold_parity": unpaired_manifold_parity,
        "paired_spatial": paired_spatial,
        "patient_tost": patient_tost,
        "external_metrics": ext_with_oracle,
    }


def evaluate_clinical_gate(
    *,
    profile: str,
    nuclear_parity: Mapping[str, Any],
    goblet_glandular_parity: Mapping[str, Any],
    stain_safety: Mapping[str, Any],
    paired_spatial: Optional[Mapping[str, Any]] = None,
    topology_parity: Optional[Mapping[str, Any]] = None,
    rbc_eosin_parity: Optional[Mapping[str, Any]] = None,
    unpaired_manifold_parity: Optional[Mapping[str, Any]] = None,
    external_metrics: Optional[Mapping[str, Any]] = None,
    eval_split: str = "val",
    sr_capture_mode: str = "auto",
    paired_domains: Optional[bool] = None,
) -> Dict[str, Any]:
    """Evaluate strict clinical acceptance criteria -> ``PASS_CLINICAL_STUDIO`` or ``NEEDS_WAVE5_REFINEMENT``."""
    prof = resolve_profile(profile)
    ext = dict(external_metrics) if external_metrics else {}
    checks: List[Dict[str, Any]] = []
    recs: List[str] = []

    def _add_le(name: str, val: float, limit: float, rec: str) -> None:
        ok = math.isfinite(val) and (val <= limit)
        checks.append({"metric": name, "value": round(val, 5), "target": f"<= {limit}", "passed": ok})
        if not ok:
            recs.append(rec)

    def _add_ge(name: str, val: float, limit: float, rec: str) -> None:
        ok = math.isfinite(val) and (val >= limit)
        checks.append({"metric": name, "value": round(val, 5), "target": f">= {limit}", "passed": ok})
        if not ok:
            recs.append(rec)

    def _add_range(name: str, val: float, bounds: Tuple[float, float], rec: str) -> None:
        lo, hi = bounds
        ok = math.isfinite(val) and (lo <= val <= hi)
        checks.append({"metric": name, "value": round(val, 5), "target": f"[{lo}, {hi}]", "passed": ok})
        if not ok:
            recs.append(rec)

    # 1. Beer-Lambert Nuclear Morphometry Parity Checks
    _add_le(
        "nuclear_density_rel_err",
        float(nuclear_parity["nuclear_density_rel_err"]),
        prof.max_nuclear_density_rel_err,
        "Balance Hematoxylin nuclear detection via TissueStratifiedPatchSWDLoss + BeerLambertChromatinContrastLoss (H_dom lock).",
    )
    _add_le(
        "nuclear_area_ks_stat",
        float(nuclear_parity["nuclear_area_ks_stat"]),
        prof.max_nuclear_area_ks_stat,
        "Tighten nuclear size distribution (reduce over-fusing / nuclear shrinkage) with R3GAN-Proj + Kaiko native 1:1 crop jitter.",
    )
    _add_range(
        "chromatin_rim_contrast_ratio",
        float(nuclear_parity["chromatin_rim_contrast_ratio"]),
        prof.chromatin_rim_contrast_range,
        "Restore crisp chromatin rim contrast via BeerLambertChromatinContrastLoss + HaarWaveletHFDiscriminator without oversharpening.",
    )
    _add_le(
        "he_ratio_rel_err",
        float(nuclear_parity["he_ratio_rel_err"]),
        prof.max_he_ratio_rel_err,
        "Re-anchor H/E optical density balance to empirical Macenko vectors (avoid purple flooding or eosin washout).",
    )

    # 2. Goblet-Cell & Glandular Mucin Clearing Index Checks
    if bool(goblet_glandular_parity.get("has_real_vacuoles", False)):
        _add_ge(
            "mucin_vacuole_clearing_score",
            float(goblet_glandular_parity["mucin_vacuole_clearing_score"]),
            prof.min_mucin_vacuole_clearing_score,
            "Increase goblet-cell mucin clearing (clean low-OD vacuole interiors) using Tissue-SWD + Bounded-OD passive head.",
        )
        _add_range(
            "mucin_vacuole_clearing_ratio",
            float(goblet_glandular_parity["mucin_vacuole_clearing_ratio"]),
            prof.mucin_vacuole_clearing_ratio_range,
            "Match real lab mucin vacuole clearing ratio so goblet rosettes appear crisp, clean, and optically clear.",
        )
    _add_range(
        "glandular_boundary_gradient_ratio",
        float(goblet_glandular_parity["glandular_boundary_gradient_ratio"]),
        prof.glandular_boundary_gradient_ratio_range,
        "Sharpen glandular basement membrane & crypt wall boundaries via Stratified Focus-Quantile Gating + Haar-Wavelet HF D.",
    )

    # 3. Optical Sharpness, Artifact & Glass Fidelity Checks
    _add_le(
        "cobalt_artifact_frac_pred",
        float(stain_safety["cobalt_artifact_frac_pred"]),
        prof.max_cobalt_artifact_frac,
        "Eliminate cobalt-blue off-cone artifacts (FAIL-06) using R3GAN-Proj R1/R2 + passive Bounded-OD-Head / Guard v2.",
    )
    _add_le(
        "tissue_fold_saturation_excess",
        float(stain_safety["tissue_fold_saturation_excess"]),
        prof.max_tissue_fold_sat_excess,
        "Prevent purple-black muddying on dense tissue folds with OD upper-tail regularization & R3GAN-Proj.",
    )
    lap_val = float(ext.get("tissue_lap_var_ratio", stain_safety["tissue_lap_var_ratio"]))
    _add_range(
        "tissue_lap_var_ratio",
        lap_val,
        prof.tissue_lap_var_ratio_range,
        "Align 1:1 native tissue Laplacian variance to real H&E via Stratified Focus-Quantile Gating + Wavelet HF D.",
    )
    gl_err = ext.get("glass_luma_err", stain_safety.get("glass_luma_err"))
    if gl_err is not None:
        _add_le(
            "glass_luma_err",
            float(gl_err),
            prof.max_glass_luma_err,
            "Preserve native un-white-balanced gray slide glass luminance (LAW-02) via eroded glass regularization & Guard v2.",
        )

    # 4. Betti-1 Topology, HC-04 RBC Eosin Fidelity & Cross-Patient PRDC/UOT Checks
    if topology_parity is not None and "betti1_glass_artifact_mean_pred" in topology_parity:
        _add_le(
            "betti1_glass_artifact_mean_pred",
            float(topology_parity["betti1_glass_artifact_mean_pred"]),
            prof.max_betti1_glass_artifact_per_img,
            "Eliminate false purple dust/halo rings on open slide glass (Betti-1_glass == 0) via Guard v2.1 + R3GAN-Proj.",
        )

    if rbc_eosin_parity is not None and bool(rbc_eosin_parity.get("has_rbc_regions", False)):
        rbc_sufficient = bool(rbc_eosin_parity.get("rbc_sample_sufficient", True))
        if rbc_sufficient and rbc_eosin_parity.get("false_purple_rbc_frac") is not None:
            _add_le(
                "false_purple_rbc_frac",
                float(rbc_eosin_parity["false_purple_rbc_frac"]),
                prof.max_false_purple_rbc_frac,
                "Enforce HC-04 Grade-1 Eosin staining on extravasated RBCs (prevent purple Hematoxylin mis-staining via GICytologyStrayLightLoss).",
            )
        if (
            rbc_sufficient
            and rbc_eosin_parity.get("rbc_source") in ("tho_heme_qband", "explicit_mask")
            and rbc_eosin_parity.get("rbc_eosin_dominance") is not None
        ):
            _add_ge(
                "rbc_eosin_dominance",
                float(rbc_eosin_parity["rbc_eosin_dominance"]),
                prof.min_rbc_eosin_dominance,
                "Preserve pure bright-red Eosin RBC dominance (C_E/(C_H+0.05) >= 3.5) with pure-Eosin tail regularization.",
            )

    man = dict(unpaired_manifold_parity) if unpaired_manifold_parity else {}
    for mk in ("cp_precision", "cp_coverage", "cp_density", "auth_pct", "uot_sinkhorn_divergence"):
        if mk not in man and mk in ext:
            man[mk] = ext[mk]
    if "cp_precision" in man:
        _add_ge(
            "cp_precision",
            float(man["cp_precision"]),
            prof.min_cp_precision,
            "Suppress out-of-manifold hallucinations & dry Mie grit (raise CP-Precision via R3GAN-Proj + Tissue-SWD).",
        )
    if "cp_coverage" in man:
        _add_ge(
            "cp_coverage",
            float(man["cp_coverage"]),
            prof.min_cp_coverage,
            "Eliminate biological/patient mode-collapse (raise CP-Coverage via full-cohort frequency-decoupled SWD & CurriculumSampler).",
        )
    if "cp_density" in man:
        _add_range(
            "cp_density",
            float(man["cp_density"]),
            prof.cp_density_range,
            "Balance manifold density (avoid narrow mode concentration or outlier scatter) using R3GAN-Proj + Patient-Balanced Curriculum.",
        )
    if "auth_pct" in man:
        _add_ge(
            "auth_pct",
            float(man["auth_pct"]),
            prof.min_auth_pct,
            "Mitigate train-set memorization risk (raise Authenticity via R1/R2 reversed-cosine gamma ramp & TTUR).",
        )
    if "uot_sinkhorn_divergence" in man:
        _add_le(
            "uot_sinkhorn_divergence",
            float(man["uot_sinkhorn_divergence"]),
            prof.max_uot_sinkhorn,
            "Align morphological phenotype distribution under serial-section imbalance (lower Debiased UOT via TissueStratifiedPatchSWD).",
        )
    if bool(man.get("minority_mode_collapse_warning", False)):
        checks.append(
            {
                "metric": "minority_stratum_coverage",
                "value": round(float(man.get("min_stratum_coverage", 0.0)), 5),
                "target": "no minority collapse",
                "passed": False,
            }
        )
        recs.append(
            "Recover collapsed rare GI histology strata (e.g. muscularis/goblet/inflammatory) via CurriculumSampler IPF raking."
        )

    # 5. Optional Paired Spatial & External Tournament / SR-FRC / Edge Checks
    sr_mode_req = str(sr_capture_mode or "auto").strip().lower()
    if sr_mode_req not in ("auto", "same_capture", "cross_capture"):
        raise ValueError(
            f"sr_capture_mode must be 'auto', 'same_capture', or 'cross_capture', got {sr_capture_mode!r}"
        )
    if prof.name == "SR_25X":
        if sr_mode_req != "auto":
            eff_sr_mode: Optional[str] = sr_mode_req
        else:
            ext_sr_mode = str(ext.get("sr_capture_mode", "")).strip().lower()
            has_cross_signals = any(
                k in ext
                for k in (
                    "reproj_4x_cross_capture_l1",
                    "reproj_4x_vs_arm_c_l1",
                    "nuclear_density_corr_32",
                    "white_area_dice_tol2",
                    "delta_frc_sr_band_auc",
                    "frc_hf_power_excess",
                )
            )
            if ext_sr_mode in ("same_capture", "cross_capture"):
                eff_sr_mode = ext_sr_mode
            else:
                eff_sr_mode = "cross_capture" if has_cross_signals else "same_capture"
    else:
        eff_sr_mode = None

    eff_paired_domains: Optional[bool] = paired_domains
    if eff_paired_domains is None and "paired_domains" in ext and ext["paired_domains"] is not None:
        eff_paired_domains = bool(ext["paired_domains"])
    # Cross-GAN Abbe diffraction regime: comparing two independent neural models (m_sr vs m_10x)
    # across the 4X NA=0.10 cutoff where HF chromatin phase (>0.16 cyc/px) is statistically
    # uncorrelated even at 0.00 px geometric registration (paired_domains=False).
    is_cross_gan_sr = (prof.name == "SR_25X") and (eff_paired_domains is False)

    # Paired nuclear Dice (strictly enforced on LIVE_VIEW_STUDENT and pixel-paired same_capture SR_25X;
    # advisory on cross-capture or independent cross-GAN 4X->10X SR where Abbe NA=0.10 / DOF apply).
    if paired_spatial is not None and prof.min_paired_nuclear_dice_tol2 is not None:
        if prof.name != "SR_25X" or (eff_sr_mode == "same_capture" and not is_cross_gan_sr):
            _add_ge(
                "paired_nuclear_dice_tol2",
                float(paired_spatial["paired_nuclear_dice_tol2"]),
                prof.min_paired_nuclear_dice_tol2,
                "Tighten paired nuclear correspondence (CoBi-Patch-L1 + HF Laplacian/OD-grad distillation) to prevent hallucinated or washed-out nuclei.",
            )

    # Self-calibrating Disjoint-Patient Oracle KID gate (NX9 GATE-CAL-01)
    eff_split = str(ext.get("eval_split", eval_split) or "val").strip().lower()
    oracle_med_raw = ext.get("kid_oracle_disjoint_median")
    oracle_med = float(oracle_med_raw) if oracle_med_raw is not None else None
    kid_cal = resolve_effective_kid_threshold(prof, eval_split=eff_split, oracle_kid_median=oracle_med)
    if "kid_phikon_v2" in ext and kid_cal["threshold"] is not None:
        kid_lim = float(kid_cal["threshold"])
        _add_le(
            "kid_phikon_v2",
            float(ext["kid_phikon_v2"]),
            kid_lim,
            f"Run Wave-5 R3GAN-Proj + WiSE-FT refinement to push KID_PhikonV2 <= {kid_lim:.4f} ({kid_cal['source']}).",
        )

    # Cross-FRC HF hallucination & passband checks (NX9 GATE-CAL-02 & BUG-SR-FRC-01 1.0-offset fix)
    # Note: sr_eval_metrics.py defines frc_hf_halluc_excess = incoh_power / hf_denom (1.0-centered
    # power ratio) alongside 0.0-centered frc_hf_power_excess = max(0, ratio - 1.0). Therefore,
    # whenever cross-capture, paired_domains=False (independent cross-GAN), or frc_hf_power_excess
    # is present, enforce the 1.0-offset-aligned ceiling (1.35 == 1.0 + 0.35), while preserving the
    # strict 0.35 oracle ceiling for legacy same-network pixel-paired inputs without power_excess.
    if "frc_hf_halluc_excess" in ext and prof.max_frc_hf_halluc_excess is not None:
        if (
            prof.name == "SR_25X"
            and eff_sr_mode == "same_capture"
            and not is_cross_gan_sr
            and "frc_hf_power_excess" not in ext
            and prof.max_frc_hf_halluc_excess_same_capture is not None
        ):
            hf_lim = float(prof.max_frc_hf_halluc_excess_same_capture)
        else:
            hf_lim = float(prof.max_frc_hf_halluc_excess)
        _add_le(
            "frc_hf_halluc_excess",
            float(ext["frc_hf_halluc_excess"]),
            hf_lim,
            f"Clamp SR incoherent high-frequency power ratio <= {hf_lim:.2f} (eliminates RRDB checkerboard/ringing while respecting 4X Nyquist).",
        )
    if "frc_hf_power_excess" in ext and prof.max_frc_hf_power_excess is not None:
        _add_le(
            "frc_hf_power_excess",
            float(ext["frc_hf_power_excess"]),
            float(prof.max_frc_hf_power_excess),
            "Clamp 1.0-offset-corrected SR HF power excess <= 0.35 (blocks checkerboard/Mie-grit amplification without over-smoothing).",
        )
    if "frc_sr_band_auc" in ext and prof.min_frc_sr_band_auc is not None:
        if prof.name != "SR_25X" or (eff_sr_mode == "same_capture" and not is_cross_gan_sr):
            _add_ge(
                "frc_sr_band_auc",
                float(ext["frc_sr_band_auc"]),
                prof.min_frc_sr_band_auc,
                "Boost genuine SR passband recovery (0.16..0.45 cyc/px) with Stage-2 Generative-Guided R3GAN+SWD fine-tuning.",
            )
    if "delta_frc_sr_band_auc" in ext and prof.min_delta_frc_sr_band_auc is not None:
        _add_ge(
            "delta_frc_sr_band_auc",
            float(ext["delta_frc_sr_band_auc"]),
            float(prof.min_delta_frc_sr_band_auc),
            "Ensure 2.5x SR beats bicubic Arm A on Cross-FRC SR band AUC (delta >= +0.003).",
        )

    # Same-capture vs Cross-capture 4X optical re-projection & biological spatial gates (NX9 GATE-CAL-03)
    same_reproj_val = ext.get("reproj_4x_same_capture_l1", ext.get("reproj_4x_l1"))
    if same_reproj_val is not None and prof.max_reproj_4x_l1 is not None:
        _add_le(
            "reproj_4x_l1",
            float(same_reproj_val),
            prof.max_reproj_4x_l1,
            "Enforce same-capture 4X optical PSF downsample re-projection consistency (<= 0.030 vs 4X Champion base).",
        )
    cross_reproj_val = ext.get("reproj_4x_cross_capture_l1", ext.get("reproj_4x_vs_arm_c_l1"))
    if cross_reproj_val is not None and prof.max_reproj_4x_cross_capture_l1 is not None:
        _add_le(
            "reproj_4x_cross_capture_l1",
            float(cross_reproj_val),
            float(prof.max_reproj_4x_cross_capture_l1),
            "Keep cross-capture 4X re-projection against physical Arm C 10X within optical/exposure envelope (<= 0.125).",
        )
    if "squirrel_rsp_4x" in ext and prof.min_squirrel_rsp_4x is not None:
        _add_ge(
            "squirrel_rsp_4x",
            float(ext["squirrel_rsp_4x"]),
            float(prof.min_squirrel_rsp_4x),
            "Preserve same-capture 4X NanoJ-SQUIRREL passband correlation (RSP >= 0.85 vs 4X Champion base).",
        )
    if "nuclear_density_corr_32" in ext and prof.min_nuclear_density_corr_32 is not None:
        _add_ge(
            "nuclear_density_corr_32",
            float(ext["nuclear_density_corr_32"]),
            float(prof.min_nuclear_density_corr_32),
            "Preserve meso-scale 32x32 nuclear spatial correlation across cross-capture 4X->10X SR (r32 >= 0.72).",
        )
    if "white_area_dice_tol2" in ext and prof.min_white_area_dice_tol2 is not None:
        _add_ge(
            "white_area_dice_tol2",
            float(ext["white_area_dice_tol2"]),
            float(prof.min_white_area_dice_tol2),
            "Preserve goblet vacuole & crypt lumen boundaries across 2.5x SR (white_area_dice_tol2 >= 0.68).",
        )

    # Resolution- & Runtime-Pinned Live-View Student Throughput Checks (NX9 GATE-CAL-04)
    has_pinned_fps = False
    if "fps_720p" in ext and prof.min_fps_720p is not None:
        has_pinned_fps = True
        _add_ge(
            "fps_720p",
            float(ext["fps_720p"]),
            float(prof.min_fps_720p),
            "Ensure live-view microscope viewport (720p 1280x720) achieves >= 30 FPS real-time throughput.",
        )
    if "fps_1080p" in ext and (prof.min_fps_1080p_eager is not None or prof.min_fps_1080p_deployed is not None):
        has_pinned_fps = True
        rt = str(ext.get("fps_runtime", "pytorch_eager")).strip().lower()
        is_eager = rt in ("pytorch_eager", "eager", "pytorch", "torch_eager")
        lim_1080 = float(
            prof.min_fps_1080p_eager
            if (is_eager and prof.min_fps_1080p_eager is not None)
            else (prof.min_fps_1080p_deployed or prof.min_fps or 30.0)
        )
        _add_ge(
            "fps_1080p",
            float(ext["fps_1080p"]),
            lim_1080,
            f"Ensure 1080p ({rt}) live-view throughput >= {lim_1080:.1f} FPS.",
        )
    if "tile_384_ms" in ext and prof.max_tile_384_ms is not None:
        has_pinned_fps = True
        _add_le(
            "tile_384_ms",
            float(ext["tile_384_ms"]),
            float(prof.max_tile_384_ms),
            f"Keep 384x384 tile latency <= {prof.max_tile_384_ms:.1f} ms (>= 200 tile-FPS on L4/WebGPU).",
        )
    if "fps" in ext and prof.min_fps is not None and not has_pinned_fps:
        fps_res = str(ext.get("fps_resolution", "")).strip().lower()
        fps_rt = str(ext.get("fps_runtime", "")).strip().lower()
        if fps_res == "1080p" and fps_rt in ("pytorch_eager", "eager", "pytorch", "torch_eager") and prof.min_fps_1080p_eager is not None:
            fps_lim = float(prof.min_fps_1080p_eager)
        elif fps_res == "720p" and prof.min_fps_720p is not None:
            fps_lim = float(prof.min_fps_720p)
        else:
            fps_lim = float(prof.min_fps)
        _add_ge(
            "fps",
            float(ext["fps"]),
            fps_lim,
            f"Ensure deployed fused student achieves >= {fps_lim:.1f} FPS real-time live-view throughput.",
        )

    failed = [c for c in checks if not c["passed"]]
    passed_cnt = len(checks) - len(failed)
    verdict = VERDICT_PASS if not failed else VERDICT_REFINE

    # Deduplicate recommendations preserving order
    dedup_recs: List[str] = []
    for r in recs:
        if r not in dedup_recs:
            dedup_recs.append(r)

    return {
        "profile": prof.name,
        "sr_capture_mode": eff_sr_mode,
        "paired_domains": eff_paired_domains,
        "kid_calibration": kid_cal,
        "verdict": verdict,
        "passed_checks": passed_cnt,
        "total_checks": len(checks),
        "checks": checks,
        "failed_checks": failed,
        "recommendations": dedup_recs,
    }


def evaluate_clinical_studio_readiness(
    track_reports: Mapping[str, Mapping[str, Any]],
    required_tracks: Sequence[str] = ("10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"),
) -> Dict[str, Any]:
    """Aggregate multi-track gate: unlocks Clinical Studio ONLY when ALL required tracks PASS."""
    norm_reports = {resolve_profile(k).name: dict(v) for k, v in track_reports.items()}
    req = [resolve_profile(t).name for t in required_tracks]
    per_track: Dict[str, Dict[str, Any]] = {}
    blocking: List[str] = []

    for track in req:
        rep = norm_reports.get(track)
        if rep is None:
            per_track[track] = {"status": "MISSING", "verdict": VERDICT_REFINE, "failed_metrics": ["missing_report"]}
            blocking.append(f"{track}: missing evaluation report")
            continue
        v = str(rep.get("verdict", VERDICT_REFINE))
        fails = [c["metric"] for c in rep.get("failed_checks", [])]
        per_track[track] = {
            "status": "PASS" if v == VERDICT_PASS else "FAIL",
            "verdict": v,
            "passed_checks": rep.get("passed_checks", 0),
            "total_checks": rep.get("total_checks", 0),
            "failed_metrics": fails,
        }
        if v != VERDICT_PASS:
            blocking.append(f"{track}: failed {', '.join(fails) if fails else 'gate'}")

    overall = VERDICT_PASS if not blocking else VERDICT_REFINE
    return {
        "schema_version": "he_cut_clinical_studio_readiness_v1",
        "verdict": overall,
        "required_tracks": req,
        "tracks_passed": sum(1 for t in req if per_track[t]["verdict"] == VERDICT_PASS),
        "tracks_total": len(req),
        "per_track": per_track,
        "blocking_reasons": blocking,
    }


# =============================================================================
# 6. Streaming I/O, Tournament JSON Integration, Markdown Report & CLI
# =============================================================================
def _list_image_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No valid image files found under: {directory}")
    return files


def _load_image_stream(
    dir_path: Optional[Path] = None,
    npy_path: Optional[Path] = None,
    max_images: int = 0,
    seed: int = 2026,
) -> Tuple[Iterable[np.ndarray], Optional[List[str]]]:
    """Memory-safe streaming image iterator supporting directories or ``.npy`` memmap banks."""
    if (dir_path is None) == (npy_path is None):
        raise ValueError("Specify exactly one of dir_path or npy_path")

    if npy_path is not None:
        arr = np.load(str(npy_path), mmap_mode="r")
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected (N, H, W, 3) .npy bank, got shape {arr.shape}")
        n_total = int(arr.shape[0])
        indices = np.arange(n_total, dtype=np.int64)
        if max_images > 0 and n_total > max_images:
            rng = np.random.default_rng(int(seed))
            indices = np.sort(rng.choice(n_total, size=int(max_images), replace=False))

        # Optional anonymous patient_id sidecar if present
        pat_ids: Optional[List[str]] = None
        for cand_name in (f"{npy_path.stem}_patients.json", "patients.json"):
            cand = npy_path.parent / cand_name
            if cand.is_file():
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, list) and len(raw) == n_total:
                    pat_ids = [infer_anonymous_patient_id(str(raw[int(i)])) for i in indices]
                    break

        def _gen_npy() -> Iterable[np.ndarray]:
            for idx in indices:
                yield np.array(arr[int(idx)], copy=True)

        return _gen_npy(), pat_ids

    assert dir_path is not None
    files = _list_image_files(dir_path)
    if max_images > 0 and len(files) > max_images:
        rng = np.random.default_rng(int(seed))
        pick = np.sort(rng.choice(len(files), size=int(max_images), replace=False))
        files = [files[int(i)] for i in pick]
    pat_ids = [infer_anonymous_patient_id(p.name) for p in files]

    def _gen_dir() -> Iterable[np.ndarray]:
        for p in files:
            with Image.open(p) as im:
                yield np.asarray(im.convert("RGB"), dtype=np.uint8)

    return _gen_dir(), pat_ids


def load_external_metrics_from_json(
    tournament_json: Optional[Path] = None,
    run_id: Optional[str] = None,
    sr_eval_json: Optional[Path] = None,
    fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract optional external tournament / SR-FRC / throughput metrics safely."""
    out: Dict[str, Any] = {}
    if tournament_json is not None and tournament_json.is_file():
        data = json.loads(tournament_json.read_text(encoding="utf-8"))
        rankings = data.get("rankings", [])
        chosen = None
        if run_id:
            for r in rankings:
                if str(r.get("run_id", "")) == str(run_id):
                    chosen = r
                    break
        elif rankings:
            chosen = rankings[0]
        if chosen is not None:
            if "primary_kid" in chosen:
                out["kid_phikon_v2"] = float(chosen["primary_kid"])
            elif isinstance(chosen.get("kid_phikon_v2"), Mapping):
                out["kid_phikon_v2"] = float(chosen["kid_phikon_v2"]["kid"])
            if "tissue_lap_var_ratio" in chosen:
                out["tissue_lap_var_ratio"] = float(chosen["tissue_lap_var_ratio"])
            if "glass_luma_err" in chosen:
                out["glass_luma_err"] = float(chosen["glass_luma_err"])

    if sr_eval_json is not None and sr_eval_json.is_file():
        sdata = json.loads(sr_eval_json.read_text(encoding="utf-8"))
        arm_b = sdata.get("arm_b", sdata)
        frc = arm_b.get("frc_vs_c", sdata)
        morph = arm_b.get("morph_vs_c", sdata)
        opt = arm_b.get("optics", sdata)
        gain = sdata.get("sr_gain_b_minus_a", {})
        if "sr_capture_mode" in sdata:
            out["sr_capture_mode"] = str(sdata["sr_capture_mode"])
        elif "arm_b" in sdata or "reproj_4x_vs_arm_c_l1" in opt or "reproj_4x_cross_capture_l1" in opt:
            out["sr_capture_mode"] = "cross_capture"
        if "frc_hf_halluc_excess" in frc:
            out["frc_hf_halluc_excess"] = float(frc["frc_hf_halluc_excess"])
        if "frc_hf_power_excess" in frc:
            out["frc_hf_power_excess"] = float(frc["frc_hf_power_excess"])
        if "frc_sr_band_auc" in frc:
            out["frc_sr_band_auc"] = float(frc["frc_sr_band_auc"])
        if "delta_frc_sr_band_auc" in gain:
            out["delta_frc_sr_band_auc"] = float(gain["delta_frc_sr_band_auc"])
        if "nuclear_density_corr_32" in morph:
            out["nuclear_density_corr_32"] = float(morph["nuclear_density_corr_32"])
        if "white_area_dice_tol2" in morph:
            out["white_area_dice_tol2"] = float(morph["white_area_dice_tol2"])
        # GATE-CAL-03: NEVER alias cross-capture Arm-C L1 (~0.11) onto same-capture reproj_4x_l1 (<= 0.030)!
        if "reproj_4x_same_capture_l1" in opt:
            out["reproj_4x_l1"] = float(opt["reproj_4x_same_capture_l1"])
        elif "reproj_4x_vs_4x_champ_l1" in opt:
            out["reproj_4x_l1"] = float(opt["reproj_4x_vs_4x_champ_l1"])
        elif "reproj_4x_l1" in opt:
            out["reproj_4x_l1"] = float(opt["reproj_4x_l1"])
        if "reproj_4x_cross_capture_l1" in opt:
            out["reproj_4x_cross_capture_l1"] = float(opt["reproj_4x_cross_capture_l1"])
        elif "reproj_4x_vs_arm_c_l1" in opt:
            out["reproj_4x_cross_capture_l1"] = float(opt["reproj_4x_vs_arm_c_l1"])
        if "squirrel_rsp_4x" in opt:
            out["squirrel_rsp_4x"] = float(opt["squirrel_rsp_4x"])

    if fps is not None and fps > 0.0:
        out["fps"] = float(fps)
    return out


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a concise clinical gate scorecard in GitHub-flavored Markdown."""
    lines = [
        f"# Clinical Diagnostic & Morphometry Parity Gate (`{report['profile']}`)",
        "",
        f"- **Verdict**: **`{report['verdict']}`** (`{report['passed_checks']}/{report['total_checks']}` checks passed)",
        f"- **Mode**: `{report['mode']}` | **Optical Mag**: `{report['optical_mag']}` | **Samples**: `pred={report['n_pred']}`, `real={report['n_real']}`",
        "",
        "## Gate Scorecard",
        "",
        "| Metric | Measured | Clinical Target | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for chk in report.get("checks", []):
        status = "PASS" if chk["passed"] else "FAIL"
        lines.append(f"| `{chk['metric']}` | `{chk['value']}` | `{chk['target']}` | **{status}** |")

    np_m = report.get("nuclear_parity", {})
    gb_m = report.get("goblet_glandular_parity", {})
    lines.extend(
        [
            "",
            "## Key Histopathology Readouts",
            f"- **Nuclear Density (per 100k px)**: `pred={np_m.get('nuclear_density_pred_per_100k_px')}` vs `real={np_m.get('nuclear_density_real_per_100k_px')}` (`rel_err={np_m.get('nuclear_density_rel_err')}`)",
            f"- **Nuclear Area Median (px^2)**: `pred={np_m.get('nuclear_area_median_pred_px')}` vs `real={np_m.get('nuclear_area_median_real_px')}` (`KS={np_m.get('nuclear_area_ks_stat')}`, `W1_norm={np_m.get('nuclear_area_w1_norm')}`)",
            f"- **Chromatin Rim Contrast Ratio**: `{np_m.get('chromatin_rim_contrast_ratio')}` | **H/E Ratio**: `pred={np_m.get('he_ratio_pred')}` vs `real={np_m.get('he_ratio_real')}`",
            f"- **Goblet Mucin Vacuole Clearing Score**: `pred={gb_m.get('mucin_vacuole_clearing_score')}` vs `real={gb_m.get('mucin_vacuole_clearing_score_real')}` (`ratio={gb_m.get('mucin_vacuole_clearing_ratio')}`)",
            f"- **Glandular Boundary Gradient Ratio**: `{gb_m.get('glandular_boundary_gradient_ratio')}`",
        ]
    )
    tp_m = report.get("topology_parity")
    if tp_m:
        lines.append(
            f"- **Planar Betti-1 Crypt Topology**: `crypt/100k pred={tp_m.get('betti1_crypt_per_100k_pred')}` vs `real={tp_m.get('betti1_crypt_per_100k_real')}` | `glass_rings_pred={tp_m.get('betti1_glass_artifact_mean_pred')}` | `W1_topo={tp_m.get('betti1_wasserstein1d')}`"
        )
    rbc_m = report.get("rbc_eosin_parity")
    if rbc_m and rbc_m.get("has_rbc_regions"):
        lines.append(
            f"- **HC-04 Extravasated RBC Eosin Fidelity (`{rbc_m.get('rbc_source')}`)**: `eosin_dom={rbc_m.get('rbc_eosin_dominance')}` | `false_purple_rbc_frac={rbc_m.get('false_purple_rbc_frac')}`"
        )
    um_m = report.get("unpaired_manifold_parity")
    if um_m:
        lines.append(
            f"- **Cross-Patient PRDC & Debiased UOT**: `Precision={um_m.get('cp_precision')}`, `Recall={um_m.get('cp_recall')}`, `Density={um_m.get('cp_density')}`, `Coverage={um_m.get('cp_coverage')}`, `UOT={um_m.get('uot_sinkhorn_divergence')}` (`{um_m.get('mode_diagnosis')}`)"
        )
    recs = report.get("recommendations", [])
    if recs:
        lines.extend(["", "## Required Wave-5 Refinements"])
        for r in recs:
            lines.append(f"- {r}")
    return "\n".join(lines) + "\n"


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Clinical Diagnostic & Downstream Morphometry Parity Gate (IDEA-DT-01/02)"
    )
    ap.add_argument("--profile", default="10X", help="Gate profile: 10X, 4X, SR_25X, LIVE_VIEW_STUDENT")
    ap.add_argument("--mode", choices=["auto", "paired", "unpaired"], default="auto")
    ap.add_argument("--pred-dir", default="", help="Directory of Virtual H&E images")
    ap.add_argument("--real-dir", default="", help="Directory of Real Lab H&E images")
    ap.add_argument("--pred-npy", default="", help="Memmap .npy bank (N, H, W, 3) of Virtual H&E")
    ap.add_argument("--real-npy", default="", help="Memmap .npy bank (N, H, W, 3) of Real Lab H&E")
    ap.add_argument("--pred-tho-dir", default="", help="Optional paired raw THÔ directory for HC-04 RBC heme Q-band gate")
    ap.add_argument("--pred-tho-npy", default="", help="Optional paired raw THÔ .npy bank for HC-04 RBC gate")
    ap.add_argument("--pred-feats", default="", help="Optional .npy (N, D) Virtual H&E PFM embeddings for CP-PRDC/UOT")
    ap.add_argument("--real-feats", default="", help="Optional .npy (N, D) Real H&E PFM embeddings for CP-PRDC/UOT")
    ap.add_argument("--train-feats", default="", help="Optional .npy (N, D) Train Real H&E embeddings for AuthPct")
    ap.add_argument("--prdc-k", type=int, default=5, help="Neighborhood size k for Cross-Patient PRDC")
    ap.add_argument("--no-topology", action="store_true", help="Disable 2D planar Betti-1 topology computation")
    ap.add_argument("--max-images", type=int, default=0, help="Deterministic image cap (0 = all)")
    ap.add_argument("--shift-tol-px", type=int, default=2, help="Spatial shift tolerance for paired Dice")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tournament-json", default="", help="Optional tournament.py leaderboard.json")
    ap.add_argument("--run-id", default="", help="Optional run_id selector inside tournament JSON")
    ap.add_argument("--sr-eval-json", default="", help="Optional sr_eval_metrics JSON for SR_25X")
    ap.add_argument("--fps", type=float, default=0.0, help="Optional deployed FPS for LIVE_VIEW_STUDENT")
    ap.add_argument("--eval-split", choices=["val", "test"], default="val", help="Cohort split for KID calibration")
    ap.add_argument(
        "--sr-capture-mode",
        choices=["auto", "same_capture", "cross_capture"],
        default="auto",
        help="SR_25X capture alignment regime (auto, same_capture 0-warp, or cross_capture 4X->10X)",
    )
    ap.add_argument("--suite-manifest", default="", help="Optional JSON mapping track -> gate report JSON for global readiness")
    ap.add_argument("--out-json", default="", help="Write full JSON report to this path")
    ap.add_argument("--out-md", default="", help="Write Markdown scorecard to this path")
    ap.add_argument("--strict-exit", action="store_true", help="Exit with code 2 when verdict != PASS_CLINICAL_STUDIO")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)

    if args.suite_manifest:
        manifest_path = Path(args.suite_manifest)
        mapping = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded: Dict[str, Dict[str, Any]] = {}
        for track, rep_ref in mapping.items():
            if isinstance(rep_ref, Mapping):
                loaded[track] = dict(rep_ref)
            else:
                p = Path(str(rep_ref))
                if not p.is_absolute():
                    p = manifest_path.parent / p
                loaded[track] = json.loads(p.read_text(encoding="utf-8"))
        result = evaluate_clinical_studio_readiness(loaded)
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        if args.strict_exit and result["verdict"] != VERDICT_PASS:
            return 2
        return 0

    pred_dir = Path(args.pred_dir) if args.pred_dir else None
    real_dir = Path(args.real_dir) if args.real_dir else None
    pred_npy = Path(args.pred_npy) if args.pred_npy else None
    real_npy = Path(args.real_npy) if args.real_npy else None

    pred_stream, pred_pids = _load_image_stream(pred_dir, pred_npy, max_images=args.max_images, seed=args.seed)
    real_stream, real_pids = _load_image_stream(real_dir, real_npy, max_images=args.max_images, seed=args.seed)

    pred_tho_stream = None
    if args.pred_tho_dir or args.pred_tho_npy:
        pred_tho_stream, _ = _load_image_stream(
            Path(args.pred_tho_dir) if args.pred_tho_dir else None,
            Path(args.pred_tho_npy) if args.pred_tho_npy else None,
            max_images=args.max_images,
            seed=args.seed,
        )

    pred_feats_arr = np.load(args.pred_feats) if args.pred_feats else None
    real_feats_arr = np.load(args.real_feats) if args.real_feats else None
    train_feats_arr = np.load(args.train_feats) if args.train_feats else None

    prof = resolve_profile(args.profile)
    eff_mode = args.mode
    if eff_mode == "auto":
        eff_mode = "paired" if prof.name in ("SR_25X", "LIVE_VIEW_STUDENT") else "unpaired"

    ext = load_external_metrics_from_json(
        tournament_json=Path(args.tournament_json) if args.tournament_json else None,
        run_id=args.run_id or None,
        sr_eval_json=Path(args.sr_eval_json) if args.sr_eval_json else None,
        fps=args.fps if args.fps > 0.0 else None,
    )

    report = evaluate_downstream_parity(
        pred_stream,
        real_stream,
        profile=prof.name,
        mode=eff_mode,
        pred_patient_ids=pred_pids,
        real_patient_ids=real_pids,
        pred_tho_images=pred_tho_stream,
        pred_feats=pred_feats_arr,
        real_feats=real_feats_arr,
        train_feats=train_feats_arr,
        prdc_k=args.prdc_k,
        compute_topology=not bool(args.no_topology),
        external_metrics=ext,
        shift_tol_px=args.shift_tol_px,
        seed=args.seed,
        eval_split=args.eval_split,
        sr_capture_mode=args.sr_capture_mode,
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        md_p = Path(args.out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(format_markdown_report(report), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if args.strict_exit and report["verdict"] != VERDICT_PASS:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

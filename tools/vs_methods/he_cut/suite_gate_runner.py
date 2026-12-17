"""Unified Master Suite & Clinical Diagnostic Gate Runner for CTU_P Virtual H&E.

Single-command end-to-end clinical readiness orchestrator connecting all four
quantitative verification pillars without duplicating evaluation logic:

1. **Tournament Patient-Clustered KID & Paired Delta** (``tournament.py``):
   - Unbiased inter-patient U-statistic ``KID`` with LOPO Jackknife + patient-cluster
     bootstrap ``t_{C-1}`` 95% CI (``patient_cluster_kid_ci``) per ``OPUS-CRIT-04``.
   - Head-to-head paired bootstrap ``ΔKID`` significance vs baseline champion
     (``paired_kid_delta_ci``) on shared sample indices.
2. **Cross-NA 2.5x SR Spectral & Optical Fidelity** (``sr_eval_metrics.py``):
   - Sub-pixel lowpass alignment + ``Cross-FRC`` (``f_1/7``, ``f_half_bit``,
     ``frc_sr_band_auc``, ``frc_hf_halluc_excess``).
   - ``4X`` PSF optical re-projection L1 + ``NanoJ-SQUIRREL`` RSE/RSP and 1:1
     native ``Tissue_LapVar`` ratio + white-area / nuclear Dice-tol2 parity.
3. **Clinical Downstream Morphometry, PRDC/UOT, Betti-1 & HC-04 RBC Gate**
   (``downstream_parity.py`` + ``unpaired_prdc_topo.py``):
   - Multi-scale Beer-Lambert nuclear morphometry & chromatin rim contrast at 1:1.
   - Goblet-cell mucin clearing index & glandular boundary sharpness.
   - Horvitz-Thompson LOO Cross-Patient PRDC + Authenticity + Debiased UOT Sinkhorn.
   - Planar Cubical ``Betti-1`` crypt ring preservation & false glass-ring veto.
   - ``HC-04`` Extravasated RBC Eosin fidelity via joint Green Q-band + Blue Soret ``THÔ``.
4. **Cross-Magnification Color & Zoom Continuity** (``cross_mag_color.py``):
   - ``CMCC-v3`` Köhler flat-field + 18-D Duysens-Jensen direct Sharma 2005 CIEDE2000
     harmonization across ``4X <-> 2.5x SR <-> 10X`` (``Mean ΔE00 < 0.80``),
     continuous ``ln(z)`` zoom cross-fade stability, and verified WebGL2 ``6 x mat3``
     JSON export (``CLIN-CRIT-07``).

Unlocks ``PASS_CLINICAL_STUDIO`` **ONLY** when ALL required tracks
(``10X``, ``4X``, ``SR_25X``, ``LIVE_VIEW_STUDENT``) and cross-magnification color
continuity pass every clinical gate. Otherwise emits ``NEEDS_WAVE5_REFINEMENT`` with
explicit blocking checks and a prioritized remediation plan.

CLI example::

    python3 -m tools.vs_methods.he_cut.suite_gate_runner \\
        --manifest /path/to/wave51_suite_manifest.json \\
        --out-dir /path/to/clinical_gate_verdict \\
        --strict-exit
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .cross_mag_color import (
    I0_CLINICAL_PORCELAIN_SRGB,
    apply_cmcc_harmonization_streaming,
    blend_continuous_zoom_streaming,
    ciede2000_srgb,
    estimate_kohler_flatfield_grid,
    export_cmcc_webgl2_profile_json,
    fit_cmcc_w_delta,
    pack_w_delta_for_webgl2_mat3_uniforms,
    unpack_webgl2_mat3_uniforms_to_w_delta,
    warp_4x_to_10x_phase_locked,
)
from .downstream_parity import (
    CLINICAL_GATE_PROFILES,
    VALID_IMAGE_EXTS,
    VERDICT_PASS,
    VERDICT_REFINE,
    _load_image_stream,
    evaluate_downstream_parity,
    evaluate_clinical_studio_readiness,
    infer_anonymous_patient_id,
    load_external_metrics_from_json,
    resolve_profile,
)
from .unpaired_prdc_topo import (
    compute_cross_patient_prdc_auth,
    debiased_unbalanced_sinkhorn,
)

SCHEMA_VERSION = "he_cut_master_clinical_gate_verdict_v1"
DEFAULT_REQUIRED_TRACKS: Tuple[str, ...] = ("10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT")


# =============================================================================
# 1. Gate Threshold Configs
# =============================================================================
@dataclass(frozen=True)
class CrossMagGateConfig:
    """Clinical JND thresholds for CMCC-v3 cross-magnification continuity."""

    max_4x_to_10x_mean_de00: float = 0.80
    max_4x_to_10x_glass_de00: float = 0.50
    max_sr_to_10x_mean_de00: float = 0.50
    max_sr_to_10x_p95_de00: float = 1.25
    max_zoom_step_mean_de00: float = 0.80
    max_webgl2_pack_err: float = 1e-5


@dataclass(frozen=True)
class SRGateExtraConfig:
    """Additional SR physics invariants enforced alongside CLINICAL_GATE_PROFILES['SR_25X']."""

    min_squirrel_rsp_4x: float = 0.85
    max_nuclear_frac_abs_err_sr: float = 0.12
    min_white_area_dice_tol2_sr: float = 0.60


@dataclass(frozen=True)
class LiveViewExtraConfig:
    """Edge WebGPU FP16 stability & optional footprint checks for LIVE_VIEW_STUDENT."""

    require_fp16_safe: bool = True
    max_onnx_size_kb: Optional[float] = None


# =============================================================================
# 2. Safe Path Resolution & Memory-Safe Feature/Image Loaders
# =============================================================================
def _resolve_contained_path(
    raw_path: Union[str, Path],
    *,
    base_dir: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
) -> Path:
    """Resolve a manifest path safely, enforcing containment when ``workspace_root`` is set."""
    p = Path(raw_path)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    resolved = p.resolve()
    if workspace_root is not None:
        root_res = Path(workspace_root).resolve()
        try:
            resolved.relative_to(root_res)
        except ValueError as exc:
            raise ValueError(
                f"Path escapes allowed workspace root ({root_res.name}): {p.name}"
            ) from exc
    return resolved


def _load_feature_array(src: Union[np.ndarray, str, Path]) -> np.ndarray:
    """Load a 2D ``(N, D)`` feature matrix safely from ndarray or ``.npy`` (mmap)."""
    if isinstance(src, np.ndarray):
        arr = np.asarray(src, dtype=np.float64)
    else:
        p = Path(src)
        if not p.is_file():
            raise FileNotFoundError(f"Feature array not found: {p}")
        mm = np.load(str(p), mmap_mode="r")
        arr = np.array(mm, dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D feature array (N>=2, D>=2), got shape {arr.shape}")
    return arr


def _load_optional_string_list(
    src: Optional[Union[Sequence[Any], str, Path]],
    *,
    expected_len: Optional[int] = None,
    anonymize_patient: bool = False,
) -> Optional[List[str]]:
    """Load an optional list of strings/patient IDs from sequence, ``.json``, or ``.npy``."""
    if src is None:
        return None
    if isinstance(src, (str, Path)):
        p = Path(src)
        if not p.is_file():
            raise FileNotFoundError(f"Metadata file not found: {p}")
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                # Support sidecar dicts with common list keys
                for key in ("patient_ids", "patients", "strata", "labels", "ids"):
                    if key in raw and isinstance(raw[key], list):
                        raw = raw[key]
                        break
            if not isinstance(raw, list):
                raise ValueError(f"Expected JSON list in {p.name}")
            items = [str(x) for x in raw]
        elif p.suffix.lower() == ".npy":
            items = [str(x) for x in np.load(str(p), allow_pickle=False).tolist()]
        else:
            items = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        items = [str(x) for x in src]

    if anonymize_patient:
        items = [infer_anonymous_patient_id(x) for x in items]
    if expected_len is not None and len(items) != expected_len:
        raise ValueError(f"Metadata length mismatch: got {len(items)}, expected {expected_len}")
    return items


def _load_rgb_image_u8(src: Union[np.ndarray, str, Path]) -> np.ndarray:
    """Load a single RGB image as ``uint8 (H, W, 3)`` or float ``[0, 1]`` ndarray."""
    if isinstance(src, np.ndarray):
        arr = np.asarray(src)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got shape {arr.shape}")
        return arr
    p = Path(src)
    if not p.is_file() or p.suffix.lower() not in VALID_IMAGE_EXTS:
        raise FileNotFoundError(f"Valid RGB image file not found: {p}")
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _iter_image_source(
    *,
    images: Optional[Sequence[np.ndarray]] = None,
    dir_path: Optional[Union[str, Path]] = None,
    npy_path: Optional[Union[str, Path]] = None,
    max_images: int = 0,
    seed: int = 2026,
) -> Tuple[Iterable[np.ndarray], Optional[List[str]]]:
    """Unified streaming iterator for in-memory sequences, image directories, or ``.npy`` banks."""
    if images is not None:
        seq = list(images)
        if max_images > 0 and len(seq) > max_images:
            rng = np.random.default_rng(int(seed))
            idxs = np.sort(rng.choice(len(seq), size=int(max_images), replace=False))
            seq = [seq[int(i)] for i in idxs]
        return iter(seq), None
    d_p = Path(dir_path) if dir_path is not None else None
    n_p = Path(npy_path) if npy_path is not None else None
    return _load_image_stream(dir_path=d_p, npy_path=n_p, max_images=max_images, seed=seed)


def _auto_infer_sidecar_patients(
    feat_path: Optional[Union[str, Path]],
    expected_len: int,
) -> Optional[List[str]]:
    """Auto-discover ``<stem>_patients.json`` or ``patients.json`` next to a feature ``.npy``."""
    if feat_path is None or isinstance(feat_path, np.ndarray):
        return None
    p = Path(feat_path)
    for cand_name in (f"{p.stem}_patients.json", "patients.json"):
        cand = p.parent / cand_name
        if cand.is_file():
            try:
                return _load_optional_string_list(cand, expected_len=expected_len, anonymize_patient=True)
            except (ValueError, json.JSONDecodeError):
                continue
    return None


def _finite_mean(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _finite_median(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.median(clean)) if clean else None


# =============================================================================
# 3. Pillar A: Tournament Patient-Clustered KID & Paired Head-to-Head Delta
# =============================================================================
def evaluate_track_tournament_kid(
    *,
    pred_feats: Optional[Union[np.ndarray, str, Path]] = None,
    real_feats: Optional[Union[np.ndarray, str, Path]] = None,
    baseline_feats: Optional[Union[np.ndarray, str, Path]] = None,
    pred_patients: Optional[Union[Sequence[Any], str, Path]] = None,
    real_patients: Optional[Union[Sequence[Any], str, Path]] = None,
    extra_backbones: Optional[Mapping[str, Mapping[str, Any]]] = None,
    tournament_json: Optional[Union[str, Path]] = None,
    tournament_candidate: Optional[str] = None,
    paired_domains: bool = False,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute patient-clustered KID 95% CIs and optional paired ΔKID vs baseline champion.

    Lazily imports ``torch`` and ``tournament`` so lightweight CPU environments without
    feature tensors can still run pure NumPy/OpenCV parity & CMCC checks.
    """
    out: Dict[str, Any] = {
        "source": "none",
        "primary_backbone": "phikon_v2",
        "external_metrics_patch": {},
    }

    # Optional pre-computed tournament JSON merge (baseline / fallback)
    if tournament_json is not None:
        t_ext = load_external_metrics_from_json(tournament_json=Path(tournament_json), run_id=tournament_candidate)
        if t_ext:
            out["source"] = "tournament_json"
            out["tournament_json_metrics"] = dict(t_ext)
            out["external_metrics_patch"].update(t_ext)

    def _run_one_backbone(
        f_pred_src: Union[np.ndarray, str, Path],
        f_real_src: Union[np.ndarray, str, Path],
        f_base_src: Optional[Union[np.ndarray, str, Path]],
        p_pred_src: Optional[Union[Sequence[Any], str, Path]],
        p_real_src: Optional[Union[Sequence[Any], str, Path]],
    ) -> Dict[str, Any]:
        import torch
        from .tournament import kid_bootstrap_ci, paired_kid_delta_ci, patient_cluster_kid_ci

        fp = _load_feature_array(f_pred_src)
        fr = _load_feature_array(f_real_src)
        if fp.shape[1] != fr.shape[1]:
            raise ValueError(f"Feature dim mismatch: pred={fp.shape[1]} vs real={fr.shape[1]}")

        pids_p = _load_optional_string_list(p_pred_src, expected_len=fp.shape[0], anonymize_patient=True)
        if pids_p is None:
            pids_p = _auto_infer_sidecar_patients(
                f_pred_src if not isinstance(f_pred_src, np.ndarray) else None, fp.shape[0]
            )
        pids_r = _load_optional_string_list(p_real_src, expected_len=fr.shape[0], anonymize_patient=True)
        if pids_r is None:
            pids_r = _auto_infer_sidecar_patients(
                f_real_src if not isinstance(f_real_src, np.ndarray) else None, fr.shape[0]
            )

        tp = torch.from_numpy(fp)
        tr = torch.from_numpy(fr)

        use_cluster = (
            pids_p is not None
            and pids_r is not None
            and len(set(pids_p)) >= 2
            and len(set(pids_r)) >= 2
        )
        if use_cluster:
            assert pids_p is not None and pids_r is not None
            kid_ci = patient_cluster_kid_ci(
                tp,
                tr,
                pids_p,
                pids_r,
                n_boot=int(n_boot),
                seed=int(seed),
                paired_domains=bool(paired_domains),
            )
            ci_method = "patient_cluster_lopo_t_ci"
        else:
            raw_ci = kid_bootstrap_ci(tp, tr, n_boot=int(n_boot), seed=int(seed))
            kid_ci = {
                "kid": float(raw_ci["kid"]),
                "se_boot": float(raw_ci.get("std", 0.0)),
                "ci_low": float(raw_ci["ci_low"]),
                "ci_high": float(raw_ci["ci_high"]),
                "c_eff": int(min(fp.shape[0], fr.shape[0])),
            }
            ci_method = "patch_bootstrap_ci"

        res: Dict[str, Any] = {
            "ci_method": ci_method,
            "n_pred": int(fp.shape[0]),
            "n_real": int(fr.shape[0]),
            "feat_dim": int(fp.shape[1]),
            "kid": round(float(kid_ci["kid"]), 6),
            "ci_low": round(float(kid_ci["ci_low"]), 6),
            "ci_high": round(float(kid_ci["ci_high"]), 6),
            "c_eff": int(kid_ci.get("c_eff", 0)),
        }
        if "se_jack" in kid_ci:
            res["se_jack"] = round(float(kid_ci["se_jack"]), 6)
        if "se_boot" in kid_ci:
            res["se_boot"] = round(float(kid_ci["se_boot"]), 6)
        if "df" in kid_ci:
            res["df"] = int(kid_ci["df"])

        if f_base_src is not None:
            fb = _load_feature_array(f_base_src)
            if fb.shape != fp.shape:
                raise ValueError(
                    f"baseline_feats shape {fb.shape} must match pred_feats shape {fp.shape} for paired ΔKID"
                )
            tb = torch.from_numpy(fb)
            delta = paired_kid_delta_ci(tp, tb, tr, n_boot=int(n_boot), seed=int(seed))
            res["paired_delta_vs_baseline"] = {
                "delta": round(float(delta["delta"]), 6),
                "std": round(float(delta.get("std", 0.0)), 6),
                "ci_low": round(float(delta["ci_low"]), 6),
                "ci_high": round(float(delta["ci_high"]), 6),
                "significant_better": bool(delta["significant_better"]),
            }
        return res

    if pred_feats is not None and real_feats is not None:
        primary_res = _run_one_backbone(pred_feats, real_feats, baseline_feats, pred_patients, real_patients)
        out["source"] = "features_computed"
        out["phikon_v2"] = primary_res
        out["external_metrics_patch"]["kid_phikon_v2"] = primary_res["kid"]

    if extra_backbones:
        extras: Dict[str, Any] = {}
        for bb_name, bb_cfg in extra_backbones.items():
            if bb_cfg.get("pred_feats") is not None and bb_cfg.get("real_feats") is not None:
                bb_res = _run_one_backbone(
                    bb_cfg["pred_feats"],
                    bb_cfg["real_feats"],
                    bb_cfg.get("baseline_feats"),
                    bb_cfg.get("pred_patients", pred_patients),
                    bb_cfg.get("real_patients", real_patients),
                )
                extras[str(bb_name)] = bb_res
                out["external_metrics_patch"][f"kid_{str(bb_name).lower()}"] = bb_res["kid"]
        if extras:
            out["extra_backbones"] = extras

    return out


# =============================================================================
# 4. Pillar B: Cross-NA 2.5x SR Cross-FRC, SQUIRREL & Morphometry Parity
# =============================================================================
def evaluate_track_sr_metrics(
    pred_images: Iterable[np.ndarray],
    ref_images: Iterable[np.ndarray],
    *,
    pred_4x_images: Optional[Iterable[np.ndarray]] = None,
    pixel_size_um: float = 0.85,
    sigma_10x: float = 1.10,
    scale: float = 2.5,
) -> Dict[str, Any]:
    """Streaming 1:1 Cross-FRC, Beer-Lambert morphometry, 4X re-projection & SQUIRREL RSE/RSP."""
    from .sr_eval_metrics import (
        compute_cross_frc,
        compute_morphometry_parity,
        compute_optical_reproj_and_lapvar,
        estimate_shared_lowpass_subpixel_shift,
    )

    p_iter = iter(pred_images)
    r_iter = iter(ref_images)
    c4_iter = iter(pred_4x_images) if pred_4x_images is not None else None

    buckets: Dict[str, List[float]] = {
        "shift_mag_px": [],
        "frc_f_1_7_cyc_px": [],
        "frc_res_1_7_um": [],
        "frc_f_half_bit_cyc_px": [],
        "frc_res_half_bit_um": [],
        "frc_sr_band_auc": [],
        "frc_hf_halluc_excess": [],
        "nuclear_frac_abs_err": [],
        "nuclear_frac_signed_bias": [],
        "nuclear_density_corr_32": [],
        "nuclear_dice_tol2": [],
        "white_area_dice": [],
        "white_area_dice_tol2": [],
        "white_area_corr_8": [],
        "tissue_lap_var_1to1": [],
        "tissue_lap_var_ratio_vs_arm_c": [],
        "reproj_4x_vs_arm_c_l1": [],
        "reproj_4x_vs_4x_champ_l1": [],
        "squirrel_rse_4x": [],
        "squirrel_rsp_4x": [],
    }

    n_pairs = 0
    for pred_img, ref_img in zip(p_iter, r_iter):
        img_4x = next(c4_iter, None) if c4_iter is not None else None
        dy, dx = estimate_shared_lowpass_subpixel_shift(pred_img, ref_img)
        frc = compute_cross_frc(
            pred_img,
            ref_img,
            pixel_size_um=float(pixel_size_um),
            align_shift=(dy, dx),
        )
        morph = compute_morphometry_parity(pred_img, ref_img)
        opt = compute_optical_reproj_and_lapvar(
            pred_img,
            img_ref_10x=ref_img,
            img_4x_champ=img_4x,
            sigma_10x=float(sigma_10x),
            scale=float(scale),
        )

        buckets["shift_mag_px"].append(float(math.hypot(dy, dx)))
        for src_d in (frc, morph, opt):
            for k, v in src_d.items():
                if k in buckets and v is not None:
                    buckets[k].append(float(v))
        n_pairs += 1

    if n_pairs == 0:
        raise ValueError("evaluate_track_sr_metrics received 0 image pairs")

    summary: Dict[str, Any] = {"n_pairs": int(n_pairs)}
    for k, vals in buckets.items():
        m = _finite_mean(vals)
        if m is not None:
            summary[k] = round(m, 5)
            med = _finite_median(vals)
            if med is not None and k in ("frc_sr_band_auc", "frc_hf_halluc_excess", "squirrel_rsp_4x"):
                summary[f"{k}_median"] = round(med, 5)

    ext_patch: Dict[str, float] = {}
    if "frc_sr_band_auc" in summary:
        ext_patch["frc_sr_band_auc"] = float(summary["frc_sr_band_auc"])
    if "frc_hf_halluc_excess" in summary:
        ext_patch["frc_hf_halluc_excess"] = float(summary["frc_hf_halluc_excess"])
    if "reproj_4x_vs_4x_champ_l1" in summary:
        ext_patch["reproj_4x_l1"] = float(summary["reproj_4x_vs_4x_champ_l1"])
    elif "reproj_4x_vs_arm_c_l1" in summary:
        ext_patch["reproj_4x_l1"] = float(summary["reproj_4x_vs_arm_c_l1"])

    return {
        "metrics": summary,
        "external_metrics_patch": ext_patch,
    }


# =============================================================================
# 5. Pillar D: Cross-Magnification Color & Continuous Zoom Continuity (CMCC-v3)
# =============================================================================
def evaluate_cross_mag_color_continuity(
    *,
    calib_4x: Union[np.ndarray, str, Path],
    calib_10x: Union[np.ndarray, str, Path],
    calib_sr: Optional[Union[np.ndarray, str, Path]] = None,
    eval_4x: Optional[Union[np.ndarray, str, Path]] = None,
    eval_10x: Optional[Union[np.ndarray, str, Path]] = None,
    eval_sr: Optional[Union[np.ndarray, str, Path]] = None,
    webgl2_profile_in: Optional[Union[str, Path]] = None,
    out_webgl2_json: Optional[Union[str, Path]] = None,
    passband_sigma_4x: float = 1.35,
    max_samples: int = 2048,
    lm_iters: int = 20,
    zoom_steps: int = 11,
    seed: int = 2026,
    gate_cfg: Optional[CrossMagGateConfig] = None,
) -> Dict[str, Any]:
    """Evaluate CMCC-v3 CIEDE2000 continuity across 4X <-> 2.5x SR <-> 10X and WebGL2 export."""
    cfg = gate_cfg if gate_cfg is not None else CrossMagGateConfig()

    def _as_f01(src: Union[np.ndarray, str, Path]) -> np.ndarray:
        raw = _load_rgb_image_u8(src)
        is_u8 = raw.dtype == np.uint8
        f = raw.astype(np.float32)
        if is_u8 or (f.size > 0 and float(np.max(f)) > 2.0):
            f = f / 255.0
        return np.clip(f, 0.0, 1.0)

    c4 = _as_f01(calib_4x)
    c10 = _as_f01(calib_10x)
    csr = _as_f01(calib_sr) if calib_sr is not None else None

    e4 = _as_f01(eval_4x) if eval_4x is not None else c4
    e10 = _as_f01(eval_10x) if eval_10x is not None else c10
    esr = _as_f01(eval_sr) if eval_sr is not None else csr
    zero_shot = (eval_4x is not None) or (eval_10x is not None)

    # 1. Fit or load W_delta_4x & optional W_delta_sr
    fit_diag_4x: Optional[Dict[str, Any]] = None
    fit_diag_sr: Optional[Dict[str, Any]] = None
    if webgl2_profile_in is not None:
        prof_in = json.loads(Path(webgl2_profile_in).read_text(encoding="utf-8"))
        W_4x = unpack_webgl2_mat3_uniforms_to_w_delta(prof_in["u_W_4x_mat3"])
        if "u_W_sr_mat3" in prof_in:
            cand_sr = unpack_webgl2_mat3_uniforms_to_w_delta(prof_in["u_W_sr_mat3"])
            W_sr = cand_sr if (esr is not None or float(np.max(np.abs(cand_sr))) > 1e-12) else None
        else:
            W_sr = None
    else:
        W_4x, fit_diag_4x = fit_cmcc_w_delta(
            c4,
            c10,
            src_mag="4X",
            passband_sigma=float(passband_sigma_4x),
            max_samples=int(max_samples),
            lm_iters=int(lm_iters),
            seed=int(seed),
        )
        W_sr = None
        if csr is not None:
            W_sr, fit_diag_sr = fit_cmcc_w_delta(
                csr,
                c10,
                src_mag="SR_25X",
                passband_sigma=0.0,
                max_samples=int(max_samples),
                lm_iters=int(lm_iters),
                seed=int(seed),
            )

    # 2. Evaluate 4X -> 10X passband CIEDE2000 (phase-locked 3x3 warp + streaming harmonization)
    h10, w10 = int(e10.shape[0]), int(e10.shape[1])
    flat_4x = estimate_kohler_flatfield_grid(e4, mag="4X", grid_size=64)
    flat_10x = estimate_kohler_flatfield_grid(e10, mag="10X", grid_size=64)
    e4_up = warp_4x_to_10x_phase_locked(e4, (h10, w10))
    e10_f = e10
    raw_4x_de00 = float(np.mean(ciede2000_srgb(e4_up, e10_f)))

    harm_4x = apply_cmcc_harmonization_streaming(
        e4_up,
        W_4x,
        flat_grid=flat_4x,
        mag="4X",
        step_px=3.0,
        i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB,
        row_step=512,
    )
    ref_10x_pb = (
        cv2.GaussianBlur(e10_f, (0, 0), sigmaX=float(passband_sigma_4x), sigmaY=float(passband_sigma_4x))
        if passband_sigma_4x > 0.0
        else e10_f
    )
    clin_10x_pb = apply_cmcc_harmonization_streaming(
        ref_10x_pb,
        None,
        flat_grid=flat_10x,
        mag="10X",
        w_harm=0.0,
        i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB,
        row_step=512,
    )
    margin = min(6, max(0, min(h10, w10) // 16))
    sl = (slice(margin, h10 - margin), slice(margin, w10 - margin)) if margin > 0 else (slice(None), slice(None))
    de_4x_map = ciede2000_srgb(harm_4x[sl], clin_10x_pb[sl])
    mean_de_4x = float(np.mean(de_4x_map))
    p95_de_4x = float(np.percentile(de_4x_map, 95.0))

    # Measure glass compartment ΔE00 near clinical porcelain white reference
    disp_ref = np.asarray(I0_CLINICAL_PORCELAIN_SRGB, dtype=np.float32)
    glass_sel = np.max(np.abs(clin_10x_pb[sl] - disp_ref[None, None, :]), axis=-1) < 0.06
    glass_de_4x = float(np.mean(de_4x_map[glass_sel])) if int(glass_sel.sum()) >= 16 else 0.0

    # 3. Optional 2.5x SR -> 10X full-band CIEDE2000
    mean_de_sr: Optional[float] = None
    p95_de_sr: Optional[float] = None
    raw_sr_de00: Optional[float] = None
    flat_sr: Optional[np.ndarray] = None
    if esr is not None and W_sr is not None:
        esr_f = esr.astype(np.float32) / 255.0 if esr.dtype == np.uint8 else np.asarray(esr, dtype=np.float32)
        if esr_f.shape[:2] != (h10, w10):
            esr_f = cv2.resize(esr_f, (w10, h10), interpolation=cv2.INTER_CUBIC)
        raw_sr_de00 = float(np.mean(ciede2000_srgb(esr_f, e10_f)))
        flat_sr = estimate_kohler_flatfield_grid(esr_f, mag="10X", grid_size=64)
        harm_sr = apply_cmcc_harmonization_streaming(
            esr_f,
            W_sr,
            flat_grid=flat_sr,
            mag="SR_25X",
            step_px=1.0,
            i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB,
            row_step=512,
        )
        clin_10x_fb = apply_cmcc_harmonization_streaming(
            e10_f,
            None,
            flat_grid=flat_10x,
            mag="10X",
            w_harm=0.0,
            i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB,
            row_step=512,
        )
        de_sr_map = ciede2000_srgb(harm_sr[sl], clin_10x_fb[sl])
        mean_de_sr = float(np.mean(de_sr_map))
        p95_de_sr = float(np.percentile(de_sr_map, 95.0))

    # 4. Continuous ln(z) zoom cross-fade sweep (z in [1.0, 2.5])
    n_z = max(3, int(zoom_steps))
    z_grid = np.linspace(1.0, 2.5, n_z, dtype=np.float64)
    prev_frame: Optional[np.ndarray] = None
    step_means: List[float] = []
    for z_val in z_grid:
        frame_z = blend_continuous_zoom_streaming(
            e4,
            esr,
            e10,
            float(z_val),
            W_delta_4x=W_4x,
            W_delta_sr=W_sr,
            flat_4x=flat_4x,
            flat_sr=flat_sr,
            flat_10x=flat_10x,
            i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB,
            row_step=512,
        )
        if prev_frame is not None:
            step_de = float(np.mean(ciede2000_srgb(frame_z[sl], prev_frame[sl])))
            step_means.append(step_de)
        prev_frame = frame_z
    max_zoom_step = float(max(step_means)) if step_means else 0.0
    mean_zoom_step = float(np.mean(step_means)) if step_means else 0.0

    # 5. Export & round-trip verify WebGL2 6 x mat3 uniform profile
    webgl2_prof = export_cmcc_webgl2_profile_json(
        W_4x,
        W_sr,
        i0_display_srgb=I0_CLINICAL_PORCELAIN_SRGB,
        out_path=out_webgl2_json,
    )
    repacked_4x = unpack_webgl2_mat3_uniforms_to_w_delta(pack_w_delta_for_webgl2_mat3_uniforms(W_4x))
    pack_err = float(np.max(np.abs(repacked_4x - W_4x)))
    if W_sr is not None:
        repacked_sr = unpack_webgl2_mat3_uniforms_to_w_delta(pack_w_delta_for_webgl2_mat3_uniforms(W_sr))
        pack_err = max(pack_err, float(np.max(np.abs(repacked_sr - W_sr))))

    # 6. Clinical gate checks
    checks: List[Dict[str, Any]] = []
    recs: List[str] = []

    def _add_le(name: str, val: float, limit: float, rec: str) -> None:
        ok = bool(math.isfinite(val) and val <= limit)
        checks.append({"metric": name, "value": round(val, 5), "target": f"<= {limit}", "passed": ok})
        if not ok:
            recs.append(rec)

    _add_le(
        "cmcc_4x_to_10x_mean_de00",
        mean_de_4x,
        cfg.max_4x_to_10x_mean_de00,
        "Recalibrate CMCC-v3 4X->10X 18-D Duysens-Jensen matrix (check Köhler flat-field & 4X Eosin balance).",
    )
    _add_le(
        "cmcc_4x_to_10x_glass_de00",
        glass_de_4x,
        cfg.max_4x_to_10x_glass_de00,
        "Verify zero-intercept glass invariance and 2D Köhler vignetting estimation on 4X frames.",
    )
    if mean_de_sr is not None and p95_de_sr is not None:
        _add_le(
            "cmcc_sr_to_10x_mean_de00",
            mean_de_sr,
            cfg.max_sr_to_10x_mean_de00,
            "Tighten 2.5x SR->10X stain fidelity (Stage-2 GICytologyStrayLightLoss + CMCC-v3 SR profile).",
        )
        _add_le(
            "cmcc_sr_to_10x_p95_de00",
            p95_de_sr,
            cfg.max_sr_to_10x_p95_de00,
            "Eliminate localized SR chromatic outliers (check dense nuclei & goblet margins).",
        )
    _add_le(
        "cmcc_zoom_max_step_de00",
        max_zoom_step,
        cfg.max_zoom_step_mean_de00,
        "Smooth continuous ln(z) OD-Laplacian zoom ramp or re-align 4X/SR/10X exposure anchors.",
    )
    _add_le(
        "cmcc_webgl2_mat3_pack_err",
        pack_err,
        cfg.max_webgl2_pack_err,
        "Verify float32 row-major WebGL2 6xmat3 packing (transpose=true contract).",
    )

    failed = [c for c in checks if not c["passed"]]
    passed = len(failed) == 0
    metrics: Dict[str, Any] = {
        "zero_shot_eval": bool(zero_shot),
        "raw_4x_to_10x_mean_de00": round(raw_4x_de00, 5),
        "cmcc_4x_to_10x_mean_de00": round(mean_de_4x, 5),
        "cmcc_4x_to_10x_p95_de00": round(p95_de_4x, 5),
        "cmcc_4x_to_10x_glass_de00": round(glass_de_4x, 5),
        "cmcc_zoom_max_step_de00": round(max_zoom_step, 5),
        "cmcc_zoom_mean_step_de00": round(mean_zoom_step, 5),
        "cmcc_zoom_steps": int(n_z),
        "cmcc_webgl2_mat3_pack_err": round(pack_err, 8),
    }
    if raw_sr_de00 is not None and mean_de_sr is not None and p95_de_sr is not None:
        metrics["raw_sr_to_10x_mean_de00"] = round(raw_sr_de00, 5)
        metrics["cmcc_sr_to_10x_mean_de00"] = round(mean_de_sr, 5)
        metrics["cmcc_sr_to_10x_p95_de00"] = round(p95_de_sr, 5)

    return {
        "passed": passed,
        "verdict": VERDICT_PASS if passed else VERDICT_REFINE,
        "passed_checks": len(checks) - len(failed),
        "total_checks": len(checks),
        "checks": checks,
        "failed_checks": failed,
        "recommendations": list(dict.fromkeys(recs)),
        "metrics": metrics,
        "fit_diag_4x": fit_diag_4x,
        "fit_diag_sr": fit_diag_sr,
        "webgl2_profile": webgl2_prof,
    }


# =============================================================================
# 6. Single-Track & Master 4-Track Suite Gate Orchestrator
# =============================================================================
def evaluate_single_track(
    track_name: str,
    spec: Mapping[str, Any],
    *,
    base_dir: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
    default_max_images: int = 0,
    default_n_boot: int = 1000,
    seed: int = 2026,
    sr_extra_cfg: Optional[SRGateExtraConfig] = None,
    live_extra_cfg: Optional[LiveViewExtraConfig] = None,
) -> Dict[str, Any]:
    """Run all applicable pillars (Tournament KID, SR Cross-FRC/SQUIRREL, Parity/PRDC/Betti-1/RBC) for 1 track."""
    prof = resolve_profile(track_name)
    sr_cfg = sr_extra_cfg if sr_extra_cfg is not None else SRGateExtraConfig()
    lv_cfg = live_extra_cfg if live_extra_cfg is not None else LiveViewExtraConfig()

    def _p(key: str) -> Optional[Path]:
        val = spec.get(key)
        if val is None or isinstance(val, np.ndarray):
            return None
        return _resolve_contained_path(val, base_dir=base_dir, workspace_root=workspace_root)

    def _p_or_arr(key: str) -> Optional[Union[np.ndarray, Path]]:
        val = spec.get(key)
        if val is None:
            return None
        if isinstance(val, np.ndarray):
            return val
        return _resolve_contained_path(val, base_dir=base_dir, workspace_root=workspace_root)

    max_images = int(spec.get("max_images", default_max_images))
    n_boot = int(spec.get("n_boot", default_n_boot))
    mode = str(spec.get("mode", "paired" if prof.name in ("SR_25X", "LIVE_VIEW_STUDENT") else "unpaired"))
    include_topology = bool(spec.get("include_topology", True))
    prdc_k = int(spec.get("prdc_k", 5))
    ext_metrics: Dict[str, Any] = dict(spec.get("external_metrics", {}) or {})

    # --- Pillar A: Tournament Patient-Clustered KID & Paired ΔKID ---
    extra_bb_resolved: Optional[Dict[str, Dict[str, Any]]] = None
    if isinstance(spec.get("extra_feature_backbones"), Mapping):
        extra_bb_resolved = {}
        for bb_name, bb_spec in spec["extra_feature_backbones"].items():
            bb_d = dict(bb_spec)
            for k in ("pred_feats", "real_feats", "baseline_feats", "pred_patients", "real_patients"):
                if k in bb_d and bb_d[k] is not None and isinstance(bb_d[k], (str, Path)):
                    bb_d[k] = _resolve_contained_path(bb_d[k], base_dir=base_dir, workspace_root=workspace_root)
            extra_bb_resolved[str(bb_name)] = bb_d

    t_kid = evaluate_track_tournament_kid(
        pred_feats=_p_or_arr("pred_feats"),
        real_feats=_p_or_arr("real_feats"),
        baseline_feats=_p_or_arr("baseline_feats"),
        pred_patients=(
            _p("pred_patients")
            if isinstance(spec.get("pred_patients"), (str, Path))
            else spec.get("pred_patients")
        ),
        real_patients=(
            _p("real_patients")
            if isinstance(spec.get("real_patients"), (str, Path))
            else spec.get("real_patients")
        ),
        extra_backbones=extra_bb_resolved,
        tournament_json=_p("tournament_json"),
        tournament_candidate=spec.get("tournament_candidate"),
        paired_domains=bool(spec.get("paired_domains", mode == "paired")),
        n_boot=n_boot,
        seed=seed,
    )
    ext_metrics.update(t_kid.get("external_metrics_patch", {}))

    # --- Pillar B: Cross-NA 2.5x SR Cross-FRC, SQUIRREL & Morphometry Parity ---
    run_sr = bool(spec.get("run_sr_metrics", prof.name == "SR_25X"))
    sr_report: Optional[Dict[str, Any]] = None
    if run_sr:
        p_sr_iter, _ = _iter_image_source(
            images=spec.get("pred_images"),
            dir_path=_p("pred_dir"),
            npy_path=_p("pred_npy"),
            max_images=max_images,
            seed=seed,
        )
        r_sr_iter, _ = _iter_image_source(
            images=spec.get("real_images"),
            dir_path=_p("real_dir"),
            npy_path=_p("real_npy"),
            max_images=max_images,
            seed=seed,
        )
        c4_sr_iter = None
        if spec.get("pred_4x_images") is not None or _p("pred_4x_dir") is not None or _p("pred_4x_npy") is not None:
            c4_sr_iter, _ = _iter_image_source(
                images=spec.get("pred_4x_images"),
                dir_path=_p("pred_4x_dir"),
                npy_path=_p("pred_4x_npy"),
                max_images=max_images,
                seed=seed,
            )
        sr_report = evaluate_track_sr_metrics(
            p_sr_iter,
            r_sr_iter,
            pred_4x_images=c4_sr_iter,
            pixel_size_um=float(spec.get("pixel_size_um", 0.85)),
            sigma_10x=float(spec.get("sigma_10x", 1.10)),
            scale=float(spec.get("scale", 2.5)),
        )
        ext_metrics.update(sr_report.get("external_metrics_patch", {}))

    # --- Pillar C: Downstream Parity + Unpaired PRDC/Auth + UOT + Betti-1 + HC-04 RBC ---
    p_iter, p_pids_auto = _iter_image_source(
        images=spec.get("pred_images"),
        dir_path=_p("pred_dir"),
        npy_path=_p("pred_npy"),
        max_images=max_images,
        seed=seed,
    )
    r_iter, r_pids_auto = _iter_image_source(
        images=spec.get("real_images"),
        dir_path=_p("real_dir"),
        npy_path=_p("real_npy"),
        max_images=max_images,
        seed=seed,
    )
    tho_iter = None
    if spec.get("pred_tho_images") is not None or _p("pred_tho_dir") is not None or _p("pred_tho_npy") is not None:
        tho_iter, _ = _iter_image_source(
            images=spec.get("pred_tho_images"),
            dir_path=_p("pred_tho_dir"),
            npy_path=_p("pred_tho_npy"),
            max_images=max_images,
            seed=seed,
        )

    p_feats_arr = _load_feature_array(_p_or_arr("pred_feats")) if _p_or_arr("pred_feats") is not None else None
    r_feats_arr = _load_feature_array(_p_or_arr("real_feats")) if _p_or_arr("real_feats") is not None else None
    t_feats_arr = _load_feature_array(_p_or_arr("train_feats")) if _p_or_arr("train_feats") is not None else None

    feat_p_pids = _load_optional_string_list(
        _p("pred_patients") if isinstance(spec.get("pred_patients"), (str, Path)) else spec.get("pred_patients"),
        anonymize_patient=True,
    )
    if feat_p_pids is None and p_feats_arr is not None:
        feat_p_pids = _auto_infer_sidecar_patients(_p("pred_feats"), p_feats_arr.shape[0])
    feat_r_pids = _load_optional_string_list(
        _p("real_patients") if isinstance(spec.get("real_patients"), (str, Path)) else spec.get("real_patients"),
        anonymize_patient=True,
    )
    if feat_r_pids is None and r_feats_arr is not None:
        feat_r_pids = _auto_infer_sidecar_patients(_p("real_feats"), r_feats_arr.shape[0])
    t_pids = _load_optional_string_list(
        _p("train_patients") if isinstance(spec.get("train_patients"), (str, Path)) else spec.get("train_patients"),
        anonymize_patient=True,
    )
    r_strata = _load_optional_string_list(
        _p("real_strata") if isinstance(spec.get("real_strata"), (str, Path)) else spec.get("real_strata"),
        anonymize_patient=False,
    )

    # Compute Horvitz-Thompson LOO Cross-Patient PRDC/Auth + Debiased UOT directly on full feature banks
    # so subsampling images (--max-images) never drops patient alignment on larger feature matrices.
    manifold_parity: Optional[Dict[str, Any]] = None
    if p_feats_arr is not None and r_feats_arr is not None:
        pf_pids = feat_p_pids if (feat_p_pids is not None and len(feat_p_pids) == len(p_feats_arr)) else None
        rf_pids = feat_r_pids if (feat_r_pids is not None and len(feat_r_pids) == len(r_feats_arr)) else None
        tf_pids = t_pids if (t_feats_arr is not None and t_pids is not None and len(t_pids) == len(t_feats_arr)) else None
        rs_use = r_strata if (r_strata is not None and len(r_strata) == len(r_feats_arr)) else None
        manifold_parity = compute_cross_patient_prdc_auth(
            r_feats_arr,
            p_feats_arr,
            real_patients=rf_pids,
            gen_patients=pf_pids,
            k=prdc_k,
            train_feats=t_feats_arr,
            train_patients=tf_pids,
            real_strata=rs_use,
        )
        wa_u: Optional[np.ndarray] = None
        wb_u: Optional[np.ndarray] = None
        if pf_pids is not None:
            uniq_p, inv_p, cnt_p = np.unique(np.asarray(pf_pids), return_inverse=True, return_counts=True)
            wa_u = 1.0 / (float(len(uniq_p)) * cnt_p[inv_p].astype(np.float64))
        if rf_pids is not None:
            uniq_r, inv_r, cnt_r = np.unique(np.asarray(rf_pids), return_inverse=True, return_counts=True)
            wb_u = 1.0 / (float(len(uniq_r)) * cnt_r[inv_r].astype(np.float64))
        uot_val = debiased_unbalanced_sinkhorn(p_feats_arr, r_feats_arr, a=wa_u, b=wb_u)
        manifold_parity["uot_sinkhorn_divergence"] = round(float(uot_val), 5)
        for mk in ("cp_precision", "cp_coverage", "cp_density", "auth_pct", "uot_sinkhorn_divergence"):
            if mk in manifold_parity:
                ext_metrics[mk] = manifold_parity[mk]

    # Align image-level patient IDs strictly with the image stream (falling back to auto-inferred IDs)
    img_p_pids = _load_optional_string_list(
        _p("pred_image_patients") if isinstance(spec.get("pred_image_patients"), (str, Path)) else spec.get("pred_image_patients"),
        anonymize_patient=True,
    ) or p_pids_auto
    img_r_pids = _load_optional_string_list(
        _p("real_image_patients") if isinstance(spec.get("real_image_patients"), (str, Path)) else spec.get("real_image_patients"),
        anonymize_patient=True,
    ) or r_pids_auto

    parity_rep = evaluate_downstream_parity(
        p_iter,
        r_iter,
        profile=prof.name,
        mode=mode,
        pred_patient_ids=img_p_pids,
        real_patient_ids=img_r_pids,
        pred_tho_images=tho_iter,
        pred_feats=None,
        real_feats=None,
        prdc_k=prdc_k,
        compute_topology=include_topology,
        external_metrics=ext_metrics,
        seed=seed,
    )
    parity_rep["model_label"] = str(spec.get("model_label", f"{prof.name}_candidate"))
    if manifold_parity is not None:
        parity_rep["unpaired_manifold_parity"] = manifold_parity

    # --- Track-Specific Extra Physics / Edge Checks ---
    extra_checks: List[Dict[str, Any]] = []
    extra_recs: List[str] = []

    if manifold_parity is not None and bool(manifold_parity.get("minority_mode_collapse_warning", False)):
        extra_checks.append(
            {
                "metric": "minority_stratum_coverage",
                "value": round(float(manifold_parity.get("min_stratum_coverage", 0.0)), 5),
                "target": "no minority collapse",
                "passed": False,
            }
        )
        extra_recs.append(
            "Recover collapsed rare GI histology strata (e.g. muscularis/goblet/inflammatory) via CurriculumSampler IPF raking."
        )

    if sr_report is not None and prof.name == "SR_25X":
        srm = sr_report["metrics"]
        if "squirrel_rsp_4x" in srm:
            val_rsp = float(srm["squirrel_rsp_4x"])
            ok_rsp = bool(math.isfinite(val_rsp) and val_rsp >= sr_cfg.min_squirrel_rsp_4x)
            extra_checks.append(
                {
                    "metric": "squirrel_rsp_4x",
                    "value": round(val_rsp, 5),
                    "target": f">= {sr_cfg.min_squirrel_rsp_4x}",
                    "passed": ok_rsp,
                }
            )
            if not ok_rsp:
                extra_recs.append(
                    "Increase 4X optical re-projection & Tail-SQUIRREL OD weight in sr_train_stage2_v3 to raise RSP >= 0.85."
                )
        if "nuclear_frac_abs_err" in srm:
            val_nf = float(srm["nuclear_frac_abs_err"])
            ok_nf = bool(math.isfinite(val_nf) and val_nf <= sr_cfg.max_nuclear_frac_abs_err_sr)
            extra_checks.append(
                {
                    "metric": "sr_nuclear_frac_abs_err",
                    "value": round(val_nf, 5),
                    "target": f"<= {sr_cfg.max_nuclear_frac_abs_err_sr}",
                    "passed": ok_nf,
                }
            )
            if not ok_nf:
                extra_recs.append(
                    "Balance Hematoxylin nuclear fraction in Stage-2 SR (avoid chromatin washout or over-darkening)."
                )
        if "white_area_dice_tol2" in srm:
            val_wd = float(srm["white_area_dice_tol2"])
            ok_wd = bool(math.isfinite(val_wd) and val_wd >= sr_cfg.min_white_area_dice_tol2_sr)
            extra_checks.append(
                {
                    "metric": "sr_white_area_dice_tol2",
                    "value": round(val_wd, 5),
                    "target": f">= {sr_cfg.min_white_area_dice_tol2_sr}",
                    "passed": ok_wd,
                }
            )
            if not ok_wd:
                extra_recs.append(
                    "Preserve goblet-cell vacuole & crypt-lumen boundaries during Stage-2 SR (GICytologyStrayLightLoss)."
                )

    if prof.name == "LIVE_VIEW_STUDENT":
        if lv_cfg.require_fp16_safe and "fp16_safe" in ext_metrics:
            is_safe = bool(ext_metrics["fp16_safe"])
            extra_checks.append(
                {
                    "metric": "fp16_safe",
                    "value": is_safe,
                    "target": "== True",
                    "passed": is_safe,
                }
            )
            if not is_safe:
                extra_recs.append(
                    "Re-distill Live-View student with BoundedGLU + Tier-1 WebGPU Clip(±32) so verify_fp16_stability() passes."
                )
        max_kb = spec.get("max_onnx_size_kb", lv_cfg.max_onnx_size_kb)
        if max_kb is not None and "onnx_size_kb" in ext_metrics:
            sz = float(ext_metrics["onnx_size_kb"])
            ok_sz = bool(math.isfinite(sz) and sz <= float(max_kb))
            extra_checks.append(
                {
                    "metric": "onnx_size_kb",
                    "value": round(sz, 2),
                    "target": f"<= {float(max_kb):.1f}",
                    "passed": ok_sz,
                }
            )
            if not ok_sz:
                extra_recs.append(f"Compress/prune Live-View ONNX footprint to <= {float(max_kb):.1f} KB.")

    if extra_checks:
        parity_rep["checks"] = list(parity_rep.get("checks", [])) + extra_checks
        extra_failed = [c for c in extra_checks if not c["passed"]]
        parity_rep["failed_checks"] = list(parity_rep.get("failed_checks", [])) + extra_failed
        parity_rep["total_checks"] = len(parity_rep["checks"])
        parity_rep["passed_checks"] = parity_rep["total_checks"] - len(parity_rep["failed_checks"])
        parity_rep["verdict"] = VERDICT_PASS if not parity_rep["failed_checks"] else VERDICT_REFINE
        parity_rep["recommendations"] = list(
            dict.fromkeys(list(parity_rep.get("recommendations", [])) + extra_recs)
        )

    parity_rep["tournament_kid"] = t_kid
    if sr_report is not None:
        parity_rep["sr_metrics"] = sr_report["metrics"]
    return parity_rep


def run_clinical_suite_gate(
    suite_config: Mapping[str, Any],
    *,
    base_dir: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
    required_tracks: Sequence[str] = DEFAULT_REQUIRED_TRACKS,
    require_cross_mag: bool = False,
    out_webgl2_json: Optional[Union[str, Path]] = None,
    max_images: int = 0,
    n_boot: int = 1000,
    seed: int = 2026,
    cross_mag_cfg: Optional[CrossMagGateConfig] = None,
    sr_extra_cfg: Optional[SRGateExtraConfig] = None,
    live_extra_cfg: Optional[LiveViewExtraConfig] = None,
) -> Dict[str, Any]:
    """Execute the full 4-track + CMCC-v3 clinical gate suite and return the master verdict."""
    tracks_in = suite_config.get("tracks", {})
    if not isinstance(tracks_in, Mapping):
        raise ValueError("suite_config['tracks'] must be a mapping of track_name -> track_spec")

    track_reports: Dict[str, Dict[str, Any]] = {}
    for raw_name, track_spec in tracks_in.items():
        if not isinstance(track_spec, Mapping):
            raise ValueError(f"Track spec for {raw_name!r} must be a mapping")
        canon = resolve_profile(raw_name).name
        track_reports[canon] = evaluate_single_track(
            canon,
            track_spec,
            base_dir=base_dir,
            workspace_root=workspace_root,
            default_max_images=max_images,
            default_n_boot=n_boot,
            seed=seed,
            sr_extra_cfg=sr_extra_cfg,
            live_extra_cfg=live_extra_cfg,
        )

    readiness = evaluate_clinical_studio_readiness(track_reports, required_tracks=required_tracks)
    blocking: List[str] = list(readiness["blocking_reasons"])

    # Optional Pillar D: Cross-Magnification Color Continuity (CMCC-v3)
    cm_spec = suite_config.get("cross_mag_continuity")
    cm_report: Optional[Dict[str, Any]] = None
    if isinstance(cm_spec, Mapping):
        def _cm_arg(key: str) -> Optional[Union[np.ndarray, Path]]:
            v = cm_spec.get(key)
            if v is None:
                return None
            if isinstance(v, np.ndarray):
                return v
            return _resolve_contained_path(v, base_dir=base_dir, workspace_root=workspace_root)

        c4 = _cm_arg("calib_4x")
        c10 = _cm_arg("calib_10x")
        if c4 is None or c10 is None:
            raise ValueError("cross_mag_continuity requires both 'calib_4x' and 'calib_10x'")
        cm_out = out_webgl2_json
        if cm_out is None and cm_spec.get("out_webgl2_json") is not None:
            cm_out = _resolve_contained_path(
                cm_spec["out_webgl2_json"], base_dir=base_dir, workspace_root=workspace_root
            )
        cm_report = evaluate_cross_mag_color_continuity(
            calib_4x=c4,
            calib_10x=c10,
            calib_sr=_cm_arg("calib_sr"),
            eval_4x=_cm_arg("eval_4x"),
            eval_10x=_cm_arg("eval_10x"),
            eval_sr=_cm_arg("eval_sr"),
            webgl2_profile_in=_cm_arg("webgl2_profile_in"),
            out_webgl2_json=cm_out,
            passband_sigma_4x=float(cm_spec.get("passband_sigma_4x", 1.35)),
            max_samples=int(cm_spec.get("max_samples", 2048)),
            lm_iters=int(cm_spec.get("lm_iters", 20)),
            zoom_steps=int(cm_spec.get("zoom_steps", 11)),
            seed=seed,
            gate_cfg=cross_mag_cfg,
        )
        if not cm_report["passed"]:
            cm_fails = ", ".join(c["metric"] for c in cm_report["failed_checks"])
            blocking.append(f"CROSS_MAG_COLOR: failed {cm_fails}")
    elif require_cross_mag:
        blocking.append("CROSS_MAG_COLOR: missing required CMCC-v3 continuity configuration")

    overall_verdict = VERDICT_PASS if not blocking else VERDICT_REFINE

    # Deduplicated prioritized remediation plan across all tracks + CMCC-v3
    remediation: List[str] = []
    for t_name in readiness["required_tracks"]:
        rep = track_reports.get(t_name)
        if rep is None:
            remediation.append(f"[{t_name}] Supply evaluation outputs for required clinical track.")
            continue
        for rec in rep.get("recommendations", []):
            remediation.append(f"[{t_name}] {rec}")
    if cm_report is not None:
        for rec in cm_report.get("recommendations", []):
            remediation.append(f"[CROSS_MAG_COLOR] {rec}")
    elif require_cross_mag:
        remediation.append("[CROSS_MAG_COLOR] Run CMCC-v3 4X<->SR<->10X color continuity calibration.")
    remediation = list(dict.fromkeys(remediation))

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite_name": str(suite_config.get("suite_name", "CTU_P_Wave5_Clinical_Suite")),
        "verdict": overall_verdict,
        "unlock_clinical_studio": bool(overall_verdict == VERDICT_PASS),
        "required_tracks": list(readiness["required_tracks"]),
        "tracks_passed": int(readiness["tracks_passed"]),
        "tracks_total": int(readiness["tracks_total"]),
        "per_track_summary": readiness["per_track"],
        "cross_mag_continuity": cm_report,
        "blocking_reasons": blocking,
        "remediation_plan": remediation,
        "track_reports": track_reports,
        "gate_configs": {
            "cross_mag": asdict(cross_mag_cfg or CrossMagGateConfig()),
            "sr_extra": asdict(sr_extra_cfg or SRGateExtraConfig()),
            "live_extra": asdict(live_extra_cfg or LiveViewExtraConfig()),
        },
    }


# =============================================================================
# 7. Executive Clinical Gate Markdown Renderer & CLI
# =============================================================================
def format_master_verdict_markdown(verdict_doc: Mapping[str, Any]) -> str:
    """Render a publication-grade ``CLINICAL_GATE_VERDICT.md`` summary report."""
    verdict = str(verdict_doc["verdict"])
    badge = "PASS — UNLOCK CLINICAL STUDIO" if verdict == VERDICT_PASS else "BLOCKED — NEEDS WAVE-5 REFINEMENT"
    lines: List[str] = [
        f"# CTU_P Clinical Diagnostic Gate Verdict — `{verdict_doc.get('suite_name', 'Suite')}`",
        "",
        f"- **Master Verdict**: **`{verdict}`** ({badge})",
        f"- **Tracks Passed**: **`{verdict_doc['tracks_passed']} / {verdict_doc['tracks_total']}`** "
        f"({', '.join(verdict_doc['required_tracks'])})",
        f"- **Generated (UTC)**: `{verdict_doc.get('generated_at_utc', '')}`",
        "",
        "## 1. Per-Track Clinical Readiness Matrix",
        "",
        "| Track | Model | KID Phikon-v2 (95% CI) | ΔKID vs Base | CP-Prec / Cov / Auth | Betti-1 Glass | HC-04 Purple RBC | Checks | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    track_reports: Mapping[str, Any] = verdict_doc.get("track_reports", {})
    per_summary: Mapping[str, Any] = verdict_doc.get("per_track_summary", {})
    for t_name in verdict_doc.get("required_tracks", []):
        summ = per_summary.get(t_name, {})
        rep = track_reports.get(t_name)
        if rep is None:
            lines.append(f"| `{t_name}` | — | — | — | — | — | — | `0/0` | `MISSING` |")
            continue
        model_lbl = str(rep.get("model_label", t_name))
        tk = rep.get("tournament_kid", {})
        ph = tk.get("phikon_v2")
        if ph is not None:
            kid_str = f"`{ph['kid']:.5f}` [`{ph['ci_low']:.5f}`, `{ph['ci_high']:.5f}`]"
            pd = ph.get("paired_delta_vs_baseline")
            if pd is not None:
                sig = "✓" if pd["significant_better"] else "~"
                dk_str = f"`{pd['delta']:+.5f}` ({sig})"
            else:
                dk_str = "—"
        elif "kid_phikon_v2" in (rep.get("external_metrics") or {}):
            kid_str = f"`{float(rep['external_metrics']['kid_phikon_v2']):.5f}`"
            dk_str = "—"
        else:
            kid_str = "—"
            dk_str = "—"

        man = rep.get("unpaired_manifold_parity") or {}
        if "cp_precision" in man:
            auth_s = f"{man['auth_pct']:.2f}" if "auth_pct" in man else "—"
            prdc_str = f"`{man['cp_precision']:.2f}` / `{man['cp_coverage']:.2f}` / `{auth_s}`"
        else:
            prdc_str = "—"

        topo = rep.get("topology_parity") or {}
        glass_s = (
            f"`{float(topo['betti1_glass_artifact_mean_pred']):.3f}`"
            if "betti1_glass_artifact_mean_pred" in topo
            else "—"
        )

        rbc = rep.get("rbc_eosin_parity") or {}
        if rbc.get("has_rbc_regions") and rbc.get("false_purple_rbc_frac") is not None:
            rbc_s = f"`{100.0 * float(rbc['false_purple_rbc_frac']):.2f}%`"
        else:
            rbc_s = "n/a"

        chk_s = f"`{summ.get('passed_checks', 0)}/{summ.get('total_checks', 0)}`"
        v_s = f"**`{summ.get('status', 'FAIL')}`**"
        lines.append(
            f"| `{t_name}` | `{model_lbl}` | {kid_str} | {dk_str} | {prdc_str} | {glass_s} | {rbc_s} | {chk_s} | {v_s} |"
        )

    # Section 2: SR Spectral & SQUIRREL Physics (if SR_25X present)
    sr_rep = track_reports.get("SR_25X")
    if sr_rep and sr_rep.get("sr_metrics"):
        srm = sr_rep["sr_metrics"]
        lines.extend(
            [
                "",
                "## 2. Cross-NA 2.5x SR Spectral (Cross-FRC) & Optical SQUIRREL Parity",
                "",
                "| Metric | Value |",
                "|---|---|",
            ]
        )
        for k in (
            "n_pairs",
            "frc_f_1_7_cyc_px",
            "frc_res_1_7_um",
            "frc_f_half_bit_cyc_px",
            "frc_res_half_bit_um",
            "frc_sr_band_auc",
            "frc_hf_halluc_excess",
            "reproj_4x_vs_4x_champ_l1",
            "reproj_4x_vs_arm_c_l1",
            "squirrel_rse_4x",
            "squirrel_rsp_4x",
            "tissue_lap_var_ratio_vs_arm_c",
            "nuclear_frac_abs_err",
            "white_area_dice_tol2",
        ):
            if k in srm:
                lines.append(f"| `{k}` | `{srm[k]}` |")

    # Section 3: Cross-Magnification Color Continuity (CMCC-v3)
    cm = verdict_doc.get("cross_mag_continuity")
    if cm is not None:
        cmm = cm["metrics"]
        lines.extend(
            [
                "",
                f"## 3. Cross-Magnification Color Continuity (`CMCC-v3`) — **`{cm['verdict']}`**",
                "",
                f"- **4X → 10X Passband ΔE00**: Raw `{cmm['raw_4x_to_10x_mean_de00']:.4f}` → "
                f"CMCC-v3 **`{cmm['cmcc_4x_to_10x_mean_de00']:.4f}`** (P95 `{cmm['cmcc_4x_to_10x_p95_de00']:.4f}`, "
                f"Glass `{cmm['cmcc_4x_to_10x_glass_de00']:.4f}`)",
            ]
        )
        if "cmcc_sr_to_10x_mean_de00" in cmm:
            lines.append(
                f"- **2.5x SR → 10X Full-Band ΔE00**: Raw `{cmm['raw_sr_to_10x_mean_de00']:.4f}` → "
                f"CMCC-v3 **`{cmm['cmcc_sr_to_10x_mean_de00']:.4f}`** (P95 `{cmm['cmcc_sr_to_10x_p95_de00']:.4f}`)"
            )
        lines.append(
            f"- **Continuous Zoom Sweep (`z ∈ [1.0, 2.5]`, {cmm['cmcc_zoom_steps']} stops)**: "
            f"Max step ΔE00 = **`{cmm['cmcc_zoom_max_step_de00']:.4f}`** (mean `{cmm['cmcc_zoom_mean_step_de00']:.4f}`)"
        )
        lines.append(
            f"- **WebGL2 `6 × mat3` Packing Max Error**: `{cmm['cmcc_webgl2_mat3_pack_err']:.2e}` "
            f"(`transpose=true` verified)"
        )

    # Section 4: Blocking Reasons & Prioritized Remediation Plan
    blocking = verdict_doc.get("blocking_reasons", [])
    lines.extend(["", "## 4. Clinical Studio Unlock Decision & Blocking Checklist", ""])
    if not blocking:
        lines.append(
            "> **ALL CLINICAL GATES PASSED.** Approved to advance to full `CTU_P_Clinical_Studio` integration."
        )
    else:
        lines.append("**Blocking gates preventing `PASS_CLINICAL_STUDIO`:**")
        for b in blocking:
            lines.append(f"- {b}")
        rem = verdict_doc.get("remediation_plan", [])
        if rem:
            lines.extend(["", "**Prioritized Wave-5 Remediation Plan:**"])
            for idx, r in enumerate(rem, 1):
                lines.append(f"{idx}. {r}")

    return "\n".join(lines) + "\n"


def sample_wave5_manifest_template() -> Dict[str, Any]:
    """Return a clean, zero-PII declarative suite manifest template for G4 Wave-5.1 evaluation."""
    return {
        "suite_name": "CTU_P_Wave51_Sealed_Clinical_Gate",
        "tracks": {
            "10X": {
                "model_label": "nx_r3gan_swd_10x_v51",
                "mode": "unpaired",
                "pred_npy": "preds_10x_v51.npy",
                "real_npy": "real_10x_he.npy",
                "pred_tho_npy": "real_10x_tho.npy",
                "pred_feats": "feats_10x_v51_phikonv2.npy",
                "real_feats": "feats_10x_real_phikonv2.npy",
                "baseline_feats": "feats_10x_base_phikonv2.npy",
                "train_feats": "feats_10x_train_phikonv2.npy",
                "pred_patients": "patients_10x_pred.json",
                "real_patients": "patients_10x_real.json",
            },
            "4X": {
                "model_label": "nx_r3gan_swd_4x_v51_fd",
                "mode": "unpaired",
                "pred_npy": "preds_4x_v51_fd.npy",
                "real_npy": "real_4x_he.npy",
                "pred_tho_npy": "real_4x_tho.npy",
                "pred_feats": "feats_4x_v51_fd_phikonv2.npy",
                "real_feats": "feats_4x_real_phikonv2.npy",
                "baseline_feats": "feats_4x_base_phikonv2.npy",
            },
            "SR_25X": {
                "model_label": "sr_r3gan_swd_25x_v31",
                "mode": "paired",
                "run_sr_metrics": True,
                "pred_npy": "preds_sr_25x_v31.npy",
                "real_npy": "teacher_10x_ref.npy",
                "pred_4x_npy": "preds_4x_champ_aligned.npy",
                "pred_feats": "feats_sr_25x_v31_phikonv2.npy",
                "real_feats": "feats_10x_real_phikonv2.npy",
            },
            "LIVE_VIEW_STUDENT": {
                "model_label": "micro_webgpu_10x_v1",
                "mode": "paired",
                "pred_npy": "preds_micro_webgpu_10x.npy",
                "real_npy": "teacher_10x_ref.npy",
                "external_metrics": {"fps": 60.0, "fp16_safe": True, "onnx_size_kb": 329.0},
            },
        },
        "cross_mag_continuity": {
            "calib_4x": "cmcc_calib_4x.png",
            "calib_10x": "cmcc_calib_10x.png",
            "calib_sr": "cmcc_calib_sr.png",
            "eval_4x": "cmcc_eval_4x.png",
            "eval_10x": "cmcc_eval_10x.png",
            "eval_sr": "cmcc_eval_sr.png",
            "out_webgl2_json": "cmcc_webgl2_profile.json",
        },
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified CTU_P Master Suite & Clinical Diagnostic Gate Runner (4 tracks + CMCC-v3)."
    )
    p.add_argument("--manifest", type=Path, default=None, help="Path to JSON suite manifest.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for CLINICAL_GATE_VERDICT.{json,md}.")
    p.add_argument("--out-json", type=Path, default=None, help="Explicit path for verdict JSON.")
    p.add_argument("--out-md", type=Path, default=None, help="Explicit path for verdict Markdown.")
    p.add_argument("--out-webgl2-json", type=Path, default=None, help="Explicit output path for CMCC-v3 WebGL2 JSON.")
    p.add_argument("--workspace-root", type=Path, default=None, help="Optional allowed root for path containment.")
    p.add_argument(
        "--required-tracks",
        type=str,
        default=",".join(DEFAULT_REQUIRED_TRACKS),
        help="Comma-separated required tracks (default: 10X,4X,SR_25X,LIVE_VIEW_STUDENT).",
    )
    p.add_argument("--require-cross-mag", action="store_true", help="Fail suite if cross_mag_continuity is absent.")
    p.add_argument("--max-images", type=int, default=0, help="Cap evaluated images per track (0 = all).")
    p.add_argument("--n-boot", type=int, default=1000, help="Bootstrap iterations for KID & paired ΔKID CIs.")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    p.add_argument("--strict-exit", action="store_true", help="Exit with code 2 unless verdict == PASS_CLINICAL_STUDIO.")
    p.add_argument("--print-sample-manifest", action="store_true", help="Print a sample suite manifest JSON and exit.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.print_sample_manifest:
        print(json.dumps(sample_wave5_manifest_template(), indent=2))
        return 0
    if args.manifest is None:
        raise SystemExit("ERROR: --manifest is required (or pass --print-sample-manifest).")

    manifest_path = args.manifest.resolve()
    suite_cfg = json.loads(manifest_path.read_text(encoding="utf-8"))
    req_tracks = [t.strip() for t in str(args.required_tracks).split(",") if t.strip()]

    out_dir = args.out_dir
    out_json = args.out_json or (out_dir / "CLINICAL_GATE_VERDICT.json" if out_dir is not None else None)
    out_md = args.out_md or (out_dir / "CLINICAL_GATE_VERDICT.md" if out_dir is not None else None)
    out_webgl2 = args.out_webgl2_json or (
        out_dir / "cmcc_webgl2_profile.json"
        if (out_dir is not None and isinstance(suite_cfg.get("cross_mag_continuity"), Mapping))
        else None
    )

    verdict_doc = run_clinical_suite_gate(
        suite_cfg,
        base_dir=manifest_path.parent,
        workspace_root=args.workspace_root,
        required_tracks=req_tracks,
        require_cross_mag=bool(args.require_cross_mag),
        out_webgl2_json=out_webgl2,
        max_images=int(args.max_images),
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )

    md_text = format_master_verdict_markdown(verdict_doc)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(verdict_doc, indent=2), encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    if args.strict_exit and verdict_doc["verdict"] != VERDICT_PASS:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

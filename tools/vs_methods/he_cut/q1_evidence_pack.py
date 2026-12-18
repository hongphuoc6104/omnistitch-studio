"""CLAIM-2024 / Nature BME Q1 Scientific Evidence Packager for CTU_P Virtual H&E.

Automates publication-ready biostatistical evaluation and vector figure generation
aligned with ``CARBON_NBLM_Q1_PAPER_BLUEPRINT.md`` (``GAP-GPU-01..05``, Main Tables
1–4, Figures 3–5) with zero heavy plotting dependencies (pure Python/NumPy/stdlib):

1. **Zero-Leakage Patient-Clustered Conformal Risk Control & Selective Risk–Coverage**:
   - Calibrates deferral threshold ``tau_hat`` strictly on held-out ``val`` patients via
     ``tt_boost.calibrate_patient_conformal_threshold`` while enforcing strict ``LAW-01``
     patient disjointness (``val_patients ∩ test_patients == ∅``).
   - Evaluates unseen ``test`` cohorts at fixed ``tau_hat`` and across swept coverages:
     exact tie-averaged ``AURC``, ``Oracle-AURC``, ``E-AURC``, Top-5%/10%/15%/20%
     uncertainty-filtered risk reduction (``%``), Spearman rank correlation, and
     high-error detection ``AUROC`` / ``AUPRC`` (plus multi-signal ablation comparison).
2. **Hierarchical Ablation Delta Tables (JSON + Markdown + LaTeX ``booktabs``)**:
   - Computes unbiased inter-patient ``patient_cluster_kid_ci`` (``t_{C-1}`` 95% CI) and
     paired patient-clustered ``ΔKID`` (``_patient_cluster_paired_kid_delta_ci``) across
     hierarchical model generations (``4X``, ``10X``, ``SR_25X``, ``EDGE_DISTILL``),
     or ingests pre-computed JSON metrics cleanly.
   - Exports escaped LaTeX ``booktabs`` tables with CLAIM-2024 zero-overclaiming notes
     (*"chemical H&E reference standard"*, *"internal held-out test set"*).
3. **Publication-Grade Pure-Python Vector SVG Figures (300-DPI Print Proportions)**:
   - Okabe–Ito colorblind-safe vector SVGs (``183 mm`` full-width Q1 journal format):
     ``render_cross_frc_svg``, ``render_risk_coverage_svg``, and ``render_ablation_delta_svg``.

CLI example::

    python3 -m tools.vs_methods.he_cut.q1_evidence_pack \\
        --config /path/to/q1_pack_config.json \\
        --out-dir /path/to/q1_evidence_out
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape as _xml_escape

import numpy as np

from .downstream_parity import VALID_IMAGE_EXTS
from .suite_gate_runner import (
    _align_baseline_features,
    _load_feature_array,
    _load_optional_string_list,
    _normalize_patient_token,
    _patient_cluster_paired_kid_delta_ci,
    _resolve_contained_path,
)
from .tt_boost import calibrate_patient_conformal_threshold

SCHEMA_VERSION = "ctup_q1_evidence_pack_v1"
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _svg_attr(text: Any) -> str:
    """XML-escape text for double/single-quoted SVG attributes (prevents XSS/attribute injection)."""
    return _xml_escape(str(text), {'"': "&quot;", "'": "&apos;"})


def _sanitize_hex_color(color: Any, fallback: str = "#0072B2") -> str:
    """Strictly validate hex color ``#RRGGBB`` (rejects SVG attribute injection payloads)."""
    s = str(color).strip()
    return s if _HEX_COLOR_RE.match(s) else fallback


def _require_finite_1d(vals: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} must be non-empty and contain only finite numbers")
    return arr


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv

# Okabe-Ito colorblind-safe publication palette (Nature BME / Nature Methods standard)
OKABE_ITO_PALETTE: Tuple[str, ...] = (
    "#0072B2",  # Blue (Primary / Champion)
    "#D55E00",  # Vermilion (Baseline / Alert)
    "#009E73",  # Bluish green (Verified Pass / Gain)
    "#CC79A7",  # Reddish purple (Secondary ablation)
    "#E69F00",  # Orange (Highlight / Threshold)
    "#56B4E9",  # Sky blue (Auxiliary)
    "#000000",  # Black (Oracle / Reference)
)


# =============================================================================
# 1. Pure-NumPy Rank, Spearman, AUROC / AUPRC & Tie-Safe Selective Risk Helpers
# =============================================================================
def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based mid-ranks with exact tie averaging (pure NumPy, zero scipy)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_r = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def compute_spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation coefficient in ``[-1, 1]``."""
    ax = np.asarray(x, dtype=np.float64).reshape(-1)
    ay = np.asarray(y, dtype=np.float64).reshape(-1)
    if ax.size != ay.size or ax.size < 2:
        return 0.0
    if not (bool(np.isfinite(ax).all()) and bool(np.isfinite(ay).all())):
        raise ValueError("compute_spearman_corr inputs must contain only finite numbers")
    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(dx, dy)) / denom, -1.0, 1.0))


def compute_binary_roc_auroc_auprc(
    scores: Sequence[float],
    labels: Sequence[Union[bool, int]],
    *,
    max_curve_points: int = 128,
) -> Dict[str, Any]:
    """Exact tie-aware Mann-Whitney AUROC, step AUPRC, and ROC curve points (pure NumPy)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1) != 0
    if s.size != y.size or s.size == 0:
        raise ValueError("scores and labels must be non-empty arrays of equal length")
    if not bool(np.isfinite(s).all()):
        raise ValueError("scores must contain only finite numbers")
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {
            "applicable": False,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": None,
            "auprc": None,
            "roc_fpr": [0.0, 1.0],
            "roc_tpr": [0.0, 1.0],
        }

    # Exact tie-aware AUROC via Mann-Whitney rank sum
    ranks = _average_ranks(s)
    rank_sum_pos = float(np.sum(ranks[y]))
    auroc = (rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))) / float(n_pos * n_neg)
    auroc = float(np.clip(auroc, 0.0, 1.0))

    # Build exact unique-threshold ROC & PR curves (descending score order)
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order].astype(np.int64)
    # Find last index of each distinct score group so tied scores step together
    distinct_idx = np.flatnonzero(np.diff(s_desc) != 0)
    group_ends = np.concatenate([distinct_idx, np.asarray([s_desc.size - 1], dtype=np.int64)])

    tps = np.cumsum(y_desc)[group_ends].astype(np.float64)
    fps = (group_ends + 1).astype(np.float64) - tps
    tpr = np.concatenate([[0.0], tps / float(n_pos)])
    fpr = np.concatenate([[0.0], fps / float(n_neg)])

    # Exact step Average Precision (AUPRC)
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / float(n_pos)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    auprc = float(np.sum((rec - rec_prev) * prec))

    # Downsample ROC curve evenly for compact JSON/SVG serialization while preserving endpoints
    if fpr.size > max_curve_points:
        pick = np.unique(np.round(np.linspace(0, fpr.size - 1, max_curve_points)).astype(np.int64))
        fpr_out = [round(float(v), 5) for v in fpr[pick]]
        tpr_out = [round(float(v), 5) for v in tpr[pick]]
    else:
        fpr_out = [round(float(v), 5) for v in fpr]
        tpr_out = [round(float(v), 5) for v in tpr]

    return {
        "applicable": True,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": round(auroc, 5),
        "auprc": round(float(np.clip(auprc, 0.0, 1.0)), 5),
        "roc_fpr": fpr_out,
        "roc_tpr": tpr_out,
    }


def compute_selective_risk_coverage_curve(
    scores: Sequence[float],
    errors: Sequence[float],
    *,
    filter_top_fracs: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    max_curve_points: int = 101,
) -> Dict[str, Any]:
    """Compute tie-averaged Selective Risk-Coverage curve, AURC, Oracle-AURC, and E-AURC.

    Lower ``score`` means lower uncertainty (accepted first). Tied scores are averaged
    within each tie group before computing cumulative risks so arbitrary tie ordering
    never biases ``AURC`` or Top-k% filtering estimates.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    e = np.asarray(errors, dtype=np.float64).reshape(-1)
    if s.size != e.size or s.size < 2:
        raise ValueError(f"scores and errors must have equal length >= 2, got ({s.size}, {e.size})")
    if not (bool(np.isfinite(s).all()) and bool(np.isfinite(e).all())):
        raise ValueError("scores and errors must contain only finite numbers")
    if float(np.min(e)) < 0.0:
        raise ValueError(f"errors must be non-negative in Selective Risk-Coverage, got min={float(np.min(e))}")

    n = int(s.size)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    e_sorted = e[order].copy()

    # Exact tie-averaging within identical uncertainty score groups
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            e_sorted[i:j] = float(np.mean(e_sorted[i:j]))
        i = j

    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / float(n)
    sel_risks = np.cumsum(e_sorted) / ks

    # Oracle lower bound: sort directly by true error ascending
    e_oracle = np.sort(e)
    oracle_risks = np.cumsum(e_oracle) / ks
    baseline_risk = float(np.mean(e))

    aurc = float(np.mean(sel_risks))
    oracle_aurc = float(np.mean(oracle_risks))
    e_aurc = max(0.0, aurc - oracle_aurc)
    norm_e_aurc = e_aurc / max(baseline_risk - oracle_aurc, 1e-12) if baseline_risk > oracle_aurc + 1e-12 else 0.0

    # Top-p% deferral error reduction table (filter highest-uncertainty p% tiles)
    filtering: Dict[str, Dict[str, float]] = {}
    for frac in filter_top_fracs:
        f = float(np.clip(frac, 0.0, 0.95))
        keep_k = max(1, int(round((1.0 - f) * n)))
        keep_k = min(n, keep_k)
        acc_risk = float(sel_risks[keep_k - 1])
        oracle_at_k = float(oracle_risks[keep_k - 1])
        rel_red_pct = (
            (baseline_risk - acc_risk) / max(abs(baseline_risk), 1e-12) * 100.0
            if baseline_risk > 1e-12
            else 0.0
        )
        oracle_red_pct = (
            (baseline_risk - oracle_at_k) / max(abs(baseline_risk), 1e-12) * 100.0
            if baseline_risk > 1e-12
            else 0.0
        )
        key = f"filter_top_{int(round(f * 100.0))}pct"
        filtering[key] = {
            "defer_frac": round(1.0 - float(keep_k) / float(n), 5),
            "coverage": round(float(keep_k) / float(n), 5),
            "n_accepted": int(keep_k),
            "accepted_mean_error": round(acc_risk, 6),
            "baseline_mean_error": round(baseline_risk, 6),
            "risk_reduction_pct": round(rel_red_pct, 3),
            "oracle_risk_reduction_pct": round(oracle_red_pct, 3),
        }

    # Compact evenly spaced curve representation for JSON & vector SVG plotting
    if n > max_curve_points:
        pick = np.unique(np.round(np.linspace(0, n - 1, max_curve_points)).astype(np.int64))
    else:
        pick = np.arange(n, dtype=np.int64)

    return {
        "n_samples": n,
        "aurc_method": "discrete_geifman_el_yaniv_mean",
        "baseline_mean_error": round(baseline_risk, 6),
        "aurc": round(aurc, 6),
        "oracle_aurc": round(oracle_aurc, 6),
        "e_aurc": round(e_aurc, 6),
        "normalized_e_aurc": round(float(norm_e_aurc), 5),
        "filtering_summary": filtering,
        "curve": {
            "coverage": [round(float(v), 5) for v in coverages[pick]],
            "selective_risk": [round(float(v), 6) for v in sel_risks[pick]],
            "oracle_risk": [round(float(v), 6) for v in oracle_risks[pick]],
        },
    }


# =============================================================================
# 2. Zero-Leakage Patient-Clustered Conformal Calibration -> Test Evaluation
# =============================================================================
def _group_by_patient(
    scores: np.ndarray,
    errors: np.ndarray,
    patients: Sequence[str],
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    p_arr = np.asarray([_normalize_patient_token(p) for p in patients])
    uniq = sorted(set(p_arr.tolist()))
    p_scores: List[np.ndarray] = []
    p_errors: List[np.ndarray] = []
    for uid in uniq:
        sel = p_arr == uid
        p_scores.append(scores[sel])
        p_errors.append(errors[sel])
    return uniq, p_scores, p_errors


def evaluate_conformal_risk_coverage(
    *,
    val_scores: Sequence[float],
    val_errors: Sequence[float],
    val_patients: Sequence[Any],
    test_scores: Sequence[float],
    test_errors: Sequence[float],
    test_patients: Sequence[Any],
    alpha_cluster: float = 0.20,
    loss_bound: float = 1.0,
    filter_top_fracs: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    high_error_quantile: float = 0.90,
    signal_name: str = "S_halluc_hybrid",
) -> Dict[str, Any]:
    """Calibrate Conformal threshold ``tau_hat`` strictly on ``val`` and audit on disjoint ``test``.

    Enforces ``LAW-01`` zero-leakage patient disjointness: raises ``ValueError`` if ANY
    patient ID overlaps between ``val_patients`` and ``test_patients``.
    """
    vs = np.asarray(val_scores, dtype=np.float64).reshape(-1)
    ve = np.asarray(val_errors, dtype=np.float64).reshape(-1)
    ts = np.asarray(test_scores, dtype=np.float64).reshape(-1)
    te = np.asarray(test_errors, dtype=np.float64).reshape(-1)

    if vs.size == 0 or vs.size != ve.size or len(val_patients) != vs.size:
        raise ValueError("val_scores, val_errors, and val_patients must be non-empty and equal length")
    if ts.size == 0 or ts.size != te.size or len(test_patients) != ts.size:
        raise ValueError("test_scores, test_errors, and test_patients must be non-empty and equal length")
    if not (
        bool(np.isfinite(vs).all())
        and bool(np.isfinite(ve).all())
        and bool(np.isfinite(ts).all())
        and bool(np.isfinite(te).all())
    ):
        raise ValueError("Non-finite values detected in val/test Conformal scores or errors")
    if float(loss_bound) <= 0.0 or not math.isfinite(float(loss_bound)):
        raise ValueError(f"loss_bound must be finite and > 0, got {loss_bound}")
    if float(np.min(ve)) < 0.0 or float(np.min(te)) < 0.0:
        raise ValueError(
            f"val_errors and test_errors must be non-negative "
            f"(val_min={float(np.min(ve))}, test_min={float(np.min(te))})"
        )

    val_uids, val_p_scores, val_p_errors = _group_by_patient(vs, ve, [str(p) for p in val_patients])
    test_uids, test_p_scores, test_p_errors = _group_by_patient(ts, te, [str(p) for p in test_patients])

    # Strict LAW-01 patient-disjointness zero-leakage assertion
    overlap = sorted(set(val_uids) & set(test_uids))
    if overlap:
        raise ValueError(
            f"LAW-01 patient leakage detected between val and test cohorts: overlap={overlap[:5]}"
        )

    # 1. Calibrate tau_hat strictly on validation cohort (zero test feedback!)
    cal = calibrate_patient_conformal_threshold(
        val_p_scores,
        val_p_errors,
        alpha_cluster=float(alpha_cluster),
        loss_bound=float(loss_bound),
    )
    tau_hat = float(cal["tau_hat"])

    # 2. Apply fixed val-calibrated tau_hat to unseen test cohort (Q1-HO-02: infeasible CRC defers 100%)
    cal_feasible = bool(cal.get("feasible", False))
    acc_mask = (ts <= tau_hat) if cal_feasible else np.zeros(ts.size, dtype=bool)
    n_test = int(ts.size)
    n_acc = int(np.sum(acc_mask))
    n_def = n_test - n_acc
    test_cov = float(n_acc) / float(n_test)
    test_def_rate = float(n_def) / float(n_test)

    te_clipped = np.clip(te, 0.0, float(loss_bound))
    test_baseline_err = float(np.mean(te))
    test_acc_cond_err: Optional[float] = float(np.mean(te[acc_mask])) if n_acc > 0 else None
    test_def_cond_err: Optional[float] = float(np.mean(te[~acc_mask])) if n_def > 0 else None
    if test_acc_cond_err is None:
        test_err_red_pct: Optional[float] = None
    elif test_baseline_err > 1e-12:
        test_err_red_pct = (test_baseline_err - test_acc_cond_err) / max(abs(test_baseline_err), 1e-12) * 100.0
    else:
        test_err_red_pct = 0.0

    # Patient-equalized test accepted risk matching Angelopoulos CRC objective
    per_pat_test_risk: List[float] = []
    per_pat_test_def: List[float] = []
    for ps_arr, pe_arr in zip(test_p_scores, test_p_errors):
        p_acc = (ps_arr <= tau_hat) if cal_feasible else np.zeros(ps_arr.size, dtype=bool)
        pe_c = np.clip(pe_arr, 0.0, float(loss_bound))
        per_pat_test_risk.append(float(np.mean(np.where(p_acc, pe_c, 0.0))))
        per_pat_test_def.append(float(np.mean(~p_acc)))
    test_cluster_risk = float(np.mean(per_pat_test_risk))
    test_cluster_def = float(np.mean(per_pat_test_def))

    # 3. Selective Risk-Coverage curve + AURC / E-AURC + Top-k% filtering on test
    rc_test = compute_selective_risk_coverage_curve(ts, te, filter_top_fracs=filter_top_fracs)
    rc_val = compute_selective_risk_coverage_curve(vs, ve, filter_top_fracs=filter_top_fracs)

    # 4. High-error hallucination detection AUROC / AUPRC & Spearman rank correlation
    err_thr = float(np.quantile(te, float(np.clip(high_error_quantile, 0.50, 0.99))))
    high_err_labels = te >= err_thr
    if int(np.sum(high_err_labels)) == n_test:
        high_err_labels = te > err_thr
    det_metrics = compute_binary_roc_auroc_auprc(ts, high_err_labels)
    spearman_rho = compute_spearman_corr(ts, te)

    return {
        "signal_name": str(signal_name),
        "zero_leakage_verified": True,
        "n_val_patients": len(val_uids),
        "n_test_patients": len(test_uids),
        "n_val_samples": int(vs.size),
        "n_test_samples": n_test,
        "calibration_val": cal,
        "test_at_tau_hat": {
            "tau_hat": round(tau_hat, 6),
            "feasible": cal_feasible,
            "coverage": round(test_cov, 5),
            "deferral_rate": round(test_def_rate, 5),
            "patient_cluster_deferral_rate": round(test_cluster_def, 5),
            "n_accepted": n_acc,
            "n_deferred": n_def,
            "baseline_mean_error": round(test_baseline_err, 6),
            "accepted_mean_error": round(test_acc_cond_err, 6) if test_acc_cond_err is not None else None,
            "deferred_mean_error": round(test_def_cond_err, 6) if test_def_cond_err is not None else None,
            "error_reduction_pct": round(test_err_red_pct, 3) if test_err_red_pct is not None else None,
            "empirical_cluster_risk": round(test_cluster_risk, 6),
            "empirical_cluster_risk_within_alpha": bool(cal_feasible and (test_cluster_risk <= float(alpha_cluster) + 1e-9)),
            "mean_clipped_loss": round(float(np.mean(np.where(acc_mask, te_clipped, 0.0))), 6),
        },
        "risk_coverage_test": rc_test,
        "risk_coverage_val": rc_val,
        "high_error_detection_test": {
            "high_error_quantile": float(high_error_quantile),
            "error_threshold": round(err_thr, 6),
            "spearman_rho": round(spearman_rho, 5),
            **det_metrics,
        },
    }


def evaluate_uncertainty_signal_ablation(
    *,
    val_signals: Mapping[str, Sequence[float]],
    val_errors: Sequence[float],
    val_patients: Sequence[Any],
    test_signals: Mapping[str, Sequence[float]],
    test_errors: Sequence[float],
    test_patients: Sequence[Any],
    alpha_cluster: float = 0.20,
    loss_bound: float = 1.0,
) -> Dict[str, Dict[str, Any]]:
    """Compare multiple uncertainty signals (e.g. Hybrid S_halluc vs C4-OD vs Off-Cone vs AQuA-Lite)."""
    out: Dict[str, Dict[str, Any]] = {}
    for sig_name, v_sc in val_signals.items():
        if sig_name not in test_signals:
            raise ValueError(f"Uncertainty signal {sig_name!r} present in val_signals but missing in test_signals")
        out[str(sig_name)] = evaluate_conformal_risk_coverage(
            val_scores=v_sc,
            val_errors=val_errors,
            val_patients=val_patients,
            test_scores=test_signals[sig_name],
            test_errors=test_errors,
            test_patients=test_patients,
            alpha_cluster=alpha_cluster,
            loss_bound=loss_bound,
            signal_name=str(sig_name),
        )
    return out


# =============================================================================
# 3. Hierarchical Ablation Delta Table (Patient-Cluster KID + Paired ΔKID + LaTeX)
# =============================================================================
_LATEX_ESCAPE_MAP: Dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(k) for k in _LATEX_ESCAPE_MAP))


def _latex_escape(text: Any) -> str:
    """Single-pass LaTeX escaper (zero double-escaping, collapses newlines cleanly)."""
    cleaned = re.sub(r"[\r\n]+", " ", str(text)).strip()
    return _LATEX_ESCAPE_RE.sub(lambda m: _LATEX_ESCAPE_MAP[m.group(0)], cleaned)


def _sanitize_latex_label(label: Any) -> str:
    """Restrict LaTeX ``\\label{...}`` identifier strictly to pdflatex-safe characters."""
    s = re.sub(r"[^a-zA-Z0-9:_-]+", "_", str(label)).strip("_")
    return s or "tab:ablation"


def _md_cell_escape(text: Any) -> str:
    """Escape Markdown table cell delimiters (pipes, backticks, newlines)."""
    s = re.sub(r"[\r\n]+", " ", str(text)).strip()
    return s.replace("|", r"\|").replace("`", "'")


_NESTED_GATE_REPORT_KEYS = (
    "tournament_kid",
    "stain_safety",
    "unpaired_manifold_parity",
    "topology_parity",
    "rbc_eosin_parity",
    "sr_metrics",
    "external_metrics",
)

_NUMERIC_AUX_KEYS: Tuple[str, ...] = (
    "tissue_lap_var_ratio",
    "cp_precision",
    "cp_coverage",
    "auth_pct",
    "uot_sinkhorn_divergence",
    "betti1_glass_artifact",
    "false_purple_rbc_frac",
    "frc_sr_band_auc",
    "frc_hf_halluc_excess",
    "squirrel_rsp_4x",
    "psnr_db",
    "gmacs_384",
    "fp16_size_kb",
    "fps",
)


def flatten_clinical_gate_track_report(
    rep: Mapping[str, Any],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Adapt a nested ``CLINICAL_GATE_VERDICT.json['track_reports'][T]`` report into flat ablation fields (Q1-HO-01)."""
    flat: Dict[str, Any] = {}

    # 1. Nested Tournament KID (prefer Phikon-v2 primary backbone)
    t_kid = rep.get("tournament_kid")
    if isinstance(t_kid, Mapping):
        pk = t_kid.get("phikon_v2")
        if not isinstance(pk, Mapping):
            pk = next((v for v in t_kid.values() if isinstance(v, Mapping) and "kid" in v), None)
        if isinstance(pk, Mapping):
            for k in ("kid", "ci_low", "ci_high", "c_eff", "df", "ci_method"):
                if pk.get(k) is not None:
                    flat[k] = pk[k]
            p_delta = pk.get("paired_delta_vs_baseline")
            if isinstance(p_delta, Mapping) and p_delta.get("delta") is not None:
                flat["delta_vs_base"] = dict(p_delta)

    # 2. Nested Stain Safety
    ss = rep.get("stain_safety")
    if isinstance(ss, Mapping) and ss.get("tissue_lap_var_ratio") is not None:
        flat["tissue_lap_var_ratio"] = ss["tissue_lap_var_ratio"]

    # 3. Nested Unpaired Manifold Parity (Horvitz-Thompson CP-PRDC + Auth + Debiased UOT)
    ump = rep.get("unpaired_manifold_parity")
    if isinstance(ump, Mapping):
        for k in ("cp_precision", "cp_coverage", "auth_pct", "uot_sinkhorn_divergence"):
            if ump.get(k) is not None:
                flat[k] = ump[k]

    # 4. Nested Planar Betti-1 Topology
    topo = rep.get("topology_parity")
    if isinstance(topo, Mapping) and topo.get("betti1_glass_artifact_mean_pred") is not None:
        flat["betti1_glass_artifact"] = topo["betti1_glass_artifact_mean_pred"]

    # 5. Nested HC-04 RBC Eosin Fidelity
    rbc = rep.get("rbc_eosin_parity")
    if isinstance(rbc, Mapping) and rbc.get("false_purple_rbc_frac") is not None:
        flat["false_purple_rbc_frac"] = rbc["false_purple_rbc_frac"]

    # 6. Nested SR Metrics
    srm = rep.get("sr_metrics")
    if isinstance(srm, Mapping):
        for k in ("frc_sr_band_auc", "frc_hf_halluc_excess", "squirrel_rsp_4x", "psnr_db"):
            if srm.get(k) is not None:
                flat[k] = srm[k]

    # 7. External Metrics (FPS, compute footprint, and fallback metric slots)
    ext = rep.get("external_metrics")
    if isinstance(ext, Mapping):
        if "kid" not in flat and ext.get("kid_phikon_v2") is not None:
            flat["kid"] = ext["kid_phikon_v2"]
        for k in (
            "fps",
            "gmacs_384",
            "fp16_size_kb",
            "psnr_db",
            "frc_sr_band_auc",
            "frc_hf_halluc_excess",
            "squirrel_rsp_4x",
            "cp_precision",
            "cp_coverage",
            "auth_pct",
            "uot_sinkhorn_divergence",
        ):
            if k not in flat and ext.get(k) is not None:
                flat[k] = ext[k]

    # 8. Preserve explicit top-level / flat keys (caller overrides always win)
    for k, v in rep.items():
        if k not in _NESTED_GATE_REPORT_KEYS and v is not None:
            flat[k] = v

    if name is not None:
        flat["name"] = str(name)
    elif not flat.get("name"):
        flat["name"] = str(rep.get("model_label") or rep.get("profile") or "track_stage")
    if description is not None:
        flat["description"] = str(description)
    return flat


def _validate_delta_mapping(d_obj: Mapping[str, Any], label: str) -> Dict[str, Any]:
    out = dict(d_obj)
    if "delta" in out and out["delta"] is not None:
        out["delta"] = round(_require_finite_float(out["delta"], f"{label}.delta"), 6)
    for bound_k in ("ci_low", "ci_high"):
        if bound_k in out and out[bound_k] is not None:
            out[bound_k] = round(_require_finite_float(out[bound_k], f"{label}.{bound_k}"), 6)
    return out


def build_hierarchical_ablation_table(
    stages: Sequence[Mapping[str, Any]],
    *,
    table_title: str = "Hierarchical Ablation Study",
    track_label: str = "4X",
    real_feats: Optional[Union[np.ndarray, str, Path]] = None,
    real_patients: Optional[Union[Sequence[Any], str, Path]] = None,
    paired_domains: bool = False,
    n_boot: int = 1000,
    seed: int = 2026,
    base_dir: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a hierarchical ablation ladder with patient-clustered KID CIs & paired ΔKID deltas.

    Each stage dict supports:
    - Live feature evaluation: ``pred_feats``, optional ``pred_patients`` / ``pred_sample_ids``
      (evaluated against shared ``real_feats`` via ``patient_cluster_kid_ci`` and paired
      ``_patient_cluster_paired_kid_delta_ci`` vs both the anchor baseline and previous rung), OR
    - Nested ``CLINICAL_GATE_VERDICT.json`` / ``suite_gate_runner`` track reports (passed directly,
      under ``track_report``, or referenced via ``clinical_gate_verdict_json`` + ``track``), OR
    - Pre-computed verified flat metrics: ``kid``, ``ci_low``, ``ci_high``, ``delta_vs_base``,
      ``delta_vs_prev``, ``significant_vs_base``, ``tissue_lap_var_ratio``, ``cp_precision``,
      ``cp_coverage``, ``betti1_glass_artifact``, ``verdict``, etc.
    """
    if not stages:
        raise ValueError("stages must be a non-empty sequence")

    def _resolve_opt(val: Any) -> Any:
        if val is None or isinstance(val, np.ndarray):
            return val
        if isinstance(val, (str, Path)):
            return _resolve_contained_path(val, base_dir=base_dir, workspace_root=workspace_root)
        return val

    # Q1-HO-01: Normalize/flatten any nested CLINICAL_GATE_VERDICT / track_report stage entries upfront
    norm_stages: List[Dict[str, Any]] = []
    for raw_st in stages:
        st_d: Dict[str, Any] = dict(raw_st)
        verdict_json_ref = st_d.get("clinical_gate_verdict_json")
        if verdict_json_ref is not None:
            vp = _resolve_contained_path(verdict_json_ref, base_dir=base_dir, workspace_root=workspace_root)
            vdoc = json.loads(vp.read_text(encoding="utf-8"))
            if not isinstance(vdoc, Mapping):
                raise ValueError(f"clinical_gate_verdict_json must be a JSON object: {vp.name}")
            track_reports = vdoc.get("track_reports")
            if isinstance(track_reports, Mapping):
                t_key = str(st_d.get("track") or track_label).strip()
                rep_obj = track_reports.get(t_key)
                if rep_obj is None:
                    t_up = t_key.upper()
                    rep_obj = next(
                        (rv for rk, rv in track_reports.items() if str(rk).strip().upper() == t_up),
                        None,
                    )
                if not isinstance(rep_obj, Mapping):
                    raise ValueError(
                        f"Track {t_key!r} not found in {vp.name}['track_reports'] (keys={sorted(track_reports.keys())})"
                    )
            else:
                rep_obj = vdoc
            flat_rep = flatten_clinical_gate_track_report(rep_obj)
            # Explicit overrides on the stage dict take precedence over loaded report
            merged = {**flat_rep, **{k: v for k, v in st_d.items() if k not in ("clinical_gate_verdict_json", "track") and v is not None}}
            st_d = merged
        elif isinstance(st_d.get("track_report"), Mapping):
            flat_rep = flatten_clinical_gate_track_report(st_d["track_report"])
            merged = {**flat_rep, **{k: v for k, v in st_d.items() if k != "track_report" and v is not None}}
            st_d = merged
        elif any(k in st_d for k in _NESTED_GATE_REPORT_KEYS):
            st_d = flatten_clinical_gate_track_report(st_d)
        norm_stages.append(st_d)

    fr_shared: Optional[np.ndarray] = None
    pids_r_shared: Optional[List[str]] = None
    if real_feats is not None:
        fr_shared = _load_feature_array(_resolve_opt(real_feats))
        pids_r_shared = _load_optional_string_list(
            _resolve_opt(real_patients), expected_len=fr_shared.shape[0], anonymize_patient=True
        )

    # Pre-scan stages for explicit baseline anchor (defaulting to stage 0 if none marked)
    anchor_idx = 0
    for i_s, st_s in enumerate(norm_stages):
        if bool(st_s.get("is_baseline", False)):
            anchor_idx = i_s
            break

    anchor_st = norm_stages[anchor_idx]
    anchor_feats: Optional[np.ndarray] = None
    anchor_pids: Optional[List[str]] = None
    anchor_sids: Optional[List[str]] = None
    anchor_kid: Optional[float] = None

    anchor_pf_src = _resolve_opt(anchor_st.get("pred_feats"))
    if anchor_pf_src is not None:
        anchor_feats = _load_feature_array(anchor_pf_src)
        anchor_pids = _load_optional_string_list(
            _resolve_opt(anchor_st.get("pred_patients")),
            expected_len=anchor_feats.shape[0],
            anonymize_patient=True,
        )
        anchor_sids = _load_optional_string_list(
            _resolve_opt(anchor_st.get("pred_sample_ids")),
            expected_len=anchor_feats.shape[0],
            anonymize_patient=False,
        )
    elif anchor_st.get("kid") is not None:
        anchor_kid = _require_finite_float(anchor_st["kid"], f"stages[{anchor_idx}].kid")

    rows: List[Dict[str, Any]] = []
    prev_feats: Optional[np.ndarray] = None
    prev_pids: Optional[List[str]] = None
    prev_sids: Optional[List[str]] = None
    prev_kid: Optional[float] = None

    for idx, st in enumerate(norm_stages):
        name = str(st.get("name", f"stage_{idx + 1}"))
        desc = str(st.get("description", ""))
        row: Dict[str, Any] = {
            "order": idx + 1,
            "name": name,
            "description": desc,
            "is_baseline": bool(idx == anchor_idx),
        }

        st_pf_src = _resolve_opt(st.get("pred_feats"))
        st_rf_src = _resolve_opt(st.get("real_feats"))
        fr_use = _load_feature_array(st_rf_src) if st_rf_src is not None else fr_shared
        pids_r_use = (
            _load_optional_string_list(
                _resolve_opt(st.get("real_patients")), expected_len=fr_use.shape[0], anonymize_patient=True
            )
            if (st.get("real_patients") is not None and fr_use is not None)
            else pids_r_shared
        )

        fp_cur: Optional[np.ndarray] = None
        pids_cur: Optional[List[str]] = None
        sids_cur: Optional[List[str]] = None

        if st_pf_src is not None and fr_use is not None:
            import torch
            from .tournament import kid_bootstrap_ci, paired_kid_delta_ci, patient_cluster_kid_ci

            fp_cur = _load_feature_array(st_pf_src)
            pids_cur = _load_optional_string_list(
                _resolve_opt(st.get("pred_patients")), expected_len=fp_cur.shape[0], anonymize_patient=True
            )
            sids_cur = _load_optional_string_list(
                _resolve_opt(st.get("pred_sample_ids")), expected_len=fp_cur.shape[0], anonymize_patient=False
            )
            use_cluster = (
                pids_cur is not None
                and pids_r_use is not None
                and len(set(pids_cur)) >= 2
                and len(set(pids_r_use)) >= 2
            )
            tp = torch.from_numpy(fp_cur)
            tr = torch.from_numpy(fr_use)
            if use_cluster:
                assert pids_cur is not None and pids_r_use is not None
                kci = patient_cluster_kid_ci(
                    tp, tr, pids_cur, pids_r_use, n_boot=int(n_boot), seed=int(seed), paired_domains=paired_domains
                )
                row["ci_method"] = "patient_cluster_lopo_t_ci"
                row["c_eff"] = int(kci["c_eff"])
                row["df"] = int(kci["df"])
            else:
                kci = kid_bootstrap_ci(tp, tr, n_boot=int(n_boot), seed=int(seed))
                row["ci_method"] = "patch_bootstrap_ci"

            row["kid"] = round(_require_finite_float(kci["kid"], f"stages[{idx}].kid"), 6)
            row["ci_low"] = round(_require_finite_float(kci["ci_low"], f"stages[{idx}].ci_low"), 6)
            row["ci_high"] = round(_require_finite_float(kci["ci_high"], f"stages[{idx}].ci_high"), 6)

            def _compute_delta(
                ref_f: np.ndarray,
                ref_pids: Optional[List[str]],
                ref_sids: Optional[List[str]],
            ) -> Dict[str, Any]:
                assert fp_cur is not None and fr_use is not None
                fb_aligned = _align_baseline_features(
                    ref_f,
                    fp_cur.shape[0],
                    pred_sample_ids=sids_cur,
                    base_sample_ids=ref_sids,
                    pred_patients=pids_cur,
                    base_patients=ref_pids,
                )
                if use_cluster:
                    assert pids_cur is not None and pids_r_use is not None
                    return _patient_cluster_paired_kid_delta_ci(
                        fp_cur,
                        fb_aligned,
                        fr_use,
                        pids_cur,
                        pids_r_use,
                        n_boot=int(n_boot),
                        seed=int(seed),
                        paired_domains=paired_domains,
                    )
                tb = torch.from_numpy(fb_aligned)
                d_raw = paired_kid_delta_ci(tp, tb, tr, n_boot=int(n_boot), seed=int(seed))
                return {
                    "ci_method": "patch_paired_bootstrap_ci",
                    "delta": round(float(d_raw["delta"]), 6),
                    "ci_low": round(float(d_raw["ci_low"]), 6),
                    "ci_high": round(float(d_raw["ci_high"]), 6),
                    "significant_better": bool(d_raw["significant_better"]),
                }

            if idx != anchor_idx and anchor_feats is not None and fp_cur.shape == anchor_feats.shape:
                row["delta_vs_base"] = _compute_delta(anchor_feats, anchor_pids, anchor_sids)
            if prev_feats is not None and fp_cur.shape == prev_feats.shape:
                row["delta_vs_prev"] = _compute_delta(prev_feats, prev_pids, prev_sids)
        else:
            # Pre-computed metrics path (Q1-HO-03: reject non-finite NaN/Inf floats!)
            if "kid" in st and st["kid"] is not None:
                row["kid"] = round(_require_finite_float(st["kid"], f"stages[{idx}].kid"), 6)
            if "ci_low" in st and st["ci_low"] is not None:
                row["ci_low"] = round(_require_finite_float(st["ci_low"], f"stages[{idx}].ci_low"), 6)
            if "ci_high" in st and st["ci_high"] is not None:
                row["ci_high"] = round(_require_finite_float(st["ci_high"], f"stages[{idx}].ci_high"), 6)
            if "c_eff" in st and st["c_eff"] is not None:
                row["c_eff"] = int(st["c_eff"])
            if "df" in st and st["df"] is not None:
                row["df"] = int(st["df"])
            if "ci_method" in st and st["ci_method"] is not None:
                row["ci_method"] = str(st["ci_method"])
            if "delta_vs_base" in st and st["delta_vs_base"] is not None:
                if isinstance(st["delta_vs_base"], Mapping):
                    row["delta_vs_base"] = _validate_delta_mapping(st["delta_vs_base"], f"stages[{idx}].delta_vs_base")
                else:
                    row["delta_vs_base"] = {
                        "delta": round(_require_finite_float(st["delta_vs_base"], f"stages[{idx}].delta_vs_base"), 6),
                        "significant_better": bool(st.get("significant_vs_base", False)),
                    }
            elif idx != anchor_idx and anchor_kid is not None and "kid" in row:
                row["delta_vs_base"] = {
                    "delta": round(float(row["kid"]) - anchor_kid, 6),
                    "significant_better": bool(st.get("significant_vs_base", False)),
                }
            if "delta_vs_prev" in st and st["delta_vs_prev"] is not None:
                if isinstance(st["delta_vs_prev"], Mapping):
                    row["delta_vs_prev"] = _validate_delta_mapping(st["delta_vs_prev"], f"stages[{idx}].delta_vs_prev")
                else:
                    row["delta_vs_prev"] = {
                        "delta": round(_require_finite_float(st["delta_vs_prev"], f"stages[{idx}].delta_vs_prev"), 6),
                        "significant_better": bool(st.get("significant_vs_prev", False)),
                    }
            elif prev_kid is not None and "kid" in row:
                row["delta_vs_prev"] = {
                    "delta": round(float(row["kid"]) - prev_kid, 6),
                    "significant_better": bool(st.get("significant_vs_prev", False)),
                }

        # Pass through auxiliary Q1 clinical metrics cleanly (strict finite check on numerics)
        for opt_k in _NUMERIC_AUX_KEYS:
            if opt_k in st and st[opt_k] is not None:
                row[opt_k] = _require_finite_float(st[opt_k], f"stages[{idx}].{opt_k}")
        if "verdict" in st and st["verdict"] is not None:
            row["verdict"] = str(st["verdict"])

        rows.append(row)
        if fp_cur is not None:
            prev_feats, prev_pids, prev_sids = fp_cur, pids_cur, sids_cur
        if "kid" in row:
            prev_kid = float(row["kid"])

    return {
        "schema_version": SCHEMA_VERSION,
        "table_title": str(table_title),
        "track_label": str(track_label),
        "n_stages": len(rows),
        "rows": rows,
    }


def render_ablation_markdown(table_doc: Mapping[str, Any]) -> str:
    """Render a hierarchical ablation table to GitHub-flavored Markdown."""
    lines: List[str] = [
        f"### {table_doc['table_title']} (`{table_doc['track_label']}`)",
        "",
        "| # | Model / Ablation Stage | KID (95% Patient-Cluster CI) ↓ | ΔKID vs Prev | ΔKID vs Base | 1:1 LapVar Ratio | CP-Prec / Cov | Betti-1 Glass | Verdict |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in table_doc.get("rows", []):
        kid_s = "—"
        if "kid" in r:
            if "ci_low" in r and "ci_high" in r:
                kid_s = f"`{r['kid']:.5f}` [`{r['ci_low']:.5f}`, `{r['ci_high']:.5f}`]"
            else:
                kid_s = f"`{r['kid']:.5f}`"

        def _fmt_delta(d_obj: Any) -> str:
            if not isinstance(d_obj, Mapping) or "delta" not in d_obj:
                return "—"
            sig = "†" if d_obj.get("significant_better") else ""
            if "ci_low" in d_obj and "ci_high" in d_obj:
                return f"`{d_obj['delta']:+.5f}`{sig} [`{d_obj['ci_low']:+.5f}`, `{d_obj['ci_high']:+.5f}`]"
            return f"`{d_obj['delta']:+.5f}`{sig}"

        lap_s = f"`{float(r['tissue_lap_var_ratio']):.3f}`" if "tissue_lap_var_ratio" in r else "—"
        if "cp_precision" in r and "cp_coverage" in r:
            prdc_s = f"`{float(r['cp_precision']):.2f}` / `{float(r['cp_coverage']):.2f}`"
        else:
            prdc_s = "—"
        b1_s = f"`{float(r['betti1_glass_artifact']):.3f}`" if "betti1_glass_artifact" in r else "—"
        v_s = f"**`{_md_cell_escape(r['verdict'])}`**" if "verdict" in r else "—"
        safe_name = _md_cell_escape(r["name"])
        safe_desc = _md_cell_escape(r["description"]) if r.get("description") else ""
        label = f"`{safe_name}`" + (f" ({safe_desc})" if safe_desc else "")
        lines.append(
            f"| {r['order']} | {label} | {kid_s} | {_fmt_delta(r.get('delta_vs_prev'))} | "
            f"{_fmt_delta(r.get('delta_vs_base'))} | {lap_s} | {prdc_s} | {b1_s} | {v_s} |"
        )
    lines.append("")
    lines.append(
        "*Note: Evaluated against the chemical H&E reference standard on the internal held-out cohort. "
        "† indicates 95% patient-clustered Student-$t_{C-1}$ paired CI strictly below zero.*"
    )
    return "\n".join(lines) + "\n"


_COMPACT_VERDICT_MAP: Dict[str, str] = {
    "PASS_CLINICAL_STUDIO": "PASS",
    "NEEDS_WAVE5_REFINEMENT": "REFINE",
    "FAIL_CLINICAL_GATE": "FAIL",
}


def _compact_verdict_latex(verdict: Any) -> str:
    raw = str(verdict).strip()
    mapped = _COMPACT_VERDICT_MAP.get(raw.upper(), raw)
    return _latex_escape(mapped)


def render_ablation_latex_booktabs(
    table_doc: Mapping[str, Any],
    *,
    label: Optional[str] = None,
) -> str:
    """Render a Q1-journal LaTeX ``booktabs`` table sized to ``\\textwidth`` (0 Overfull ``\\hbox``)."""
    title_tex = _latex_escape(table_doc.get("table_title", "Hierarchical Ablation Study"))
    track_tex = _latex_escape(table_doc.get("track_label", ""))
    lbl = _sanitize_latex_label(label or f"tab:ablation_{str(table_doc.get('track_label', 'track')).lower()}")
    rows = list(table_doc.get("rows", []))

    has_sig = any(
        (isinstance(r.get("delta_vs_base"), Mapping) and bool(r["delta_vs_base"].get("significant_better")))
        or (isinstance(r.get("delta_vs_prev"), Mapping) and bool(r["delta_vs_prev"].get("significant_better")))
        for r in rows
    )
    sig_clause = (
        r" $^\dagger$ denotes statistically significant paired improvement ($\Delta\mathrm{KID}$ 95\% CI $< 0$)."
        if has_sig
        else ""
    )

    lines: List[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{title_tex} ({track_tex}). Evaluated against the chemical H\\&E reference standard "
        r"on the internal held-out cohort with patient-clustered Student-$t_{C-1}$ 95\% confidence intervals."
        f"{sig_clause}}}",
        f"\\label{{{lbl}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{r l c c c c c c l}",
        r"\toprule",
        r"\# & Ablation Stage & $\mathrm{KID}$ [95\% CI] $\downarrow$ & $\Delta\mathrm{KID}_{\mathrm{prev}}$ & "
        r"$\Delta\mathrm{KID}_{\mathrm{base}}$ & 1:1 LapVar & CP-Prec/Cov & Betti-1 & Verdict \\",
        r"\midrule",
    ]
    for r in rows:
        name_tex = r"\texttt{" + _latex_escape(r["name"]) + "}"
        if r.get("description"):
            name_tex += f" ({_latex_escape(r['description'])})"

        if "kid" in r:
            if "ci_low" in r and "ci_high" in r:
                kid_tex = f"${r['kid']:.5f}$ $[{r['ci_low']:.5f},\\, {r['ci_high']:.5f}]$"
            else:
                kid_tex = f"${r['kid']:.5f}$"
        else:
            kid_tex = "--"

        def _tex_delta(d_obj: Any) -> str:
            if not isinstance(d_obj, Mapping) or "delta" not in d_obj:
                return "--"
            dag = r"^\dagger" if d_obj.get("significant_better") else ""
            return f"${d_obj['delta']:+.5f}{dag}$"

        lap_tex = f"${float(r['tissue_lap_var_ratio']):.3f}$" if "tissue_lap_var_ratio" in r else "--"
        if "cp_precision" in r and "cp_coverage" in r:
            prdc_tex = f"${float(r['cp_precision']):.2f} / {float(r['cp_coverage']):.2f}$"
        else:
            prdc_tex = "--"
        b1_tex = f"${float(r['betti1_glass_artifact']):.3f}$" if "betti1_glass_artifact" in r else "--"
        v_tex = _compact_verdict_latex(r["verdict"]) if "verdict" in r else "--"
        lines.append(
            f"{int(r['order'])} & {name_tex} & {kid_tex} & {_tex_delta(r.get('delta_vs_prev'))} & "
            f"{_tex_delta(r.get('delta_vs_base'))} & {lap_tex} & {prdc_tex} & {b1_tex} & {v_tex} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    return "\n".join(lines)


# =============================================================================
# 4. Cross-FRC Radial Curve Extractor (1:1 Native Resolution, Zero Matplotlib)
# =============================================================================
def compute_cross_frc_curve(
    img_pred: np.ndarray,
    img_ref: np.ndarray,
    *,
    m_glass: Optional[np.ndarray] = None,
    pixel_size_um: float = 0.85,
    tukey_alpha: float = 0.25,
    align_shift: Optional[Tuple[float, float]] = None,
    sr_band: Tuple[float, float] = (0.16, 0.45),
    max_side: int = 2048,
    label: str = "Candidate",
) -> Dict[str, Any]:
    """Compute bit-exact radial Cross-FRC curve matching ``sr_eval_metrics.compute_cross_frc``.

    Uses Beer-Lambert OD scalar projection (``_od_norm_map``), Tukey-weighted zero-mean,
    and exact Fourier phase shift (zero bicubic interpolation blur) so plotted ``frc``
    and ``summary`` agree identically (< 1e-6). Center-crops images exceeding ``max_side``
    to guard against gigapixel FFT OOM.
    """
    from .sr_eval_metrics import (
        _as_rgb01,
        _od_norm_map,
        _tukey_1d,
        compute_cross_frc,
        estimate_shared_lowpass_subpixel_shift,
    )

    p01 = _as_rgb01(img_pred)
    r01 = _as_rgb01(img_ref)
    if p01.shape[:2] != r01.shape[:2]:
        raise ValueError(f"Cross-FRC shape mismatch: pred={p01.shape[:2]} vs ref={r01.shape[:2]}")

    h0, w0 = int(p01.shape[0]), int(p01.shape[1])
    mg_use = m_glass
    if max_side > 0 and max(h0, w0) > int(max_side):
        ch, cw = min(h0, int(max_side)), min(w0, int(max_side))
        y0, x0 = (h0 - ch) // 2, (w0 - cw) // 2
        p01 = p01[y0 : y0 + ch, x0 : x0 + cw]
        r01 = r01[y0 : y0 + ch, x0 : x0 + cw]
        if mg_use is not None:
            mg_use = np.asarray(mg_use)[y0 : y0 + ch, x0 : x0 + cw]

    shift = align_shift if align_shift is not None else estimate_shared_lowpass_subpixel_shift(p01, r01, m_glass=mg_use)
    summary = compute_cross_frc(
        p01,
        r01,
        m_glass=mg_use,
        pixel_size_um=float(pixel_size_um),
        tukey_alpha=float(tukey_alpha),
        align_shift=shift,
        sr_band=sr_band,
    )

    # Mirror sr_eval_metrics.compute_cross_frc bit-for-bit on Beer-Lambert OD & Fourier phase shift
    s1 = _od_norm_map(p01, mg_use)
    s2 = _od_norm_map(r01, mg_use)
    h, w = s1.shape
    L = min(h, w)
    r_max = L // 2
    if r_max < 6:
        raise ValueError(f"Crop too small for FRC: {(h, w)}")

    dy, dx = float(shift[0]), float(shift[1])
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
    sqrt_n = np.sqrt(np.maximum(n_r, 1.0))
    thr_half_bit = (0.2071 + 1.9102 / sqrt_n) / (1.2071 + 0.9102 / sqrt_n)

    return {
        "label": str(label),
        "pixel_size_um": float(pixel_size_um),
        "freqs_cyc_px": [round(float(v), 5) for v in freqs],
        "frc": [round(float(v), 5) for v in frc_sm],
        "frc_raw": [round(float(v), 5) for v in frc_raw],
        "thr_half_bit": [round(float(v), 5) for v in thr_half_bit],
        "summary": summary,
    }


def compute_cohort_cross_frc_curve(
    pred_images: Sequence[np.ndarray],
    ref_images: Sequence[np.ndarray],
    *,
    pixel_size_um: float = 0.85,
    tukey_alpha: float = 0.25,
    sr_band: Tuple[float, float] = (0.16, 0.45),
    max_side: int = 2048,
    label: str = "Candidate",
) -> Dict[str, Any]:
    """Compute cohort-averaged Cross-FRC curve across paired ``(pred, ref)`` images (NX11-HIGH-01)."""
    if len(pred_images) == 0 or len(pred_images) != len(ref_images):
        raise ValueError(
            f"pred_images and ref_images must be non-empty and equal length, got ({len(pred_images)}, {len(ref_images)})"
        )
    per_pair = [
        compute_cross_frc_curve(
            p_im,
            r_im,
            pixel_size_um=pixel_size_um,
            tukey_alpha=tukey_alpha,
            sr_band=sr_band,
            max_side=max_side,
            label=label,
        )
        for p_im, r_im in zip(pred_images, ref_images)
    ]
    if len(per_pair) == 1:
        out = dict(per_pair[0])
        out["n_pairs"] = 1
        return out

    # Align all radial curves onto the shortest common spatial-frequency grid
    base_idx = int(np.argmin([len(c["freqs_cyc_px"]) for c in per_pair]))
    freqs_ref = np.asarray(per_pair[base_idx]["freqs_cyc_px"], dtype=np.float64)
    frc_stack: List[np.ndarray] = []
    raw_stack: List[np.ndarray] = []
    hb_stack: List[np.ndarray] = []
    for c in per_pair:
        f_i = np.asarray(c["freqs_cyc_px"], dtype=np.float64)
        v_i = np.asarray(c["frc"], dtype=np.float64)
        r_i = np.asarray(c["frc_raw"], dtype=np.float64)
        h_i = np.asarray(c["thr_half_bit"], dtype=np.float64)
        if f_i.shape == freqs_ref.shape and bool(np.allclose(f_i, freqs_ref, atol=1e-6)):
            frc_stack.append(v_i)
            raw_stack.append(r_i)
            hb_stack.append(h_i)
        else:
            frc_stack.append(np.interp(freqs_ref, f_i, v_i))
            raw_stack.append(np.interp(freqs_ref, f_i, r_i))
            hb_stack.append(np.interp(freqs_ref, f_i, h_i))

    frc_mean = np.mean(np.stack(frc_stack, axis=0), axis=0)
    raw_mean = np.mean(np.stack(raw_stack, axis=0), axis=0)
    hb_mean = np.mean(np.stack(hb_stack, axis=0), axis=0)

    # Aggregate scalar summary fields across the cohort
    summary_keys = sorted({k for c in per_pair for k in (c.get("summary") or {}).keys()})
    agg_summary: Dict[str, Any] = {"n_pairs": len(per_pair)}
    for k in summary_keys:
        vals = [
            float(c["summary"][k])
            for c in per_pair
            if isinstance(c.get("summary"), Mapping)
            and c["summary"].get(k) is not None
            and not isinstance(c["summary"].get(k), bool)
            and isinstance(c["summary"].get(k), (int, float, np.number))
            and math.isfinite(float(c["summary"][k]))
        ]
        if vals:
            agg_summary[k] = round(float(np.mean(vals)), 6)

    return {
        "label": str(label),
        "n_pairs": len(per_pair),
        "pixel_size_um": float(pixel_size_um),
        "freqs_cyc_px": [round(float(v), 5) for v in freqs_ref],
        "frc": [round(float(v), 5) for v in frc_mean],
        "frc_raw": [round(float(v), 5) for v in raw_mean],
        "thr_half_bit": [round(float(v), 5) for v in hb_mean],
        "summary": agg_summary,
    }


# =============================================================================
# 5. Pure-Python Publication-Grade Vector SVG Plotters (Nature BME 183mm)
# =============================================================================
def _polyline_points(xs: Sequence[float], ys: Sequence[float]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))


def _fmt_um_tick(res_um: float) -> str:
    """Format physical resolution in Unicode ``µm`` preserving quarter-micron exactness (e.g. ``4.25 µm``)."""
    if abs(res_um * 10.0 - round(res_um * 10.0)) > 1e-3:
        return f"{res_um:.2f} \u00b5m"
    return f"{res_um:.1f} \u00b5m"


def render_cross_frc_svg(
    curves: Sequence[Mapping[str, Any]],
    *,
    pixel_size_um: float = 0.85,
    title: str = "Cross-FRC Spectral Resolution & Optical Null-Space Audit",
    panel_letter: str = "a",
    width_px: int = 720,
    height_px: int = 360,
    nyquist_4x_cyc_px: float = 0.20,
    out_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a publication-grade pure-SVG Cross-FRC spectral decay plot (Okabe-Ito, 4X Nyquist 0.20)."""
    if not curves:
        raise ValueError("curves must be non-empty")
    if not math.isfinite(float(pixel_size_um)) or float(pixel_size_um) <= 0.0:
        raise ValueError(f"pixel_size_um must be finite and > 0, got {pixel_size_um}")
    f_nyq_4x = float(np.clip(nyquist_4x_cyc_px, 0.17, 0.45))
    for c_i, c in enumerate(curves):
        fr_a = _require_finite_1d(c["freqs_cyc_px"], f"curves[{c_i}].freqs_cyc_px")
        fv_a = _require_finite_1d(c["frc"], f"curves[{c_i}].frc")
        if fr_a.size != fv_a.size:
            raise ValueError(f"curves[{c_i}] length mismatch: freqs={fr_a.size} vs frc={fv_a.size}")
        if c.get("thr_half_bit"):
            hb_a = _require_finite_1d(c["thr_half_bit"], f"curves[{c_i}].thr_half_bit")
            if hb_a.size != fr_a.size:
                raise ValueError(f"curves[{c_i}] thr_half_bit length mismatch")

    ml, mr, mt, mb = 64.0, 26.0, 52.0, 52.0
    pw = float(width_px) - ml - mr
    ph = float(height_px) - mt - mb

    def sx(f: float) -> float:
        return ml + np.clip(float(f) / 0.50, 0.0, 1.0) * pw

    def sy_frc(v: float) -> float:
        # Map [-0.05, 1.05] -> [mt + ph, mt]
        frac = (float(np.clip(v, -0.05, 1.05)) - (-0.05)) / 1.10
        return mt + (1.0 - frac) * ph

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" font-family="Arial, Helvetica, sans-serif">',
        f'  <rect x="0" y="0" width="{width_px}" height="{height_px}" fill="#FFFFFF"/>',
        # NX11-HIGH-01: Okabe-Ito alpha bands aligned to exact 4X Nyquist (0.20 cyc/px for 2.5x SR)
        f'  <rect x="{sx(0.0):.2f}" y="{mt:.2f}" width="{sx(0.16) - sx(0.0):.2f}" height="{ph:.2f}" fill="#56B4E9" fill-opacity="0.11"/>',
        f'  <rect x="{sx(0.16):.2f}" y="{mt:.2f}" width="{sx(f_nyq_4x) - sx(0.16):.2f}" height="{ph:.2f}" fill="#E69F00" fill-opacity="0.14"/>',
        f'  <rect x="{sx(f_nyq_4x):.2f}" y="{mt:.2f}" width="{sx(0.50) - sx(f_nyq_4x):.2f}" height="{ph:.2f}" fill="#CC79A7" fill-opacity="0.09"/>',
        f'  <line x1="{sx(f_nyq_4x):.2f}" y1="{mt:.2f}" x2="{sx(f_nyq_4x):.2f}" y2="{mt + ph:.2f}" '
        f'stroke="#D55E00" stroke-width="1.15" stroke-dasharray="4,3"/>',
        f'  <text x="{sx(0.08):.2f}" y="{mt + 13:.2f}" text-anchor="middle" font-size="9" font-weight="bold" fill="#0072B2">OTF Passband Row(H_4X)</text>',
        f'  <text x="{sx(f_nyq_4x) + 4:.2f}" y="{mt + 13:.2f}" text-anchor="start" font-size="8.5" font-weight="bold" fill="#D55E00">4X Nyquist ({f_nyq_4x:.2f})</text>',
        f'  <text x="{sx(0.5 * (f_nyq_4x + 0.50)):.2f}" y="{mt + 13:.2f}" text-anchor="middle" font-size="9" font-weight="bold" fill="#000000">Null(H_4X) [{f_nyq_4x:.2f}, 0.50]</text>',
    ]

    # Grid lines & Y-axis ticks
    for yt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yy = sy_frc(yt)
        parts.append(f'  <line x1="{ml:.2f}" y1="{yy:.2f}" x2="{ml + pw:.2f}" y2="{yy:.2f}" stroke="#D5DBDB" stroke-width="0.7"/>')
        parts.append(f'  <text x="{ml - 8:.2f}" y="{yy + 3.5:.2f}" text-anchor="end" font-size="10" fill="#2C3E50">{yt:.1f}</text>')

    # X-axis ticks (spatial frequency cyc/px bottom + Unicode physical resolution µm top)
    for xt in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        xx = sx(xt)
        parts.append(f'  <line x1="{xx:.2f}" y1="{mt:.2f}" x2="{xx:.2f}" y2="{mt + ph:.2f}" stroke="#E5E8E8" stroke-width="0.7"/>')
        parts.append(f'  <text x="{xx:.2f}" y="{mt + ph + 16:.2f}" text-anchor="middle" font-size="10" fill="#2C3E50">{xt:.1f}</text>')
        if xt > 0.0:
            res_um = float(pixel_size_um) / xt
            parts.append(f'  <text x="{xx:.2f}" y="{mt - 6:.2f}" text-anchor="middle" font-size="9" fill="#566573">{_xml_escape(_fmt_um_tick(res_um))}</text>')

    # 1/7 threshold line & 1/2-bit threshold curve
    y_17 = sy_frc(1.0 / 7.0)
    parts.append(
        f'  <line x1="{ml:.2f}" y1="{y_17:.2f}" x2="{ml + pw:.2f}" y2="{y_17:.2f}" '
        f'stroke="#5D6D7E" stroke-width="1.2" stroke-dasharray="5,4"/>'
    )
    parts.append(f'  <text x="{ml + pw - 4:.2f}" y="{y_17 - 4:.2f}" text-anchor="end" font-size="9" fill="#5D6D7E">FRC = 1/7 (0.143)</text>')

    ref_curve = curves[0]
    has_half_bit = bool("thr_half_bit" in ref_curve and ref_curve["thr_half_bit"])
    if has_half_bit:
        hb_pts = _polyline_points(
            [sx(f) for f in ref_curve["freqs_cyc_px"]],
            [sy_frc(v) for v in ref_curve["thr_half_bit"]],
        )
        parts.append(
            f'  <polyline fill="none" stroke="#000000" stroke-width="1.15" stroke-dasharray="2,3" points="{hb_pts}"/>'
        )

    # Data curves
    for idx, c in enumerate(curves):
        fallback_col = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
        col = _sanitize_hex_color(c.get("color", fallback_col), fallback=fallback_col)
        pts = _polyline_points([sx(f) for f in c["freqs_cyc_px"]], [sy_frc(v) for v in c["frc"]])
        parts.append(f'  <polyline fill="none" stroke="{_svg_attr(col)}" stroke-width="2.0" points="{pts}"/>')

    # Axes frame & titles
    parts.extend(
        [
            f'  <rect x="{ml:.2f}" y="{mt:.2f}" width="{pw:.2f}" height="{ph:.2f}" fill="none" stroke="#1C2833" stroke-width="1.2"/>',
            f'  <text x="16" y="22" font-size="14" font-weight="bold" fill="#000000">{_xml_escape(panel_letter)}</text>',
            f'  <text x="{ml + pw / 2.0:.2f}" y="22" text-anchor="middle" font-size="12" font-weight="bold" fill="#1C2833">{_xml_escape(title)}</text>',
            f'  <text x="{ml + pw / 2.0:.2f}" y="{height_px - 12}" text-anchor="middle" font-size="11" fill="#1C2833">Spatial Frequency (cyc / px at 10X pitch)</text>',
            f'  <text x="18" y="{mt + ph / 2.0:.2f}" text-anchor="middle" font-size="11" fill="#1C2833" transform="rotate(-90 18 {mt + ph / 2.0:.2f})">Cross-FRC Correlation</text>',
        ]
    )

    # Legend box (top-right inside plot, dynamic auto-width + explicit 1/2-bit entry per NX11-HIGH-01/02)
    leg_entries: List[Tuple[str, str, Optional[str]]] = []
    for idx, c in enumerate(curves):
        fallback_col = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
        col = _sanitize_hex_color(c.get("color", fallback_col), fallback=fallback_col)
        summ = c.get("summary") or {}
        extra = ""
        auc_val = summ.get("frc_sr_band_auc")
        if auc_val is not None:
            auc_f = _require_finite_float(auc_val, f"curves[{idx}].summary.frc_sr_band_auc")
            hf_val = summ.get("frc_hf_halluc_excess")
            if hf_val is None:
                hf_s = "n/a"
            else:
                hf_s = f"{_require_finite_float(hf_val, f'curves[{idx}].summary.frc_hf_halluc_excess'):.2f}"
            n_p = c.get("n_pairs") or summ.get("n_pairs")
            n_tag = f", n={int(n_p)}" if (n_p is not None and int(n_p) > 1) else ""
            extra = f" (AUC={auc_f:.3f}, HF={hf_s}{n_tag})"
        lbl = f"{c.get('label', f'Curve {idx + 1}')}{extra}"
        leg_entries.append((col, lbl, None))
    if has_half_bit:
        leg_entries.append(("#000000", "1/2-bit threshold (van Heel & Schatz)", "2,3"))

    max_lbl_len = max(len(t) for _, t, _ in leg_entries)
    leg_w = min(pw - 18.0, max(230.0, 44.0 + max_lbl_len * 9.5 * 0.60))
    leg_h = 16.0 * len(leg_entries) + 12.0
    leg_x = ml + pw - leg_w - 8.0
    leg_y = mt + 22.0
    parts.append(
        f'  <rect x="{leg_x:.2f}" y="{leg_y:.2f}" width="{leg_w:.2f}" height="{leg_h:.2f}" '
        f'rx="3" fill="#FFFFFF" fill-opacity="0.92" stroke="#ABB2B9" stroke-width="0.8"/>'
    )
    for idx, (col, lbl, dash) in enumerate(leg_entries):
        ly = leg_y + 14.0 + 16.0 * idx
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        sw = "1.4" if dash else "2.2"
        parts.append(
            f'  <line x1="{leg_x + 8:.2f}" y1="{ly - 3:.2f}" x2="{leg_x + 24:.2f}" y2="{ly - 3:.2f}" '
            f'stroke="{_svg_attr(col)}" stroke-width="{sw}"{dash_attr}/>'
        )
        parts.append(f'  <text x="{leg_x + 30:.2f}" y="{ly:.2f}" font-size="9.5" fill="#1C2833">{_xml_escape(lbl)}</text>')

    parts.append("</svg>")
    svg_str = "\n".join(parts) + "\n"
    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(svg_str, encoding="utf-8")
    return svg_str


def render_risk_coverage_svg(
    crc_result: Mapping[str, Any],
    *,
    extra_curves: Optional[Sequence[Mapping[str, Any]]] = None,
    title: str = "Selective Risk-Coverage & Patient-Clustered Conformal Calibration",
    panel_letter: str = "b",
    width_px: int = 720,
    height_px: int = 360,
    out_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a publication-grade pure-SVG Selective Risk-Coverage plot with E-AURC shading."""
    rc = crc_result["risk_coverage_test"]
    covs = _require_finite_1d(rc["curve"]["coverage"], "curve.coverage").tolist()
    risks = _require_finite_1d(rc["curve"]["selective_risk"], "curve.selective_risk").tolist()
    oracles = _require_finite_1d(rc["curve"]["oracle_risk"], "curve.oracle_risk").tolist()
    base_err = float(rc["baseline_mean_error"])
    if not math.isfinite(base_err):
        raise ValueError(f"Non-finite baseline_mean_error: {base_err}")
    tau_op = crc_result["test_at_tau_hat"]
    if not math.isfinite(float(tau_op["coverage"])):
        raise ValueError("Non-finite test_at_tau_hat['coverage'] in render_risk_coverage_svg")
    tau_acc_err = tau_op.get("accepted_mean_error")
    if tau_acc_err is not None and not math.isfinite(float(tau_acc_err)):
        raise ValueError("Non-finite test_at_tau_hat['accepted_mean_error'] in render_risk_coverage_svg")

    all_y = list(risks) + list(oracles) + [base_err]
    for ex_i, ex in enumerate(extra_curves or []):
        ex_c = _require_finite_1d(ex["risk_coverage_test"]["curve"]["coverage"], f"extra[{ex_i}].coverage")
        ex_r = _require_finite_1d(ex["risk_coverage_test"]["curve"]["selective_risk"], f"extra[{ex_i}].selective_risk")
        if ex_c.size != ex_r.size:
            raise ValueError(f"extra_curves[{ex_i}] coverage/risk length mismatch")
        all_y.extend(ex_r.tolist())
    y_max = max(max(all_y) * 1.15, 1e-4)

    ml, mr, mt, mb = 68.0, 26.0, 44.0, 52.0
    pw = float(width_px) - ml - mr
    ph = float(height_px) - mt - mb

    def sx(c: float) -> float:
        return ml + np.clip(float(c), 0.0, 1.0) * pw

    def sy(r: float) -> float:
        return mt + (1.0 - np.clip(float(r) / y_max, 0.0, 1.0)) * ph

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" font-family="Arial, Helvetica, sans-serif">',
        f'  <rect x="0" y="0" width="{width_px}" height="{height_px}" fill="#FFFFFF"/>',
    ]

    # Grid lines & ticks
    for idx in range(6):
        yv = y_max * (idx / 5.0)
        yy = sy(yv)
        parts.append(f'  <line x1="{ml:.2f}" y1="{yy:.2f}" x2="{ml + pw:.2f}" y2="{yy:.2f}" stroke="#E5E8E8" stroke-width="0.7"/>')
        parts.append(f'  <text x="{ml - 8:.2f}" y="{yy + 3.5:.2f}" text-anchor="end" font-size="10" fill="#2C3E50">{yv:.3f}</text>')
    for ct in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        xx = sx(ct)
        parts.append(f'  <line x1="{xx:.2f}" y1="{mt:.2f}" x2="{xx:.2f}" y2="{mt + ph:.2f}" stroke="#E5E8E8" stroke-width="0.7"/>')
        parts.append(f'  <text x="{xx:.2f}" y="{mt + ph + 16:.2f}" text-anchor="middle" font-size="10" fill="#2C3E50">{int(round(ct * 100))}%</text>')

    # Shaded E-AURC region between primary selective risk and oracle lower bound
    poly_top = [(sx(c), sy(r)) for c, r in zip(covs, risks)]
    poly_bot = [(sx(c), sy(o)) for c, o in zip(reversed(covs), reversed(oracles))]
    poly_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in (poly_top + poly_bot))
    parts.append(f'  <polygon points="{poly_str}" fill="#0072B2" fill-opacity="0.12"/>')

    # Random baseline horizontal reference
    y_base = sy(base_err)
    parts.append(
        f'  <line x1="{ml:.2f}" y1="{y_base:.2f}" x2="{ml + pw:.2f}" y2="{y_base:.2f}" '
        f'stroke="#7F8C8D" stroke-width="1.2" stroke-dasharray="4,4"/>'
    )

    # Oracle lower bound
    oracle_pts = _polyline_points([sx(c) for c in covs], [sy(o) for o in oracles])
    parts.append(f'  <polyline fill="none" stroke="#000000" stroke-width="1.5" stroke-dasharray="5,3" points="{oracle_pts}"/>')

    # Extra ablation signal curves (if provided)
    for idx, ex in enumerate(extra_curves or []):
        ex_rc = ex["risk_coverage_test"]["curve"]
        col = OKABE_ITO_PALETTE[(idx + 1) % (len(OKABE_ITO_PALETTE) - 1)]
        pts_e = _polyline_points([sx(c) for c in ex_rc["coverage"]], [sy(r) for r in ex_rc["selective_risk"]])
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="1.6" points="{pts_e}"/>')

    # Primary selective risk curve
    main_pts = _polyline_points([sx(c) for c in covs], [sy(r) for r in risks])
    parts.append(f'  <polyline fill="none" stroke="#0072B2" stroke-width="2.4" points="{main_pts}"/>')

    # Val-calibrated Conformal operating point tau_hat vertical line & dot (Q1-HO-02: omit fake dot if infeasible/0%)
    tau_op = crc_result["test_at_tau_hat"]
    cal_feasible = bool((crc_result.get("calibration_val") or {}).get("feasible", tau_op.get("feasible", True)))
    n_acc_op = int(tau_op.get("n_accepted", 1 if tau_acc_err is not None else 0))
    if cal_feasible and tau_acc_err is not None and n_acc_op > 0:
        x_tau = sx(float(tau_op["coverage"]))
        y_tau = sy(float(tau_acc_err))
        delta_tau_pct = -float(tau_op.get("error_reduction_pct") or 0.0)
        if abs(delta_tau_pct) < 1e-9:
            delta_tau_pct = 0.0
        parts.append(
            f'  <line x1="{x_tau:.2f}" y1="{mt:.2f}" x2="{x_tau:.2f}" y2="{mt + ph:.2f}" '
            f'stroke="#D55E00" stroke-width="1.3" stroke-dasharray="3,3"/>'
        )
        parts.append(f'  <circle cx="{x_tau:.2f}" cy="{y_tau:.2f}" r="4.5" fill="#D55E00" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(
            f'  <text x="{max(ml + 100.0, min(x_tau - 6.0, ml + pw - 105.0)):.2f}" y="{mt + 16:.2f}" '
            f'text-anchor="middle" font-size="9.5" font-weight="bold" fill="#D55E00">'
            f'CRC tau_hat (cov={100.0 * float(tau_op["coverage"]):.1f}%, Δrisk={delta_tau_pct:+.1f}%)</text>'
        )
    else:
        banner_txt = "CRC infeasible (0% accepted)" if not cal_feasible else "CRC tau_hat (0% accepted)"
        parts.append(
            f'  <text x="{ml + pw - 10.0:.2f}" y="{mt + 16:.2f}" '
            f'text-anchor="end" font-size="9.5" font-weight="bold" fill="#D55E00">{_xml_escape(banner_txt)}</text>'
        )

    # Frame, titles, and bottom-right dynamic-width metrics legend (NX11-HIGH-02: 0 curve overlap, 0 sign bug)
    det = crc_result.get("high_error_detection_test") or {}
    auroc_s = f"{det['auroc']:.3f}" if det.get("auroc") is not None else "n/a"
    filt10 = (rc.get("filtering_summary") or {}).get("filter_top_10pct") or {}
    delta10_pct = -float(filt10.get("risk_reduction_pct", 0.0))
    if abs(delta10_pct) < 1e-9:
        delta10_pct = 0.0
    red10_s = f"{delta10_pct:+.1f}%"

    leg_lines = [
        ("#0072B2", f"{crc_result.get('signal_name', 'S_halluc')} (AURC={rc['aurc']:.4f}, E-AURC={rc['e_aurc']:.4f})"),
        ("#000000", f"Oracle Lower Bound (AURC={rc['oracle_aurc']:.4f})"),
        ("#7F8C8D", f"No Deferral ({base_err:.4f}); Top-10% Δrisk: {red10_s}, AUROC={auroc_s}"),
    ]
    for idx, ex in enumerate(extra_curves or []):
        col = OKABE_ITO_PALETTE[(idx + 1) % (len(OKABE_ITO_PALETTE) - 1)]
        ex_rc = ex["risk_coverage_test"]
        leg_lines.append((col, f"{ex.get('signal_name', f'Signal {idx + 1}')} (E-AURC={ex_rc['e_aurc']:.4f})"))

    max_leg_chars = max(len(t) for _, t in leg_lines)
    leg_w = min(pw - 20.0, max(240.0, 42.0 + max_leg_chars * 9.0 * 0.60))
    leg_h = 15.0 * len(leg_lines) + 12.0
    leg_x = ml + pw - leg_w - 10.0
    leg_y = mt + ph - leg_h - 10.0
    parts.append(
        f'  <rect x="{leg_x:.2f}" y="{leg_y:.2f}" width="{leg_w:.2f}" height="{leg_h:.2f}" '
        f'rx="3" fill="#FFFFFF" fill-opacity="0.93" stroke="#ABB2B9" stroke-width="0.8"/>'
    )
    for idx, (col, text) in enumerate(leg_lines):
        ly = leg_y + 13.0 + 15.0 * idx
        parts.append(f'  <line x1="{leg_x + 8:.2f}" y1="{ly - 3:.2f}" x2="{leg_x + 22:.2f}" y2="{ly - 3:.2f}" stroke="{col}" stroke-width="2.0"/>')
        parts.append(f'  <text x="{leg_x + 28:.2f}" y="{ly:.2f}" font-size="9" fill="#1C2833">{_xml_escape(text)}</text>')

    parts.extend(
        [
            f'  <rect x="{ml:.2f}" y="{mt:.2f}" width="{pw:.2f}" height="{ph:.2f}" fill="none" stroke="#1C2833" stroke-width="1.2"/>',
            f'  <text x="16" y="22" font-size="14" font-weight="bold" fill="#000000">{_xml_escape(panel_letter)}</text>',
            f'  <text x="{ml + pw / 2.0:.2f}" y="22" text-anchor="middle" font-size="12" font-weight="bold" fill="#1C2833">{_xml_escape(title)}</text>',
            f'  <text x="{ml + pw / 2.0:.2f}" y="{height_px - 12}" text-anchor="middle" font-size="11" fill="#1C2833">Accepted Coverage (% of Internal Held-Out Test Tiles)</text>',
            f'  <text x="18" y="{mt + ph / 2.0:.2f}" text-anchor="middle" font-size="11" fill="#1C2833" transform="rotate(-90 18 {mt + ph / 2.0:.2f})">Selective Risk (Mean Accepted Error)</text>',
            "</svg>",
        ]
    )

    svg_str = "\n".join(parts) + "\n"
    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(svg_str, encoding="utf-8")
    return svg_str


def render_ablation_delta_svg(
    table_doc: Mapping[str, Any],
    *,
    title: Optional[str] = None,
    panel_letter: str = "c",
    width_px: int = 720,
    out_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a clean pure-SVG Forest Plot of paired ΔKID vs baseline with 95% t_{C-1} CIs."""
    delta_rows = [
        r for r in table_doc.get("rows", [])
        if isinstance(r.get("delta_vs_base"), Mapping) and "delta" in r["delta_vs_base"]
    ]
    if not delta_rows:
        raise ValueError("No rows contain delta_vs_base values to plot")

    row_h = 34.0
    mt, mb, ml, mr = 46.0, 48.0, 210.0, 36.0
    ph = max(90.0, row_h * len(delta_rows))
    height_px = int(round(mt + ph + mb))
    pw = float(width_px) - ml - mr

    xs_all = [0.0]
    for r in delta_rows:
        d = r["delta_vs_base"]
        dv = float(d["delta"])
        if not math.isfinite(dv):
            raise ValueError(f"Non-finite delta_vs_base['delta'] for row {r.get('name')!r}")
        xs_all.append(dv)
        if "ci_low" in d:
            lo_v = float(d["ci_low"])
            if not math.isfinite(lo_v):
                raise ValueError(f"Non-finite delta_vs_base['ci_low'] for row {r.get('name')!r}")
            xs_all.append(lo_v)
        if "ci_high" in d:
            hi_v = float(d["ci_high"])
            if not math.isfinite(hi_v):
                raise ValueError(f"Non-finite delta_vs_base['ci_high'] for row {r.get('name')!r}")
            xs_all.append(hi_v)
    x_lo = min(xs_all)
    x_hi = max(xs_all)
    pad = max((x_hi - x_lo) * 0.14, 1e-3)
    x_lo -= pad
    x_hi += pad

    def sx(v: float) -> float:
        return ml + (float(v) - x_lo) / max(x_hi - x_lo, 1e-12) * pw

    t_str = title or f"Paired ΔKID vs Baseline ({table_doc.get('track_label', '')}, 95% Cluster CI)"
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}" font-family="Arial, Helvetica, sans-serif">',
        f'  <rect x="0" y="0" width="{width_px}" height="{height_px}" fill="#FFFFFF"/>',
    ]

    # Zero-effect reference vertical line + explicit x=0 label offset cleanly off the dashed line (NX11-HIGH-03)
    x0 = sx(0.0)
    parts.append(
        f'  <line x1="{x0:.2f}" y1="{mt:.2f}" x2="{x0:.2f}" y2="{mt + ph:.2f}" '
        f'stroke="#5D6D7E" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )
    if x0 <= ml + pw - 36.0:
        x0_lbl, x0_anc = x0 + 4.0, "start"
    else:
        x0_lbl, x0_anc = x0 - 4.0, "end"
    parts.append(
        f'  <text x="{x0_lbl:.2f}" y="{mt + 12.0:.2f}" text-anchor="{x0_anc}" font-size="8.5" '
        f'font-weight="bold" fill="#5D6D7E">Δ=0</text>'
    )

    # Center rows vertically across plot height (eliminates 73-px void for 1-row plots per NX11-HIGH-03)
    row_step = ph / float(len(delta_rows))
    for idx, r in enumerate(delta_rows):
        cy = mt + (idx + 0.5) * row_step
        d = r["delta_vs_base"]
        val = float(d["delta"])
        lo = float(d.get("ci_low", val))
        hi = float(d.get("ci_high", val))
        if hi < 0.0:
            col = "#009E73"  # Statistically significant improvement
        elif lo > 0.0:
            col = "#D55E00"  # Statistically significant regression
        else:
            col = "#0072B2"
        parts.append(f'  <line x1="{ml:.2f}" y1="{cy:.2f}" x2="{ml + pw:.2f}" y2="{cy:.2f}" stroke="#F2F3F4" stroke-width="0.8"/>')
        parts.append(f'  <line x1="{sx(lo):.2f}" y1="{cy:.2f}" x2="{sx(hi):.2f}" y2="{cy:.2f}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'  <line x1="{sx(lo):.2f}" y1="{cy - 4:.2f}" x2="{sx(lo):.2f}" y2="{cy + 4:.2f}" stroke="{col}" stroke-width="1.5"/>')
        parts.append(f'  <line x1="{sx(hi):.2f}" y1="{cy - 4:.2f}" x2="{sx(hi):.2f}" y2="{cy + 4:.2f}" stroke="{col}" stroke-width="1.5"/>')
        parts.append(f'  <circle cx="{sx(val):.2f}" cy="{cy:.2f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>')
        parts.append(f'  <text x="{ml - 10:.2f}" y="{cy + 3.5:.2f}" text-anchor="end" font-size="10" fill="#1C2833">{_xml_escape(r["name"])}</text>')

    for idx in range(5):
        xv = x_lo + (x_hi - x_lo) * (idx / 4.0)
        parts.append(f'  <text x="{sx(xv):.2f}" y="{mt + ph + 16:.2f}" text-anchor="middle" font-size="9.5" fill="#2C3E50">{xv:+.4f}</text>')

    parts.extend(
        [
            f'  <rect x="{ml:.2f}" y="{mt:.2f}" width="{pw:.2f}" height="{ph:.2f}" fill="none" stroke="#1C2833" stroke-width="1.2"/>',
            f'  <text x="16" y="22" font-size="14" font-weight="bold" fill="#000000">{_xml_escape(panel_letter)}</text>',
            f'  <text x="{ml + pw / 2.0:.2f}" y="22" text-anchor="middle" font-size="12" font-weight="bold" fill="#1C2833">{_xml_escape(t_str)}</text>',
            f'  <text x="{ml + pw / 2.0:.2f}" y="{height_px - 12}" text-anchor="middle" font-size="10.5" fill="#1C2833">Paired ΔKID vs Baseline (Negative = Improved Realism)</text>',
            "</svg>",
        ]
    )

    svg_str = "\n".join(parts) + "\n"
    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(svg_str, encoding="utf-8")
    return svg_str


# =============================================================================
# 6. End-to-End Q1 Evidence Pack Builder & CLI
# =============================================================================
def _load_1d_float_array(
    src: Union[Sequence[float], np.ndarray, str, Path],
    *,
    base_dir: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
) -> np.ndarray:
    if isinstance(src, (str, Path)):
        p = _resolve_contained_path(src, base_dir=base_dir, workspace_root=workspace_root)
        if p.suffix.lower() == ".npy":
            return np.asarray(np.load(str(p), allow_pickle=False), dtype=np.float64).reshape(-1)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return np.asarray(raw, dtype=np.float64).reshape(-1)
    return np.asarray(src, dtype=np.float64).reshape(-1)


def build_q1_evidence_pack(
    config: Mapping[str, Any],
    *,
    out_dir: Union[str, Path],
    base_dir: Optional[Path] = None,
    workspace_root: Optional[Path] = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Build complete CLAIM-2024 Q1 evidence bundle (JSON + MD + LaTeX booktabs + vector SVGs)."""
    out_p = _resolve_contained_path(out_dir, base_dir=base_dir, workspace_root=workspace_root)
    out_p.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pack_name": str(config.get("pack_name", "CTU_P_Q1_Evidence_Pack")),
        "artifacts": [],
    }

    # 1. Conformal Risk-Coverage (GAP-GPU-03 / Fig. 4e-f)
    crc_cfg = config.get("conformal_risk_coverage")
    if isinstance(crc_cfg, Mapping):
        val_e = _load_1d_float_array(crc_cfg["val_errors"], base_dir=base_dir, workspace_root=workspace_root)
        test_e = _load_1d_float_array(crc_cfg["test_errors"], base_dir=base_dir, workspace_root=workspace_root)
        val_p = _load_optional_string_list(
            _resolve_contained_path(crc_cfg["val_patients"], base_dir=base_dir, workspace_root=workspace_root)
            if isinstance(crc_cfg["val_patients"], (str, Path))
            else crc_cfg["val_patients"],
            expected_len=val_e.size,
            anonymize_patient=True,
        )
        test_p = _load_optional_string_list(
            _resolve_contained_path(crc_cfg["test_patients"], base_dir=base_dir, workspace_root=workspace_root)
            if isinstance(crc_cfg["test_patients"], (str, Path))
            else crc_cfg["test_patients"],
            expected_len=test_e.size,
            anonymize_patient=True,
        )
        assert val_p is not None and test_p is not None

        alpha_c = float(crc_cfg.get("alpha_cluster", 0.20))
        l_bound = float(crc_cfg.get("loss_bound", 1.0))

        if isinstance(crc_cfg.get("val_signals"), Mapping):
            v_sigs = {
                str(k): _load_1d_float_array(v, base_dir=base_dir, workspace_root=workspace_root)
                for k, v in crc_cfg["val_signals"].items()
            }
            t_sigs = {
                str(k): _load_1d_float_array(v, base_dir=base_dir, workspace_root=workspace_root)
                for k, v in crc_cfg["test_signals"].items()
            }
            sig_ab = evaluate_uncertainty_signal_ablation(
                val_signals=v_sigs,
                val_errors=val_e,
                val_patients=val_p,
                test_signals=t_sigs,
                test_errors=test_e,
                test_patients=test_p,
                alpha_cluster=alpha_c,
                loss_bound=l_bound,
            )
            primary_key = str(crc_cfg.get("primary_signal", next(iter(sig_ab.keys()))))
            primary_crc = sig_ab[primary_key]
            extra_crc = [v for k, v in sig_ab.items() if k != primary_key]
            summary["conformal_risk_coverage"] = {"primary": primary_crc, "signal_ablation": sig_ab}
        else:
            val_s = _load_1d_float_array(crc_cfg["val_scores"], base_dir=base_dir, workspace_root=workspace_root)
            test_s = _load_1d_float_array(crc_cfg["test_scores"], base_dir=base_dir, workspace_root=workspace_root)
            primary_crc = evaluate_conformal_risk_coverage(
                val_scores=val_s,
                val_errors=val_e,
                val_patients=val_p,
                test_scores=test_s,
                test_errors=test_e,
                test_patients=test_p,
                alpha_cluster=alpha_c,
                loss_bound=l_bound,
                signal_name=str(crc_cfg.get("signal_name", "S_halluc_hybrid")),
            )
            extra_crc = []
            summary["conformal_risk_coverage"] = {"primary": primary_crc}

        rc_json_p = out_p / "selective_risk_coverage.json"
        rc_json_p.write_text(json.dumps(summary["conformal_risk_coverage"], indent=2, allow_nan=False), encoding="utf-8")
        summary["artifacts"].append(rc_json_p.name)

        rc_svg_p = out_p / "fig_risk_coverage.svg"
        render_risk_coverage_svg(primary_crc, extra_curves=extra_crc, out_path=rc_svg_p)
        summary["artifacts"].append(rc_svg_p.name)

    # 2. Hierarchical Ablation Tables (Main Tables 1-2 / Fig. 5)
    ab_cfgs = config.get("ablation_tables")
    if isinstance(ab_cfgs, Sequence) and ab_cfgs:
        tables_out: List[Dict[str, Any]] = []
        md_blocks: List[str] = [f"# {summary['pack_name']} — Hierarchical Ablation Tables\n"]
        tex_blocks: List[str] = [
            "% Auto-generated CLAIM-2024 LaTeX booktabs ablation tables\n"
            "% Requires \\usepackage{booktabs,amsmath,amssymb,graphicx}\n"
        ]
        used_slugs: set[str] = set()
        forest_panel_idx = 0
        for idx, ab_cfg in enumerate(ab_cfgs):
            tbl = build_hierarchical_ablation_table(
                ab_cfg["stages"],
                table_title=str(ab_cfg.get("table_title", f"Ablation Table {idx + 1}")),
                track_label=str(ab_cfg.get("track_label", f"TRACK_{idx + 1}")),
                real_feats=ab_cfg.get("real_feats"),
                real_patients=ab_cfg.get("real_patients"),
                paired_domains=bool(ab_cfg.get("paired_domains", False)),
                n_boot=int(ab_cfg.get("n_boot", n_boot)),
                seed=seed,
                base_dir=base_dir,
                workspace_root=workspace_root,
            )
            tables_out.append(tbl)
            md_blocks.append(render_ablation_markdown(tbl))
            tex_blocks.append(render_ablation_latex_booktabs(tbl, label=ab_cfg.get("latex_label")))

            # Render paired-ΔKID forest plot SVG for each table that has baseline deltas (collision-free slug & panel letter)
            has_deltas = any(
                isinstance(r.get("delta_vs_base"), Mapping) and "delta" in r["delta_vs_base"]
                for r in tbl["rows"]
            )
            if has_deltas:
                base_slug = re.sub(r"[^a-z0-9]+", "_", str(tbl["track_label"]).lower()).strip("_") or f"track_{idx + 1}"
                slug = base_slug
                dup_i = 2
                while slug in used_slugs:
                    slug = f"{base_slug}_{dup_i}"
                    dup_i += 1
                used_slugs.add(slug)
                p_letter = str(ab_cfg.get("panel_letter") or chr(ord("c") + forest_panel_idx))
                forest_panel_idx += 1
                f_svg = out_p / f"fig_ablation_delta_{slug}.svg"
                render_ablation_delta_svg(tbl, panel_letter=p_letter, out_path=f_svg)
                summary["artifacts"].append(f_svg.name)

        summary["ablation_tables"] = tables_out
        md_p = out_p / "ablation_tables.md"
        md_p.write_text("\n".join(md_blocks), encoding="utf-8")
        tex_p = out_p / "ablation_tables.tex"
        tex_p.write_text("\n".join(tex_blocks), encoding="utf-8")
        summary["artifacts"].extend([md_p.name, tex_p.name])

    # 3. Cross-FRC Spectral Curves SVG (Fig. 3h)
    frc_cfg = config.get("cross_frc_curves")
    if isinstance(frc_cfg, Sequence) and frc_cfg:
        curves_ready: List[Dict[str, Any]] = []
        px_um = float(config.get("pixel_size_um", 0.85))
        for c_spec in frc_cfg:
            if "freqs_cyc_px" in c_spec and "frc" in c_spec:
                curves_ready.append(dict(c_spec))
            elif "pred_images" in c_spec and "ref_images" in c_spec:
                from PIL import Image

                p_list = list(c_spec["pred_images"])
                r_list = list(c_spec["ref_images"])
                if not p_list or len(p_list) != len(r_list):
                    raise ValueError("pred_images and ref_images must be non-empty sequences of equal length")
                p_arrs: List[np.ndarray] = []
                r_arrs: List[np.ndarray] = []
                for ps, rs in zip(p_list, r_list):
                    p_path = _resolve_contained_path(ps, base_dir=base_dir, workspace_root=workspace_root)
                    r_path = _resolve_contained_path(rs, base_dir=base_dir, workspace_root=workspace_root)
                    if p_path.suffix.lower() not in VALID_IMAGE_EXTS or r_path.suffix.lower() not in VALID_IMAGE_EXTS:
                        raise ValueError(f"Unsupported image extension for Cross-FRC: {p_path.name}, {r_path.name}")
                    with Image.open(p_path) as pim, Image.open(r_path) as rim:
                        p_arrs.append(np.asarray(pim.convert("RGB"), dtype=np.uint8))
                        r_arrs.append(np.asarray(rim.convert("RGB"), dtype=np.uint8))
                curves_ready.append(
                    compute_cohort_cross_frc_curve(
                        p_arrs,
                        r_arrs,
                        pixel_size_um=float(c_spec.get("pixel_size_um", px_um)),
                        label=str(c_spec.get("label", "Cohort Mean")),
                    )
                )
            elif "pred_stack_npy" in c_spec and "ref_stack_npy" in c_spec:
                p_npy = _resolve_contained_path(c_spec["pred_stack_npy"], base_dir=base_dir, workspace_root=workspace_root)
                r_npy = _resolve_contained_path(c_spec["ref_stack_npy"], base_dir=base_dir, workspace_root=workspace_root)
                p_stk = np.load(str(p_npy), allow_pickle=False)
                r_stk = np.load(str(r_npy), allow_pickle=False)
                if p_stk.ndim != 4 or r_stk.ndim != 4 or p_stk.shape[0] != r_stk.shape[0]:
                    raise ValueError(f"Cross-FRC stacks must be matching 4D (N,H,W,3) arrays, got {p_stk.shape} vs {r_stk.shape}")
                max_pairs = int(c_spec.get("max_pairs", p_stk.shape[0]))
                n_use = max(1, min(int(p_stk.shape[0]), max_pairs))
                curves_ready.append(
                    compute_cohort_cross_frc_curve(
                        [p_stk[i] for i in range(n_use)],
                        [r_stk[i] for i in range(n_use)],
                        pixel_size_um=float(c_spec.get("pixel_size_um", px_um)),
                        label=str(c_spec.get("label", p_npy.stem)),
                    )
                )
            elif "pred_image" in c_spec and "ref_image" in c_spec:
                from PIL import Image

                p_path = _resolve_contained_path(c_spec["pred_image"], base_dir=base_dir, workspace_root=workspace_root)
                r_path = _resolve_contained_path(c_spec["ref_image"], base_dir=base_dir, workspace_root=workspace_root)
                if p_path.suffix.lower() not in VALID_IMAGE_EXTS or r_path.suffix.lower() not in VALID_IMAGE_EXTS:
                    raise ValueError(f"Unsupported image extension for Cross-FRC: {p_path.name}, {r_path.name}")
                with Image.open(p_path) as pim, Image.open(r_path) as rim:
                    p_arr = np.asarray(pim.convert("RGB"), dtype=np.uint8)
                    r_arr = np.asarray(rim.convert("RGB"), dtype=np.uint8)
                curves_ready.append(
                    compute_cross_frc_curve(
                        p_arr,
                        r_arr,
                        pixel_size_um=float(c_spec.get("pixel_size_um", px_um)),
                        label=str(c_spec.get("label", p_path.stem)),
                    )
                )
        if curves_ready:
            frc_svg_p = out_p / "fig_cross_frc.svg"
            render_cross_frc_svg(curves_ready, pixel_size_um=px_um, out_path=frc_svg_p)
            summary["cross_frc_summary"] = [
                {"label": c.get("label"), "summary": c.get("summary")} for c in curves_ready
            ]
            summary["artifacts"].append(frc_svg_p.name)

    sum_p = out_p / "q1_evidence_summary.json"
    summary["artifacts"].append(sum_p.name)
    sum_p.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def sample_q1_pack_config_template() -> Dict[str, Any]:
    """Return a zero-PII declarative config template for Wave-5.6 Q1 evidence pack generation."""
    return {
        "pack_name": "CTU_P_Wave56_Q1_Evidence_Pack",
        "pixel_size_um": 0.85,
        "conformal_risk_coverage": {
            "alpha_cluster": 0.20,
            "loss_bound": 1.0,
            "primary_signal": "S_halluc_hybrid",
            "val_signals": {"S_halluc_hybrid": "val_s_halluc.npy", "C4_OD_only": "val_u_c4.npy"},
            "val_errors": "val_tile_errors.npy",
            "val_patients": "val_patients.json",
            "test_signals": {"S_halluc_hybrid": "test_s_halluc.npy", "C4_OD_only": "test_u_c4.npy"},
            "test_errors": "test_tile_errors.npy",
            "test_patients": "test_patients.json",
        },
        "ablation_tables": [
            {
                "table_title": "4X Unpaired Virtual H&E Evolution",
                "track_label": "4X",
                "real_feats": "test_4x_real_phikonv2.npy",
                "real_patients": "test_4x_real_patients.json",
                "stages": [
                    {"name": "he_cut_4x_v1", "description": "Vanilla PatchNCE", "is_baseline": True, "pred_feats": "f_4x_v1.npy", "pred_patients": "test_4x_pred_patients.json"},
                    {"name": "morph_kaiko_4x_v2", "description": "Kaiko-D + deep_pool2", "pred_feats": "f_4x_v2.npy", "pred_patients": "test_4x_pred_patients.json"},
                    {"name": "morph_native_4x_v4", "description": "Naive 16-BN Native", "pred_feats": "f_4x_v4.npy", "pred_patients": "test_4x_pred_patients.json"},
                    {"name": "nx_r3gan_swd_4x_v51_fd", "description": "30-BN Dual-Stream + Mie Guard", "pred_feats": "f_4x_v51_fd.npy", "pred_patients": "test_4x_pred_patients.json"},
                ],
            }
        ],
        "cross_frc_curves": [
            {"label": "4X Bicubic 2.5x", "pred_image": "sr_bicubic.png", "ref_image": "teacher_10x.png"},
            {"label": "ConvNeXt-LIIF + Stage-2 v32", "pred_image": "sr_v32.png", "ref_image": "teacher_10x.png"},
        ],
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CLAIM-2024 Q1 Evidence Packager (Conformal Risk-Coverage, LaTeX Booktabs, Pure-SVG Plots)."
    )
    p.add_argument("--config", type=Path, default=None, help="Path to JSON evidence pack config.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON/MD/LaTeX/SVG bundle.")
    p.add_argument("--workspace-root", type=Path, default=None, help="Optional allowed root for path containment.")
    p.add_argument("--n-boot", type=int, default=1000, help="Bootstrap iterations for patient-cluster KID CIs.")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    p.add_argument("--print-sample-config", action="store_true", help="Print sample Q1 pack JSON config and exit.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.print_sample_config:
        print(json.dumps(sample_q1_pack_config_template(), indent=2, allow_nan=False))
        return 0
    if args.config is None or args.out_dir is None:
        raise SystemExit("ERROR: --config and --out-dir are required (or pass --print-sample-config).")

    ws_root = args.workspace_root.resolve() if args.workspace_root is not None else None
    cfg_path = _resolve_contained_path(args.config, workspace_root=ws_root)
    out_dir = _resolve_contained_path(args.out_dir, workspace_root=ws_root)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    res = build_q1_evidence_pack(
        cfg,
        out_dir=out_dir,
        base_dir=cfg_path.parent,
        workspace_root=ws_root,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    print(json.dumps({"pack_name": res["pack_name"], "artifacts": res["artifacts"]}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

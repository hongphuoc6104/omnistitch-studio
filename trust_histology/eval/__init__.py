"""Hallucination sensors, 4-way Sim2Real morphometry audits, conformal risk control & overlays."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "compute_overlap_hallucination_sensor": (
        ".hallucination_conformal",
        "compute_overlap_hallucination_sensor",
    ),
    "audit_sim2real_cellular_hallucination": (
        ".hallucination_conformal",
        "audit_sim2real_cellular_hallucination",
    ),
    "compute_spearman_corr": (".hallucination_conformal", "compute_spearman_corr"),
    "compute_binary_auroc_auprc": (".hallucination_conformal", "compute_binary_auroc_auprc"),
    "compute_selective_risk_coverage": (
        ".hallucination_conformal",
        "compute_selective_risk_coverage",
    ),
    "enforce_zero_leakage_calibration_eval": (
        ".hallucination_conformal",
        "enforce_zero_leakage_calibration_eval",
    ),
    "calibrate_patient_cluster_conformal_threshold": (
        ".hallucination_conformal",
        "calibrate_patient_cluster_conformal_threshold",
    ),
    "evaluate_lopo_conformal_risk_control": (
        ".hallucination_conformal",
        "evaluate_lopo_conformal_risk_control",
    ),
    "render_non_occluding_cividis_contours": (
        ".hallucination_conformal",
        "render_non_occluding_cividis_contours",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_rel, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_rel, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))

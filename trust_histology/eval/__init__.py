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
    "BenchmarkConfig": (".benchmark_vs_baseline0", "BenchmarkConfig"),
    "discover_default_eval_assets": (
        ".benchmark_vs_baseline0",
        "discover_default_eval_assets",
    ),
    "build_overlap_benchmark_pairs": (
        ".benchmark_vs_baseline0",
        "build_overlap_benchmark_pairs",
    ),
    "extract_native_10x_val_panel_crops": (
        ".benchmark_vs_baseline0",
        "extract_native_10x_val_panel_crops",
    ),
    "extract_real_he_reference_crops": (
        ".benchmark_vs_baseline0",
        "extract_real_he_reference_crops",
    ),
    "build_bigr_glass_ratio_pair": (
        ".benchmark_vs_baseline0",
        "build_bigr_glass_ratio_pair",
    ),
    "build_negative_control_probes": (
        ".benchmark_vs_baseline0",
        "build_negative_control_probes",
    ),
    "apply_dry_mie_grit_perturbation": (
        ".benchmark_vs_baseline0",
        "apply_dry_mie_grit_perturbation",
    ),
    "compute_wasserstein1_quantiles": (
        ".benchmark_vs_baseline0",
        "compute_wasserstein1_quantiles",
    ),
    "compute_rankme": (".benchmark_vs_baseline0", "compute_rankme"),
    "compute_unbiased_rbf_mmd2": (
        ".benchmark_vs_baseline0",
        "compute_unbiased_rbf_mmd2",
    ),
    "compute_multiscale_he_patch_swd": (
        ".benchmark_vs_baseline0",
        "compute_multiscale_he_patch_swd",
    ),
    "compute_worm_ridge_and_chromatic_metrics": (
        ".benchmark_vs_baseline0",
        "compute_worm_ridge_and_chromatic_metrics",
    ),
    "evaluate_axis1_optical_stain_fidelity": (
        ".benchmark_vs_baseline0",
        "evaluate_axis1_optical_stain_fidelity",
    ),
    "evaluate_axis2_overlap_selective_risk": (
        ".benchmark_vs_baseline0",
        "evaluate_axis2_overlap_selective_risk",
    ),
    "evaluate_axis3_negative_controls": (
        ".benchmark_vs_baseline0",
        "evaluate_axis3_negative_controls",
    ),
    "evaluate_axis4_foundation_representation": (
        ".benchmark_vs_baseline0",
        "evaluate_axis4_foundation_representation",
    ),
    "run_head_to_head_benchmark": (
        ".benchmark_vs_baseline0",
        "run_head_to_head_benchmark",
    ),
    "format_head_to_head_table": (
        ".benchmark_vs_baseline0",
        "format_head_to_head_table",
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

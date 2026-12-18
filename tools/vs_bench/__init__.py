"""`vs_bench` — Method-agnostic data, evaluation, tiled inference & Colab sync benchmark for CTU_P."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP = {
    # colab_sync
    "PARALLEL_SLOTS": "colab_sync",
    "ColabSlotSpec": "colab_sync",
    "build_vs_bench_bundle": "colab_sync",
    "exec_remote_file_child": "colab_sync",
    "exec_remote_python": "colab_sync",
    "plan_parallel_3slots": "colab_sync",
    "render_vm_slot_runner_script": "colab_sync",
    "scrub_secrets": "colab_sync",
    "upload_bundle_to_colab": "colab_sync",
    # data
    "DEFAULT_MANIFEST_PATH": "data",
    "SLIDE_WHITE_01": "data",
    "STUDIO_ROOT": "data",
    "WORKSPACE_ROOT": "data",
    "PatientSplitManifest": "data",
    "SlideRecord": "data",
    "VirtualStainingDataset": "data",
    "align_misaligned_pair_3x3": "data",
    "anonymize_patient_id": "data",
    "build_patient_split_from_roots": "data",
    "classify_stain_domain": "data",
    "compute_adaptive_tissue_glass_masks": "data",
    "contained_path": "data",
    "detect_magnification": "data",
    "discover_deduplicated_slides": "data",
    "extract_patient_hash": "data",
    "load_native_rgb_01": "data",
    "load_native_rgb_m11": "data",
    "load_patient_split_manifest": "data",
    "sample_native_tissue_patch": "data",
    "white_balance_he_and_chromatic_mask": "data",
    # judge
    "FROZEN_CTUP_EVAL_V1_SPEC": "judge",
    "compute_aqua_roundtrip_audit": "judge",
    "compute_blur_hallucination_ratio_1to1": "judge",
    "compute_ctump_stain_and_debris_metrics": "judge",
    "compute_file_sha256": "judge",
    "compute_fullfov_seam_bigr_and_oce": "judge",
    "compute_ref_sanity_from_records": "judge",
    "evaluate_frozen_7_gates": "judge",
    "flatfield_white_balance_to_ctump_i0": "judge",
    "get_judge_integrity_metadata": "judge",
    "run_frozen_judge": "judge",
    "segment_nuclei_morphometry_10x": "judge",
    # metrics
    "CANONICAL_V_E": "metrics",
    "CANONICAL_V_H": "metrics",
    "PathologyFeatureExtractor": "metrics",
    "VirtualStainEvaluator": "metrics",
    "compute_cmmd_rbf": "metrics",
    "compute_edge_corr_with_input": "metrics",
    "compute_frechet_distance": "metrics",
    "compute_he_stain_and_glass_diagnostics": "metrics",
    "compute_histofid_floor_ratio": "metrics",
    "compute_kid_polynomial_mmd": "metrics",
    "compute_ms_ssim": "metrics",
    "compute_perceptual_lpips_and_dists": "metrics",
    "compute_psnr": "metrics",
    "compute_ssim_and_scm": "metrics",
    "deconvolve_he_beer_lambert": "metrics",
    "estimate_macenko_stain_vectors": "metrics",
    "to_rgb_01_bchw": "metrics",
    "wasserstein_1d": "metrics",
    # judge
    "CTUP_EVAL_V1_FROZEN_SPEC": "judge",
    "compute_aqua_ctu_roundtrip": "judge",
    "compute_blur_hallucination_ratio": "judge",
    "compute_ctump_stain_physics": "judge",
    "compute_intraluminal_debris_retention": "judge",
    "compute_judge_integrity_metadata": "judge",
    "compute_tiled_seam_metrics": "judge",
    "evaluate_frozen_7_gates": "judge",
    "extract_10x_nuclear_morphometry": "judge",
    "normalize_magnification": "judge",
    "run_frozen_judge": "judge",
    # tiled_infer
    "SlideTileContext": "tiled_infer",
    "build_2d_cosine_window": "tiled_infer",
    "compute_tile_starts": "tiled_infer",
    "infer": "tiled_infer",
    "make_1d_cosine_weights": "tiled_infer",
    "slide_level_instance_norm": "tiled_infer",
    "stream_infer_wsi_tiff": "tiled_infer",
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    submod_name = _EXPORT_MAP.get(name)
    if submod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f".{submod_name}", __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val

"""Shared patient-disjoint cohort loading, optical invariants, and 3x3 overlap graph."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CTUMP_4X_HE_VECTORS": (".cohort_loader", "CTUMP_4X_HE_VECTORS"),
    "CTUMP_10X_HE_VECTORS": (".cohort_loader", "CTUMP_10X_HE_VECTORS"),
    "DEFAULT_STRAY_LIGHT_OD_CEILING": (".cohort_loader", "DEFAULT_STRAY_LIGHT_OD_CEILING"),
    "VALID_IMAGE_EXTS": (".cohort_loader", "VALID_IMAGE_EXTS"),
    "PatientRecord": (".cohort_loader", "PatientRecord"),
    "CohortManifest": (".cohort_loader", "CohortManifest"),
    "CTUPCohortDataset": (".cohort_loader", "CTUPCohortDataset"),
    "assert_patient_disjoint": (".cohort_loader", "assert_patient_disjoint"),
    "resolve_contained_path": (".cohort_loader", "resolve_contained_path"),
    "load_cohort_manifest": (".cohort_loader", "load_cohort_manifest"),
    "build_synthetic_cohort_manifest": (".cohort_loader", "build_synthetic_cohort_manifest"),
    "compute_native_laplacian_variance": (".cohort_loader", "compute_native_laplacian_variance"),
    "rgb_to_optical_density": (".cohort_loader", "rgb_to_optical_density"),
    "optical_density_to_rgb": (".cohort_loader", "optical_density_to_rgb"),
    "unmix_he_concentrations": (".cohort_loader", "unmix_he_concentrations"),
    "apply_stray_light_od_ceiling": (".cohort_loader", "apply_stray_light_od_ceiling"),
    "compute_heme_qband_channel": (".cohort_loader", "compute_heme_qband_channel"),
    "OverlapEdge": (".overlap_graph", "OverlapEdge"),
    "OverlapGraph": (".overlap_graph", "OverlapGraph"),
    "OverlapPairDataset": (".overlap_graph", "OverlapPairDataset"),
    "validate_homography_3x3": (".overlap_graph", "validate_homography_3x3"),
    "compose_homographies_3x3": (".overlap_graph", "compose_homographies_3x3"),
    "invert_homography_3x3": (".overlap_graph", "invert_homography_3x3"),
    "warp_perspective_3x3": (".overlap_graph", "warp_perspective_3x3"),
    "project_points_3x3": (".overlap_graph", "project_points_3x3"),
    "compute_overlap_polygon_and_bbox": (".overlap_graph", "compute_overlap_polygon_and_bbox"),
    "estimate_homography_3x3_ransac": (".overlap_graph", "estimate_homography_3x3_ransac"),
    "extract_aligned_overlap_crop_pair": (".overlap_graph", "extract_aligned_overlap_crop_pair"),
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

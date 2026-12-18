"""
CTU-HistoSynth v9.0 — Clean-slate virtual H&E staining package.

Exports core data pipeline utilities and placeholder lazy module accessors.
"""

from .data_pipeline import (
    UnpairedTissuePatchDataset,
    compute_clean_tissue_and_glass_masks,
    extract_coarse_structural_envelope,
    normalize_gt_and_extract_chromatic_mask,
    sample_tissue_dense_crop,
)

__all__ = [
    "UnpairedTissuePatchDataset",
    "compute_clean_tissue_and_glass_masks",
    "extract_coarse_structural_envelope",
    "normalize_gt_and_extract_chromatic_mask",
    "sample_tissue_dense_crop",
]

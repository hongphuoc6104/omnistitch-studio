"""Track A: Overlap-Equivariant Stochastic Flow Bridge & Shortcut Hallucination Sampler.

Uses PEP 562 lazy attribute loading so `python3 -m track_a_bridge.trainer` (or
`python3 -m trust_histology.track_a_bridge.trainer`) executes with zero `RuntimeWarning`.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # models.py
    "CTUMP_SLIDE_I0": (".models", "CTUMP_SLIDE_I0"),
    "CTUMP_STAIN_VECTORS": (".models", "CTUMP_STAIN_VECTORS"),
    "STRAY_LIGHT_GAMMA": (".models", "STRAY_LIGHT_GAMMA"),
    "STRAY_LIGHT_OD_CEILING": (".models", "STRAY_LIGHT_OD_CEILING"),
    "normalize_mag": (".models", "normalize_mag"),
    "compute_adaptive_tissue_glass_masks": (".models", "compute_adaptive_tissue_glass_masks"),
    "white_balance_he_and_chromatic_mask": (".models", "white_balance_he_and_chromatic_mask"),
    "deconvolve_ctump_od": (".models", "deconvolve_ctump_od"),
    "apply_stray_light_od_ceiling": (".models", "apply_stray_light_od_ceiling"),
    "apply_nuclear_cytoplasmic_steric_exclusion": (".models", "apply_nuclear_cytoplasmic_steric_exclusion"),
    "extract_physical_gland_conditioning": (".models", "extract_physical_gland_conditioning"),
    "PixelLayerNorm2d": (".models", "PixelLayerNorm2d"),
    "BlurDownsample2d": (".models", "BlurDownsample2d"),
    "BlurUpsample2d": (".models", "BlurUpsample2d"),
    "SinusoidalTimeShortcutEmbed": (".models", "SinusoidalTimeShortcutEmbed"),
    "ConvNeXtAdaLNBlock": (".models", "ConvNeXtAdaLNBlock"),
    "CalibratedBeerLambertHead": (".models", "CalibratedBeerLambertHead"),
    "OverlapStochasticBridgeNet": (".models", "OverlapStochasticBridgeNet"),
    "ExponentialMovingAverage": (".models", "ExponentialMovingAverage"),
    # losses.py
    "warp_perspective_3x3_torch": (".losses", "warp_perspective_3x3_torch"),
    "extract_od_structure_descriptor": (".losses", "extract_od_structure_descriptor"),
    "UnbalancedSinkhornOTCoupler": (".losses", "UnbalancedSinkhornOTCoupler"),
    "MultiScaleConvolutionalSWDLoss": (".losses", "MultiScaleConvolutionalSWDLoss"),
    "compute_shortcut_self_consistency_loss": (".losses", "compute_shortcut_self_consistency_loss"),
    "compute_multiview_overlap_loss": (".losses", "compute_multiview_overlap_loss"),
    "compute_glass_and_stray_light_loss": (".losses", "compute_glass_and_stray_light_loss"),
    "TrackABridgeLossSuite": (".losses", "TrackABridgeLossSuite"),
    # trainer.py
    "TrackATrainConfig": (".trainer", "TrackATrainConfig"),
    "TrackATrainer": (".trainer", "TrackATrainer"),
    "SyntheticHistologySmokeDataset": (".trainer", "SyntheticHistologySmokeDataset"),
    "TrackABridgeDataset": (".trainer", "TrackABridgeDataset"),
    "contained_path": (".trainer", "contained_path"),
    "load_cohort_split_hashes": (".trainer", "load_cohort_split_hashes"),
    "load_overlap_manifest": (".trainer", "load_overlap_manifest"),
    "build_safe_checkpoint": (".trainer", "build_safe_checkpoint"),
    "load_safe_weights": (".trainer", "load_safe_weights"),
    "parse_args": (".trainer", "parse_args"),
    "main": (".trainer", "main"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        rel_mod, attr = _EXPORTS[name]
        module = importlib.import_module(rel_mod, package=__name__)
        val = getattr(module, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals().keys()) | set(__all__))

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
    "compute_2d_hessian_eigenvalues": (".models", "compute_2d_hessian_eigenvalues"),
    "compute_heme_qband_gate": (".models", "compute_heme_qband_gate"),
    "project_latent_to_2ch": (".models", "project_latent_to_2ch"),
    "extract_physical_gland_conditioning": (".models", "extract_physical_gland_conditioning"),
    "compute_domain_shared_od_tensor": (".models", "compute_domain_shared_od_tensor"),
    "PixelLayerNorm2d": (".models", "PixelLayerNorm2d"),
    "SymBlurDownsample2d": (".models", "SymBlurDownsample2d"),
    "BlurDownsample2d": (".models", "BlurDownsample2d"),
    "BlurUpsample2d": (".models", "BlurUpsample2d"),
    "SinusoidalTimeShortcutEmbed": (".models", "SinusoidalTimeShortcutEmbed"),
    "ConvNeXtAdaLNBlock": (".models", "ConvNeXtAdaLNBlock"),
    "ConvNeXtContextBlock": (".models", "ConvNeXtContextBlock"),
    "PhysicalODContextEncoder": (".models", "PhysicalODContextEncoder"),
    "CalibratedBeerLambertHead": (".models", "CalibratedBeerLambertHead"),
    "OverlapStochasticBridgeNet": (".models", "OverlapStochasticBridgeNet"),
    "ExponentialMovingAverage": (".models", "ExponentialMovingAverage"),
    # losses.py
    "ALLOWED_OPEN_PFM_TEACHERS": (".losses", "ALLOWED_OPEN_PFM_TEACHERS"),
    "warp_perspective_3x3_torch": (".losses", "warp_perspective_3x3_torch"),
    "extract_od_structure_descriptor": (".losses", "extract_od_structure_descriptor"),
    "build_ot_aligned_od_target": (".losses", "build_ot_aligned_od_target"),
    "UnbalancedSinkhornOTCoupler": (".losses", "UnbalancedSinkhornOTCoupler"),
    "MultiScaleConvolutionalSWDLoss": (".losses", "MultiScaleConvolutionalSWDLoss"),
    "compute_anti_worm_morphology_loss": (".losses", "compute_anti_worm_morphology_loss"),
    "compute_heme_exclusion_loss": (".losses", "compute_heme_exclusion_loss"),
    "compute_ambiguity_diversity_loss": (".losses", "compute_ambiguity_diversity_loss"),
    "compute_sb_lowpass_kinetic_loss": (".losses", "compute_sb_lowpass_kinetic_loss"),
    "compute_gi_cytology_safety_loss": (".losses", "compute_gi_cytology_safety_loss"),
    "compute_shortcut_self_consistency_loss": (".losses", "compute_shortcut_self_consistency_loss"),
    "compute_multiview_overlap_loss": (".losses", "compute_multiview_overlap_loss"),
    "compute_glass_and_stray_light_loss": (".losses", "compute_glass_and_stray_light_loss"),
    "OptionalOpenPFMSWDLoss": (".losses", "OptionalOpenPFMSWDLoss"),
    "TrackABridgeLossSuite": (".losses", "TrackABridgeLossSuite"),
    # trainer.py
    "TRACK_A_WISEFT_DEFAULT_ALPHAS": (".trainer", "TRACK_A_WISEFT_DEFAULT_ALPHAS"),
    "TrackATrainConfig": (".trainer", "TrackATrainConfig"),
    "TrackATrainer": (".trainer", "TrackATrainer"),
    "SyntheticHistologySmokeDataset": (".trainer", "SyntheticHistologySmokeDataset"),
    "TrackABridgeDataset": (".trainer", "TrackABridgeDataset"),
    "contained_path": (".trainer", "contained_path"),
    "load_cohort_split_hashes": (".trainer", "load_cohort_split_hashes"),
    "load_overlap_manifest": (".trainer", "load_overlap_manifest"),
    "load_track_a_yaml_config": (".trainer", "load_track_a_yaml_config"),
    "build_safe_checkpoint": (".trainer", "build_safe_checkpoint"),
    "load_safe_weights": (".trainer", "load_safe_weights"),
    "blend_wise_ft_track_a": (".trainer", "blend_wise_ft_track_a"),
    "build_arg_parser": (".trainer", "build_arg_parser"),
    "parse_args": (".trainer", "parse_args"),
    "run_training": (".trainer", "run_training"),
    "run_smoke_test": (".trainer", "run_smoke_test"),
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

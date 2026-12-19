"""Track B (`BioSim2Real-PanopticNet`): Bi-Directional Sim2Real Virtual De-Staining & Closed-Loop Morphometry.

Uses PEP 562 lazy exports so `python3 -W error::RuntimeWarning -m track_b_sim2real.trainer`
executes with zero RuntimeWarnings both standalone and inside `trust_histology.track_b_sim2real`.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CTUMP_OPTICS_PROFILES": (".optics_sim2real", "CTUMP_OPTICS_PROFILES"),
    "CTUMP_WHITE_BALANCED_I0": (".optics_sim2real", "CTUMP_WHITE_BALANCED_I0"),
    "STRAY_LIGHT_OD_CEILING": (".optics_sim2real", "STRAY_LIGHT_OD_CEILING"),
    "DifferentialAiryOTF": (".optics_sim2real", "DifferentialAiryOTF"),
    "MKTV8ForwardPhysics": (".optics_sim2real", "MKTV8ForwardPhysics"),
    "MKTV8PhysicsParams": (".optics_sim2real", "MKTV8PhysicsParams"),
    "PRDegradNetV2": (".optics_sim2real", "PRDegradNetV2"),
    "PixelLayerNorm2d": (".optics_sim2real", "PixelLayerNorm2d"),
    "SpectralHaarPatchCritic": (".optics_sim2real", "SpectralHaarPatchCritic"),
    "SyntheticNegativeControlSynthesizer": (".optics_sim2real", "SyntheticNegativeControlSynthesizer"),
    "align_sim2real_contrast_hp_torch": (".optics_sim2real", "align_sim2real_contrast_hp_torch"),
    "beer_lambert_render_torch": (".optics_sim2real", "beer_lambert_render_torch"),
    "beer_lambert_unmix_torch": (".optics_sim2real", "beer_lambert_unmix_torch"),
    "compute_local_clean_glass_mask": (".optics_sim2real", "compute_local_clean_glass_mask"),
    "compute_mie_orthogonal_heme_excess": (".optics_sim2real", "compute_mie_orthogonal_heme_excess"),
    "compute_native_laplacian_var": (".optics_sim2real", "compute_native_laplacian_var"),
    "estimate_adaptive_tissue_mask": (".optics_sim2real", "estimate_adaptive_tissue_mask"),
    "harmonize_unstained_input_torch": (".optics_sim2real", "harmonize_unstained_input_torch"),
    "run_steganography_audit": (".optics_sim2real", "run_steganography_audit"),
    "ste_uint8_sensor_barrier": (".optics_sim2real", "ste_uint8_sensor_barrier"),
    "white_balance_he_torch": (".optics_sim2real", "white_balance_he_torch"),
    "LIZARD_CLASS_NAMES": (".models", "LIZARD_CLASS_NAMES"),
    "MAJOR_4_CLASS_INDICES": (".models", "MAJOR_4_CLASS_INDICES"),
    "RARE_GRANULOCYTE_INDICES": (".models", "RARE_GRANULOCYTE_INDICES"),
    "BioSim2RealPanopticNet": (".models", "BioSim2RealPanopticNet"),
    "CompactHEPanopticTeacher": (".models", "CompactHEPanopticTeacher"),
    "ConvNeXtV2Block": (".models", "ConvNeXtV2Block"),
    "SAGEGlandExpertHead": (".models", "SAGEGlandExpertHead"),
    "warp_feature_homography_3x3": (".models", "warp_feature_homography_3x3"),
    "DifferentiableBettiGlandLoss": (".losses", "DifferentiableBettiGlandLoss"),
    "EvidentialDirichletLoss": (".losses", "EvidentialDirichletLoss"),
    "HeteroscedasticBeerLambertODLoss": (".losses", "HeteroscedasticBeerLambertODLoss"),
    "HoVerNeXtInstanceLoss": (".losses", "HoVerNeXtInstanceLoss"),
    "MATCHTopoConsistencyLoss": (".losses", "MATCHTopoConsistencyLoss"),
    "MultiScale2DChromaticPatchSWDLoss": (".losses", "MultiScale2DChromaticPatchSWDLoss"),
    "MultiViewOverlapEquivarianceLoss": (".losses", "MultiViewOverlapEquivarianceLoss"),
    "PanopticTwoToneChromaticCouplingLoss": (".losses", "PanopticTwoToneChromaticCouplingLoss"),
    "RealDomainNuclearSelfTrainingLoss": (".losses", "RealDomainNuclearSelfTrainingLoss"),
    "SoftDeadzoneBeerLambertChromatinLoss": (".losses", "SoftDeadzoneBeerLambertChromatinLoss"),
    "TissueStratifiedPatchSWDLoss": (".losses", "TissueStratifiedPatchSWDLoss"),
    "calibrate_patient_cluster_conformal": (".losses", "calibrate_patient_cluster_conformal"),
    "compute_2d_fft_log_psd_loss": (".losses", "compute_2d_fft_log_psd_loss"),
    "compute_four_way_panoptic_audit": (".losses", "compute_four_way_panoptic_audit"),
    "compute_hallucination_nonconformity_score": (".losses", "compute_hallucination_nonconformity_score"),
    "compute_planar_betti_numbers": (".losses", "compute_planar_betti_numbers"),
    "compute_stage1_contrast_loss": (".losses", "compute_stage1_contrast_loss"),
    "RealOverlapPairSampler": (".trainer", "RealOverlapPairSampler"),
    "RealPublicGIPanopticSampler": (".trainer", "RealPublicGIPanopticSampler"),
    "TrackBConfig": (".trainer", "TrackBConfig"),
    "TrackBTrainer": (".trainer", "TrackBTrainer"),
    "apply_track_b_stage_selective_wiseft": (".trainer", "apply_track_b_stage_selective_wiseft"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_mod, attr = _EXPORTS[name]
    mod = importlib.import_module(rel_mod, package=__name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val

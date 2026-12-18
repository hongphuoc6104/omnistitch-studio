"""HE-CUT: long-train contrastive unpaired translation THÔ -> lab-realistic H&E."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Tuple

from .losses import LeCamEMA, PatchNCELoss, lsgan_d_loss, lsgan_g_loss, multilayer_nce
from .networks import (
    BlurPool,
    MultiScalePatchDiscriminator,
    PatchDiscriminator,
    PatchSampleMLP,
    ResnetGenerator,
    feature_channels,
)

# Lazy re-exports for CLI-runnable submodules so `python -m tools.vs_methods.he_cut.<mod>`
# executes cleanly without runpy's "found in sys.modules" RuntimeWarning.
_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "BankDataset": (".patch_bank", "BankDataset"),
    "build_bank": (".patch_bank", "build_bank"),
    "crop_laplacian_var": (".patch_bank", "crop_laplacian_var"),
    "downsample_10x_to_4x": (".patch_bank", "downsample_10x_to_4x"),
    "normalize_pixel_pitch": (".patch_bank", "normalize_pixel_pitch"),
    "sample_crops_from_slide": (".patch_bank", "sample_crops_from_slide"),
    "tissue_fraction_map": (".patch_bank", "tissue_fraction_map"),
    "Trainer": (".train", "Trainer"),
    "InceptionFeat": (".train", "InceptionFeat"),
    "PhikonV2Feat": (".train", "PhikonV2Feat"),
    "build_argparser": (".train", "build_argparser"),
    "resolve_mag_defaults": (".train", "resolve_mag_defaults"),
    "ema_update": (".train", "ema_update"),
    "kid": (".train", "kid"),
    "load_generator": (".infer", "load_generator"),
    "compute_tile_starts": (".infer", "compute_tile_starts"),
    "make_1d_blend_weights": (".infer", "make_1d_blend_weights"),
    "infer_tiled": (".infer", "infer_tiled"),
    "infer_file": (".infer", "infer_file"),
    "apply_isolated_micro_dust_lock": (".infer", "apply_isolated_micro_dust_lock"),
    "resolve_dust_lock_area": (".infer", "resolve_dust_lock_area"),
    "SRPairRegistrationResult": (".sr_pair_builder", "SRPairRegistrationResult"),
    "register_4x_10x_tho_3x3": (".sr_pair_builder", "register_4x_10x_tho_3x3"),
    "extract_isotopic_sr_crops": (".sr_pair_builder", "extract_isotopic_sr_crops"),
    "build_sr_pair_bank": (".sr_pair_builder", "build_sr_pair_bank"),
    "ResnetSR25xGenerator": (".sr_net", "ResnetSR25xGenerator"),
    "RRDBSR25xGenerator": (".sr_net", "RRDBSR25xGenerator"),
    "ConvNeXtLIIFSR25xGenerator": (".sr_net", "ConvNeXtLIIFSR25xGenerator"),
    "FrequencyGatedDeGritStem": (".sr_net", "FrequencyGatedDeGritStem"),
    "SimpleGate": (".sr_net", "SimpleGate"),
    "LIIFCoord25xHead": (".sr_net", "LIIFCoord25xHead"),
    "LocalChannelAttention": (".sr_net", "LocalChannelAttention"),
    "PixelShuffle2xBlock": (".sr_net", "PixelShuffle2xBlock"),
    "Upsample25xResidualHead": (".sr_net", "Upsample25xResidualHead"),
    "build_sr_generator": (".sr_net", "build_sr_generator"),
    "warm_start_sr_from_4x_ckpt": (".sr_net", "warm_start_sr_from_4x_ckpt"),
    "SRPairedBankDataset": (".sr_train", "SRPairedBankDataset"),
    "SRTrainer": (".sr_train", "SRTrainer"),
    "shift_tolerant_patch_l1_loss": (".sr_train", "shift_tolerant_patch_l1_loss"),
    "focal_log_fft_amp_loss": (".sr_train", "focal_log_fft_amp_loss"),
    "kaiko_patch_token_cobi_loss": (".sr_train", "kaiko_patch_token_cobi_loss"),
    "compute_cross_frc": (".sr_eval_metrics", "compute_cross_frc"),
    "compute_morphometry_parity": (".sr_eval_metrics", "compute_morphometry_parity"),
    "compute_optical_reproj_and_lapvar": (".sr_eval_metrics", "compute_optical_reproj_and_lapvar"),
    "evaluate_isotopic_triplet": (".sr_eval_metrics", "evaluate_isotopic_triplet"),
    "load_sr_generator": (".sr_infer", "load_sr_generator"),
    "sr_infer_tiled": (".sr_infer", "sr_infer_tiled"),
    "sr_infer_file": (".sr_infer", "sr_infer_file"),
    "build_sr_comparison_panel": (".sr_infer", "build_sr_comparison_panel"),
    "PairedBankDataset": (".paired_bank", "PairedBankDataset"),
    "build_paired_bank": (".paired_bank", "build_paired_bank"),
    "align_serial_pair_3x3": (".paired_bank", "align_serial_pair_3x3"),
    "Phase2Config": (".asp", "Phase2Config"),
    "Phase2Loss": (".asp", "Phase2Loss"),
    "RegGANConfig": (".reggan", "RegGANConfig"),
    "RegGANPhase2Loss": (".reggan", "RegGANPhase2Loss"),
    "FreezeSchedule": (".finetune", "FreezeSchedule"),
    "GroupState": (".finetune", "GroupState"),
    "PartialLoadReport": (".finetune", "PartialLoadReport"),
    "load_partial_init": (".finetune", "load_partial_init"),
    "parse_freeze_spec": (".finetune", "parse_freeze_spec"),
    "build_generator_param_groups": (".finetune", "build_generator_param_groups"),
    "build_discriminator_param_groups": (".finetune", "build_discriminator_param_groups"),
    "ProjectedDiscriminator": (".proj_disc", "ProjectedDiscriminator"),
    "CombinedDiscriminator": (".proj_disc", "CombinedDiscriminator"),
    "build_discriminator": (".proj_disc", "build_discriminator"),
}

__all__ = [
    "BlurPool",
    "ResnetGenerator",
    "PatchDiscriminator",
    "MultiScalePatchDiscriminator",
    "PatchSampleMLP",
    "feature_channels",
    "LeCamEMA",
    "PatchNCELoss",
    "lsgan_d_loss",
    "lsgan_g_loss",
    "multilayer_nce",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

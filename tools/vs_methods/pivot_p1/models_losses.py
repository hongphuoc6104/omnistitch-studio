"""Core Architecture & Two-Stream Losses for Pivot P1: CTUMP-Guided Multi-Scale D-VST (`#309/#310/#313`).

Unified with `tools.vs_methods.slot_b.pivot_p1` with all 6 Verifier fixes (`BUG-B1`..`BUG-B6`) applied:
- `BUG-B4`: `get_ctump_stain_vectors` unpacked as 3-tuple `(v_h, v_e, i0)` of `torch.Tensor`s.
- `BUG-B5`: `MultiScaleConvSWDLoss(in_channels=2)`, `self.lecam = LeCamEMA()` on `PivotP1LossSuite`,
  and `degrad_module(y_sub_01, return_dict=True)` handling.
- `BUG-B6`: `bf16` (with `fp16` fallback) frozen DiT/VAE casting + `torch.amp.autocast` around `self.unet(...)`
  inside `predict_dit_eps_8ch` so promoted `FP32` `pos_embed.proj` / `attn_adapter` weights never mismatch
  frozen `bf16`/`fp16` DiT blocks during un-autocasted `VAL`.
"""

from __future__ import annotations

from tools.vs_methods.slot_b.pivot_p1 import (
    CTUMPBeerLambertConeCalibrator,
    CTUMPGuidedDVSTGenerator,
    DEFAULT_DRIVE_WEIGHTS_CACHE,
    DEFAULT_DVST_REPO_DIR,
    DEFAULT_DVST_WEIGHTS_DIR,
    DryToMountedTransmittanceAdapter,
    MAX_SRC_VECTOR_ANGLE_DEG,
    PIVOT_P1_ALIASES,
    PivotP1Config,
    PivotP1LossSuite,
    ResidualODRefiner4X,
    compute_1_4_structural_patchnce_loss,
    compute_od_quantile_match_loss,
    compute_relative_mtf_blur_loss,
    compute_slide_global_flatfield_and_ext_glass_fp32,
    compute_virtual_10x_scale_s,
    downsample_od_lanczos_bicubic_antialias,
    ensure_dvst_assets_on_colab,
    flatfield_and_exterior_glass_mask_fp32,
    inject_dora_into_last_dit_blocks,
    sample_x0_hat_timesteps_250_500,
)

__all__ = [
    "CTUMPBeerLambertConeCalibrator",
    "CTUMPGuidedDVSTGenerator",
    "DEFAULT_DRIVE_WEIGHTS_CACHE",
    "DEFAULT_DVST_REPO_DIR",
    "DEFAULT_DVST_WEIGHTS_DIR",
    "DryToMountedTransmittanceAdapter",
    "MAX_SRC_VECTOR_ANGLE_DEG",
    "PIVOT_P1_ALIASES",
    "PivotP1Config",
    "PivotP1LossSuite",
    "ResidualODRefiner4X",
    "compute_1_4_structural_patchnce_loss",
    "compute_od_quantile_match_loss",
    "compute_relative_mtf_blur_loss",
    "compute_slide_global_flatfield_and_ext_glass_fp32",
    "compute_virtual_10x_scale_s",
    "downsample_od_lanczos_bicubic_antialias",
    "ensure_dvst_assets_on_colab",
    "flatfield_and_exterior_glass_mask_fp32",
    "inject_dora_into_last_dit_blocks",
    "sample_x0_hat_timesteps_250_500",
]

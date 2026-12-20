"""Shared Wave-5 Foundation R3GAN, Anti-Aliasing, PatchNCE & WiSE-FT primitives."""

from __future__ import annotations

from .foundation_r3gan import (
    HaarWaveletHFDiscriminator,
    OrthogonalPathologyProjectedDiscriminator,
    PatchSampleMLP,
    R3GANFoundationLossEngine,
    SymBlurPool4,
    _select_cuda_amp_dtype,
    compute_multilayer_patchnce,
    ensure_spectral_norm_initialized,
    estimate_batch_native_i0,
    layer_selective_wiseft_blend,
)

__all__ = [
    "_select_cuda_amp_dtype",
    "SymBlurPool4",
    "ensure_spectral_norm_initialized",
    "estimate_batch_native_i0",
    "HaarWaveletHFDiscriminator",
    "OrthogonalPathologyProjectedDiscriminator",
    "R3GANFoundationLossEngine",
    "PatchSampleMLP",
    "compute_multilayer_patchnce",
    "layer_selective_wiseft_blend",
]

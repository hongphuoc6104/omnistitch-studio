"""Pivot P1 (`@trainer-2`, Slot B): CTUMP-Guided Multi-Scale D-VST (`PIVOT_PLAN.md` §2, APPROVED `#310/#313`).

Combines:
- `P1.1`: Flat-field illumination white-balance to `CTUMP_SLIDE_I0_RGB` + exterior-only biopsy-hull glass mask `m_ext_glass` (`0` interior lumen punching -> `debris_ret >= 0.92`, `glass_cleanliness >= 0.968`).
- `P1.2`: Dynamic `Virtual-10X Pitch Bridge` `s = clamp(2.0 * 1920 / W, 1.25, 2.25)` for `4X` (`#310.4`) + chromophore-conserving Beer-Lambert `area` pooling + `ResidualODRefiner4X`.
- `P1.3`: `FP32` `CTUMPBeerLambertConeCalibrator` (`register_buffer("knot_x")`, `+-18 deg` bounded source vectors `#310.1`, monotone 3-knot OD spline, fixed CTUMP `v_H, v_E` -> `theta_H, theta_E <= 2.5 deg`).
- `P1.4`: Two-stream zero-misalignment training (`FP32` `DoRA Rank-16` on last 8 DiT blocks + `attn_adapter` + `pos_embed.proj`; 8-ch `noise_pred[:, :4]` slicing & `t in [250, 500]` low-pass SDEdit `#310.2`; `0%` evaluator FM leakage).
- `P1.5`: Coordinate-locked global latent noise `Z_global` (`seed=2026`) batched `8`-step `DPM-Solver++(2M)` Full-FOV inference (`BIGR <= 1.03, OCE <= 0.008`).
"""

from .models_losses import (
    CTUMPBeerLambertConeCalibrator,
    CTUMPGuidedDVSTGenerator,
    PivotP1Config,
    PivotP1LossSuite,
    ResidualODRefiner4X,
    compute_virtual_10x_scale_s,
    ensure_dvst_assets_on_colab,
    flatfield_and_exterior_glass_mask_fp32,
    inject_dora_into_last_dit_blocks,
)

__all__ = [
    "CTUMPBeerLambertConeCalibrator",
    "CTUMPGuidedDVSTGenerator",
    "PivotP1Config",
    "PivotP1LossSuite",
    "ResidualODRefiner4X",
    "compute_virtual_10x_scale_s",
    "ensure_dvst_assets_on_colab",
    "flatfield_and_exterior_glass_mask_fp32",
    "inject_dora_into_last_dit_blocks",
]

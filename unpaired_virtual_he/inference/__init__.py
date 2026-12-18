"""Background transmittance estimation and pure raw cosine-windowed tiled inference."""

from .background import (
    compute_adaptive_tissue_glass_masks,
    compute_stray_light_od_ceiling,
    estimate_background_transmittance,
)
from .tiled_infer import (
    compute_native_frame_metrics,
    compute_tile_starts,
    infer_tiled_raw,
    load_generator_safe,
    make_1d_cosine_weights,
)

__all__ = [
    "estimate_background_transmittance",
    "compute_adaptive_tissue_glass_masks",
    "compute_stray_light_od_ceiling",
    "compute_tile_starts",
    "make_1d_cosine_weights",
    "load_generator_safe",
    "infer_tiled_raw",
    "compute_native_frame_metrics",
]

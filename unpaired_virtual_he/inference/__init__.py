"""Background transmittance estimation and pure raw cosine-windowed tiled inference."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "estimate_background_transmittance": (".background", "estimate_background_transmittance"),
    "compute_adaptive_tissue_glass_masks": (".background", "compute_adaptive_tissue_glass_masks"),
    "compute_stray_light_od_ceiling": (".background", "compute_stray_light_od_ceiling"),
    "compute_tile_starts": (".tiled_infer", "compute_tile_starts"),
    "make_1d_cosine_weights": (".tiled_infer", "make_1d_cosine_weights"),
    "load_generator_safe": (".tiled_infer", "load_generator_safe"),
    "infer_tiled_raw": (".tiled_infer", "infer_tiled_raw"),
    "compute_native_frame_metrics": (".tiled_infer", "compute_native_frame_metrics"),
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


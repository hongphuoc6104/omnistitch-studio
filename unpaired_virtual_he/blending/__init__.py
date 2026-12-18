"""13-stage weight divergence profiling and Resolution-Adaptive Stage-Selective Blending."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "StageDivergenceRow": (".stage_profiler", "StageDivergenceRow"),
    "profile_13_stage_divergence": (".stage_profiler", "profile_13_stage_divergence"),
    "BLEND_PRESETS": (".weight_blending", "BLEND_PRESETS"),
    "blend_stage_selective": (".weight_blending", "blend_stage_selective"),
    "build_generator_from_state_dict": (".weight_blending", "build_generator_from_state_dict"),
    "load_safe_state_dict": (".weight_blending", "load_safe_state_dict"),
    "save_safe_state_dict": (".weight_blending", "save_safe_state_dict"),
    "recalibrate_batchnorm_stats": (".weight_blending", "recalibrate_batchnorm_stats"),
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


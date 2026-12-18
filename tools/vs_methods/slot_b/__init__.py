"""Slot B (`@trainer-2`) Virtual Staining Training, Physics, Evaluation & Colab Queue Package.

Modular structure enforcing `#184` anti-collision file ownership:
- `ema_ckpt.py`: AMP `bf16` + `FP32` critical guard (`CASE-034/035`), Karras Post-hoc EMA
  + live FP32 EMA, atomic Drive checkpointing (`shared_runs/<job_id>/`) & resume (`CASE-020/032`),
  and train/validation wall-clock budget reservation (`CASE-023`).
- `common_physics.py`: CTUMP empirical `4X` & `10X` Beer-Lambert `FP32` stain physics,
  `PixelLayerNorm2d`, `GlandStructureExtractor` (0 shallow `1:1`/`1/2` skips), and shared
  anti-zebra / serial-section losses (`MS-CSW`, `2D-FFT`, `Hessian`, `SerialFUOT`).
- `data_eval.py`: `vs_bench` train loaders (`0%` `test` access) + `CTU_P-EVAL v1.0` 7-gate
  (`G1-G7`) validation & 1:1 native crop panel generator.
- `colab_runner.py`: Deterministic PAX `.tar.gz` packager & Drive job-queue dispatcher
  with seamless cross-account failover (`ultra_b` -> `ultra_a` / CLI L4).
- `models_losses.py`: Slot B method architecture & objective per `METHOD_SELECTION.md`.
- `train.py`: Unified smoke-test & full-training CLI entrypoint.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_SUBMODULES = (
    "core",
    "ema_ckpt",
    "common_physics",
    "data_eval",
    "colab_runner",
    "models_losses",
    "pivot_p1",
    "train",
)

__all__ = list(_LAZY_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

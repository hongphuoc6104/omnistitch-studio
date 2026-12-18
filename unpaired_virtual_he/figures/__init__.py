"""Reproducible 600 DPI pure-black (#000000) figure builder for AMI 2027 & NCKH SV 2026."""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "TABLE2_13STAGE_DRIFT": (".build_paper_figures", "TABLE2_13STAGE_DRIFT"),
    "TABLE3_RAW_PARETO": (".build_paper_figures", "TABLE3_RAW_PARETO"),
    "assert_figure_readability": (".build_paper_figures", "assert_figure_readability"),
    "build_mechanism_figure": (".build_paper_figures", "build_mechanism_figure"),
    "build_multiscale_comparison_plate": (".build_paper_figures", "build_multiscale_comparison_plate"),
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


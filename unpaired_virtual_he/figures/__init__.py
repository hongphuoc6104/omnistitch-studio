"""Reproducible 600 DPI pure-black (#000000) figure builder for AMI 2027 & NCKH SV 2026."""

from .build_paper_figures import (
    TABLE2_13STAGE_DRIFT,
    TABLE3_RAW_PARETO,
    assert_figure_readability,
    build_mechanism_figure,
    build_multiscale_comparison_plate,
)

__all__ = [
    "TABLE2_13STAGE_DRIFT",
    "TABLE3_RAW_PARETO",
    "assert_figure_readability",
    "build_mechanism_figure",
    "build_multiscale_comparison_plate",
]

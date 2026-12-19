"""Trust-Calibrated & Morphometry-Verified Generative/Computational Histology.

Standalone Graduation Thesis framework (branch ``feat/lvtn-trust-calibrated-histology``)
implementing three parallel experimental tracks over a frozen NCKH deterministic baseline
(``unpaired_virtual_he/``):

- ``data``: Patient-disjoint ``35/5/6`` cohort loader, native 1:1 sensor ``Var(∇²I)``
  focus assessment, Beer-Lambert optical density helpers, and homogeneous ``3x3``
  multi-view physical overlap graph & pair sampler.
- ``eval``: Zero-GT same-cell overlap hallucination sensor (``Δ_overlap``), 4-way
  Sim2Real cellular recovery vs. phantom hallucination audit, patient-cluster LOPO
  Conformal Selective Risk Control (``tau_hat``, ``AURC``, ``E-AURC``), and non-occluding
  ``Cividis`` risk contour rendering.
- ``track_a_bridge``: Overlap-Equivariant Stochastic Flow Bridge + Shortcut few-step
  posterior sampler (GPU Slot 1).
- ``track_b_sim2real``: Physics-Calibrated Anti-Stego Sim2Real + Closed-Loop Cellular &
  Glandular Morphometry (GPU Slot 2).
- ``track_c_foundation``: Stain-Free Cross-Modal Foundation Alignment + Conformal
  Hallucination Risk Control & Whole-Strip Gated MIL (GPU Slot 3).
- ``train_tournament``: Unified deterministic CLI dispatcher (``--track {a,b,c}``).
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

__version__ = "0.1.0"

_LAZY_SUBMODULES: Dict[str, str] = {
    "data": ".data",
    "eval": ".eval",
    "track_a_bridge": ".track_a_bridge",
    "track_b_sim2real": ".track_b_sim2real",
    "track_c_foundation": ".track_c_foundation",
    "train_tournament": ".train_tournament",
}

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "CohortManifest": (".data.cohort_loader", "CohortManifest"),
    "CTUPCohortDataset": (".data.cohort_loader", "CTUPCohortDataset"),
    "OverlapEdge": (".data.overlap_graph", "OverlapEdge"),
    "OverlapGraph": (".data.overlap_graph", "OverlapGraph"),
    "OverlapPairDataset": (".data.overlap_graph", "OverlapPairDataset"),
    "compute_overlap_hallucination_sensor": (
        ".eval.hallucination_conformal",
        "compute_overlap_hallucination_sensor",
    ),
    "audit_sim2real_cellular_hallucination": (
        ".eval.hallucination_conformal",
        "audit_sim2real_cellular_hallucination",
    ),
    "calibrate_patient_cluster_conformal_threshold": (
        ".eval.hallucination_conformal",
        "calibrate_patient_cluster_conformal_threshold",
    ),
    "evaluate_lopo_conformal_risk_control": (
        ".eval.hallucination_conformal",
        "evaluate_lopo_conformal_risk_control",
    ),
    "render_non_occluding_cividis_contours": (
        ".eval.hallucination_conformal",
        "render_non_occluding_cividis_contours",
    ),
}

__all__ = ["__version__", *sorted(_LAZY_SUBMODULES.keys()), *sorted(_LAZY_ATTRS.keys())]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(_LAZY_SUBMODULES[name], __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_rel, attr = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_rel, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))

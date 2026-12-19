"""Track C (`DryBridge-MRL + CALIFUSE-CRC`): Stain-Free Foundation Alignment & Conformal Gate.

Implements Multi-Teacher Matryoshka Cross-Modal Representation Learning from unstained
post-deparaffinization brightfield GI biopsies to frozen open Pathology Foundation Models
(`Kaiko ViT-B/8` and `CTransPath`, keeping `Phikon-v2` strictly excluded as sealed external
evaluator per `LAW-04`), paired with Whole-Strip Gated `ABMIL` and `CALIFUSE-CRC`
multi-teacher disagreement + orthogonal subspace OOD conformal risk control.

Uses PEP 562 lazy exports so `python3 -m <submodule>` never triggers `RuntimeWarning`.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

__all__ = [
    "BANNED_EVAL_TEACHERS",
    "CIVIDIS_CONTOUR_RGB_UINT8",
    "CTransPathConvStem",
    "CalifuseConformalGate",
    "DebiasedUnbalancedSinkhornLoss",
    "DryBridgeMRLStudent",
    "FrozenPFMTeacherEnsemble",
    "HaarDeGritStem",
    "IntraPatientHardNegativeNCELoss",
    "MatryoshkaMultiTeacherLoss",
    "MatryoshkaProjectionHead",
    "MultiViewOverlapEquivarianceLoss",
    "OrthogonalSubspaceOODDetector",
    "PixelLayerNorm2d",
    "TrackCConfig",
    "TrackCLossSuite",
    "TrackCTrainer",
    "WholeStripGatedABMIL",
    "build_hungarian_teacher_soft_prototypes",
    "build_physical_unstained_tensor",
    "compute_califuse_jsd",
    "compute_native_laplacian_variance",
    "derive_deterministic_probe_labels",
    "evaluate_track_c_checkpoint",
    "fit_frozen_mrl_probes",
    "render_cividis_deferral_contour",
    "run_track_c_cli",
    "warp_tensor_homography_3x3",
]

_SYMBOL_TO_MODULE: Dict[str, str] = {
    "BANNED_EVAL_TEACHERS": ".models",
    "CTransPathConvStem": ".models",
    "DryBridgeMRLStudent": ".models",
    "FrozenPFMTeacherEnsemble": ".models",
    "HaarDeGritStem": ".models",
    "MatryoshkaProjectionHead": ".models",
    "PixelLayerNorm2d": ".models",
    "WholeStripGatedABMIL": ".models",
    "build_physical_unstained_tensor": ".models",
    "compute_native_laplacian_variance": ".models",
    "DebiasedUnbalancedSinkhornLoss": ".losses",
    "IntraPatientHardNegativeNCELoss": ".losses",
    "MatryoshkaMultiTeacherLoss": ".losses",
    "MultiViewOverlapEquivarianceLoss": ".losses",
    "TrackCLossSuite": ".losses",
    "warp_tensor_homography_3x3": ".losses",
    "CIVIDIS_CONTOUR_RGB_UINT8": ".conformal_gate",
    "CalifuseConformalGate": ".conformal_gate",
    "OrthogonalSubspaceOODDetector": ".conformal_gate",
    "compute_califuse_jsd": ".conformal_gate",
    "render_cividis_deferral_contour": ".conformal_gate",
    "TrackCConfig": ".trainer",
    "TrackCTrainer": ".trainer",
    "run_track_c_cli": ".trainer",
    "build_hungarian_teacher_soft_prototypes": ".eval_checkpoint",
    "derive_deterministic_probe_labels": ".eval_checkpoint",
    "evaluate_track_c_checkpoint": ".eval_checkpoint",
    "fit_frozen_mrl_probes": ".eval_checkpoint",
}


def __getattr__(name: str) -> Any:
    mod_rel = _SYMBOL_TO_MODULE.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_rel, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))

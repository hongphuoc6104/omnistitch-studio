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
    "AdaLNConvNeXtV2Block",
    "BilinearReflectUpsample",
    "BoundedBeerLambertHeteroscedasticHead",
    "CGenBeerLambertChromatinLoss",
    "CGenCrossModalPatchNCELoss",
    "CGenMVOHeteroscedasticBetaNLLLoss",
    "CGenREPAVFAlignmentLoss",
    "CGenTissueFoldCapLoss",
    "CIVIDIS_CONTOUR_RGB_UINT8",
    "CTUMP_NATIVE_B0",
    "CTUMP_STAIN_VECTORS",
    "CTUMP_WB_I0",
    "CTransPathConvStem",
    "CalifuseConformalGate",
    "DebiasedUnbalancedSinkhornLoss",
    "DryBridgeCGenConfig",
    "DryBridgeCGenTrainer",
    "DryBridgeLPFTGenNet",
    "DryBridgeLPFTGenerativeDecoder",
    "DryBridgeMRLStudent",
    "FixedWarmStartEMA",
    "FrozenPFMTeacherEnsemble",
    "HaarDeGritStem",
    "IntraPatientHardNegativeNCELoss",
    "MatryoshkaMultiTeacherLoss",
    "MatryoshkaProjectionHead",
    "MultiViewOverlapEquivarianceLoss",
    "OrthogonalSubspaceOODDetector",
    "PixelLNResBlock",
    "PixelLayerNorm2d",
    "STRAY_LIGHT_OD_CEILING",
    "TrackCConfig",
    "TrackCLossSuite",
    "TrackCTrainer",
    "WholeStripGatedABMIL",
    "apply_stray_light_od_ceiling_fp32",
    "blend_cgen_wiseft_checkpoints",
    "build_hungarian_teacher_soft_prototypes",
    "build_physical_unstained_tensor",
    "calibrate_hybrid_lopo_conformal",
    "compute_califuse_jsd",
    "compute_l2sp_anchor_loss",
    "compute_native_laplacian_variance",
    "derive_deterministic_probe_labels",
    "evaluate_track_c_checkpoint",
    "extract_cgen_optical_sidechannel",
    "fit_frozen_mrl_probes",
    "render_cividis_deferral_contour",
    "run_cgen_cli",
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
    "CTUMP_NATIVE_B0": ".cgen_models",
    "CTUMP_STAIN_VECTORS": ".cgen_models",
    "CTUMP_WB_I0": ".cgen_models",
    "STRAY_LIGHT_OD_CEILING": ".cgen_models",
    "AdaLNConvNeXtV2Block": ".cgen_models",
    "BilinearReflectUpsample": ".cgen_models",
    "BoundedBeerLambertHeteroscedasticHead": ".cgen_models",
    "DryBridgeLPFTGenNet": ".cgen_models",
    "DryBridgeLPFTGenerativeDecoder": ".cgen_models",
    "PixelLNResBlock": ".cgen_models",
    "apply_stray_light_od_ceiling_fp32": ".cgen_models",
    "extract_cgen_optical_sidechannel": ".cgen_models",
    "CGenBeerLambertChromatinLoss": ".cgen_trainer",
    "CGenCrossModalPatchNCELoss": ".cgen_trainer",
    "CGenMVOHeteroscedasticBetaNLLLoss": ".cgen_trainer",
    "CGenREPAVFAlignmentLoss": ".cgen_trainer",
    "CGenTissueFoldCapLoss": ".cgen_trainer",
    "DryBridgeCGenConfig": ".cgen_trainer",
    "DryBridgeCGenTrainer": ".cgen_trainer",
    "FixedWarmStartEMA": ".cgen_trainer",
    "blend_cgen_wiseft_checkpoints": ".cgen_trainer",
    "calibrate_hybrid_lopo_conformal": ".cgen_trainer",
    "compute_l2sp_anchor_loss": ".cgen_trainer",
    "run_cgen_cli": ".cgen_trainer",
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

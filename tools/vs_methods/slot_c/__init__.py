"""`slot_c` — Slot C (`@trainer-3`, L4 23GB) virtual H&E staining training & evaluation package."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP = {
    # engine
    "FORMAT_VERSION": "engine",
    "PostHocEMASynthesizer": "engine",
    "SlotCEngineConfig": "engine",
    "SlotCTrainer": "engine",
    "TwoPhaseAtomicCheckpointer": "engine",
    "atomic_copy_verified": "engine",
    "atomic_write_json": "engine",
    "compute_config_fingerprint": "engine",
    "compute_file_sha256": "engine",
    "compute_scheduled_lr": "engine",
    "detect_precision_mode": "engine",
    "gamma_to_sigma_rel": "engine",
    "sigma_rel_to_gamma": "engine",
    "solve_posthoc_ema_weights": "engine",
    # model_losses
    "BaseSlotCMethod": "model_losses",
    "CTUMP_STAIN_VECTORS": "model_losses",
    "CalibratedBeerLambertHead": "model_losses",
    "FlatFieldDescatteringPreproc": "model_losses",
    "FocalFrequencyIsotropyLoss": "model_losses",
    "GlassAndLumenCleanlinessLoss": "model_losses",
    "Hessian2DBlobLoss": "model_losses",
    "METHOD_REGISTRY": "model_losses",
    "MultiScaleConvSlicedWassersteinLoss": "model_losses",
    "PixelLayerNorm2d": "model_losses",
    "SLIDE_WHITE_I0": "model_losses",
    "SerialSectionFUOTWaveletLoss": "model_losses",
    "StegoDCLBeerLambertMethod": "model_losses",
    "build_slot_c_method": "model_losses",
    # data_eval
    "MixedUnpairedMisalignedDataset": "data_eval",
    "SlotCDataConfig": "data_eval",
    "assert_not_test_split": "data_eval",
    "build_slot_c_train_loader": "data_eval",
    "evaluate_slot_c_val": "data_eval",
    # colab_job
    "check_slot_c_job_once": "colab_job",
    "probe_slot_c_target": "colab_job",
    "submit_slot_c_job": "colab_job",
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    submod_name = _EXPORT_MAP.get(name)
    if submod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f".{submod_name}", __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val

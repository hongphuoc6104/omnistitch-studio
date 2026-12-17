"""Slot A (`@trainer-1`) virtual staining training, evaluation & Colab A100-80GB queue package.

Target hardware: `NVIDIA A100-SXM4-80GB` (`ultra_a` Drive queue worker), portable across
`A100-40GB`, `L4-23GB`, and `Tesla T4-15GB` fallback.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP = {
    # models
    "BlurDownsample2d": "models",
    "BlurPoolDownsample": "models",
    "BlurUpsample2d": "models",
    "CTUMP_SLIDE_I0": "models",
    "CTUMP_STAIN_VECTORS": "models",
    "BeerLambertUOTCFM": "models",
    "CalibratedBeerLambertHead": "models",
    "ConvNeXtPixelLNBlock": "models",
    "FreeCTUMPODHead": "models",
    "FreeODPatchNCEHeads": "models",
    "MultiScaleSpectralPatchD": "models",
    "PixelLayerNorm2d": "models",
    "PostHocEMAManager": "models",
    "StegoDCLBeerLambert": "models",
    "TargetEncoderAndStegoQS": "models",
    "UnshackledFreeODCUT": "models",
    "UpsampleBlurConv": "models",
    "apply_nuclear_cytoplasmic_steric_exclusion": "models",
    "build_slot_a_model": "models",
    "canonicalize_real_he_exterior_glass_fp32": "models",
    "deconvolve_ctump_od": "models",
    "extract_gland_conditioning_4ch": "models",
    "infer_spot_diffusion_fullfov": "models",
    "simulate_stain_blind_dry_tho_fp32": "models",
    # losses
    "FrozenOpenPathologyTeacher": "losses",
    "MultiScaleConvolutionalSWDLoss": "losses",
    "SlotALossSuite": "losses",
    "UnbalancedSinkhornCoupler": "losses",
    "compute_fft_focal_isotropy_loss": "losses",
    "compute_glass_and_lumen_loss": "losses",
    "compute_hessian_blob_loss": "losses",
    "compute_serial_fuot_wavelet_loss": "losses",
    # data_eval
    "SlotADataConfig": "data_eval",
    "build_slot_a_dataloaders": "data_eval",
    "compute_tiled_seam_metrics": "data_eval",
    "evaluate_7_clinical_gates": "data_eval",
    "evaluate_slot_a_val": "data_eval",
    "render_compact_val_panel": "data_eval",
    # colab_job
    "AtomicRunCheckpointer": "colab_job",
    "SlotAJobSpec": "colab_job",
    "TimeBudgetGuard": "colab_job",
    "build_and_submit_slot_a_job": "colab_job",
    "check_slot_a_job_once": "colab_job",
    "compute_config_fingerprint": "colab_job",
    # train_runner
    "SlotATrainConfig": "train_runner",
    "run_framework_probe_1step": "train_runner",
    "run_slot_a_training": "train_runner",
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

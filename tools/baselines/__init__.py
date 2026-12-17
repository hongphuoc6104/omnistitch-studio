"""CTU_P Baseline Laboratory — Zero-Shot & Fast-Finetune Virtual Staining Harness.

Owned exclusively by `@baseline-lab` (#75). Provides:
1. Zero-shot adapters for public virtual staining checkpoints (`D-VST FFPE2HE`,
   `DigitalStainingKD DSD_U/DSD_P`, `DTR/DGR Attention_GAN`, and `HistoSynth v9`).
2. Fast fine-tune & short unpaired baseline trainers (`CycleGAN`, `CUT`,
   `StegoGAN-BeerLambert`, `UNSB/OT-CFM-BeerLambert`, `D-VST attn_adapter FT`,
   and leak-free `HistoSynth v9`) strictly locked to `ctup_cohort_manifest.json`
   `train` split and evaluated strictly on `val` split (0% `test` access).
3. Unified `vs_bench`-backed evaluation (paired/quasi-paired `SSIM/SCM/PSNR/LPIPS/DISTS`
   + unpaired `FID/KID/FD_pathology/KID_pathology/CMMD` + physics/hallucination gates
   `edge_corr_with_input`, `he_biphasic_sep`, `lumen_white_pct`, `glass_cleanliness`,
   `spectral_anisotropy_ratio`) and compact 1:1 native-pixel visual panels.
"""

from .short_trainers import (
    BeerLambertSynthesisHead,
    CUTShortBaseline,
    CycleGANShortBaseline,
    OTFlowBeerLambertBaseline,
    PixelLayerNorm2d,
    ResNetTileSafeGenerator,
    StegoBeerLambertBaseline,
    train_short_unpaired_baseline,
)
from .panel_and_eval import (
    evaluate_model_on_val,
    evaluate_saved_histosynth_panels,
    render_baseline_comparison_grid,
)

__all__ = [
    "BeerLambertSynthesisHead",
    "CUTShortBaseline",
    "CycleGANShortBaseline",
    "OTFlowBeerLambertBaseline",
    "PixelLayerNorm2d",
    "ResNetTileSafeGenerator",
    "StegoBeerLambertBaseline",
    "evaluate_model_on_val",
    "evaluate_saved_histosynth_panels",
    "render_baseline_comparison_grid",
    "train_short_unpaired_baseline",
]

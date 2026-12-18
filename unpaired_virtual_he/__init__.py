"""Unpaired Deep Generative Virtual H&E Staining for Gastrointestinal Biopsies.

Standalone reproducible reference implementation for:
"Virtual H&E Staining of Gastrointestinal Biopsies via Unpaired Deep Image Generation"
(AMI 2027 & Can Tho University NCKH SV 2026).

Package layout:
- ``models``: 13-stage ResNet-9 generator, PatchSampleMLP, multi-scale PatchGAN &
  Haar-wavelet discriminators, PatchNCE, R3GAN, foreground-token SWD, and smooth-shifted
  log-transmittance optical-density training losses.
- ``blending``: 13-stage weight divergence profiler and Resolution-Adaptive
  Stage-Selective Weight and BatchNorm Statistics Blending (Algorithm 1).
- ``inference``: 1/8-scale morphological background transmittance estimation and
  pure raw cosine-windowed tiled inference (Zero-RCE ``weights_only=True`` loader).
- ``eval``: Unpaired polynomial-MMD KID with bootstrap 95% CI, native 1:1 sensor
  sharpness/glass photometry, paired Wilcoxon/BH-FDR statistics, Cliff's delta,
  Kish cluster Design Effect (DEFF), and patient-cluster MDE power curves.
- ``figures``: Reproducible 600 DPI pure-black (#000000) figure builder.
- ``webapp``: Minimalist big-font single-frame 4x/10x preview web application.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]

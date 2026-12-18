# Virtual H&E Staining of Gastrointestinal Biopsies via Unpaired Deep Image Generation

**Branch**: `feat/unpaired-virtual-he-staining`  
**Scope**: Clean, standalone, reproducible codebase for the **AMI 2027 Paper** (*Virtual H&E Staining of Gastrointestinal Biopsies via Unpaired Deep Image Generation*) and **Can Tho University NCKH SV 2026** single-frame brightfield virtual H&E staining package (`4×` and `10×` objectives).

> **Clinical Role**: Rapid dye-free brightfield preview right after dewaxing on standard CMOS microscopes to support (not replace) chemical H&E while preserving the physical unstained $3\text{--}5\,\mu\mathrm{m}$ ribbon for subsequent immunohistochemistry (IHC) or special stains.  
> **Binary Weights Policy**: Binary `.pth`/`.safetensors` checkpoints are intentionally excluded by `.gitignore` and stored locally under `/home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/`.

---

## 1. Repository Layout

```text
unpaired_virtual_he/
├── models/
│   ├── resnet_generator.py    # 13-stage ResNet-9 (11,383,427 params), PatchSampleMLP, PatchGAN & Haar critic
│   ├── losses.py              # PatchNCE, LSGAN+LeCam, R3GAN RpGAN+0-GP, Kaiko ViT-B/8 foreground SWD, log-transmittance OD loss
│   └── train.py               # Dual-branch G_struct & G_adv training step primitives + EMA sync
├── blending/
│   ├── stage_profiler.py      # 13-stage cosine / relative drift % / angle profiler (Table 2, Fig. 2b)
│   └── weight_blending.py     # Algorithm 1: Stage-selective weight & BatchNorm blending (Eq. 5-6) + SWA-BN recalibration
├── inference/
│   ├── background.py          # 1/8-scale background envelope L_bg(p), (M_glass, M_tis), stray-light OD ceiling (Eq. 1)
│   └── tiled_infer.py         # Pure raw cosine-windowed tiled inference (Zero-RCE weights_only=True) + native 1:1 sharpness
├── eval/
│   ├── metrics.py             # Unbiased cubic-polynomial KID + bootstrap 95% CI, Phikon manifold distances, Sobel P90
│   └── ablation_stats.py      # Paired Wilcoxon signed-rank, BH-FDR q-values, Cliff's delta, Kish ICC/DEFF, MDE power
├── figures/
│   └── build_paper_figures.py # 600 DPI pure-black (#000000) reproducible figure builder + programmatic QA gate
└── webapp/
    ├── app.py                 # Minimalist single-frame 4x/10x preview server (path containment, same-origin CORS, 128 MiB cap)
    └── static/                # Big-font signal-only UI (curtain, side-by-side, native 1:1 pixel zoom)
tests/
├── test_models_and_losses.py  # 13-stage architecture, parameter counts, PatchNCE, R3GAN, foreground SWD, log-transmittance OD
├── test_stage_blending.py     # 13-stage divergence profiler, Algorithm 1 presets, SWA-BN, live archive parity
├── test_tiled_inference.py    # Background envelope, stray-light ceiling, cosine PoU tiled inference, memmap streaming
├── test_eval_stats_power.py   # KID bootstrap, Wilcoxon/BH-FDR, Cliff's delta, Kish DEFF, patient MDE power
├── test_figure_builder.py     # 600 DPI pure-black #000000 figure generation and readability assertion gate
└── test_webapp_e2e.py         # End-to-end HTTP server, live CPU inference, path-traversal/symlink/CORS/RAM security suite
```

---

## 2. 1:1 Paper-to-Code Traceability Matrix

| Paper Element | Description | Code Module & Symbol |
| :--- | :--- | :--- |
| **Eq. (1)** | Stray-light observed optical-density ceiling & $1/8$-scale background $L_{\mathrm{bg}}(\mathbf{p})$ | `unpaired_virtual_he/inference/background.py` (`compute_stray_light_od_ceiling`, `estimate_background_transmittance`, `compute_adaptive_tissue_glass_masks`) |
| **Eq. (2)** | Structure-preserving branch $G_{\mathrm{struct}}$ (stride-4 PatchNCE $l\in\{12,14,17,20\}$, LSGAN + LeCam, $11\times 11$-eroded glass anchor) | `unpaired_virtual_he/models/resnet_generator.py` (`ResnetGenerator`, `PatchSampleMLP`), `models/losses.py` (`PatchNCELoss`, `multilayer_nce`, `eroded_glass_identity_loss`, `LeCamEMA`), `models/train.py` (`DualBranchTrainer(branch="struct")`) |
| **Eq. (3)** | Detail-sharpening branch $G_{\mathrm{adv}}$ (R3GAN + split-space 0-GP, frozen `Kaiko ViT-B/8` foreground SWD $\bar{M}_{\mathrm{tis}}\ge 0.35$, $4\times$ Haar-wavelet critic) | `unpaired_virtual_he/models/losses.py` (`R3GANLoss`, `ForegroundTokenSWDLoss`), `models/resnet_generator.py` (`HaarWaveletHFDiscriminator`), `models/train.py` (`DualBranchTrainer(branch="adv")`) |
| **Eq. (4)** | Smooth-shifted log-transmittance optical-density loss ($\delta_{\mathrm{od}}=0.05$, $\operatorname{softplus}_{25}$) | `unpaired_virtual_he/models/losses.py` (`LogTransmittanceODLoss`) |
| **Eq. (5)–(6) & Algorithm 1** | Resolution-Adaptive Stage-Selective Weight and BatchNorm Statistics Blending | `unpaired_virtual_he/blending/weight_blending.py` (`blend_stage_selective`, `BLEND_PRESETS`, `recalibrate_batchnorm_stats`) |
| **Table 2 & Fig. 2(b)** | 13-stage parameter breakdown (`11,383,427` total) & exact float64 divergence (`10×`: `3.02°` / `5.28%`, `4×`: `3.99°` / `6.96%`, peak `up1 = 9.03% / 5.18°`) | `unpaired_virtual_he/blending/stage_profiler.py` (`profile_13_stage_divergence`) |
| **Table 3 & Fig. 2(c)** | 100% raw unguarded unpaired sweep (Phikon-v2 KID + 95% CI, native 1:1 `LapTis`, `GlassErr`) | `unpaired_virtual_he/eval/metrics.py` (`compute_kid_bootstrap`, `tissue_laplacian_var`, `glass_luma_and_chroma_error`), `figures/build_paper_figures.py` |
| **Table 4** | Paired spatial-block Wilcoxon / BH-FDR, Cliff's $\delta$, Kish cluster `DEFF`, and patient-cluster MDE power ($C\in\{5,6,11,30,46,60\}$) | `unpaired_virtual_he/eval/ablation_stats.py` (`wilcoxon_paired_test`, `benjamini_hochberg_fdr`, `compute_kish_deff`, `compute_patient_power_table`) |
| **Fig. 2–5** | 600 DPI pure-black `#000000` mechanism plots and native 1:1 raw histology plates | `unpaired_virtual_he/figures/build_paper_figures.py` (`build_mechanism_figure`, `build_multiscale_comparison_plate`) |
| **NCKH Web Product** | Minimalist big-font single-frame `4×`/`10×` preview application | `unpaired_virtual_he/webapp/app.py` + `webapp/static/` |

---

## 3. Archived Checkpoints Mapping (`weights_archive/paper_nckh_unpaired_he/`)

All model checkpoints are archived locally at `/home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/` (full registry in `weights_archive/WEIGHTS_MANIFEST_SHA256.md`):

| Role | Relative Path under `weights_archive/paper_nckh_unpaired_he/` | Preset / Schedule | Verified SHA-256 (prefix) |
| :--- | :--- | :--- | :--- |
| `10×` Stage-1 CUT base | `10x/10x_stage1_cut_base.pth` | Base ancestor | `641b27a302af5e50` |
| `10×` $G_{\mathrm{struct}}$ parent | `10x/10x_g_struct_parent.pth` | $\alpha = 0.00$ | `df3153862d9cdd2d` |
| `10×` $G_{\mathrm{adv}}$ child | `10x/10x_g_adv_child.pth` | $\alpha = 1.00$ | `435f111312d53532` |
| `10×` `#1` Raw Sweep Blend | `10x/10x_blended_u25.safe.pth` | `10x_raw_best` ($\alpha=0.25$) | `c83965bfd04195a6` |
| `10×` Deployed Blend | `10x/10x_blended_u18_deployed.safe.pth` | `10x_deployed` ($\alpha=0.18$) | `455839a5940d4789` |
| `4×` Stage-1 CUT base | `4x/4x_stage1_cut_base.pth` | Base ancestor | `a77faa3532aed2cf` |
| `4×` 15k Fork Ancestor | `4x/4x_15k_fork_ancestor.pth` | Shared fork | `2da4c9ee9fd3befe` |
| `4×` $G_{\mathrm{struct}}$ parent | `4x/4x_g_struct_parent.pth` | $\alpha = 0.00$ | `c787b35e5b09dd73` |
| `4×` $G_{\mathrm{adv}}$ child | `4x/4x_g_adv_child.pth` | $\alpha = 1.00$ | `ea0648a042509397` |
| `4×` Deployed Sparse Tail | `4x/4x_blended_tail_v56_deployed.safe.pth` | `4x_deployed` (`res_7=0.75, up2=0.95, head=1.50`) | `61db7d1ca71dab76` |

---

## 4. Quickstart Commands

```bash
# 1. Profile 13-stage weight divergence between G_struct and G_adv (reproduces Table 2)
python3 -m unpaired_virtual_he.blending.stage_profiler \
    --struct /home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/4x/4x_g_struct_parent.pth \
    --adv    /home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/4x/4x_g_adv_child.pth

# 2. Materialize stage-selective blended checkpoint via Algorithm 1 (Zero-RCE .safe.pth)
python3 -m unpaired_virtual_he.blending.weight_blending \
    --struct /home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/4x/4x_g_struct_parent.pth \
    --adv    /home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/4x/4x_g_adv_child.pth \
    --preset 4x_deployed \
    --out /tmp/blended_4x_repro.safe.pth

# 3. Run pure raw cosine-windowed tiled inference on an unstained brightfield frame
python3 -m unpaired_virtual_he.inference.tiled_infer \
    --ckpt /home/hongphuoc/Desktop/CTU_P/weights_archive/paper_nckh_unpaired_he/10x/10x_blended_u18_deployed.safe.pth \
    --input /path/to/unstained_10x.png \
    --out   /tmp/virtual_he_10x.png

# 4. Build 600 DPI pure-black mechanism figures
python3 -m unpaired_virtual_he.figures.build_paper_figures --out-dir /tmp/paper_figs --lang en

# 5. Launch minimalist single-frame 4x/10x Web Preview App
python3 -m unpaired_virtual_he.webapp.app --host 127.0.0.1 --port 8096

# 6. Verify compilation and full unit + E2E test suite
python3 -m compileall -q unpaired_virtual_he tests
python3 -m unittest discover -s tests -p "test_*.py" -v
```

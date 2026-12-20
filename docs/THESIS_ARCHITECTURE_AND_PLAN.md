# Thesis Architecture & Master Plan — Trust-Calibrated & Morphometry-Verified Computational Histology

- **Unified English Title**: *Trust-Calibrated and Morphometry-Verified Computational & Generative Histology from Unstained Gastrointestinal Biopsies via Overlap-Equivariant Stochastic Bridges, Closed-Loop Sim2Real Panoptic Co-Learning, and Conformal Hallucination Risk Control*
- **Unified Vietnamese Title**: *Mô bệnh học tính toán và tạo sinh hiệu chuẩn độ tin cậy – kiểm chứng hình thái từ tiêu bản sinh thiết đường tiêu hóa chưa nhuộm: Cầu nối dòng ngẫu nhiên bất biến chồng biên, đồng học phân đoạn khép kín Sim2Real và kiểm soát rủi ro ảo giác Conformal*
- **Git Branch & Ground-Truth Commits**: `feat/lvtn-trust-calibrated-histology` (branched cleanly off `feat/unpaired-virtual-he-staining` @ `ea4c78b`; Wave-5.1/5.2/5.3 implementation anchored at commits `453171f`, `9f7a20a`, and `bc3b03b`; `unpaired_virtual_he/` preserved untouched strictly as **`Baseline 0`** / **`M0`**).
- **Monograph Terminology Note**: This internal architecture blueprint retains branch/code identifiers (`Track A/B/C`, `Baseline 0`, `LAW-01..04`, `Wave-5.x`). When transferring prose to the Vietnamese graduation thesis monograph, map all internal aliases strictly per §1 of `CLAUDE_SONNET_THESIS_WAVE5_SYNC_PLAN.md` (`Baseline 0` -> `mô hình đối chứng M0`, `Track A/B/C` -> `Mô hình A/B/C`, omit internal codenames and cloud labels).

---

## 1. Executive Thesis Statement

**Core Research Question**: *When unstained brightfield gastrointestinal biopsy images contain optically weak or ambiguous local cues (low phase contrast, vignetting, dry-tissue scatter, or necrotic artifacts), how can a computational histology model simultaneously (1) maximize truly recoverable cellular and glandular structure beyond rigid deterministic GAN mappings, and (2) mathematically separate, bound, and visually flag optical null-space hallucinations without per-pixel wet-lab ground truth?*

This Graduation Thesis establishes a unified **Trust-Calibrated & Morphometry-Verified Computational Histology** architecture evaluated via a **3-Track Experimental Tournament** (executed both on 3-GPU parallel slots and on a consolidated single-GPU `96 GB` sequential tournament / dual-T4 FP16 schedule), demoting the prior deterministic `ResNet-9` single-frame translator (`unpaired_virtual_he/`) strictly to **`Baseline 0` (`M0`)** (`6 / 6` Ironclad Thesis Separation Criteria PASS).

```mermaid
flowchart TD
    subgraph SHARED["Shared Core Infrastructure (trust_histology/data & trust_histology/eval)"]
        D0["Anonymized Cohort (35/5/6 Zero-Leakage, seed=2026)<br/>4,786 MKTV8 FOVs (4X & 10X) + 346 WSI Mosaics (13.95 GP)<br/>4,440 Physical Overlap Edges (3,376 Train / 428 Val / 636 Test)<br/>Strict 3x3 cv2.warpPerspective & Native 1:1 Var(Laplacian)"]
        D1["Public Annotated GI Cohorts (Active Track B Sim2Real)<br/>GlaS (0.62005 um/px, kappa 1.35-1.60) & CRC-VAL-HE-7K (0.50 um/px, kappa 1.70-2.00)<br/>External Roadmap (Future Validation): BRIDGE, Lizard, CRAG, EBHI-Seg, GastritisMIL"]
    end

    subgraph TRACKA["Track A (Model A): BeerLambert-UOT-CFM v2 (2A -> 2B -> WiSE-FT)"]
        TA1["OverlapStochasticBridgeNet (arch_version=v2)<br/>PhysicalODContextEncoder + FP32 2-Ch (C_H, C_E) OD + PixelLayerNorm2d<br/>0 BatchNorm + 0 Raw 1:1/1:2 Skips + Stray-Light OD Ceiling"]
        TA2["Stage 2A Parent (Shortcut NFE 1-2, K=4..8, 3x3 L_mvo on 3,376 Edges)<br/>-> Stage 2B HF Polish (Frozen Kaiko Projected R3GAN + HaarD + Kaiko SWD, Frozen UQ Head)<br/>-> BN-Free Layer-Selective WiSE-FT (TRACK_A_WISEFT_DEFAULT_ALPHAS)"]
        TA1 --> TA2
    end

    subgraph TRACKB["Track B (Model B): BioSim2Real-PanopticNet v2.1"]
        TB1["PR-DegradNet v2 + Zero-Mean High-Pass Rayleigh-Mie R-B Dispersion (sigma=4.0 px)<br/>disp_gain in [0.75, 1.85] (Immune to Global WB Shortcuts) + Dataset-Exact 0.5x MPP Scaling<br/>+ Synthetic Acellular Ghost-Crypt & Anucleate-RBC (HC-04) Negative Controls"]
        TB2["Closed-Loop Panoptic-StainNet (HoVer-NeXt + 6-Class Evidential Dirichlet + Betti-1)<br/>+ RealDomainNuclearSelfTrainingLoss [0.10, 0.26] (T=0.75, w=0.35)<br/>+ Dry-Mass Transmittance PatchNCE (Frozen Query Encoder) + Kaiko R3GAN/SWD + WiSE-FT"]
        TB1 --> TB2
    end

    subgraph TRACKC["Track C-Hybrid (Model C): DryBridgeLPFTGenNet (LP-FT + WiSE-FT)"]
        TC1["DryBridgeLPFTGenNet (strict=True 239-Key Init from 12k DryBridge-MRL Encoder)<br/>5-Ch Physical Tensor + 2D Haar De-Grit Stem + PixelLayerNorm2d (0 BatchNorm)<br/>LP (Frozen Encoder) -> FT (Selective Deep Unfreeze + L2-SP + MRL Replay + ckpt_lp_final Resume)"]
        TC2["Cross-Modal PFM<->E_C PatchNCE ([16:240] Kaiko Tap Crop) + Full-Patch 256x256 OD-LSeSim<br/>+ Bounded Beer-Lambert Heteroscedastic Head (R_heme RBC Veto) + REPA + Kaiko R3GAN/SWD<br/>+ Hybrid Gate (w_orth=0.45, w_disp=0.20, w_od=0.35, w_jsd=0.0) + BN-Free WiSE-FT"]
        TC1 --> TC2
    end

    subgraph GATE["Clinical Trust, Risk Control & Sealed Evaluation Layer"]
        U1["40-Cluster Patient LOPO-CRC (35 Train + 5 Val, cal cap test = empty, alpha_min = 0.025)<br/>+ Pixelwise im2im_uq OD Uncertainty Bands (lambda_hat) + Non-Occluding Cividis Contours<br/>+ 4-Stainer Fail-Fast Eval (benchmark_vs_baseline0.py) & Sealed Real Phikon-v2 (LAW-04)"]
    end

    D0 --> TA1 & TB1 & TB2 & TC1
    D1 --> TB1
    TA2 & TB2 & TC2 --> U1
```

---

## 2. Verified Data & Optical Reality

| Asset / Physical Constraint | Verified Ground Truth | Design Consequence |
| :--- | :--- | :--- |
| **Internal Anonymized Cohort** | `46` patients (`PAT_01..PAT_46`), zero-leakage **`35 train / 5 val / 6 test`** (`seed=2026`, `0` cross-split patient/MD5 overlap), `4,786` unique MKTV8 frames (`4,411` at `10X`, `375` at `4X`) | Unpaired real unstained/H&E brightfield training, `40`-cluster non-test `LOPO-CRC` (`35 train + 5 val`, `alpha_min = 0.025`), and `6`-patient sealed held-out evaluation |
| **Intra-Slide Multi-View Overlap Graph** | `346` focus-preserving WSI mosaics (`13.95 GP`) yielding **`4,440` spanning-tree overlap edges** (`3,376 train / 428 val / 636 test`, `~25.26 GP` repeated same-cell observations under vignetting & exposure drift) | **Zero-GT Physical Hallucination Oracle (`Δ_overlap`)** and real-domain multi-view equivariance supervision via strict `3x3` projective homographies (`cv2.warpPerspective`) |
| **Optical Resolution & `NA` Boundary** | `10X NA=0.25` (`d_Abbe ≈ 1.10 µm`, effective pitch `~0.45–0.85 µm/px`); `0` `20X/40X` frames, `0` Z-stacks, `0` same-section restained pairs | Enforces stride-4 `ConvNeXt` + `8x8` patch backbones (avoiding `16x16` ViT collapse on `7–9 px` nuclei), honest optical limits, and fail-closed rejection of sub-diffraction *H. pylori* / `HER2` claims |
| **Public GI Training & External Roadmap Cohorts** | **Active in Wave-5 Track B training**: `GlaS` (`0.62005 µm/px`, `κ ∈ [1.35, 1.60]`) and `CRC-VAL-HE-7K` (`0.50 µm/px`, `κ ∈ [1.70, 2.00]` mosaic). **External validation roadmap** (unscored in current cycle): `BRIDGE`, `DermaRepo 10X`, `Lizard`, `CRAG`, `EBHI-Seg`, `GastritisMIL`, `HiESD` | Supplies exact `10X` scale-aligned cellular/glandular supervision in Track B without `224->256` nuclear inflation (`ARB-07`), while keeping external-cohort claims strictly separated from evaluated CTUMP metrics |

---

## 3. Three-Track Wave-5.1/5.2/5.3 Architecture

### Track A (Model A) — `OverlapStochasticBridgeNet v2` (`trust_histology/track_a_bridge/`)
- **Paradigm**: Two-stage **Beer–Lambert Unbalanced Optimal Transport Conditional Flow Matching (`BeerLambert-UOT-CFM v2`, `arch_version="v2"`) + Shortcut Self-Consistency (`NFE = 1–2`, `K = 4..8` posterior samples)** -> **Stage-2B Foundation-Projected High-Frequency Refinement** -> **BN-Free Layer-Selective `WiSE-FT`**. *(Supersedes the Wave-4 "GAN-free" variant, which collapsed crypt-ring contrast.)*
- **Architectural & Optical Invariants**:
  - Operates in FP32 2-channel Beer–Lambert `(C_H, C_E)` optical density space with `PhysicalODContextEncoder`, **`100%` `PixelLayerNorm2d` (`0` `BatchNorm2d`)**, **strictly `0` raw `1:1` or `1/2` Mie-grit skip connections** (`LAW-03`), `SymBlurPool4` zero-phase downsampling, and MKTV8 stray-light OD ceiling `[1.860, 1.667, 1.860]` plus `ARB-01` dual `I_0` (`raw_native` for discriminator vs. `clinical_wb` for display).
  - **Stage 2A (Parent)**: Unbalanced Sinkhorn OT (`eps=0.04, tau=0.30`) + Shortcut step-size conditioning `(t, d)` + `3×3` Multi-View Overlap Equivariance (`L_mvo`) across `3,376` physical train overlap edges calibrating `(mean_he_rgb, od_epistemic_variance_map)` (`default_nfe=2, K=4`).
  - **Stage 2B (HF Polish)**: Refines high-frequency chromatin/crypt-ring detail using frozen orthogonal `Kaiko ViT-B/8` Projected `R3GAN` + 2-level `HaarWaveletHFDiscriminator` + `PatchGAN-s1` + masked `Kaiko` tissue-token `SWD` + `deep_pool2 PatchNCE`, while keeping **`uncertainty_head` frozen** to protect calibrated epistemic variance (`Stage-2B step-1400` val telemetry: `Spearman = +0.643`, `WRI = 0.01785`, `glass_od_leak = 0.000955`, `overlap_od_mae = 0.09426`).
  - **BN-Free Layer-Selective `WiSE-FT`**: Merges Stage-2A parent and Stage-2B child via `TRACK_A_WISEFT_DEFAULT_ALPHAS` (`e_img: 0.15`, `in_stem/enc/down/cond/z_inj/mid: 0.30`, `up/fuse/dec/vel: 0.65`, `uncertainty_head: 0.00`, `bl_head: 0.25`) with zero `SWA-BN` recalibration needed.

### Track B (Model B) — `BioSim2Real-PanopticNet v2.1` (`trust_histology/track_b_sim2real/`)
- **Paradigm**: **Physics-Calibrated Anti-Stego Sim2Real (`PR-DegradNet v2`) + Zero-Mean Local Rayleigh–Mie Dispersion Restoration + Closed-Loop Panoptic 6-Class Cellular & `Betti-1` Glandular Co-Learning + Foundation-Projected `R3GAN` & Dry-Mass `PatchNCE` (`453171f`, `9f7a20a`)**.
- **Wave-5.1 / Wave-5.2 Mechanisms**:
  1. **Zero-Mean High-Pass Rayleigh–Mie `R−B` Dispersion (`σ = 4.0 px`)**: `harmonize_unstained_input_torch` extracts `disp_rb = ((R - B) - G_{σ=4.0}(R - B)).clamp(-0.20, 0.20)` (`R = lum + 0.50·disp_rb + 0.45·d_heme`, `G = lum - 0.85·d_heme`, `B = lum - 0.50·disp_rb + 0.15·d_heme`) and `align_sim2real_contrast_hp_torch` aligns its amplitude with `disp_gain ∈ [0.75, 1.85]`. Because `disp_rb == 0` identically (`<= 1e-6`) on uniform patches, it is **immune to global slide white-balance cast shortcuts** while retaining sub-crypt yellow-olive mucin vs. slate-blue basement-membrane scatter.
  2. **Bounded Real-Domain Nuclear Self-Training**: `RealDomainNuclearSelfTrainingLoss(temperature=0.75, min_nuclear_frac=0.10, max_nuclear_frac=0.26)` weighted at `0.35` in Phase 1 enforces realistic nuclear area fractions on real unstained CTUMP biopsies (`453171f`).
  3. **Dry-Mass Transmittance `PatchNCE` with Frozen Query Encoder**: Replaces BT.601 green-weighted RGB luminance `v_lum3` (which inverted Eosin stroma darkness) with physical dry-mass transmittance `v_dry_lum3 = (i0_lum · 10^{-(0.34 C_H + 0.12 C_E)}).clamp(0, 1)` and temporarily freezes `panoptic_net` (`requires_grad_(False)` + `.eval()` inside `try/finally`) during the query `encode()` pass (`9f7a20a`), protecting `R−B` filters and routing `PatchNCE` gradients exclusively to `stain_od_head`.
  4. **Dataset-Exact `0.5×` Physical Scale Alignment (`ARB-07`)**: Aligns `GlaS` (`0.62005 µm/px`, `κ ∈ [1.35, 1.60]`, 20X watershed prior to `INTER_AREA`/`INTER_NEAREST` downsampling) and `CRC-VAL-HE-7K` (`0.50 µm/px`, `κ ∈ [1.70, 2.00]` `2×2`/`3×3` class-consistent mosaic) to native CTUMP `10X` (`0.85–0.98 µm/px`) alongside `PR-DegradNet v2` anti-stego degradation (`ΔR²_stego <= 0.030`) and synthetic Ghost-Crypt / Anucleate-RBC (`HC-04`) negative controls.
  5. **Closed-Loop Panoptic Decoder + Stage-Selective `WiSE-FT`**: Stride-4 `ConvNeXt` (`PixelLayerNorm2d`) + HoVer nuclear instance head + Evidential Dirichlet 6-class head (`vacuity u_cell = K/S`) + `Betti-1` glandular topology head + Beer–Lambert OD H&E decoder supervised by frozen `Kaiko` Projected `R3GAN` + `HaarD` + `Kaiko SWD`, followed by BN-free stage-selective `WiSE-FT` (`enc: 0.0, panoptic: 0.0, ctx: 0.15, stain: 0.30`).

### Track C-Hybrid (Model C) — `DryBridgeLPFTGenNet` (`trust_histology/track_c_foundation/`)
- **Paradigm**: **Foundation-Initialized `LP-FT` Generative Beer–Lambert Heteroscedastic Decoder + Cross-Modal `[16:240]` `PatchNCE` + Full-Patch `OD-LSeSim` + BN-Free `WiSE-FT` + `40`-Cluster `LOPO-CRC` & `im2im_uq` (`9f7a20a`, `bc3b03b`)**. *(Supersedes the earlier `DryBridge-MRL + CALIFUSE-CRC + DryStrip-UGMIL` multi-teacher JSD / whole-strip ABMIL proposal; in the final deliverable `w_jsd = 0.0` and whole-strip ABMIL is excluded.)*
- **Wave-5.2 / Wave-5.3 Mechanisms**:
  1. **Strict `239`-Key Foundation Initialization & `LP-FT`**: Loads all **`239` `state_dict` keys (`strict=True`)** from the completed `step 12,000` `DryBridge-MRL` parent encoder (`5`-ch physical input tensor + `2D Haar` De-Grit stem + stride-4 `ConvNeXt` `PixelLayerNorm2d`, `0` `BatchNorm2d`, aligned to frozen `Kaiko ViT-B/8` & `CTransPath`, `Phikon-v2` 100% excluded per `LAW-04`). Trains via **Phase 0** (`D/Fm` burn-in) -> **Phase 1 `LP`** (encoder `100%` frozen, training the multi-scale `s32..s4` heteroscedastic Beer–Lambert decoder with `R_heme` RBC veto + `REPA` + `Kaiko` Projected `R3GAN`/`HaarD`/`SWD`) -> **Phase 2 `FT`** (selective deep unfreezing + `L2-SP` + `MRL` replay, automatically restoring `ckpt_lp_final.pt` EMA snapshot on `--resume` before Phase-3 `WiSE-FT`).
  2. **Coordinate-Aligned Cross-Modal `PatchNCE` & Full-Patch `OD-LSeSim` (`9f7a20a`, `bc3b03b`)**: At `crop_size = 256`, `_extract_pfm_spatial_taps_and_crop_enc` crops `s8` (`[2:30]`), `s16` (`[1:15]`), and `m_tis` (`[16:240]`) strictly to `Kaiko`'s `224×224` `view_meta` window for `CrossModalPatchNCELoss`, while passing the uncropped `256×256` `m_tissue_od=m_tis_fake` separately into `_od_lsesim_loss` (`bc3b03b`). On CUDA, `_build_pathology_backbone` falls back to cached `timm` (`HF_HOME`) for `kaiko_vitb8` and raises `RuntimeError` if both loaders fail (zero silent mock fallback on GPU).
  3. **Non-Vacuous `40`-Cluster `LOPO-CRC` + Pixelwise `im2im_uq`**: Replaces the vacuous `C = 5` val-only split (`α_min = 1/6 ≈ 0.1667 > 0.10`) with **`40`-cluster `LOPO-CRC`** across all non-test patients (`35 train + 5 val`, `cal ∩ test = ∅`, **`α_min = 1/40 = 0.025`**, reporting `α ∈ {0.025, 0.05, 0.10}` when feasible) using the clean `Hybrid` uncertainty gate (`w_orth = 0.45, w_disp = 0.20, w_od = 0.35, w_jsd = 0.0`) on `3×3` projective overlap pairs + exposure gain jitter (`0.92..1.06`), paired with **`im2im_uq`** pixelwise OD bands (`λ̂`) and non-occluding exterior `Cividis` (`#FDEA45`) iso-risk contours (`0.000` interior `ΔE₀₀`).

---

## 4. Seven-Chapter Graduation Thesis Outline (`0%` NCKH Table/Chapter Duplication)

| Chapter | Title & Core Content | Target Length |
| :---: | :--- | :---: |
| **Ch. 1** | **Introduction & New Problem Formulation**: Three unresolved paradoxes of deterministic unpaired GAN virtual staining (0-GT cell verification blindness, optical null-space hallucinations, RGB Data Processing Inequality bottleneck); `RQ1–RQ4` and explicit `C1–C6` separation from `Baseline 0` (`M0`). | `10–12 pp` |
| **Ch. 2** | **Brightfield Optical Physics, Ill-Posed Inverse Theory & 2024–2026 Literature**: Dry-tissue Mie scattering & `R−B` dispersion, `NA=0.25` Abbe diffraction, Beer–Lambert `(C_H, C_E)` physics, `UOT-CFM`/Shortcuts, anti-stego Sim2Real, `LP-FT`/`WiSE-FT`, `LOPO-CRC` & `im2im-uq`, and concise `Baseline 0` (`M0`) summary (`<= 2.5 pp`). | `16–18 pp` |
| **Ch. 3** | **Cohort Infrastructure, `4,440`-Edge Physical `3×3` Overlap Oracle & Anti-Stego Data Pipeline**: Zero-leakage `35/5/6` CTUMP cohort (`46` patients), homogeneous `3×3` overlap graph (`3,376 / 428 / 636`), `PR-DegradNet v2` + `GlaS`/`CRC-VAL-HE-7K` `0.5×` physical scale matching, and synthetic Ghost-Crypt / Anucleate-RBC negative controls. | `16–18 pp` |
| **Ch. 4** | **Model A (`OverlapStochasticBridgeNet v2`) & Model B (`BioSim2Real-PanopticNet v2.1`)**: FP32 OD `BeerLambert-UOT-CFM v2` (`2A -> 2B -> WiSE-FT`, `K=4..8`, `1–2 NFE`, `L_mvo`); zero-mean `R−B` high-pass `σ=4.0 px` dispersion, bounded real-domain nuclear self-training `[0.10, 0.26]`, frozen-encoder dry-mass `PatchNCE`, HoVer-NeXt + Evidential Dirichlet + `Betti-1`, stage-selective `WiSE-FT`. | `20–22 pp` |
| **Ch. 5** | **Model C (`DryBridgeLPFTGenNet`), `40`-Cluster `LOPO-CRC` & `im2im_uq`**: `5`-ch physical input + 2D Haar De-Grit stem, strict `239`-key `LP-FT` + `L2-SP`/MRL replay, `[16:240]` cross-modal `PatchNCE` + full-patch `OD-LSeSim`, BN-free `WiSE-FT`, `Hybrid` gate (`w_jsd=0.0`), `40`-cluster `LOPO-CRC` (`α_min=0.025`), pixelwise `im2im_uq` (`λ̂`), and non-occluding `Cividis` contours. | `18–20 pp` |
| **Ch. 6** | **Unified 5-Axis Evaluation (`M0` vs. Models A, B, C) & Patient-Cluster Biostatistics**: Complete head-to-head results from `benchmark_vs_baseline0.py` across Axes `A1–A5`, `40`-cluster `LOPO-CRC` + `im2im_uq` calibration table, `R−B` dispersion verification table, 6-column visual panel, and patient-cluster `95%` CIs / Kish `DEFF`. | `22–24 pp` |
| **Ch. 7** | **Conclusions, Clinical Ergonomics & Future Roadmap**: Quantitative answers to `RQ1–RQ4`, honest `NA=0.25` optical boundaries, fail-closed *H. pylori*/*HER2* policy, and future external-cohort (`BRIDGE`/`Lizard`/`GastritisMIL`) & optical hardware co-design (`Dome-FPM`, `ORH MRMC`) roadmap. | `6–8 pp` |

---

## 5. Unified 5-Axis Evaluation Matrix (`benchmark_vs_baseline0.py` `A1..A5` & Roadmap Mapping)

Resolving the legacy dual-taxonomy ambiguity (`F3` in `CLAUDE_SONNET_THESIS_WAVE5_SYNC_PLAN.md`), Chapter 6 uses the exact operational **`A1..A5` axes** implemented in `trust_histology/eval/benchmark_vs_baseline0.py` (commit `bc3b03b`), mapped transparently to the broader external validation roadmap:

| Operational Axis (`benchmark_vs_baseline0.py`) | Evaluated Cohort & Scope (Active Wave-5 Cycle) | Primary Quantitative Metrics | Anti-Circularity & Contract Guards (`bc3b03b`) | Legacy Outline / External Roadmap Mapping |
| :--- | :--- | :--- | :--- | :--- |
| **Axis `A1`: Beer–Lambert Optical & Stain Realism (`10×`, `1:1`)** | Native `10×` CTUMP `256×256` crops (`1:1` sensor pixels) vs. real H&E reference crops | 32-quantile `W_1(C_H, C_E, mean)`, multiscale 2D `(C_H, C_E)` `Patch-SWD`, Frangi worm-ridge index (`WRI`), clean-glass OD leak, `BIGR`, native `1:1` white-balanced `LapVar` ratio | `1:1` raw sensor pixels (`AGENTS.md` #2); dual `I_0` `raw_native` vs `clinical_wb`; `M0` + Models A, B, C evaluated under identical config (`track_a_k=4, track_a_nfe=2`) | Maps to optical & morphological realism; external `BRIDGE`/`DermaRepo` physical same-slide evaluation is future roadmap |
| **Axis `A2`: `3×3` Physical Overlap Equivariance & Selective Risk** | CTUMP physical `3×3` homography overlap pairs (`428` val / `636` sealed test edges) | Same-cell `3×3` overlap OD MAE (`Δ_overlap`), Spearman `ρ(UQ, Err)`, background-vs-tissue uncertainty gap, `AURC` (risk @ `100/80/60%` coverage) | `100%` real unstained sensor views (`cv2.warpPerspective` `3×3`); zero simulator circularity; Track B uses aleatoric OD std alongside semantic vacuity | Direct match to legacy Axis 3 (Zero-GT Same-Cell Overlap Oracle) + Conformal risk-coverage curves |
| **Axis `A3`: Anti-Hallucination Negative Controls** | Synthetic acellular & artifact controls (`GT nuclei = 0`): Clean Glass, Ghost Crypts, Anucleate RBC (`HC-04`) | Phantom nuclear OD fraction on clean glass, Ghost Crypts, and anucleate RBCs; Track B panoptic nuclear FP rate | Zero-GT physical ground truth (`GT = 0`); catches `M0`'s `84.7%` anucleate RBC false-purple defect | Direct match to legacy Axis 5 negative-control stress tests (`HC-01..05`) |
| **Axis `A4`: Foundation Representation Quality** | CTUMP `3×3` overlap pairs & Haar-denoised unstained inputs (Model C trained vs. untrained vs. `M0` encoder) | Global & spatial `RankMe`, `3×3` overlap Top-1 retrieval margin & spatial cosine, 2D Haar de-grit stability, Matryoshka `64/256/768` margins | Evaluates stain-free encoder geometry independently of virtual-staining pixel rendering | Supports Model C (`DryBridge-MRL` -> `DryBridgeLPFTGenNet`) representation preservation during `LP-FT` |
| **Axis `A5`: Sealed External `Phikon-v2` Judge (`LAW-04`)** | One-shot evaluation on the `6` sealed held-out CTUMP test patients (`PAT_test`) | Unbiased `MMD²`, cosine to real H&E centroid, patient-cluster `KID` (`95%` CI) across `M0`, A, B, C | **`LAW-04`**: `0` `phikon` imports in training; **`P0-EVAL-01` & `P1-EVAL-02` (`bc3b03b`)**: fail-fast `FileNotFoundError` on missing checkpoint, `--require-real-phikonv2` raises `RuntimeError` if `is_mock=True`, white-balanced inputs (`inputs_white_balanced=True`) | Direct match to legacy Axis 4/5 held-out perceptual judge; external `Lizard`/`GastritisMIL`/`HiESD` remain unscored roadmap |

*Supplementary Calibration & Physics Tables in Chapter 6*:
- **Table 6-F (`40`-Cluster `LOPO-CRC` & `im2im_uq`)**: Reports feasibility (`C >= ceil(B/α)`), `τ̂`, cluster coverage, empirical cluster risk, selective risk, deferral rate, and pixelwise `im2im_uq` `λ̂` across `α ∈ {0.025, 0.05, 0.10}` on the `40` non-test patients (`cal ∩ test = ∅`).
- **Table 6-G (`Rayleigh–Mie R−B` Dispersion Verification — Model B v2.1)**: Reports uniform-patch high-pass `mean(R−B)` (`= 0` within floating-point tolerance), opposing mucin-vacuole vs. basement-membrane `R−B` sign, and real-domain nuclear area fraction adherence inside `[0.10, 0.26]`.

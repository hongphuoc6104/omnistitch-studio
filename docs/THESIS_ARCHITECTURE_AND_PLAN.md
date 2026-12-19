# Thesis Architecture & Master Plan — Trust-Calibrated & Morphometry-Verified Computational Histology

- **Unified English Title**: *Trust-Calibrated and Morphometry-Verified Computational & Generative Histology from Unstained Gastrointestinal Biopsies via Overlap-Equivariant Stochastic Bridges, Closed-Loop Sim2Real Panoptic Co-Learning, and Conformal Hallucination Risk Control*
- **Unified Vietnamese Title**: *Mô bệnh học tính toán và tạo sinh hiệu chuẩn độ tin cậy – kiểm chứng hình thái từ tiêu bản sinh thiết đường tiêu hóa chưa nhuộm: Cầu nối dòng ngẫu nhiên bất biến chồng biên, đồng học phân đoạn khép kín Sim2Real và kiểm soát rủi ro ảo giác Conformal*
- **Git Branch**: `feat/lvtn-trust-calibrated-histology` (branched cleanly off `feat/unpaired-virtual-he-staining` @ `ea4c78b`; `unpaired_virtual_he/` preserved untouched as **`Baseline 0`**)

---

## 1. Executive Thesis Statement

**Core Research Question**: *When unstained brightfield gastrointestinal biopsy images contain optically weak or ambiguous local cues (low phase contrast, vignetting, dry-tissue scatter, or necrotic artifacts), how can a computational histology model simultaneously (1) maximize truly recoverable cellular and glandular structure beyond rigid deterministic GAN mappings, and (2) mathematically separate, bound, and visually flag optical null-space hallucinations without per-pixel wet-lab ground truth?*

This Graduation Thesis establishes a unified **Trust-Calibrated & Morphometry-Verified Computational Histology** architecture evaluated via a **3-Track Parallel GPU Experimental Tournament**, demoting the completed NCKH SV 2026 deterministic `ResNet-9` model (`unpaired_virtual_he/`) strictly to **`Baseline 0`** (`6 / 6` Ironclad Thesis Separation Criteria PASS).

```mermaid
flowchart TD
    subgraph SHARED["Shared Core Infrastructure (trust_histology/data & trust_histology/eval)"]
        D0["Anonymized Cohort (35/5/6 Zero-Leakage, seed=2026)<br/>4,786 MKTV8 FOVs (4X & 10X) + 346 WSI Mosaics (13.95 GP)<br/>4,440 Physical Overlap Edges (3,376 Train / 428 Val / 636 Test)<br/>Strict 3x3 cv2.warpPerspective & Native 1:1 Var(Laplacian)"]
        D1["Public Annotated & Physical Same-Slide Cohorts<br/>Physical Pairs: BRIDGE (869 slides), DermaRepo 10X<br/>Cells/Glands: Lizard (495k), GlaS, CRAG, EBHI-Seg<br/>Gastric WSI-MIL: GastritisMIL (800 WSIs), HiESD (104 WSIs)"]
    end

    subgraph TRACKA["Track A (GPU Slot 1): BeerLambert-UOT-CFM v2"]
        TA1["OverlapStochasticBridgeNet<br/>FP32 2-Ch (C_H, C_E) OD Space + PixelLayerNorm2d<br/>Zero 1:1 Raw Skip + Stray-Light OD Ceiling"]
        TA2["Unbalanced Sinkhorn OT (eps=0.04, tau=0.30) + Shortcut (t, d)<br/>+ MVO Equivariance on 3,376 Overlap Edges<br/>K=4..8 Posterior Samples in 1-2 NFE -> (Mean H&E, OD Variance)"]
        TA1 --> TA2
    end

    subgraph TRACKB["Track B (GPU Slot 2): BioSim2Real-PanopticNet"]
        TB1["PR-DegradNet v2 (Anti-Stego 0.00-px De-Stainer)<br/>Airy OTF (NA 0.75->0.25) + 1D DPI Bottleneck + STE uint8<br/>+ 10% Synthetic Ghost-Crypt & Anucleate-RBC Negative Controls"]
        TB2["Closed-Loop Panoptic-StainNet<br/>Stride-4 ConvNeXt + HoVer Instance + Evidential Dirichlet Vacuity<br/>+ Betti-1 Gland Head + Beer-Lambert OD H&E Decoder"]
        TB1 --> TB2
    end

    subgraph TRACKC["Track C (GPU Slot 3): DryBridge-MRL + CALIFUSE-CRC"]
        TC1["DryBridge-MRL (5-Ch Physical Tensor: sRGB + Delta_heme + M_tis)<br/>2D Haar De-Grit Stem + Stride-4 ConvNeXt Matryoshka (64..768)<br/>Aligned to Frozen Kaiko ViT-B/8 & CTransPath 1.0 mpp"]
        TC2["CALIFUSE-CRC + Uncertainty-Gated WSI ABMIL<br/>Multi-Teacher JSD + PFM Orthogonal Subspace OOD Residual<br/>Uncertainty-Penalized Whole-Strip Attention on 346 WSIs"]
        TC1 --> TC2
    end

    subgraph GATE["Clinical Trust & Risk Control Layer"]
        U1["Patient-Cluster LOPO Conformal Risk Control (E[R_cluster(tau)] <= alpha)<br/>Independent Held-Out Phikon-v2 Judge (LAW-04)<br/>Non-Occluding Cividis Iso-Risk Contours (0.000 Interior Delta-E)"]
    end

    D0 --> TA1 & TB1 & TB2 & TC1
    D1 --> TB1 & TC1
    TA2 & TB2 & TC2 --> U1
```

---

## 2. Verified Data & Optical Reality

| Asset / Physical Constraint | Verified Ground Truth | Design Consequence |
| :--- | :--- | :--- |
| **Internal Anonymized Cohort** | `46` patients (`PAT_01..PAT_46`), zero-leakage **`35 train / 5 val / 6 test`** (`seed=2026`, `0` cross-split patient/MD5 overlap), `4,786` unique MKTV8 frames (`4,411` at `10X`, `375` at `4X`) | Unpaired real unstained/H&E brightfield training, bilateral real-H&E silver-standard concordance (`36/46` full 4-way patients), and sealed clinical stress testing |
| **Intra-Slide Multi-View Overlap Graph** | `346` focus-preserving WSI mosaics (`13.95 GP`) yielding **`4,440` spanning-tree overlap edges** (`3,376 train / 428 val / 636 test`, `~25.26 GP` repeated same-cell observations under vignetting & exposure drift) | **Zero-GT Physical Hallucination Oracle (`Δ_overlap`)** and real-domain multi-view equivariance supervision via strict `3x3` homographies |
| **Optical Resolution & `NA` Boundary** | `10X NA=0.25` (`d_Abbe ≈ 1.10 µm`, effective pitch `~0.45–0.85 µm/px`); `0` `20X/40X` frames, `0` Z-stacks, `0` same-section restained pairs | Enforces stride-4 `ConvNeXt` + `8x8` patch backbones (avoiding `16x16` ViT collapse on `7–9 px` nuclei), stratified `4-major` vs `2-rare` nuclear reporting, and fail-closed rejection of sub-diffraction *H. pylori* / `HER2` claims |
| **External Public Ground-Truth Cohorts** | Physical same-slide pairs: `BRIDGE` (`869` slides, `arXiv:2611.13883`), `DermaRepo 10X`; Cellular/glandular: `Lizard` (`495k` 6-class nuclei), `GlaS`, `CRAG`, `EBHI-Seg`; Gastric WSI-MIL: `GastritisMIL` (`800` WSIs), `HiESD` (`104` WSIs), `NCT-CRC-HE-100K`, `Chaoyang` | Supplies `0.00-px` cellular/glandular/WSI ground truth and physical external validation completely independent of the internal simulator |

---

## 3. Three-Track Parallel Architecture

### Track A (GPU Slot 1) — `OverlapStochasticBridgeNet` (`trust_histology/track_a_bridge/`)
- **Paradigm**: GAN-free **Unbalanced Optimal Transport Conditional Flow Matching (`UOT-CFM v2`, Eyring et al. ICLR 2024) + Shortcut Self-Consistency (Frans et al. ICLR 2025)** in FP32 2-channel Beer-Lambert `(C_H, C_E)` optical density space (`PixelLayerNorm2d`, zero `1:1` raw skip, stray-light OD ceiling `[1.860, 1.667, 1.860]`).
- **Anti-Hallucination Mechanisms**:
  - Unbalanced Sinkhorn coupling (`eps=0.04, tau=0.30`) relaxes mass conservation so blood clots, tissue folds, and debris are down-weighted rather than forced into fake basophilic nuclei.
  - Shortcut step-size conditioning `(t, d)` enables `K=4..8` posterior H&E realizations in `1–2 NFE`, outputting `(mean_he_rgb, od_epistemic_variance_map, hallucination_risk_score)`.
  - Multi-View Overlap Equivariance (`L_mvo`) across `3,376` physical train overlap edges aligns mean `(C_H, C_E)` chromophores on recoverable tissue while calibrating posterior variance against empirical cross-view discrepancy.

### Track B (GPU Slot 2) — `BioSim2Real-PanopticNet` (`trust_histology/track_b_sim2real/`)
- **Paradigm**: **Physics-Calibrated Anti-Stego Sim2Real (`PR-DegradNet v2`) + Closed-Loop Panoptic 6-Class Cellular & `Betti-1` Glandular Morphometry**.
- **Anti-Hallucination Mechanisms**:
  - `PR-DegradNet v2` combines differential Airy OTF blurring (`NA=0.75 -> 0.25`) with a 1D stain-blind dry-mass DPI bottleneck and STE `uint8` quantization, eliminating steganographic H&E leakage (`ΔR²_stego <= 0.030`) while injecting synthetic **Acellular Ghost-Crypt & Anucleate-RBC (`HC-04`) Negative Controls**.
  - Stride-4 `ConvNeXt` HoVer nuclear instance head + **Evidential Dirichlet** 6-class head (`vacuity u_cell = K/S`) + `Betti-1` glandular topology head + Beer-Lambert OD H&E decoder co-trained with real-domain CTUMP overlap equivariance.
  - Audits the **4-way cellular decomposition**: `TP_correct`, `TP_misclass`, `FP_phantom` (including Ghost-Crypt FP count), and `FN_missed`, reporting stratified `mPQ+_4major` (`98.3%` optically resolvable nuclei) alongside honest `mPQ+_2rare` optical-cutoff granulocytes.

### Track C (GPU Slot 3) — `DryBridge-MRL + CALIFUSE-CRC` (`trust_histology/track_c_foundation/`)
- **Paradigm**: **Direct Stain-Free Cross-Modal Pathology Foundation Alignment (`Pathryoshka` / `MuCoDi`) + Patient-Cluster Conformal Selective Risk Control (`CALIFUSE-CRC`) + Whole-Strip Gated ABMIL (`DryStrip-UGMIL`)**.
- **Anti-Hallucination Mechanisms**:
  - Ingests a **5-channel physical tensor** (`L_bg`-normalized linear sRGB + intrinsic hemoglobin Q-band `Δ_heme` + tissue mask `M_tis`) into a 2D Haar Frequency-Gated De-Grit Stem and stride-4 `ConvNeXt` Matryoshka encoder (`64..768` nested dimensions).
  - Aligns directly to frozen open pathology foundation teachers (`Kaiko ViT-B/8` & `CTransPath 1.0 mpp`, keeping `Phikon-v2` 100% untouched as external judge per `LAW-04`) via multi-view overlap equivariance + intra-patient hard-negative NCE (defeating `Patient-ID` shortcuts).
  - Fuses multi-teacher JSD disagreement, orthogonal subspace OOD residual `||(I - U_k U_k^T)(z - μ)||_2`, and overlap dispersion inside **Patient-Cluster Conformal Selective Risk Control** (`E[R_cluster(τ̂)] <= α`), gating Whole-Strip `ABMIL` attention across `346` WSI mosaics (`α̃_i ∝ exp(a(z_i) - λ u_i)`).

---

## 4. Seven-Chapter Graduation Thesis Outline (`0%` NCKH Table/Chapter Duplication)

| Chapter | Title & Core Content | Target Length |
| :---: | :--- | :---: |
| **Ch. 1** | **Introduction & New Problem Formulation**: Three unresolved paradoxes of deterministic unpaired GAN virtual staining (0-GT cell verification blindness, on-cone Ghost-Crypt / `HC-01..05` hallucinations, RGB Data Processing Inequality bottleneck); explicit demarcation from NCKH `Baseline 0`. | `10–12 pp` |
| **Ch. 2** | **Brightfield Optical Physics, Ill-Posed Inverse Theory & 2024–2026 Literature**: Dry-tissue Mie scattering, `NA=0.25` Abbe diffraction, hemoglobin Q-band physics, UOT-CFM/Shortcuts, anti-stego Sim2Real, multi-teacher PFM alignment, WSI-MIL, Conformal Risk Control, and concise `Baseline 0` review (`<= 2.5 pp`). | `16–18 pp` |
| **Ch. 3** | **Multi-Cohort Infrastructure, `4,440`-Edge Physical Overlap Oracle & `PR-DegradNet v2`**: Zero-leakage `35/5/6` cohort + public cohorts, homogeneous `3x3` overlap graph, 1D DPI anti-stego de-staining, and synthetic Ghost-Crypt / anucleate-RBC controls. | `16–18 pp` |
| **Ch. 4** | **Track A (`OverlapStochasticBridgeNet`) & Track B (`BioSim2Real-PanopticNet`)**: FP32 OD UOT-CFM v2 + Shortcut 2-NFE posterior sampling + `L_mvo`; stride-4 HoVer-NeXt + Evidential Dirichlet vacuity + `Betti-1` glandular topology + closed-loop H&E feedback. | `20–22 pp` |
| **Ch. 5** | **Track C (`DryBridge-MRL`, `CALIFUSE-CRC` & `DryStrip-UGMIL`)**: 5-channel `Δ_heme` Haar De-Grit stem, Matryoshka distillation, intra-patient hard-negative alignment, orthogonal subspace OOD detection, uncertainty-gated WSI ABMIL, and non-occluding `Cividis` contours. | `18–20 pp` |
| **Ch. 6** | **Non-Circular 5-Axis Evaluation, 4-Arm Ablation Beating `Baseline 0` & Cluster Biostatistics**: Complete results across external same-slide pairs, cellular/glandular benchmarks, `636` sealed overlap edges, bilateral wet-H&E concordance (`Gwet's AC1`, `TOST`), Ghost-Crypt stress tests, and LOPO Conformal Risk-Coverage (`AURC/E-AURC`). | `22–24 pp` |
| **Ch. 7** | **Conclusions, Clinical Ergonomics & Future Roadmap**: Quantitative answers to `RQ1–RQ4`, transparent `NA=0.25` physical boundaries, fail-closed *H. pylori*/*HER2* policy, and future optical hardware co-design (`Dome-FPM`, circular cross-polarizer, `ORH MRMC`). | `6–8 pp` |

---

## 5. Non-Circular 5-Axis Evaluation Matrix

| Axis | Independent Evaluation Cohort | Reference / Ground Truth | Primary Metrics | Anti-Circularity Guard |
| :--- | :--- | :--- | :--- | :--- |
| **Axis 1: External Physical Same-Slide Pairs** | `BRIDGE` (`869` dewaxed->H&E slides) & `DermaRepo 10X` | Physical chemical H&E on the **exact same glass slide** + ISUP grades | `AUROC`, `κ_w`, `Cosine/CKA`, `bPQ`, `DISTS`, Spearman `ρ(UQ, Err)` | `0%` involvement of internal simulator |
| **Axis 2: Certified Public GI Benchmarks** | `Lizard` (`495k`), `GlaS`, `CRAG`, `EBHI-Seg`, `GastritisMIL` (`800` WSIs), `HiESD` (`104` WSIs), `Chaoyang`, `CRC-VAL-7K` | Expert pathology masks & slide diagnoses transferred at `0.00 px` | `bPQ`, `mPQ+_4major` vs `mPQ+_2rare`, 4-way `TP/FP/Misclass`, `Gland Dice`, `Betti-1`, WSI `Macro-AUROC`, `Sens@90Spec`, `HiESD Heatmap IoU` | 1D DPI bottleneck + STE `uint8` (`ΔR²_stego <= 0.030`); 4-arm ablation vs `Baseline 0` |
| **Axis 3: Zero-GT Same-Cell Overlap Oracle** | `636` sealed CTUMP `test` edges (`428` `val` calibration) | Two real MKTV8 sensor views of the exact same physical cells (`3x3 H`, `<0.8 px`) | Same-cell `Δ_overlap` (OD/`C_H`/`C_E`), label flip rate `%`, MIL attention stability `\|Δα\|` | `100%` raw unstained brightfield sensor pixels; any cross-view drift above physical floor is confirmed hallucination |
| **Axis 4: Bilateral Real Wet-H&E Silver Standard** | `36–37` bilateral CTUMP patients (`346` WSI strips; `test=6` sealed + LOPO) | Real chemical H&E sections from the same patient read by frozen teachers | `Gwet's AC1/AC2`, `Linear CKA`, cross-modal `Recall@K / MRR`, `patient_cluster_tost`, Kish `DEFF`, `ITD` | Independent physical wet-H&E sections; cluster-adjusted CIs |
| **Axis 5: On-Cone OOD, Conformal & Kill-Switch** | Synthetic Ghost Crypts, `HC-01..05` biopsy artifacts, `OD > 2.5` folds, *H. pylori* negative controls | Known acellular/artifact GT (`GT nuclei = 0`) + held-out patient clusters | `Ghost-Crypt / OOD AUROC`, `False-Purple RBC <= 5%`, `AURC / E-AURC`, LOPO risk `<= 0.05`, `Patient-ID` probe `~chance`, held-out `Phikon-v2` KID (`LAW-04`) | `Phikon-v2` 100% isolated from training; strict `cal ∩ eval == ∅` patient split |

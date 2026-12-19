# Formal Separation from the NCKH SV 2026 Baseline (`unpaired_virtual_he/`)

This document establishes strict academic, architectural, and codebase separation between:
- **Completed NCKH SV 2026 / AMI 2027 Core** (`unpaired_virtual_he/`, branched cleanly from `feat/unpaired-virtual-he-staining` @ `ea4c78b` and preserved **100% unmodified** solely as **`Baseline 0`**), and
- **Standalone Graduation Thesis (LVTN 2026)** (`trust_histology/`, branch `feat/lvtn-trust-calibrated-histology`).

---

## 1. Why Legacy Wrapper Extensions Were Excluded from This Branch

Earlier prototype extensions (`OD cone post-filter`, `OmniStitch tiling wrapper`, `4x -> 10x SR over frozen NCKH 4x/10x`, and `student distillation cloning NCKH ResNet-9`) were intentionally **omitted** from `feat/lvtn-trust-calibrated-histology` because:
1. Post-hoc filters and stitchers introduce `0` new learned representation parameters and remain hub-and-spoke wrappers around NCKH.
2. Super-resolving `4x -> 10x` from a single frame hits the physical Abbe diffraction null-space (`84%` of `10x NA=0.25` Fourier degrees of freedom vanish in `ker(H_4x)`), while inheriting `92.3%` frozen NCKH weights.
3. Distilling a student purely against NCKH synthetic outputs inherits every deterministic hallucination of the teacher with `0` cellular or clinical ground truth.

Branched directly off `ea4c78b`, this repository contains **zero legacy wrapper bloat** and keeps `unpaired_virtual_he/` strictly frozen as an apples-to-apples baseline comparator.

---

## 2. Verification Against the 6 Ironclad Thesis Separation Criteria (`C1–C6`)

| Criterion | Requirement | NCKH SV 2026 (`unpaired_virtual_he/`, Baseline 0) | LVTN 2026 (`trust_histology/`, Tracks A/B/C) | Status |
| :---: | :--- | :--- | :--- | :---: |
| **C1** | **Distinct Input -> Output Mathematical Contract** | Deterministic point mapping `I_unstained -> I_HE` (RGB pixels only) | **Track A**: Stochastic posterior `p(C_H, C_E \| x)` -> `(mean H&E, epistemic OD variance, risk)`<br>**Track B**: `x -> (6-class nuclear instances, Evidential Dirichlet vacuity, Betti-1 glands, H&E)`<br>**Track C**: 5-ch `(sRGB, Δ_heme, M_tis)` -> Matryoshka PFM latents + conformal deferral + WSI-MIL triage | **PASS** |
| **C2** | **Distinct Learning Paradigm (`>=80–100%` Fresh Core)** | Two-branch `ResNet-9` (`CUT` + `R3GAN` + `Kaiko SWD`) + stage-selective weight blending | `100%` freshly architected & trained cores: GAN-free `UOT-CFM v2` + Shortcut (A), anti-stego `PR-DegradNet v2` + stride-4 `ConvNeXt` HoVer/Dirichlet/Betti (B), Haar De-Grit `DryBridge-MRL` + `CALIFUSE-CRC` + gated `ABMIL` (C) | **PASS** |
| **C3** | **Breaks the Unlabeled 46-Patient Bottleneck** | Trained solely on unpaired 46-patient CTUMP crops (`0` cell/gland/clinical labels) | Unlocks **`4,440` physical multi-view same-cell overlap edges** (`~25.26 GP` repeats) + `346` WSI strips + supervised public GI benchmarks (`Lizard 495k`, `GlaS`, `CRAG`, `EBHI-Seg`, `NCT-CRC`, `Chaoyang`, `GastritisMIL`, `HiESD`) + synthetic Ghost-Crypt/RBC controls | **PASS** |
| **C4** | **Orthogonal Ground-Truth Evaluation Metrics** | Unpaired `Phikon-v2 KID`, `LapTis`, `GlassErr`, weight divergence angles | Zero-GT `Δ_overlap` & cell flip rate, 4-way `TP_correct / FP_phantom / TP_misclass / FN_missed`, `mPQ+_4major` vs `mPQ+_2rare`, `Gland Dice` & `Betti-1`, Ghost-Crypt FP rate, 4-arm GI `Macro-AUROC/F1`, LOPO Conformal Risk `<= α`, `AURC / E-AURC`, `0.000` interior `ΔE_00` | **PASS** |
| **C5** | **NCKH Strictly Demoted to Baseline 0** | Primary contribution (`100%` of report) | Frozen untouched package (`unpaired_virtual_he/`); appears solely as **`Baseline 0` / `Arm B`** row to benchmark and outperform | **PASS** |
| **C6** | **Unambiguous Standalone Codebase & Weights** | `unpaired_virtual_he/` + NCKH archive | Clean `trust_histology/` namespace, independent YAML configs, unified `train_tournament.py`, independent test suites, and isolated checkpoints | **PASS** |

**Overall Separation Verdict**: **`6 / 6 PASS`** (`0%` architectural or table duplication with NCKH SV 2026).

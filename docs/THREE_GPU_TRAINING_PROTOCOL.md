# Wave-5.1..5.3 Experimental Training & Evaluation Protocol (Single-GPU 96 GB Sequential / Multi-GPU Parallel)

This protocol governs cloud GPU training and post-training evaluation of the three standalone experimental tracks in `feat/lvtn-trust-calibrated-histology` (commits `453171f`, `9f7a20a`, `bc3b03b`), supporting both the **Wave-5 Single-GPU `96 GB` Sequential Master Tournament** (`Stage 1 -> Stage 2 -> Stage 3` on a single `RTX PRO 6000 Blackwell 96 GB` or equivalent high-VRAM GPU) and **Multi-GPU Parallel Execution** (e.g., dual `Tesla T4 16 GB` FP16 or 3-slot `80–96 GB` runs).

> **Operational Security Rule**: Cloud account credentials, authentication tokens, Gmail addresses, personal profile aliases, and raw hospital specimen codes are strictly excluded from this repository and from all training logs. All scripts operate exclusively on anonymized UIDs (`PAT_01..PAT_46`) and 12-hex SHA-256 hashes.

---

## 1. Wave-5.1 / 5.2 / 5.3 Tournament Execution Matrix

| Stage / Slot | Track & Package | Primary Config | Final Wave-5.1..5.3 Architecture | Datasets & Initialization | Wave-5 Step Schedule & Final Artifact |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Slot 1)** | **Track A** (`trust_histology.track_a_bridge`) | `configs/track_a_stochastic_bridge.yaml` | **`OverlapStochasticBridgeNet v2`** (`BeerLambert-UOT-CFM v2`, `PixelLayerNorm2d`, `0` BN, `0` raw `1:1`/`1/2` skips, `K=4, NFE=2`) + `Kaiko` Projected `R3GAN` / `HaarD` / `SWD` + BN-free `WiSE-FT` | CTUMP `35`-patient `10X` + `3,376` train `3×3` overlap edges (warm-started from rescued Wave-5 `s400`) | **Stage 2A** (`3,200` steps) -> **Stage 2B** HF polish (`1,400` steps, `uncertainty_head` frozen) -> Layer-selective `WiSE-FT` (`TRACK_A_WISEFT_DEFAULT_ALPHAS`) -> `wiseft_track_a_final.pt` + `val_summary.json` |
| **Stage 2 (Slot 3)** | **Track C-Hybrid** (`trust_histology.track_c_foundation`) | `configs/track_c_hybrid_cgen.yaml` | **`DryBridgeLPFTGenNet`** (`strict=True` `239`-key init from `12k` `DryBridge-MRL` + `LP-FT` + `L2-SP`/MRL replay + `[16:240]` Cross-Modal `PatchNCE` + full-patch `256×256` `OD-LSeSim` + `Kaiko` `R3GAN`/`SWD` + `Hybrid` gate `w_jsd=0.0` + `40`-cluster `LOPO-CRC` & `im2im_uq`) | CTUMP `35`-patient `10X` + `3,376` overlaps + frozen `Kaiko ViT-B/8` & `CTransPath`; `40`-cluster `LOPO-CRC` on `35 train + 5 val` (`cal ∩ test = ∅`) | **`4,500` steps** (`Phase 0 burn-in: 250` -> `Phase 1 LP: 2,250` -> `Phase 2 FT: 4,500`, restoring `ckpt_lp_final.pt` on resume) -> BN-free `WiSE-FT` + `40`-cluster `LOPO-CRC` (`α_min=0.025`) -> `checkpoint_wiseft_final.pt` + `val_hybrid_conformal_summary.json` |
| **Stage 3 (Slot 2)** | **Track B v2.1** (`trust_histology.track_b_sim2real`) | `configs/track_b_sim2real_panoptic.yaml` | **`BioSim2Real-PanopticNet v2.1`** (`PR-DegradNet v2` + zero-mean high-pass `R−B` dispersion `σ=4.0 px` + `RealDomainNuclearSelfTrainingLoss [0.10, 0.26]` + frozen-encoder dry-mass `PatchNCE` + `HoVer-NeXt` / 6-class Dirichlet / `Betti-1` + `Kaiko` `R3GAN`/`SWD` + stage-selective `WiSE-FT`) | `GlaS` (`0.62005 µm/px`, `κ ∈ [1.35, 1.60]`) + `CRC-VAL-HE-7K` (`0.50 µm/px`, `κ ∈ [1.70, 2.00]` mosaic) + CTUMP `35`-patient `10X` + Ghost-Crypt/RBC controls (fresh Stage-2 from `track_b_stage1_done.pt`) | **`3,600` steps** (`Phase 0 burn-in: 200` -> `Phase 1: 2,000` -> `Phase 2 stain polish: 3,600`) -> Stage-selective `WiSE-FT` (`enc 0.0, panoptic 0.0, ctx 0.15, stain 0.30`) -> `track_b_wiseft_final.pt` + `track_b_summary.json` |

*(Note: `CALIFUSE` multi-teacher JSD and whole-strip `UncertaintyGatedABMIL` from Wave-1/Wave-2 drafts are retired from the Wave-5 Track C-Hybrid deliverable; `w_jsd = 0.0` is locked in `calibrate_hybrid_lopo_conformal`.)*

---

## 2. Deterministic Data, Conformal Calibration & Zero-Leakage Protocol

1. **Fixed Patient Split (`seed=2026`, `LAW-01`)**:
   - `train`: `35` patients (`3,376` intra-slide spanning `3×3` overlap edges).
   - `val`: `5` bilateral patients (`428` overlap edges) — hyperparameter & `WiSE-FT` selection.
   - `test`: `6` bilateral patients (`636` overlap edges) — strictly sealed until final 4-stainer tournament evaluation.
2. **Non-Vacuous `40`-Cluster `LOPO-CRC` (`CASE-062`)**:
   - Single-split `val`-only calibration (`C = 5`) hits the finite-sample floor `α_min = 1/(5+1) ≈ 0.1667 > 0.10` (`vacuous_zero_coverage`).
   - Phase-3 evaluation in `cgen_trainer.py` therefore runs **`40`-cluster `LOPO-CRC`** across all `40` non-test patients (`35 train + 5 val`, strictly enforcing `cal ∩ test = ∅` and zero fold overlap), achieving **`α_min = 1/40 = 0.025`** and outputting both cluster risk certificates (`α ∈ {0.025, 0.05, 0.10}`) and pixelwise **`im2im_uq`** OD bands (`λ̂`).
3. **External Judge Isolation (`LAW-04`) & Fail-Fast Eval (`CASE-063`)**:
   - Frozen `owkin/phikon-v2` is **forbidden** inside any training loss, discriminator, or distillation teacher across Tracks A, B, and C (`0` imports outside `trust_histology/eval/`).
   - Training discriminators/teachers use strictly open `Kaiko ViT-B/8` (with CUDA `timm` `HF_HOME` fallback, raising `RuntimeError` rather than falling back to `_DeterministicMockBackbone` on GPU) and `CTransPath`.
   - Final 4-stainer evaluation (`benchmark_vs_baseline0.py`) enforces **`P0-EVAL-01` fail-fast**: missing Track C-Hybrid checkpoints raise `FileNotFoundError` (`synthetic=False`), and `--require-real-phikonv2` raises `RuntimeError` if Axis 5 degrades to offline mock (`is_mock=True`).
4. **Checkpoint Hygiene (`Zero-RCE`)**:
   - Checkpoints serialize plain tensor dicts loadable via `weights_only=True` and persist to external storage / Drive mirror outside Git with SHA-256 verification.

---

## 3. Unified CLI Execution Commands

### Stage 0 — Mandatory Local/Cloud Pre-Flight Smoke Test (`<= 5s` per track, `0` RuntimeWarnings)
```bash
python3 -W error::RuntimeWarning -m trust_histology.track_a_bridge.trainer \
    --smoke-test --out-dir /tmp/smoke_a --iters 2 --batch-size 2 --patch-size 64 --base-ch 16 --seed 2026

python3 -W error::RuntimeWarning -m trust_histology.track_b_sim2real.trainer \
    --smoke-test --out-dir /tmp/smoke_b --seed 2026

python3 -W error::RuntimeWarning -m trust_histology.track_c_foundation.cgen_trainer \
    --smoke-test --no-pretrained-teachers --crop-size 256 --out-dir /tmp/smoke_c --seed 2026
```

### Stages 1 -> 2 -> 3 — Cloud GPU Training Launches
```bash
# Stage 1 — Track A: Stage-2A (3,200) -> Stage-2B HF Polish (1,400, frozen UQ) -> BN-Free WiSE-FT
python3 -m trust_histology.track_a_bridge.trainer \
    --data-root /content/data/ctup_10x \
    --cohort-manifest /content/manifests/ctup_cohort_manifest.json \
    --overlap-manifest /content/data/ctup_10x/overlap_edges_10x_3x3.json \
    --out-dir /content/runs/track_a_stochastic_bridge_10x \
    --mag 10X --patch-size 256 --base-ch 48 --nfe 2 --num-posterior-samples 4 --seed 2026

# Stage 2 — Track C-Hybrid: LP-FT (250 / 2,250 / 4,500) -> WiSE-FT -> 40-Cluster LOPO-CRC + im2im_uq
python3 -m trust_histology.track_c_foundation.cgen_trainer \
    --data-root /content/data/ctup_10x \
    --patient-manifest /content/manifests/ctup_cohort_manifest.json \
    --overlap-manifest /content/manifests/ctup_overlap_manifest.json \
    --parent-encoder-ckpt /content/weights/track_c_12k_parent.pt \
    --out-dir /content/runs/track_c_hybrid_cgen_10x \
    --variant base --mag 10X --teachers kaiko_vitb8,ctranspath --crop-size 256 \
    --total-steps 4500 --burn-in-steps 250 --lp-end-steps 2250 --conformal-alpha 0.10 --seed 2026

# Stage 3 — Track B v2.1: Dispersion-Restored Sim2Real + Panoptic Co-Learning (3,600) -> WiSE-FT
python3 -m trust_histology.track_b_sim2real.trainer \
    --data-root /content/data/ctup_10x/train \
    --public-gi-root /content/data/public_gi_data \
    --manifest /content/manifests/ctup_cohort_manifest.json \
    --overlap-manifest /content/manifests/ctup_overlap_manifest.json \
    --out-dir /content/runs/track_b_sim2real_panoptic_10x \
    --mag 10X --patch-size 256 --iters 3600 --seed 2026
```

### Stage 4 — Sealed 4-Stainer Head-to-Head Evaluation (`M0`, A, B, C across Axes `A1–A5`)
```bash
python3 -m trust_histology.eval.benchmark_vs_baseline0 \
    --with-track-c-hybrid \
    --track-a-k 4 --track-a-nfe 2 \
    --with-sealed-phikonv2 --allow-phikonv2-download --require-real-phikonv2 \
    --panel-out /content/eval/wave5_six_column_panel.png \
    --out-json /content/eval/wave5_4stainer_sealed_benchmark.json \
    --device cuda --seed 2026
```

---

## 4. Quantitative Convergence & Tournament Promotion Gates

Each track writes structured metrics (`train_metrics.jsonl` / `metrics.jsonl`) and validation summaries (`val_summary.json`, `val_hybrid_conformal_summary.json`, `track_b_summary.json`) and must clear all gates before final reporting:

| Gate ID | Metric / Criterion | Target Threshold | Applies To |
| :---: | :--- | :---: | :---: |
| **G1** | Zero `NaN`/`Inf` gradients, FP32 Beer–Lambert OD stability, `0` `BatchNorm2d`, `weights_only=True` reload parity `< 1e-5` | `100% PASS` | A, B, C |
| **G2** | Two-tone H&E polarity & optical cleanliness: negative `corr(C_H, C_E) <= -0.25`, `WRI <= 0.068`, `clean_glass_od_leak <= 0.003`, native `1:1` `LapVar ∈ [0.85, 1.25]` | `PASS` vs. `Baseline 0` | A, B, C |
| **G3** | Same-cell `3×3` overlap `Δ_overlap` equivariance & epistemic calibration Spearman `ρ(UQ, Err)` (`AURC` reduction vs. `Baseline 0`) | `ρ >= 0.55–0.65`, lower `AURC` | A, B, C |
| **G4** | Track B v2.1 physics & anti-stego guards: `|mean(disp_rb)| <= 1e-6` on uniform WB-shifted tiles, real-domain nuclear frac `∈ [0.10, 0.26]`, `ΔR²_stego <= 0.030`, anucleate RBC FP `<= 5%` | `100% PASS` | B |
| **G5** | Track C-Hybrid representation & coordinate guards: `239`-key `strict=True`, `[16:240]` Kaiko tap crop + `256×256` `m_tissue_od`, `RankMe >= 5.3`, `w_jsd == 0.0`, zero silent CUDA mock | `100% PASS` | C |
| **G6** | `40`-cluster `LOPO-CRC` (`α_min = 0.025`, `cal ∩ test = ∅`, feasible at `α ∈ {0.025, 0.05, 0.10}`), `im2im_uq` `λ̂`, `0.000` interior `Cividis` `ΔE_00`, and real `--require-real-phikonv2` (`is_mock=False`) | `E[R_cluster(τ̂)] <= α`, real `Phikon-v2` `KID` | A, B, C |

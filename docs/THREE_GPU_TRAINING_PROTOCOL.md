# 3-GPU Parallel Experimental Training Protocol

This protocol governs parallel cloud GPU training of the three standalone experimental tracks in `feat/lvtn-trust-calibrated-histology` across **three dedicated high-VRAM GPU compute slots** (`GPU Slot 1`, `GPU Slot 2`, `GPU Slot 3`).

> **Operational Security Rule**: Cloud account credentials, authentication tokens, personal identifiers, and raw hospital specimen codes are strictly excluded from this repository and from all training logs. All scripts operate exclusively on anonymized UIDs (`PAT_01..PAT_46`) and 12-hex SHA-256 hashes.

---

## 1. Parallel GPU Slot Assignment

| Compute Slot | Track & Package | Primary Config | Core Model | Primary Training Datasets | Target Budget |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **GPU Slot 1** | **Track A** (`trust_histology.track_a_bridge`) | `configs/track_a_stochastic_bridge.yaml` | `OverlapStochasticBridgeNet` (UOT-CFM v2 + Shortcut) | CTUMP `35`-patient `10X`/`4X` + `3,376` train overlap edges | `15,000` steps (`~8–12 h` on 80–96 GB GPU) |
| **GPU Slot 2** | **Track B** (`trust_histology.track_b_sim2real`) | `configs/track_b_sim2real_panoptic.yaml` | `PR-DegradNet v2` + `BioSim2Real-PanopticNet` | `Lizard` (`495k` nuclei) + `GlaS`/`CRAG`/`EBHI-Seg` + CTUMP `3,376` overlaps + Ghost-Crypt/RBC controls | `12,000` steps (`~10–14 h` on 80–96 GB GPU) |
| **GPU Slot 3** | **Track C** (`trust_histology.track_c_foundation`) | `configs/track_c_foundation_conformal.yaml` | `DryBridge-MRL` + `CALIFUSE-CRC` + `UncertaintyGatedABMIL` | CTUMP `35`-patient cohort + `3,376` overlaps + `346` WSI bags + `NCT-CRC`/`Chaoyang`/`GastritisMIL`/`HiESD` | `12,000` steps (`~8–12 h` on 80–96 GB GPU) |

---

## 2. Deterministic Data & Zero-Leakage Protocol

1. **Fixed Patient Split (`seed=2026`)**:
   - `train`: `35` patients (`3,376` intra-slide spanning overlap edges)
   - `val`: `5` bilateral patients (`428` overlap edges) — used strictly for hyperparameter selection and conformal threshold calibration `tau_hat`
   - `test`: `6` bilateral patients (`636` overlap edges) — strictly sealed until final tournament evaluation
2. **External Judge Isolation (`LAW-04`)**:
   - Frozen `Phikon-v2` is **forbidden** inside any training loss or distillation teacher across Tracks A, B, and C; it is reserved exclusively as an independent held-out perceptual manifold judge.
   - Track C trains strictly against open `Kaiko ViT-B/8` and `CTransPath (1.0 mpp)` teachers.
3. **Checkpoint Hygiene (`Zero-RCE`)**:
   - All checkpoints serialize plain tensor dictionaries (`*.safe.pth`) loadable strictly via `torch.load(..., weights_only=True)` and persist to external cloud storage outside Git.

---

## 3. Unified CLI Execution Commands

### Stage 0 — Mandatory Local/Cloud Pre-Flight Smoke Test (`<= 5s` per track)
```bash
python3 -m trust_histology.train_tournament --track a --smoke-test --out-dir /tmp/smoke_a --device cpu
python3 -m trust_histology.train_tournament --track b --smoke-test --out-dir /tmp/smoke_b --device cpu
python3 -m trust_histology.train_tournament --track c --smoke-test --out-dir /tmp/smoke_c --device cpu
```

### Stage 1 — Parallel Cloud GPU Launch
```bash
# GPU Slot 1 (Track A: Stochastic Bridge)
python3 -m trust_histology.train_tournament \
    --track a \
    --config configs/track_a_stochastic_bridge.yaml \
    --data-root /content/local_cohort \
    --overlap-manifest /content/manifests/ctup_overlap_manifest.json \
    --out-dir /content/runs/track_a_bridge \
    --seed 2026 \
    --device cuda

# GPU Slot 2 (Track B: Anti-Stego Sim2Real + Panoptic Morphometry)
python3 -m trust_histology.train_tournament \
    --track b \
    --config configs/track_b_sim2real_panoptic.yaml \
    --data-root /content/local_cohort \
    --overlap-manifest /content/manifests/ctup_overlap_manifest.json \
    --out-dir /content/runs/track_b_sim2real \
    --seed 2026 \
    --device cuda

# GPU Slot 3 (Track C: Stain-Free Foundation Alignment + Conformal Risk Control)
python3 -m trust_histology.train_tournament \
    --track c \
    --config configs/track_c_foundation_conformal.yaml \
    --data-root /content/local_cohort \
    --overlap-manifest /content/manifests/ctup_overlap_manifest.json \
    --out-dir /content/runs/track_c_foundation \
    --seed 2026 \
    --device cuda
```

---

## 4. Quantitative Convergence & Tournament Promotion Gates

Each track writes structured metrics to `<out-dir>/metrics.jsonl` and `<out-dir>/tournament_summary.json` and must clear all promotion gates on the held-out `val` split before unsealing the `6`-patient `test` cohort:

| Gate ID | Metric / Criterion | Target Threshold | Applies To |
| :---: | :--- | :---: | :---: |
| **G1** | Zero `NaN`/`Inf` gradients, FP32 Beer-Lambert OD stability, `weights_only=True` reload parity `< 1e-5` | `100% PASS` | A, B, C |
| **G2** | Same-cell overlap `Δ_overlap` reduction vs. frozen `Baseline 0` (`unpaired_virtual_he`) on `428` val edges | `>= 20%` reduction (`p_BH < 0.05`) | A, B, C |
| **G3** | Posterior / Evidential / OOD hallucination score Spearman `ρ` vs. empirical `Δ_overlap` & phantom rate | `ρ >= 0.65`, `AUROC >= 0.85` | A, B, C |
| **G4** | Anti-stego fragility drop (`PR-DegradNet v2` `ΔR²_stego`) & Ghost-Crypt phantom reduction | `ΔR² <= 0.030`, `>= 70%` fewer ghost FPs vs. Baseline 0 | B |
| **G5** | Patient-ID linear probe kill-switch (no patient memorization) & `Arm C > Arm B` (NCKH cascade) on GI triage | `Arm C - Arm B >= +3.0 pts` Macro-F1 / AUROC | C |
| **G6** | LOPO Patient-Cluster Conformal Selective Risk Control (`α = 0.05`) & `0.000` interior `Cividis` `ΔE_00` | `E[R_cluster(τ̂)] <= α`, `max_interior_diff == 0` | A, B, C |

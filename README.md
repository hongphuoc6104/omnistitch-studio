# Trust-Calibrated & Morphometry-Verified Computational Histology

**Branch**: `feat/lvtn-trust-calibrated-histology`  
**Scope**: Standalone Graduation Thesis (LVTN 2026) experimental training & verification codebase built cleanly off the frozen AMI 2027 / NCKH SV 2026 reference branch (`feat/unpaired-virtual-he-staining`, preserved untouched in `unpaired_virtual_he/` strictly as **`Baseline 0: Deterministic ResNet-9`**).

> **Core Scientific Problem**: Deterministic point-to-point virtual H&E generators (`I_unstained -> I_HE`) cannot distinguish **context-recoverable cellular/glandular structure** from **optical null-space hallucination** (e.g., acellular ischemic ghost crypts resurrected with phantom nuclei, or extravasated anucleate RBCs painted purple as lymphocytes).  
> **Unified Solution**: A 3-Track GPU Experimental Tournament uniting **(A) Overlap-Equivariant Stochastic Flow Bridges**, **(B) Physics-Calibrated Anti-Stego Sim2Real Closed-Loop Panoptic Morphometry**, and **(C) Stain-Free Cross-Modal Foundation Alignment + Patient-Cluster Conformal Hallucination Risk Control**.

---

## 1. Repository Architecture

```text
.
├── unpaired_virtual_he/                  # FROZEN Baseline 0 (NCKH SV 2026 ResNet-9, untouched)
├── trust_histology/                      # Standalone LVTN 2026 framework
│   ├── data/
│   │   ├── cohort_loader.py              # Patient-disjoint 35/5/6 loader, 1:1 Var(∇²I), Beer-Lambert OD & Δ_heme
│   │   └── overlap_graph.py              # Strict 3x3 homography (cv2.warpPerspective) & 4,440-edge overlap sampler
│   ├── eval/
│   │   └── hallucination_conformal.py    # Zero-GT Δ_overlap sensor, 4-way Sim2Real audit, LOPO Conformal CRC, Cividis contours
│   ├── track_a_bridge/                   # GPU Slot 1: OverlapStochasticBridgeNet + UOT-CFM v2 + Shortcut Sampler
│   ├── track_b_sim2real/                 # GPU Slot 2: PR-DegradNet v2 + BioSim2Real-PanopticNet + Ghost-Crypt Controls
│   ├── track_c_foundation/               # GPU Slot 3: DryBridge-MRL + CALIFUSE-CRC + Uncertainty-Gated WSI ABMIL
│   └── train_tournament.py               # Unified deterministic CLI dispatcher (--track {a,b,c})
├── configs/
│   ├── track_a_stochastic_bridge.yaml
│   ├── track_b_sim2real_panoptic.yaml
│   └── track_c_foundation_conformal.yaml
├── docs/
│   ├── THESIS_ARCHITECTURE_AND_PLAN.md
│   ├── THREE_GPU_TRAINING_PROTOCOL.md
│   └── SEPARATION_FROM_NCKH_BASELINE.md
└── tests/
    ├── test_trust_histology_core.py      # Shared data, 3x3 homography, OD, Δ_overlap, 4-way audit, LOPO CRC, Cividis
    ├── test_track_a_bridge.py            # Track A stochastic bridge & shortcut loss tests
    ├── test_track_b_sim2real.py          # Track B anti-stego Sim2Real & panoptic morphometry tests
    ├── test_track_c_foundation.py        # Track C 5-channel Haar stem, Matryoshka alignment & ABMIL tests
    └── test_*.py                         # Frozen Baseline 0 verification suite (20 tests preserved)
```

---

## 2. Engineering Invariants Enforced

1. **Strict `3x3` Homogeneous Geometric Contract**: All multi-view overlap transforms validate `(3, 3)` finite float64 homographies and execute strictly via `cv2.warpPerspective` (truncated `2x3` affine matrices are rejected).
2. **Native `1:1` Sensor Focus Sharpness**: Laplacian variance `Var(∇²I)` is computed exclusively on native sensor crops without downsampling or interpolation.
3. **Memory-Safe Gigapixel Streaming**: Zero monolithic full-WSI contiguous allocations; tiled windowed crop loading and `np.memmap` streaming support `346` multi-megapixel mosaics (`13.95 GP`).
4. **Beer-Lambert Stain Fidelity & Non-Occluding Overlays**: FP32/FP64 optical-density math calibrated to empirical MKTV8 H&E vectors, with `Cividis` iso-risk deferral contours guaranteeing `0.000` interior pixel `ΔE_00` drift.
5. **Strict Public-Repository Privacy & Weights Policy**: Binary checkpoints (`*.pth`, `*.pt`, `*.onnx`, `*.safetensors`), raw clinical data (`data/`, `uploads/`), credentials, and account identifiers are strictly excluded via `.gitignore` and verified by automated zero-leak auditing.

---

## 3. Quickstart & Verification Commands

```bash
# 1. Bytecode compile check across frozen Baseline 0, trust_histology, and tests
python3 -m compileall -q unpaired_virtual_he trust_histology tests

# 2. Full unit + E2E CPU test suite under strict RuntimeWarning-as-error
python3 -W error::RuntimeWarning -m unittest discover -s tests -p "test_*.py" -v

# 3. Run fast deterministic 2-step smoke tests via the unified tournament dispatcher
python3 -m trust_histology.train_tournament --track a --smoke-test --out-dir /tmp/smoke_a --device cpu
python3 -m trust_histology.train_tournament --track b --smoke-test --out-dir /tmp/smoke_b --device cpu
python3 -m trust_histology.train_tournament --track c --smoke-test --out-dir /tmp/smoke_c --device cpu

# 4. Launch full GPU training on a cloud GPU node (pass unpacked cohort + overlap manifest)
python3 -m trust_histology.train_tournament \
    --track a \
    --config configs/track_a_stochastic_bridge.yaml \
    --data-root /content/cohort_10x \
    --overlap-manifest /content/ctup_overlap_manifest.json \
    --out-dir /content/runs/track_a_v1 \
    --device cuda
```

---

## 4. Documentation Index

- **[Thesis Architecture & Master Plan](docs/THESIS_ARCHITECTURE_AND_PLAN.md)** — Unified mathematical formulation, 3-track design, 7-chapter graduation thesis outline, and non-circular evaluation matrix.
- **[3-GPU Parallel Training Protocol](docs/THREE_GPU_TRAINING_PROTOCOL.md)** — Slot-by-slot cloud GPU training specifications, public/internal dataset alignment, convergence gates, and tournament selection rubric.
- **[Separation from NCKH Baseline](docs/SEPARATION_FROM_NCKH_BASELINE.md)** — Formal audit against the 6 Ironclad Thesis Separation Criteria (`C1–C6`) proving 0% duplication of `unpaired_virtual_he/` and clean exclusion of legacy wrapper extensions.

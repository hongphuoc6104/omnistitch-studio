"""Unit & synthetic E2E tests for patient-balanced, dual-gated curriculum sampling.

Covers:
1. Patient dominance rebalancing (1/sqrt(N_p)) on 36:1 skewed cohorts and post-gate active masks.
2. Dual Spectral-Spatial Gate: pixel-level True-Nyquist [0.35, 0.50] rejection of hidden 0.70x
   (2688x1512 -> 3840x2160) upscaled frames even at >50% contamination (q75 breakdown immunity),
   plus native-sensor optical defocus rejection without border cannibalization.
3. Gastrointestinal histological compartment detection (goblet_gland, dense_inflam,
   muscularis_fibrous, mucosal_border, tissue_fold, generic_stroma, glass_diluted) & zero pixel mutation.
4. Cosine-annealed curriculum progression (clean dense foundation -> hard borders/vacuoles/folds)
   and Winsorized anti-noise OHEM tracking.
5. Streaming memmap profiling, .npz cache roundtrip, CurriculumBankDataset shared-memory step
   updates with DataLoader, SR 4X<->10X joint curriculum profiling, and LAW-01 sealed-test CLI guard.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.curriculum_sampler import (  # noqa: E402
    BankCurriculumProfile,
    CurriculumBankDataset,
    CurriculumSampler,
    CurriculumWeightConfig,
    HISTOLOGY_STRATA,
    IndexedDatasetWrapper,
    OnlineHardExampleTracker,
    STRATUM_TO_ID,
    analyze_crop_forensics,
    build_sr_curriculum_profile,
    compute_curriculum_weights,
    compute_dual_nyquist_focus_gate,
    compute_patient_balance_weights,
    compute_radial_fft_metrics_1to1,
    cosine_curriculum_phase,
    effective_patient_count,
    encode_patient_ids,
    main as curriculum_cli_main,
    profile_memmap_bank,
)


def _synth_he_archetype(archetype: str, size: int = 128, seed: int = 0) -> np.ndarray:
    """Synthesize a realistic 1:1 uint8 H&E crop for each GI histological archetype."""
    rng = np.random.default_rng(seed)
    glass = np.array([174.0, 178.0, 175.0], dtype=np.float32)
    img = glass + rng.normal(0.0, 2.2, size=(size, size, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]

    if archetype == "glass_diluted":
        # Tiny sliver of tissue (<5% area)
        tis = (yy < 16) & (xx < 16)
        img[tis] = np.array([195.0, 118.0, 165.0], dtype=np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    if archetype == "mucosal_border":
        tis = xx >= int(size * 0.68)  # ~32% tissue
    else:
        tis = np.ones((size, size), dtype=bool)
        tis[:4, :] = False
        tis[-4:, :] = False

    # Base pink Eosin stroma + crisp cellular texture
    base = np.array([200.0, 118.0, 172.0], dtype=np.float32)
    fine_tex = rng.normal(0.0, 10.0, size=(size, size, 1)).astype(np.float32)
    img[tis] = (base + fine_tex)[tis]

    if archetype == "generic_stroma" or archetype == "mucosal_border":
        # Moderate sparse purple nuclei
        n_nuc = 22 if archetype == "mucosal_border" else 42
        x_lo = int(size * 0.72) if archetype == "mucosal_border" else 10
        for _ in range(n_nuc):
            cy = int(rng.integers(10, size - 10))
            cx = int(rng.integers(x_lo, size - 10))
            m = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 9
            img[m & tis] = np.array([78.0, 56.0, 134.0], dtype=np.float32)

    elif archetype == "goblet_gland":
        # Distinct clear bright mucin vacuoles enclosed by purple epithelial nuclei
        centers = [(32, 32), (32, 92), (64, 64), (96, 36), (96, 92), (64, 28), (64, 98)]
        for cy, cx in centers:
            rim = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 13**2
            vac = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 8**2
            img[rim & tis] = np.array([76.0, 52.0, 138.0], dtype=np.float32)
            img[vac] = np.array([176.0, 179.0, 177.0], dtype=np.float32) + rng.normal(
                0.0, 1.5, size=(int(vac.sum()), 3)
            ).astype(np.float32)

    elif archetype == "dense_inflam":
        # Dense Hematoxylin-dominant lymphoid / plasma infiltrate (>45% purple nuclei)
        for cy in range(10, size - 10, 9):
            for cx in range(10, size - 10, 9):
                jy = cy + int(rng.integers(-2, 3))
                jx = cx + int(rng.integers(-2, 3))
                m = ((yy - jy) ** 2 + (xx - jx) ** 2) <= 16
                img[m & tis] = np.array([62.0, 48.0, 128.0], dtype=np.float32) + rng.normal(
                    0.0, 5.0, size=(int((m & tis).sum()), 3)
                ).astype(np.float32)

    elif archetype == "muscularis_fibrous":
        # Strongly oriented horizontal eosinophilic smooth-muscle fascicles
        stripe = np.sin(yy.astype(np.float32) * 0.65)[..., None] * 26.0
        img[tis] = (np.array([205.0, 112.0, 168.0], dtype=np.float32) + stripe + fine_tex * 0.25)[tis]

    elif archetype == "tissue_fold":
        # Opaque dark folded tissue band (R<35, G<15, B<45) covering >25% of tissue
        fold = (yy >= size // 3) & (yy <= (2 * size) // 3) & tis
        img[fold] = np.array([18.0, 6.0, 26.0], dtype=np.float32) + rng.normal(
            0.0, 3.0, size=(int(fold.sum()), 3)
        ).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def _synth_tho_crop(size: int = 128, *, border: bool = False, upscale_07x: bool = False, seed: int = 0) -> np.ndarray:
    """Synthesize a realistic 1:1 unstained dry-slide THÔ crop (optional 0.70x bicubic upscale)."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), [168.0, 171.0, 169.0], dtype=np.float32)
    img += rng.normal(0.0, 2.5, size=(size, size, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    tis = (xx >= int(size * 0.68)) if border else np.ones((size, size), dtype=bool)
    # Realistic 1/f-like multi-scale mucosal folds + dry Mie scatter grit
    macro = (np.sin(yy * 0.14) * np.cos(xx * 0.14) * 24.0)[..., None]
    grit = rng.normal(0.0, 14.0, size=(size, size, 1)).astype(np.float32)
    img[tis] = (np.array([112.0, 114.0, 111.0], dtype=np.float32) + macro + grit)[tis]
    out = np.clip(img, 0, 255).astype(np.uint8)
    if upscale_07x:
        small = max(16, int(round(size * 0.70)))
        down = cv2.resize(out, (small, small), interpolation=cv2.INTER_AREA)
        out = cv2.resize(down, (size, size), interpolation=cv2.INTER_CUBIC)
    return out


def _make_profile_from_arrays(
    *,
    mag: str = "4X",
    domain: str = "he",
    n: int,
    tissue_frac: np.ndarray,
    lap_var: np.ndarray,
    nyq: np.ndarray,
    nuc: np.ndarray,
    stratum_ids: np.ndarray,
    difficulty: np.ndarray,
    is_native: np.ndarray,
    patient_ids: np.ndarray,
) -> BankCurriculumProfile:
    return BankCurriculumProfile(
        n=n,
        mag=mag,
        domain=domain,
        split="train",
        tissue_frac=tissue_frac.astype(np.float32),
        lap_var_tissue=lap_var.astype(np.float32),
        nyquist_energy=nyq.astype(np.float32),
        nuclear_band_energy=nuc.astype(np.float32),
        angular_anisotropy=np.full(n, 2.0, dtype=np.float32),
        glass_i0_luma=np.full(n, 160.0, dtype=np.float32),
        h_dominant_frac=np.full(n, 0.22, dtype=np.float32),
        vacuole_lumen_frac=np.full(n, 0.03, dtype=np.float32),
        fold_sat_frac=np.zeros(n, dtype=np.float32),
        stratum_ids=stratum_ids.astype(np.int32),
        difficulty=difficulty.astype(np.float32),
        is_native=is_native.astype(np.uint8),
        patient_ids=patient_ids.astype(np.int32),
    )


class TestPatientBalanceAndDualGate(unittest.TestCase):
    def test_patient_balance_inverse_sqrt_raises_n_eff_on_36x_skew(self) -> None:
        # Mirror CTU_P 4X train skew: dominant patient has 36x more crops than rare patients
        counts = [36, 21, 12, 10, 8, 4, 3, 2, 1, 1, 1, 1]
        pids: list[int] = []
        for pat_idx, cnt in enumerate(counts):
            pids.extend([pat_idx] * cnt)
        pid_arr = np.asarray(pids, dtype=np.int32)

        w = compute_patient_balance_weights(pid_arr, patient_power=0.5, max_patient_boost=10.0)
        self.assertEqual(w.shape, pid_arr.shape)
        self.assertTrue(np.all(w > 0.0))

        # Per-crop weight ratio between 1-crop patient and 36-crop patient must be exact sqrt(36) == 6.0
        w_dom = float(w[pid_arr == 0][0])
        w_rare = float(w[pid_arr == 8][0])
        self.assertAlmostEqual(w_rare / w_dom, 6.0, places=5)

        # Effective patient diversity N_eff must increase substantially under 1/sqrt(N_p)
        pat_mass_weighted = [float(w[pid_arr == p].sum()) for p in range(len(counts))]
        n_eff_raw = effective_patient_count(counts)
        n_eff_bal = effective_patient_count(pat_mass_weighted)
        self.assertGreater(n_eff_bal, n_eff_raw * 1.6)

        # Post-gate active_mask re-balances over surviving crops only
        active = np.ones_like(pid_arr, dtype=bool)
        active[:32] = False  # dominant patient drops from 36 -> 4 active crops
        w_post = compute_patient_balance_weights(pid_arr, patient_power=0.5, active_mask=active)
        w_dom_post = float(w_post[(pid_arr == 0) & active][0])
        w_pat5_post = float(w_post[(pid_arr == 5) & active][0])  # also 4 active crops
        self.assertAlmostEqual(w_dom_post, w_pat5_post, places=5)

    def test_true_nyquist_gate_catches_hidden_07x_upscaling_even_above_50pct_contamination(self) -> None:
        # Real pixel test: sharp 128x128 native crop vs 0.70x INTER_CUBIC upscaled copy
        native_crop = _synth_he_archetype("goblet_gland", size=128, seed=11)
        small = int(round(128 * 0.70))
        upscaled_crop = cv2.resize(
            cv2.resize(native_crop, (small, small), interpolation=cv2.INTER_AREA),
            (128, 128),
            interpolation=cv2.INTER_CUBIC,
        )
        gray_nat = (0.299 * native_crop[..., 0] + 0.587 * native_crop[..., 1] + 0.114 * native_crop[..., 2]).astype(np.float32)
        gray_up = (0.299 * upscaled_crop[..., 0] + 0.587 * upscaled_crop[..., 1] + 0.114 * upscaled_crop[..., 2]).astype(np.float32)
        _, nyq_nat, _ = compute_radial_fft_metrics_1to1(gray_nat)
        _, nyq_up, _ = compute_radial_fft_metrics_1to1(gray_up)
        # 0.70x bicubic upscaling must collapse [0.35, 0.50] Nyquist energy by > 5x
        self.assertGreater(nyq_nat, nyq_up * 5.0)

        # Simulate CTU_P 4X train H&E: 55% hidden upscaled (is_native wrongly marked 1!) + 45% native
        # Patients 0..4 are 100% upscaled; patients 5..9 are 100% native -> even with
        # min_patient_keep_frac=0.50, upscaled-only patients must NEVER be resurrected!
        n = 100
        n_up = 55
        is_up = np.zeros(n, dtype=bool)
        is_up[:n_up] = True
        pats = np.concatenate([np.arange(n_up) % 5, 5 + (np.arange(n - n_up) % 5)])
        prof = _make_profile_from_arrays(
            mag="4X",
            domain="he",
            n=n,
            tissue_frac=np.full(n, 0.80),
            lap_var=np.where(is_up, 62.0, 185.0),  # upscaled still passes LapVar > 45!
            nyq=np.where(is_up, 0.00055, 0.00290),
            nuc=np.where(is_up, 0.020, 0.032),
            stratum_ids=np.full(n, STRATUM_TO_ID["goblet_gland"]),
            difficulty=np.full(n, 0.4),
            is_native=np.ones(n, dtype=np.uint8),  # NO metadata flag — pixel-only detection!
            patient_ids=pats,
        )
        cfg = CurriculumWeightConfig(enable_nyquist_gate=True, focus_drop_pct=10.0, min_patient_keep_frac=0.50)
        w_qual, stats = compute_dual_nyquist_focus_gate(prof, cfg)

        # 100% of hidden upscaled crops rejected, and native crops pass (q75 immune to 55% contamination!)
        self.assertEqual(float(w_qual[:n_up].sum()), 0.0)
        self.assertGreater(float((w_qual[n_up:] > 0.0).mean()), 0.85)
        self.assertAlmostEqual(stats["nyquist_pass_frac"], 0.45, places=2)

    def test_dual_gate_catches_10x_optical_defocus_without_cannibalizing_borders(self) -> None:
        # 80 dense crops (20 optically defocused: high sensor Nyquist noise, low LapVar & nuclear band)
        # + 20 sharp mucosal borders (tissue_frac=0.22, crisp LapVar_tissue=95)
        n = 100
        tf = np.concatenate([np.full(80, 0.82), np.full(20, 0.22)])
        lap = np.concatenate([np.full(20, 14.0), np.full(60, 88.0), np.full(20, 95.0)])
        nyq = np.full(n, 0.0022)  # native 3840 sensor read noise present on all crops
        nuc = np.concatenate([np.full(20, 0.004), np.full(60, 0.024), np.full(20, 0.022)])
        sids = np.concatenate([np.full(80, STRATUM_TO_ID["generic_stroma"]), np.full(20, STRATUM_TO_ID["mucosal_border"])])
        prof = _make_profile_from_arrays(
            mag="10X",
            domain="he",
            n=n,
            tissue_frac=tf,
            lap_var=lap,
            nyq=nyq,
            nuc=nuc,
            stratum_ids=sids,
            difficulty=np.full(n, 0.4),
            is_native=np.ones(n, dtype=np.uint8),
            patient_ids=np.arange(n) % 8,
        )
        cfg = CurriculumWeightConfig(enable_nyquist_gate=True, focus_drop_pct=20.0, min_patient_keep_frac=0.50)
        w_qual, stats = compute_dual_nyquist_focus_gate(prof, cfg)

        # Defocused dense crops are pruned while sharp borders survive at >= 75% (no border cannibalization!)
        self.assertLess(float((w_qual[:20] > 0.0).mean()), 0.25)
        self.assertGreater(float((w_qual[20:80] > 0.0).mean()), 0.90)
        self.assertGreaterEqual(stats["border_kept_frac"], 0.75)


class TestHistologyStratificationAndCurriculum(unittest.TestCase):
    def test_analyze_crop_forensics_classifies_gi_compartments_and_is_read_only(self) -> None:
        expected_cases = [
            "glass_diluted",
            "mucosal_border",
            "goblet_gland",
            "dense_inflam",
            "muscularis_fibrous",
            "tissue_fold",
            "generic_stroma",
        ]
        for idx, arch in enumerate(expected_cases):
            crop = _synth_he_archetype(arch, size=128, seed=40 + idx)
            before = crop.copy()
            f = analyze_crop_forensics(crop, mag="10X", domain="he")
            # Invariant #4: pixel array is strictly read-only, never color-modified
            np.testing.assert_array_equal(crop, before)
            self.assertEqual(f.stratum, arch, msg=f"Misclassified {arch} as {f.stratum} (forensics={f})")
            self.assertGreaterEqual(f.difficulty, 0.0)
            self.assertLessEqual(f.difficulty, 1.0)

        # Hard archetypes (mucosal_border, tissue_fold) must carry higher difficulty than generic_stroma
        f_gen = analyze_crop_forensics(_synth_he_archetype("generic_stroma", size=128, seed=1), mag="10X", domain="he")
        f_bor = analyze_crop_forensics(_synth_he_archetype("mucosal_border", size=128, seed=2), mag="10X", domain="he")
        f_fld = analyze_crop_forensics(_synth_he_archetype("tissue_fold", size=128, seed=3), mag="10X", domain="he")
        self.assertGreater(f_bor.difficulty, f_gen.difficulty)
        self.assertGreater(f_fld.difficulty, f_gen.difficulty)

    def test_annealed_curriculum_and_winsorized_ohem(self) -> None:
        # Build skewed bank: 60% generic_stroma (easy), 10% goblet, 10% border, 10% inflam, 5% muscle, 5% fold (hard)
        strata_list = (
            [STRATUM_TO_ID["generic_stroma"]] * 60
            + [STRATUM_TO_ID["goblet_gland"]] * 10
            + [STRATUM_TO_ID["mucosal_border"]] * 10
            + [STRATUM_TO_ID["dense_inflam"]] * 10
            + [STRATUM_TO_ID["muscularis_fibrous"]] * 5
            + [STRATUM_TO_ID["tissue_fold"]] * 5
        )
        n = len(strata_list)
        sids = np.asarray(strata_list, dtype=np.int32)
        diff = np.concatenate([
            np.full(60, 0.12),
            np.full(10, 0.45),
            np.full(10, 0.72),
            np.full(10, 0.68),
            np.full(5, 0.55),
            np.full(5, 0.88),
        ])
        tf = np.where(sids == STRATUM_TO_ID["mucosal_border"], 0.30, 0.85)
        prof = _make_profile_from_arrays(
            mag="10X",
            domain="he",
            n=n,
            tissue_frac=tf,
            lap_var=np.full(n, 90.0),
            nyq=np.full(n, 0.0025),
            nuc=np.full(n, 0.025),
            stratum_ids=sids,
            difficulty=diff,
            is_native=np.ones(n, dtype=np.uint8),
            patient_ids=np.arange(n) % 10,
        )
        cfg = CurriculumWeightConfig(focus_drop_pct=0.0, warmup_frac=0.15, ramp_frac=0.65)
        p_early, d_early = compute_curriculum_weights(prof, progress=0.0, cfg=cfg)
        p_mid, d_mid = compute_curriculum_weights(prof, progress=0.5, cfg=cfg)
        p_late, d_late = compute_curriculum_weights(prof, progress=1.0, cfg=cfg)

        self.assertAlmostEqual(float(p_early.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(p_late.sum()), 1.0, places=6)
        # Expected difficulty ramps monotonically with training progress
        self.assertLess(d_early["expected_difficulty"], d_mid["expected_difficulty"])
        self.assertLess(d_mid["expected_difficulty"], d_late["expected_difficulty"])
        # Generic stroma is compressed from 60% raw down toward target, and drops further late vs early
        self.assertLess(d_early["effective_strata_mix"]["generic_stroma"], 0.35)
        self.assertLess(d_late["effective_strata_mix"]["generic_stroma"], d_early["effective_strata_mix"]["generic_stroma"])
        # Hard strata (mucosal_border + tissue_fold) ramp up late vs early
        hard_early = d_early["effective_strata_mix"]["mucosal_border"] + d_early["effective_strata_mix"]["tissue_fold"]
        hard_late = d_late["effective_strata_mix"]["mucosal_border"] + d_late["effective_strata_mix"]["tissue_fold"]
        self.assertGreater(hard_late, hard_early * 1.4)

        # Cosine phase sanity
        self.assertEqual(cosine_curriculum_phase(0.10, warmup_frac=0.15), 0.0)
        self.assertEqual(cosine_curriculum_phase(0.90, warmup_frac=0.15, ramp_frac=0.65), 1.0)

        # Winsorized OHEM: boosts genuinely hard crops while clamping a corrupted 1e6 loss spike
        tracker = OnlineHardExampleTracker(n, ema_decay=0.5, max_boost=2.5)
        losses = [1.0] * 80 + [2.2] * 19 + [1e6]  # index 99 is a corrupted outlier
        tracker.update(list(range(n)), losses)
        ow = tracker.weights()
        self.assertGreater(float(ow[85]), float(ow[10]) * 1.5)
        self.assertLessEqual(float(ow[99]), 2.5 + 1e-6)
        self.assertTrue(np.all(np.isfinite(ow)))

        # State dict roundtrip
        t2 = OnlineHardExampleTracker(n, ema_decay=0.5, max_boost=2.5)
        t2.load_state_dict(tracker.state_dict())
        np.testing.assert_allclose(t2.weights(), ow)


class TestEndToEndBankAndSRCurriculum(unittest.TestCase):
    def test_streaming_memmap_profile_cache_dataset_and_sr_pair_curriculum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            n = 24
            sz = 128

            # Build synthetic unpaired bank with skewed patients & mixed archetypes
            tho_arr = np.stack([_synth_tho_crop(sz, border=(i % 5 == 0), seed=100 + i) for i in range(n)], axis=0)
            archs = ["generic_stroma", "goblet_gland", "mucosal_border", "dense_inflam", "muscularis_fibrous", "tissue_fold"]
            he_arr = np.stack([_synth_he_archetype(archs[i % len(archs)], size=sz, seed=200 + i) for i in range(n)], axis=0)
            # Skewed patients: p0 has 16 crops, p1 has 4, p2 has 2, p3 has 2
            pat_hashes = np.asarray(["p0"] * 16 + ["p1"] * 4 + ["p2"] * 2 + ["p3"] * 2)

            np.save(str(root / "train_tho.npy"), tho_arr)
            np.save(str(root / "train_he.npy"), he_arr)
            np.save(str(root / "train_he_is_native.npy"), np.ones((n,), dtype=np.uint8))
            np.save(str(root / "train_tho_patient_hashes.npy"), pat_hashes)
            np.save(str(root / "train_he_patient_hashes.npy"), pat_hashes)

            # Profile + cache save/reload roundtrip
            cache_p = root / "cache_he.npz"
            prof = profile_memmap_bank(root / "train_he.npy", mag="10X", domain="he", split="train", chunk_size=8, cache_path=cache_p)
            self.assertTrue(cache_p.is_file())
            prof2 = BankCurriculumProfile.load(cache_p)
            self.assertEqual(prof2.n, n)
            self.assertEqual(len(set(prof2.patient_ids.tolist())), 4)
            np.testing.assert_allclose(prof2.lap_var_tissue, prof.lap_var_tissue)

            # Drop-in CurriculumBankDataset + DataLoader compatibility + step annealing
            ds = CurriculumBankDataset(
                str(root),
                split="train",
                crop=96,
                length=16,
                mag="10X",
                return_indices=True,
                cache_dir=root / "cache",
            )
            diag_a0, diag_b0 = ds.set_step(0, 100)
            diag_a1, diag_b1 = ds.set_step(100, 100)
            self.assertGreater(diag_b1["expected_difficulty"], diag_b0["expected_difficulty"])
            self.assertGreater(diag_b0["patient_n_eff_weighted"], prof.summary()["patient_n_eff_raw"])
            self.assertGreaterEqual(diag_a0["n"], n)
            self.assertGreaterEqual(diag_a1["n"], n)

            loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
            batch = next(iter(loader))
            self.assertEqual(tuple(batch["A"].shape), (4, 3, 96, 96))
            self.assertEqual(tuple(batch["B"].shape), (4, 3, 96, 96))
            self.assertGreaterEqual(float(batch["A"].min()), -1.001)
            self.assertLessEqual(float(batch["A"].max()), 1.001)
            ds.update_losses(idx_a=batch["idx_a"].tolist(), loss_a=[1.0, 1.5, 2.0, 0.8])

            # SR 4X<->10X joint bank test: first 6 pairs have 0.70x upscaled 4X_THO inputs
            sr_dir = root / "sr"
            sr_dir.mkdir()
            x4 = np.stack([_synth_tho_crop(96, upscale_07x=(i < 6), seed=300 + i) for i in range(n)], axis=0)
            np.save(str(sr_dir / "train_sr_x4x.npy"), x4)
            np.save(str(sr_dir / "train_sr_y10x_he.npy"), he_arr)
            (sr_dir / "train_sr_meta.json").write_text(
                json.dumps({"pairs": [{"patient_hash": "pa", "crops": 16}, {"patient_hash": "pb", "crops": 4}, {"patient_hash": "pc", "crops": 4}]}),
                encoding="utf-8",
            )
            sr_prof = build_sr_curriculum_profile(sr_dir, split="train", chunk_size=8)
            self.assertEqual(sr_prof.mag, "SR_4X_10X")
            self.assertEqual(len(set(sr_prof.patient_ids.tolist())), 3)
            # Upscaled 4X_THO pairs (i < 6) must have strictly lower joint Nyquist than native 4X_THO (i >= 6)
            self.assertLess(float(sr_prof.nyquist_energy[:6].mean()), float(sr_prof.nyquist_energy[6:].mean()) * 0.4)

            sampler = CurriculumSampler(sr_prof, num_samples=12, seed=2026)
            sampler.set_step(80, 100)
            drawn = list(iter(sampler))
            self.assertEqual(len(drawn), 12)
            # Zero upscaled 4X_THO pairs (0..5) should be sampled when upscaled_weight=0.0
            self.assertTrue(all(i >= 6 for i in drawn))

            # IndexedDatasetWrapper sanity
            wrapped = IndexedDatasetWrapper([{"v": k} for k in range(5)])
            self.assertEqual(len(wrapped), 5)
            self.assertEqual(wrapped[3]["index"], 3)

            # CLI LAW-01 guard refuses sealed test split without --allow-sealed-test
            with self.assertRaises(SystemExit):
                curriculum_cli_main(["--bank-dir", str(root), "--mag", "10X", "--split", "test"])

            # CLI runs cleanly on train split
            rep = curriculum_cli_main(["--bank-dir", str(root), "--mag", "10X", "--split", "train", "--domain", "he"])
            self.assertEqual(rep["profile"]["n"], n)
            self.assertEqual(len(HISTOLOGY_STRATA), 7)
            self.assertEqual(encode_patient_ids(["x", "y", "x"], 3).tolist(), [0, 1, 0])

    def test_dual_stream_frequency_decoupling_and_trap_fd_04_fix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            n = 24
            sz = 128
            # First 12 crops: 2 patients (p_up0, p_up1) 100% 0.70x upscaled (is_native=0)
            # Last 12 crops: 2 patients (p_nat0, p_nat1) 100% native 3840 (is_native=1)
            tho_arr = np.stack([_synth_tho_crop(sz, seed=500 + i) for i in range(n)], axis=0)
            he_list = []
            for i in range(n):
                c = _synth_he_archetype("goblet_gland" if i % 2 == 0 else "generic_stroma", size=sz, seed=600 + i)
                if i < 12:
                    sm = int(round(sz * 0.70))
                    c = cv2.resize(
                        cv2.resize(c, (sm, sm), interpolation=cv2.INTER_AREA),
                        (sz, sz),
                        interpolation=cv2.INTER_CUBIC,
                    )
                he_list.append(c)
            he_arr = np.stack(he_list, axis=0)
            is_nat = np.array([0] * 12 + [1] * 12, dtype=np.uint8)
            pat_hashes = np.array(["p_up0"] * 8 + ["p_up1"] * 4 + ["p_nat0"] * 8 + ["p_nat1"] * 4)

            np.save(str(root / "train_tho.npy"), tho_arr)
            np.save(str(root / "train_he.npy"), he_arr)
            np.save(str(root / "train_he_is_native.npy"), is_nat)
            np.save(str(root / "train_tho_patient_hashes.npy"), pat_hashes)
            np.save(str(root / "train_he_patient_hashes.npy"), pat_hashes)

            # 1) TRAP-FD-04 fix: he_native_only=False (default) must NOT silently drop upscaled patients!
            ds_full = CurriculumBankDataset(str(root), split="train", crop=96, length=32, mag="4X", he_native_only=False)
            probs_full = np.diff(np.concatenate(([0.0], ds_full._shared_cdf_b.numpy())))
            self.assertGreater(float(probs_full[:12].sum()), 0.25)
            self.assertGreater(float(probs_full[12:].sum()), 0.25)
            self.assertEqual(ds_full.cfg_b.enable_nyquist_gate, False)
            self.assertAlmostEqual(ds_full.cfg_b.upscaled_weight, 1.0, places=6)

            # Strictly native-only still drops 100% of upscaled crops
            ds_nat = CurriculumBankDataset(str(root), split="train", crop=96, length=32, mag="4X", he_native_only=True)
            probs_nat = np.diff(np.concatenate(([0.0], ds_nat._shared_cdf_b.numpy())))
            self.assertEqual(float(probs_nat[:12].sum()), 0.0)
            self.assertAlmostEqual(float(probs_nat[12:].sum()), 1.0, places=6)

            # 2) TRAP-FD-01 fix: Dual-Stream {"A", "B", "B_hf"} reads 1 memmap via 2 independent CDFs
            ds_dual = CurriculumBankDataset(
                str(root),
                split="train",
                crop=96,
                length=64,
                mag="4X",
                dual_he_hf_stream=True,
                return_indices=True,
            )
            ds_dual.set_step(50, 100)
            self.assertIn("effective_strata_mix", ds_dual.last_diag_b_hf)
            loader = DataLoader(ds_dual, batch_size=8, shuffle=False, num_workers=0)
            seen_b_up, seen_b_nat, seen_hf_up, seen_hf_nat = 0, 0, 0, 0
            for batch in loader:
                self.assertEqual(tuple(batch["A"].shape), (8, 3, 96, 96))
                self.assertEqual(tuple(batch["B"].shape), (8, 3, 96, 96))
                self.assertEqual(tuple(batch["B_hf"].shape), (8, 3, 96, 96))
                for ib in batch["idx_b"].tolist():
                    if ib < 12:
                        seen_b_up += 1
                    else:
                        seen_b_nat += 1
                for ihf in batch["idx_b_hf"].tolist():
                    if ihf < 12:
                        seen_hf_up += 1
                    else:
                        seen_hf_nat += 1
                ds_dual.update_losses(idx_b_hf=batch["idx_b_hf"].tolist(), loss_b_hf=[1.0] * 8)

            # Full-cohort "B" covers both upscaled & native patients; HF "B_hf" is 100% native!
            self.assertGreater(seen_b_up, 0)
            self.assertGreater(seen_b_nat, 0)
            self.assertEqual(seen_hf_up, 0)
            self.assertEqual(seen_hf_nat, 64)


if __name__ == "__main__":
    unittest.main()

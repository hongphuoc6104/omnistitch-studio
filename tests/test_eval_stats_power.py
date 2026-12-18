"""Tests for KID bootstrap, paired Wilcoxon/BH-FDR, Cliff's delta, Kish DEFF, and MDE power."""

from __future__ import annotations

import unittest

import numpy as np

from unpaired_virtual_he.eval import (
    benjamini_hochberg_fdr,
    cliffs_delta,
    compute_kid_bootstrap,
    compute_kish_deff,
    compute_patient_power_table,
    gland_sobel_p90,
    glass_luma_and_chroma_error,
    phikon_manifold_distances,
    polynomial_mmd_kid,
    split_spatial_blocks,
    tissue_laplacian_var,
    wilcoxon_paired_test,
)


class TestEvalStatsPower(unittest.TestCase):
    def test_01_kid_bootstrap_separates_identical_vs_shifted_distributions(self) -> None:
        rng = np.random.default_rng(2026)
        real = rng.normal(0.0, 1.0, size=(40, 32))
        close = rng.normal(0.0, 1.0, size=(40, 32))
        far = rng.normal(1.5, 1.0, size=(40, 32))

        k_close = polynomial_mmd_kid(close, real)
        k_far = polynomial_mmd_kid(far, real)
        self.assertGreater(k_far, k_close + 0.5)

        boot = compute_kid_bootstrap(far, real, n_boot=100, seed=2026)
        self.assertLessEqual(boot["ci95_lo"], boot["kid"])
        self.assertGreaterEqual(boot["ci95_hi"], boot["kid"])

        dists = phikon_manifold_distances(close, far, real, k_nn=5)
        self.assertGreater(float(dists["cosine_dist_to_real_centroid"][1].mean()), float(dists["cosine_dist_to_real_centroid"][0].mean()))

    def test_02_wilcoxon_bh_fdr_and_cliffs_delta(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.normal(10.0, 1.0, size=64)
        b = a + 1.8 + rng.normal(0.0, 0.2, size=64)
        res = wilcoxon_paired_test(a, b, higher_is_better=True, n_boot=500, seed=2026)
        self.assertTrue(res["direction_improved"])
        self.assertLess(res["p_value"], 1e-6)
        self.assertGreater(res["cliffs_delta"], 0.5)
        self.assertEqual(res["cliffs_magnitude"], "large")

        delta_zero, mag_zero = cliffs_delta(a, a)
        self.assertEqual(delta_zero, 0.0)
        self.assertEqual(mag_zero, "negligible")

        qs = benjamini_hochberg_fdr([0.001, 0.02, 0.5, 0.04])
        self.assertEqual(len(qs), 4)
        self.assertLessEqual(qs[0], qs[1])
        self.assertLessEqual(qs[1], qs[3])
        self.assertLessEqual(qs[3], qs[2])

    def test_03_kish_deff_and_patient_power_table(self) -> None:
        # Strongly clustered differences yield ICC > 0.7 and DEFF >> 1
        vals = np.concatenate([np.full(16, float(c) * 10.0) + np.linspace(-0.2, 0.2, 16) for c in range(6)])
        clusters = [f"fov_{c}" for c in range(6) for _ in range(16)]
        kish = compute_kish_deff(vals, clusters)
        self.assertEqual(kish["k_clusters"], 6)
        self.assertEqual(kish["n_total"], 96)
        self.assertGreater(kish["icc"], 0.90)
        self.assertGreater(kish["deff"], 10.0)
        self.assertLess(kish["n_eff"], 10.0)

        rows = compute_patient_power_table((5, 6, 11, 30, 46, 60))
        self.assertEqual([r["n_patients"] for r in rows], [5, 6, 11, 30, 46, 60])
        # MDE strictly decreases as patient count grows
        mdes = [r["mde_80_a005"] for r in rows]
        self.assertTrue(all(mdes[i] > mdes[i + 1] for i in range(len(mdes) - 1)))

    def test_04_native_photometry_helpers(self) -> None:
        img = np.full((192, 192, 3), 235, dtype=np.uint8)
        rng = np.random.default_rng(1)
        img[48:144, 48:144] = rng.integers(80, 170, size=(96, 96, 3), dtype=np.uint8)
        blocks = split_spatial_blocks(img, block=96)
        self.assertEqual(len(blocks), 4)
        self.assertGreater(tissue_laplacian_var(img), 10.0)
        self.assertGreater(gland_sobel_p90(img), 0.0)
        err = glass_luma_and_chroma_error(img, img, (img[:, :, 0] > 230))
        self.assertEqual(err["glass_luma_err"], 0.0)
        self.assertEqual(err["glass_chroma_err"], 0.0)


if __name__ == "__main__":
    unittest.main()

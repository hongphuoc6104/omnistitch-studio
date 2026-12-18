"""Tests for background transmittance estimation, Eq. (1) ceiling, and cosine tiled inference."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from unpaired_virtual_he.inference import (
    compute_adaptive_tissue_glass_masks,
    compute_native_frame_metrics,
    compute_stray_light_od_ceiling,
    compute_tile_starts,
    estimate_background_transmittance,
    infer_tiled_raw,
    make_1d_cosine_weights,
)
from unpaired_virtual_he.models import ResnetGenerator

torch.set_num_threads(4)


class TestTiledInference(unittest.TestCase):
    def test_01_background_envelope_and_stray_light_ceiling_eq1(self) -> None:
        img = np.full((128, 128, 3), 220, dtype=np.uint8)
        rng = np.random.default_rng(2026)
        img[36:92, 36:92] = rng.integers(90, 145, size=(56, 56, 3), dtype=np.uint8)

        bg = estimate_background_transmittance(img, downsample=8)
        self.assertEqual(bg.shape, (128, 128))
        self.assertGreater(float(bg.mean()), 0.70)

        t01 = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        m_glass, m_tis = compute_adaptive_tissue_glass_masks(t01)
        self.assertEqual(tuple(m_glass.shape), (1, 128, 128))
        self.assertGreater(float(m_glass[:, :16, :16].mean().item()), 0.85)
        self.assertGreater(float(m_tis[:, 48:80, 48:80].mean().item()), 0.85)

        od_obs = compute_stray_light_od_ceiling(np.array([0.0, 1.0, 2.5, 5.0]), gamma_sl=0.005)
        self.assertAlmostEqual(float(od_obs[0]), 0.0, places=5)
        self.assertLess(float(od_obs[-1]), 2.31)

    def test_02_cosine_partition_of_unity_sums_to_one(self) -> None:
        length, tile, overlap = 200, 96, 32
        starts = compute_tile_starts(length, tile, overlap)
        acc = np.zeros(length, dtype=np.float32)
        for i, s in enumerate(starts):
            e = min(length, s + tile)
            prev_e = starts[i - 1] + tile if i > 0 else None
            next_s = starts[i + 1] if (i + 1) < len(starts) else None
            w = make_1d_cosine_weights(e - s, prev_e, next_s, s, mode="cosine")
            acc[s:e] += w
        self.assertTrue(np.allclose(acc, 1.0, atol=1e-5))

    def test_03_tiled_inference_non_multiple_of_4_and_memmap_parity(self) -> None:
        torch.manual_seed(11)
        gen = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
        rng = np.random.default_rng(123)
        img = rng.integers(60, 225, size=(103, 117, 3), dtype=np.uint8)

        out_ram = infer_tiled_raw(gen, img, tile=64, overlap=16, device="cpu", max_ram_pixels=1_000_000)
        out_mmap = infer_tiled_raw(gen, img, tile=64, overlap=16, device="cpu", max_ram_pixels=100)
        self.assertEqual(out_ram.shape, img.shape)
        self.assertEqual(out_ram.dtype, np.uint8)
        self.assertTrue(np.array_equal(out_ram, out_mmap))

        metrics = compute_native_frame_metrics(img, out_ram)
        self.assertEqual(metrics["height_px"], 103)
        self.assertEqual(metrics["width_px"], 117)
        self.assertGreaterEqual(metrics["native_tissue_lapvar_he"], 0.0)


if __name__ == "__main__":
    unittest.main()

"""Unit and synthetic E2E tests for `omnistitch-studio/tools/baselines/`.

Enforces AGENTS.md verification invariants:
1. Every test method has active, non-trivial assertions (AST-verified).
2. Zero external downloads, zero heavy CPU load, zero access to `test` split.
3. Verifies Beer-Lambert stain fidelity (`C_H, C_E >= 0`, clean slide glass `0.965`),
   tile-invariant `PixelLayerNorm2d`, `DSDResNetGenerator` Python-3.13 compatibility,
   short unpaired baseline training (`CycleGAN`, `CUT`, `StegoBL`, `OT-CFM-BL`),
   1:1 native-pixel panel rendering, and saved HistoSynth v9 panel forensics.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from tools.baselines.panel_and_eval import (
    evaluate_saved_histosynth_panels,
    render_baseline_comparison_grid,
)
from tools.baselines.public_adapters import DSDKDAdapter, DSDResNetGenerator
from tools.baselines.short_trainers import (
    BeerLambertSynthesisHead,
    PixelLayerNorm2d,
    ShortTrainConfig,
    StegoBeerLambertBaseline,
    train_short_unpaired_baseline,
)


class _SyntheticUnpairedTrainDataset(Dataset):
    """Lightweight synthetic train-split dataset for fast unit verification."""

    def __init__(self, split: str = "train", length: int = 4, patch_size: int = 64) -> None:
        self.split = split
        self.length = length
        self.patch_size = patch_size

    def set_epoch(self, epoch: int) -> None:
        self.last_epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(100 + idx)
        h = w = self.patch_size
        # Unstained tissue ring on bright glass (0.96)
        yy, xx = np.ogrid[:h, :w]
        ring = (((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= (h // 3) ** 2).astype(np.float32)
        tho_01 = np.full((h, w, 3), 0.96, dtype=np.float32)
        tho_01 -= ring[..., None] * (0.18 + 0.04 * rng.random((h, w, 3), dtype=np.float32))
        tho_01 = np.clip(tho_01, 0.0, 1.0)

        # Synthetic H&E tissue with purple hematoxylin spots & pink eosin stroma on white glass
        he_01 = np.full((h, w, 3), 0.965, dtype=np.float32)
        he_01[ring > 0.5] = np.array([0.86, 0.54, 0.76], dtype=np.float32)
        nuclei = (((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= (h // 7) ** 2)
        he_01[nuclei] = np.array([0.34, 0.22, 0.58], dtype=np.float32)

        m_tissue = torch.from_numpy(ring[None, ...]).float()
        m_glass = 1.0 - m_tissue
        return {
            "unstained": torch.from_numpy(tho_01.transpose(2, 0, 1)).float() * 2.0 - 1.0,
            "he": torch.from_numpy(he_01.transpose(2, 0, 1)).float() * 2.0 - 1.0,
            "m_tissue": m_tissue,
            "m_glass": m_glass,
            "mag": "10X",
        }


class TestBaselinesSuite(unittest.TestCase):
    def test_pixel_layernorm_is_strictly_local_across_tiles(self) -> None:
        norm = PixelLayerNorm2d(16)
        x = torch.randn(1, 16, 64, 64)
        # Modify right half strongly (simulating bright glass vs dense tissue)
        x_mod = x.clone()
        x_mod[:, :, :, 32:] = x_mod[:, :, :, 32:] * 5.0 + 10.0

        y_orig = norm(x)
        y_mod = norm(x_mod)
        # Left half output must be 100% invariant to right half glass/tissue statistics (#39, #87)
        max_diff = float((y_orig[:, :, :, :32] - y_mod[:, :, :, :32]).abs().max().item())
        self.assertLessEqual(max_diff, 1e-6)

    def test_beer_lambert_head_preserves_clean_glass_and_positive_conc(self) -> None:
        head = BeerLambertSynthesisHead(in_channels=16)
        feat = torch.randn(2, 16, 32, 32)
        m_tissue = torch.zeros(2, 1, 32, 32)
        m_tissue[:, :, 8:24, 8:24] = 1.0

        rgb_m11, conc = head(feat, m_tissue=m_tissue)
        rgb_01 = (rgb_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        self.assertEqual(tuple(conc.shape), (2, 2, 32, 32))
        self.assertGreaterEqual(float(conc.min().item()), 0.0)
        # Empty glass border must lock exactly to slide white 0.965
        glass_rgb = rgb_01[:, :, :4, :4]
        self.assertAlmostEqual(float(glass_rgb.mean().item()), 0.965, places=3)
        # Interior tissue MUST NOT be spatially constant at step 0 (prevents Trap B flat silhouette collapse)
        tissue_rgb = rgb_01[:, :, 10:22, 10:22]
        self.assertGreater(float(tissue_rgb.std().item()), 1e-4)

    def test_dsd_adapter_roundtrip_state_dict_and_polarities(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "mock_dsd_u.pth"
            gen = DSDResNetGenerator(input_nc=4, output_nc=3, n_residual_blocks=2, ndf=16)
            torch.save(gen.state_dict(), ckpt_path)

            adapter_df = DSDKDAdapter(ckpt_path=ckpt_path, polarity="darkfield_matched", device="cpu")
            adapter_raw = DSDKDAdapter(ckpt_path=ckpt_path, polarity="raw_brightfield", device="cpu")
            x = torch.rand(1, 3, 64, 64) * 2.0 - 1.0
            y_df = adapter_df(x)
            y_raw = adapter_raw(x)
            self.assertEqual(tuple(y_df.shape), (1, 3, 64, 64))
            self.assertEqual(tuple(y_raw.shape), (1, 3, 64, 64))
            self.assertTrue(bool(torch.isfinite(y_df).all().item()))
            self.assertGreater(float((y_df - y_raw).abs().mean().item()), 1e-5)

    def test_short_trainers_reject_non_train_split_and_converge_finitely(self) -> None:
        # Must strictly reject val or test split
        bad_loader = DataLoader(_SyntheticUnpairedTrainDataset(split="test"), batch_size=2)
        with self.assertRaises(ValueError):
            train_short_unpaired_baseline(
                bad_loader,
                ShortTrainConfig(family="cut_short", max_steps=1, device="cpu"),
            )

        train_loader = DataLoader(_SyntheticUnpairedTrainDataset(split="train", patch_size=64), batch_size=2)
        for fam in ("cyclegan_short", "cut_short", "stegogan_bl_short", "ot_cfm_bl_short", "destain_synthpair_bl_short"):
            model, summary = train_short_unpaired_baseline(
                train_loader,
                ShortTrainConfig(family=fam, max_steps=2, max_wall_seconds=30.0, ngf=16, n_blocks=2, device="cpu"),
            )
            self.assertEqual(summary["completed_steps"], 2)
            x_test = torch.rand(1, 3, 64, 64) * 2.0 - 1.0
            with torch.no_grad():
                out = model(x_test)
            self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
            self.assertTrue(bool(torch.isfinite(out).all().item()))

    def test_render_1to1_panel_and_histosynth_panel_forensics(self) -> None:
        workspace_scratch = (
            Path(__file__).resolve().parents[2]
            / "docs_nckh"
            / "research"
            / "baseline-lab"
            / "scratch"
            / "_unit_test_panel"
        )
        workspace_scratch.mkdir(parents=True, exist_ok=True)
        panel_out = workspace_scratch / "grid_test.png"
        fake_ex = [
            {
                "mag": "10X",
                "patient_hash": "530f967e2a24",
                "unstained_u8": np.full((128, 128, 3), 235, dtype=np.uint8),
                "pred_u8": np.full((128, 128, 3), 180, dtype=np.uint8),
                "ref_u8": np.full((128, 128, 3), 170, dtype=np.uint8),
            }
        ]
        saved = render_baseline_comparison_grid({"m1": fake_ex, "m2": fake_ex}, panel_out, crop_display_size=96)
        self.assertTrue(saved.is_file())
        with Image.open(saved) as im:
            self.assertGreater(im.width, 96 * 4)
        saved.unlink()
        workspace_scratch.rmdir()

        v9_dir = Path(__file__).resolve().parents[1] / "data" / "histosynth_v90_fullfov"
        if v9_dir.is_dir():
            forensics = evaluate_saved_histosynth_panels(v9_dir, device="cpu")
            self.assertTrue(forensics["found"])
            self.assertIn("histosynth_panel_epoch_004", forensics["epochs"])


if __name__ == "__main__":
    unittest.main()

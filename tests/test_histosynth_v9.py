"""Unit and E2E tests for the clean-slate CTU-HistoSynth v9.0 pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from tools.histosynth_v9.data_pipeline import (
    UnpairedTissuePatchDataset,
    compute_clean_tissue_and_glass_masks,
    extract_coarse_structural_envelope,
    normalize_gt_and_extract_chromatic_mask,
)
from tools.histosynth_v9.infer_fullfov import (
    compute_histosynth_kpis,
    infer_fullfov_tiled,
)
from tools.histosynth_v9.losses import (
    ShiftInvariantPathologyTeacher,
    compute_coarse_structural_nce_loss,
    compute_joint_stain_spatial_swd_loss,
    compute_macro_envelope_and_glass_loss,
    compute_multiscale_gan_d_loss,
    compute_multiscale_gan_g_and_fm_loss,
    compute_pathology_gram_ot_loss,
    compute_r1_gradient_penalty,
    deconvolve_he_concentrations,
)
from tools.histosynth_v9.models import (
    HistoSynthGenerator,
    MultiScaleSpectralPatchDiscriminator,
)
from tools.histosynth_v9.trainer import main as trainer_main


STUDIO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_tho_np(h: int, w: int, island_only: bool = False) -> np.ndarray:
    """Create a synthetic brightfield THÔ RGB array in [0, 1] with cellular texture."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    # Meso-scale glandular crypt pattern + fine cellular variation
    base = 0.54 + 0.16 * np.sin(2.0 * np.pi * 4.0 * yy) * np.cos(2.0 * np.pi * 4.0 * xx)
    fine = 0.07 * np.sin(2.0 * np.pi * 18.0 * yy + 0.5) * np.sin(2.0 * np.pi * 18.0 * xx)
    lum = np.clip(base + fine, 0.15, 0.88)
    rgb = np.stack([lum * 0.96, lum * 0.99, lum * 0.94], axis=-1)

    if island_only:
        glass = np.full((h, w, 3), 0.96, dtype=np.float32)
        y0, y1 = h // 4, (3 * h) // 4
        x0, x1 = w // 4, (3 * w) // 4
        glass[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
        return glass
    return rgb


def _make_synthetic_he_np(h: int, w: int, island_only: bool = False) -> np.ndarray:
    """Create a synthetic chromatic H&E RGB array in [0, 1] with nuclei, stroma, lumens."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    # Pink Eosin stroma baseline
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = 0.86
    rgb[..., 1] = 0.50 + 0.08 * np.sin(2.0 * np.pi * 3.0 * yy)
    rgb[..., 2] = 0.72 + 0.06 * np.cos(2.0 * np.pi * 3.0 * xx)

    # Violet Hematoxylin nuclei dots
    nuc = (np.sin(2.0 * np.pi * 10.0 * yy) * np.sin(2.0 * np.pi * 10.0 * xx)) > 0.55
    rgb[nuc, 0] = 0.28
    rgb[nuc, 1] = 0.16
    rgb[nuc, 2] = 0.56

    # Open white crypt lumens
    lum_spot = ((yy - 0.5) ** 2 + (xx - 0.5) ** 2) < 0.015
    rgb[lum_spot] = np.array([0.96, 0.96, 0.97], dtype=np.float32)

    if island_only:
        glass = np.full((h, w, 3), 0.96, dtype=np.float32)
        y0, y1 = h // 4, (3 * h) // 4
        x0, x1 = w // 4, (3 * w) // 4
        glass[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
        return glass
    return np.clip(rgb, 0.0, 1.0)


def _save_rgb_png(path: Path, rgb_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


class TestHistoSynthV9(unittest.TestCase):
    """Comprehensive verification for CTU-HistoSynth v9.0 clean-slate architecture."""

    def test_legacy_dgr_unsb_purged(self) -> None:
        self.assertFalse(
            (STUDIO_ROOT / "tools" / "dgr_training_colab").exists(),
            "Legacy tools/dgr_training_colab directory must be completely purged.",
        )
        self.assertFalse(
            (STUDIO_ROOT / "tests" / "test_dgr_v4.py").exists(),
            "Legacy tests/test_dgr_v4.py must be purged.",
        )
        for obsolete_dir in (
            "training_milestones_4x_native",
            "training_milestones_v70_native",
            "training_milestones_unsb_v80",
            "training_milestones_unsb_v80_fullfov",
        ):
            self.assertFalse(
                (STUDIO_ROOT / "data" / obsolete_dir).exists(),
                f"Obsolete milestone directory {obsolete_dir} should be purged.",
            )
        # Preserve OmniStitch API module and its unit test
        self.assertTrue((STUDIO_ROOT / "backend" / "dgr_virtual_stain.py").is_file())
        self.assertTrue((STUDIO_ROOT / "tests" / "test_dgr_virtual_stain.py").is_file())

    def test_data_pipeline_tissue_masks_and_patch_sampling(self) -> None:
        torch.manual_seed(7)
        h, w = 128, 128

        # 1. Bright empty glass + dark-vignetted flat exterior glass + 1px dust speck
        img = torch.full((1, 3, h, w), 0.96, dtype=torch.float32)
        # Left strip: dark-vignetted neutral exterior glass (~0.52)
        img[:, :, :, :48] = 0.52
        # Isolated 1px dark dust speck inside vignetted glass and bright glass
        img[:, :, 24, 24] = 0.08
        img[:, :, 24, 96] = 0.08
        # Textured tissue block in bottom-right quadrant
        tho_np = _make_synthetic_tho_np(48, 48, island_only=False)
        img[:, :, 64:112, 64:112] = torch.from_numpy(tho_np.transpose(2, 0, 1)).unsqueeze(0)

        m_glass, m_tissue = compute_clean_tissue_and_glass_masks(img)
        self.assertEqual(tuple(m_glass.shape), (1, 1, h, w))
        self.assertEqual(tuple(m_tissue.shape), (1, 1, h, w))

        # Bright glass, dark-vignetted glass, and 1px dust specks must be marked as glass
        self.assertGreater(float(m_glass[0, 0, 10, 96].item()), 0.90)
        self.assertGreater(float(m_glass[0, 0, 24, 24].item()), 0.85)
        self.assertGreater(float(m_glass[0, 0, 24, 96].item()), 0.85)
        self.assertGreater(float(m_glass[0, 0, 40, 20].item()), 0.90)
        # Border safety: top-left vignetted corner must stay glass (count_include_pad=False)
        self.assertGreater(float(m_glass[0, 0, 0, 0].item()), 0.90)
        # Interior tissue block must be captured as tissue
        self.assertGreater(float(m_tissue[0, 0, 76:100, 76:100].mean().item()), 0.80)

        # 2. GT white-balance & strict chromatic mask
        he_np = _make_synthetic_he_np(96, 96, island_only=False)
        he_tinted = torch.from_numpy(he_np.transpose(2, 0, 1)).unsqueeze(0)
        he_tinted = torch.clamp(he_tinted * torch.tensor([0.92, 0.88, 0.84]).view(1, 3, 1, 1), 0.0, 1.0)
        gt_wb, m_gt_tissue, valid_gt = normalize_gt_and_extract_chromatic_mask(he_tinted)
        self.assertEqual(tuple(gt_wb.shape), (1, 3, 96, 96))
        self.assertTrue(bool(valid_gt[0].item()))
        self.assertGreater(float(m_gt_tissue.mean().item()), 0.30)

        empty_glass = torch.full((1, 3, 96, 96), 0.95, dtype=torch.float32)
        _, m_empty_gt, valid_empty = normalize_gt_and_extract_chromatic_mask(empty_glass)
        self.assertFalse(bool(valid_empty[0].item()))
        self.assertLess(float(m_empty_gt.mean().item()), 0.05)

        # 3. Coarse structural envelope strips 1px checkerboard grit
        yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
        checker = (((yy + xx) % 2).float() * 2.0 - 1.0) * 0.45
        x_grit = checker.view(1, 1, 96, 96).expand(1, 3, 96, 96).clamp(-1.0, 1.0)
        struct_3ch, _, _ = extract_coarse_structural_envelope(x_grit)
        self.assertEqual(tuple(struct_3ch.shape), (1, 3, 96, 96))
        self.assertLessEqual(float(struct_3ch.max().item()), 1.0)
        self.assertGreaterEqual(float(struct_3ch.min().item()), -1.0)
        # 5x5 pre-smoothing + meso LCN/DoG must strongly attenuate 1px checkerboard
        self.assertLess(float(struct_3ch[:, :2].abs().mean().item()), 0.15)

        # 4. UnpairedTissuePatchDataset: 1:1 native crops, high tissue frac, strict mag matching
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mag in ("4X_SORTED", "10X_SORTED"):
                for idx in range(3):
                    _save_rgb_png(
                        root / mag / "THÔ" / f"slide_{idx}.png",
                        _make_synthetic_tho_np(192, 192, island_only=True),
                    )
                    _save_rgb_png(
                        root / mag / "NHUỘM" / f"he_{idx}.png",
                        _make_synthetic_he_np(192, 192, island_only=True),
                    )

            train_ds = UnpairedTissuePatchDataset(
                data_root=[root / "4X_SORTED", root / "10X_SORTED"],
                phase="train",
                crop_size=96,
                seed=123,
            )
            self.assertGreaterEqual(len(train_ds), 2)
            for i in range(len(train_ds)):
                sample = train_ds[i]
                self.assertEqual(tuple(sample["input"].shape), (3, 96, 96))
                self.assertEqual(tuple(sample["gt"].shape), (3, 96, 96))
                self.assertEqual(tuple(sample["struct"].shape), (3, 96, 96))
                self.assertIn(sample["mag"], ("4X", "10X"))
                # Strict magnification matching between THÔ and GT H&E
                self.assertIn(f"{sample['mag']}_SORTED", sample["input_path"])
                self.assertIn(f"{sample['mag']}_SORTED", sample["gt_path"])
                self.assertGreaterEqual(sample["input_tissue_frac"], 0.65)
                self.assertGreaterEqual(sample["gt_tissue_frac"], 0.65)

            val_ds = UnpairedTissuePatchDataset(
                data_root=[root / "4X_SORTED", root / "10X_SORTED"],
                phase="val",
                crop_size=0,
                seed=123,
            )
            self.assertGreaterEqual(len(val_ds), 1)
            val_sample = val_ds[0]
            self.assertEqual(tuple(val_sample["input"].shape), (3, 192, 192))

    def test_generator_zero_shallow_skip_and_beer_lambert(self) -> None:
        torch.manual_seed(11)
        h, w = 128, 128
        # Build input with exterior glass border and meso-scale tissue center + 1:1 speckle
        x_01 = torch.full((1, 3, h, w), 0.96, dtype=torch.float32)
        tho_center = torch.from_numpy(_make_synthetic_tho_np(64, 64).transpose(2, 0, 1)).unsqueeze(0)
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        checker = (((yy + xx) % 2).float() - 0.5) * 0.40
        tho_noisy = (tho_center + checker.view(1, 1, 64, 64)).clamp(0.05, 0.95)
        x_01[:, :, 32:96, 32:96] = tho_noisy
        x_m11 = x_01 * 2.0 - 1.0

        for use_ckpt in (False, True):
            netG = HistoSynthGenerator(base_ch=16, use_checkpoint=use_ckpt)
            netG.train()
            coarse_feats = netG.encode_coarse_features(x_m11)
            self.assertEqual(len(coarse_feats), 2)
            self.assertEqual(tuple(coarse_feats[0].shape[-2:]), (h // 4, w // 4))
            self.assertEqual(tuple(coarse_feats[1].shape[-2:]), (h // 8, w // 8))

            rec_m11 = netG(x_m11, deterministic=True)
            self.assertEqual(tuple(rec_m11.shape), (1, 3, h, w))
            # Verify gradient flow through both checkpointed and standard paths
            loss = rec_m11.mean()
            loss.backward()
            grad_norm = sum(
                p.grad.abs().sum().item() for p in netG.parameters() if p.grad is not None
            )
            self.assertGreater(grad_norm, 0.0)

            conc = netG.last_stain_conc
            self.assertIsNotNone(conc)
            assert conc is not None
            self.assertEqual(tuple(conc.shape), (1, 2, h, w))
            self.assertGreaterEqual(float(conc.min().item()), 0.0)

            rec_01 = ((rec_m11.detach() + 1.0) * 0.5).clamp(0.0, 1.0)
            m_glass, m_tissue = compute_clean_tissue_and_glass_masks(x_01)
            ext_glass = m_glass > 0.90
            self.assertTrue(bool(ext_glass.any().item()))
            self.assertGreaterEqual(
                float(rec_01.masked_select(ext_glass.expand_as(rec_01)).mean().item()),
                0.90,
            )

            kpis = compute_histosynth_kpis(rec_01, x_01, m_tissue)
            self.assertLess(abs(kpis["edge_corr_with_input"]), 0.30)

    def test_multiscale_spectral_discriminator_no_batchnorm(self) -> None:
        torch.manual_seed(17)
        netD = MultiScaleSpectralPatchDiscriminator(in_channels=3, base_ch=32, num_scales=3)

        bn_layers = [m for m in netD.modules() if isinstance(m, nn.BatchNorm2d)]
        self.assertEqual(len(bn_layers), 0, "Discriminator must contain zero BatchNorm2d layers.")

        sn_convs = [
            m
            for m in netD.modules()
            if isinstance(m, nn.Conv2d)
            and (hasattr(m, "weight_orig") or hasattr(m, "weight_u"))
        ]
        self.assertGreaterEqual(len(sn_convs), 12)

        x = torch.randn(2, 3, 128, 128)
        scale_logits, scale_feats = netD(x)
        self.assertEqual(len(scale_logits), 3)
        self.assertEqual(len(scale_feats), 3)
        for s_idx in range(3):
            self.assertEqual(scale_logits[s_idx].ndim, 4)
            self.assertEqual(len(scale_feats[s_idx]), 4)
            if s_idx > 0:
                self.assertLess(
                    scale_logits[s_idx].shape[-1],
                    scale_logits[s_idx - 1].shape[-1],
                )

    def test_losses_and_shift_invariant_teacher(self) -> None:
        torch.manual_seed(23)
        b, h, w = 1, 128, 128
        x_01 = torch.from_numpy(_make_synthetic_tho_np(h, w).transpose(2, 0, 1)).unsqueeze(0)
        gt_01 = torch.from_numpy(_make_synthetic_he_np(h, w).transpose(2, 0, 1)).unsqueeze(0)
        x_m11 = x_01 * 2.0 - 1.0
        gt_m11 = gt_01 * 2.0 - 1.0

        d_h, d_e = deconvolve_he_concentrations(gt_01)
        self.assertEqual(tuple(d_h.shape), (b, 1, h, w))
        self.assertGreaterEqual(float(d_h.min().item()), 0.0)
        self.assertGreaterEqual(float(d_e.min().item()), 0.0)

        netG = HistoSynthGenerator(base_ch=16, use_checkpoint=False)
        netD = MultiScaleSpectralPatchDiscriminator(in_channels=3, base_ch=16, num_scales=3)
        teacher = ShiftInvariantPathologyTeacher()
        teacher.train()
        self.assertFalse(teacher.training)
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))

        _, m_glass_x, m_t_rec = extract_coarse_structural_envelope(x_m11)
        _, m_t_gt, _ = normalize_gt_and_extract_chromatic_mask(gt_01)

        rec_m11 = netG(x_m11, deterministic=True)
        d_real_logits, d_real_feats = netD(gt_m11)
        d_fake_logits, d_fake_feats = netD(rec_m11)

        loss_d = compute_multiscale_gan_d_loss(d_real_logits, d_fake_logits)
        loss_g, loss_fm = compute_multiscale_gan_g_and_fm_loss(
            d_fake_logits, d_fake_feats, d_real_feats
        )
        loss_r1 = compute_r1_gradient_penalty(netD, gt_m11)
        loss_swd = compute_joint_stain_spatial_swd_loss(
            rec_m11, gt_m11, m_t_rec, m_t_gt, stain_conc=netG.last_stain_conc
        )
        loss_nce = compute_coarse_structural_nce_loss(
            netG, x_m11, rec_m11, m_tissue=m_t_rec, num_patches=64
        )
        loss_env = compute_macro_envelope_and_glass_loss(rec_m11, x_m11, m_glass_x, m_t_rec)

        for name, val in (
            ("loss_d", loss_d),
            ("loss_g", loss_g),
            ("loss_fm", loss_fm),
            ("loss_r1", loss_r1),
            ("loss_swd", loss_swd),
            ("loss_nce", loss_nce),
            ("loss_env", loss_env),
        ):
            self.assertTrue(torch.isfinite(val), f"{name} is not finite: {val}")

        self.assertGreaterEqual(float(loss_r1.item()), 0.0)
        self.assertGreaterEqual(float(loss_swd.item()), 0.0)

        # Shift-invariance check on ShiftInvariantPathologyTeacher + Gram/OT loss
        loss_ot_orig = compute_pathology_gram_ot_loss(
            teacher, rec_m11.detach(), gt_m11, m_t_rec, m_t_gt
        )
        gt_shifted = torch.roll(gt_m11, shifts=(16, 24), dims=(-2, -1))
        mt_gt_shifted = torch.roll(m_t_gt, shifts=(16, 24), dims=(-2, -1))
        loss_ot_shifted = compute_pathology_gram_ot_loss(
            teacher, rec_m11.detach(), gt_shifted, m_t_rec, mt_gt_shifted
        )
        self.assertTrue(torch.isfinite(loss_ot_orig))
        self.assertTrue(torch.isfinite(loss_ot_shifted))
        self.assertLess(abs(float(loss_ot_orig.item() - loss_ot_shifted.item())), 0.05)

        # Backward gradient flow check for combined generator losses
        total_g = loss_g + loss_fm + loss_swd + loss_nce + loss_env
        total_g.backward()
        self.assertGreater(
            sum(p.grad.abs().sum().item() for p in netG.parameters() if p.grad is not None),
            0.0,
        )

    def test_full_trainer_and_tiled_fullfov_inference_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_dir = tmp_root / "data"
            out_dir = tmp_root / "runs" / "v9_e2e"

            # Create 4X_SORTED dataset with >= 2 slides so both train and val pools exist
            for idx in range(3):
                _save_rgb_png(
                    data_dir / "4X_SORTED" / "THÔ" / f"patient_{idx}.png",
                    _make_synthetic_tho_np(160, 160, island_only=True),
                )
                _save_rgb_png(
                    data_dir / "4X_SORTED" / "NHUỘM" / f"he_ref_{idx}.png",
                    _make_synthetic_he_np(160, 160, island_only=True),
                )

            result = trainer_main(
                [
                    "--data_root",
                    str(data_dir / "4X_SORTED"),
                    "--output_dir",
                    str(out_dir),
                    "--epochs",
                    "1",
                    "--max_steps",
                    "2",
                    "--train_patch_size",
                    "128",
                    "--batch_size",
                    "1",
                    "--num_workers",
                    "0",
                    "--base_ch",
                    "16",
                    "--tile_size",
                    "96",
                    "--overlap",
                    "16",
                    "--val_max_slides",
                    "1",
                    "--snapshot_steps",
                    "1",
                    "--r1_every",
                    "2",
                    "--seed",
                    "42",
                ]
            )

            self.assertEqual(result["global_step"], 2)
            self.assertTrue((out_dir / "last_checkpoint.pth").is_file())
            self.assertTrue((out_dir / "histosynth_netG_best.pth").is_file())
            self.assertTrue((out_dir / "metrics.json").is_file())
            self.assertTrue((out_dir / "training.log").is_file())
            self.assertTrue((out_dir / "histosynth_panel_step_000001.png").is_file())
            self.assertTrue((out_dir / "histosynth_panel_epoch_001.png").is_file())

            metrics_payload = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics_payload.get("format_version"), "histosynth_v9")
            self.assertEqual(metrics_payload.get("global_step"), 2)
            latest_kpis = metrics_payload["latest"]["kpis"]
            for kpi_key in (
                "lap_var",
                "edge_corr_with_input",
                "lumen_white_pct",
                "he_biphasic_sep",
                "glass_cleanliness",
            ):
                self.assertIn(kpi_key, latest_kpis)

            with Image.open(out_dir / "histosynth_panel_epoch_001.png") as panel_img:
                pw, ph = panel_img.size
                self.assertGreaterEqual(pw, 1900)
                self.assertGreaterEqual(ph, 700)

            # Direct multi-tile non-square Full-FOV inference check
            netG = HistoSynthGenerator(base_ch=16, use_checkpoint=False)
            ckpt = torch.load(out_dir / "histosynth_netG_best.pth", map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["format_version"], "histosynth_v9")
            netG.load_state_dict(ckpt["netG_state_dict"])

            x_fov = torch.from_numpy(_make_synthetic_tho_np(144, 176, island_only=True).transpose(2, 0, 1)).unsqueeze(0)
            rec_fov, conc_fov = infer_fullfov_tiled(
                netG, x_fov * 2.0 - 1.0, tile_size=96, overlap=16, use_amp=False
            )
            self.assertEqual(tuple(rec_fov.shape), (1, 3, 144, 176))
            self.assertEqual(tuple(conc_fov.shape), (1, 2, 144, 176))
            self.assertGreaterEqual(float(conc_fov.min().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

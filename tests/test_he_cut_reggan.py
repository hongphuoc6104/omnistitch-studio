"""CPU unit & E2E tests for safeguarded Coarse-Reg-CUT (`tools.vs_methods.he_cut.reggan`).

Covers:
1. CoarseBSplineRegNet zero-init identity warp, strict displacement cap after bicubic
   upsampling, and 4X/10X mag defaults.
2. Smoothness + Jacobian folding loss (zero on identity/translation, positive on folds).
3. Detached confidence mask M_conf (CASE-042 no-grad invariant + silencing mismatched cells).
4. Feature/low-frequency alignment safeguards: rejects <16 px macro scales, tolerates
   high-frequency shifts without full-res pixel L1 penalty, DISTS 0 on match & zero-conf safe.
5. Mirror-aware orientation guard recovering V4 flips (hflip, vflip, 180 deg) on asymmetric
   THÔ/H&E tissue while staying identity on aligned or blank glass patches.
6. Active registration convergence test (CASE-042 unlock): R learns to correct a synthetic
   spatial shift and reduces coarse alignment loss without freezing.
7. Honkamaa deformation-equivariance guard, BatchNorm running-stats invariance during
   compute (both fake_b provided and fake_b=None), gradient flow to both G and R, and
   frozen DISTS extractor invariant.
8. E2E hook integration with `paired_bank.build_paired_bank` + `PairedBankDataset`,
   `Namespace` config, `set_lr`/`zero_grad`/`step`, and `state_dict`/`load_state_dict` resume.
"""

from __future__ import annotations

import argparse
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile
import torch
import torch.nn as nn
from PIL import Image

from tools.vs_methods.he_cut.networks import ResnetGenerator
from tools.vs_methods.he_cut.paired_bank import PairedBankDataset, build_paired_bank
from tools.vs_methods.he_cut.reggan import (
    CoarseBSplineRegNet,
    MacroLowFreqAlignLoss,
    Phase2Loss,
    RegGANConfig,
    RegGANPhase2Loss,
    WeightedDISTSLoss,
    compute_detached_confidence_mask,
    deformation_smoothness_loss,
    pair_confidence_weights,
    resolve_mirror_orientation,
    warp_image,
)


def _make_asymmetric_pair_tensors(
    h: int = 64,
    w: int = 64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic (1, 3, H, W) brightfield THÔ & H&E tensors in [-1, 1] with asymmetric tissue."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    # Bright gray glass (~0.75 in [0, 1] -> +0.50 in [-1, 1])
    tho = np.full((h, w, 3), 0.74, dtype=np.float32)
    he = np.full((h, w, 3), 0.75, dtype=np.float32)

    # Strongly asymmetric L-shaped tissue mass in upper-left quadrant
    blob1 = ((yy - h * 0.25) ** 2 / (h * 0.16) ** 2 + (xx - w * 0.24) ** 2 / (w * 0.16) ** 2) <= 1.0
    blob2 = ((yy - h * 0.52) ** 2 / (h * 0.14) ** 2 + (xx - w * 0.20) ** 2 / (w * 0.10) ** 2) <= 1.0
    tissue = blob1 | blob2

    tex = rng.normal(0.0, 0.08, size=(h, w, 1)).astype(np.float32)
    spots = (np.sin(yy * 0.45) * np.cos(xx * 0.45))[..., None] * 0.07
    tho_t = np.array([0.42, 0.43, 0.41], dtype=np.float32) + tex + spots
    he_t = np.array([0.65, 0.30, 0.58], dtype=np.float32) + tex * 0.8 + spots * np.array([-0.5, -0.4, 0.3])

    tho[tissue] = tho_t[tissue]
    he[tissue] = he_t[tissue]
    tho = np.clip(tho, 0.0, 1.0) * 2.0 - 1.0
    he = np.clip(he, 0.0, 1.0) * 2.0 - 1.0

    ta = torch.from_numpy(tho).permute(2, 0, 1).unsqueeze(0).float()
    tb = torch.from_numpy(he).permute(2, 0, 1).unsqueeze(0).float()
    return ta, tb


def _make_synthetic_slide_u8(h: int, w: int, is_he: bool, seed: int) -> np.ndarray:
    """Create a uint8 (H, W, 3) synthetic biopsy slide suitable for paired_bank registration."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 182.0, dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    # Asymmetric kidney-like tissue outline so D4 orientation is unambiguous
    e1 = ((yy - h * 0.48) ** 2 / (h * 0.36) ** 2 + (xx - w * 0.46) ** 2 / (w * 0.34) ** 2) <= 1.0
    e2 = ((yy - h * 0.32) ** 2 / (h * 0.16) ** 2 + (xx - w * 0.66) ** 2 / (w * 0.16) ** 2) <= 1.0
    tissue = e1 | e2
    tex = rng.normal(0.0, 26.0, size=(h, w, 1)).astype(np.float32)
    spots = (np.sin(yy * 0.32) * np.cos(xx * 0.32))[..., None] * 22.0
    if is_he:
        base = np.array([182.0, 92.0, 162.0], dtype=np.float32)
        t_rgb = base + tex + spots * np.array([-0.7, -0.5, 0.25], dtype=np.float32)
    else:
        base = np.array([102.0, 105.0, 100.0], dtype=np.float32)
        t_rgb = base + tex + spots
    img[tissue] = t_rgb[tissue]
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


class TestCoarseRegNetAndSmoothness(unittest.TestCase):
    def test_reg_net_zero_init_identity_and_displacement_cap(self) -> None:
        torch.manual_seed(0)
        cfg4 = RegGANConfig(mag="4X")
        cfg10 = RegGANConfig(mag="10X")
        self.assertAlmostEqual(float(cfg4.max_disp_px), 20.0)
        self.assertAlmostEqual(float(cfg10.max_disp_px), 36.0)
        self.assertAlmostEqual(float(cfg4.iou_min), 0.55)
        self.assertAlmostEqual(float(cfg10.iou_min), 0.50)

        net = CoarseBSplineRegNet(base_channels=8, grid_size=8, max_disp_px=12.0)
        x = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        y = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)

        # Strict zero-init at step 0 -> exact identity warp
        flow0 = net(x, y)
        self.assertEqual(tuple(flow0.shape), (2, 2, 64, 64))
        self.assertAlmostEqual(float(flow0.abs().max().item()), 0.0, places=6)
        warped0, valid0 = warp_image(x, flow0)
        self.assertTrue(torch.allclose(warped0, x, atol=1e-5))
        self.assertAlmostEqual(float(valid0.mean().item()), 1.0, places=6)

        # Perturb flow_head to extreme weights -> output still strictly capped at max_disp_px
        with torch.no_grad():
            net.flow_head.weight.fill_(50.0)
            net.flow_head.bias.fill_(50.0)
        flow_big = net(x, y)
        self.assertTrue(torch.isfinite(flow_big).all().item())
        self.assertLessEqual(float(flow_big.abs().max().item()), 12.0 + 1e-6)

    def test_smoothness_zero_on_translation_positive_on_fold(self) -> None:
        # Uniform translation has zero spatial gradient and det(J) == 1
        flow_shift = torch.zeros(2, 2, 32, 32)
        flow_shift[:, 0] = 7.0
        flow_shift[:, 1] = -5.0
        loss_shift, logs_shift = deformation_smoothness_loss(flow_shift, lambda_fold=10.0)
        self.assertAlmostEqual(float(loss_shift.item()), 0.0, places=6)
        self.assertAlmostEqual(logs_shift["reg_fold_frac"], 0.0, places=6)

        # Gentle positive expansion (no fold): grad > 0, fold == 0
        xs = torch.linspace(0.0, 4.0, 32).view(1, 1, 1, 32).expand(2, 1, 32, 32)
        flow_expand = torch.cat([xs, torch.zeros_like(xs)], dim=1)
        loss_exp, logs_exp = deformation_smoothness_loss(flow_expand, lambda_fold=10.0)
        self.assertGreater(float(loss_exp.item()), 0.0)
        self.assertGreater(logs_exp["reg_smooth_grad"], 0.0)
        self.assertAlmostEqual(logs_exp["reg_smooth_fold"], 0.0, places=6)
        self.assertAlmostEqual(logs_exp["reg_fold_frac"], 0.0, places=6)

        # Reversing coordinate order: dx = -2 * x -> det(J) = 1 + (-2) = -1 < 0 -> strong folding penalty
        x_coords = torch.arange(32, dtype=torch.float32).view(1, 1, 1, 32).expand(2, 1, 32, 32)
        flow_fold = torch.cat([-2.0 * x_coords, torch.zeros_like(x_coords)], dim=1)
        loss_fold, logs_fold = deformation_smoothness_loss(flow_fold, lambda_fold=10.0)
        self.assertGreater(logs_fold["reg_smooth_fold"], 0.5)
        self.assertGreater(logs_fold["reg_fold_frac"], 0.9)
        self.assertGreater(float(loss_fold.item()), float(loss_exp.item()))


class TestSafeguards(unittest.TestCase):
    def test_confidence_mask_detached_and_silences_mismatch(self) -> None:
        a = torch.full((1, 3, 64, 64), 0.4, requires_grad=True)
        b = torch.full((1, 3, 64, 64), 0.4)
        valid = torch.ones(1, 1, 64, 64)
        valid[:, :, :16, :] = 0.0  # out-of-bounds strip

        m_same = compute_detached_confidence_mask(a, b, valid_mask=valid, pool_scale=16, conf_thresh=0.35)
        # CASE-042 invariant: strictly detached
        self.assertFalse(m_same.requires_grad)
        self.assertIsNone(m_same.grad_fn)
        self.assertAlmostEqual(float(m_same[:, :, 16:, :].mean().item()), 1.0, places=5)
        self.assertAlmostEqual(float(m_same[:, :, :16, :].max().item()), 0.0, places=5)

        # Large mismatch (simulating cell birth/death across adjacent cuts) -> silenced to 0
        b_diff = torch.full((1, 3, 64, 64), -0.8)  # 0.6 intensity diff in [0,1] > 0.35 thresh
        m_diff = compute_detached_confidence_mask(a, b_diff, valid_mask=torch.ones(1, 1, 64, 64), pool_scale=16)
        self.assertFalse(m_diff.requires_grad)
        self.assertAlmostEqual(float(m_diff.max().item()), 0.0, places=5)

    def test_no_full_res_pixel_l1_high_freq_tolerance_and_dists(self) -> None:
        # Reject micro-scale (< 16 px) macro LF scales
        with self.assertRaises(ValueError):
            RegGANConfig(lf_scales=(4, 16))
        with self.assertRaises(ValueError):
            MacroLowFreqAlignLoss(scales=(8, 16))

        # High-frequency 2px checkerboard perturbation has huge full-res L1 but near-zero macro LF loss
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        checker = (((yy + xx) % 2) * 2.0 - 1.0).view(1, 1, 64, 64).expand(1, 3, 64, 64) * 0.4
        base = torch.full((1, 3, 64, 64), 0.2)
        perturbed = (base + checker).clamp(-1.0, 1.0)
        raw_pixel_l1 = float((perturbed - base).abs().mean().item())
        self.assertGreater(raw_pixel_l1, 0.35)

        lf = MacroLowFreqAlignLoss(scales=(16, 32))
        lf_val = float(lf(perturbed, base).item())
        self.assertLess(lf_val, 0.02)

        # WeightedDISTSLoss: 0 on match, positive on mismatch, zero-conf safe (no NaN)
        dists = WeightedDISTSLoss(backbone="frozen_pyramid")
        ta, tb = _make_asymmetric_pair_tensors(64, 64, seed=3)
        d_same = dists(tb, tb.clone())
        d_diff = dists(ta, tb)
        self.assertAlmostEqual(float(d_same.item()), 0.0, places=5)
        self.assertGreater(float(d_diff.item()), 0.01)

        d_zero = dists(ta, tb, conf_mask=torch.zeros(1, 1, 64, 64))
        self.assertTrue(torch.isfinite(d_zero).all().item())
        self.assertAlmostEqual(float(d_zero.item()), 0.0, places=6)

        # Pair IoU confidence weighting q_b bounds
        q = pair_confidence_weights(torch.tensor([0.55, 0.70, 0.95]), batch=3, device=torch.device("cpu"), iou_min=0.55)
        self.assertAlmostEqual(float(q[0].item()), 0.25, places=5)
        self.assertGreater(float(q[1].item()), float(q[0].item()))
        self.assertAlmostEqual(float(q[2].item()), 1.0, places=5)

    def test_mirror_aware_orientation_recovery(self) -> None:
        ta, tb = _make_asymmetric_pair_tensors(64, 64, seed=11)

        # Aligned -> identity (op 0)
        aligned_0, ops_0 = resolve_mirror_orientation(ta, tb, margin=0.10)
        self.assertEqual(int(ops_0[0].item()), 0)
        self.assertTrue(torch.equal(aligned_0, tb))

        # Horizontal mirror -> recovers op 1
        tb_h = torch.flip(tb, dims=(-1,))
        aligned_h, ops_h = resolve_mirror_orientation(ta, tb_h, margin=0.10)
        self.assertEqual(int(ops_h[0].item()), 1)
        self.assertTrue(torch.allclose(aligned_h, tb, atol=1e-6))

        # Vertical mirror -> recovers op 2
        tb_v = torch.flip(tb, dims=(-2,))
        aligned_v, ops_v = resolve_mirror_orientation(ta, tb_v, margin=0.10)
        self.assertEqual(int(ops_v[0].item()), 2)
        self.assertTrue(torch.allclose(aligned_v, tb, atol=1e-6))

        # 180 deg flip -> recovers op 3
        tb_hv = torch.flip(tb, dims=(-2, -1))
        aligned_hv, ops_hv = resolve_mirror_orientation(ta, tb_hv, margin=0.10)
        self.assertEqual(int(ops_hv[0].item()), 3)
        self.assertTrue(torch.allclose(aligned_hv, tb, atol=1e-6))

        # Uniform blank glass -> stays identity (no spurious flip)
        blank = torch.full((1, 3, 64, 64), 0.5)
        _, ops_blank = resolve_mirror_orientation(blank, blank, margin=0.10)
        self.assertEqual(int(ops_blank[0].item()), 0)


class TestRegGANBehaviorAndHook(unittest.TestCase):
    def test_reg_net_learns_to_correct_synthetic_shift(self) -> None:
        torch.manual_seed(7)
        gen = ResnetGenerator(ngf=8, n_blocks=2)
        cfg = RegGANConfig(
            mag="4X",
            reg_channels=8,
            grid_size=8,
            max_disp_px=12.0,
            lr_r=2e-3,
            lambda_reg=1.0,
            lambda_lf=1.0,
            lambda_dists=0.5,
            lambda_smooth=0.5,
            lambda_eq=0.0,
            mirror_aware=False,
            dists_backbone="frozen_pyramid",
        )
        p2 = RegGANPhase2Loss(gen, cfg)

        # Create smooth synthetic H&E-like gland image and a shifted target (+6 px X, -5 px Y)
        ta, tb = _make_asymmetric_pair_tensors(64, 64, seed=21)
        shift_flow = torch.zeros(1, 2, 64, 64)
        shift_flow[:, 0] = -6.0
        shift_flow[:, 1] = 5.0
        tb_shifted, _ = warp_image(tb, shift_flow)

        losses = []
        for it in range(25):
            p2.zero_grad()
            loss, logs = p2.compute(ta, tb.clone(), tb_shifted, it=it)
            loss.backward()
            p2.step()
            losses.append(logs["reg_align"])

        self.assertLess(losses[-1], losses[0] * 0.75)
        self.assertGreater(logs["reg_disp_mean_px"], 0.8)
        self.assertLessEqual(logs["reg_disp_max_px"], 12.0 + 1e-5)

    def test_equivariance_bn_invariance_and_gradient_flow(self) -> None:
        torch.manual_seed(13)
        gen = ResnetGenerator(ngf=8, n_blocks=2).train()
        cfg = RegGANConfig(
            mag="4X",
            reg_channels=8,
            grid_size=8,
            equiv_every=4,
            lambda_eq=0.5,
            dists_backbone="frozen_pyramid",
        )
        p2 = RegGANPhase2Loss(gen, cfg)

        ta, tb = _make_asymmetric_pair_tensors(64, 64, seed=5)
        # Prime G BN running stats once, then snapshot them
        with torch.no_grad():
            _ = gen(ta)
        bn_before = [
            (m.running_mean.clone(), m.running_var.clone())
            for m in gen.modules()
            if isinstance(m, nn.BatchNorm2d)
        ]
        self.assertGreater(len(bn_before), 0)

        # Call with fake_b_pair=None at it=0 (runs G(ta) + equivariance, both under frozen BN)
        gen.zero_grad()
        p2.zero_grad()
        loss0, logs0 = p2.compute(ta, None, tb, it=0)
        self.assertTrue(torch.isfinite(loss0).item())
        self.assertGreater(logs0["reg_equiv"], 0.0)
        loss0.backward()

        # Verify BN running stats were bit-for-bit untouched
        bn_after = [
            (m.running_mean.clone(), m.running_var.clone())
            for m in gen.modules()
            if isinstance(m, nn.BatchNorm2d)
        ]
        for (m0, v0), (m1, v1) in zip(bn_before, bn_after):
            self.assertTrue(torch.equal(m0, m1))
            self.assertTrue(torch.equal(v0, v1))

        # Verify gradients reached BOTH G and reg_net, while DISTS extractor remained strictly frozen
        g_has_grad = any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in gen.parameters())
        r_has_grad = any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in p2.reg_net.parameters())
        self.assertTrue(g_has_grad)
        self.assertTrue(r_has_grad)
        for p in p2.dists.extractor.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)

        # At it=1 (1 % 4 != 0), equivariance is skipped -> reg_equiv == 0.0
        fake_b = gen(ta)
        _, logs1 = p2.compute(ta, fake_b, tb, it=1)
        self.assertAlmostEqual(logs1["reg_equiv"], 0.0, places=6)

    def test_hook_e2e_with_paired_bank_dataset_and_resume(self) -> None:
        self.assertIs(Phase2Loss, RegGANPhase2Loss)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "nckh"
            bank_dir = Path(td) / "bank"
            mag_dir = root / "4X"
            for idx, code in enumerate(("9101", "9102")):
                spec = f"{code}-YCT26"
                tho_dir = mag_dir / spec / f"{spec}_THO_A"
                he_dir = mag_dir / spec / f"{spec}_A"
                tho_dir.mkdir(parents=True, exist_ok=True)
                he_dir.mkdir(parents=True, exist_ok=True)
                tho_u8 = _make_synthetic_slide_u8(160, 160, is_he=False, seed=300 + idx)
                he_u8 = _make_synthetic_slide_u8(160, 160, is_he=True, seed=400 + idx)
                # Mirror second slide's H&E to verify paired_bank D4 + reggan end-to-end
                if idx == 1:
                    he_u8 = np.ascontiguousarray(he_u8[:, ::-1])
                tifffile.imwrite(str(tho_dir / f"fov_{idx:02d}.tif"), tho_u8)
                Image.fromarray(he_u8).save(he_dir / f"fov_{idx:02d}.png")

            with mock.patch(
                "tools.vs_methods.he_cut.paired_bank.DEFAULT_MANIFEST_PATH",
                Path(td) / "no_manifest.json",
            ):
                meta = build_paired_bank(
                    data_roots=[str(root)],
                    out_dir=str(bank_dir),
                    mag="4X",
                    split="train",
                    crop=72,
                    target_crops=6,
                    min_iou=0.40,
                    min_r_macro=0.10,
                    he_blur_drop_pct=0.0,
                    seed=42,
                    manifest_path=None,
                )
            self.assertGreater(int(meta["n"]), 0)

            ds = PairedBankDataset(str(bank_dir), split="train", crop=64, length=8, augment=True, seed=42)
            loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)

            torch.manual_seed(19)
            gen = ResnetGenerator(ngf=8, n_blocks=2)
            opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))

            # Construct via argparse.Namespace (exact train.py integration path)
            ns = argparse.Namespace(
                mag="4X",
                iters=1000,
                lr=2e-4,
                reggan_reg_channels=8,
                reggan_grid_size=8,
                reggan_dists_backbone="frozen_pyramid",
                reggan_equiv_every=2,
            )
            p2 = Phase2Loss(gen, ns)
            p2.set_lr(1e-4)
            self.assertAlmostEqual(p2.opt_r.param_groups[0]["lr"], 5e-5, places=9)

            scaler = (
                torch.amp.GradScaler("cuda", enabled=False)
                if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
                else torch.cuda.amp.GradScaler(enabled=False)
            )
            for it, batch in enumerate(loader):
                if it >= 3:
                    break
                ap, bp, iou = batch["Ap"], batch["Bp"], batch["iou"]
                fake_bp = gen(ap)
                loss, logs = p2.compute(ap, fake_bp, bp, it=it, pair_iou=iou)
                self.assertTrue(torch.isfinite(loss).item())
                self.assertTrue(all(math.isfinite(v) for v in logs.values()))

                opt_g.zero_grad(set_to_none=True)
                p2.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt_g)
                p2.step(scaler)
                scaler.update()

            # Checkpoint save & load round-trip
            ckpt = p2.state_dict()
            p2_restored = Phase2Loss(gen, ns)
            p2_restored.load_state_dict(ckpt)
            for k, v in p2.reg_net.state_dict().items():
                self.assertTrue(torch.equal(v, p2_restored.reg_net.state_dict()[k]))
            self.assertEqual(
                len(p2_restored.opt_r.state_dict()["state"]),
                len(p2.opt_r.state_dict()["state"]),
            )


if __name__ == "__main__":
    unittest.main()

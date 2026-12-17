"""Unit & 2-step smoke tests for HE-CUT SOTA v5 plugins, trainer, and real-time distillation."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.distill_realtime import (  # noqa: E402
    HaarWaveletHFLoss,
    MicroHEWebGPU,
    RealtimeDistillTrainer,
    RepAttoHE,
    build_argparser as build_distill_argparser,
    export_student_onnx,
    load_student,
    temporal_equivariance_3x3_loss,
)
from tools.vs_methods.he_cut.infer import load_generator  # noqa: E402
from tools.vs_methods.he_cut.networks import MultiScalePatchDiscriminator, ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.proj_disc import build_discriminator  # noqa: E402
from tools.vs_methods.he_cut.sota_plugins import (  # noqa: E402
    BeerLambertChromatinContrastLoss,
    BoundedBeerLambertResidualHead,
    HaarWaveletHFDiscriminator,
    R3GANProjLoss,
    TissueStratifiedPatchSWDLoss,
    ensure_spectral_norm_initialized,
    lr_cosine_with_floor,
    r3gan_gamma_schedule,
    rpgan_d_loss,
    rpgan_g_loss,
    stratified_focus_quantile_gate,
    tissue_masked_laplacian_var,
)
from tools.vs_methods.he_cut.train_sota_v5 import (  # noqa: E402
    SotaV5Trainer,
    build_argparser as build_v5_argparser,
)


def _make_synthetic_he_patch(
    size: int = 96,
    *,
    border: bool = False,
    blur_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Create a realistic synthetic H&E crop (gray glass + pink eosin stroma + purple nuclei)."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), [178, 181, 179], dtype=np.float32)
    img += rng.normal(0.0, 2.0, size=img.shape).astype(np.float32)
    yy, xx = np.ogrid[:size, :size]
    if border:
        tis = np.broadcast_to(xx >= int(size * 0.65), (size, size)).copy()
    else:
        tis = np.ones((size, size), dtype=bool)
        tis[:6, :] = False
        tis[-6:, :] = False
    # Pink eosin stroma
    img[tis] = np.array([205.0, 130.0, 175.0], dtype=np.float32) + rng.normal(
        0.0, 8.0, size=(int(tis.sum()), 3)
    ).astype(np.float32)
    # Crisp purple hematoxylin nuclei
    n_nuc = 18 if border else 48
    for _ in range(n_nuc):
        cy = int(rng.integers(8, size - 8))
        cx = int(rng.integers(int(size * 0.70) if border else 8, size - 8))
        r = int(rng.integers(2, 5))
        nuc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r * r)
        img[nuc & tis] = np.array([75.0, 58.0, 132.0], dtype=np.float32)
    if blur_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(blur_sigma))
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _make_synthetic_tho_patch(size: int = 96, *, with_dust: bool = False, seed: int = 0) -> np.ndarray:
    """Create a realistic synthetic THÔ crop (gray glass + unstained tissue + optional r=5px dust)."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), [178, 180, 178], dtype=np.float32)
    img += rng.normal(0.0, 2.5, size=img.shape).astype(np.float32)
    yy, xx = np.ogrid[:size, :size]
    tis = ((yy - size * 0.62) ** 2 + (xx - size * 0.62) ** 2) <= (size * 0.30) ** 2
    img[tis] = np.array([122.0, 124.0, 121.0], dtype=np.float32) + rng.normal(
        0.0, 14.0, size=(int(tis.sum()), 3)
    ).astype(np.float32)
    if with_dust:
        # Isolated dark dust speck r=3 px on open exterior glass top-left
        dust = ((yy - 16) ** 2 + (xx - 16) ** 2) <= 9
        img[dust] = np.array([35.0, 36.0, 35.0], dtype=np.float32)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _create_synthetic_bank(bank_dir: Path, n_train: int = 12, n_val: int = 4, size: int = 96) -> None:
    bank_dir.mkdir(parents=True, exist_ok=True)
    tr_tho = np.stack(
        [_make_synthetic_tho_patch(size=size, with_dust=(i % 3 == 0), seed=100 + i) for i in range(n_train)],
        axis=0,
    )
    tr_he = np.stack(
        [
            _make_synthetic_he_patch(
                size=size,
                border=(i % 4 == 0),
                blur_sigma=(2.0 if i % 5 == 0 else 0.0),
                seed=200 + i,
            )
            for i in range(n_train)
        ],
        axis=0,
    )
    va_tho = np.stack(
        [_make_synthetic_tho_patch(size=size, with_dust=(i == 0), seed=300 + i) for i in range(n_val)],
        axis=0,
    )
    va_he = np.stack(
        [_make_synthetic_he_patch(size=size, border=(i == 0), blur_sigma=0.0, seed=400 + i) for i in range(n_val)],
        axis=0,
    )
    np.save(str(bank_dir / "train_tho.npy"), tr_tho)
    np.save(str(bank_dir / "train_he.npy"), tr_he)
    np.save(str(bank_dir / "val_tho.npy"), va_tho)
    np.save(str(bank_dir / "val_he.npy"), va_he)


class TestSotaPlugins(unittest.TestCase):
    """Tests for R3GANProjLoss, TissueStratifiedPatchSWDLoss, ChromatinContrast & FocusGate."""

    def test_r3gan_proj_loss_split_space_backward_no_nan_and_zero_vit_double_bwd(self) -> None:
        torch.manual_seed(7)
        disc = build_discriminator(
            d_type="both",
            ndf=16,
            d_scales=2,
            proj_backbone="tiny",
            proj_head_ch=16,
            proj_input_size=64,
            dual_scale=False,
        )
        wave = HaarWaveletHFDiscriminator(in_ch=3, ndf=16, phase_jitter=True)
        ensure_spectral_norm_initialized(disc)
        disc.train()
        wave.train()

        r3 = R3GANProjLoss(gamma_pix_min=0.25, gamma_pix_max=1.0, gamma_feat_min=0.15, gamma_feat_max=0.50)
        real_img = torch.randn(2, 3, 64, 64)
        fake_img = torch.randn(2, 3, 64, 64, requires_grad=True)

        # Forward under bf16 CPU autocast to verify bf16 safety
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            p_r = disc.patch_disc(real_img)
            p_f = disc.patch_disc(fake_img.detach())
            w_r = wave(real_img)
            w_f = wave(fake_img.detach())
            with torch.no_grad():
                f_r = disc.proj_disc.encoder.forward_features(disc.proj_disc.preprocess(real_img))
                f_f = disc.proj_disc.encoder.forward_features(disc.proj_disc.preprocess(fake_img.detach()))
            h_r = [h(f) for h, f in zip(disc.proj_disc.heads, f_r)]
            h_f = [h(f) for h, f in zip(disc.proj_disc.heads, f_f)]
            loss_d = r3.d_loss(p_r + w_r + h_r, p_f + w_f + h_f)

        gp, logs = r3.r1_r2_penalty(
            patch_disc=disc.patch_disc,
            proj_heads=disc.proj_disc.heads,
            real_img=real_img,
            fake_img=fake_img,
            real_feats=[f.detach() for f in f_r],
            fake_feats=[f.detach() for f in f_f],
            it=1000,
            wavelet_disc=wave,
        )
        total_d = loss_d + gp
        total_d.backward()

        self.assertTrue(torch.isfinite(loss_d).item())
        self.assertTrue(torch.isfinite(gp).item())
        self.assertGreater(float(gp.item()), 0.0)
        self.assertGreater(logs["r1_pix"], 0.0)
        self.assertGreater(logs["r2_pix"], 0.0)
        self.assertGreater(logs["r1_feat"], 0.0)
        self.assertGreater(logs["r2_feat"], 0.0)

        # Verify finite gradients landed on PatchGAN, Wavelet-D, and Projected heads (0 on frozen encoder!)
        patch_grads = [p.grad for p in disc.patch_disc.parameters() if p.grad is not None]
        head_grads = [p.grad for p in disc.proj_disc.heads.parameters() if p.grad is not None]
        enc_grads = [p.grad for p in disc.proj_disc.encoder.parameters() if p.grad is not None]
        self.assertGreater(len(patch_grads), 0)
        self.assertGreater(len(head_grads), 0)
        self.assertEqual(len(enc_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in patch_grads + head_grads))

        # Verify G relativistic pairing loss flows back to fake_img
        disc.eval()
        disc.requires_grad_(False)
        d_real_ref = [o.detach() for o in p_r]
        loss_g = rpgan_g_loss(disc.patch_disc(fake_img), d_real_ref)
        loss_g.backward()
        self.assertTrue(torch.isfinite(loss_g).item())
        self.assertIsNotNone(fake_img.grad)
        self.assertTrue(torch.isfinite(fake_img.grad).all().item())
        self.assertGreater(float(fake_img.grad.abs().sum().item()), 0.0)

        # Verify reversed cosine gamma ramp & SeedVR2 approx_ar12 mode
        g_early = r3gan_gamma_schedule(0, burn_in=500, ramp_iters=2500, g_min=0.25, g_max=1.0)
        g_mid = r3gan_gamma_schedule(1750, burn_in=500, ramp_iters=2500, g_min=0.25, g_max=1.0)
        g_late = r3gan_gamma_schedule(3500, burn_in=500, ramp_iters=2500, g_min=0.25, g_max=1.0)
        self.assertAlmostEqual(g_early, 0.25, places=6)
        self.assertGreater(g_mid, g_early)
        self.assertAlmostEqual(g_late, 1.0, places=6)

        r3_ar = R3GANProjLoss(gp_mode="approx_ar12")
        ar_pen, ar_logs = r3_ar.r1_r2_penalty(
            None,
            None,
            real_img,
            fake_img.detach(),
            disc_fn=disc.patch_disc,
            d_real=d_real_ref,
            d_fake=[o.detach() for o in p_f],
            it=100,
        )
        self.assertTrue(torch.isfinite(ar_pen).item())
        self.assertIn("ar12", ar_logs)

    def test_tissue_stratified_patch_swd_zero_glass_grad_and_distribution_sensitivity(self) -> None:
        torch.manual_seed(13)
        swd = TissueStratifiedPatchSWDLoss(num_projections=64, num_quantiles=64, tissue_thresh=0.35)
        b, c, h, w = 2, 32, 16, 16

        # Mismatched glass ratios: fake has 62.5% glass (only rightmost 6 cols tissue), real has 25% glass
        m_fake = torch.zeros(b, 1, h, w)
        m_fake[:, :, :, 10:] = 1.0
        m_real = torch.zeros(b, 1, h, w)
        m_real[:, :, :, 4:] = 1.0

        # Distinct glass outliers (+10 vs -10) should be completely ignored by tissue-stratified SWD
        fake_feat = torch.randn(b, c, h, w) * 0.5
        fake_feat[:, :, :, :10] = 10.0
        fake_feat = fake_feat.detach().requires_grad_(True)

        real_feat = torch.randn(b, c, h, w) * 0.5 + 1.5
        real_feat[:, :, :, :4] = -10.0

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = swd([fake_feat], [real_feat], fake_tissue_mask=m_fake, real_tissue_mask=m_real, tap_indices=(-1,))
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(float(loss.item()), 0.05)
        self.assertIsNotNone(fake_feat.grad)
        glass_max_grad = float(fake_feat.grad[:, :, :, :10].abs().max().item())
        tissue_max_grad = float(fake_feat.grad[:, :, :, 10:].abs().max().item())
        self.assertEqual(glass_max_grad, 0.0)
        self.assertGreater(tissue_max_grad, 0.0)

        # Pure empty glass batch must gracefully return 0.0 without NaN
        empty_mask = torch.zeros(b, 1, h, w)
        loss_empty = swd([fake_feat.detach()], [real_feat], fake_tissue_mask=empty_mask, real_tissue_mask=m_real)
        self.assertEqual(float(loss_empty.item()), 0.0)

    def test_beer_lambert_chromatin_contrast_zero_glass_grad_and_penalties(self) -> None:
        torch.manual_seed(21)
        crit = BeerLambertChromatinContrastLoss(mag="4X", deadzone=0.08)

        sharp_u8 = _make_synthetic_he_patch(size=96, border=True, blur_sigma=0.0, seed=5)
        blur_u8 = _make_synthetic_he_patch(size=96, border=True, blur_sigma=2.5, seed=5)

        t_sharp = torch.from_numpy(sharp_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        t_blur = torch.from_numpy(blur_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0

        m_tis = torch.zeros(1, 1, 96, 96)
        m_tis[:, :, :, int(96 * 0.65) :] = 1.0
        m_glass = 1.0 - m_tis

        # 1) Sharp vs self: inside deadzone -> near-zero loss (only H_dom check if out of range)
        fake_self = t_sharp.clone().requires_grad_(True)
        loss_self, logs_self = crit(fake_self, t_sharp, m_tis, m_glass, m_tis, m_glass)
        loss_self.backward()
        self.assertTrue(torch.isfinite(loss_self).item())
        self.assertIn("chrom_hdom", logs_self)
        self.assertEqual(float(fake_self.grad[:, :, :, : int(96 * 0.65)].abs().max().item()), 0.0)

        # 2) Blurred fake: positive chromatin sharpness loss + strictly 0.0 gradient on glass!
        fake_blur = t_blur.clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss_blur, logs_blur = crit(fake_blur, t_sharp, m_tis, m_glass, m_tis, m_glass)
        loss_blur.backward()
        self.assertTrue(torch.isfinite(loss_blur).item())
        self.assertGreater(float(loss_blur.item()), float(loss_self.item()))
        self.assertLess(logs_blur["chrom_lap_ratio"], 0.6)
        glass_grad = float(fake_blur.grad[:, :, :, : int(96 * 0.65)].abs().max().item())
        tissue_grad = float(fake_blur.grad[:, :, :, int(96 * 0.65) :].abs().max().item())
        self.assertEqual(glass_grad, 0.0)
        self.assertGreater(tissue_grad, 0.0)

        # 3) Purple-flooded fake triggers H_dom upper bound penalty
        purple = t_sharp.clone()
        purple[:, 0, :, int(96 * 0.65) :] = -0.65  # dark R
        purple[:, 1, :, int(96 * 0.65) :] = -0.70  # dark G
        purple[:, 2, :, int(96 * 0.65) :] = 0.10   # higher B -> Hematoxylin flooded
        loss_purp, logs_purp = crit(purple, t_sharp, m_tis, m_glass, m_tis, m_glass)
        self.assertGreater(logs_purp["chrom_hdom"], 0.50)
        self.assertGreater(float(loss_purp.item()), 0.5)

    def test_stratified_focus_quantile_gate_protects_borders_and_patients(self) -> None:
        # 40 dense crops (10 blurry, 30 sharp) + 10 sharp border crops across 5 patients
        sharp_dense = _make_synthetic_he_patch(size=96, border=False, blur_sigma=0.0, seed=1)
        blur_dense = _make_synthetic_he_patch(size=96, border=False, blur_sigma=2.2, seed=2)
        sharp_border = _make_synthetic_he_patch(size=96, border=True, blur_sigma=0.0, seed=3)

        mask_dense = np.ones((96, 96), dtype=bool)
        mask_border = np.zeros((96, 96), dtype=bool)
        mask_border[:, int(96 * 0.65) :] = True

        lv_sd = tissue_masked_laplacian_var(sharp_dense, mask_dense)
        lv_bd = tissue_masked_laplacian_var(blur_dense, mask_dense)
        lv_sb = tissue_masked_laplacian_var(sharp_border, mask_border)
        self.assertGreater(lv_sd, lv_bd * 3.0)
        self.assertGreater(lv_sb, lv_bd * 2.0)

        lap_vars = [lv_bd] * 8 + [lv_sd + float(i) for i in range(32)] + [lv_sb + float(i) for i in range(10)]
        is_border = [False] * 40 + [True] * 10
        pat_hashes = [f"pat_{i % 5}" for i in range(50)]

        keep_idx, w_soft, qc = stratified_focus_quantile_gate(
            lap_vars,
            is_border,
            patient_hashes=pat_hashes,
            drop_pct=20.0,
            abs_min_lap=25.0,
            min_patient_keep_frac=0.50,
            soft_gamma=0.35,
        )
        self.assertEqual(len(keep_idx), len(w_soft))
        self.assertGreaterEqual(float(w_soft.min()), 0.50)
        self.assertLessEqual(float(w_soft.max()), 2.00)
        # Border fraction (~0.20) is preserved instead of being cannibalized
        self.assertAlmostEqual(float(qc["qc_border_kept_frac"]), 0.20, delta=0.06)
        # All 5 patients retain >= 50% of their crops
        kept_pats = [pat_hashes[int(i)] for i in keep_idx]
        for pid in range(5):
            self.assertGreaterEqual(kept_pats.count(f"pat_{pid}"), 5)

        # Verify HaarWaveletHFDiscriminator DC invariance & BoundedBeerLambertResidualHead passive absorption
        wave = HaarWaveletHFDiscriminator(in_ch=3, ndf=16, phase_jitter=False).eval()
        x_base = torch.rand(1, 3, 64, 64) * 0.5
        out1 = wave(x_base)
        out2 = wave(x_base + 0.25)
        dc_err = max(float((a - b).abs().max().item()) for a, b in zip(out1, out2))
        self.assertLess(dc_err, 1e-4)

        od_head = BoundedBeerLambertResidualHead(in_ch=16, mag="10X").eval()
        extreme_feat = torch.randn(1, 16, 32, 32) * 20.0
        comp = od_head.forward_components(extreme_feat)
        # Passive absorption: output RGB never exceeds local I0 (zero neon blue emission!)
        self.assertLessEqual(float((comp["rgb_01"] - comp["i0"]).max().item()), 1e-5)
        self.assertGreater(lr_cosine_with_floor(4000, 4000, 1e-4, 0.35, 0.20), 1.9e-5)


class TestRealtimeStudentsAndDistill(unittest.TestCase):
    """Tests for RepAttoHE, MicroHEWebGPU, deploy_fuse bit-exactness, and smoke trainings."""

    def test_repatto_and_micro_webgpu_arch_params_forward_backward_and_deploy_fuse(self) -> None:
        torch.manual_seed(42)
        specs = [
            ("repatto_he", RepAttoHE, 450_000, 750_000),
            ("micro_webgpu", MicroHEWebGPU, 110_000, 230_000),
        ]
        for name, cls, min_p, max_p in specs:
            net = cls()
            # Zero ReflectionPad2d anywhere (WebGPU/TRT clean!)
            reflect_mods = [m for m in net.modules() if isinstance(m, nn.ReflectionPad2d)]
            self.assertEqual(len(reflect_mods), 0, f"{name} must contain zero ReflectionPad2d modules")

            # Train forward/backward + populate BN running stats
            net.train()
            x_tr = torch.randn(2, 3, 64, 64, requires_grad=True)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                y_tr, f4 = net.forward_with_feat(x_tr)
            self.assertEqual(tuple(y_tr.shape), (2, 3, 64, 64))
            self.assertEqual(tuple(f4.shape[-2:]), (16, 16))
            self.assertGreaterEqual(float(y_tr.min().item()), -1.0)
            self.assertLessEqual(float(y_tr.max().item()), 1.0)
            y_tr.pow(2).mean().backward()
            self.assertTrue(torch.isfinite(x_tr.grad).all().item())
            self.assertGreater(float(x_tr.grad.abs().sum().item()), 0.0)

            # Bit-exact .deploy_fuse() check in eval() mode
            net.eval()
            x_ev = torch.randn(1, 3, 64, 72)
            with torch.no_grad():
                y_before = net(x_ev)
            fused = copy.deepcopy(net).deploy_fuse()
            deployed_params = fused.count_parameters()
            self.assertGreaterEqual(deployed_params, min_p, f"{name} deployed params={deployed_params}")
            self.assertLessEqual(deployed_params, max_p, f"{name} deployed params={deployed_params}")
            with torch.no_grad():
                y_after = fused(x_ev)
            max_diff = float((y_before - y_after).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"{name} deploy_fuse max_diff={max_diff}")

            # Non-multiple-of-8 spatial size handled without ReflectPad
            x_odd = torch.randn(1, 3, 66, 70)
            with torch.no_grad():
                y_odd = fused(x_odd)
            self.assertEqual(tuple(y_odd.shape), (1, 3, 66, 70))

            # Verify HaarWaveletHFLoss & EDGE-03 3x3 temporal equivariance loss backward
            net.train()
            net.zero_grad()
            x_seq = torch.randn(2, 3, 64, 64)
            y_curr = net(x_seq)
            l_haar, hlogs = HaarWaveletHFLoss()(y_curr, torch.zeros_like(y_curr))
            l_temp = temporal_equivariance_3x3_loss(net, x_seq, y_curr)
            (l_haar + l_temp).backward()
            self.assertTrue(torch.isfinite(l_haar).item())
            self.assertTrue(torch.isfinite(l_temp).item())
            self.assertGreater(hlogs["haar_hf"], 0.0)
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            self.assertGreater(len(grads), 0)
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))

    def test_train_sota_v5_two_step_smoke_burnin_ema_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sota_v5_") as tmp:
            root = Path(tmp)
            bank_dir = root / "bank_4x"
            run_dir = root / "run_v5"
            _create_synthetic_bank(bank_dir, n_train=12, n_val=4, size=96)

            # Create a small warm-start checkpoint (--init-ckpt)
            init_g = ResnetGenerator(ngf=16, n_blocks=9, antialias=True)
            init_ckpt = root / "init_g_ema.pth"
            torch.save({"it": 15000, "G_ema": init_g.state_dict(), "args": {"ngf": 16, "antialias": 1}}, init_ckpt)
            init_w0 = init_g.model[1].weight.detach().clone()

            ap = build_v5_argparser()
            args = ap.parse_args(
                [
                    "--mag", "4X",
                    "--bank-dir", str(bank_dir),
                    "--run-dir", str(run_dir),
                    "--init-ckpt", str(init_ckpt),
                    "--iters", "3",
                    "--batch", "2",
                    "--crop", "64",
                    "--ngf", "16",
                    "--ndf", "16",
                    "--d-type", "both",
                    "--proj-backbone", "tiny",
                    "--proj-head-ch", "16",
                    "--proj-input-size", "48",
                    "--proj-dual-scale", "1",
                    "--proj-shift-jitter", "3",
                    "--nce-mode", "deep_pool2",
                    "--num-patches", "32",
                    "--d-wavelet", "1",
                    "--gan-loss", "r3gan",
                    "--r3-reg-every", "1",
                    "--lambda-swd", "1.0",
                    "--swd-proj", "32",
                    "--swd-quantiles", "32",
                    "--lambda-chromatin", "0.15",
                    "--lambda-glass", "0.5",
                    "--d-burnin-iters", "1",
                    "--lr-d-mult", "0.5",
                    "--ema", "0.995",
                    "--focus-gate-drop-pct", "20.0",
                    "--amp", "0",
                    "--workers", "0",
                    "--log-every", "1",
                    "--panel-every", "3",
                    "--eval-every", "0",
                    "--ckpt-every", "3",
                    "--milestone-every", "3",
                ]
            )
            trainer = SotaV5Trainer(args)

            # Step 0 is burn-in -> G_ema must remain 100% identical to warm-start weights!
            x_a = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            x_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            v0 = trainer.step(x_a, x_b)
            self.assertEqual(v0["burnin"], 1.0)
            self.assertAlmostEqual(v0["lr_d"], v0["lr"] * 0.5, places=10)
            self.assertEqual(
                float((trainer.G_ema.model[1].weight.detach() - init_w0).abs().max().item()),
                0.0,
            )

            # Run remaining 2 steps via fit() (tests FocusWeightedBankDataset + R3GAN + SWD + Chromatin + save)
            trainer.fit()
            self.assertEqual(trainer.it, 3)
            self.assertTrue((run_dir / "last.pth").is_file())
            self.assertTrue((run_dir / "g_ema_last.pth").is_file())
            self.assertTrue((run_dir / "panels" / "iter_000003.png").is_file())
            self.assertTrue((run_dir / "train_focus_gate_qc.json").is_file())
            log_lines = (run_dir / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(log_lines), 2)
            last_rec = json.loads(log_lines[-1])
            self.assertEqual(last_rec["burnin"], 0.0)
            self.assertTrue(math.isfinite(last_rec["swd"]))
            self.assertTrue(math.isfinite(last_rec["r1_pix"]))
            self.assertTrue(math.isfinite(last_rec["r1_feat"]))

            # Warm-start EMA preserved >= 98% of pretrained G_ema after 2 active steps (not wiped to 10%!)
            diff_after = float((trainer.G_ema.model[1].weight.detach() - init_w0).abs().max().item())
            self.assertGreater(diff_after, 0.0)
            self.assertLess(diff_after, 0.05)

            # Saved g_ema_last.pth is 100% loadable by standard infer.py::load_generator
            g_loaded = load_generator(run_dir / "g_ema_last.pth", device="cpu")
            with torch.no_grad():
                y_out = g_loaded(torch.zeros(1, 3, 64, 64))
            self.assertEqual(tuple(y_out.shape), (1, 3, 64, 64))

            # Resume check
            trainer2 = SotaV5Trainer(args)
            trainer2.try_resume()
            self.assertEqual(trainer2.it, 3)

    def test_distill_realtime_two_step_smoke_both_arches_and_safe_onnx_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_distill_rt_") as tmp:
            root = Path(tmp)
            bank_dir = root / "bank_10x"
            _create_synthetic_bank(bank_dir, n_train=8, n_val=3, size=96)

            # Frozen small teacher ResnetGenerator checkpoint
            teacher = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
            teacher_ckpt = root / "teacher_10x.pth"
            torch.save(
                {"it": 5000, "G_ema": teacher.state_dict(), "args": {"ngf": 16, "n_blocks": 2, "antialias": 1}},
                teacher_ckpt,
            )

            for arch in ("repatto_he", "micro_webgpu"):
                run_dir = root / f"run_{arch}"
                ap = build_distill_argparser()
                args = ap.parse_args(
                    [
                        "--arch", arch,
                        "--mag", "10X",
                        "--teacher-ckpt", str(teacher_ckpt),
                        "--bank-dir", str(bank_dir),
                        "--run-dir", str(run_dir),
                        "--iters", "2",
                        "--batch", "2",
                        "--crop", "64",
                        "--lr", "4e-4",
                        "--dust-lock", "400",
                        "--lambda-l1", "1.0",
                        "--lambda-haar-hf", "3.0",
                        "--lambda-feat", "0.5",
                        "--lambda-temp", "0.5",
                        "--amp", "0",
                        "--workers", "0",
                        "--log-every", "1",
                        "--eval-every", "2",
                        "--ckpt-every", "2",
                        "--onnx-h", "64",
                        "--onnx-w", "64",
                    ]
                )
                trainer = RealtimeDistillTrainer(args)
                export_info = trainer.fit()
                self.assertEqual(trainer.it, 2)
                self.assertTrue((run_dir / "student_last.pth").is_file())
                self.assertTrue((run_dir / "student_best.pth").is_file())
                self.assertTrue((run_dir / f"{arch}_10x_fused.pth").is_file())
                self.assertTrue((run_dir / "export_status.json").is_file())
                self.assertTrue((run_dir / "panels" / "iter_000002.png").is_file())
                self.assertIn("onnx_exported", export_info)

                # Reload fused checkpoint via load_student and verify forward
                stu_loaded = load_student(run_dir / f"{arch}_10x_fused.pth", device="cpu")
                self.assertTrue(stu_loaded.is_fused)
                with torch.no_grad():
                    y = stu_loaded(torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0))
                self.assertEqual(tuple(y.shape), (1, 3, 64, 64))
                self.assertTrue(torch.isfinite(y).all().item())
                self.assertGreaterEqual(float(y.min().item()), -1.0)
                self.assertLessEqual(float(y.max().item()), 1.0)

                # Standalone export_student_onnx call also succeeds/falls back cleanly
                st = export_student_onnx(stu_loaded, run_dir / "standalone.onnx", input_hw=(64, 64))
                self.assertIn("onnx_exported", st)


if __name__ == "__main__":
    unittest.main()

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
    _glass_matched_dust_lock,
    build_argparser as build_distill_argparser,
    export_student_onnx,
    load_student,
    temporal_equivariance_3x3_loss,
    verify_fp16_stability,
)
from tools.vs_methods.he_cut.infer import load_generator  # noqa: E402
from tools.vs_methods.he_cut.networks import MultiScalePatchDiscriminator, ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.proj_disc import build_discriminator  # noqa: E402
from tools.vs_methods.he_cut.sota_plugins import (  # noqa: E402
    BeerLambertChromatinContrastLoss,
    BoundedBeerLambertResidualHead,
    GICytologyStrayLightLoss,
    HaarWaveletHFDiscriminator,
    R3GANProjLoss,
    TissueFoldSaturationCapLoss,
    TissueStratifiedPatchSWDLoss,
    cross_frc_band_cap_loss,
    ensure_spectral_norm_initialized,
    lr_cosine_with_floor,
    r3gan_gamma_schedule,
    rpgan_d_loss,
    rpgan_g_loss,
    stratified_focus_quantile_gate,
    tail_squirrel_od_loss,
    tissue_masked_laplacian_var,
    zero_centered_gp,
)
from tools.vs_methods.he_cut.sr_net import build_sr_generator  # noqa: E402
from tools.vs_methods.he_cut.sr_train_stage2_v3 import (  # noqa: E402
    SRStage2V3Trainer,
    build_argparser as build_sr_v3_argparser,
)
from tools.vs_methods.he_cut.train_sota_v5 import (  # noqa: E402
    SotaV5Trainer,
    _compute_he_tissue_glass_masks,
    build_argparser as build_v5_argparser,
    compute_he_bank_focus_weights,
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

    def test_wave5_fold_saturation_cap_and_cross_frc_band_cap_losses(self) -> None:
        torch.manual_seed(77)
        # 1) TissueFoldSaturationCapLoss: 0 grad on glass & normal tissue, positive on dark fold
        fold_crit = TissueFoldSaturationCapLoss(min_od_cap=1.28, quantile=0.99)
        h, w = 80, 80
        m_tis = torch.zeros(1, 1, h, w)
        m_tis[:, :, :, 32:] = 1.0
        m_glass = 1.0 - m_tis

        real_he = torch.full((1, 3, h, w), 0.40)  # ~0.70 gray glass
        real_he[:, 0, :, 32:] = 0.55              # normal eosin stroma
        real_he[:, 1, :, 32:] = 0.15
        real_he[:, 2, :, 32:] = 0.45

        fake_normal = real_he.clone().requires_grad_(True)
        loss_norm, logs_norm = fold_crit(fake_normal, real_he, m_tis, m_glass, m_tis, m_glass)
        loss_norm.backward()
        self.assertEqual(float(loss_norm.item()), 0.0)
        self.assertEqual(float(fake_normal.grad.abs().max().item()), 0.0)
        self.assertGreaterEqual(logs_norm["fold_tau"], 1.28)

        # Crushed dark purple tissue fold inside tissue (RGB ~ [0.03, 0.02, 0.04] -> ||OD||_2 > 2.2)
        fake_crush = real_he.clone()
        fake_crush[:, :, 20:60, 44:72] = -0.95
        fake_crush = fake_crush.detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss_crush, logs_crush = fold_crit(fake_crush, real_he, m_tis, m_glass, m_tis, m_glass)
        loss_crush.backward()
        self.assertTrue(torch.isfinite(loss_crush).item())
        self.assertGreater(float(loss_crush.item()), 0.05)
        self.assertGreater(logs_crush["fold_excess_frac"], 0.10)
        self.assertEqual(float(fake_crush.grad[:, :, :, :32].abs().max().item()), 0.0)
        self.assertGreater(float(fake_crush.grad[:, :, 20:60, 44:72].abs().max().item()), 0.0)

        # 2) cross_frc_band_cap_loss: 0 when matching ref, positive on incoherent HF noise
        ref_he = torch.from_numpy(_make_synthetic_he_patch(size=96, border=False, seed=9)).permute(
            2, 0, 1
        ).unsqueeze(0).float() / 127.5 - 1.0
        mt_full = torch.ones(1, 1, 96, 96)
        l_same = cross_frc_band_cap_loss(ref_he.clone().requires_grad_(True), ref_he, mt_full)
        self.assertEqual(float(l_same.item()), 0.0)

        # Inject high-frequency alternating checkerboard hallucination into [0.22, 0.45] cyc/px
        yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
        hf_grid = (((yy // 2 + xx // 2) % 2).float() * 2.0 - 1.0).view(1, 1, 96, 96)
        pred_halluc = (ref_he + 0.35 * hf_grid).clamp(-1.0, 1.0).detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            l_hal = cross_frc_band_cap_loss(pred_halluc, ref_he, mt_full, f_lo=0.22, f_hi=0.45, delta_band=0.12)
        l_hal.backward()
        self.assertTrue(torch.isfinite(l_hal).item())
        self.assertGreater(float(l_hal.item()), 0.01)
        self.assertGreater(float(pred_halluc.grad.abs().sum().item()), 0.0)

        # Empty glass returns 0.0 cleanly
        l_empty = cross_frc_band_cap_loss(pred_halluc.detach(), ref_he, torch.zeros_like(mt_full))
        self.assertEqual(float(l_empty.item()), 0.0)

    def test_sr_train_stage2_v3_smoke_trunk_lock_auto_damp_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_sr_v3_") as tmp:
            root = Path(tmp)
            sr_bank = root / "sr_bank"
            real_bank = root / "real_10x"
            run_dir = root / "run_sr_v3"
            sr_bank.mkdir(parents=True)
            real_bank.mkdir(parents=True)

            # Create tiny isotopic SR bank (32x32 4X -> 80x80 10X) + Real 10X H&E bank
            n_tr, n_va = 4, 2
            tr_x4 = np.stack([_make_synthetic_tho_patch(size=32, seed=10 + i) for i in range(n_tr)])
            tr_y10 = np.stack([_make_synthetic_he_patch(size=80, border=(i == 0), seed=20 + i) for i in range(n_tr)])
            tr_mt = np.full((n_tr, 80, 80), 255, dtype=np.uint8)
            tr_mt[:, :, :24] = 0
            tr_mg = 255 - tr_mt
            np.save(str(sr_bank / "train_sr_x4x.npy"), tr_x4)
            np.save(str(sr_bank / "train_sr_y10x_he.npy"), tr_y10)
            np.save(str(sr_bank / "train_sr_m_tissue.npy"), tr_mt)
            np.save(str(sr_bank / "train_sr_m_glass.npy"), tr_mg)

            va_x4 = np.stack([_make_synthetic_tho_patch(size=32, seed=30 + i) for i in range(n_va)])
            va_y10 = np.stack([_make_synthetic_he_patch(size=80, border=False, seed=40 + i) for i in range(n_va)])
            va_mt = np.full((n_va, 80, 80), 255, dtype=np.uint8)
            va_mg = np.zeros((n_va, 80, 80), dtype=np.uint8)
            va_mg[:, :10, :] = 255
            va_mt[:, :10, :] = 0
            np.save(str(sr_bank / "val_sr_x4x.npy"), va_x4)
            np.save(str(sr_bank / "val_sr_y10x_he.npy"), va_y10)
            np.save(str(sr_bank / "val_sr_m_tissue.npy"), va_mt)
            np.save(str(sr_bank / "val_sr_m_glass.npy"), va_mg)

            np.save(str(real_bank / "train_he.npy"), tr_y10)

            # Create a Stage-1 ConvNeXtLIIFSR25xGenerator checkpoint with frozen_4x_base attached
            stage1_g = build_sr_generator("convnext_liif_25x", ngf=16, n_blocks=2, scale=2.5, use_base_head=True)
            base_4x = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
            stage1_g.attach_frozen_4x_base(base_4x)
            init_sr_ckpt = root / "stage1_sr_best.pth"
            torch.save({"it": 5000, "G_ema": stage1_g.state_dict()}, init_sr_ckpt)
            init_trunk_w = stage1_g.stem.proj.weight.detach().clone()
            init_head_w = stage1_g.sr_head.out_conv.weight.detach().clone()

            ap = build_sr_v3_argparser()
            args = ap.parse_args(
                [
                    "--sr-arch", "convnext_liif_25x",
                    "--init-sr-ckpt", str(init_sr_ckpt),
                    "--bank-dir", str(sr_bank),
                    "--real-10x-bank-dir", str(real_bank),
                    "--run-dir", str(run_dir),
                    "--iters", "3",
                    "--batch", "2",
                    "--workers", "0",
                    "--ngf", "16",
                    "--n-blocks", "2",
                    "--ndf", "16",
                    "--d-type", "both",
                    "--proj-backbone", "tiny",
                    "--proj-head-ch", "16",
                    "--proj-input-size", "48",
                    "--proj-dual-scale", "1",
                    "--proj-shift-jitter", "3",
                    "--d-wavelet", "1",
                    "--d-burnin-iters", "1",
                    "--freeze-trunk-iters", "2",
                    "--trunk-lr-mult", "0.10",
                    "--adv-ramp-start", "1",
                    "--adv-ramp-end", "2",
                    "--r3-reg-every", "1",
                    "--lambda-dists", "0.0",
                    "--lambda-swd", "0.80",
                    "--swd-proj", "32",
                    "--swd-quantiles", "32",
                    "--lambda-frc-cap", "0.30",
                    "--lambda-chromatin", "0.18",
                    "--lambda-fold-cap", "0.15",
                    "--focus-gate-drop-pct", "0.0",
                    "--log-every", "1",
                    "--panel-every", "3",
                    "--eval-every", "3",
                    "--save-every", "3",
                    "--amp", "0",
                ]
            )
            trainer = SRStage2V3Trainer(args)

            # Verify trunk_lr_mult=0.10 was applied to convnext_liif_25x!
            trunk_pgs = [pg for pg in trainer.opt_g.param_groups if pg.get("group_name") == "sr_trunk"]
            self.assertEqual(len(trunk_pgs), 1)
            self.assertAlmostEqual(trunk_pgs[0]["lr_mult"], 0.10, places=6)

            # Step 0 (D burn-in): G_ema stays bit-identical to Stage-1 checkpoint!
            sample_batch = {
                "x4": torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0),
                "y10": torch.randn(2, 3, 80, 80).clamp(-1.0, 1.0),
                "m_tissue": torch.ones(2, 1, 80, 80),
                "m_glass": torch.zeros(2, 1, 80, 80),
            }
            v0 = trainer.step(sample_batch, real_10x_he=sample_batch["y10"])
            self.assertEqual(v0["burnin"], 1.0)
            self.assertEqual(
                float((trainer.G_ema.stem.proj.weight.detach() - init_trunk_w).abs().max().item()),
                0.0,
            )

            # Step 1 (it=1 < freeze_trunk_iters=2): trunk stays frozen while sr_head updates!
            v1 = trainer.step(sample_batch, real_10x_he=sample_batch["y10"])
            self.assertEqual(v1["burnin"], 0.0)
            self.assertEqual(
                float((trainer.G.stem.proj.weight.detach() - init_trunk_w).abs().max().item()),
                0.0,
            )
            self.assertGreater(
                float((trainer.G.sr_head.out_conv.weight.detach() - init_head_w).abs().max().item()),
                0.0,
            )

            # Finish step 2 via fit() -> tests trunk unlock, Pareto eval (Cross-FRC + Morph), save
            trainer.fit()
            self.assertEqual(trainer.it, 3)
            self.assertTrue((run_dir / "last.pth").is_file())
            self.assertTrue((run_dir / "eval.jsonl").is_file())
            self.assertTrue((run_dir / "panels" / "iter_000003.png").is_file())
            eval_rec = json.loads((run_dir / "eval.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("val_frc_sr_band_auc", eval_rec)
            self.assertIn("val_frc_hf_halluc_excess", eval_rec)
            self.assertIn("val_nuclear_dice_tol2", eval_rec)

            # Verify Auto-Damp adjusts weights and persists across save/resume
            prev_adv = trainer.eff_lambda_adv
            prev_opt = trainer.eff_lambda_opt
            trainer.trigger_auto_damp("unit_test_breach")
            self.assertLess(trainer.eff_lambda_adv, prev_adv)
            self.assertGreater(trainer.eff_lambda_opt, prev_opt)
            self.assertLessEqual(trainer.eff_frc_delta_band, 0.06)
            trainer.save()

            trainer2 = SRStage2V3Trainer(args)
            resumed = trainer2.try_resume()
            self.assertTrue(resumed)
            self.assertEqual(trainer2.it, 3)
            self.assertEqual(trainer2.auto_damp_count, 1)
            self.assertAlmostEqual(trainer2.eff_lambda_adv, trainer.eff_lambda_adv, places=6)

    def test_wave2_and_opus1_math_audit_fixes_gp_swd_chromatin_and_he_mask(self) -> None:
        torch.manual_seed(101)

        # 1) CRIT-W2-02 / OPUS-CRIT-01: zero_centered_gp has ZERO 64x dilution on K=8 independent heads
        #    and ZERO 2x / cancellation bug on shared-input multi-scale PatchGAN!
        k_heads = 8
        in_feats = [torch.randn(2, 8, 6, 6, requires_grad=True) for _ in range(k_heads)]
        heads = [nn.Conv2d(8, 1, 3, padding=1) for _ in range(k_heads)]
        outs = [h(f) for h, f in zip(heads, in_feats)]
        gp_joint = zero_centered_gp(outs, in_feats)
        gp_indiv = torch.stack(
            [zero_centered_gp([outs[i]], [in_feats[i]]) for i in range(k_heads)]
        ).mean()
        self.assertAlmostEqual(float(gp_joint.item()), float(gp_indiv.item()), places=5)

        x_shared = torch.randn(2, 3, 16, 16, requires_grad=True)
        c_scale = nn.Conv2d(3, 1, 3, padding=1)
        o_pos = c_scale(x_shared)
        o_neg = -o_pos
        gp_single = zero_centered_gp([o_pos], [x_shared])
        gp_cancel = zero_centered_gp([o_pos, o_neg], [x_shared])
        self.assertGreater(float(gp_single.item()), 1e-4)
        self.assertAlmostEqual(float(gp_cancel.item()), float(gp_single.item()), places=5)

        # 2) MED-W2-01: TissueStratifiedPatchSWDLoss distributes gradient to >95% of tokens when N > Q
        swd = TissueStratifiedPatchSWDLoss(num_projections=32, num_quantiles=32, tissue_thresh=0.35)
        f_tok = torch.randn(2, 16, 16, 16, requires_grad=True)  # 512 tokens > 32 quantiles
        r_tok = torch.randn(2, 16, 16, 16) + 1.0
        m_all = torch.ones(2, 1, 16, 16)
        l_swd = swd([f_tok], [r_tok], fake_tissue_mask=m_all, real_tissue_mask=m_all, tap_indices=(-1,))
        l_swd.backward()
        tok_grad_norm = f_tok.grad.abs().sum(dim=1)  # (2, 16, 16)
        nonzero_frac = float((tok_grad_norm > 0).float().mean().item())
        self.assertGreater(nonzero_frac, 0.95)

        # 3) OPUS-CRIT-02: Masked autograd.grad surrogate enforces 0.000000 glass grad even through global attention
        attn = nn.MultiheadAttention(embed_dim=16, num_heads=2, batch_first=True)
        proj_in = nn.Conv2d(3, 16, kernel_size=4, stride=4)
        fake_img = torch.randn(1, 3, 32, 32, requires_grad=True)
        m_tis = torch.zeros(1, 1, 32, 32)
        m_tis[:, :, :, 16:] = 1.0
        toks = proj_in(fake_img).flatten(2).transpose(1, 2)  # (1, 64, 16)
        mixed, _ = attn(toks, toks, toks, need_weights=False)
        feat_4d = mixed.transpose(1, 2).reshape(1, 16, 8, 8)
        l_swd_vit = swd(
            [feat_4d],
            [torch.randn(1, 16, 8, 8) + 1.0],
            fake_tissue_mask=m_tis,
            real_tissue_mask=m_tis,
            tap_indices=(-1,),
        )
        g_raw = torch.autograd.grad(l_swd_vit, fake_img, retain_graph=True)[0]
        self.assertGreater(float(g_raw[:, :, :, :16].abs().max().item()), 0.0)
        surrogate = (fake_img * (g_raw.detach() * m_tis)).sum()
        surrogate.backward()
        self.assertEqual(float(fake_img.grad[:, :, :, :16].abs().max().item()), 0.0)
        self.assertGreater(float(fake_img.grad[:, :, :, 16:].abs().max().item()), 0.0)

        # 4) HIGH-W2-02 + OPUS-CRIT-03: mag-specific I0 fallback, smooth shifted-OD ink/glare immunity,
        #    distributed band-mean gap_h gradients, and H&E-aware chromatic mask on pale pink stroma!
        c4 = BeerLambertChromatinContrastLoss(mag="4X", deadzone=0.05)
        c10 = BeerLambertChromatinContrastLoss(mag="10X", deadzone=0.05)
        self.assertAlmostEqual(float(c4.i0_fallback[0, 0, 0, 0].item()), 0.617, places=3)
        self.assertAlmostEqual(float(c10.i0_fallback[0, 0, 0, 0].item()), 0.706, places=3)
        f4 = TissueFoldSaturationCapLoss(mag="4X")
        self.assertAlmostEqual(float(f4.i0_fallback[0, 0, 0, 0].item()), 0.617, places=3)

        sharp_u8 = _make_synthetic_he_patch(size=96, border=False, blur_sigma=0.0, seed=11)
        t_real = torch.from_numpy(sharp_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        t_anom = t_real.clone()
        # Inject 4x4 pitch-black ink speck (I=0.015 -> -0.97) & 4x4 chromatic Mie bubble glare (G=0.85 -> +0.70)
        t_anom[:, :, 40:44, 40:44] = -0.97
        t_anom[:, 0, 56:60, 56:60] = 0.24
        t_anom[:, 1, 56:60, 56:60] = 0.70
        t_anom[:, 2, 56:60, 56:60] = 0.16
        t_anom = t_anom.detach().requires_grad_(True)
        mt_full = torch.ones(1, 1, 96, 96)
        mg_zero = torch.zeros(1, 1, 96, 96)
        loss_anom, logs_anom = c10(t_anom, t_real, mt_full, mg_zero, mt_full, mg_zero)
        loss_anom.backward()
        self.assertTrue(torch.isfinite(loss_anom).item())
        self.assertLess(logs_anom["chrom_lap_ratio"], 1.30)  # no 5.15x ink-speck explosion!
        self.assertEqual(float(t_anom.grad[:, :, 40:44, 40:44].abs().max().item()), 0.0)
        self.assertEqual(float(t_anom.grad[:, :, 56:60, 56:60].abs().max().item()), 0.0)

        # Band-mean gap_h spreads non-zero grad across >> 10 tissue pixels (no 4-pixel quantile spike)
        blur_u8 = _make_synthetic_he_patch(size=96, border=False, blur_sigma=2.2, seed=11)
        t_blur = (torch.from_numpy(blur_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0).requires_grad_(True)
        loss_b, _ = c10(t_blur, t_real, mt_full, mg_zero, mt_full, mg_zero)
        loss_b.backward()
        nz_px = int((t_blur.grad.abs().sum(dim=1) > 0).sum().item())
        self.assertGreater(nz_px, 500)

        # H&E-aware mask separates pale pink Eosin stroma [0.76, 0.69, 0.75] from clean gray glass [0.70, 0.71, 0.70]
        he_probe = torch.zeros(1, 3, 64, 64)
        he_probe[:, 0, :, :32] = 0.70
        he_probe[:, 1, :, :32] = 0.71
        he_probe[:, 2, :, :32] = 0.70
        he_probe[:, 0, :, 32:] = 0.76
        he_probe[:, 1, :, 32:] = 0.69
        he_probe[:, 2, :, 32:] = 0.75
        mg_he, mt_he = _compute_he_tissue_glass_masks(he_probe)
        self.assertGreater(float(mg_he[:, :, 8:56, 4:24].mean().item()), 0.90)
        self.assertGreater(float(mt_he[:, :, 8:56, 40:60].mean().item()), 0.90)

    def test_wave2_and_opus1_trainer_decoupled_gp_resume_and_distill_dynamic_trace(self) -> None:
        torch.manual_seed(131)

        # 1) HIGH-W2-06 + OPUS-HIGH-03: Dynamic %8 != 0 TorchScript trace works bit-identically on 540p-class shapes!
        for cls in (RepAttoHE, MicroHEWebGPU):
            fused = cls().eval().deploy_fuse()
            with torch.no_grad():
                traced = torch.jit.trace(fused, torch.randn(1, 3, 64, 64), check_trace=False)
                for hw in ((64, 64), (68, 72), (132, 160)):
                    x_dyn = torch.randn(1, 3, *hw)
                    y_tr = traced(x_dyn)
                    y_eg = fused(x_dyn)
                    self.assertEqual(tuple(y_tr.shape), (1, 3, *hw))
                    self.assertLess(float((y_tr - y_eg).abs().max().item()), 1e-5)

        # 2) OPUS-HIGH-03: Glass-matched Guard v2 resists chroma=0.09 tint & avoids 36/255 bright/purple halo
        h, w = 128, 128
        yy, xx = np.ogrid[:h, :w]
        in_tinted = np.zeros((h, w, 3), dtype=np.float32)
        in_tinted[..., 0] = 0.85
        in_tinted[..., 1] = 0.76  # chroma = 0.09 >= 0.08!
        in_tinted[..., 2] = 0.85
        dust = ((yy - 40) ** 2 + (xx - 40) ** 2) <= 16
        in_tinted[dust] = np.array([0.10, 0.09, 0.10], dtype=np.float32)
        out_he = np.full((h, w, 3), 0.71, dtype=np.float32)
        out_he[dust] = np.array([0.45, 0.20, 0.65], dtype=np.float32)  # hallucinated purple dust
        locked = _glass_matched_dust_lock(in_tinted, out_he, max_dust_area=400)
        # Dust speck was neutralized back toward dark neutral gray (not blind at chroma=0.09!)
        self.assertLess(float(locked[dust].mean()), 0.25)
        # Halo ring around dust stays cleanly matched to neutral 0.71 glass (no 0.14 bright/purple patch!)
        ring = (((yy - 40) ** 2 + (xx - 40) ** 2) <= 49) & (~dust)
        halo_err = float(np.abs(locked[ring] - 0.71).max())
        self.assertLess(halo_err, 0.03)

        # 3) HIGH-W2-03 + MED-W2-03 + OPUS-HIGH-02: Decoupled opt_d_reg, warm_started resume, patient_hash floor
        with tempfile.TemporaryDirectory(prefix="test_w2_sota_") as tmp:
            root = Path(tmp)
            bank_dir = root / "bank_4x"
            run_dir = root / "run_v5"
            _create_synthetic_bank(bank_dir, n_train=10, n_val=4, size=96)
            # Save patient_hashes where pat_blur has 4 blurry crops -> must rescue >= 50% (2 crops)!
            he_arr = np.load(str(bank_dir / "train_he.npy"))
            for i in range(4):
                he_arr[i] = cv2.GaussianBlur(he_arr[i], (0, 0), sigmaX=4.0)
            np.save(str(bank_dir / "train_he.npy"), he_arr)
            pids = np.array(["pat_blur"] * 4 + ["pat_sharp"] * 6)
            np.save(str(bank_dir / "train_he_patient_hash.npy"), pids)
            fw, qc = compute_he_bank_focus_weights(bank_dir, "train", "4X", drop_pct=30.0)
            self.assertGreaterEqual(int((fw[:4] > 0).sum()), 2)
            self.assertGreaterEqual(int(qc["qc_patient_floor_rescued"]), 1)

            # Warm-start SotaV5Trainer, step twice (decoupled opt_d_reg!), save, resume WITHOUT --init-ckpt
            init_g = ResnetGenerator(ngf=16, n_blocks=9, antialias=True)
            init_ckpt = root / "init_g.pth"
            torch.save({"it": 5000, "G_ema": init_g.state_dict(), "args": {"ngf": 16, "antialias": 1}}, init_ckpt)
            ap = build_v5_argparser()
            base_cli = [
                "--mag", "4X", "--bank-dir", str(bank_dir), "--run-dir", str(run_dir),
                "--iters", "4", "--batch", "2", "--crop", "64", "--ngf", "16", "--ndf", "16",
                "--d-type", "both", "--proj-backbone", "tiny", "--proj-head-ch", "16", "--proj-input-size", "48",
                "--num-patches", "16", "--r3-reg-every", "2", "--d-burnin-iters", "0", "--amp", "0", "--workers", "0",
            ]
            t1 = SotaV5Trainer(ap.parse_args(base_cli + ["--init-ckpt", str(init_ckpt)]))
            self.assertTrue(t1._warm_started)
            self.assertIsNot(t1.opt_d, t1.opt_d_reg)
            xa = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            xb = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            t1.step(xa, xb)  # it=0 -> GP triggers on opt_d_reg!
            t1.step(xa, xb)  # it=1 -> non-GP step on opt_d only
            self.assertGreater(len(t1.opt_d_reg.state), 0)
            self.assertGreater(len(t1.opt_d.state), 0)
            self.assertAlmostEqual(
                t1.opt_d_reg.param_groups[0]["lr"],
                t1.opt_d.param_groups[0]["lr"] * (2.0 / 3.0),
                places=10,
            )
            t1.save()

            # Re-instantiate WITHOUT --init-ckpt -> try_resume() MUST restore _warm_started=True!
            t2 = SotaV5Trainer(ap.parse_args(base_cli))
            self.assertFalse(t2._warm_started)
            t2.try_resume()
            self.assertEqual(t2.it, 2)
            self.assertTrue(t2._warm_started)
            self.assertGreater(len(t2.opt_d_reg.state), 0)

    def test_wave51_gi_cytology_straylight_and_tail_squirrel_losses(self) -> None:
        torch.manual_seed(211)
        # 1) GICytologyStrayLightLoss: bf16-safe, 0.000000 glass grad, fold crush penalty, 4X/10X resize support
        gi = GICytologyStrayLightLoss(mag="10X", deadzone=0.06, min_tissue_px=128)
        h, w = 96, 96
        real_u8 = _make_synthetic_he_patch(size=h, border=True, blur_sigma=0.0, seed=77)
        tho_u8 = _make_synthetic_tho_patch(size=h, seed=78)
        t_real = torch.from_numpy(real_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        t_tho = torch.from_numpy(tho_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        m_tis = torch.zeros(1, 1, h, w)
        m_tis[:, :, :, int(w * 0.50) :] = 1.0
        m_glass = 1.0 - m_tis

        # Inject a dark crushed tissue fold inside tissue -> positive fold penalty, 0.000000 glass grad!
        t_fold = t_real.clone()
        t_fold[:, :, 24:72, 60:86] = -0.96
        t_fold = t_fold.detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            l_gi, logs_gi = gi(t_tho, t_fold, t_real, m_tis, m_glass, m_tis, m_glass)
        l_gi.backward()
        self.assertTrue(torch.isfinite(l_gi).item())
        self.assertGreater(float(l_gi.item()), 0.05)
        self.assertIn("gi_fold_ratio", logs_gi)
        self.assertIn("gi_clock_ratio", logs_gi)
        self.assertEqual(float(t_fold.grad[:, :, :, : int(w * 0.50)].abs().max().item()), 0.0)
        self.assertGreater(float(t_fold.grad[:, :, :, int(w * 0.50) :].abs().max().item()), 0.0)

        # Cross-NA SR shape compatibility (4X tho 32x32 vs 10X fake 96x96)
        t_tho_4x = torch.nn.functional.interpolate(t_tho, size=(32, 32), mode="bilinear", align_corners=False)
        l_gi_sr, _ = gi(t_tho_4x, t_real.clone().requires_grad_(True), t_real, m_tis, m_glass, m_tis, m_glass)
        self.assertTrue(torch.isfinite(l_gi_sr).item())

        # 2) tail_squirrel_od_loss: ~0 on exact match, strong localized gradient on 10x10 hallucinated nucleus!
        ref_10x = torch.from_numpy(_make_synthetic_he_patch(size=80, border=False, seed=81)).permute(
            2, 0, 1
        ).unsqueeze(0).float() / 127.5 - 1.0
        mt_80 = torch.ones(1, 1, 80, 80)
        mg_80 = torch.zeros(1, 1, 80, 80)
        l_eq, sq_eq = tail_squirrel_od_loss(ref_10x.clone().requires_grad_(True), ref_10x, (32, 32), m_tissue=mt_80, m_glass=mg_80)
        self.assertLess(float(l_eq.item()), 1e-4)
        self.assertGreater(sq_eq["sq_rsp"], 0.99)

        pred_hal = ref_10x.clone()
        pred_hal[:, 0, 34:46, 34:46] = -0.80  # localized 12x12 purple hallucination
        pred_hal[:, 1, 34:46, 34:46] = -0.88
        pred_hal[:, 2, 34:46, 34:46] = 0.05
        pred_hal = pred_hal.detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            l_hal, sq_hal = tail_squirrel_od_loss(pred_hal, ref_10x, (32, 32), m_tissue=mt_80, m_glass=mg_80, top_frac=0.02)
        l_hal.backward()
        self.assertTrue(torch.isfinite(l_hal).item())
        self.assertGreater(float(l_hal.item()), 0.05)
        self.assertGreater(sq_hal["sq_tail_od"], 0.15)
        g_spot = float(pred_hal.grad[:, :, 34:46, 34:46].abs().mean().item())
        g_bg = float(pred_hal.grad[:, :, 4:16, 4:16].abs().mean().item())
        self.assertGreater(g_spot, g_bg * 10.0)

    def test_wave51_frequency_decoupled_dual_stream_curriculum_and_sr_v3_weapons(self) -> None:
        torch.manual_seed(223)
        with tempfile.TemporaryDirectory(prefix="test_w51_fd_") as tmp:
            root = Path(tmp)
            bank_dir = root / "bank_4x_mixed"
            run_dir = root / "run_v51_fd"
            _create_synthetic_bank(bank_dir, n_train=12, n_val=4, size=96)
            # Mark half as native 3840 (sharp) and half as upscaled 2688 (blurred)
            he_arr = np.load(str(bank_dir / "train_he.npy"))
            is_nat = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
            for i in range(6, 12):
                he_arr[i] = cv2.GaussianBlur(he_arr[i], (0, 0), sigmaX=2.2)
            np.save(str(bank_dir / "train_he.npy"), he_arr)
            np.save(str(bank_dir / "train_he_is_native.npy"), is_nat)

            ap = build_v5_argparser()
            args = ap.parse_args(
                [
                    "--mag", "4X", "--bank-dir", str(bank_dir), "--run-dir", str(run_dir),
                    "--iters", "3", "--batch", "2", "--crop", "64", "--ngf", "16", "--ndf", "16",
                    "--d-type", "both", "--proj-backbone", "tiny", "--proj-head-ch", "16", "--proj-input-size", "48",
                    "--proj-dual-scale", "1", "--num-patches", "16", "--r3-reg-every", "1",
                    "--d-wavelet", "0", "--he-native-hf-only", "1", "--use-curriculum", "1",
                    "--lambda-gi-cytology", "0.20", "--d-burnin-iters", "1",
                    "--amp", "0", "--workers", "0", "--log-every", "1",
                    "--panel-every", "0", "--eval-every", "0", "--ckpt-every", "3",
                ]
            )
            tr = SotaV5Trainer(args)
            # TRAP-FD-03: HaarWaveletHFDiscriminator auto-enabled when --he-native-hf-only 1!
            self.assertIsNotNone(tr.wavelet_disc)
            tr.fit()
            self.assertEqual(tr.it, 3)
            log_rows = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()]
            self.assertEqual(log_rows[-1].get("fd_dual_stream"), 1.0)
            self.assertTrue(math.isfinite(log_rows[-1]["gi_cyto"]))
            self.assertIn("r1_wave", log_rows[-1])
            self.assertGreater(log_rows[-1]["r1_wave"], 0.0)

            # Verify BeerLambertChromatinContrastLoss FD split: ema_lap_h tracks native HF, ema_gap_h tracks full cohort
            crit = BeerLambertChromatinContrastLoss(mag="4X", deadzone=0.05)
            sharp_ref = _make_synthetic_he_patch(size=96, border=False, blur_sigma=0.0, seed=303)
            blur_ref = cv2.GaussianBlur(sharp_ref, (0, 0), sigmaX=2.2)
            t_sharp = torch.from_numpy(sharp_ref).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            t_blur = torch.from_numpy(blur_ref).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            mt = torch.ones(1, 1, 96, 96)
            mg = torch.zeros(1, 1, 96, 96)
            crit(t_sharp.clone().requires_grad_(True), t_blur, mt, mg, mt, mg, real_b_hf=t_sharp, m_tis_hf=mt, m_glass_hf=mg)
            crit_blur_only = BeerLambertChromatinContrastLoss(mag="4X", deadzone=0.05)
            crit_blur_only.update_real_stats(t_blur, mt, mg)
            self.assertGreater(float(crit.ema_lap_h.item()), float(crit_blur_only.ema_lap_h.item()) * 1.5)
            self.assertAlmostEqual(float(crit.ema_gap_h.item()), float(crit_blur_only.ema_gap_h.item()), places=5)

            # Verify SRStage2V3Trainer with Wave-5.1 Tail-SQUIRREL + GI-Cytology + Curriculum
            sr_bank = root / "sr_bank"
            sr_bank.mkdir(parents=True)
            tr_x4 = np.stack([_make_synthetic_tho_patch(size=32, seed=50 + i) for i in range(4)])
            tr_y10 = np.stack([_make_synthetic_he_patch(size=80, seed=60 + i) for i in range(4)])
            tr_mt = np.full((4, 80, 80), 255, dtype=np.uint8)
            tr_mg = np.zeros((4, 80, 80), dtype=np.uint8)
            np.save(str(sr_bank / "train_sr_x4x.npy"), tr_x4)
            np.save(str(sr_bank / "train_sr_y10x_he.npy"), tr_y10)
            np.save(str(sr_bank / "train_sr_m_tissue.npy"), tr_mt)
            np.save(str(sr_bank / "train_sr_m_glass.npy"), tr_mg)
            sr_run = root / "run_sr_v31"
            sr_args = build_sr_v3_argparser().parse_args(
                [
                    "--sr-arch", "convnext_liif_25x", "--bank-dir", str(sr_bank), "--run-dir", str(sr_run),
                    "--iters", "2", "--batch", "2", "--workers", "0", "--ngf", "16", "--n-blocks", "2", "--ndf", "16",
                    "--d-type", "patch", "--d-burnin-iters", "1", "--r3-reg-every", "1",
                    "--lambda-dists", "0.0", "--lambda-tail-squirrel", "0.25", "--lambda-gi-cytology", "0.15",
                    "--use-curriculum", "1", "--log-every", "1", "--panel-every", "0", "--eval-every", "0",
                    "--save-every", "2", "--amp", "0",
                ]
            )
            sr_tr = SRStage2V3Trainer(sr_args)
            sr_tr.fit()
            self.assertEqual(sr_tr.it, 2)
            sr_last = json.loads((sr_run / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("sq_tail_od", sr_last)
            self.assertIn("sq_rsp", sr_last)
            self.assertIn("gi_cyto", sr_last)
            prev_sq = sr_tr.eff_lambda_tail_squirrel
            sr_tr.trigger_auto_damp("w51_test")
            self.assertGreater(sr_tr.eff_lambda_tail_squirrel, prev_sq)
            sr_tr.save()
            sr_tr2 = SRStage2V3Trainer(sr_args)
            self.assertTrue(sr_tr2.try_resume())
            self.assertAlmostEqual(sr_tr2.eff_lambda_tail_squirrel, sr_tr.eff_lambda_tail_squirrel, places=6)

            # BUG-W51-02: Verify --he-native-hf-only 1 with --r3-gp-mode approx_ar12 matches logit order cleanly!
            ar_args = ap.parse_args(
                [
                    "--mag", "4X", "--bank-dir", str(bank_dir), "--run-dir", str(root / "run_fd_ar12"),
                    "--iters", "1", "--batch", "2", "--crop", "64", "--ngf", "16", "--ndf", "16",
                    "--d-type", "both", "--proj-backbone", "tiny", "--proj-head-ch", "16", "--proj-input-size", "48",
                    "--num-patches", "16", "--r3-gp-mode", "approx_ar12", "--r3-reg-every", "1",
                    "--he-native-hf-only", "1", "--d-burnin-iters", "0", "--amp", "0", "--workers", "0",
                ]
            )
            tr_ar = SotaV5Trainer(ar_args)
            xb_dummy = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            v_ar = tr_ar.step(xb_dummy, xb_dummy, real_b_hf=xb_dummy)
            self.assertTrue(math.isfinite(v_ar["ar12"]))

            # BUG-W51-01: Verify reticle bar on 10X over clean 4X glass is masked before Tail-SQUIRREL / L1
            sr_tr2.it = 1  # active G step (past burnin=1)
            x4_clean = torch.full((1, 3, 32, 32), 0.40)  # clean gray 4X glass
            y10_ret = torch.full((1, 3, 80, 80), 0.40)
            y10_ret[:, :, 16:64, 34:46] = -0.95  # giant black 10X reticle bar on clean glass!
            mt_ret = torch.ones(1, 1, 80, 80)
            mt_ret[:, :, :, 20:60] = 0.0
            mg_ret = 1.0 - mt_ret
            v_ret = sr_tr2.step({"x4": x4_clean, "y10": y10_ret, "m_tissue": mt_ret, "m_glass": mg_ret})
            self.assertTrue(math.isfinite(v_ret["tail_sq"]))
            self.assertLess(v_ret["sq_tail_od"], 1.5)

    def test_distill_fp16_webgpu_dark_fold_and_glare_stability(self) -> None:
        # 1) RED reproduction: legacy unbounded quadratic SimpleGate (u * v) explodes to NaN in FP16
        #    on a dark tissue fold abutting the y=0 border (exact Row 5 Col 3 failure mode!).
        torch.manual_seed(0)
        legacy = RepAttoHE(gate_mode="simple", act_clamp=0.0, bn_eps=1e-5).eval()
        with torch.no_grad():
            for m in legacy.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.running_var.fill_(2e-3)
                    m.weight.fill_(1.2)
                if hasattr(m, "beta") and m.beta is not None:
                    m.beta.fill_(0.5)
        x_fold = torch.full((1, 3, 96, 96), 0.75)
        x_fold[:, :, :32, 24:72] = -0.85
        with torch.no_grad():
            y_legacy_16 = legacy.deploy_fuse().half()(x_fold.half())
        self.assertFalse(bool(torch.isfinite(y_legacy_16).all().item()))

        # 2) GREEN verification: default BoundedGLU + Clip(+-32) + raw_out Clip(+-5) + BN(eps=1e-3)
        #    stays 100% finite, bounded << 65504, and bit-exact after deploy_fuse() in FP32 & pure FP16!
        x_glare = torch.full((1, 3, 68, 72), -0.95)
        x_glare[:, :, 16:48, 20:52] = 1.0
        for cls in (RepAttoHE, MicroHEWebGPU):
            torch.manual_seed(11)
            net = cls().eval()
            self.assertEqual(net.gate_mode, "glu")
            self.assertEqual(net.act_clamp, 32.0)
            self.assertAlmostEqual(net.bn_eps, 1e-3, places=6)

            # Standard deploy_fuse bit-exactness check
            x_std = torch.randn(1, 3, 64, 64).clamp(-1.0, 1.0)
            with torch.no_grad():
                y_pre = net(x_std)
                fused = copy.deepcopy(net).deploy_fuse()
                y_post = fused(x_std)
            self.assertLess(float((y_pre - y_post).abs().max().item()), 1e-4)

            # FP16 WebGPU stress audit across dark border fold, Mie glare checkerboard & non-mod-8 shape
            audit = verify_fp16_stability(net)
            self.assertTrue(audit["fp16_safe"], msg=f"FP16 audit failed for {cls.__name__}: {audit}")
            self.assertEqual(audit["fp16_nonfinite_tensors"], 0)
            self.assertLess(audit["fp16_max_abs_act"], 64.0)
            self.assertLess(audit["fp16_vs_fp32_max_diff"], 0.01)

            # Worst-case pathological BN variance stress (same config that killed legacy SimpleGate)
            stress_net = cls().eval()
            with torch.no_grad():
                for m in stress_net.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.running_var.fill_(2e-3)
                        m.weight.fill_(1.2)
                    if hasattr(m, "beta") and m.beta is not None:
                        m.beta.fill_(0.5)
                fused_stress = stress_net.deploy_fuse().half()
                y16_fold = fused_stress(x_fold.half())
                y16_glare = fused_stress(x_glare.half())
            self.assertTrue(bool(torch.isfinite(y16_fold).all().item()))
            self.assertTrue(bool(torch.isfinite(y16_glare).all().item()))
            self.assertEqual(tuple(y16_glare.shape), (1, 3, 68, 72))

            # Checkpoint roundtrip preserves gate_mode/act_clamp/bn_eps metadata
            with tempfile.TemporaryDirectory(prefix="test_glu_ckpt_") as tmp:
                ckpt_p = Path(tmp) / "fused.pth"
                torch.save(
                    {
                        "arch": fused.arch_name,
                        "is_fused": True,
                        "gate_mode": fused.gate_mode,
                        "act_clamp": fused.act_clamp,
                        "bn_eps": fused.bn_eps,
                        "student_ema": fused.state_dict(),
                    },
                    ckpt_p,
                )
                reloaded = load_student(ckpt_p, device="cpu")
                self.assertEqual(reloaded.gate_mode, "glu")
                self.assertEqual(reloaded.act_clamp, 32.0)
                with torch.no_grad():
                    self.assertLess(float((reloaded(x_std) - y_post).abs().max().item()), 1e-6)

    def test_passive_beer_lambert_mie_glare_and_yellow_green_rim_guard(self) -> None:
        torch.manual_seed(42)
        crit = GICytologyStrayLightLoss(mag="4X", deadzone=0.06)
        h, w = 96, 96
        m_tis = torch.zeros(1, 1, h, w)
        m_tis[:, :, :, 32:] = 1.0
        m_glass = 1.0 - m_tis

        # Realistic passive 4X H&E reference (gray glass ~0.72, purple nuclei, pink stroma, dark-red RBC patch)
        real_01 = torch.full((1, 3, h, w), 0.72)
        real_01[:, 0, :, 32:] = 0.62
        real_01[:, 1, :, 32:] = 0.36
        real_01[:, 2, :, 32:] = 0.68
        # Add dark-red RBC spot (R=0.72, G=0.22, B=0.28): MUST NOT trigger yellow-green rim penalty!
        real_01[:, 0, 20:36, 44:60] = 0.72
        real_01[:, 1, 20:36, 44:60] = 0.22
        real_01[:, 2, 20:36, 44:60] = 0.28
        real_m11 = real_01 * 2.0 - 1.0

        # Corresponding 4X THÔ with a bright yellow-green Mie glare spot inside tissue (Row 5 exact physics!)
        tho_01 = torch.full((1, 3, h, w), 0.72)
        tho_01[:, :, :, 32:] = 0.28
        tho_01[:, 0, 50:72, 54:76] = 0.94  # bright yellow-green Mie glare spot
        tho_01[:, 1, 50:72, 54:76] = 0.96
        tho_01[:, 2, 50:72, 54:76] = 0.68
        tho_m11 = tho_01 * 2.0 - 1.0

        # 1) Clean passive H&E (with RBCs): gi_glare_frac == 0.0 and 0.000000 glass grad
        fake_clean = real_m11.clone().detach().requires_grad_(True)
        loss_clean, logs_clean = crit(tho_m11, fake_clean, real_m11, m_tis, m_glass, m_tis, m_glass)
        loss_clean.backward()
        self.assertEqual(logs_clean["gi_glare_frac"], 0.0)
        self.assertEqual(logs_clean["gi_vac_px"], 0.0)  # yellow-green Mie glare excluded from goblet mask!
        self.assertEqual(float(fake_clean.grad[:, :, :, :32].abs().max().item()), 0.0)

        # 2) Blown-out neon white [1,1,1] + yellow-green rim [0.85, 0.94, 0.50] inside tissue!
        fake_glare_01 = real_01.clone()
        fake_glare_01[:, :, 54:68, 58:72] = 1.00  # neon white core
        fake_glare_01[:, 0, 50:54, 54:76] = 0.85  # yellow-green rim
        fake_glare_01[:, 1, 50:54, 54:76] = 0.94
        fake_glare_01[:, 2, 50:54, 54:76] = 0.50
        fake_glare = (fake_glare_01 * 2.0 - 1.0).detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss_glare, logs_glare = crit(tho_m11, fake_glare, real_m11, m_tis, m_glass, m_tis, m_glass)
        loss_glare.backward()
        self.assertTrue(torch.isfinite(loss_glare).item())
        self.assertGreater(float(loss_glare.item()), float(loss_clean.item()) + 0.05)
        self.assertGreater(logs_glare["gi_glare_frac"], 0.02)
        # Strictly 0.000000 gradient on empty glass!
        self.assertEqual(float(fake_glare.grad[:, :, :, :32].abs().max().item()), 0.0)
        # Positive gradient on white glare core -> descent pulls RGB DOWN; negative B grad on yellow rim -> pulls B UP!
        self.assertGreater(float(fake_glare.grad[:, :, 56:66, 60:70].mean().item()), 0.0)
        self.assertGreater(float(fake_glare.grad[:, 1, 50:54, 58:72].mean().item()), 0.0)
        self.assertLess(float(fake_glare.grad[:, 2, 50:54, 58:72].mean().item()), 0.0)

        # 3) BUG-MIE-01 regression: bright-exposure 10X (I_0=0.95, clean crypt lumen=0.945) must have 0% FP!
        crit_10x = GICytologyStrayLightLoss(mag="10X", deadzone=0.06)
        r10_01 = torch.full((1, 3, h, w), 0.95)
        r10_01[:, 0, :, 32:] = 0.72
        r10_01[:, 1, :, 32:] = 0.42
        r10_01[:, 2, :, 32:] = 0.78
        r10_01[:, :, 40:64, 48:72] = 0.945  # clean bright 10X crypt lumen
        r10_m11 = r10_01 * 2.0 - 1.0
        f10 = r10_m11.clone().detach().requires_grad_(True)
        l10, logs10 = crit_10x(tho_m11, f10, r10_m11, m_tis, m_glass, m_tis, m_glass)
        l10.backward()
        self.assertEqual(logs10["gi_glare_frac"], 0.0)
        self.assertEqual(float(f10.grad[:, :, :, :32].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

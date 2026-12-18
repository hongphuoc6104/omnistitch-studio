"""Unit and E2E verification suite for `tools.vs_methods.slot_a` (`@trainer-1`, Slot A).

Verifies:
1. Hard `TEST` split lock (`PermissionError` per `#182`), zero-leakage `vs_bench` dataloader,
   and `3x3` homogeneous `cv2.warpPerspective` alignment (`AGENTS.md` Invariant 1).
2. `PixelLayerNorm2d` cross-tile glass-ratio invariance (`BIGR -> 1.0`), `FP32`-locked CTUMP
   `CalibratedBeerLambertHead` (`CASE-035`, `AGENTS.md` Invariant 4), and strict elimination of
   `1:1` / `1/2` raw encoder skip connections (`CASE-045/046`).
3. Both `BeerLambertUOTCFM` (4-NFE GAN-Free UOT Flow Matching + `SpotDiffusion`) and
   `StegoDCLBeerLambert` (1-NFE Non-Bijective Contrastive Physics GAN), `PostHocEMAManager`
   (Karras et al. CVPR 2024), and `SlotALossSuite` detached `pair_iou` gate (`CASE-042/043`).
4. All 7 clinical veto gates `G1..G7` (`CTU_P-EVAL v1.0`), catching dry-tissue tinting (`G1`)
   and diagonal Turing zebra stripes (`G2`, `#39`).
5. Two-phase atomic checkpoint rotation into `shared_runs/<job_id>/` (`last`/`prev`/`best` +
   `.sha256.json`), corruption fallback (`last -> prev`, `CASE-020/032`), deterministic Colab
   queue packaging (`0` `/tmp` bytes, `#29`), and E2E `run_slot_a_training` + resume + VAL panel.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import unittest

import cv2
import numpy as np
from PIL import Image
import tifffile
import torch
import torch.nn as nn

from tools.vs_bench import (
    WORKSPACE_ROOT,
    anonymize_patient_id,
    compute_edge_corr_with_input,
    compute_he_stain_and_glass_diagnostics,
    infer,
)
from tools.vs_methods.slot_a import (
    AtomicRunCheckpointer,
    BeerLambertUOTCFM,
    BlurPoolDownsample,
    CalibratedBeerLambertHead,
    FreeODPatchNCEHeads,
    FrozenOpenPathologyTeacher,
    MultiScaleSpectralPatchD,
    PixelLayerNorm2d,
    PostHocEMAManager,
    SlotADataConfig,
    SlotAJobSpec,
    SlotALossSuite,
    SlotATrainConfig,
    StegoDCLBeerLambert,
    TargetEncoderAndStegoQS,
    TimeBudgetGuard,
    UnshackledFreeODCUT,
    UpsampleBlurConv,
    apply_nuclear_cytoplasmic_steric_exclusion,
    build_and_submit_slot_a_job,
    build_slot_a_dataloaders,
    build_slot_a_model,
    compute_config_fingerprint,
    compute_serial_fuot_wavelet_loss,
    compute_tiled_seam_metrics,
    deconvolve_ctump_od,
    evaluate_7_clinical_gates,
    extract_gland_conditioning_4ch,
    infer_spot_diffusion_fullfov,
    run_slot_a_training,
    simulate_stain_blind_dry_tho_fp32,
)


TEST_SCRATCH_DIR = (
    WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_a" / ".test_slot_a_tmp"
)


def _make_unstained_fov(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Create synthetic 1:1 unstained brightfield RGB `[0, 1]` with crypts, dry grit & glass."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    glands = 0.58 + 0.16 * np.sin(2.0 * np.pi * 4.0 * yy) * np.cos(2.0 * np.pi * 4.0 * xx)
    grit = 0.08 * np.sin(2.0 * np.pi * 30.0 * (xx - 0.4 * yy)) + rng.normal(0.0, 0.015, (h, w)).astype(np.float32)
    lum = np.clip(glands + grit, 0.20, 0.90)
    rgb = np.stack([lum * 0.97, lum * 0.99, lum * 0.95], axis=-1)

    canvas = np.full((h, w, 3), 0.966, dtype=np.float32)
    y0, y1 = h // 8, (7 * h) // 8
    x0, x1 = w // 8, (7 * w) // 8
    canvas[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
    return canvas


def _make_ctump_he_fov(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Create synthetic CTUMP H&E RGB `[0, 1]` generated strictly inside the CTUMP Beer-Lambert cone."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    c_h = np.zeros((h, w), dtype=np.float32)
    c_e = np.clip(0.55 + 0.14 * np.sin(2.0 * np.pi * 3.0 * yy) + rng.normal(0.0, 0.03, (h, w)), 0.25, 0.95).astype(
        np.float32
    )

    yp, xp = np.ogrid[:h, :w]
    n_nuc = max(28, (h * w) // 180)
    cy_list = rng.uniform(10.0, h - 10.0, size=n_nuc)
    cx_list = rng.uniform(10.0, w - 10.0, size=n_nuc)
    sigma_list = rng.uniform(1.8, 2.6, size=n_nuc)
    for cy_p, cx_p, sig in zip(cy_list, cx_list, sigma_list):
        r2 = (yp - cy_p) ** 2 + (xp - cx_p) ** 2
        blob = np.exp(-r2 / (2.0 * sig * sig)).astype(np.float32)
        c_h = np.maximum(c_h, 0.72 * blob)
        c_e = c_e * (1.0 - 0.65 * blob)

    # Open white glandular crypt lumens with smooth Airy PSF optical rolloff
    for ly, lx in ((0.36, 0.42), (0.64, 0.58)):
        lum_w = np.clip((0.016 - ((yy - ly) ** 2 + (xx - lx) ** 2)) / 0.006, 0.0, 1.0).astype(np.float32)
        c_h *= 1.0 - lum_w
        c_e *= 1.0 - lum_w

    # Smooth optical Airy PSF (~1.1 px at 10X NA=0.25) & slightly offset exterior glass border
    c_h = cv2.GaussianBlur(c_h, (5, 5), 1.15)
    c_e = cv2.GaussianBlur(c_e, (5, 5), 1.15)
    y0, y1 = h // 8 + 2, (7 * h) // 8 - 2
    x0, x1 = w // 8 + 2, (7 * w) // 8 - 2
    tissue_env = np.zeros((h, w), dtype=np.float32)
    tissue_env[y0:y1, x0:x1] = 1.0
    tissue_env = cv2.GaussianBlur(tissue_env, (7, 7), 1.8)
    c_h *= tissue_env
    c_e *= tissue_env
    glass = tissue_env < 0.05

    head = CalibratedBeerLambertHead(mag="10X", allow_pigment_residual=False)
    ch_t = torch.from_numpy(c_h).view(1, 1, h, w)
    ce_t = torch.from_numpy(c_e).view(1, 1, h, w)
    mg_t = torch.from_numpy(glass.astype(np.float32)).view(1, 1, h, w)
    with torch.no_grad():
        m11 = head.synthesize_from_conc(ch_t, ce_t, m_glass=mg_t)
    rgb_01 = ((m11[0].permute(1, 2, 0).numpy() + 1.0) * 0.5).clip(0.0, 1.0)
    return rgb_01.astype(np.float32)


def _write_tif(path: Path, rgb_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    tifffile.imwrite(str(path), u8, photometric="rgb")


class TestSlotAVirtualStaining(unittest.TestCase):
    """End-to-end verification of `omnistitch-studio/tools/vs_methods/slot_a/`."""

    def setUp(self) -> None:
        if TEST_SCRATCH_DIR.exists():
            shutil.rmtree(TEST_SCRATCH_DIR)
        TEST_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if TEST_SCRATCH_DIR.exists():
            shutil.rmtree(TEST_SCRATCH_DIR)

    def _build_synthetic_cohort(self) -> tuple[Path, Path]:
        data_root = TEST_SCRATCH_DIR / "clinical_data"
        p_tr1, p_tr2, p_val, p_test = "5101", "5102", "5201", "5301"
        h_tr1 = anonymize_patient_id(p_tr1)
        h_tr2 = anonymize_patient_id(p_tr2)
        h_val = anonymize_patient_id(p_val)
        h_test = anonymize_patient_id(p_test)

        manifest_p = TEST_SCRATCH_DIR / "manifest.json"
        manifest_p.write_text(
            json.dumps(
                {
                    "schema_version": "slot_a_test_v1",
                    "split_seed": 2026,
                    "hash_algo": "sha256_12",
                    "splits": {
                        "train": [h_tr1, h_tr2],
                        "val": [h_val],
                        "test": [h_test],
                    },
                }
            ),
            encoding="utf-8",
        )

        for idx, code in enumerate((p_tr1, p_tr2, p_val, p_test)):
            tho = _make_unstained_fov(160, 160, seed=10 + idx)
            he = _make_ctump_he_fov(160, 160, seed=30 + idx)
            H_shift = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            he_shifted = cv2.warpPerspective(
                he, H_shift, (160, 160), borderMode=cv2.BORDER_CONSTANT, borderValue=(0.968, 0.966, 0.972)
            )
            _write_tif(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_THO_A" / "0001.tif", tho)
            _write_tif(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_A" / "0001.tif", he_shifted)
        return data_root / "10X", manifest_p

    def test_hard_test_split_lock_and_dataloader_3x3(self) -> None:
        mag_root, manifest_p = self._build_synthetic_cohort()
        cfg = SlotADataConfig(
            data_roots=(mag_root,),
            manifest_path=manifest_p,
            magnification="10X",
            patch_size=96,
            batch_size=2,
            num_workers=0,
            unpaired_ratio=0.5,
        )
        # `#182`: Touching TEST without explicit coordinator unlock MUST raise PermissionError
        with self.assertRaises(PermissionError):
            build_slot_a_dataloaders(cfg, split="test", coordinator_test_unlock=False)

        train_bundle = build_slot_a_dataloaders(cfg, split="train", coordinator_test_unlock=False)
        batch = next(iter(train_bundle["loader"]))
        self.assertEqual(tuple(batch["unstained"].shape), (2, 3, 96, 96))
        self.assertEqual(tuple(batch["he"].shape), (2, 3, 96, 96))
        self.assertEqual(tuple(batch["transform_3x3"].shape), (2, 3, 3))
        self.assertTrue(bool(torch.isfinite(batch["unstained"]).all().item()))
        self.assertTrue(bool(torch.isfinite(batch["he"]).all().item()))

    def test_pixel_layernorm_beer_lambert_fp32_and_zero_shallow_skip(self) -> None:
        # 1. PixelLayerNorm2d must be 100% invariant to surrounding tile glass ratio (#39)
        pln = PixelLayerNorm2d(16)
        feat_tissue = torch.randn(1, 16, 32, 32)
        feat_glass_heavy = feat_tissue.clone()
        feat_glass_heavy[:, :, 8:, :] = 5.0  # 75% bright glass shift
        out_a = pln(feat_tissue)[:, :, :8, :]
        out_b = pln(feat_glass_heavy)[:, :, :8, :]
        self.assertLess(float((out_a - out_b).abs().max().item()), 1e-5)

        # 1b. #211/#213 Regression Guard: 100%-dense dark mucosa crop (lum_raw=0.42, zero glass)
        # must NEVER trigger m_lumen_clean or zero out tau_gate!
        dark_core_01 = torch.full((1, 3, 96, 96), 0.42, dtype=torch.float32)
        dark_core_m11 = dark_core_01 * 2.0 - 1.0
        cond_dark = extract_gland_conditioning_4ch(
            dark_core_m11,
            m_glass=torch.zeros((1, 1, 96, 96)),
            m_tissue=torch.ones((1, 1, 96, 96)),
            mag="4X",
        )
        self.assertLess(float(cond_dark["m_lumen_clean"].max().item()), 0.02)
        self.assertGreater(float(cond_dark["tau_gate"].min().item()), 0.98)

        # 1c. [VÁ A2-1] Intraluminal high-variance debris inside a closed tissue ring must NOT be masked as m_glass or m_lumen_clean
        debris_fov_01 = torch.full((1, 3, 96, 96), 0.96, dtype=torch.float32)  # exterior glass
        debris_fov_01[:, :, 16:80, 16:80] = 0.50  # closed mucosal ring
        debris_fov_01[:, :, 36:60, 36:60] = 0.86  # bright lumen cavity
        debris_fov_01[:, :, 44:52:2, 44:52:2] = 0.62  # high-scattering necrotic debris (sd_5 > 0.05)
        mt_ring = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
        mt_ring[:, :, 16:80, 16:80] = 1.0
        mt_ring[:, :, 44:52, 44:52] = 0.0  # 8x8 cavity (< 9x9 closing kernel) where raw mg = 1.0
        mg_ring = 1.0 - mt_ring
        cond_deb = extract_gland_conditioning_4ch(
            debris_fov_01 * 2.0 - 1.0, m_glass=mg_ring, m_tissue=mt_ring, mag="4X"
        )
        self.assertGreater(float(cond_deb["m_glass"][:, :, 4, 4].mean().item()), 0.95)  # exterior glass stays locked
        self.assertLess(float(cond_deb["m_glass"][:, :, 46:50, 46:50].mean().item()), 0.25)  # debris protected from glass zeroing
        self.assertGreater(float(cond_deb["tau_gate"][:, :, 46:50, 46:50].mean().item()), 0.70)

        # 1d. [VÁ A2-2 / M1.a-b] Locked CTUMP vectors (max_angle_deg=0.0) & FP32 Nuclear-Cytoplasmic Steric Exclusion
        conc_raw = torch.tensor([[[[0.05, 1.05]]], [[[0.45, 0.45]]]], dtype=torch.float32).permute(1, 0, 2, 3)
        conc_eff = apply_nuclear_cytoplasmic_steric_exclusion(conc_raw)
        self.assertLess(float(conc_eff[0, 0, 0, 0].item()), 0.015)  # stromal C_H haze suppressed
        self.assertLessEqual(float((conc_eff[0, 1, 0, 1] / conc_eff[0, 0, 0, 1]).item()), 0.08)  # nuclear apex pure v_H

        # 2. Deconvolve + CalibratedBeerLambertHead round-trip in FP32 even under BF16 autocast (CASE-035)
        he_np = _make_ctump_he_fov(96, 96, seed=7)
        he_01 = torch.from_numpy(he_np).permute(2, 0, 1).unsqueeze(0)
        head = CalibratedBeerLambertHead(mag="10X", allow_pigment_residual=False)
        self.assertEqual(head.max_angle_deg, 0.0)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            ch, ce = deconvolve_ctump_od(he_01, mag="10X")
            rec_m11 = head.synthesize_from_conc(ch, ce)
        self.assertEqual(rec_m11.dtype, torch.float32)
        rec_01 = (rec_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        self.assertLess(float((rec_01 - he_01).abs().mean().item()), 0.03)

        # 3. All models (including Pivot P2 `free_od_cut`) must contain ZERO InstanceNorm2d / BatchNorm2d / ConvTranspose2d and reject 1px grit
        for m_name in ("uot_cfm", "stego_dcl", "free_od_cut"):
            net = build_slot_a_model(m_name, mag="10X", base_ch=16, use_checkpoint=True)
            bad_norms = [
                m for m in net.modules() if isinstance(m, (nn.InstanceNorm2d, nn.BatchNorm2d, nn.ConvTranspose2d))
            ]
            self.assertEqual(len(bad_norms), 0, f"{m_name} must not contain InstanceNorm2d, BatchNorm2d, or ConvTranspose2d")

            # Inject harsh 1-px checkerboard dry-scatter grit onto input
            x_base = torch.from_numpy(_make_unstained_fov(96, 96, seed=3)).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            checker = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
            checker[:, :, ::2, ::2] = 0.35
            checker[:, :, 1::2, 1::2] = 0.35
            checker[:, :, ::2, 1::2] = -0.35
            checker[:, :, 1::2, ::2] = -0.35
            x_grit = (x_base + checker).clamp(-1.0, 1.0)

            with torch.no_grad():
                net.eval()
                y_out = net(x_grit, deterministic=True)
            self.assertEqual(tuple(y_out.shape), (1, 3, 96, 96))
            edge_stats = compute_edge_corr_with_input((y_out + 1.0) * 0.5, (x_grit + 1.0) * 0.5)
            self.assertLessEqual(
                abs(edge_stats["edge_corr_with_input"]),
                0.35,
                f"{m_name} leaked 1:1 dry scattering grit ({edge_stats})",
            )

            # Universal tiled inference compatibility (`vs_bench.infer` + `SpotDiffusion`)
            fov_u8 = np.clip(_make_unstained_fov(160, 192, seed=5) * 255.0, 0, 255).astype(np.uint8)
            tiled_out = infer(net, fov_u8, tile_size=96, overlap=32, blend_space="od", seed_spatial_noise=True)
            self.assertEqual(tiled_out.shape, fov_u8.shape)
            self.assertEqual(tiled_out.dtype, np.uint8)
            spot_out = infer_spot_diffusion_fullfov(net, fov_u8, tile_size=96, nfe=2)
            self.assertEqual(spot_out.shape, fov_u8.shape)

    def test_posthoc_ema_and_loss_suite_detached_gate(self) -> None:
        net = build_slot_a_model("uot_cfm", mag="10X", base_ch=16)
        assert isinstance(net, BeerLambertUOTCFM)
        ema_mgr = PostHocEMAManager(net, max_decay=0.99)
        snaps = []
        for step in (10, 20, 30):
            for p in net.parameters():
                p.data.add_(0.01)
            decay = ema_mgr.update(net, step=step)
            self.assertGreater(decay, 0.0)
            snaps.append(ema_mgr.save_lightweight_snapshot(TEST_SCRATCH_DIR / "snaps", step=step, max_keep=4))

        ph_sd = ema_mgr.synthesize_posthoc_ema(snaps, gamma_target=8.0)
        self.assertEqual(set(ph_sd.keys()), set(net.state_dict().keys()))
        self.assertTrue(all(bool(torch.isfinite(v).all().item()) for v in ph_sd.values()))

        # Verify detached pair_iou confidence gate (CASE-042 / CASE-043)
        p_01 = torch.rand(2, 3, 64, 64, requires_grad=True)
        t_01 = torch.rand(2, 3, 64, 64)
        iou_var = torch.tensor([0.30, 0.72], dtype=torch.float32, requires_grad=True)
        serial_loss = compute_serial_fuot_wavelet_loss(p_01, t_01, pair_iou=iou_var)
        serial_loss.backward()
        self.assertIsNotNone(p_01.grad)
        self.assertTrue(iou_var.grad is None or float(iou_var.grad.abs().max().item()) == 0.0)

        # Verify Stego-DCL G & D loss suite (Lazy R1 + LeCam-EMA in FP32)
        teacher = FrozenOpenPathologyTeacher(backend="lunit_bt_rn50", allow_download=False, device="cpu")
        teacher.train(True)  # Must remain frozen in eval() despite .train(True) call (CASE-041)
        self.assertFalse(teacher.training)

        suite = SlotALossSuite(teacher=teacher, mag="10X")
        g_net = StegoDCLBeerLambert(mag="10X", base_ch=16)
        qs_net = TargetEncoderAndStegoQS(mag="10X", base_ch=16)
        d_net = MultiScaleSpectralPatchD(in_channels=3, base_ch=16)
        x_in = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        y_in = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
        aux = g_net.forward_with_aux(x_in)
        nce = qs_net.compute_dcl_stego_qs_loss(aux["feat_1_4"], aux["feat_1_8"], aux["he_m11"], y_in, 0.5)
        lg, _ = suite.compute_stego_dcl_g_step_loss(
            d_fake_logits=d_net(aux["he_m11"]),
            nce_loss=nce,
            c_h_pred=aux["c_h"],
            c_e_pred=aux["c_e"],
            pred_01=(aux["he_m11"] + 1.0) * 0.5,
            target_01=(y_in + 1.0) * 0.5,
            m_tissue=aux["m_tissue"],
            m_glass=aux["m_glass"],
            m_lumen_clean=aux["m_lumen_clean"],
            pair_iou=torch.tensor([0.6, 0.0]),
        )
        self.assertTrue(bool(torch.isfinite(lg).all().item()))
        ld, _ = suite.compute_stego_dcl_d_step_loss(d_net, y_in, aux["he_m11"].detach(), step=16, r1_every=16)
        self.assertTrue(bool(torch.isfinite(ld).all().item()))

        # Verify Pivot P2 UnshackledFreeODCUT + 5-ch PatchGAN + stain-blind #310.3 anchor forward & backward loss
        p2_net = UnshackledFreeODCUT(mag="4X", base_ch=16, n_blocks=4)
        p2_nce = FreeODPatchNCEHeads(feature_dims=p2_net.feature_dims, proj_dim=32)
        d5_net = MultiScaleSpectralPatchD(in_channels=5, base_ch=16, num_scales=3, use_pixel_ln=True)
        aux_p2 = p2_net.forward_with_aux(x_in)
        feats_fk = p2_net.encode_features(aux_p2["he_m11"])
        y_01 = (y_in + 1.0) * 0.5
        ch_gt_t, ce_gt_t = deconvolve_ctump_od(y_01, mag="4X")
        x_syn_in = simulate_stain_blind_dry_tho_fp32(ch_gt_t, ce_gt_t, torch.ones_like(ch_gt_t), mag="4X")
        aux_syn = p2_net.forward_with_aux(x_syn_in)
        aux_idt = p2_net.forward_with_aux(y_in)
        feats_idt = p2_net.encode_features(aux_idt["he_m11"])
        nce_x = p2_nce.compute_multiscale_nce(feats_fk, aux_p2["feats_src"], num_patches=16)
        nce_y = p2_nce.compute_multiscale_nce(feats_idt, aux_idt["feats_src"], num_patches=16)
        fake_5ch = torch.cat([aux_p2["he_m11"], aux_p2["c_h"], aux_p2["c_e"]], dim=1)
        real_5ch = torch.cat([y_in, ch_gt_t, ce_gt_t], dim=1)
        lg_p2, _ = suite.compute_free_od_cut_g_step_loss(
            d_fake_logits=d5_net(fake_5ch),
            nce_x_loss=nce_x,
            nce_y_loss=nce_y,
            c_h_pred=aux_p2["c_h"],
            c_e_pred=aux_p2["c_e"],
            c_h_syn=aux_syn["c_h"],
            c_e_syn=aux_syn["c_e"],
            pred_syn_01=aux_syn["rgb_01"],
            ch_gt=ch_gt_t,
            ce_gt=ce_gt_t,
            pred_01=aux_p2["rgb_01"],
            x_raw_01=aux_p2["x_raw_01"],
            target_clean_01=y_01,
            m_tissue_pred=aux_p2["m_tissue"],
            m_glass_ext=aux_p2["m_glass"],
            pair_iou=torch.tensor([0.6, 0.0]),
        )
        lg_p2.backward()
        self.assertTrue(bool(torch.isfinite(lg_p2).all().item()))
        ld_p2, _ = suite.compute_free_od_cut_d_step_loss(d5_net, real_5ch, fake_5ch.detach(), step=16, r1_every=16)
        self.assertTrue(bool(torch.isfinite(ld_p2).all().item()))

    def test_clinical_7_gates_catch_tinting_and_turing_zebra_stripes(self) -> None:
        xin = torch.from_numpy(_make_unstained_fov(160, 160, seed=1)).permute(2, 0, 1).unsqueeze(0)
        good_he = torch.from_numpy(_make_ctump_he_fov(160, 160, seed=2)).permute(2, 0, 1).unsqueeze(0)

        good_metrics = {
            **compute_edge_corr_with_input(good_he, xin),
            **compute_he_stain_and_glass_diagnostics(good_he, unstained_01=xin),
            "stain_angle_h_deg": 3.2,
            "stain_angle_e_deg": 2.8,
            "kid_pathology_mean": 0.04,
            "histofid_floor_ratio_pathology": 1.35,
            "w1_c_h": 0.05,
            "w1_c_e": 0.06,
            "dists_pathology": 0.22,
        }
        # Preserve macro gland envelope coherence on valid sample
        good_metrics["macro_corr_with_input"] = 0.82
        g_good = evaluate_7_clinical_gates(
            good_metrics,
            mag="10X",
            seam_metrics={"bigr": 1.04, "oce_od_shift": 0.010},
            morph_aqua_metrics={"nuc_circularity_median": 0.78, "nuc_density_rel_err": 0.08, "aqua_drift": 0.03},
        )
        self.assertTrue(g_good["all_hard_veto_pass"], f"Valid H&E should pass hard vetoes: {g_good}")
        self.assertLess(g_good["j_rank_score"], 50.0)

        # 1. Raw tinted dry-scatter LUT must fail Gate G1
        tinted = torch.cat([xin[:, 0:1], xin[:, 1:2] * 0.65, xin[:, 2:3] * 0.85], dim=1)
        tint_m = {**good_metrics, **compute_edge_corr_with_input(tinted, xin)}
        g_tint = evaluate_7_clinical_gates(tint_m, mag="10X")
        self.assertFalse(g_tint["all_hard_veto_pass"])
        self.assertIn("G1", g_tint["failed_veto_gates"])

        # 2. Diagonal periodic Turing zebra stripes (#39, HistoSynth v9 Ep4) must fail Gate G2
        yy, xx = np.meshgrid(np.arange(160, dtype=np.float32), np.arange(160, dtype=np.float32), indexing="ij")
        stripes = 0.5 + 0.35 * np.sin(2.0 * np.pi * (xx + yy) / 7.0)
        zebra = np.stack([stripes * 0.85, stripes * 0.45, stripes * 0.75], axis=-1)
        zebra_t = torch.from_numpy(zebra).permute(2, 0, 1).unsqueeze(0).float()
        zebra_m = {**good_metrics, **compute_he_stain_and_glass_diagnostics(zebra_t, unstained_01=None)}
        g_zebra = evaluate_7_clinical_gates(zebra_m, mag="10X")
        self.assertFalse(g_zebra["all_hard_veto_pass"])
        self.assertIn("G2", g_zebra["failed_veto_gates"])

        # 3. Seamless tiled OD seam metrics (Gate G6)
        net = build_slot_a_model("uot_cfm", mag="10X", base_ch=16)
        seam_d = compute_tiled_seam_metrics(net, _make_unstained_fov(160, 160, seed=9), tile_size=96, overlap=32)
        self.assertIn("bigr", seam_d)
        self.assertIn("oce_od_shift", seam_d)
        self.assertTrue(np.isfinite(seam_d["bigr"]))

    def test_atomic_checkpoint_failover_resume_and_e2e_training(self) -> None:
        # 1. Atomic checkpoint rotation + corruption fallback (`last` -> `prev`, CASE-020/032)
        fp = compute_config_fingerprint({"method": "uot_cfm", "mag": "10X"}, manifest_sha256="abc123")
        ckpter = AtomicRunCheckpointer(
            job_id="test_job_a",
            local_work_dir=TEST_SCRATCH_DIR / "local_wk",
            shared_run_dir=TEST_SCRATCH_DIR / "shared_runs" / "test_job_a",
        )
        ckpter.save_checkpoint({"global_step": 10, "config_fingerprint": fp, "val": 1}, step=10, epoch=1, is_best=True)
        ckpter.save_checkpoint({"global_step": 20, "config_fingerprint": fp, "val": 2}, step=20, epoch=2, is_best=False)

        last_p = TEST_SCRATCH_DIR / "shared_runs" / "test_job_a" / "checkpoints" / "last_checkpoint.pth"
        prev_p = TEST_SCRATCH_DIR / "shared_runs" / "test_job_a" / "checkpoints" / "prev_checkpoint.pth"
        best_p = TEST_SCRATCH_DIR / "shared_runs" / "test_job_a" / "checkpoints" / "best_checkpoint.pth"
        self.assertTrue(last_p.is_file() and prev_p.is_file() and best_p.is_file())
        self.assertTrue(last_p.with_name("last_checkpoint.pth.sha256.json").is_file())

        # Corrupt `last_checkpoint.pth` to simulate interrupted Drive write; must fallback to `prev` (step 10)
        last_p.write_bytes(b"corrupted_partial_bytes")
        recovered = ckpter.find_and_load_resume_checkpoint(expected_fingerprint=fp)
        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertEqual(int(recovered["global_step"]), 10)

        guard = TimeBudgetGuard(total_budget_s=1000.0, min_eval_reserve_s=200.0)
        self.assertFalse(guard.should_stop_training())
        self.assertGreater(guard.remaining_train_s(), 500.0)

        # 2. Deterministic dry-run Colab Drive queue bundle (`0` `/tmp` writes, #29)
        spec = SlotAJobSpec(job_id="slot_a_dryrun_test", method_name="uot_cfm", magnification="10X", smoke_test=True)
        pkg_info = build_and_submit_slot_a_job(spec, dry_run=True)
        self.assertTrue(pkg_info["dry_run"])
        self.assertEqual(len(pkg_info["bundle"]["sha256"]), 64)
        self.assertIn("shared_runs/slot_a_dryrun_test", pkg_info["queue_payload"]["run_drive_dir"])

        # 3. E2E mini-training -> VAL evaluation + panel + atomic ckpt -> seamless resume!
        mag_root, manifest_p = self._build_synthetic_cohort()
        run_shared = TEST_SCRATCH_DIR / "shared_runs" / "e2e_uot"
        log_md = TEST_SCRATCH_DIR / "LOG.md"
        t_cfg = SlotATrainConfig(
            job_id="e2e_uot",
            method_name="uot_cfm",
            magnification="10X",
            data_roots=(str(mag_root),),
            manifest_path=str(manifest_p),
            local_work_dir=str(TEST_SCRATCH_DIR / "e2e_work"),
            shared_run_dir=str(run_shared),
            log_md_path=str(log_md),
            patch_size=96,
            batch_size=2,
            grad_accum_steps=1,
            auto_scale_hardware=False,
            base_ch=16,
            max_steps=2,
            warmup_steps=1,
            amp_dtype="fp32",
            use_checkpoint=True,
            eval_every=2,
            early_vision_steps=(),
            ckpt_every=1,
            ema_snapshot_every=1,
            max_val_slides=2,
            val_tile_size=96,
            allow_download=False,
            num_workers=0,
            device="cpu",
        )
        sum1 = run_slot_a_training(t_cfg)
        self.assertEqual(sum1["final_step"], 2)
        self.assertGreaterEqual(sum1["validation_evaluations"], 1)
        self.assertTrue((run_shared / "COMPLETED.json").is_file())
        self.assertTrue((run_shared / "framework_probe.json").is_file())
        panels = list((run_shared / "panels").glob("*.png"))
        self.assertGreaterEqual(len(panels), 1)
        with Image.open(panels[0]) as im:
            self.assertGreater(im.size[0], 96)
            self.assertGreater(im.size[1], 64)
        self.assertTrue(log_md.is_file())
        # Verify Full-FOV VAL predictions + manifest.json exported for @judge (#241/#242/#254)
        pred_pngs = list((run_shared / "val_preds" / "step_000002").glob("*.png"))
        self.assertGreaterEqual(len(pred_pngs), 1)
        self.assertTrue((run_shared / "val_preds" / "step_000002" / "manifest.json").is_file())

        # Resume to step 3 and confirm continuation from checkpoint step 2
        t_cfg.max_steps = 3
        t_cfg.eval_every = 3
        sum2 = run_slot_a_training(t_cfg)
        self.assertEqual(sum2["final_step"], 3)

    def test_pivot_p2_unshackled_free_od_cut_e2e_and_no_rgb_shortcut(self) -> None:
        # 1. Verify UnshackledFreeODCUT invariants (BlurPoolDownsample + UpsampleBlurConv, 0 ConvTranspose2d, 9x ConvNeXtPixelLNBlock)
        p2 = build_slot_a_model("free_od_cut", mag="4X", base_ch=16)
        self.assertIsInstance(p2, UnshackledFreeODCUT)
        self.assertIsInstance(p2.down_1_2, BlurPoolDownsample)
        self.assertIsInstance(p2.down_1_4, BlurPoolDownsample)
        self.assertIsInstance(p2.up_1_2, UpsampleBlurConv)
        self.assertIsInstance(p2.up_1_1, UpsampleBlurConv)
        self.assertEqual(len(p2.blocks), 9)
        for mod in p2.modules():
            self.assertNotIsInstance(mod, (nn.InstanceNorm2d, nn.BatchNorm2d, nn.ConvTranspose2d))

        # 2. Verify biopsy-hull exterior-only glass mask (15x15->31x31 closing) resists sensor noise on exterior glass
        #    while leaving interior crypt cavity (< 1,600 px^2) & goblet vacuoles 100% unpunched!
        gen_g = torch.Generator(device="cpu").manual_seed(2026)
        glass_noise = 0.008 * torch.randn((1, 3, 96, 96), generator=gen_g, dtype=torch.float32)
        fov_01 = (torch.full((1, 3, 96, 96), 0.78, dtype=torch.float32) + glass_noise).clamp(0.0, 1.0)
        fov_01[:, :, 16:80, 16:80] = 0.52  # closed biopsy fragment
        fov_01[:, :, 38:58, 38:58] = 0.74  # 20x20 (400 px^2) interior crypt lumen / goblet ring
        mt_ring = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
        mt_ring[:, :, 16:80, 16:80] = 1.0
        mt_ring[:, :, 38:58, 38:58] = 0.0
        mg_ring = 1.0 - mt_ring
        aux = p2.forward_with_aux(fov_01 * 2.0 - 1.0, m_glass=mg_ring, m_tissue=mt_ring, deterministic=True)
        self.assertGreater(float(aux["m_glass"][:, :, 3, 3].mean().item()), 0.92)  # noisy exterior slide glass locked!
        self.assertLess(float(aux["m_glass"][:, :, 44:52, 44:52].mean().item()), 0.05)  # interior crypt lumen 100% free!
        # Exterior corner pixel must equal exact CTUMP_SLIDE_I0 = (0.968, 0.966, 0.972)
        ext_rgb = aux["rgb_01"][0, :, 2, 2]
        self.assertLess(float((ext_rgb - torch.tensor([0.968, 0.966, 0.972])).abs().max().item()), 0.005)

        # 3. Verify strictly decoupled achromatic x_gray PR-DegradNet (#310.3 Note 3: R==G==B, 8-bit barrier, 0 shared NCE features)
        ch_gt = torch.full((1, 1, 32, 32), 0.62, dtype=torch.float32)
        ce_gt = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        hull = torch.ones((1, 1, 32, 32), dtype=torch.float32)
        x_syn = simulate_stain_blind_dry_tho_fp32(ch_gt, ce_gt, hull, mag="4X", randomize=False)
        self.assertEqual(float((x_syn[:, 0] - x_syn[:, 1]).abs().max().item()), 0.0)
        self.assertEqual(float((x_syn[:, 1] - x_syn[:, 2]).abs().max().item()), 0.0)
        x_syn_255 = (x_syn * 0.5 + 0.5) * 255.0
        self.assertLess(float((x_syn_255 - torch.round(x_syn_255)).abs().max().item()), 1e-4)
        aux_decoupled = p2.forward_with_aux(x_syn, m_glass=1.0 - hull, m_tissue=hull, return_src_feats=False)
        self.assertNotIn("feats_src", aux_decoupled)

        # 3b. Verify 1/2-scale (0.16x) + 1/4-scale (0.84x) Weighted PatchNCE exact weighting (Pivot P2 v2.1)
        nce_h = FreeODPatchNCEHeads(feature_dims=p2.feature_dims, proj_dim=16)
        fq = [torch.randn(1, d, s, s) for d, s in zip(p2.feature_dims, (64, 32, 16, 16, 16))]
        fk = [t.clone() for t in fq]
        torch.manual_seed(2026)
        nce_default = nce_h.compute_multiscale_nce(fq, fk, mag="4X", num_patches=16)
        torch.manual_seed(2026)
        nce_explicit = nce_h.compute_multiscale_nce(
            fq, fk, layer_weights=(0.0, 0.16, 0.28, 0.28, 0.28), mag="4X", num_patches=16
        )
        self.assertAlmostEqual(float(nce_default.item()), float(nce_explicit.item()), places=6)

        # 3c. Verify Zero-Pinned Shifted Softplus in FreeCTUMPODHead reaches exact 0.0000 with non-vanishing gradient
        feat_zero = torch.full((1, 16, 8, 8), -3.0, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            p2.od_head.net[-1].weight.zero_()
            p2.od_head.net[-1].bias[:2].fill_(-1.8)
        _, rgb_z, ch_z, ce_z = p2.od_head(feat_zero, m_ext_glass=torch.zeros((1, 1, 8, 8)))
        self.assertEqual(float(ch_z.max().item()), 0.0)
        self.assertEqual(float(ce_z.max().item()), 0.0)
        self.assertLess(float((rgb_z[0, :, 0, 0] - torch.tensor([0.968, 0.966, 0.972])).abs().max().item()), 1e-4)
        # Rebuild fresh p2 for E2E training below
        p2 = build_slot_a_model("free_od_cut", mag="4X", base_ch=16)

        # 4. E2E mini-training + 1-step framework probe + 5-ch [RGB, C_H, C_E] PatchGAN + VAL + resume on 4X
        mag_root_10x, manifest_p = self._build_synthetic_cohort()
        mag_root_4x = mag_root_10x.parent / "4X"
        shutil.copytree(mag_root_10x, mag_root_4x)
        run_p2 = TEST_SCRATCH_DIR / "shared_runs" / "e2e_p2"
        p2_cfg = SlotATrainConfig(
            job_id="e2e_p2",
            method_name="free_od_cut",
            magnification="4X",
            data_roots=(str(mag_root_4x),),
            manifest_path=str(manifest_p),
            local_work_dir=str(TEST_SCRATCH_DIR / "e2e_p2_work"),
            shared_run_dir=str(run_p2),
            log_md_path=str(TEST_SCRATCH_DIR / "LOG_P2.md"),
            patch_size=96,
            batch_size=2,
            grad_accum_steps=1,
            auto_scale_hardware=False,
            base_ch=16,
            max_steps=2,
            warmup_steps=1,
            amp_dtype="fp32",
            use_checkpoint=True,
            eval_every=2,
            early_vision_steps=(),
            ckpt_every=1,
            ema_snapshot_every=1,
            max_val_slides=2,
            val_tile_size=96,
            allow_download=False,
            num_workers=0,
            device="cpu",
        )
        s_p2 = run_slot_a_training(p2_cfg)
        self.assertEqual(s_p2["method_family"], "free_od_cut")
        self.assertEqual(s_p2["final_step"], 2)
        self.assertTrue((run_p2 / "COMPLETED.json").is_file())
        self.assertTrue((run_p2 / "framework_probe.json").is_file())
        p2_cfg.max_steps = 3
        p2_cfg.eval_every = 3
        s_p2_res = run_slot_a_training(p2_cfg)
        self.assertEqual(s_p2_res["final_step"], 3)


if __name__ == "__main__":
    unittest.main()

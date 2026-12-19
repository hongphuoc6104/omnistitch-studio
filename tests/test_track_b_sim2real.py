"""Unit and E2E CPU smoke tests for Track B (`track_b_sim2real`).

Verifies all physical invariants, anti-steganography guarantees, 3x3 projective homographies,
exact planar Betti topology, 4-way panoptic hallucination decomposition, patient-cluster
conformal calibration, and end-to-end 2-stage training + `weights_only=True` checkpoint reload
in `<5s` on local CPU with zero warnings.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import tifffile
import torch

# Support execution both standalone in staging/track_b/ AND integrated in trust_histology/tests/.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from trust_histology.track_b_sim2real import losses as _tb_losses  # type: ignore
    from trust_histology.track_b_sim2real import models as _tb_models  # type: ignore
    from trust_histology.track_b_sim2real import optics_sim2real as _tb_optics  # type: ignore
    from trust_histology.track_b_sim2real import trainer as _tb_trainer  # type: ignore
except ImportError:
    from track_b_sim2real import losses as _tb_losses  # type: ignore
    from track_b_sim2real import models as _tb_models  # type: ignore
    from track_b_sim2real import optics_sim2real as _tb_optics  # type: ignore
    from track_b_sim2real import trainer as _tb_trainer  # type: ignore

DifferentiableBettiGlandLoss = _tb_losses.DifferentiableBettiGlandLoss
EvidentialDirichletLoss = _tb_losses.EvidentialDirichletLoss
HeteroscedasticBeerLambertODLoss = _tb_losses.HeteroscedasticBeerLambertODLoss
HoVerNeXtInstanceLoss = _tb_losses.HoVerNeXtInstanceLoss
MATCHTopoConsistencyLoss = _tb_losses.MATCHTopoConsistencyLoss
MultiScale2DChromaticPatchSWDLoss = _tb_losses.MultiScale2DChromaticPatchSWDLoss
MultiViewOverlapEquivarianceLoss = _tb_losses.MultiViewOverlapEquivarianceLoss
PanopticTwoToneChromaticCouplingLoss = _tb_losses.PanopticTwoToneChromaticCouplingLoss
RealDomainNuclearSelfTrainingLoss = _tb_losses.RealDomainNuclearSelfTrainingLoss
calibrate_patient_cluster_conformal = _tb_losses.calibrate_patient_cluster_conformal
compute_2d_fft_log_psd_loss = _tb_losses.compute_2d_fft_log_psd_loss
compute_four_way_panoptic_audit = _tb_losses.compute_four_way_panoptic_audit
compute_hallucination_nonconformity_score = _tb_losses.compute_hallucination_nonconformity_score
compute_planar_betti_numbers = _tb_losses.compute_planar_betti_numbers
compute_stage1_contrast_loss = _tb_losses.compute_stage1_contrast_loss

BioSim2RealPanopticNet = _tb_models.BioSim2RealPanopticNet
CompactHEPanopticTeacher = _tb_models.CompactHEPanopticTeacher
warp_feature_homography_3x3 = _tb_models.warp_feature_homography_3x3

CTUMP_WHITE_BALANCED_I0 = _tb_optics.CTUMP_WHITE_BALANCED_I0
STRAY_LIGHT_OD_CEILING = _tb_optics.STRAY_LIGHT_OD_CEILING
DifferentialAiryOTF = _tb_optics.DifferentialAiryOTF
MKTV8ForwardPhysics = _tb_optics.MKTV8ForwardPhysics
PRDegradNetV2 = _tb_optics.PRDegradNetV2
SyntheticNegativeControlSynthesizer = _tb_optics.SyntheticNegativeControlSynthesizer
align_sim2real_contrast_hp_torch = _tb_optics.align_sim2real_contrast_hp_torch
beer_lambert_render_torch = _tb_optics.beer_lambert_render_torch
beer_lambert_unmix_torch = _tb_optics.beer_lambert_unmix_torch
compute_local_clean_glass_mask = _tb_optics.compute_local_clean_glass_mask
compute_mie_orthogonal_heme_excess = _tb_optics.compute_mie_orthogonal_heme_excess
compute_native_laplacian_var = _tb_optics.compute_native_laplacian_var
harmonize_unstained_input_torch = _tb_optics.harmonize_unstained_input_torch
run_steganography_audit = _tb_optics.run_steganography_audit

TrackBConfig = _tb_trainer.TrackBConfig
TrackBTrainer = _tb_trainer.TrackBTrainer
RealOverlapPairSampler = _tb_trainer.RealOverlapPairSampler
RealPublicGIPanopticSampler = _tb_trainer.RealPublicGIPanopticSampler
_BoundedUInt8FrameCache = _tb_trainer._BoundedUInt8FrameCache
_compute_hv_maps = _tb_trainer._compute_hv_maps
_load_crop_normalized_rgb01_fast = _tb_trainer._load_crop_normalized_rgb01_fast
generate_procedural_gi_sample = _tb_trainer.generate_procedural_gi_sample


class TestTrackBSim2Real(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        np.random.seed(2026)

    def test_beer_lambert_stray_light_ceiling_and_invertibility(self) -> None:
        """Extreme optical densities must respect stray-light ceiling `[1.860, 1.667, 1.860]`."""
        c_h = torch.full((1, 1, 16, 16), 3.4)
        c_e = torch.full((1, 1, 16, 16), 3.4)
        rgb, obs_od = beer_lambert_render_torch(c_h, c_e, magnification="10X", apply_stray_light_ceiling=True)
        self.assertTrue(torch.all(rgb >= 0.0) and torch.all(rgb <= 1.0))
        for k, ceil_k in enumerate(STRAY_LIGHT_OD_CEILING):
            self.assertLessEqual(float(obs_od[:, k].max().item()), ceil_k + 1e-2)

        # Moderate H/E concentrations should round-trip closely under unmixing.
        ch_mid = torch.full((1, 1, 16, 16), 0.75)
        ce_mid = torch.full((1, 1, 16, 16), 0.40)
        i0 = torch.tensor([0.730, 0.744, 0.725]).view(1, 3, 1, 1)
        rgb_mid, _ = beer_lambert_render_torch(ch_mid, ce_mid, magnification="10X", i0=i0, apply_stray_light_ceiling=False)
        ch_rec, ce_rec, res_od = beer_lambert_unmix_torch(rgb_mid, magnification="10X", i0=i0, delta_od=1e-4)
        self.assertLess(float((ch_rec - ch_mid).abs().mean().item()), 0.03)
        self.assertLess(float((ce_rec - ce_mid).abs().mean().item()), 0.03)
        self.assertLess(float(res_od.mean().item()), 0.02)

    def test_pr_degrad_v2_dpi_hue_invariance_and_stego_audit(self) -> None:
        """PR-DegradNet v2 must be 100% invariant to RGB hue perturbations holding luminance fixed."""
        deg = PRDegradNetV2(hidden_dim=16, num_blocks=2)
        deg.eval()
        # Two RGB inputs with identical Rec.601 luminance but wildly different R-vs-B chromatic hue!
        base = torch.full((1, 3, 48, 48), 0.50)
        hue_shifted = base.clone()
        # Shift R by +0.114 and B by -0.299 so 0.299*dR + 0.114*dB == 0 exactly.
        hue_shifted[:, 0] += 0.114
        hue_shifted[:, 2] -= 0.299
        tis = torch.ones((1, 1, 48, 48))
        z = torch.zeros((1, 1, 48, 48))

        out1 = deg(base, tis, noise_z=z)
        out2 = deg(hue_shifted, tis, noise_z=z)
        self.assertLess(float((out1 - out2).abs().max().item()), 1e-6)

        # Verify steganography fragility audit passes on procedural sample.
        sample = generate_procedural_gi_sample(patch_size=64, magnification="10X")
        he = torch.from_numpy(sample["he_rgb_01"]).unsqueeze(0)
        tis_t = torch.from_numpy(sample["tissue_mask"]).unsqueeze(0)
        phys = MKTV8ForwardPhysics(magnification="10X")(he, tis_t, randomize_optics=False)
        sim_tho = deg(phys["tho_phys_01"], phys["tissue_mask"], noise_z=torch.zeros_like(tis_t))
        audit = run_steganography_audit(
            sim_tho[0].permute(1, 2, 0).detach().numpy(),
            phys["c_h"][0, 0].numpy(),
            phys["c_e"][0, 0].numpy(),
            phys["tissue_mask"][0, 0].numpy(),
        )
        self.assertLessEqual(audit["stego_fragility_drop"], 0.05)
        lap = compute_native_laplacian_var(sim_tho[0].permute(1, 2, 0).detach().numpy())
        self.assertGreater(lap, 0.0)

    def test_differential_airy_otf_and_negative_controls(self) -> None:
        """Differential Airy OTF must smooth NA=0.75 -> NA=0.25 and negative controls must erase GT nuclei."""
        otf = DifferentialAiryOTF(source_na=0.75, target_na=0.25, target_mpp=0.65)
        self.assertGreater(otf.nominal_sigma_px, 1.0)
        sharp = torch.zeros((1, 3, 32, 32))
        sharp[:, :, 16, 16] = 1.0
        blurred = otf(sharp)
        self.assertLess(float(blurred.max().item()), 0.5)

        sample = generate_procedural_gi_sample(patch_size=64, magnification="10X")
        he = torch.from_numpy(sample["he_rgb_01"]).unsqueeze(0)
        np_m = torch.from_numpy(sample["np_mask"]).unsqueeze(0)
        ct_m = torch.from_numpy(sample["ct_label"]).unsqueeze(0)
        gl_m = torch.from_numpy(sample["gland_mask"]).unsqueeze(0)

        synth = SyntheticNegativeControlSynthesizer("10X")
        ghost = synth.apply(he, np_m, ct_m, gl_m, mode="ghost_crypt", seed=7)
        # Inside ghost crypt regions, GT nuclei must be strictly zero while gland wall stays intact.
        self.assertEqual(float((ghost["np_mask"] * ghost["ghost_mask"]).sum().item()), 0.0)
        self.assertGreater(float(ghost["gland_mask"][:, 2].sum().item()), 0.0)

        rbc = synth.apply(he, np_m, ct_m, gl_m, mode="anucleate_rbc", seed=7)
        self.assertEqual(float((rbc["np_mask"] * rbc["ghost_mask"]).sum().item()), 0.0)

        oob = synth.apply(he, np_m, ct_m, gl_m, mode="defocus_oob", seed=7)
        self.assertEqual(float(oob["uncertain_mask"].mean().item()), 1.0)

    def test_strict_3x3_projective_homography_warping(self) -> None:
        """Verify full 3x3 projective warping (including non-zero perspective bottom row) & shape guard."""
        src = torch.linspace(0.0, 1.0, 32 * 32).view(1, 1, 32, 32)
        H_persp = torch.tensor(
            [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0], [0.002, -0.001, 1.0]],
            dtype=torch.float32,
        )
        warped, valid = warp_feature_homography_3x3(src, H_persp)
        self.assertEqual(tuple(warped.shape), (1, 1, 32, 32))
        self.assertGreater(float(valid.mean().item()), 0.70)
        # Perspective row must produce non-identical output compared to truncated affine row [0, 0, 1].
        H_aff = H_persp.clone()
        H_aff[2, :2] = 0.0
        warped_aff, _ = warp_feature_homography_3x3(src, H_aff)
        self.assertGreater(float((warped - warped_aff).abs().mean().item()), 1e-4)

        with self.assertRaises(ValueError):
            warp_feature_homography_3x3(src, torch.zeros((2, 3)))

    def test_planar_betti_numbers_and_closed_loop_gradients(self) -> None:
        """Exact Betti-(0,1) counting on rings vs discs, plus end-to-end backward across all 4 heads."""
        # Single hollow ring -> beta_0 = 1, beta_1 = 1
        ring = np.zeros((32, 32), dtype=np.uint8)
        ring[6:26, 6:26] = 1
        ring[11:21, 11:21] = 0
        self.assertEqual(compute_planar_betti_numbers(ring), (1, 1))

        # Solid disc -> beta_0 = 1, beta_1 = 0
        disc = np.zeros((32, 32), dtype=np.uint8)
        disc[6:26, 6:26] = 1
        self.assertEqual(compute_planar_betti_numbers(disc), (1, 0))

        # Two separated rings -> beta_0 = 2, beta_1 = 2
        two = np.zeros((40, 64), dtype=np.uint8)
        two[6:24, 6:24] = 1
        two[11:19, 11:19] = 0
        two[6:24, 36:54] = 1
        two[11:19, 41:49] = 0
        self.assertEqual(compute_planar_betti_numbers(two), (2, 2))

        # Verify gradient flow through all 4 decoupled decoders + closed-loop teacher + MVO + MATCH.
        net = BioSim2RealPanopticNet(base_ch=16, num_cell_classes=6, magnification="10X")
        teacher = CompactHEPanopticTeacher(base_ch=12, num_cell_classes=6)
        sample = generate_procedural_gi_sample(patch_size=64, magnification="10X")
        x = torch.from_numpy(sample["he_rgb_01"]).unsqueeze(0)
        np_gt = torch.from_numpy(sample["np_mask"]).unsqueeze(0)
        hv_gt = torch.from_numpy(sample["hv_map"]).unsqueeze(0)
        ct_gt = torch.from_numpy(sample["ct_label"]).unsqueeze(0)
        gl_gt = torch.from_numpy(sample["gland_mask"]).unsqueeze(0)
        tis = torch.from_numpy(sample["tissue_mask"]).unsqueeze(0)
        ch_gt, ce_gt, _ = beer_lambert_unmix_torch(x, "10X")

        out1 = net(x)
        out2 = net(x)
        self.assertTrue(torch.all(out1["ct_vacuity"] > 0.0) and torch.all(out1["ct_vacuity"] <= 1.0))

        l_od = HeteroscedasticBeerLambertODLoss()(
            out1["stain_mu_ch"], out1["stain_mu_ce"], out1["stain_logvar_ch"], out1["stain_logvar_ce"],
            out1["virt_od"], ch_gt, ce_gt, tis,
        )["od_total"]
        l_inst = HoVerNeXtInstanceLoss()(
            out1["inst_np_logit"], out1["inst_hv"], out1["inst_seed_logit"], out1["inst_bnd_logit"],
            np_gt, hv_gt,
        )["inst_total"]
        l_edl = EvidentialDirichletLoss()(out1["ct_alpha"], out1["ct_vacuity"], ct_gt)["edl_total"]
        l_gl = DifferentiableBettiGlandLoss()(out1["gland_logits"], gl_gt)["gland_total"]
        l_match = MATCHTopoConsistencyLoss()(out1, out2)
        l_mvo = MultiViewOverlapEquivarianceLoss()(out1, out2, torch.eye(3).unsqueeze(0))["mvo_total"]
        t_out = teacher(out1["virt_he_01"])
        l_loop = torch.nn.functional.binary_cross_entropy_with_logits(t_out["inst_np_logit"], np_gt)
        l_fft = compute_2d_fft_log_psd_loss(out1["virt_he_01"], x)

        total = l_od + l_inst + l_edl + l_gl + l_match + l_mvo + l_loop + l_fft
        total.backward()
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in net.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_four_way_panoptic_audit_and_conformal_calibration(self) -> None:
        """Verify 4-way hallucination metrics (`TP_correct`, `FP_phantom`, `TP_misclass`, `mPQ+`) & CRC."""
        gt_inst = np.zeros((32, 32), dtype=np.int32)
        gt_type = np.zeros((32, 32), dtype=np.int32)
        gt_inst[4:10, 4:10] = 1
        gt_type[4:10, 4:10] = 1  # Epithelial
        gt_inst[4:10, 18:24] = 2
        gt_type[4:10, 18:24] = 2  # Lymphocyte

        pred_inst = np.zeros((32, 32), dtype=np.int32)
        pred_type = np.zeros((32, 32), dtype=np.int32)
        pred_inst[4:10, 4:10] = 1
        pred_type[4:10, 4:10] = 1  # Exact TP_correct
        pred_inst[4:10, 18:24] = 2
        pred_type[4:10, 18:24] = 3  # TP_misclass (Lymphocyte -> Plasma!)
        pred_inst[20:26, 20:26] = 3
        pred_type[20:26, 20:26] = 2  # FP_phantom inside ghost mask!

        ghost = np.zeros((32, 32), dtype=np.float32)
        ghost[18:28, 18:28] = 1.0

        audit = compute_four_way_panoptic_audit(pred_inst, pred_type, gt_inst, gt_type, ghost_mask=ghost)
        self.assertEqual(audit["tp_correct"], 1)
        self.assertEqual(audit["tp_misclass"], 1)
        self.assertEqual(audit["fp_phantom"], 1)
        self.assertGreater(audit["ghost_crypt_fp_rate"], 0.30)
        self.assertGreater(audit["bPQ"], 0.70)
        self.assertLess(audit["mPQ_plus_4major"], audit["bPQ"])

        # Non-conformity score + Patient-Cluster Conformal Risk Control across 12 synthetic patients.
        s_map = compute_hallucination_nonconformity_score(
            torch.tensor([[[[0.2, 0.9]]]]),
            torch.tensor([[[[0.1, 0.8]]]]),
        )
        self.assertGreater(float(s_map[0, 0, 0, 1].item()), float(s_map[0, 0, 0, 0].item()))

        rng = np.random.default_rng(2026)
        p_scores, p_errs = [], []
        for _ in range(15):
            sc = rng.uniform(0.0, 1.0, size=40)
            er = (sc > 0.75).astype(np.float64) * 0.8
            p_scores.append(sc)
            p_errs.append(er)
        crc = calibrate_patient_cluster_conformal(p_scores, p_errs, alpha=0.10)
        self.assertLessEqual(crc["crc_upper_bound"], 0.10 + 1e-6)
        self.assertGreater(crc["accepted_coverage"], 0.50)

    def test_end_to_end_trainer_cpu_smoke_and_weights_only_reload(self) -> None:
        """Full 2-stage CPU smoke run + `weights_only=True` checkpoint & JSONL verification."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrackBConfig(
                magnification="10X",
                patch_size=64,
                batch_size=2,
                base_ch=16,
                degrad_hidden=16,
                degrad_blocks=2,
                stage1_iters=2,
                stage2_iters=3,
                phase0_burnin_steps=1,
                phase1_end_step=2,
                log_every=1,
                save_every=3,
                use_amp=False,
                use_foundation_r3gan=True,
                mock_foundation_backbone=True,
                dual_scale_disc=False,
                nce_num_patches=32,
                out_dir=tmp,
                seed=2026,
            )
            trainer = TrackBTrainer(cfg, device=torch.device("cpu"))
            summary = trainer.fit()

            self.assertEqual(summary["track"], "track_b_sim2real")
            self.assertIn("s1_loss_g", summary["stage1_final"])
            self.assertIn("s2_total", summary["stage2_final"])
            self.assertTrue(np.isfinite(summary["stage2_final"]["s2_total"]))

            ckpt_path = Path(summary["checkpoint_path"])
            self.assertTrue(ckpt_path.exists())
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertIn("degrad_net", loaded)
            self.assertIn("panoptic_net", loaded)
            self.assertIn("panoptic_ema", loaded)
            self.assertIn("he_teacher", loaded)
            self.assertIn("patch_nce_mlp", loaded)
            self.assertIn("r3gan_bundle", loaded)
            # Zero new parameter keys inside panoptic_net / degrad_net (strict=True contract!)
            self.assertEqual(len(loaded["panoptic_net"]), 182)
            self.assertEqual(len(loaded["degrad_net"]), 23)

            metrics_lines = (Path(tmp) / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(metrics_lines), 5)
            first_rec = json.loads(metrics_lines[0])
            self.assertEqual(first_rec["stage"], 1)

    def test_vectorized_hv_map_matches_reference(self) -> None:
        """Inline vectorized `hv_map` in `generate_procedural_gi_sample` must match `_compute_hv_maps`."""
        for ps, seed in ((64, 17), (128, 2026)):
            sample = generate_procedural_gi_sample(
                patch_size=ps,
                magnification="10X",
                rng=np.random.default_rng(seed),
            )
            ref_hv = _compute_hv_maps(sample["inst_map"])
            self.assertGreater(int((sample["inst_map"] > 0).sum()), 0)
            self.assertEqual(sample["hv_map"].shape, ref_hv.shape)
            self.assertEqual(sample["hv_map"].dtype, np.float32)
            self.assertLess(float(np.abs(sample["hv_map"] - ref_hv).max()), 1e-5)

    def test_fast_crop_2688x1512_hits_bounded_frame_cache(self) -> None:
        """`_load_crop_normalized_rgb01_fast` returns valid `[0, 1]` float32 CHW crops & hits cache."""
        with tempfile.TemporaryDirectory() as tmp:
            frame_path = Path(tmp) / "frame_2688x1512.tif"
            rng = np.random.default_rng(2026)
            arr = rng.integers(0, 256, size=(1512, 2688, 3), dtype=np.uint8)
            tifffile.imwrite(str(frame_path), arr)

            cache = _BoundedUInt8FrameCache(max_bytes=64 * 1024 * 1024)
            crop1 = _load_crop_normalized_rgb01_fast(
                frame_path,
                patch_size=128,
                seed_val=123,
                cache=cache,
                normalize_2688_to_3840=True,
            )
            self.assertEqual(crop1.shape, (3, 128, 128))
            self.assertEqual(crop1.dtype, np.float32)
            self.assertTrue(crop1.flags["C_CONTIGUOUS"])
            self.assertTrue(bool(np.all(np.isfinite(crop1))))
            self.assertGreaterEqual(float(crop1.min()), 0.0)
            self.assertLessEqual(float(crop1.max()), 1.0)
            self.assertIn(str(frame_path), cache._store)
            self.assertEqual(cache.used_bytes, arr.nbytes)

            with mock.patch.object(
                tifffile, "imread", side_effect=AssertionError("Unexpected disk read on cache hit")
            ):
                crop2 = _load_crop_normalized_rgb01_fast(
                    frame_path,
                    patch_size=128,
                    seed_val=123,
                    cache=cache,
                    normalize_2688_to_3840=True,
                )
            self.assertTrue(np.array_equal(crop1, crop2))
            self.assertEqual(cache.used_bytes, arr.nbytes)

    def test_fused_pixel_layernorm_parity_and_high_ram_cache_budget(self) -> None:
        """Fused `PixelLayerNorm2d` matches exact formula `< 1e-5` & High-RAM cache scales to `<= 96 GiB`."""
        import psutil
        from types import SimpleNamespace

        ln = _tb_optics.PixelLayerNorm2d(16, eps=1e-5)
        with torch.no_grad():
            ln.weight.copy_(torch.randn(1, 16, 1, 1))
            ln.bias.copy_(torch.randn(1, 16, 1, 1))
        x = torch.randn(2, 16, 12, 14)
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        ref = ((x - mu) / torch.sqrt(var + 1e-5)) * ln.weight + ln.bias
        got = ln(x)
        self.assertLess(float((got - ref).abs().max().item()), 1e-5)
        self.assertEqual(tuple(ln.state_dict()["weight"].shape), (1, 16, 1, 1))

        gib = 1024 ** 3
        with mock.patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(available=167 * gib)):
            self.assertEqual(_BoundedUInt8FrameCache().max_bytes, int(167 * gib * 0.56))
        with mock.patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(available=200 * gib)):
            self.assertEqual(_BoundedUInt8FrameCache().max_bytes, 96 * gib)
        with mock.patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(available=64 * gib)):
            self.assertEqual(_BoundedUInt8FrameCache().max_bytes, int(64 * gib * 0.22))

    def test_real_public_gi_sampler_glas_crc_and_75_25_blend(self) -> None:
        """Verify GlaS exact GT glands + CRC-VAL-HE-7K 9-class priors + 75/25 blend & fallback."""
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            glas_dir = root / "GlaS"
            crc_dir = root / "CRC_VAL_HE_7K"
            glas_dir.mkdir(parents=True)
            for cls_name in ("LYM", "TUM", "NORM", "MUC", "STR", "MUS", "DEB", "ADI", "BACK"):
                (crc_dir / cls_name).mkdir(parents=True)

            # Build a synthetic H&E GlaS pair with bright mucin lumen + purple chromatin ring inside GT gland.
            sample = generate_procedural_gi_sample(patch_size=128, magnification="10X", rng=np.random.default_rng(11))
            he_u8 = np.clip(np.transpose(sample["he_rgb_01"], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            anno_u8 = (sample["gland_mask"][0] > 0.5).astype(np.uint8)
            cv2.imwrite(str(glas_dir / "train_1.bmp"), cv2.cvtColor(he_u8, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(glas_dir / "train_1_anno.bmp"), anno_u8)
            # Inject macOS AppleDouble `__MACOSX/._*.bmp` junk to verify strict filtering!
            macosx_dir = glas_dir / "__MACOSX"
            macosx_dir.mkdir(parents=True)
            (macosx_dir / "._train_1.bmp").write_bytes(b"\x00\x05\x16\x07junk")
            (macosx_dir / "._train_1_anno.bmp").write_bytes(b"\x00\x05\x16\x07junk")
            (glas_dir / "._orphan.bmp").write_bytes(b"\x00\x05\x16\x07junk")
            (glas_dir / "._orphan_anno.bmp").write_bytes(b"\x00\x05\x16\x07junk")

            # Populate all 9 CRC-VAL-HE-7K folders (BACK = bright glass, others = H&E tissue).
            blank_u8 = np.full((64, 64, 3), 240, dtype=np.uint8)
            he_64 = cv2.resize(he_u8, (64, 64), interpolation=cv2.INTER_AREA)
            for cls_name in ("LYM", "TUM", "NORM", "MUC", "STR", "MUS", "DEB", "ADI", "BACK"):
                arr = blank_u8 if cls_name == "BACK" else he_64
                tifffile.imwrite(str(crc_dir / cls_name / f"{cls_name}_001.tif"), arr)

            sampler = RealPublicGIPanopticSampler(str(root), magnification="10X", patch_size=64, seed=2026)
            self.assertTrue(sampler.has_glas)
            self.assertTrue(sampler.has_crc)
            self.assertEqual(len(sampler.glas_pairs), 1)
            self.assertEqual(sampler.summary()["crc_patches"], 9)

            # GlaS sample check: exact GT gland decomposition + valid nuclei + Hv parity.
            g_out = sampler._sample_glas(np.random.default_rng(5))
            self.assertEqual(g_out["he_rgb_01"].shape, (3, 64, 64))
            self.assertEqual(g_out["gland_mask"].shape, (3, 64, 64))
            interior, lumen, wall = g_out["gland_mask"]
            self.assertLess(float(np.abs((lumen + wall) - interior).max()), 1e-5)
            self.assertEqual(float((lumen * (1.0 - interior)).sum()), 0.0)
            self.assertGreater(int((g_out["inst_map"] > 0).sum()), 0)
            self.assertLess(float(np.abs(g_out["hv_map"] - _compute_hv_maps(g_out["inst_map"])).max()), 1e-5)

            # CRC BACK must produce zero nuclei and zero glands; LYM -> class 2; STR -> class 4; TUM -> class 1.
            for cls_name, expected_cls in (("BACK", 0), ("LYM", 2), ("STR", 4), ("TUM", 1)):
                sub_s = RealPublicGIPanopticSampler(str(crc_dir / cls_name), magnification="10X", patch_size=64)
                # Point at parent containing only that single class folder via a dedicated temp dir.
                sub_root = root / f"only_{cls_name}"
                (sub_root / cls_name).mkdir(parents=True)
                tifffile.imwrite(str(sub_root / cls_name / "p.tif"), blank_u8 if cls_name == "BACK" else he_64)
                sub_s = RealPublicGIPanopticSampler(str(sub_root), magnification="10X", patch_size=64)
                c_out = sub_s.sample_one(np.random.default_rng(7))
                if expected_cls == 0:
                    self.assertEqual(int((c_out["inst_map"] > 0).sum()), 0)
                    self.assertEqual(float(c_out["gland_mask"].sum()), 0.0)
                else:
                    fg_ct = c_out["ct_label"][c_out["inst_map"] > 0]
                    self.assertGreater(fg_ct.size, 0)
                    self.assertTrue(bool(np.all(fg_ct == expected_cls)))

            # Verify 75%/25% blend inside TrackBTrainer and seamless fallback when empty.
            out_dir = Path(tmp) / "run"
            cfg = TrackBConfig(
                patch_size=64,
                batch_size=4,
                stage1_batch_size=6,
                base_ch=16,
                degrad_hidden=16,
                degrad_blocks=2,
                stage1_iters=1,
                stage2_iters=1,
                use_amp=False,
                use_foundation_r3gan=False,
                public_gi_root=str(root),
                real_gi_ratio=0.75,
                out_dir=str(out_dir),
                seed=2026,
            )
            tr = TrackBTrainer(cfg, device=torch.device("cpu"))
            self.assertEqual(tr.effective_stage1_batch_size, 6)
            for _ in range(15):
                batch = tr._sample_labeled_gi_batch(4)
                self.assertEqual(tuple(batch["he_rgb_01"].shape), (4, 3, 64, 64))
            real_frac = tr._real_gi_samples_served / float(tr._real_gi_samples_served + tr._proc_gi_samples_served)
            self.assertGreater(real_frac, 0.55)
            self.assertLess(real_frac, 0.95)

            empty_dir = Path(tmp) / "empty_gi"
            empty_dir.mkdir()
            cfg_empty = TrackBConfig(
                patch_size=64,
                batch_size=2,
                base_ch=16,
                degrad_hidden=16,
                degrad_blocks=2,
                use_amp=False,
                use_foundation_r3gan=False,
                public_gi_root=str(empty_dir),
                out_dir=str(Path(tmp) / "run_empty"),
            )
            tr_empty = TrackBTrainer(cfg_empty, device=torch.device("cpu"))
            self.assertFalse(tr_empty.public_gi_sampler.has_real_data)
            _ = tr_empty._sample_labeled_gi_batch(2)
            self.assertEqual(tr_empty._real_gi_samples_served, 0)
            self.assertEqual(tr_empty._proc_gi_samples_served, 2)

    def test_stage2_split_backward_matches_combined_gradients_and_stage1_bs_default(self) -> None:
        """Split micro-backward in Stage-2 must match unsplit combined backward gradients `< 1e-5`."""
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrackBConfig(
                patch_size=64,
                batch_size=2,
                base_ch=16,
                degrad_hidden=16,
                degrad_blocks=2,
                use_amp=False,
                use_foundation_r3gan=False,
                out_dir=tmp,
                seed=2026,
            )
            tr = TrackBTrainer(cfg, device=torch.device("cpu"))
            # Verify auto stage1_batch_size=64 resolution on simulated 80GB A100.
            tr.device = torch.device("cuda")
            with mock.patch.object(
                torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=80 * (1024 ** 3))
            ):
                self.assertEqual(tr._resolve_stage1_batch_size(), 64)
            tr.device = torch.device("cpu")

            # Use deterministic inputs and compare combined vs split backward gradients on identical weights.
            gi = tr._sample_labeled_gi_batch(2)
            with torch.no_grad():
                phys = tr.physics_sim(gi["he_rgb_01"], gi["tissue_mask"], randomize_optics=False)
                x_sim = tr.degrad_net(phys["tho_phys_01"], phys["tissue_mask"], noise_z=torch.zeros_like(gi["tissue_mask"]))
                c_h_gt, c_e_gt, _ = beer_lambert_unmix_torch(gi["he_rgb_01"], magnification="10X")
            real_a = x_sim.clone()
            real_b = torch.flip(x_sim, dims=[-1])
            real_he = gi["he_rgb_01"].clone()
            H_id = torch.eye(3).unsqueeze(0).expand(2, -1, -1)
            m_real_he = _tb_optics.estimate_adaptive_tissue_mask(real_he)

            for p in tr.he_teacher.parameters():
                p.requires_grad_(False)
            tr.panoptic_net.eval()  # disable stochastic dropout for exact deterministic parity check

            # 1. Reference unsplit combined backward
            tr.opt_pan.zero_grad(set_to_none=True)
            torch.manual_seed(999)
            out_sim = tr.panoptic_net(x_sim)
            l_od = tr.od_loss(
                out_sim["stain_mu_ch"], out_sim["stain_mu_ce"], out_sim["stain_logvar_ch"], out_sim["stain_logvar_ce"],
                out_sim["virt_od"], c_h_gt, c_e_gt, gi["tissue_mask"],
            )
            l_inst = tr.inst_loss(
                out_sim["inst_np_logit"], out_sim["inst_hv"], out_sim["inst_seed_logit"], out_sim["inst_bnd_logit"],
                gi["np_mask"], gi["hv_map"],
            )
            l_edl = tr.edl_loss(out_sim["ct_alpha"], out_sim["ct_vacuity"], gi["ct_label"], anneal_factor=0.5)
            l_gl = tr.gland_loss(out_sim["gland_logits"], gi["gland_mask"])
            t_v = tr.he_teacher(out_sim["virt_he_01"])
            l_cl = (
                torch.nn.functional.binary_cross_entropy_with_logits(t_v["inst_np_logit"].float(), gi["np_mask"].float())
                + torch.nn.functional.mse_loss(t_v["inst_hv"].float(), gi["hv_map"].float())
                + torch.nn.functional.binary_cross_entropy_with_logits(t_v["gland_logits"].float(), gi["gland_mask"].float())
            )
            out_a1 = tr.panoptic_net(real_a)
            out_a2 = tr.panoptic_net(real_a)
            out_b = tr.panoptic_net(real_b)
            l_m = tr.match_loss(out_a1, out_a2)
            l_mvo = tr.mvo_loss(out_a1, out_b, H_id)
            m_rv = _tb_optics.estimate_adaptive_tissue_mask(out_a1["virt_he_01"].detach())
            l_swd = tr.swd_loss(out_a1["virt_he_01"], real_he, m_rv, m_real_he)
            loss_comb = (
                1.0 * l_od["od_total"] + 1.5 * l_inst["inst_total"] + 1.0 * l_edl["edl_total"]
                + 1.0 * l_gl["gland_total"] + 0.4 * l_cl + 0.35 * l_m + 0.50 * l_mvo["mvo_total"] + 0.60 * l_swd
            )
            loss_comb.backward()
            ref_grads = [p.grad.detach().clone() for p in tr.panoptic_net.parameters() if p.grad is not None]

            # 2. Split micro-backward matching train_stage2_step
            tr.opt_pan.zero_grad(set_to_none=True)
            torch.manual_seed(999)
            out_sim = tr.panoptic_net(x_sim)
            l_od = tr.od_loss(
                out_sim["stain_mu_ch"], out_sim["stain_mu_ce"], out_sim["stain_logvar_ch"], out_sim["stain_logvar_ce"],
                out_sim["virt_od"], c_h_gt, c_e_gt, gi["tissue_mask"],
            )
            l_inst = tr.inst_loss(
                out_sim["inst_np_logit"], out_sim["inst_hv"], out_sim["inst_seed_logit"], out_sim["inst_bnd_logit"],
                gi["np_mask"], gi["hv_map"],
            )
            l_edl = tr.edl_loss(out_sim["ct_alpha"], out_sim["ct_vacuity"], gi["ct_label"], anneal_factor=0.5)
            l_gl = tr.gland_loss(out_sim["gland_logits"], gi["gland_mask"])
            t_v = tr.he_teacher(out_sim["virt_he_01"])
            l_cl = (
                torch.nn.functional.binary_cross_entropy_with_logits(t_v["inst_np_logit"].float(), gi["np_mask"].float())
                + torch.nn.functional.mse_loss(t_v["inst_hv"].float(), gi["hv_map"].float())
                + torch.nn.functional.binary_cross_entropy_with_logits(t_v["gland_logits"].float(), gi["gland_mask"].float())
            )
            (
                1.0 * l_od["od_total"] + 1.5 * l_inst["inst_total"] + 1.0 * l_edl["edl_total"]
                + 1.0 * l_gl["gland_total"] + 0.4 * l_cl
            ).backward()
            del out_sim, t_v

            out_a1 = tr.panoptic_net(real_a)
            out_a2 = tr.panoptic_net(real_a)
            l_m = 0.35 * tr.match_loss(out_a1, out_a2)
            l_m.backward(retain_graph=True)
            del out_a2, l_m

            out_b = tr.panoptic_net(real_b)
            l_mvo = tr.mvo_loss(out_a1, out_b, H_id)
            m_rv = _tb_optics.estimate_adaptive_tissue_mask(out_a1["virt_he_01"].detach())
            l_swd = tr.swd_loss(out_a1["virt_he_01"], real_he, m_rv, m_real_he)
            (0.50 * l_mvo["mvo_total"] + 0.60 * l_swd).backward()
            del out_a1, out_b

            split_grads = [p.grad.detach().clone() for p in tr.panoptic_net.parameters() if p.grad is not None]
            self.assertEqual(len(ref_grads), len(split_grads))
            max_diff = max(float((rg - sg).abs().max().item()) for rg, sg in zip(ref_grads, split_grads))
            self.assertLess(max_diff, 1e-5)

    def test_b1_b2_b3_b4_b5_bugfix_regressions(self) -> None:
        """Regression suite for Track B bugs B1 (vacuity), B2 (glass gate), B3 (BCE RBC), B4 (stego), B5 (Euler/CRC)."""
        # B1: Ghost crypt & anucleate RBC set uncertain_mask > 0; EDL supervises background & uncertain vacuity -> 1
        sample = generate_procedural_gi_sample(patch_size=64, magnification="10X")
        he = torch.from_numpy(sample["he_rgb_01"]).unsqueeze(0)
        np_m = torch.from_numpy(sample["np_mask"]).unsqueeze(0)
        ct_m = torch.from_numpy(sample["ct_label"]).unsqueeze(0)
        gl_m = torch.from_numpy(sample["gland_mask"]).unsqueeze(0)
        synth = SyntheticNegativeControlSynthesizer("10X")
        nc_ghost = synth.apply(he, np_m, ct_m, gl_m, mode="ghost_crypt", seed=11)
        nc_rbc = synth.apply(he, np_m, ct_m, gl_m, mode="anucleate_rbc", seed=11)
        self.assertGreater(float(nc_ghost["uncertain_mask"].sum().item()), 0.0)
        self.assertGreater(float(nc_rbc["uncertain_mask"].sum().item()), 0.0)
        self.assertGreater(float(nc_rbc["rbc_mask"].sum().item()), 0.0)

        edl = EvidentialDirichletLoss(num_classes=6, bg_vacuity_weight=0.35)
        ct_alpha = torch.full((1, 6, 16, 16), 2.0, requires_grad=True)
        ct_vac = 6.0 / ct_alpha.sum(dim=1, keepdim=True)
        bg_only_lbl = torch.zeros((1, 16, 16), dtype=torch.long)
        edl_out = edl(ct_alpha, ct_vac, bg_only_lbl)
        self.assertGreater(float(edl_out["edl_bg_unc"].item()), 0.10)
        edl_out["edl_total"].backward()
        # Positive dL/dalpha pushes evidence DOWN -> vacuity UP toward 1.0 on background
        self.assertGreater(float(ct_alpha.grad.mean().item()), 0.0)

        # B2: Clean-glass OD suppression gate forces blank MKTV8 gray glass to exact 0.000 OD
        net = BioSim2RealPanopticNet(base_ch=16, num_cell_classes=6, magnification="10X").eval()
        glass = torch.full((1, 3, 64, 64), 0.72, dtype=torch.float32)
        with torch.no_grad():
            out_gl = net(glass, apply_glass_gate=True)
        self.assertEqual(float(out_gl["stain_mu_ch"].max().item()), 0.0)
        self.assertEqual(float(out_gl["stain_mu_ce"].max().item()), 0.0)
        # Ideal OD ceiling penalty is active (non-zero) on extreme concentrations
        od_loss = HeteroscedasticBeerLambertODLoss(magnification="10X")
        hi_c = torch.full((1, 1, 8, 8), 2.8)
        lo_lv = torch.zeros((1, 1, 8, 8))
        res_od = od_loss(hi_c, hi_c, lo_lv, lo_lv, torch.full((1, 3, 8, 8), 1.5), hi_c, hi_c, torch.ones((1, 1, 8, 8)))
        self.assertGreater(float(res_od["od_ceil"].item()), 0.1)

        # B3: HoVerNeXtInstanceLoss uses non-saturating BCE on ghost_mask (strong gradient even at p=0.95)
        inst_loss = HoVerNeXtInstanceLoss(phantom_weight=3.0)
        hi_logit = torch.full((1, 1, 16, 16), 3.0, requires_grad=True)  # sigmoid(3) ~ 0.953
        zeros = torch.zeros((1, 1, 16, 16))
        hv_z = torch.zeros((1, 2, 16, 16))
        gm_all = torch.ones((1, 1, 16, 16))
        l_ph = inst_loss(hi_logit, hv_z, zeros, zeros, zeros, hv_z, ghost_mask=gm_all)["inst_phantom"]
        l_ph.backward()
        # BCE gradient at logit=+3 is sigmoid(3) / N ~ 0.953 / 256 (vs MSE ~0.08/256!)
        self.assertGreater(float(hi_logit.grad.sum().item()), 0.90)

        # B4: PRDegradNetV2 with skewed per-channel global_contrast still passes stego gate (<= 0.030)
        deg = PRDegradNetV2(hidden_dim=16, num_blocks=2).eval()
        with torch.no_grad():
            deg.global_contrast.copy_(torch.tensor([[[[0.95]], [[1.05]], [[0.78]]]]))
        phys = MKTV8ForwardPhysics("10X")(he, torch.from_numpy(sample["tissue_mask"]).unsqueeze(0), randomize_optics=False)
        with torch.no_grad():
            sim_tho = deg(phys["tho_phys_01"], phys["tissue_mask"], noise_z=torch.zeros((1, 1, 64, 64)))
        stego = run_steganography_audit(
            sim_tho[0].permute(1, 2, 0).numpy(),
            phys["c_h"][0, 0].numpy(),
            phys["c_e"][0, 0].numpy(),
            phys["tissue_mask"][0, 0].numpy(),
        )
        self.assertEqual(stego["passed_gate"], 1.0)
        self.assertLessEqual(stego["stego_fragility_drop"], 0.030)

        # B5: Exact Betti Euler denominator (zero ring bias) & CRC infeasible/tie-averaged AURC
        solid = torch.zeros((1, 1, 64, 64))
        solid[:, :, 16:48, 16:48] = 1.0
        ring = solid.clone()
        ring[:, :, 24:40, 24:40] = 0.0
        self.assertAlmostEqual(
            float(DifferentiableBettiGlandLoss._soft_cubical_euler_density(solid).item()),
            1.0 / (64.0 * 64.0),
            places=8,
        )
        self.assertAlmostEqual(
            float(DifferentiableBettiGlandLoss._soft_cubical_euler_density(ring).item()),
            0.0,
            places=8,
        )
        # Infeasible CRC (3 patients, alpha=0.10 < 1/4=0.25) -> reject-all tau < min(s) & tie-invariant AURC
        s_tied_a = [np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5])]
        e_a = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])]
        e_b = [arr[::-1] for arr in e_a]
        crc_a = calibrate_patient_cluster_conformal(s_tied_a, e_a, alpha=0.10)
        crc_b = calibrate_patient_cluster_conformal(s_tied_a, e_b, alpha=0.10)
        self.assertEqual(crc_a["feasible"], 0.0)
        self.assertLess(crc_a["tau_hat"], 0.5)
        self.assertAlmostEqual(crc_a["aurc"], crc_b["aurc"], places=8)

    def test_wave4_strict_checkpoint_load_white_balanced_glass_and_stego_gate(self) -> None:
        """Verify strict=True load of archived step-2000 weights, clean-glass OD < 0.005, and stego <= 0.030."""
        # Locate local weights archive cleanly without hardcoding user-specific paths.
        cand_roots = []
        env_w = os.environ.get("CTUP_WEIGHTS_ARCHIVE", "").strip()
        if env_w:
            cand_roots.append(Path(env_w))
        repo_root = _THIS_DIR.parent
        cand_roots.extend(
            [
                repo_root / "weights_archive",
                repo_root.parent / "weights_archive",
                repo_root.parent.parent / "weights_archive",
                Path.home() / "Desktop" / "CTU_P" / "weights_archive",
            ]
        )
        tb_dir = None
        for root in cand_roots:
            cand = root / "lvtn_trust_calibrated_2026" / "track_b_sim2real_panoptic_10x"
            if (cand / "track_b_step_2000.pt").is_file():
                tb_dir = cand
                break

        # Always assert exact strict=True state_dict key counts (182 panoptic / 35 degrad for 4 blocks).
        fresh_net = BioSim2RealPanopticNet(base_ch=16, num_cell_classes=6, magnification="10X", dropout=0.0).eval()
        fresh_deg = PRDegradNetV2(hidden_dim=16, num_blocks=4).eval()
        self.assertEqual(len(fresh_net.state_dict()), 182)
        self.assertEqual(len(fresh_deg.state_dict()), 35)

        eval_net = fresh_net
        eval_deg = fresh_deg
        if tb_dir is not None:
            for ckpt_name in ("track_b_stage1_done.pt", "track_b_step_2000.pt", "track_b_step_3500.pt"):
                cp = tb_dir / ckpt_name
                if not cp.is_file():
                    continue
                pl = torch.load(cp, map_location="cpu", weights_only=True)
                cfg = dict(pl.get("config", {}))
                net_loaded = BioSim2RealPanopticNet(
                    base_ch=int(cfg.get("base_ch", 64)),
                    magnification=str(cfg.get("magnification", "10X")),
                    dropout=0.0,
                ).eval()
                deg_loaded = PRDegradNetV2(
                    hidden_dim=int(cfg.get("degrad_hidden", 64)),
                    num_blocks=int(cfg.get("degrad_blocks", 4)),
                ).eval()
                res_n = net_loaded.load_state_dict(pl["panoptic_net"], strict=True)
                res_d = deg_loaded.load_state_dict(pl["degrad_net"], strict=True)
                self.assertEqual(len(res_n.missing_keys), 0)
                self.assertEqual(len(res_n.unexpected_keys), 0)
                self.assertEqual(len(res_d.missing_keys), 0)
                self.assertEqual(len(res_d.unexpected_keys), 0)
                if ckpt_name == "track_b_step_2000.pt":
                    eval_net = net_loaded
                    eval_deg = deg_loaded

        # Realistic noisy/vignetted MKTV8 open glass (64x64) -> white-balanced I0 & OD leak < 0.005.
        gen = torch.Generator().manual_seed(2026)
        yy = torch.linspace(-1.0, 1.0, 64).view(1, 1, 64, 1)
        xx = torch.linspace(-1.0, 1.0, 64).view(1, 1, 1, 64)
        vig = 1.0 - 0.04 * (xx * xx + yy * yy) * 0.5
        glass_rgb = torch.tensor([0.745, 0.750, 0.748]).view(1, 3, 1, 1) * vig
        glass_noisy = (glass_rgb + 0.008 * torch.randn((1, 3, 64, 64), generator=gen)).clamp(0.0, 1.0)
        i0_wb = torch.tensor(CTUMP_WHITE_BALANCED_I0, dtype=torch.float32).view(1, 3, 1, 1)

        with torch.no_grad():
            out_gl = eval_net(glass_noisy)
            raw_od_leak = float((out_gl["stain_mu_ch"] + out_gl["stain_mu_ce"]).mean().item())
            phys_od_leak = float(
                torch.nn.functional.relu(
                    -torch.log10((out_gl["virt_he_01"].float() / i0_wb).clamp(1e-4, 1.0))
                ).mean().item()
            )
            self.assertLess(raw_od_leak, 0.005)
            self.assertLess(phys_od_leak, 0.005)
            rgb_gl_mean = out_gl["virt_he_01"].mean(dim=(0, 2, 3))
            for ch_i, exp_v in enumerate(CTUMP_WHITE_BALANCED_I0):
                self.assertAlmostEqual(float(rgb_gl_mean[ch_i].item()), exp_v, delta=0.015)

        # Enclosed pale mucin lumen inside textured crypt must NOT be clipped by local clean-glass gate.
        samp = generate_procedural_gi_sample(patch_size=96, magnification="10X", rng=np.random.default_rng(77))
        he_t = torch.from_numpy(samp["he_rgb_01"]).unsqueeze(0)
        tis_t = torch.from_numpy(samp["tissue_mask"]).unsqueeze(0)
        phys = MKTV8ForwardPhysics("10X")(he_t, tis_t, randomize_optics=False)
        with torch.no_grad():
            _, g_tis_samp = compute_local_clean_glass_mask(phys["tho_phys_01"])
            lumen_m = torch.from_numpy(samp["gland_mask"][1:2]).unsqueeze(0) > 0.5
            if int(lumen_m.sum().item()) >= 8:
                self.assertGreater(float(g_tis_samp[lumen_m].mean().item()), 0.75)

            # Stego gate (<= 0.030) must hold on BOTH raw degrad_net AND contrast/HP aligned x_sim!
            x_sim = eval_deg(phys["tho_phys_01"], phys["tissue_mask"], noise_z=torch.zeros_like(tis_t))
            x_sim_aligned = align_sim2real_contrast_hp_torch(x_sim, phys["tho_phys_01"], phys["tissue_mask"])
        for tag, sim_t in (("raw", x_sim), ("aligned", x_sim_aligned)):
            aud = run_steganography_audit(
                sim_t[0].permute(1, 2, 0).numpy(),
                phys["c_h"][0, 0].numpy(),
                phys["c_e"][0, 0].numpy(),
                phys["tissue_mask"][0, 0].numpy(),
            )
            self.assertEqual(aud["passed_gate"], 1.0, msg=f"Stego gate failed for {tag}: {aud}")
            self.assertLessEqual(aud["stego_fragility_drop"], 0.030, msg=f"Stego drop > 0.030 for {tag}: {aud}")

    def test_wave4_2d_patch_swd_and_two_tone_coupling_penalize_purple_collapse(self) -> None:
        """2D (C_H, C_E) Patch-SWD + nuclear-coupled chromatic loss must strongly penalize muddy purple wash."""
        samp = generate_procedural_gi_sample(patch_size=64, magnification="10X", rng=np.random.default_rng(42))
        he_gt = torch.from_numpy(samp["he_rgb_01"]).unsqueeze(0)
        tis = torch.from_numpy(samp["tissue_mask"]).unsqueeze(0)
        np_gt = torch.from_numpy(samp["np_mask"]).unsqueeze(0)
        gl_gt = torch.from_numpy(samp["gland_mask"]).unsqueeze(0)
        i0_wb = torch.tensor(CTUMP_WHITE_BALANCED_I0, dtype=torch.float32).view(1, 3, 1, 1)
        ch_tgt, ce_tgt, _ = beer_lambert_unmix_torch(he_gt, magnification="10X", i0=i0_wb, delta_od=1e-4)
        phys = MKTV8ForwardPhysics("10X")(he_gt, tis, randomize_optics=False)

        # Clean 2-tone H&E target & well-separated 2-tone prediction (dark plum C_H on nuclei,
        # rose-pink C_E on stroma, clean white lumina) vs monochromatic muddy violet collapse.
        ch_clean = torch.where(np_gt > 0.5, ch_tgt.clamp(min=0.70), torch.zeros_like(ch_tgt))
        ce_clean = torch.where(
            (tis > 0.5) & (gl_gt[:, 1:2] < 0.5),
            ce_tgt.clamp(min=0.35),
            torch.zeros_like(ce_tgt),
        )
        he_clean, _ = beer_lambert_render_torch(ch_clean, ce_clean, magnification="10X", i0=i0_wb)
        ch_good = (ch_clean * 0.96).detach().clone().requires_grad_(True)
        ce_good = (ce_clean * 0.96).detach().clone().requires_grad_(True)
        he_good, _ = beer_lambert_render_torch(ch_good, ce_good, magnification="10X", i0=i0_wb)

        ch_muddy = (torch.full_like(ch_clean, 0.28) * tis).detach().clone().requires_grad_(True)
        ce_muddy = (torch.full_like(ce_clean, 0.28) * tis).detach().clone().requires_grad_(True)
        he_muddy, _ = beer_lambert_render_torch(ch_muddy, ce_muddy, magnification="10X", i0=i0_wb)

        np_logit = torch.where(np_gt > 0.5, torch.full_like(np_gt, 4.0), torch.full_like(np_gt, -4.0))
        bnd_logit = torch.zeros_like(np_gt)
        gl_logits = torch.where(gl_gt > 0.5, torch.full_like(gl_gt, 4.0), torch.full_like(gl_gt, -4.0))

        swd2d = MultiScale2DChromaticPatchSWDLoss(patch_sizes=(3, 7, 15), num_projections=32, num_samples=128)
        two_tone = PanopticTwoToneChromaticCouplingLoss()

        torch.manual_seed(123)
        swd_good = swd2d(ch_good, ce_good, ch_clean, ce_clean, pred_mask=tis, target_mask=tis)
        tt_good = two_tone(
            ch_good, ce_good, he_good, np_logit, bnd_logit, gl_logits,
            phys["tho_phys_01"], ch_clean, ce_clean, he_clean, tis, tis,
        )

        torch.manual_seed(123)
        swd_mud = swd2d(ch_muddy, ce_muddy, ch_clean, ce_clean, pred_mask=tis, target_mask=tis)
        tt_mud = two_tone(
            ch_muddy, ce_muddy, he_muddy, np_logit, bnd_logit, gl_logits,
            phys["tho_phys_01"], ch_clean, ce_clean, he_clean, tis, tis,
        )

        tot_good = float((swd_good["swd_total"] + tt_good["two_tone_total"] + tt_good["sharp_od"]).item())
        tot_mud = float((swd_mud["swd_total"] + tt_mud["two_tone_total"] + tt_mud["sharp_od"]).item())
        self.assertGreater(float(swd_mud["swd_total"].item()), float(swd_good["swd_total"].item()) * 3.0)
        self.assertGreater(float(tt_mud["two_tone_total"].item()), float(tt_good["two_tone_total"].item()) * 2.5)
        self.assertGreater(float(tt_mud["sharp_od"].item()), float(tt_good["sharp_od"].item()) * 3.0)
        self.assertGreater(tot_mud, tot_good * 3.0)

        # Backprop through 2D Patch-SWD + 2-tone coupling on muddy wash must push nuclear C_H up
        # (negative grad) and strip muddy Hematoxylin haze down from stroma (positive grad).
        (0.85 * swd_mud["swd_total"] + 0.65 * tt_mud["two_tone_total"]).backward()
        nuc_sel = (np_gt > 0.5) & (tis > 0.5)
        stroma_sel = (np_gt < 0.5) & (gl_gt[:, 1:2] < 0.5) & (tis > 0.5)
        self.assertLess(float(ch_muddy.grad[nuc_sel].mean().item()), -1e-6)
        self.assertGreater(float(ch_muddy.grad[stroma_sel].mean().item()), 1e-6)

    def test_wave4_mie_heme_separation_np_anti_collapse_and_jacobian_hv(self) -> None:
        """Verify Mie-orthogonal heme separation, anti-collapse real NP self-training, and covariant HV warp."""
        # 1. Warm olive-amber Mie dry tissue (R >= G > B, D_G ~ D_R) vs Q-band RBC (G absorbed sharply).
        warm_mie = torch.tensor([0.52, 0.50, 0.36]).view(1, 3, 1, 1).expand(1, 3, 32, 32)
        rbc_qband = torch.tensor([0.65, 0.41, 0.38]).view(1, 3, 1, 1).expand(1, 3, 32, 32)
        d_mie = compute_mie_orthogonal_heme_excess(warm_mie, magnification="10X")
        d_rbc = compute_mie_orthogonal_heme_excess(rbc_qband, magnification="10X")
        self.assertLess(float(d_mie.max().item()), 0.01)
        self.assertGreater(float(d_rbc.mean().item()), 0.05)

        # Harmonizer maps achromatic gray and warm Mie tissue with matching luminance to identical canonical tensor.
        lum_mie = (0.299 * warm_mie[:, 0:1] + 0.587 * warm_mie[:, 1:2] + 0.114 * warm_mie[:, 2:3]).expand(-1, 3, -1, -1)
        c_warm, _, _ = harmonize_unstained_input_torch(warm_mie, "10X")
        c_gray, _, _ = harmonize_unstained_input_torch(lum_mie, "10X")
        self.assertLess(float((c_warm - c_gray).abs().max().item()), 1e-5)

        # 2. Anti-collapse NP self-training pushes collapsed NP logits UP on tissue & stays 0 on pure glass.
        samp = generate_procedural_gi_sample(patch_size=64, magnification="10X", rng=np.random.default_rng(19))
        he_t = torch.from_numpy(samp["he_rgb_01"]).unsqueeze(0)
        tis_t = torch.from_numpy(samp["tissue_mask"]).unsqueeze(0)
        phys = MKTV8ForwardPhysics("10X")(he_t, tis_t, randomize_optics=False)
        z_collapsed = torch.full((1, 1, 64, 64), -4.5, requires_grad=True)
        out_a = {"inst_np_logit": z_collapsed, "gland_logits": torch.full((1, 3, 64, 64), -4.0)}
        out_b = {"inst_np_logit": z_collapsed.detach(), "gland_logits": torch.full((1, 3, 64, 64), -4.0)}
        self_loss_fn = RealDomainNuclearSelfTrainingLoss(temperature=0.50, min_nuclear_frac=0.11)
        res_tis = self_loss_fn(out_a, out_b, torch.eye(3).unsqueeze(0), phys["tho_phys_01"], tis_t)
        self.assertGreater(float(res_tis["anti_collapse"].item()), 0.005)
        res_tis["anti_collapse"].backward()
        # Negative gradient dL/dz pushes collapsed logits upward!
        self.assertLess(float(z_collapsed.grad[tis_t > 0.5].mean().item()), -1e-6)

        res_glass = self_loss_fn(
            {"inst_np_logit": z_collapsed.detach(), "gland_logits": torch.full((1, 3, 64, 64), -4.0)},
            out_b,
            torch.eye(3).unsqueeze(0),
            torch.full((1, 3, 64, 64), 0.75),
            torch.zeros((1, 1, 64, 64)),
        )
        self.assertAlmostEqual(float(res_glass["anti_collapse"].item()), 0.0, places=6)

        # 3. Jacobian-covariant HV projection under 90-deg rotation: H_a_to_b rotates (x,y) around center (15.5, 15.5).
        # Under 90-deg CCW rotation from A->B, a vector (+1, 0) in A maps to (0, +1) in B;
        # Jacobian of H_b_to_a rotates (0, +1) back to (+1, 0) in A -> mvo_hv == 0!
        H_90 = torch.tensor([[0.0, -1.0, 31.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0)
        hv_a = torch.zeros((1, 2, 32, 32))
        hv_a[:, 0] = 1.0  # (+1, 0) in A
        hv_b_rot = torch.zeros((1, 2, 32, 32))
        hv_b_rot[:, 1] = 1.0  # (0, +1) in B (covariant rotated vector)
        hv_b_wrong = hv_a.clone()  # Unrotated vector (should incur high mvo_hv!)

        def _mk_out(hv_t: torch.Tensor) -> dict:
            return {
                "inst_np_logit": torch.full((1, 1, 32, 32), 2.0),
                "inst_hv": hv_t,
                "stain_mu_ch": torch.full((1, 1, 32, 32), 0.5),
                "stain_mu_ce": torch.full((1, 1, 32, 32), 0.4),
                "ct_prob": torch.full((1, 6, 32, 32), 1.0 / 6.0),
                "stain_aleatoric_std": torch.full((1, 1, 32, 32), 0.1, requires_grad=True),
            }

        mvo = MultiViewOverlapEquivarianceLoss()
        l_ok = mvo(_mk_out(hv_a), _mk_out(hv_b_rot), H_90)
        l_bad = mvo(_mk_out(hv_a), _mk_out(hv_b_wrong), H_90)
        self.assertLess(float(l_ok["mvo_hv"].item()), 1e-4)
        self.assertGreater(float(l_bad["mvo_hv"].item()), 1.0)

        # Stage-1 contrast loss penalizes flat low-contrast synthetic vs textured real dry tissue.
        flat_sim = torch.full((1, 3, 64, 64), 0.55, requires_grad=True)
        l_s1c = compute_stage1_contrast_loss(flat_sim, phys["tho_phys_01"], tis_t, tis_t)
        self.assertGreater(float(l_s1c.item()), 0.05)
        l_s1c.backward()
        self.assertGreater(float(flat_sim.grad.abs().sum().item()), 0.0)

    def test_wave4_real_overlap_manifest_wiring_yaml_config_and_fallback(self) -> None:
        """Verify YAML config sync, direct + grouped 3x3 overlap manifest wiring, traversal guard & fallback."""
        import cv2

        # 1. Verify configs/track_b_sim2real_panoptic.yaml loads cleanly into TrackBConfig.
        cfg_yaml = _THIS_DIR.parent / "configs" / "track_b_sim2real_panoptic.yaml"
        self.assertTrue(cfg_yaml.is_file())
        parsed_cfg = TrackBConfig.from_yaml(str(cfg_yaml))
        self.assertEqual(parsed_cfg.magnification, "10X")
        self.assertEqual(parsed_cfg.base_ch, 64)
        self.assertEqual(parsed_cfg.degrad_hidden, 64)
        self.assertEqual(parsed_cfg.stage1_iters, 2000)
        self.assertEqual(parsed_cfg.stage2_iters, 5000)
        self.assertAlmostEqual(parsed_cfg.target_mpp, 0.85, places=4)
        self.assertEqual(parsed_cfg.phase0_burnin_steps, 250)
        self.assertEqual(parsed_cfg.phase1_end_step, 2000)
        self.assertEqual(parsed_cfg.proj_backbone, "kaiko_vitb8")
        self.assertAlmostEqual(parsed_cfg.real_gi_ratio, 0.75, places=4)

        # 2. Build two textured overlapping frames related by a known 3x3 projective homography.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cohort"
            tho_dir = root / "10X" / "THO" / "pat01"
            tho_dir.mkdir(parents=True)
            rng = np.random.default_rng(2026)
            img_a = np.full((160, 160, 3), 192, dtype=np.uint8)
            for _ in range(55):
                cx, cy = int(rng.integers(14, 146)), int(rng.integers(14, 146))
                rad = int(rng.integers(3, 10))
                col = tuple(int(v) for v in rng.integers(35, 145, size=3))
                cv2.circle(img_a, (cx, cy), rad, col, -1)
            H_b_to_a = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_a_to_b = np.linalg.inv(H_b_to_a)
            img_b = cv2.warpPerspective(
                img_a, H_a_to_b, dsize=(160, 160), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            pa = tho_dir / "frame_a.tif"
            pb = tho_dir / "frame_b.tif"
            tifffile.imwrite(str(pa), img_a)
            tifffile.imwrite(str(pb), img_b)

            # (a) Direct OverlapGraph JSON + path traversal attack rejection
            direct_manifest = Path(tmp) / "direct_overlap.json"
            direct_manifest.write_text(
                json.dumps(
                    {
                        "split_summary": {"train": 2},
                        "edges": [
                            {
                                "split": "train",
                                "magnification": "10X",
                                "stain_domain": "unstained",
                                "src_frame_a": "10X/THO/pat01/frame_a.tif",
                                "src_frame_b": "10X/THO/pat01/frame_b.tif",
                                "H_b_to_a": H_b_to_a.tolist(),
                            },
                            {
                                "split": "train",
                                "magnification": "10X",
                                "stain_domain": "unstained",
                                "src_frame_a": "../outside.tif",
                                "src_frame_b": "10X/THO/pat01/frame_b.tif",
                                "H_b_to_a": H_b_to_a.tolist(),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cache = _BoundedUInt8FrameCache(max_bytes=16 * 1024 * 1024)
            sampler = RealOverlapPairSampler(
                str(direct_manifest), str(root), [pa, pb], cache, magnification="10X", patch_size=64, seed=2026
            )
            self.assertTrue(sampler.has_real_edges)
            self.assertEqual(len(sampler.edges), 1)  # traversal edge rejected!
            fallback = torch.zeros((2, 3, 64, 64))
            va, vb, H_c, hits = sampler.sample_batch(2, fallback, np.random.default_rng(7))
            self.assertEqual(hits, 2)
            self.assertEqual(tuple(H_c.shape), (2, 3, 3))
            vb_w, valid = warp_feature_homography_3x3(vb, H_c)
            self.assertGreater(float(valid.mean().item()), 0.55)
            align_mae = float(((va - vb_w).abs() * valid).sum().item() / valid.sum().clamp(min=1.0).item())
            self.assertLess(align_mae, 0.04)

            # (b) Grouped ctup_overlap_manifest_v1.0 format with on-demand ORB+RANSAC 3x3 estimation
            grouped_manifest = Path(tmp) / "grouped_overlap.json"
            grouped_manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "ctup_overlap_manifest_v1.0",
                        "split_summary": {"train": {"spanning_edges": 1}},
                        "groups": [
                            {
                                "split": "train",
                                "magnification": "10X",
                                "stain": "THO",
                                "patient_hash": "pat01",
                                "components": [
                                    {
                                        "frames": [
                                            {"source_id": "0000", "file": "frame_a.tif"},
                                            {"source_id": "0001", "file": "frame_b.tif"},
                                        ],
                                        "chain_edges": [["0000", "0001"]],
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            grp_sampler = RealOverlapPairSampler(
                str(grouped_manifest), str(root), [pa, pb], cache, magnification="10X", patch_size=64, seed=2026
            )
            self.assertEqual(len(grp_sampler.edges), 1)
            va_g, vb_g, H_g, hits_g = grp_sampler.sample_batch(1, fallback[:1], np.random.default_rng(9))
            self.assertEqual(hits_g, 1)
            self.assertEqual(tuple(H_g.shape), (1, 3, 3))
            self.assertEqual(len(grp_sampler._h_cache), 1)

            # (c) Graceful fallback when manifest references missing frames on disk
            missing_sampler = RealOverlapPairSampler(
                str(grouped_manifest), str(Path(tmp) / "empty"), [], cache, magnification="10X", patch_size=64
            )
            self.assertFalse(missing_sampler.has_real_edges)
            _, _, H_fb, hits_fb = missing_sampler.sample_batch(2, torch.rand((2, 3, 64, 64)), np.random.default_rng(11))
            self.assertEqual(hits_fb, 0)
            self.assertEqual(tuple(H_fb.shape), (2, 3, 3))

    def test_wave41_30step_real_micro_pass2_no_np_runaway_and_eosin_recovery(self) -> None:
        """Mandatory 30-step real-domain Micro-Pass 2 test: NP stays in [0.08, 0.32] & eosin_frac increases."""
        import torch.nn.functional as F

        torch.manual_seed(2026)
        rng = np.random.default_rng(2026)
        # 1. Realistic dry 10X GI tissue + open glass strip + rich 2-tone H&E target (C_E ~ 0.56 on stroma).
        samp = generate_procedural_gi_sample(patch_size=64, magnification="10X", rng=np.random.default_rng(77))
        tis = torch.from_numpy(samp["tissue_mask"]).unsqueeze(0)
        np_gt = torch.from_numpy(samp["np_mask"]).unsqueeze(0)
        gl_gt = torch.from_numpy(samp["gland_mask"]).unsqueeze(0)
        i0_wb = torch.tensor(CTUMP_WHITE_BALANCED_I0, dtype=torch.float32).view(1, 3, 1, 1)

        ch_tgt = torch.where(np_gt > 0.5, torch.full_like(tis, 0.90), torch.full_like(tis, 0.04)) * tis
        ce_tgt = torch.where((tis > 0.5) & (gl_gt[:, 1:2] < 0.5), torch.full_like(tis, 0.56), torch.zeros_like(tis))
        he_tgt_wb, _ = beer_lambert_render_torch(ch_tgt, ce_tgt, magnification="10X", i0=i0_wb)
        phys = MKTV8ForwardPhysics("10X")(he_tgt_wb, tis, randomize_optics=False)
        x_tho = phys["tho_phys_01"].clone()
        x_tho[:, :, :, :16] = torch.tensor([0.745, 0.750, 0.748]).view(1, 3, 1, 1)
        mg_obs, g_tis_obs = compute_local_clean_glass_mask(x_tho)
        mt_obs = (1.0 - mg_obs).clamp(0.0, 1.0)
        ch_tgt_u, ce_tgt_u, _ = beer_lambert_unmix_torch(he_tgt_wb, magnification="10X", i0=i0_wb)

        # 2. Initialize optimizable Micro-Pass 2 prediction fields + shared decoder bias right at
        #    p_np ~ 0.25 on tissue and muddy purple collapse (C_H ~ 0.39, C_E ~ 0.17 -> eosin_frac = 0.0).
        np_init = F.max_pool2d(np_gt, kernel_size=3, stride=1, padding=1) * mt_obs
        z_np_field = torch.where(np_init > 0.5, torch.full_like(tis, 1.8), torch.full_like(tis, -1.8))
        z_np_field = (z_np_field + 0.30 * torch.randn_like(z_np_field)).detach().clone().requires_grad_(True)
        z_np_bias = torch.zeros((1, 1, 1, 1), dtype=torch.float32, requires_grad=True)
        raw_ch = torch.full_like(tis, -0.75).detach().clone().requires_grad_(True)
        raw_ce = torch.full_like(tis, -1.65).detach().clone().requires_grad_(True)
        gl_logits = torch.where(gl_gt > 0.5, torch.full_like(gl_gt, 2.0), torch.full_like(gl_gt, -3.0))
        hv_z = torch.zeros((1, 2, 64, 64))
        bnd_z = torch.full((1, 1, 64, 64), -2.0)
        ct_p = torch.full((1, 6, 64, 64), 1.0 / 6.0)
        ale_s = torch.full((1, 1, 64, 64), 0.1)

        teacher = CompactHEPanopticTeacher(base_ch=16, num_cell_classes=6).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        def _measure() -> tuple[float, float, float, float]:
            with torch.no_grad():
                mu_ch = F.softplus(raw_ch) * g_tis_obs
                mu_ce = F.softplus(raw_ce) * g_tis_obs
                virt_he, _ = beer_lambert_render_torch(mu_ch, mu_ce, magnification="10X", i0=i0_wb)
                p = torch.sigmoid(z_np_field + z_np_bias)
                t_sel = mt_obs > 0.5
                g_sel = mg_obs > 0.85
                np_gt05 = float((p[t_sel] > 0.5).float().mean().item())
                gl_np = float((p[g_sel] > 0.5).float().mean().item())
                ch_v = mu_ch[t_sel]
                ce_v = mu_ce[t_sel]
                eosin_f = float(((ce_v > ch_v + 0.05) & (ce_v > 0.15)).float().mean().item())
                gl_leak = float(
                    F.relu(-torch.log10((virt_he / i0_wb).clamp(1e-4, 1.0)))[g_sel.expand(-1, 3, -1, -1)].mean().item()
                )
            return np_gt05, gl_np, eosin_f, gl_leak

        np0, gl_np0, eosin0, leak0 = _measure()
        self.assertGreaterEqual(np0, 0.18)
        self.assertLessEqual(np0, 0.30)
        self.assertLess(eosin0, 0.10)
        self.assertLess(leak0, 0.005)

        # 3. Run 30 real-domain Micro-Pass 2 gradient steps (exact Wave-4.1 trainer loss structure).
        ms_swd = MultiScale2DChromaticPatchSWDLoss(patch_sizes=(3, 7, 15), num_projections=32, num_samples=128)
        two_tone = PanopticTwoToneChromaticCouplingLoss()
        np_self = RealDomainNuclearSelfTrainingLoss(temperature=0.75, min_nuclear_frac=0.10, max_nuclear_frac=0.26)
        mvo_loss = MultiViewOverlapEquivarianceLoss()
        opt = torch.optim.Adam([z_np_field, z_np_bias, raw_ch, raw_ce], lr=0.07)

        np_hist: list[float] = []
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            _, _, H_ab = _tb_trainer._sample_projective_pair_3x3(x_tho, rng)
            H_ba = torch.linalg.inv(H_ab)
            z_np = z_np_field + z_np_bias
            mu_ch = F.softplus(raw_ch) * g_tis_obs
            mu_ce = F.softplus(raw_ce) * g_tis_obs
            virt_he, _ = beer_lambert_render_torch(mu_ch, mu_ce, magnification="10X", i0=i0_wb)
            out_a = {
                "inst_np_logit": z_np,
                "inst_hv": hv_z,
                "inst_bnd_logit": bnd_z,
                "gland_logits": gl_logits,
                "stain_mu_ch": mu_ch,
                "stain_mu_ce": mu_ce,
                "virt_he_01": virt_he,
                "ct_prob": ct_p,
                "stain_aleatoric_std": ale_s,
            }
            z_np_b, _ = warp_feature_homography_3x3(z_np.detach(), H_ba)
            ch_b, _ = warp_feature_homography_3x3(mu_ch.detach(), H_ba)
            ce_b, _ = warp_feature_homography_3x3(mu_ce.detach(), H_ba)
            out_b = {
                "inst_np_logit": z_np_b,
                "inst_hv": hv_z,
                "gland_logits": gl_logits,
                "stain_mu_ch": ch_b,
                "stain_mu_ce": ce_b,
                "ct_prob": ct_p,
                "stain_aleatoric_std": ale_s,
            }
            l_mvo = mvo_loss(out_a, out_b, H_ab)
            l_np = np_self(out_a, out_b, H_ab, x_tho, mt_obs)
            l_swd = ms_swd(mu_ch, mu_ce, ch_tgt_u, ce_tgt_u, pred_mask=mt_obs, target_mask=tis)
            l_tt = two_tone(
                mu_ch, mu_ce, virt_he, z_np, bnd_z, gl_logits, x_tho, ch_tgt_u, ce_tgt_u, he_tgt_wb, mt_obs, tis
            )
            t_rv = teacher(virt_he)
            loop_gate = 1.0 if float(l_np["p_tis_mean"].item()) <= 0.30 else 0.0
            l_loop_np = loop_gate * (
                F.binary_cross_entropy_with_logits(t_rv["inst_np_logit"].float(), l_np["y_tilde"], reduction="none")
                * l_np["m_self"]
            ).sum() / (l_np["m_self"].sum() + 1.0)
            m_gr = mg_obs.clamp(0.0, 1.0).pow(0.5)
            l_gl = ((mu_ch.pow(2) + mu_ce.pow(2)) * m_gr).sum() / m_gr.sum().clamp(min=1.0)
            loss = (
                0.50 * l_mvo["mvo_total"]
                + 0.45 * l_np["total"]
                + 1.00 * l_swd["swd_total"]
                + 0.85 * l_tt["two_tone_total"]
                + 0.35 * l_tt["sharp_od"]
                + 0.15 * l_loop_np
                + 2.50 * l_gl
            )
            loss.backward()
            opt.step()
            cur_np, _, _, _ = _measure()
            np_hist.append(cur_np)

        np30, gl_np30, eosin30, leak30 = _measure()
        # Prove NP > 0.5 NEVER runs away or collapses across all 30 steps!
        self.assertGreaterEqual(min(np_hist), 0.08, msg=f"NP collapsed below 0.08: min={min(np_hist):.4f}")
        self.assertLessEqual(max(np_hist), 0.32, msg=f"NP ran away above 0.32: max={max(np_hist):.4f}")
        self.assertGreaterEqual(np30, 0.08)
        self.assertLessEqual(np30, 0.32)
        self.assertLessEqual(gl_np30, 0.02)
        self.assertLess(leak30, 0.005)
        # Prove eosin_stroma_fraction strongly increases rather than collapsing!
        self.assertGreater(eosin30, eosin0 + 0.35)
        self.assertGreaterEqual(eosin30, 0.45)

        # 4. Adversarial NP=0.99 saturation tests on both RealDomainNuclearSelfTrainingLoss & TwoTone loss.
        z_sat = torch.full((1, 1, 64, 64), 4.5, requires_grad=True)
        out_sat = {"inst_np_logit": z_sat, "gland_logits": torch.full((1, 3, 64, 64), -4.0)}
        res_sat = np_self(
            out_sat,
            {"inst_np_logit": z_sat.detach(), "gland_logits": out_sat["gland_logits"]},
            torch.eye(3).unsqueeze(0),
            x_tho,
            tis,
        )
        self.assertGreater(float(res_sat["upper_ceiling"].item()), 1.0)
        self.assertGreater(float(res_sat["glass_np"].item()), 1.0)
        res_sat["total"].backward()
        # Positive dL/dz pushes saturated logits strictly DOWN on both tissue & glass!
        self.assertGreater(float(z_sat.grad[tis > 0.5].mean().item()), 1e-5)
        self.assertGreater(float(z_sat.grad[tis < 0.5].mean().item()), 1e-5)

        ch_m = torch.full((1, 1, 64, 64), 0.35, requires_grad=True)
        ce_m = torch.full((1, 1, 64, 64), 0.18, requires_grad=True)
        he_m, _ = beer_lambert_render_torch(ch_m, ce_m, magnification="10X", i0=i0_wb)
        tt_sat = two_tone(
            ch_m, ce_m, he_m, torch.full((1, 1, 64, 64), 5.0), torch.zeros((1, 1, 64, 64)),
            torch.full((1, 3, 64, 64), -4.0), x_tho, ch_tgt, ce_tgt, he_tgt_wb, tis, tis,
        )
        # Top-28% optical chromatin quantile intersection guarantees m_stroma >= 60% even at NP=0.993!
        self.assertGreaterEqual(float(tt_sat["m_stroma_frac"].item()), 0.60)
        tt_sat["two_tone_total"].backward()
        self.assertGreater(float(ch_m.grad[tis > 0.5].mean().item()), 1e-6)  # strip muddy C_H down
        self.assertLess(float(ce_m.grad[tis > 0.5].mean().item()), -1e-6)    # drive rose-pink C_E up

    def test_wave41_overlap_sampler_colab_anonymized_lookup_symlink_and_md5(self) -> None:
        """Verify RealOverlapPairSampler resolves Colab /content/data/ctup_10x/train anonymized trees."""
        import cv2
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            raw_dir = tmp_p / "raw_extract" / "10X"
            raw_dir.mkdir(parents=True)
            cohort_root = tmp_p / "ctup_10x"
            train_root = cohort_root / "train"
            pat_hash = "a1b2c3d4e5f6"
            pat_dir = train_root / "10X" / "THO" / pat_hash / "PAT_01"
            pat_dir.mkdir(parents=True)

            rng = np.random.default_rng(2026)
            img_a = np.full((160, 160, 3), 192, dtype=np.uint8)
            for _ in range(60):
                cx, cy = int(rng.integers(14, 146)), int(rng.integers(14, 146))
                rad = int(rng.integers(3, 10))
                col = tuple(int(v) for v in rng.integers(35, 145, size=3))
                cv2.circle(img_a, (cx, cy), rad, col, -1)
            H_b_to_a = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            img_b = cv2.warpPerspective(
                img_a, np.linalg.inv(H_b_to_a), dsize=(160, 160), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            raw_a = raw_dir / "0310.tif"
            raw_b = raw_dir / "0311.tif"
            tifffile.imwrite(str(raw_a), img_a)
            tifffile.imwrite(str(raw_b), img_b)
            md5_a = hashlib.md5(raw_a.read_bytes()).hexdigest()
            md5_b = hashlib.md5(raw_b.read_bytes()).hexdigest()

            # Anonymized filenames matching lvtn_colab_runtime.py (`10x_{fhash}.tif`)
            anon_a = pat_dir / "10x_11111aaaaa.tif"
            anon_b = pat_dir / "10x_22222bbbbb.tif"
            os.symlink(raw_a.resolve(), anon_a)
            os.symlink(raw_b.resolve(), anon_b)

            manifest_p = tmp_p / "ctup_overlap_manifest.json"
            manifest_p.write_text(
                json.dumps(
                    {
                        "schema_version": "ctup_overlap_manifest_v1.0",
                        "split_summary": {"train": {"spanning_edges": 1}},
                        "groups": [
                            {
                                "split": "train",
                                "magnification": "10X",
                                "stain": "THO",
                                "patient_hash": pat_hash,
                                "components": [
                                    {
                                        "frames": [
                                            {"source_id": "0001", "md5": md5_a, "file": "0310.tif"},
                                            {"source_id": "0002", "md5": md5_b, "file": "0311.tif"},
                                        ],
                                        "chain_edges": [["0001", "0002"]],
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cache = _BoundedUInt8FrameCache(max_bytes=16 * 1024 * 1024)
            fallback = torch.zeros((2, 3, 64, 64))

            # (a) Parent `.frame_lookup_index.json` (exact Colab `/content/data/ctup_10x/.frame_lookup_index.json` layout)
            idx_p = cohort_root / ".frame_lookup_index.json"
            idx_p.write_text(
                json.dumps(
                    {
                        f"{pat_hash}|10X|THO|0310.tif": f"train/10X/THO/{pat_hash}/PAT_01/{anon_a.name}",
                        f"{pat_hash}|10X|THO|0311.tif": f"train/10X/THO/{pat_hash}/PAT_01/{anon_b.name}",
                    }
                ),
                encoding="utf-8",
            )
            s_idx = RealOverlapPairSampler(
                str(manifest_p), str(train_root), [anon_a, anon_b], cache, magnification="10X", patch_size=64, seed=2026
            )
            self.assertEqual(len(s_idx.edges), 1)
            _, _, H1, hits1 = s_idx.sample_batch(2, fallback, np.random.default_rng(7))
            self.assertEqual(hits1, 2)
            self.assertEqual(tuple(H1.shape), (2, 3, 3))

            # (b) Symlink target basename resolution WITHOUT `.frame_lookup_index.json`
            idx_p.unlink()
            s_sym = RealOverlapPairSampler(
                str(manifest_p), str(train_root), [anon_a, anon_b], cache, magnification="10X", patch_size=64, seed=2026
            )
            self.assertEqual(len(s_sym.edges), 1)
            _, _, _, hits2 = s_sym.sample_batch(1, fallback[:1], np.random.default_rng(9))
            self.assertEqual(hits2, 1)

            # (c) Hard-linked / copied anonymized files WITHOUT `.frame_lookup_index.json` -> MD5 fallback!
            anon_a.unlink()
            anon_b.unlink()
            os.link(raw_a, anon_a)
            os.link(raw_b, anon_b)
            s_md5 = RealOverlapPairSampler(
                str(manifest_p), str(train_root), [anon_a, anon_b], cache, magnification="10X", patch_size=64, seed=2026
            )
            self.assertEqual(len(s_md5.edges), 1)
            _, _, _, hits3 = s_md5.sample_batch(1, fallback[:1], np.random.default_rng(11))
            self.assertEqual(hits3, 1)

            # (d) Direct `edges` manifest with `train/...` prefix relative to `cohort_root`, while blocking `../`!
            direct_p = tmp_p / "direct_train_prefix.json"
            direct_p.write_text(
                json.dumps(
                    {
                        "edges": [
                            {
                                "split": "train",
                                "magnification": "10X",
                                "stain": "THO",
                                "view_a": f"train/10X/THO/{pat_hash}/PAT_01/{anon_a.name}",
                                "view_b": f"train/10X/THO/{pat_hash}/PAT_01/{anon_b.name}",
                                "H_a_to_b": np.linalg.inv(H_b_to_a).tolist(),
                            },
                            {
                                "split": "train",
                                "magnification": "10X",
                                "stain": "THO",
                                "view_a": "../raw_extract/10X/0310.tif",
                                "view_b": f"train/10X/THO/{pat_hash}/PAT_01/{anon_b.name}",
                                "H_a_to_b": np.linalg.inv(H_b_to_a).tolist(),
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            s_dir = RealOverlapPairSampler(
                str(direct_p), str(train_root), [anon_a, anon_b], cache, magnification="10X", patch_size=64, seed=2026
            )
            self.assertEqual(len(s_dir.edges), 1)  # traversal edge rejected, valid train/... edge resolved!

    def test_wave5_scale_alignment_05x_glas_crc_mosaic_and_hv_recomputation(self) -> None:
        """Verify Wave-5 0.5x scale alignment: 20X watershed -> INTER_AREA/NEAREST -> 10X HV, 0 224->256 upscale."""
        import cv2

        # 1. DifferentialAiryOTF default target_mpp=0.85 yields physical sigma_px in [0.95, 1.08].
        otf = DifferentialAiryOTF(source_na=0.75, target_na=0.25)
        self.assertAlmostEqual(otf.target_mpp, 0.85, places=4)
        self.assertGreater(otf.nominal_sigma_px, 0.95)
        self.assertLess(otf.nominal_sigma_px, 1.08)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            glas_dir = root / "GlaS"
            crc_dir = root / "CRC_VAL_HE_7K"
            glas_dir.mkdir(parents=True)
            (crc_dir / "TUM").mkdir(parents=True)

            # Build a realistic 20X (522x522) GlaS H&E image containing known 20X nuclei (radius=8px -> ~200 px^2 at 20X,
            # which MUST shrink to ~50 px^2 at 10X after 0.5x downsampling!).
            i0_wb = torch.tensor(CTUMP_WHITE_BALANCED_I0, dtype=torch.float32).view(1, 3, 1, 1)
            ch_20x = np.zeros((522, 522), dtype=np.float32)
            ce_20x = np.full((522, 522), 0.45, dtype=np.float32)
            anno_20x = np.zeros((522, 522), dtype=np.uint8)
            cv2.circle(anno_20x, (261, 261), 160, 1, -1)
            for gy in range(80, 460, 48):
                for gx in range(80, 460, 48):
                    cv2.circle(ch_20x, (gx, gy), 8, 1.05, -1)
            he_20x_t, _ = beer_lambert_render_torch(
                torch.from_numpy(ch_20x)[None, None], torch.from_numpy(ce_20x)[None, None], "10X", i0=i0_wb
            )
            he_20x_u8 = np.clip(he_20x_t[0].permute(1, 2, 0).numpy() * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(glas_dir / "g20x.bmp"), cv2.cvtColor(he_20x_u8, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(glas_dir / "g20x_anno.bmp"), anno_20x)

            # Build 20X (224x224) CRC TUM tiles with identical radius=8px 20X nuclei.
            crc_tile_u8 = he_20x_u8[60:284, 60:284].copy()
            for idx in range(4):
                tifffile.imwrite(str(crc_dir / "TUM" / f"TUM_{idx:03d}.tif"), crc_tile_u8)

            sampler = RealPublicGIPanopticSampler(str(root), magnification="10X", patch_size=256, seed=2026)

            # (a) GlaS 0.5x downsampling -> 10X nuclear areas drop ~4x (from ~200 px^2 -> [25, 95] px^2!)
            g_out = sampler._sample_glas(np.random.default_rng(17))
            self.assertEqual(g_out["he_rgb_01"].shape, (3, 256, 256))
            g_ids = np.unique(g_out["inst_map"])
            g_ids = g_ids[g_ids > 0]
            self.assertGreater(g_ids.size, 8)
            g_areas = np.bincount(g_out["inst_map"].ravel())[g_ids]
            self.assertGreaterEqual(float(np.median(g_areas)), 20.0)
            self.assertLessEqual(float(np.median(g_areas)), 95.0)
            self.assertLess(float(np.abs(g_out["hv_map"] - _compute_hv_maps(g_out["inst_map"])).max()), 1e-5)

            # (b) CRC 224x224 -> seamless 3x3 mosaic -> 0.5x downsample (NO 224->256 upscale!) -> 10X nuclear area <= 95 px^2
            c_out = sampler._sample_crc(np.random.default_rng(23))
            self.assertEqual(c_out["he_rgb_01"].shape, (3, 256, 256))
            c_ids = np.unique(c_out["inst_map"])
            c_ids = c_ids[c_ids > 0]
            self.assertGreater(c_ids.size, 8)
            c_areas = np.bincount(c_out["inst_map"].ravel())[c_ids]
            self.assertGreaterEqual(float(np.median(c_areas)), 20.0)
            self.assertLessEqual(float(np.median(c_areas)), 95.0)
            self.assertLess(float(np.abs(c_out["hv_map"] - _compute_hv_maps(c_out["inst_map"])).max()), 1e-5)

            # (c) Verify 70% GlaS / 30% CRC cohort mix ratio
            rng_mix = np.random.default_rng(2026)
            glas_hits = 0
            for _ in range(25):
                item = sampler.sample_one(rng_mix)
                if float(item["gland_mask"][0].mean()) > 0.10:
                    glas_hits += 1
            self.assertGreater(glas_hits, 11)

    def test_wave5_foundation_r3gan_burnin_phase_freeze_wiseft_and_return_feats(self) -> None:
        """Verify Wave-5 return_feats (0 new keys), Phase 0/1/2 freeze schedule, ARB-01 I0, soft chrom, & WiSE-FT."""
        # 1. BioSim2RealPanopticNet return_feats=True exposes (f2, f4, f8) with ZERO new parameters!
        net = BioSim2RealPanopticNet(base_ch=16, num_cell_classes=6, magnification="10X", dropout=0.0).eval()
        self.assertEqual(len(net.state_dict()), 182)
        x_in = torch.rand((2, 3, 64, 64))
        with torch.no_grad():
            o_base = net(x_in, return_feats=False)
            o_feat = net(x_in, return_feats=True)
        self.assertNotIn("enc_f2", o_base)
        self.assertEqual(tuple(o_feat["enc_f2"].shape), (2, 32, 32, 32))
        self.assertEqual(tuple(o_feat["enc_f4"].shape), (2, 64, 16, 16))
        self.assertEqual(tuple(o_feat["enc_f8"].shape), (2, 96, 8, 8))
        self.assertLess(float((o_base["virt_he_01"] - o_feat["virt_he_01"]).abs().max().item()), 1e-6)

        # 2. SoftDeadzoneBeerLambertChromatinLoss has 0.0 glass gradient & penalizes purple flooding (h_dom > 0.34).
        chrom_loss = _tb_losses.SoftDeadzoneBeerLambertChromatinLoss(magnification="10X", min_tissue_px=32)
        samp = generate_procedural_gi_sample(patch_size=64, magnification="10X", rng=np.random.default_rng(7))
        he_r = torch.from_numpy(samp["he_rgb_01"]).unsqueeze(0)
        tis = torch.from_numpy(samp["tissue_mask"]).unsqueeze(0)
        gl = (1.0 - tis).clamp(0.0, 1.0)
        ch_p = torch.full((1, 1, 64, 64), 0.70, requires_grad=True)  # flooded H > E -> h_dom ~ 1.0!
        ce_p = torch.full((1, 1, 64, 64), 0.10, requires_grad=True)
        lc, cl_logs = chrom_loss(ch_p, ce_p, tis, he_r, tis, gl)
        self.assertGreater(float(lc.item()), 0.5)
        self.assertGreater(cl_logs["chrom_hdom"], 0.80)
        lc.backward()
        # Eroded interior tissue mask -> exact 0.000000 gradient on open glass pixels!
        self.assertEqual(float(ch_p.grad[gl > 0.5].abs().max().item()), 0.0)
        self.assertGreater(float(ch_p.grad[tis > 0.5].mean().item()), 0.0)  # pushes flooded C_H down

        # 3. Phase 0 (burn-in freezes panoptic_net & EMA bit-for-bit) -> Phase 1 (unfrozen) -> Phase 2 (enc/panoptic frozen!)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrackBConfig(
                magnification="10X",
                patch_size=64,
                batch_size=2,
                base_ch=16,
                degrad_hidden=16,
                degrad_blocks=2,
                stage1_iters=1,
                stage2_iters=3,
                phase0_burnin_steps=1,
                phase1_end_step=2,
                save_every=3,
                use_amp=False,
                use_foundation_r3gan=True,
                mock_foundation_backbone=True,
                dual_scale_disc=False,
                nce_num_patches=32,
                out_dir=tmp,
                seed=2026,
            )
            tr = TrackBTrainer(cfg, device=torch.device("cpu"))
            w_init = {k: v.detach().clone() for k, v in tr.panoptic_net.state_dict().items()}
            ema_init = {k: v.detach().clone() for k, v in tr.panoptic_ema.state_dict().items()}

            # Step 0 (Phase 0 burn-in): panoptic_net & panoptic_ema MUST NOT move!
            m0 = tr.train_stage2_step(step=0, total_steps=3)
            self.assertEqual(m0["s2_phase"], 0.0)
            self.assertGreater(m0["s2_d_loss"], 0.0)
            for k, v in tr.panoptic_net.state_dict().items():
                self.assertEqual(float((v - w_init[k]).abs().max().item()), 0.0)
            for k, v in tr.panoptic_ema.state_dict().items():
                self.assertEqual(float((v - ema_init[k]).abs().max().item()), 0.0)

            # Step 1 (Phase 1 structural): both enc/panoptic and stain weights update; EMA tracks gently!
            m1 = tr.train_stage2_step(step=1, total_steps=3)
            self.assertEqual(m1["s2_phase"], 1.0)
            self.assertGreater(m1["s2_patch_nce"], 0.0)
            p1_ckpt = tr.save_checkpoint("p1_struct", stage1_done=True, stage2_step=1)
            enc_after_p1 = {
                k: v.detach().clone()
                for k, v in tr.panoptic_net.state_dict().items()
                if not k.startswith(("stage8_conv.", "global_attn.", "stain_up4.", "stain_up2.", "stain_refine.", "stain_od_head."))
            }
            stain_after_p1 = tr.panoptic_net.state_dict()["stain_od_head.weight"].detach().clone()

            # Step 2 (Phase 2 polish): enc + inst/ct/gland MUST stay frozen bit-for-bit while stain updates!
            m2 = tr.train_stage2_step(step=2, total_steps=3)
            self.assertEqual(m2["s2_phase"], 2.0)
            for k, ref_v in enc_after_p1.items():
                self.assertEqual(float((tr.panoptic_net.state_dict()[k] - ref_v).abs().max().item()), 0.0)
            self.assertGreater(
                float((tr.panoptic_net.state_dict()["stain_od_head.weight"] - stain_after_p1).abs().max().item()),
                0.0,
            )
            p2_ckpt = tr.save_checkpoint("p2_adv", stage1_done=True, stage2_step=2)

            # 4. Stage-selective BN-free WiSE-FT blend preserves enc/panoptic bit-for-bit & blends decoder_stain!
            blend_p = Path(tmp) / "track_b_wiseft.pt"
            _tb_trainer.apply_track_b_stage_selective_wiseft(
                str(p1_ckpt), str(p2_ckpt), str(blend_p), ctx_alpha=0.15, stain_alpha=0.30
            )
            p1_sd = torch.load(p1_ckpt, map_location="cpu", weights_only=True)["panoptic_ema"]
            p2_sd = torch.load(p2_ckpt, map_location="cpu", weights_only=True)["panoptic_ema"]
            bl_sd = torch.load(blend_p, map_location="cpu", weights_only=True)["panoptic_net"]
            self.assertEqual(len(bl_sd), 182)
            # Enc/panoptic alpha == 0.0 -> bit-exact match with Phase-1 parent!
            self.assertEqual(float((bl_sd["inst_head.weight"] - p1_sd["inst_head.weight"]).abs().max().item()), 0.0)
            # decoder_stain alpha == 0.30 -> exact linear interpolation!
            exp_stain = 0.70 * p1_sd["stain_od_head.weight"] + 0.30 * p2_sd["stain_od_head.weight"]
            self.assertLess(float((bl_sd["stain_od_head.weight"] - exp_stain).abs().max().item()), 1e-6)
            # strict=True load back into fresh BioSim2RealPanopticNet succeeds with 0 missing/unexpected keys!
            fresh_check = BioSim2RealPanopticNet(base_ch=16, num_cell_classes=6, magnification="10X")
            res_bl = fresh_check.load_state_dict(bl_sd, strict=True)
            self.assertEqual(len(res_bl.missing_keys), 0)
            self.assertEqual(len(res_bl.unexpected_keys), 0)


if __name__ == "__main__":
    unittest.main()

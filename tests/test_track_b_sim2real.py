"""Unit and E2E CPU smoke tests for Track B (`track_b_sim2real`).

Verifies all physical invariants, anti-steganography guarantees, 3x3 projective homographies,
exact planar Betti topology, 4-way panoptic hallucination decomposition, patient-cluster
conformal calibration, and end-to-end 2-stage training + `weights_only=True` checkpoint reload
in `<5s` on local CPU with zero warnings.
"""

from __future__ import annotations

import json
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
MultiViewOverlapEquivarianceLoss = _tb_losses.MultiViewOverlapEquivarianceLoss
calibrate_patient_cluster_conformal = _tb_losses.calibrate_patient_cluster_conformal
compute_2d_fft_log_psd_loss = _tb_losses.compute_2d_fft_log_psd_loss
compute_four_way_panoptic_audit = _tb_losses.compute_four_way_panoptic_audit
compute_hallucination_nonconformity_score = _tb_losses.compute_hallucination_nonconformity_score
compute_planar_betti_numbers = _tb_losses.compute_planar_betti_numbers

BioSim2RealPanopticNet = _tb_models.BioSim2RealPanopticNet
CompactHEPanopticTeacher = _tb_models.CompactHEPanopticTeacher
warp_feature_homography_3x3 = _tb_models.warp_feature_homography_3x3

STRAY_LIGHT_OD_CEILING = _tb_optics.STRAY_LIGHT_OD_CEILING
DifferentialAiryOTF = _tb_optics.DifferentialAiryOTF
MKTV8ForwardPhysics = _tb_optics.MKTV8ForwardPhysics
PRDegradNetV2 = _tb_optics.PRDegradNetV2
SyntheticNegativeControlSynthesizer = _tb_optics.SyntheticNegativeControlSynthesizer
beer_lambert_render_torch = _tb_optics.beer_lambert_render_torch
beer_lambert_unmix_torch = _tb_optics.beer_lambert_unmix_torch
compute_native_laplacian_var = _tb_optics.compute_native_laplacian_var
run_steganography_audit = _tb_optics.run_steganography_audit

TrackBConfig = _tb_trainer.TrackBConfig
TrackBTrainer = _tb_trainer.TrackBTrainer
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
                stage2_iters=2,
                save_every=2,
                use_amp=False,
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
            self.assertIn("he_teacher", loaded)

            metrics_lines = (Path(tmp) / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(metrics_lines), 4)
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


if __name__ == "__main__":
    unittest.main()

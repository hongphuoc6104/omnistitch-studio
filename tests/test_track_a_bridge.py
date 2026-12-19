"""Comprehensive Unit & E2E Smoke Test Suite for Track A (`track_a_bridge`).

Verifies (`<5s` on local CPU, `100%` active assertions, `0` warnings, `0` PII):
1. Architectural invariants: `0` BatchNorm2d, `0` InstanceNorm2d, `0` ConvTranspose2d, exact
   `PixelLayerNorm2d` glass-ratio invariance (`BIGR == 1.0`), and zero `1:1` dry-grit skip leak.
2. FP32 Beer-Lambert NNLS round-trip, clean-glass `I0` zero-OD gate, and physical dark-fold
   stray-light OD ceiling `[1.860, 1.667, 1.860]`.
3. Stochastic Flow Bridge & Shortcut `(t, d)` 1-to-2 NFE posterior sampling (`K=4..6`) directly
   outputting `(mean_he_rgb, od_epistemic_variance_map, hallucination_risk_score)`.
4. Unbalanced Sinkhorn OT (`eps=0.04, tau=0.30`) outlier mass relaxation (blood clots/folds).
5. Frans et al. (ICLR 2025) Shortcut self-consistency loss (`v(2d) == 0.5*(v(d) + v_next(d))`).
6. Exact `3x3` projective homography warping matching `cv2.warpPerspective` (rejecting `2x3`)
   and `L_mvo` overlap equivariance + posterior variance contraction/calibration gradients.
7. Overlap manifest loading (direct `H_a_to_b` + `ctup_overlap_manifest_v1.0`), zero-leakage
   split exclusion, and strict path containment against `..` traversal.
8. End-to-end 2-step CPU `TrackATrainer` CLI smoke test, `weights_only=True` safe checkpoint
   round-trip, visual PNG & JSON validation summaries, zero warnings, and zero PII/secrets.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
import warnings

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

STAGING_DIR = Path(__file__).resolve().parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

try:
    from trust_histology.track_a_bridge import (  # type: ignore  # noqa: E402
        CTUMP_SLIDE_I0,
        STRAY_LIGHT_OD_CEILING,
        BlurDownsample2d,
        BlurUpsample2d,
        CalibratedBeerLambertHead,
        MultiScaleConvolutionalSWDLoss,
        OptionalOpenPFMSWDLoss,
        OverlapStochasticBridgeNet,
        PhysicalODContextEncoder,
        PixelLayerNorm2d,
        SymBlurDownsample2d,
        SyntheticHistologySmokeDataset,
        TrackABridgeLossSuite,
        TrackATrainConfig,
        TrackATrainer,
        UnbalancedSinkhornOTCoupler,
        apply_stray_light_od_ceiling,
        blend_wise_ft_track_a,
        build_arg_parser,
        build_ot_aligned_od_target,
        compute_2d_hessian_eigenvalues,
        compute_ambiguity_diversity_loss,
        compute_anti_worm_morphology_loss,
        compute_domain_shared_od_tensor,
        compute_gi_cytology_safety_loss,
        compute_glass_and_stray_light_loss,
        compute_heme_exclusion_loss,
        compute_multiview_overlap_loss,
        compute_sb_lowpass_kinetic_loss,
        compute_shortcut_self_consistency_loss,
        contained_path,
        deconvolve_ctump_od,
        extract_physical_gland_conditioning,
        load_overlap_manifest,
        load_safe_weights,
        main as trainer_main,
        parse_args,
        run_smoke_test,
        warp_perspective_3x3_torch,
    )
except ImportError:
    from track_a_bridge import (  # noqa: E402
        CTUMP_SLIDE_I0,
        STRAY_LIGHT_OD_CEILING,
        BlurDownsample2d,
        BlurUpsample2d,
        CalibratedBeerLambertHead,
        MultiScaleConvolutionalSWDLoss,
        OptionalOpenPFMSWDLoss,
        OverlapStochasticBridgeNet,
        PhysicalODContextEncoder,
        PixelLayerNorm2d,
        SymBlurDownsample2d,
        SyntheticHistologySmokeDataset,
        TrackABridgeLossSuite,
        TrackATrainConfig,
        TrackATrainer,
        UnbalancedSinkhornOTCoupler,
        apply_stray_light_od_ceiling,
        blend_wise_ft_track_a,
        build_arg_parser,
        build_ot_aligned_od_target,
        compute_2d_hessian_eigenvalues,
        compute_ambiguity_diversity_loss,
        compute_anti_worm_morphology_loss,
        compute_domain_shared_od_tensor,
        compute_gi_cytology_safety_loss,
        compute_glass_and_stray_light_loss,
        compute_heme_exclusion_loss,
        compute_multiview_overlap_loss,
        compute_sb_lowpass_kinetic_loss,
        compute_shortcut_self_consistency_loss,
        contained_path,
        deconvolve_ctump_od,
        extract_physical_gland_conditioning,
        load_overlap_manifest,
        load_safe_weights,
        main as trainer_main,
        parse_args,
        run_smoke_test,
        warp_perspective_3x3_torch,
    )


def _make_tiny_batch(batch_size: int = 2, patch_size: int = 64) -> dict:
    ds = SyntheticHistologySmokeDataset(patch_size=patch_size, length=max(4, batch_size), seed=2026)
    items = [ds[i] for i in range(batch_size)]
    return {k: torch.stack([it[k] for it in items], dim=0) for k in items[0].keys()}


class TestTrackABridge(unittest.TestCase):
    def test_architecture_invariants_zero_bn_in_convtranspose_and_bigr(self) -> None:
        model = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2)
        bn_cnt = sum(1 for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)))
        in_cnt = sum(1 for m in model.modules() if isinstance(m, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)))
        ct_cnt = sum(1 for m in model.modules() if isinstance(m, nn.ConvTranspose2d))
        pln_cnt = sum(1 for m in model.modules() if isinstance(m, PixelLayerNorm2d))
        bd_cnt = sum(1 for m in model.modules() if isinstance(m, BlurDownsample2d))
        bu_cnt = sum(1 for m in model.modules() if isinstance(m, BlurUpsample2d))

        self.assertEqual(bn_cnt, 0)
        self.assertEqual(in_cnt, 0)
        self.assertEqual(ct_cnt, 0)
        self.assertGreater(pln_cnt, 0)
        self.assertEqual(bd_cnt, 4)
        self.assertGreaterEqual(bu_cnt, 4)

        # Verify exact spatial glass-ratio invariance of PixelLayerNorm2d (BIGR == 1.0)
        pln = PixelLayerNorm2d(16)
        torch.manual_seed(7)
        x_a = torch.randn(1, 16, 16, 16)
        x_b = x_a.clone()
        # Massively perturb outer border ("glass") pixels while keeping center 4x4 tissue fixed
        x_b[:, :, :4, :] = 25.0
        x_b[:, :, 12:, :] = -19.0
        y_a = pln(x_a)
        y_b = pln(x_b)
        center_diff = float((y_a[:, :, 6:10, 6:10] - y_b[:, :, 6:10, 6:10]).abs().max().item())
        self.assertLess(center_diff, 1e-6)

        # Verify CASE-045 Nyquist 1-px checkerboard grit is strongly attenuated in s_gland conditioning
        base = torch.full((1, 3, 64, 64), 0.2, dtype=torch.float32)
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        checker = (((yy + xx) % 2) * 2 - 1).float().view(1, 1, 64, 64) * 0.25
        c_clean = extract_physical_gland_conditioning(base, mag="10X")["s_gland"][:, 0:1]
        c_grit = extract_physical_gland_conditioning((base + checker).clamp(-1.0, 1.0), mag="10X")["s_gland"][:, 0:1]
        grit_leak = float((c_grit - c_clean).abs().mean().item())
        self.assertLess(grit_leak, 0.03)

    def test_beer_lambert_od_roundtrip_clean_glass_and_stray_light_ceiling(self) -> None:
        head = CalibratedBeerLambertHead(mag="10X", max_angle_deg=0.0, enforce_stray_light_ceiling=True)
        # 1. Linear-regime NNLS round-trip accuracy
        ch_in = torch.full((1, 1, 32, 32), 0.55, dtype=torch.float32)
        ce_in = torch.full((1, 1, 32, 32), 0.35, dtype=torch.float32)
        rgb_01 = head.synthesize_from_conc(ch_in, ce_in, m_glass=None, return_01=True)
        ch_rec, ce_rec = deconvolve_ctump_od(rgb_01, mag="10X")
        self.assertLess(float((ch_rec - ch_in).abs().max().item()), 1e-3)
        self.assertLess(float((ce_rec - ce_in).abs().max().item()), 1e-3)

        # 2. Clean-glass I0 zero-OD gate lock
        m_glass = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        m_glass[:, :, :16, :] = 1.0
        rgb_gl = head.synthesize_from_conc(ch_in, ce_in, m_glass=m_glass, return_01=True)
        i0_t = torch.tensor(CTUMP_SLIDE_I0, dtype=torch.float32).view(1, 3, 1, 1)
        glass_err = float((rgb_gl[:, :, :16, :] - i0_t).abs().max().item())
        self.assertLess(glass_err, 1e-5)

        # 3. Dark-fold stray-light OD ceiling [1.860, 1.667, 1.860]
        ch_huge = torch.full((1, 1, 16, 16), 12.0, dtype=torch.float32)
        ce_huge = torch.full((1, 1, 16, 16), 12.0, dtype=torch.float32)
        od_capped = head.conc_to_rgb_od(ch_huge, ce_huge, apply_ceiling=True)
        ceil_t = torch.tensor(STRAY_LIGHT_OD_CEILING, dtype=torch.float32).view(1, 3, 1, 1)
        self.assertTrue(bool((od_capped <= ceil_t + 1e-5).all().item()))
        # Below knee_ratio * ceiling stays exact identity
        od_normal = torch.tensor([0.8, 0.7, 0.5], dtype=torch.float32).view(1, 3, 1, 1)
        self.assertLess(float((apply_stray_light_od_ceiling(od_normal) - od_normal).abs().max().item()), 1e-6)

        # 4. Stray-light ceiling loss activates strictly above ceiling
        vh, ve = head.effective_stain_vectors()
        zeros_m = torch.zeros_like(ch_in)
        l_ok, m_ok = compute_glass_and_stray_light_loss(ch_in, ce_in, rgb_01, zeros_m, zeros_m, vh, ve)
        rgb_dark = head.synthesize_from_conc(ch_huge, ce_huge, return_01=True)
        l_hi, m_hi = compute_glass_and_stray_light_loss(
            ch_huge, ce_huge, rgb_dark, torch.zeros_like(ch_huge), torch.zeros_like(ch_huge), vh, ve
        )
        self.assertEqual(m_ok["loss_stray_light"], 0.0)
        self.assertGreater(m_hi["loss_stray_light"], 1.0)
        self.assertGreater(float(l_hi.item()), float(l_ok.item()))

    def test_stochastic_bridge_posterior_1_to_2_nfe_sampling(self) -> None:
        torch.manual_seed(2026)
        model = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2).eval()
        batch = _make_tiny_batch(batch_size=2, patch_size=64)
        x = batch["unstained"]

        with torch.no_grad():
            mean_1, var_1, risk_1 = model.sample_posterior(x, num_samples=4, nfe=1, seed=42)
            mean_2, var_2, risk_2 = model.sample_posterior(x, num_samples=6, nfe=2, seed=42)
            mean_2_rep, var_2_rep, risk_2_rep = model.sample_posterior(x, num_samples=6, nfe=2, seed=42)

        self.assertEqual(tuple(mean_1.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(var_1.shape), (2, 2, 64, 64))
        self.assertEqual(tuple(risk_1.shape), (2,))
        self.assertEqual(tuple(mean_2.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(var_2.shape), (2, 2, 64, 64))
        self.assertEqual(tuple(risk_2.shape), (2,))

        for t in (mean_1, var_1, risk_1, mean_2, var_2, risk_2):
            self.assertTrue(bool(torch.isfinite(t).all().item()))

        self.assertGreaterEqual(float(mean_2.min().item()), 0.0)
        self.assertLessEqual(float(mean_2.max().item()), 1.0)
        self.assertGreaterEqual(float(var_2.min().item()), 0.0)
        self.assertGreater(float(var_2.mean().item()), 1e-5)
        self.assertGreaterEqual(float(risk_2.min().item()), 0.0)
        self.assertLessEqual(float(risk_2.max().item()), 1.0)
        # Reproducible under fixed seed
        self.assertLess(float((mean_2 - mean_2_rep).abs().max().item()), 1e-6)
        self.assertLess(float((var_2 - var_2_rep).abs().max().item()), 1e-6)
        self.assertLess(float((risk_2 - risk_2_rep).abs().max().item()), 1e-6)

        # Clean glass pixels must carry zero epistemic variance
        pure_glass = torch.full((1, 3, 64, 64), 0.72 * 2.0 - 1.0, dtype=torch.float32)
        with torch.no_grad():
            _, var_gl, risk_gl = model.sample_posterior(pure_glass, num_samples=4, nfe=2, seed=7)
        self.assertLess(float(var_gl.max().item()), 1e-5)
        self.assertLess(float(risk_gl.max().item()), 1e-5)

    def test_unbalanced_sinkhorn_ot_outlier_relaxation(self) -> None:
        coupler = UnbalancedSinkhornOTCoupler(eps=0.04, tau_ot=0.30, queue_size=32, n_iters=25)
        torch.manual_seed(11)
        # 5 clean tissue targets in positive orthant
        y_feat = torch.randn(6, 16) * 0.1 + torch.tensor([1.0] * 8 + [0.0] * 8)
        # 5 well-matched inlier sources + 1 strong blood-clot/fold outlier orthogonal/opposite to all targets
        x_inliers = y_feat[:5] + torch.randn(5, 16) * 0.05
        x_outlier = torch.tensor([-1.0] * 8 + [2.0] * 8).unsqueeze(0)
        x_feat = torch.cat([x_inliers, x_outlier], dim=0)

        rho_in = torch.full((5,), 0.65)
        rho_x = torch.cat([rho_in, torch.tensor([0.99])], dim=0)
        rho_y = torch.full((6,), 0.65)

        pi_idx, ot_weights, row_mass = coupler.couple_with_weights(
            x_feat, y_feat, rho_tis_x=rho_x, rho_tis_y=rho_y
        )
        self.assertEqual(tuple(pi_idx.shape), (6,))
        self.assertTrue(bool(torch.isfinite(ot_weights).all().item()))
        self.assertTrue(bool(torch.isfinite(row_mass).all().item()))

        inlier_med = float(ot_weights[:5].median().item())
        outlier_w = float(ot_weights[5].item())
        self.assertLess(outlier_w, 0.55 * inlier_med)

    def test_shortcut_self_consistency_loss_and_td_conditioning(self) -> None:
        torch.manual_seed(2026)
        v1 = torch.randn(2, 2, 16, 16)
        v2 = torch.randn(2, 2, 16, 16)
        tau = torch.ones(2, 1, 16, 16)

        v_exact = 0.5 * (v1 + v2)
        l_zero = compute_shortcut_self_consistency_loss(v_exact, v1, v2, tau_gate=tau)
        self.assertLess(float(l_zero.item()), 1e-12)

        v_pred = (v_exact + 0.3).clone().detach().requires_grad_(True)
        l_pos = compute_shortcut_self_consistency_loss(v_pred, v1, v2, tau_gate=tau)
        self.assertGreater(float(l_pos.item()), 0.05)
        l_pos.backward()
        self.assertIsNotNone(v_pred.grad)
        self.assertTrue(bool(torch.isfinite(v_pred.grad).all().item()))
        self.assertGreater(float(v_pred.grad.abs().mean().item()), 0.0)

        # Verify (t, d) conditioning changes network velocity output
        model = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2).eval()
        batch = _make_tiny_batch(batch_size=1, patch_size=64)
        cond = extract_physical_gland_conditioning(batch["unstained"], mag="10X")
        c_t = cond["c0_dry"]
        z = model.sample_latent(1, (64, 64), device=c_t.device)
        with torch.no_grad():
            va = model.forward_velocity(c_t, t=0.1, d=0.25, cond=cond, z_latent=z)
            vb = model.forward_velocity(c_t, t=0.8, d=0.50, cond=cond, z_latent=z)
        self.assertGreater(float((va - vb).abs().mean().item()), 1e-5)

    def test_warp_perspective_3x3_matches_opencv_and_rejects_2x3(self) -> None:
        h, w = 48, 56
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")
        img_np = np.stack([np.sin(4.0 * xx), np.cos(4.0 * yy), 0.5 * (xx + yy)], axis=-1).astype(np.float32)

        # True non-affine projective 3x3 homography (H[2,0] != 0, H[2,1] != 0)
        H = np.array(
            [
                [0.98, -0.05, 3.2],
                [0.04, 1.01, -2.5],
                [1.1e-3, -8.0e-4, 1.0],
            ],
            dtype=np.float32,
        )
        cv_warped = cv2.warpPerspective(img_np, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)

        src_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
        H_t = torch.from_numpy(H).unsqueeze(0)
        th_warped, valid = warp_perspective_3x3_torch(src_t, H_t, out_hw=(h, w), border_margin_px=2.0)

        cv_t = torch.from_numpy(cv_warped).permute(2, 0, 1).unsqueeze(0)
        interior_mask = valid > 0.5
        self.assertGreater(int(interior_mask.sum().item()), 500)
        mae = float(((th_warped - cv_t).abs() * interior_mask.float()).sum().item() / (3.0 * float(interior_mask.sum().item())))
        self.assertLess(mae, 5e-3)

        # Strict 3x3 invariant: passing 2x3 affine matrix MUST fail loudly
        with self.assertRaises(ValueError):
            warp_perspective_3x3_torch(src_t, H_t[:, :2, :])

    def test_multiview_overlap_equivariance_and_posterior_contraction(self) -> None:
        H_id = torch.eye(3, dtype=torch.float32).unsqueeze(0)
        tau = torch.ones((1, 1, 24, 24), dtype=torch.float32)
        mu_b = torch.full((1, 2, 24, 24), 0.50, dtype=torch.float32)

        # Case 1: Tiny cross-view discrepancy + oversized variance -> gradient must CONTRACT variance (dL/dvar > 0)
        mu_a_close = torch.full((1, 2, 24, 24), 0.505, dtype=torch.float32)
        var_hi = torch.full((1, 2, 24, 24), 0.40, dtype=torch.float32, requires_grad=True)
        loss_contract, m_c = compute_multiview_overlap_loss(
            mu_a_close, var_hi, tau, mu_b, var_hi.detach(), tau, H_id
        )
        loss_contract.backward()
        self.assertIsNotNone(var_hi.grad)
        self.assertGreater(float(var_hi.grad.mean().item()), 0.0)
        self.assertGreater(m_c["mvo_valid_frac"], 0.7)

        # Case 2: Large cross-view discrepancy + tiny variance -> gradient must EXPAND variance (dL/dvar < 0)
        mu_a_far = torch.full((1, 2, 24, 24), 1.15, dtype=torch.float32)
        var_lo = torch.full((1, 2, 24, 24), 0.002, dtype=torch.float32, requires_grad=True)
        loss_expand, _ = compute_multiview_overlap_loss(
            mu_a_far, var_lo, tau, mu_b, var_lo.detach(), tau, H_id
        )
        loss_expand.backward()
        self.assertIsNotNone(var_lo.grad)
        self.assertLess(float(var_lo.grad.mean().item()), 0.0)

    def test_overlap_manifest_schemas_containment_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create dummy images for train patient vs leaked val patient
            train_dir = root / "10X" / "09dc1bb2b25a" / "tho"
            val_dir = root / "10X" / "530f967e2a24" / "tho"
            train_dir.mkdir(parents=True)
            val_dir.mkdir(parents=True)
            img = Image.fromarray(np.full((32, 32, 3), 180, dtype=np.uint8), mode="RGB")
            img.save(str(train_dir / "0001.tif"))
            img.save(str(train_dir / "0002.tif"))
            img.save(str(val_dir / "0001.tif"))
            img.save(str(val_dir / "0002.tif"))

            # 1. Direct H_a_to_b JSON manifest with zero-leakage split filtering
            direct_manifest = root / "direct_overlaps.json"
            direct_manifest.write_text(
                json.dumps(
                    [
                        {
                            "view_a": "10X/09dc1bb2b25a/tho/0001.tif",
                            "view_b": "10X/09dc1bb2b25a/tho/0002.tif",
                            "H_a_to_b": [[1, 0, 2], [0, 1, -1], [0, 0, 1]],
                            "patient_hash": "09dc1bb2b25a",
                            "split": "train",
                        },
                        {
                            "view_a": "10X/530f967e2a24/tho/0001.tif",
                            "view_b": "10X/530f967e2a24/tho/0002.tif",
                            "H_a_to_b": [[1, 0, 1], [0, 1, 0], [0, 0, 1]],
                            "patient_hash": "530f967e2a24",
                            "split": "train",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            edges_direct = load_overlap_manifest(
                direct_manifest, data_root=root, excluded_hashes={"530f967e2a24"}, allowed_split="train"
            )
            self.assertEqual(len(edges_direct), 1)
            self.assertEqual(edges_direct[0]["patient_hash"], "09dc1bb2b25a")
            self.assertEqual(edges_direct[0]["H_a_to_b"].shape, (3, 3))

            # 2. ctup_overlap_manifest_v1.0 schema (groups -> components -> frames + chain_edges)
            v1_manifest = root / "ctup_overlap_manifest.json"
            v1_manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "ctup_overlap_manifest_v1.0",
                        "groups": [
                            {
                                "patient_hash": "09dc1bb2b25a",
                                "split": "train",
                                "magnification": "10X",
                                "stain": "THO",
                                "components": [
                                    {
                                        "component_id": "component_000",
                                        "frames": [
                                            {"source_id": "0000", "file": "0001.tif"},
                                            {"source_id": "0001", "file": "0002.tif"},
                                        ],
                                        "chain_edges": [["0000", "0001"]],
                                    }
                                ],
                            },
                            {
                                "patient_hash": "530f967e2a24",
                                "split": "val",
                                "magnification": "10X",
                                "stain": "THO",
                                "components": [
                                    {
                                        "component_id": "component_000",
                                        "frames": [
                                            {"source_id": "0000", "file": "0001.tif"},
                                            {"source_id": "0001", "file": "0002.tif"},
                                        ],
                                        "chain_edges": [["0000", "0001"]],
                                    }
                                ],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            edges_v1 = load_overlap_manifest(
                v1_manifest, data_root=root, excluded_hashes={"530f967e2a24"}, allowed_split="train", mag="10X"
            )
            self.assertEqual(len(edges_v1), 1)
            self.assertEqual(edges_v1[0]["patient_hash"], "09dc1bb2b25a")

            # 3. Path traversal rejection (AGENTS.md §4.1)
            with self.assertRaises(ValueError):
                contained_path(root, "../escape.tif")

    def test_e2e_trainer_smoke_cli_safe_checkpoint_and_zero_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_run"
            t0 = time.perf_counter()
            buf = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with contextlib.redirect_stdout(buf):
                    summary = trainer_main(
                        [
                            "--smoke-test",
                            "--out-dir",
                            str(out_dir),
                            "--iters",
                            "2",
                            "--batch-size",
                            "2",
                            "--save-every",
                            "2",
                            "--device",
                            "cpu",
                        ]
                    )
            elapsed = time.perf_counter() - t0
            self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["steps_completed"], 2)
            self.assertLess(elapsed, 8.0)

            last_ckpt_p = out_dir / "checkpoints" / "last.pt"
            best_ckpt_p = out_dir / "checkpoints" / "best_safe_weights.pt"
            val_json_p = out_dir / "val_summary.json"
            metrics_p = out_dir / "train_metrics.jsonl"
            panels = list((out_dir / "val_panels").glob("*.png"))

            self.assertTrue(last_ckpt_p.is_file())
            self.assertTrue(best_ckpt_p.is_file())
            self.assertTrue(val_json_p.is_file())
            self.assertTrue(metrics_p.is_file())
            self.assertGreaterEqual(len(panels), 1)

            # Verify strict weights_only=True reload for BOTH full & lightweight checkpoints
            raw_last = torch.load(str(last_ckpt_p), map_location="cpu", weights_only=True)
            self.assertIn("safe_state_dict", raw_last)
            self.assertIn("ema_safe_state_dict", raw_last)
            self.assertEqual(raw_last["step"], 2)

            reloaded_model, raw_best = load_safe_weights(best_ckpt_p, use_ema=True, map_location="cpu")
            self.assertEqual(raw_best["step"], 2)
            for k, v in raw_best["ema_safe_state_dict"].items():
                self.assertEqual(float((reloaded_model.state_dict()[k] - v).abs().max().item()), 0.0)

            val_summary = json.loads(val_json_p.read_text(encoding="utf-8"))
            self.assertEqual(val_summary["step"], 2)
            self.assertLessEqual(val_summary["stray_light_max_excess"], 1e-5)
            self.assertLess(val_summary["glass_od_leak"], 1e-3)

            # Verify visual PNG panel has valid 6-tile horizontal layout
            with Image.open(str(panels[0])) as pim:
                self.assertEqual(pim.size, (64 * 6, 64))

            # Verify --resume auto continues cleanly from step 2 -> step 3
            with contextlib.redirect_stdout(io.StringIO()):
                resumed = trainer_main(
                    [
                        "--smoke-test",
                        "--out-dir",
                        str(out_dir),
                        "--iters",
                        "3",
                        "--batch-size",
                        "2",
                        "--save-every",
                        "1",
                        "--resume",
                        "auto",
                        "--device",
                        "cpu",
                    ]
                )
            self.assertEqual(resumed["steps_completed"], 2)  # smoke_test caps iters<=2 cleanly without crashing

            # Verify direct TrackATrainer resume step 2 -> step 3 and bf16 autocast FP32 OD invariant
            cfg_res = TrackATrainConfig(
                out_dir=str(out_dir),
                iters=3,
                batch_size=2,
                patch_size=64,
                base_ch=16,
                save_every=1,
                val_every=1,
                log_every=1,
                mvo_train_samples=2,
                num_posterior_samples=2,
                d_burnin_iters=0,
                adv_ramp_iters=0,
                nce_num_patches=32,
                disc_mock_backbone=True,
                disc_dual_scale=False,
                resume="auto",
                device="cpu",
                smoke_test=False,
            )
            r3 = TrackATrainer(cfg_res).train()
            self.assertEqual(r3["steps_completed"], 3)

            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                x_bf = _make_tiny_batch(batch_size=1, patch_size=64)["unstained"]
                m_bf, v_bf, r_bf = reloaded_model.sample_posterior(x_bf, num_samples=4, nfe=2, seed=9)
            self.assertEqual(m_bf.dtype, torch.float32)
            self.assertEqual(v_bf.dtype, torch.float32)
            self.assertEqual(r_bf.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(m_bf).all().item()))

    def test_static_hygiene_zero_pii_and_clean_ast(self) -> None:
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        secret_re = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|storage_state\.json)")
        # Scan either staging directory or integrated package directory cleanly
        scan_root = STAGING_DIR / "track_a_bridge" if (STAGING_DIR / "track_a_bridge").is_dir() else STAGING_DIR
        py_files = sorted(scan_root.rglob("*.py")) + [Path(__file__).resolve()]
        seen = []
        for pf in py_files:
            rp = pf.resolve()
            if rp not in seen:
                seen.append(rp)
        self.assertGreaterEqual(len(seen), 5)
        for pf in seen:
            src = pf.read_text(encoding="utf-8")
            ast.parse(src, filename=str(pf))
            self.assertIsNone(email_re.search(src), f"Email pattern detected in {pf.name}")
            self.assertIsNone(secret_re.search(src), f"Secret pattern detected in {pf.name}")

    def test_a1_mvo_direct_mc_calibration_and_a3_fresh_best_checkpoint(self) -> None:
        # Bug A1 regression: direct MC NLL + base_var dominance penalty prevent base_var_od from starving mc_var
        H_id = torch.eye(3, dtype=torch.float32).unsqueeze(0)
        tau = torch.ones((1, 1, 24, 24), dtype=torch.float32)
        mu_a = torch.full((1, 2, 24, 24), 0.90, dtype=torch.float32)
        mu_b = torch.full((1, 2, 24, 24), 0.40, dtype=torch.float32)
        mc_lo = torch.full((1, 2, 24, 24), 0.0005, dtype=torch.float32, requires_grad=True)
        bv_hi = torch.full((1, 2, 24, 24), 0.030, dtype=torch.float32, requires_grad=True)
        var_tot = mc_lo + bv_hi
        loss_mvo, m_dict = compute_multiview_overlap_loss(
            mu_a, var_tot, tau, mu_b, var_tot.detach(), tau, H_id,
            mc_var_a=mc_lo, mc_var_b=mc_lo.detach(), base_var_a=bv_hi, base_var_b=bv_hi.detach(),
        )
        loss_mvo.backward()
        self.assertIsNotNone(mc_lo.grad)
        self.assertIsNotNone(bv_hi.grad)
        # Tiny MC variance gets strong negative gradient (expand!), while oversized base_var > 2*mc_var is penalized
        self.assertLess(float(mc_lo.grad.mean().item()), -1.0)
        self.assertGreater(m_dict["loss_mvo_mc_cal"], 0.0)

        # Inference posterior_scale amplifies stochastic K-sample spread while keeping clean glass at 0.0
        model = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2).eval()
        x = _make_tiny_batch(batch_size=1, patch_size=64)["unstained"]
        with torch.no_grad():
            d1 = model.sample_posterior_detailed(x, num_samples=4, nfe=2, seed=19, posterior_scale=1.0)
            d2 = model.sample_posterior_detailed(x, num_samples=4, nfe=2, seed=19, posterior_scale=2.2)
        self.assertGreater(float(d2["mc_var_od"].mean().item()), float(d1["mc_var_od"].mean().item()))

        # Bug A3 regression: save_every not divisible by val_every must still run fresh validation & reward Spearman
        s_bad_cal = TrackATrainer._compute_best_checkpoint_score({}, {"overlap_od_mae": 0.145, "glass_od_leak": 0.001, "var_error_spearman": 0.10})
        s_good_cal = TrackATrainer._compute_best_checkpoint_score({}, {"overlap_od_mae": 0.155, "glass_od_leak": 0.001, "var_error_spearman": 0.56})
        self.assertLess(s_good_cal, s_bad_cal)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrackATrainConfig(
                out_dir=tmp,
                mag="10X",
                iters=3,
                batch_size=2,
                patch_size=64,
                base_ch=16,
                save_every=3,
                val_every=2,
                log_every=1,
                mvo_train_samples=2,
                num_posterior_samples=2,
                d_burnin_iters=0,
                adv_ramp_iters=0,
                nce_num_patches=32,
                disc_mock_backbone=True,
                disc_dual_scale=False,
                device="cpu",
                smoke_test=False,
            )
            res = TrackATrainer(cfg).train()
            self.assertEqual(int(res["val_summary"]["step"]), 3)
            best_ckpt = torch.load(Path(tmp) / "checkpoints" / "best_safe_weights.pt", map_location="cpu", weights_only=True)
            self.assertIn(int(best_ckpt["step"]), (2, 3))

    def test_wave4_crypt_goblet_vacuole_preservation_and_worm_ridge_suppression(self) -> None:
        # Synthetic 128x128 circular intestinal crypt with round mucin goblet vacuoles + basal nuclei
        sz = 128
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        cy, cx = 64.0, 64.0
        rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

        # Continuous pale-gray brightfield tissue background (~0.48) inside circular lamina propria (r <= 56)
        # surrounded by neutral slide glass (~0.75) outside
        img = np.full((sz, sz, 3), 0.75, dtype=np.float32)
        tissue_disk = rad <= 56.0
        img[tissue_disk] = 0.50

        # Central open crypt lumen (r <= 11) + 4 circular goblet mucin vacuoles (r = 6.5) around crypt ring
        vac_mask = rad <= 11.0
        goblet_centers = [(64.0, 39.0, 6.5), (64.0, 89.0, 6.5), (39.0, 64.0, 6.5), (89.0, 64.0, 6.5)]
        for gy, gx, gr in goblet_centers:
            vac_mask |= ((yy - gy) ** 2 + (xx - gx) ** 2) <= (gr * gr)
        img[vac_mask] = 0.74

        # 8 compact basal nuclei (r = 3.5) near outer crypt rim
        nuc_mask = np.zeros((sz, sz), dtype=bool)
        for k in range(8):
            ang = k * (2.0 * np.pi / 8.0) + 0.35
            ny = cy + 44.0 * np.sin(ang)
            nx = cx + 44.0 * np.cos(ang)
            d2 = (yy - ny) ** 2 + (xx - nx) ** 2
            blob = np.exp(-d2 / (2.0 * 3.0 ** 2))
            img = np.clip(img - 0.22 * blob[..., None], 0.05, 0.98)
            nuc_mask |= d2 <= 9.0

        x_m11 = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        cond = extract_physical_gland_conditioning(x_m11, mag="10X")

        # Goblet vacuoles & central lumen must stay cleanly detected and gated to near-zero OD
        vac_t = torch.from_numpy(vac_mask).unsqueeze(0).unsqueeze(0)
        stroma_mask = tissue_disk & (~vac_mask) & (~nuc_mask)
        stroma_t = torch.from_numpy(stroma_mask).unsqueeze(0).unsqueeze(0)

        lumen_on_vac = float(cond["m_lumen_clean"][vac_t].mean().item())
        self.assertGreater(lumen_on_vac, 0.45)

        # Build realistic coupled real-H&E concentration target (65% rose-pink stroma, 25% dark-plum nuclei)
        c1_ref = torch.zeros((1, 2, sz, sz), dtype=torch.float32)
        c1_ref[:, 0:1] = 0.10 * torch.from_numpy(stroma_mask.astype(np.float32)) + 0.65 * torch.from_numpy(
            nuc_mask.astype(np.float32)
        )
        c1_ref[:, 1:2] = 0.42 * torch.from_numpy((stroma_mask | nuc_mask).astype(np.float32))
        c1_tgt = build_ot_aligned_od_target(cond, c1_ref, z_latent=None)

        # 1. Vacuoles stay clean pale/white (low C_H, C_E) instead of ringed by DoG purple ridges
        vac_od_mean = float((c1_tgt[:, 0:1][vac_t] + c1_tgt[:, 1:2][vac_t]).mean().item())
        self.assertLess(vac_od_mean, 0.20)
        # 2. Continuous stroma preserves smooth rose-pink Eosin balance (never bleached white)
        stroma_ce = float(c1_tgt[:, 1:2][stroma_t].mean().item())
        stroma_pink_frac = float((c1_tgt[:, 1:2][stroma_t] > c1_tgt[:, 0:1][stroma_t]).float().mean().item())
        self.assertGreater(stroma_ce, 0.20)
        self.assertGreater(stroma_pink_frac, 0.55)

        # 3. Anti-worm morphology loss strictly penalizes 1D Turing sinusoidal worms MORE than compact blobs
        t_y, t_x = torch.meshgrid(
            torch.arange(64, dtype=torch.float32), torch.arange(64, dtype=torch.float32), indexing="ij"
        )
        worms_ch = (0.45 + 0.35 * torch.sin(2.0 * np.pi * t_x / 14.0)).view(1, 1, 64, 64)
        blobs_ch = torch.full((1, 1, 64, 64), 0.10, dtype=torch.float32)
        for by in (16.0, 32.0, 48.0):
            for bx in (16.0, 32.0, 48.0):
                blobs_ch = blobs_ch + 0.70 * torch.exp(-((t_y - by) ** 2 + (t_x - bx) ** 2) / (2.0 * 3.0 ** 2)).view(
                    1, 1, 64, 64
                )
        ce_uni = torch.full((1, 1, 64, 64), 0.40, dtype=torch.float32)
        tau_64 = torch.ones((1, 1, 64, 64), dtype=torch.float32)
        c_worms = torch.cat([worms_ch, ce_uni], dim=1).requires_grad_(True)
        c_blobs = torch.cat([blobs_ch, ce_uni], dim=1)
        l_worms, m_worms = compute_anti_worm_morphology_loss(c_worms, c_blobs, tau_64, mag="10X")
        l_blobs, m_blobs = compute_anti_worm_morphology_loss(c_blobs, c_blobs, tau_64, mag="10X")
        self.assertGreater(m_worms["loss_morph_ridge"], m_blobs["loss_morph_ridge"] + 0.05)
        self.assertGreater(float(l_worms.item()), float(l_blobs.item()))
        l_worms.backward()
        self.assertIsNotNone(c_worms.grad)
        self.assertTrue(bool(torch.isfinite(c_worms.grad).all().item()))

        # 4. 4-scale (4, 8, 16, 32) Patch-SWD activates crypt-scale bank_32_sub4 cleanly
        ms_swd = MultiScaleConvolutionalSWDLoss(num_projections=16, max_tokens=256)
        self.assertEqual(ms_swd.scales, (4, 8, 16, 32))
        self.assertTrue(hasattr(ms_swd, "bank_32_sub4"))
        c_worms_det = c_worms.detach().clone().requires_grad_(True)
        l_swd_diff = ms_swd(c_worms_det, c_blobs, m_tissue_pred=tau_64, m_tissue_tgt=tau_64)
        l_swd_same = ms_swd(c_blobs, c_blobs, m_tissue_pred=tau_64, m_tissue_tgt=tau_64)
        self.assertGreater(float(l_swd_diff.item()), float(l_swd_same.item()) + 1e-3)
        l_swd_diff.backward()
        self.assertIsNotNone(c_worms_det.grad)

    def test_wave4_anucleate_rbc_heme_suppresses_ch_and_routes_to_eosin(self) -> None:
        sz = 96
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        img = np.full((sz, sz, 3), 0.74, dtype=np.float32)

        # Extravasated biconcave anucleate RBC discs (strong green/blue hemoglobin Q-band absorption)
        rbc_mask = np.zeros((sz, sz), dtype=bool)
        for cy, cx, r in ((28.0, 30.0, 6.2), (34.0, 56.0, 6.0), (62.0, 34.0, 6.0), (66.0, 62.0, 6.2)):
            dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            disc = dist <= r
            img[disc] = np.array([0.65, 0.41, 0.34], dtype=np.float32)
            rbc_mask |= disc

        # Control achromatic dark nucleus (equal RGB optical attenuation -> zero delta_heme)
        nuc_mask = ((yy - 48.0) ** 2 + (xx - 78.0) ** 2) <= 25.0
        img[nuc_mask] = np.array([0.34, 0.34, 0.34], dtype=np.float32)

        x_m11 = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        cond = extract_physical_gland_conditioning(x_m11, mag="10X")
        rbc_t = torch.from_numpy(rbc_mask).unsqueeze(0).unsqueeze(0)
        nuc_t = torch.from_numpy(nuc_mask).unsqueeze(0).unsqueeze(0)

        self.assertGreater(float(cond["m_rbc"][rbc_t].mean().item()), 0.90)
        self.assertLess(float(cond["m_rbc"][nuc_t].mean().item()), 0.05)

        # Model posterior inference suppresses C_H -> ~0 on RBCs and routes to eosinophilic C_E
        model = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2).eval()
        with torch.no_grad():
            post = model.sample_posterior_detailed(x_m11, num_samples=4, nfe=2, seed=2026)
        ch_pred = post["mean_conc"][:, 0:1]
        ce_pred = post["mean_conc"][:, 1:2]
        self.assertLess(float(ch_pred[rbc_t].mean().item()), 0.05)
        self.assertGreater(float(ce_pred[rbc_t].mean().item()), 0.35)

        # Differentiable L_heme pushes false-positive purple RBC predictions down in C_H and up in C_E
        c_false_purple = torch.cat(
            [torch.full((1, 1, sz, sz), 0.70), torch.full((1, 1, sz, sz), 0.05)], dim=1
        ).requires_grad_(True)
        l_heme = compute_heme_exclusion_loss(c_false_purple, cond["delta_heme"], cond["m_rbc"])
        self.assertGreater(float(l_heme.item()), 0.50)
        l_heme.backward()
        self.assertIsNotNone(c_false_purple.grad)
        self.assertGreater(float(c_false_purple.grad[:, 0:1][rbc_t].mean().item()), 0.0)
        self.assertLess(float(c_false_purple.grad[:, 1:2][rbc_t].mean().item()), 0.0)

        # LAW-04 guard: OptionalOpenPFMSWDLoss rejects non-allowlisted external evaluation judge
        dummy_teacher = nn.Linear(3, 3)
        with self.assertRaises(ValueError):
            OptionalOpenPFMSWDLoss(teacher=dummy_teacher, teacher_name="sealed_external_judge")

    def test_wave4_mc_var_non_zero_grad_latent_target_and_yaml_ema_resume(self) -> None:
        torch.manual_seed(2026)
        model = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2).train()
        batch = _make_tiny_batch(batch_size=2, patch_size=64)
        cond = extract_physical_gland_conditioning(batch["unstained"], mag="10X")
        ch_y, ce_y = deconvolve_ctump_od((batch["he"] * 0.5 + 0.5).clamp(0.0, 1.0), mag="10X")
        c1_y = torch.cat([ch_y, ce_y], dim=1)

        # 1. GENOT-style latent-coupled target varies across z draws on tissue while staying 0 on glass
        z1 = model.sample_latent(2, (64, 64), device=c1_y.device)
        z2 = model.sample_latent(2, (64, 64), device=c1_y.device)
        t1 = build_ot_aligned_od_target(cond, c1_y, z_latent=z1)
        t2 = build_ot_aligned_od_target(cond, c1_y, z_latent=z2)
        tis = cond["tau_gate"] > 0.5
        self.assertGreater(float((t1 - t2).abs().mean(dim=1, keepdim=True)[tis].mean().item()), 0.005)
        gl = cond["m_glass"] > 0.9
        if int(gl.sum().item()) >= 16:
            self.assertLess(float((t1[:, 0:1] + t1[:, 1:2])[gl].max().item()), 1e-4)

        # 2. End-to-end L_mvo backward delivers non-zero finite gradients to z_inj_* and uncertainty_head
        post_a = model.sample_posterior_detailed(batch["overlap_a"], num_samples=2, nfe=2)
        post_b = model.sample_posterior_detailed(batch["overlap_b"], num_samples=2, nfe=2)
        loss_mvo, mvo_m = compute_multiview_overlap_loss(
            mu_a=post_a["mean_conc"],
            var_a=post_a["od_epistemic_variance_map"],
            tau_a=post_a["tau_gate"],
            mu_b=post_b["mean_conc"],
            var_b=post_b["od_epistemic_variance_map"],
            tau_b=post_b["tau_gate"],
            H_a_to_b=batch["H_a_to_b"],
            mc_var_a=post_a["mc_var_od"],
            mc_var_b=post_b["mc_var_od"],
            base_var_a=post_a["base_var_od"],
            base_var_b=post_b["base_var_od"],
            num_mc_samples=2,
        )
        loss_mvo.backward()
        self.assertGreater(mvo_m["loss_mvo_mc_cal"], 0.0)
        z_inj_grad = float(model.z_inj_1_4.proj[-1].weight.grad.abs().mean().item())
        unc_grad = float(model.uncertainty_head.out_conv.bias.grad.abs().mean().item())
        self.assertGreater(z_inj_grad, 0.0)
        self.assertGreater(unc_grad, 0.0)

        # 3. YAML config wiring + CLI override precedence (Wave-5 v2 defaults)
        repo_root = Path(__file__).resolve().parent.parent
        yaml_p = repo_root / "configs" / "track_a_stochastic_bridge.yaml"
        self.assertTrue(yaml_p.is_file())
        self.assertIsNotNone(build_arg_parser())
        cfg_yaml = parse_args(["--config", str(yaml_p), "--lr", "0.00012"])
        self.assertEqual(cfg_yaml.arch_version, "v2")
        self.assertTrue(cfg_yaml.use_wave5_r3gan)
        self.assertFalse(cfg_yaml.use_heuristic_ot_target)
        self.assertEqual(cfg_yaml.base_ch, 48)
        self.assertEqual(cfg_yaml.disc_backbone, "kaiko_vitb8")
        self.assertAlmostEqual(cfg_yaml.w_gan, 1.00, places=6)
        self.assertAlmostEqual(cfg_yaml.w_nce, 1.00, places=6)
        self.assertAlmostEqual(cfg_yaml.w_idt, 1.00, places=6)
        self.assertAlmostEqual(cfg_yaml.w_swd_kaiko, 0.80, places=6)
        self.assertAlmostEqual(cfg_yaml.w_div, 0.60, places=6)
        self.assertAlmostEqual(cfg_yaml.w_heme, 1.50, places=6)
        self.assertAlmostEqual(cfg_yaml.w_mvo, 0.85, places=6)
        self.assertAlmostEqual(cfg_yaml.lr_d, 7.5e-5, places=8)
        self.assertAlmostEqual(cfg_yaml.lr, 0.00012, places=6)

        # 4. EMA num_updates & best_val_score persist across resume + run_smoke_test hook works
        with tempfile.TemporaryDirectory() as tmp:
            res_s = run_smoke_test(out_dir=tmp, steps=2, batch_size=2, seed=2026, device="cpu")
            self.assertEqual(res_s["steps_completed"], 2)
            ckpt_last = torch.load(Path(tmp) / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt_last["schema"], "track_a_bridge_safe_ckpt_v2")
            self.assertEqual(int(ckpt_last["ema_num_updates"]), 2)
            self.assertIn("val_worm_ridge_index", res_s["val_summary"])
            self.assertIn("val_base_to_mc_ratio", res_s["val_summary"])

            trainer_res = TrackATrainer(
                TrackATrainConfig(
                    out_dir=tmp,
                    iters=3,
                    batch_size=2,
                    patch_size=64,
                    base_ch=16,
                    save_every=1,
                    val_every=1,
                    d_burnin_iters=0,
                    adv_ramp_iters=0,
                    nce_num_patches=32,
                    disc_mock_backbone=True,
                    disc_dual_scale=False,
                    resume="auto",
                    device="cpu",
                )
            )
            self.assertEqual(trainer_res.ema.num_updates, 2)
            self.assertTrue(np.isfinite(trainer_res.best_val_score))

    def test_wave4_strict_checkpoint_load_step_5000_archive(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        rel_sub = Path("weights_archive") / "lvtn_trust_calibrated_2026" / "track_a_stochastic_bridge_10x" / "safe_weights_step_005000.pt"
        candidates = [
            repo_root / rel_sub,
            repo_root.parent.parent / rel_sub,
            Path.home() / "Desktop" / "CTU_P" / rel_sub,
        ]
        ckpt_path = next((p for p in candidates if p.is_file()), None)
        if ckpt_path is None:
            # CI fallback when mirrored archive binaries are not mounted: verify strict load via temp roundtrip
            with tempfile.TemporaryDirectory() as tmp:
                run_smoke_test(out_dir=tmp, steps=1, batch_size=2, seed=2026, device="cpu")
                model_rt, ckpt_rt = load_safe_weights(
                    Path(tmp) / "checkpoints" / "best_safe_weights.pt", use_ema=True, map_location="cpu"
                )
                self.assertEqual(int(ckpt_rt["step"]), 1)
                self.assertGreater(sum(p.numel() for p in model_rt.parameters()), 0)
            return

        model, raw = load_safe_weights(ckpt_path, use_ema=True, map_location="cpu")
        model.eval()
        self.assertEqual(int(raw["step"]), 5000)
        self.assertEqual(len(model.state_dict()), 184)

        # Verify strict-loaded step 5000 checkpoint suppresses anucleate RBC C_H FP via physical heme gate
        sz = 64
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        rbc_img = np.full((sz, sz, 3), 0.74, dtype=np.float32)
        rbc_mask = ((yy - 32.0) ** 2 + (xx - 32.0) ** 2) <= 36.0
        rbc_img[rbc_mask] = np.array([0.65, 0.41, 0.34], dtype=np.float32)
        x_rbc = torch.from_numpy(rbc_img).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        with torch.no_grad():
            post = model.sample_posterior_detailed(x_rbc, num_samples=2, nfe=1, seed=2026)
        self.assertTrue(bool(torch.isfinite(post["mean_he_rgb"]).all().item()))
        rbc_t = torch.from_numpy(rbc_mask).unsqueeze(0).unsqueeze(0)
        self.assertLess(float(post["mean_conc"][:, 0:1][rbc_t].mean().item()), 0.05)
        self.assertGreater(float(post["mean_conc"][:, 1:2][rbc_t].mean().item()), 0.35)

        # Also verify strict=True reload of Wave-4 step 400 checkpoint when present alongside step 5000
        ckpt_s400 = ckpt_path.parent / "safe_weights_step_000400.pt"
        if ckpt_s400.is_file():
            model_400, raw_400 = load_safe_weights(ckpt_s400, use_ema=True, map_location="cpu")
            self.assertEqual(int(raw_400["step"]), 400)
            self.assertEqual(len(model_400.state_dict()), 184)

    def test_wave41_multistep_gd_frangi_ridge_reduction_and_lapvar_ceiling(self) -> None:
        # 1. Wave-4.1 Root Cause #1: Strictly non-zero gradient on pure 1D ridges (lam1 < 0, lam2 == 0)
        #    AND 25-step multi-step dynamical Adam GD monotonically driving Frangi WRI < 0.080!
        sz = 64
        yy, xx = torch.meshgrid(
            torch.arange(sz, dtype=torch.float32), torch.arange(sz, dtype=torch.float32), indexing="ij"
        )
        worms_init = (0.45 + 0.35 * torch.sin(2.0 * np.pi * xx / 14.0)).view(1, 1, sz, sz)
        ce_const = torch.full((1, 1, sz, sz), 0.45, dtype=torch.float32)
        tau_ones = torch.ones((1, 1, sz, sz), dtype=torch.float32)

        # Compact circular nuclei reference (lam1 ~ lam2 < 0) must stay below WRI threshold
        blobs_ref = torch.full((1, 1, sz, sz), 0.12, dtype=torch.float32)
        for by in (16.0, 32.0, 48.0):
            for bx in (16.0, 32.0, 48.0):
                blobs_ref = blobs_ref + 0.65 * torch.exp(
                    -((yy - by) ** 2 + (xx - bx) ** 2) / (2.0 * 3.0 ** 2)
                ).view(1, 1, sz, sz)
        c_blobs = torch.cat([blobs_ref, ce_const], dim=1)
        _, m_blobs = compute_anti_worm_morphology_loss(c_blobs, c_blobs, tau_ones, mag="10X")
        self.assertLess(m_blobs["loss_morph_wri"], 0.085)

        ch_param = worms_init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([ch_param], lr=0.05)
        wri_trace = []
        first_grad_abs = 0.0
        for step_i in range(25):
            opt.zero_grad(set_to_none=True)
            c_cur = torch.cat([ch_param, ce_const], dim=1)
            loss_m, m_cur = compute_anti_worm_morphology_loss(c_cur, c_blobs, tau_ones, mag="10X")
            wri_trace.append(float(m_cur["loss_morph_wri"]))
            loss_m.backward()
            self.assertIsNotNone(ch_param.grad)
            self.assertTrue(bool(torch.isfinite(ch_param.grad).all().item()))
            if step_i == 0:
                first_grad_abs = float(ch_param.grad.abs().mean().item())
            opt.step()
            with torch.no_grad():
                ch_param.clamp_(0.0, 2.0)

        # Measure post-step-25 Frangi WRI
        with torch.no_grad():
            _, m_final = compute_anti_worm_morphology_loss(
                torch.cat([ch_param, ce_const], dim=1), c_blobs, tau_ones, mag="10X"
            )
        wri_init = wri_trace[0]
        wri_mid = wri_trace[10]
        wri_final = float(m_final["loss_morph_wri"])
        self.assertGreater(first_grad_abs, 1e-5)
        self.assertGreater(wri_init, 0.20)
        self.assertLess(wri_mid, wri_init)
        self.assertLess(wri_final, 0.080)
        self.assertLess(wri_final, 0.35 * wri_init)

        # 2. Wave-4.1 Root Cause #3: Asymmetric upper LapVar ceiling (> 1.35x) strongly penalizes oversharpening
        suite = TrackABridgeLossSuite(mag="10X")
        m_lum_zero = torch.zeros((1, 1, sz, sz), dtype=torch.float32)
        c_matched = c_blobs.clone().detach().requires_grad_(True)
        # Add sharp high-frequency violet rim artifacts (~3x LapVar)
        hi_freq = (0.14 * torch.sin(2.0 * np.pi * xx / 4.0) * torch.cos(2.0 * np.pi * yy / 4.0)).view(1, 1, sz, sz)
        c_oversharp = torch.cat([(blobs_ref + hi_freq).clamp(min=0.0), ce_const], dim=1).detach().requires_grad_(True)
        l_match = suite._od_contrast_sharpness_loss(c_matched, c_blobs, tau_ones, m_lum_zero)
        l_over = suite._od_contrast_sharpness_loss(c_oversharp, c_blobs, tau_ones, m_lum_zero)
        self.assertGreater(float(l_over.item()), float(l_match.item()) + 0.50)
        l_over.backward()
        self.assertIsNotNone(c_oversharp.grad)
        self.assertTrue(bool(torch.isfinite(c_oversharp.grad).all().item()))
        self.assertGreater(float(c_oversharp.grad.abs().mean().item()), 1e-5)

        # 3. Wave-4.1 Root Cause #2: Tightened m_lumen_clean spares pale yellowish stroma (<0.05) while keeping clear vacuole (>0.50)
        sz_p = 128
        yy_p, xx_p = np.mgrid[0:sz_p, 0:sz_p].astype(np.float32)
        rad_p = np.sqrt((yy_p - 64.0) ** 2 + (xx_p - 64.0) ** 2)
        img_p = np.full((sz_p, sz_p, 3), 0.75, dtype=np.float32)
        tis_disk = rad_p <= 56.0
        # Pale continuous yellowish brightfield stroma (typical CTUMP 10X lamina propria)
        img_p[tis_disk] = np.array([0.60, 0.58, 0.44], dtype=np.float32)
        vac_center = rad_p <= 9.0
        img_p[vac_center] = np.array([0.74, 0.74, 0.74], dtype=np.float32)
        x_p = torch.from_numpy(img_p).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        cond_p = extract_physical_gland_conditioning(x_p, mag="10X")
        stroma_p = torch.from_numpy(tis_disk & (rad_p >= 14.0)).unsqueeze(0).unsqueeze(0)
        vac_p = torch.from_numpy(vac_center).unsqueeze(0).unsqueeze(0)
        self.assertLess(float(cond_p["m_lumen_clean"][stroma_p].mean().item()), 0.05)
        self.assertGreater(float(cond_p["m_lumen_clean"][vac_p].mean().item()), 0.50)

    def test_wave5_v2_encoder_arb01_diversity_burnin_and_wiseft(self) -> None:
        torch.manual_seed(2026)
        # 1. Wave-5 OverlapStochasticBridgeNet v2 invariants: 0 BN, 0 IN, 0 ConvTranspose, BIGR == 1.0, SymBlurDownsample2d
        m_v2 = OverlapStochasticBridgeNet(mag="10X", base_ch=16, latent_ch=4, default_nfe=2, arch_version="v2")
        self.assertEqual(sum(1 for m in m_v2.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))), 0)
        self.assertEqual(sum(1 for m in m_v2.modules() if isinstance(m, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d))), 0)
        self.assertEqual(sum(1 for m in m_v2.modules() if isinstance(m, nn.ConvTranspose2d)), 0)
        self.assertIsInstance(m_v2.e_img, PhysicalODContextEncoder)
        self.assertGreaterEqual(sum(1 for m in m_v2.modules() if isinstance(m, SymBlurDownsample2d)), 8)

        # 2. Shared E_img PatchNCE deep taps (1/4, 1/4, 1/8, 1/16 — zero 1:1 / 1/2 raw taps) & differentiable OD
        batch = _make_tiny_batch(batch_size=2, patch_size=64)
        x_m11 = batch["unstained"]
        taps_u = m_v2.encode_nce_features(x_m11, is_unstained=True)
        self.assertEqual([tuple(f.shape) for f in taps_u], [(2, 48, 16, 16), (2, 48, 16, 16), (2, 64, 8, 8), (2, 96, 4, 4)])

        # 3. ARB-01 Dual-Mode Illumination Readout: native i0_override renders darker RAW glass while WB keeps CTUMP_SLIDE_I0
        i0_raw = torch.tensor([0.706, 0.718, 0.706], dtype=torch.float32).view(1, 3, 1, 1).expand(2, 3, 1, 1)
        with torch.no_grad():
            post_wb = m_v2.sample_posterior_detailed(x_m11, num_samples=2, nfe=2, seed=17)
            post_raw = m_v2.sample_posterior_detailed(x_m11, num_samples=2, nfe=2, seed=17, i0_override=i0_raw)
        self.assertLess(float(post_raw["mean_he_rgb"].mean().item()), float(post_wb["mean_he_rgb"].mean().item()) - 0.10)
        # Underlying Beer-Lambert OD concentrations stay identical across illumination readout modes!
        self.assertLess(float((post_wb["mean_conc"] - post_raw["mean_conc"]).abs().max().item()), 1e-6)

        # 4. Mode-seeking diversity L_div delivers strictly non-zero repulsive gradient when c1(z1) ~= c1(z2) on ambiguous tissue
        cond = extract_physical_gland_conditioning(x_m11, mag="10X")
        z1 = m_v2.sample_latent(2, (64, 64), device=x_m11.device)
        z2 = m_v2.sample_latent(2, (64, 64), device=x_m11.device)
        c_col = torch.full((2, 2, 64, 64), 0.30, dtype=torch.float32, requires_grad=True)
        c_col2 = (c_col.detach() + 0.001).clone().requires_grad_(True)
        l_div, div_m = compute_ambiguity_diversity_loss(c_col, c_col2, z1, z2, cond["opt_ambiguity"], cond["tau_gate"])
        self.assertGreater(float(l_div.item()), 1e-4)
        self.assertGreaterEqual(div_m["div_l2_mean"], 0.0)
        l_div.backward()
        self.assertIsNotNone(c_col.grad)
        self.assertGreater(float(c_col.grad.abs().mean().item()), 1e-6)

        # 5. Low-Pass Kinetic Anchor L_SB-LP & GI Cytology Safety Floor execute cleanly in FP32
        ch_y, ce_y = deconvolve_ctump_od((batch["he"] * 0.5 + 0.5).clamp(0.0, 1.0), mag="10X")
        c1_y = torch.cat([ch_y, ce_y], dim=1)
        c_pred_test = torch.full((2, 2, 64, 64), 0.40, dtype=torch.float32, requires_grad=True)
        l_sb, sb_m = compute_sb_lowpass_kinetic_loss(
            c_pred_test, cond["d_dry"], c1_y, cond["tau_gate"], velocities=[c_pred_test, c_pred_test * 0.5]
        )
        l_gi, l_wri, gi_m = compute_gi_cytology_safety_loss(
            c_pred_test, c1_y, cond["m_tissue"], cond["m_lumen_clean"], mag="10X"
        )
        self.assertTrue(bool(torch.isfinite(l_sb + l_gi + l_wri).item()))
        self.assertIn("loss_sb_lp", sb_m)
        self.assertIn("gi_wri", gi_m)

        # 6. Stage-1A warm-start burn-in freezes G & G_ema 100% + Stage-3 stateless WiSE-FT blend roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            p_dir = Path(tmp) / "parent"
            c_dir = Path(tmp) / "child"
            out_blend = Path(tmp) / "wiseft_blended.pt"
            run_smoke_test(out_dir=str(p_dir), steps=1, batch_size=2, seed=2026, device="cpu")
            parent_ckpt = p_dir / "checkpoints" / "best_safe_weights.pt"

            # Warm-start child with 1 burn-in step -> G weights MUST remain bit-exact during burn-in!
            raw_before = torch.load(str(parent_ckpt), map_location="cpu", weights_only=True)["ema_safe_state_dict"]
            cfg_bi = TrackATrainConfig(
                out_dir=str(c_dir),
                iters=1,
                batch_size=2,
                patch_size=64,
                base_ch=16,
                save_every=1,
                val_every=1,
                log_every=1,
                d_burnin_iters=1,
                adv_ramp_iters=1,
                nce_num_patches=32,
                disc_mock_backbone=True,
                disc_dual_scale=False,
                init_from=str(parent_ckpt),
                device="cpu",
            )
            res_bi = TrackATrainer(cfg_bi).train()
            self.assertEqual(res_bi["last_metrics"]["in_burnin"], 1.0)
            raw_after = torch.load(str(c_dir / "checkpoints" / "best_safe_weights.pt"), map_location="cpu", weights_only=True)["safe_state_dict"]
            max_drift = max(float((raw_before[k].float() - raw_after[k].float()).abs().max().item()) for k in raw_before)
            self.assertEqual(max_drift, 0.0)

            # Now run 1 active polish step (d_burnin_iters=0) & verify Layer-Selective WiSE-FT blend!
            c2_dir = Path(tmp) / "child_polish"
            cfg_pol = TrackATrainConfig(
                out_dir=str(c2_dir),
                iters=1,
                batch_size=2,
                patch_size=64,
                base_ch=16,
                save_every=1,
                val_every=1,
                log_every=1,
                d_burnin_iters=0,
                adv_ramp_iters=0,
                nce_num_patches=32,
                disc_mock_backbone=True,
                disc_dual_scale=False,
                init_from=str(parent_ckpt),
                freeze_uncertainty_head=True,
                device="cpu",
            )
            TrackATrainer(cfg_pol).train()
            child_ckpt = c2_dir / "checkpoints" / "best_safe_weights.pt"

            blended_payload = blend_wise_ft_track_a(parent_ckpt, child_ckpt, out_blend)
            self.assertTrue(out_blend.is_file())
            self.assertEqual(blended_payload["schema"], "track_a_bridge_safe_ckpt_v2")
            m_blend, _ = load_safe_weights(out_blend, use_ema=True, map_location="cpu")
            self.assertEqual(m_blend.arch_version, "v2")
            # Uncertainty head has alpha=0.00 -> MUST stay bit-exact with parent!
            for k in m_blend.state_dict():
                if k.startswith("uncertainty_head."):
                    self.assertEqual(float((m_blend.state_dict()[k] - raw_before[k]).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

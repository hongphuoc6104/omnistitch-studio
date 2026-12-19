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
        OverlapStochasticBridgeNet,
        PixelLayerNorm2d,
        SyntheticHistologySmokeDataset,
        TrackABridgeLossSuite,
        TrackATrainConfig,
        TrackATrainer,
        UnbalancedSinkhornOTCoupler,
        apply_stray_light_od_ceiling,
        compute_glass_and_stray_light_loss,
        compute_multiview_overlap_loss,
        compute_shortcut_self_consistency_loss,
        contained_path,
        deconvolve_ctump_od,
        extract_physical_gland_conditioning,
        load_overlap_manifest,
        load_safe_weights,
        main as trainer_main,
        warp_perspective_3x3_torch,
    )
except ImportError:
    from track_a_bridge import (  # noqa: E402
        CTUMP_SLIDE_I0,
        STRAY_LIGHT_OD_CEILING,
        BlurDownsample2d,
        BlurUpsample2d,
        CalibratedBeerLambertHead,
        OverlapStochasticBridgeNet,
        PixelLayerNorm2d,
        SyntheticHistologySmokeDataset,
        TrackABridgeLossSuite,
        TrackATrainConfig,
        TrackATrainer,
        UnbalancedSinkhornOTCoupler,
        apply_stray_light_od_ceiling,
        compute_glass_and_stray_light_loss,
        compute_multiview_overlap_loss,
        compute_shortcut_self_consistency_loss,
        contained_path,
        deconvolve_ctump_od,
        extract_physical_gland_conditioning,
        load_overlap_manifest,
        load_safe_weights,
        main as trainer_main,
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
            self.assertLess(elapsed, 4.5)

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
                device="cpu",
                smoke_test=False,
            )
            res = TrackATrainer(cfg).train()
            self.assertEqual(int(res["val_summary"]["step"]), 3)
            best_ckpt = torch.load(Path(tmp) / "checkpoints" / "best_safe_weights.pt", map_location="cpu", weights_only=True)
            self.assertIn(int(best_ckpt["step"]), (2, 3))


if __name__ == "__main__":
    unittest.main()

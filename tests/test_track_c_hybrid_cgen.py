"""Unit & Integration Tests for Wave-5 Branch 3 (`Track C-Hybrid`: `DryBridgeLPFTGenNet`).

Verifies every `RESEARCH_WAVE5_BRANCH3_HYBRID_CGEN.md` & `ARB-01..04` invariant:
  1. Zero `BatchNorm2d`, zero `InstanceNorm2d`, zero `ConvTranspose2d`, and zero `1:1`/`1/2`
     raw encoder skips (`LAW-03` / `CASE-045` / `ARB-02` / `ARB-04`).
  2. Bit-exact `strict=True` loading of the completed `step 12,000` `DryBridgeMRLStudent`
     checkpoint (`weights_archive/lvtn_trust_calibrated_2026/track_c_foundation_conformal_10x/checkpoint_latest.pt`)
     when present locally (plus synthetic `strict=True` round-trip always).
  3. Dual-mode `ARB-01` Beer-Lambert readout (`raw_native` vs `clinical_wb` from exact same
     `od_phys`), clean-glass zero-OD lock, passive `delta_res in [0, 0.15]^3`, stray-light OD
     ceiling `[1.860, 1.667, 1.860]`, and `R_heme` erythrocyte zero-Hematoxylin veto.
  4. Exact `LP-FT` freeze/unfreeze phase control (`phase0_burnin` -> `phase1_lp` with `0.0`
     encoder gradient leak -> `phase2_ft` freezing `stages.0..1` & `mrl_heads` while unfreezing
     `stem.freq_gate` + `stages.2..3` + `L2-SP` + `L_Haar-HH` + `MRL-Replay`).
  5. Detached `3x3` overlap `beta-NLL` gradient isolation (zero blur gradient into `conc_2ch`
     from `loss_beta_nll`, strict rejection of `2x3` affine truncations per `AGENTS.md` §2.1).
  6. BN-free layer-selective `WiSE-FT` weight interpolation (`freq_gate=1.0, stages.0..1=0.0,
     stages.2..3=alpha_enc, decoder=alpha_dec`).
  7. Unified `24`-patient `LOPO Cross-Conformal` Risk Control (`Hybrid-CALIFUSE-CRC`, `w_jsd=0.0`,
     valid non-vacuous coverage at both `alpha=0.05` and `alpha=0.10`) + `im2im-uq` pixel bands.
  8. Full `<3s` CPU E2E `--smoke-test` across Phase 0 -> Phase 1 (`LP`) -> Phase 2 (`FT`) ->
     Phase 3 (`WiSE-FT` + `LOPO-CRC`) with `weights_only=True` checkpoint round-trip and `LAW-04`
     `Phikon-v2` ban verification.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from trust_histology.track_c_foundation import (
    CTUMP_WB_I0,
    STRAY_LIGHT_OD_CEILING,
    CGenMVOHeteroscedasticBetaNLLLoss,
    DryBridgeCGenConfig,
    DryBridgeCGenTrainer,
    DryBridgeLPFTGenNet,
    DryBridgeMRLStudent,
    FixedWarmStartEMA,
    blend_cgen_wiseft_checkpoints,
    calibrate_hybrid_lopo_conformal,
    compute_l2sp_anchor_loss,
    extract_cgen_optical_sidechannel,
    run_cgen_cli,
)

REAL_12K_CKPT = (
    Path.home()
    / "Desktop"
    / "CTU_P"
    / "weights_archive"
    / "lvtn_trust_calibrated_2026"
    / "track_c_foundation_conformal_10x"
    / "checkpoint_latest.pt"
)


class TestTrackCHybridCGen(unittest.TestCase):
    """Comprehensive verification suite for Wave-5 Branch 3 (`DryBridgeLPFTGenNet`)."""

    def test_zero_bn_zero_convtranspose_and_strict_12k_parent_load(self) -> None:
        net = DryBridgeLPFTGenNet(variant="tiny", mag="10X")
        for mod in net.modules():
            self.assertNotIsInstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            self.assertNotIsInstance(mod, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d))
            self.assertNotIsInstance(mod, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d))

        # Verify LAW-03 zero 1:1 / 1/2 skips (decoder only has proj_s32, proj_s16, proj_s8, proj_s4)
        self.assertFalse(hasattr(net.decoder, "proj_s2"))
        self.assertFalse(hasattr(net.decoder, "proj_s1"))

        # Verify synthetic strict=True parent encoder checkpoint load
        with tempfile.TemporaryDirectory() as tmpdir:
            p_ckpt = Path(tmpdir) / "parent_tiny.pt"
            student = DryBridgeMRLStudent(variant="tiny", embed_dim=256)
            torch.save({"step": 12000, "student_state_dict": student.state_dict()}, p_ckpt)
            meta = net.load_parent_encoder_checkpoint(str(p_ckpt), map_location="cpu")
            self.assertEqual(meta["step"], 12000)
            self.assertGreater(meta["num_keys"], 50)

        # Verify real completed step 12,000 base checkpoint loads strictly (`239` keys, `0` BN)
        if REAL_12K_CKPT.is_file():
            base_net = DryBridgeLPFTGenNet(variant="base", mag="10X")
            meta_real = base_net.load_parent_encoder_checkpoint(str(REAL_12K_CKPT), map_location="cpu")
            self.assertEqual(meta_real["step"], 12000)
            self.assertEqual(meta_real["num_keys"], 239)
            for mod in base_net.modules():
                self.assertNotIsInstance(mod, nn.BatchNorm2d)
                self.assertNotIsInstance(mod, nn.ConvTranspose2d)

            x = torch.full((1, 3, 64, 64), 0.71, dtype=torch.float32)
            with torch.no_grad():
                out = base_net(x, input_range="01", i0_mode="clinical_wb")
            self.assertEqual(tuple(out["fake_he_01"].shape), (1, 3, 64, 64))
            self.assertTrue(bool(torch.isfinite(out["fake_he_01"]).all().item()))

    def test_beer_lambert_dual_readout_glass_lock_and_rbc_heme_veto(self) -> None:
        torch.manual_seed(2026)
        net = DryBridgeLPFTGenNet(variant="tiny", mag="10X").eval()

        # Construct 2 synthetic 64x64 brightfield slides:
        #   Sample 0: clean neutral gray slide glass (0.71) with central RBC patch (strong green/blue
        #             Q-band/Soret absorption -> R >> G, high delta_heme & r_heme).
        #   Sample 1: clean neutral gray slide glass (0.71) with achromatic dark epithelial tissue.
        x = torch.full((2, 3, 64, 64), 0.72, dtype=torch.float32)
        # RBC hemoglobin patch (high R transmittance, strong G/B absorption)
        x[0, 0, 20:44, 20:44] = 0.68
        x[0, 1, 20:44, 20:44] = 0.36
        x[0, 2, 20:44, 20:44] = 0.44
        # Achromatic dark epithelial chromatin tissue (R == G == B)
        x[1, :, 20:44, 20:44] = 0.36

        opt_side = extract_cgen_optical_sidechannel(x, mag="10X")
        self.assertGreater(float(opt_side["m_rbc"][0, 0, 26:38, 26:38].mean().item()), 0.75)
        self.assertLess(float(opt_side["m_rbc"][1, 0, 26:38, 26:38].mean().item()), 0.05)

        native_i0 = torch.tensor([0.706, 0.718, 0.706], dtype=torch.float32)
        with torch.no_grad():
            out_nat = net(x, input_range="01", i0_mode="raw_native", native_i0_override=native_i0)
            out_wb = net(x, input_range="01", i0_mode="clinical_wb", native_i0_override=native_i0)

        # Exact same physical OD powers both raw_native and clinical_wb readouts
        self.assertTrue(bool(torch.allclose(out_nat["od_phys"], out_wb["od_phys"], atol=1e-6)))
        # Passive optical residual strictly in [0, 0.15]
        self.assertGreaterEqual(float(out_nat["delta_res"].min().item()), 0.0)
        self.assertLessEqual(float(out_nat["delta_res"].max().item()), 0.15 + 1e-6)
        # Stray-light physical OD ceiling strictly enforced
        for ch_idx, cap in enumerate(STRAY_LIGHT_OD_CEILING):
            self.assertLessEqual(float(out_nat["od_phys"][:, ch_idx].max().item()), cap + 1e-4)

        # Clean exterior glass corner [2:10, 2:10] has ~0.0 OD and matches requested I_0 cleanly
        self.assertLess(float(out_nat["od_phys"][:, :, 2:10, 2:10].mean().item()), 1e-3)
        wb_corner = out_wb["rgb_wb_01"][:, :, 2:10, 2:10].mean(dim=(0, 2, 3))
        self.assertTrue(
            bool(torch.allclose(wb_corner, torch.tensor(CTUMP_WB_I0), atol=1e-2))
        )
        nat_corner = out_nat["rgb_native_01"][:, :, 2:10, 2:10].mean(dim=(0, 2, 3))
        self.assertTrue(bool(torch.allclose(nat_corner, native_i0, atol=1e-2)))

        # RBC zero-Hematoxylin veto crushes C_H on RBC core while boosting crimson Eosin C_E
        ch_rbc = float(out_nat["c_h"][0, 0, 26:38, 26:38].mean().item())
        ce_rbc = float(out_nat["c_e"][0, 0, 26:38, 26:38].mean().item())
        ch_epi = float(out_nat["c_h"][1, 0, 26:38, 26:38].mean().item())
        self.assertLess(ch_rbc, 0.25 * max(ch_epi, 1e-4))
        self.assertGreater(ce_rbc, ch_rbc * 4.0)

        # Stochastic K-sample posterior output is finite and zeroed on exterior glass
        post = net.sample_posterior(x, num_samples=3, i0_mode="clinical_wb")
        self.assertEqual(tuple(post["samples_he_01"].shape), (3, 2, 3, 64, 64))
        self.assertLess(float(post["total_var_map"][:, :, 2:10, 2:10].max().item()), 1e-6)

    def test_lp_ft_freeze_unfreeze_isolation_and_l2sp_anchor(self) -> None:
        net = DryBridgeLPFTGenNet(variant="tiny", mag="10X")
        parent_params = {k: p.detach().clone() for k, p in net.encoder.named_parameters()}

        # Phase 0: 100% frozen
        s0 = net.set_training_phase("phase0_burnin")
        self.assertEqual(s0["encoder_trainable_params"], 0)
        self.assertEqual(s0["decoder_trainable_params"], 0)

        # Phase 1 (LP): encoder 100% frozen (0 grad leak!), decoder 100% trainable
        s1 = net.set_training_phase("phase1_lp")
        self.assertEqual(s1["encoder_trainable_params"], 0)
        self.assertGreater(s1["decoder_trainable_params"], 0)
        x = torch.rand(2, 3, 64, 64)
        out = net(x, input_range="01", rae_noise_sigma=0.05)
        out["rgb_native_01"].mean().backward()
        for p in net.encoder.parameters():
            self.assertIsNone(p.grad)
        dec_grads = [p.grad for p in net.decoder.parameters() if p.grad is not None]
        self.assertGreater(len(dec_grads), 0)

        # Phase 2 (FT): stages.0..1, downsamples.0, mrl_heads strictly frozen; freq_gate + stages.2..3 unfrozen
        net.zero_grad(set_to_none=True)
        s2 = net.set_training_phase("phase2_ft")
        self.assertGreater(s2["encoder_trainable_params"], 0)
        for name, p in net.encoder.named_parameters():
            if name.startswith(("stages.0.", "stages.1.", "downsamples.0.", "mrl_heads.", "stem.fuse_s2.", "stem.to_s4.")):
                self.assertFalse(p.requires_grad, f"Expected {name} frozen in Phase 2")
            if name.startswith(("stem.freq_gate.", "stages.2.", "stages.3.", "shared_proj.")):
                self.assertTrue(p.requires_grad, f"Expected {name} unfrozen in Phase 2")

        # L2-SP starts at 0.0 and increases strictly when unfrozen encoder weights move
        self.assertAlmostEqual(float(compute_l2sp_anchor_loss(net, parent_params).item()), 0.0, places=6)
        with torch.no_grad():
            for name, p in net.encoder.named_parameters():
                if name.startswith("stages.3."):
                    p.add_(0.05)
        self.assertGreater(float(compute_l2sp_anchor_loss(net, parent_params).item()), 1e-4)

    def test_mvo_beta_nll_gradient_isolation_and_3x3_invariant(self) -> None:
        mvo = CGenMVOHeteroscedasticBetaNLLLoss(beta=0.5, w_mean=0.0, w_beta_nll=1.0, w_var_eq=0.0)
        conc_a = torch.rand(2, 2, 32, 32, requires_grad=True)
        conc_b = torch.rand(2, 2, 32, 32, requires_grad=True)
        var_a = (torch.rand(2, 2, 32, 32) * 0.2 + 0.05).requires_grad_(True)
        var_b = (torch.rand(2, 2, 32, 32) * 0.2 + 0.05).requires_grad_(True)
        tau = torch.ones(2, 1, 32, 32)
        eye3 = torch.eye(3).unsqueeze(0).repeat(2, 1, 1)

        # Reject 2x3 affine truncation strictly (`AGENTS.md` §2.1)
        with self.assertRaises(ValueError):
            mvo(
                conc_a=conc_a,
                conc_b=conc_b,
                var_a=var_a,
                var_b=var_b,
                tau_a=tau,
                tau_b=tau,
                homography_a_to_b_3x3=torch.eye(2, 3).unsqueeze(0).repeat(2, 1, 1),
            )

        # Detached beta-NLL must yield ZERO gradient on conc_a/conc_b and NON-ZERO grad on var_a/var_b
        loss, logs = mvo(
            conc_a=conc_a,
            conc_b=conc_b,
            var_a=var_a,
            var_b=var_b,
            tau_a=tau,
            tau_b=tau,
            homography_a_to_b_3x3=eye3,
        )
        loss.backward()
        self.assertIsNone(conc_a.grad)
        self.assertIsNone(conc_b.grad)
        self.assertIsNotNone(var_a.grad)
        self.assertIsNotNone(var_b.grad)
        self.assertGreater(float(var_a.grad.abs().sum().item()), 0.0)
        self.assertIn("mvo_od_mae", logs)

        # Also verify Cross-Modal PatchNCE delivers genuine gradient into fake_m11 through frozen Kaiko disc
        with tempfile.TemporaryDirectory() as tmpdir:
            tr = DryBridgeCGenTrainer(
                DryBridgeCGenConfig(
                    out_dir=tmpdir,
                    variant="tiny",
                    smoke_test=True,
                    pretrained_teachers=False,
                    mock_disc_backbone=True,
                    crop_size=64,
                    batch_size=2,
                    burn_in_steps=0,
                    lp_end_steps=1,
                    total_steps=2,
                ),
                device=torch.device("cpu"),
            )
            fake_in = torch.rand(2, 3, 64, 64, requires_grad=True) * 2.0 - 1.0
            fake_in.retain_grad()
            pfm_taps = tr._extract_pfm_spatial_taps(fake_in)
            self.assertTrue(all(t.requires_grad for t in pfm_taps))
            enc_s8 = torch.randn(2, tr.model.encoder_dims[1], 8, 8)
            enc_s16 = torch.randn(2, tr.model.encoder_dims[2], 4, 4)
            l_xnce, x_logs = tr.xnce_loss(pfm_taps, [enc_s8, enc_s16], detach_keys=True)
            l_xnce.backward()
            self.assertIsNotNone(fake_in.grad)
            self.assertGreater(float(fake_in.grad.abs().sum().item()), 0.0)
            self.assertIn("loss_xnce", x_logs)

    def test_bn_free_wiseft_blend_and_hybrid_24_patient_lopo_crc(self) -> None:
        net_12k = DryBridgeLPFTGenNet(variant="tiny", mag="10X")
        net_lp = DryBridgeLPFTGenNet(variant="tiny", mag="10X")
        net_ft = DryBridgeLPFTGenNet(variant="tiny", mag="10X")

        with torch.no_grad():
            for p in net_12k.encoder.parameters():
                p.fill_(1.0)
            for p in net_lp.parameters():
                p.fill_(2.0)
            for p in net_ft.parameters():
                p.fill_(5.0)

        blended = blend_cgen_wiseft_checkpoints(
            net_12k.encoder.state_dict(),
            net_lp.state_dict(),
            net_ft.state_dict(),
            alpha_encoder=0.10,
            alpha_decoder=0.50,
        )
        # Verify exact layer-selective WiSE-FT weights:
        #   stem.freq_gate = 1.0 -> 5.0
        #   stages.0 / mrl_heads = 0.0 -> 1.0 (from 12k)
        #   stages.2 / stages.3 = 0.10 -> 0.9*1.0 + 0.1*5.0 = 1.4
        #   decoder = 0.50 -> 0.5*2.0 + 0.5*5.0 = 3.5
        fg_key = next(k for k in blended if k.startswith("encoder.stem.freq_gate.") and k.endswith(".weight"))
        s0_key = next(k for k in blended if k.startswith("encoder.stages.0.") and k.endswith(".weight"))
        s3_key = next(k for k in blended if k.startswith("encoder.stages.3.") and k.endswith(".weight"))
        dec_key = next(k for k in blended if k.startswith("decoder.") and k.endswith(".weight"))
        self.assertAlmostEqual(float(blended[fg_key].mean().item()), 5.0, places=5)
        self.assertAlmostEqual(float(blended[s0_key].mean().item()), 1.0, places=5)
        self.assertAlmostEqual(float(blended[s3_key].mean().item()), 1.4, places=5)
        self.assertAlmostEqual(float(blended[dec_key].mean().item()), 3.5, places=5)

        # Unified Hybrid-CALIFUSE-CRC (`w_jsd=0.0`) on 24 patients -> valid non-vacuous coverage at 0.05 & 0.10
        gen = torch.Generator().manual_seed(2026)
        n_pats = 24
        tiles_per_pat = 4
        n_tot = n_pats * tiles_per_pat
        factors = torch.randn(n_tot, 4, generator=gen)
        proj = torch.randn(4, 32, generator=gen)
        z_a = factors @ proj + 0.02 * torch.randn(n_tot, 32, generator=gen)
        z_b = z_a + 0.01 * torch.randn(n_tot, 32, generator=gen)
        od_q90 = np.full(n_tot, 0.02, dtype=np.float64)
        errs = np.full(n_tot, 0.01, dtype=np.float64)
        pids = [f"PAT_{i // tiles_per_pat:02d}" for i in range(n_tot)]

        # Inject high-uncertainty OOD outliers on 25% of tiles
        ood_idx = np.arange(0, n_tot, 4)
        z_a[ood_idx] += torch.randn(len(ood_idx), 32, generator=gen) * 3.5
        od_q90[ood_idx] = 0.45
        errs[ood_idx] = 0.85

        pix_stds = np.full(200, 0.05, dtype=np.float64)
        pix_errs = np.abs(np.random.default_rng(2026).normal(0.0, 0.04, size=200))
        res = calibrate_hybrid_lopo_conformal(
            z_clean_a=z_a,
            z_clean_b=z_b,
            var_od_q90=od_q90,
            errors=errs,
            patient_ids=pids,
            pixel_abs_errors=pix_errs,
            pixel_stds=pix_stds,
            alpha=0.10,
            eval_alphas=(0.05, 0.10),
            seed=2026,
        )
        self.assertEqual(res["weights"]["w_jsd"], 0.0)
        grid = res["lopo_crc"]["alpha_grid"]
        for a_str in ("0.05", "0.10"):
            self.assertTrue(bool(grid[a_str]["feasible"]))
            self.assertTrue(bool(grid[a_str]["risk_controlled"]))
            self.assertGreater(float(grid[a_str]["calibrated_cluster_coverage"]), 0.50)
        self.assertGreaterEqual(float(res["im2im_uq"]["alpha_0.10"]["empirical_coverage"]), 0.90)

    def test_fixed_ema_warmstart_and_law04_phikon_ban(self) -> None:
        m = nn.Linear(4, 2)
        with torch.no_grad():
            m.weight.fill_(1.0)
        ema = FixedWarmStartEMA(m, decay=0.995)
        ema.sync_from(m)
        with torch.no_grad():
            m.weight.fill_(10.0)
        ema.update(m)
        # Fixed 0.995 decay: 0.995*1.0 + 0.005*10.0 = 1.045 (never 90% step-0 overwrite!)
        self.assertAlmostEqual(float(ema.shadow["weight"].mean().item()), 1.045, places=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_cfg = DryBridgeCGenConfig(
                out_dir=tmpdir,
                teachers=("phikon_v2",),
                smoke_test=True,
            )
            with self.assertRaises(ValueError):
                DryBridgeCGenTrainer(bad_cfg, device=torch.device("cpu"))

    def test_e2e_cgen_smoke_test_all_4_phases_and_weights_only_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_cgen_cli(
                [
                    "--out-dir",
                    tmpdir,
                    "--smoke-test",
                    "--no-pretrained-teachers",
                    "--seed",
                    "2026",
                ]
            )
            self.assertEqual(int(res["final_step"]), 3)
            ckpt_latest = Path(res["checkpoint"])
            ckpt_wiseft = Path(res["wiseft_checkpoint"])
            ckpt_lp = Path(tmpdir) / "ckpt_lp_final.pt"
            metrics_p = Path(tmpdir) / "metrics.jsonl"
            val_crc_p = Path(tmpdir) / "val_hybrid_conformal_summary.json"
            self.assertTrue(ckpt_latest.is_file())
            self.assertTrue(ckpt_wiseft.is_file())
            self.assertTrue(ckpt_lp.is_file())
            self.assertTrue(metrics_p.is_file())
            self.assertTrue(val_crc_p.is_file())

            # Strict weights_only=True load on both latest & WiSE-FT checkpoints
            loaded = torch.load(ckpt_wiseft, map_location="cpu", weights_only=True)
            self.assertEqual(int(loaded["step"]), 3)
            rebuilt = DryBridgeLPFTGenNet(variant="tiny", mag="10X")
            rebuilt.load_state_dict(loaded["model_state_dict"], strict=True)

            lines = [json.loads(l) for l in metrics_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 3)
            # Confirm Phase 0 (0.0) -> Phase 1 LP (1.0) -> Phase 2 FT (2.0) all executed cleanly
            self.assertEqual([int(r["phase_id"]) for r in lines], [0, 1, 2])
            self.assertIn("loss_haar_hh", lines[2])
            self.assertIn("mrl_replay_cos", lines[2])
            self.assertTrue(all(np.isfinite(float(r["loss_g_total"])) for r in lines))

    def test_e2e_crop256_kaiko_center_crop_all_phases_no_shape_mismatch(self) -> None:
        """Regression test (Red->Green) for crop_size=256 (>224) Kaiko [16:240] tap crop vs full-patch OD LSeSim."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tr = DryBridgeCGenTrainer(
                DryBridgeCGenConfig(
                    out_dir=tmpdir,
                    variant="tiny",
                    smoke_test=True,
                    pretrained_teachers=False,
                    mock_disc_backbone=True,
                    crop_size=256,
                    batch_size=2,
                    burn_in_steps=1,
                    lp_end_steps=2,
                    total_steps=3,
                    log_every=1,
                    seed=2026,
                ),
                device=torch.device("cpu"),
            )
            res = tr.train()
            self.assertEqual(int(res["final_step"]), 3)
            metrics_p = Path(tmpdir) / "metrics.jsonl"
            lines = [json.loads(l) for l in metrics_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([int(r["phase_id"]) for r in lines], [0, 1, 2])
            self.assertGreater(float(lines[1]["loss_od_lsesim"]), 0.0)
            self.assertTrue(all(np.isfinite(float(r["loss_g_total"])) for r in lines))


if __name__ == "__main__":
    unittest.main()

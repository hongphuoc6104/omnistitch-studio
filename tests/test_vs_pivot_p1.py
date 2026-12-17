"""Unit & E2E Verification Suite for Pivot P1: CTUMP-Guided Multi-Scale D-VST (`#309/#310/#313` + `BUG-B1..B6`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import tarfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench import tiled_infer
from tools.vs_bench.metrics import compute_he_stain_and_glass_diagnostics
from tools.vs_methods.pivot_p1.models_losses import (
    CTUMPBeerLambertConeCalibrator,
    CTUMPGuidedDVSTGenerator,
    MAX_SRC_VECTOR_ANGLE_DEG,
    PivotP1Config,
    PivotP1LossSuite,
    compute_virtual_10x_scale_s,
    ensure_dvst_assets_on_colab,
    flatfield_and_exterior_glass_mask_fp32,
)
from tools.vs_methods.pivot_p1.train import PivotP1TrainConfig, run_pivot_p1_training
from tools.vs_methods.slot_b.colab_runner import WORKSPACE_ROOT, build_slot_b_job_bundle
from tools.vs_methods.slot_b.common_physics import get_ctump_stain_vectors
from tools.vs_methods.slot_b.data_eval import compute_ctump_beer_lambert_stats
from tools.vs_methods.slot_b.models_losses import (
    DoRALinear,
    MultiScaleSpectralPatchDiscriminator,
    Phase0AntiStegoDegradModule,
)


class _MockAttnBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.to_q(x) + self.to_v(x))


class _MockDiTTransformerBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.attn1 = _MockAttnBlock(dim)
        self.attn2 = _MockAttnBlock(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * (self.attn1(x) + self.attn2(x))


class _MockPixArt8ChUNet(nn.Module):
    """Mock 12-block D-VST PixArt DiT returning 8-channel `[eps_4ch, var_4ch]` (`#310.2`)."""

    def __init__(self, dim: int = 16, n_blocks: int = 12) -> None:
        super().__init__()
        self.pos_embed = nn.Module()
        self.pos_embed.proj = nn.Conv2d(4, dim, kernel_size=1)
        self.attn_adapter = nn.Conv2d(3, dim, kernel_size=8, stride=8)
        self.cond_proj = nn.Linear(32, dim)
        self.transformer_blocks = nn.ModuleList([_MockDiTTransformerBlock(dim) for _ in range(n_blocks)])
        self.proj_out = nn.Conv2d(dim, 8, kernel_size=1)

    def forward(
        self,
        latents_5d: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask=None,
        added_cond_kwargs=None,
        return_dict: bool = False,
        pose_guide_conditions: torch.Tensor | None = None,
    ):
        _ = (timestep, encoder_attention_mask, added_cond_kwargs, return_dict)
        z4 = latents_5d[:, :, 0]
        h = self.pos_embed.proj(z4)
        if pose_guide_conditions is not None:
            p4 = pose_guide_conditions[:, :, 0]
            pa = self.attn_adapter(p4)
            if pa.shape[-2:] != h.shape[-2:]:
                pa = F.interpolate(pa, size=h.shape[-2:], mode="bilinear", align_corners=False)
            h = h + pa
        c_tok = self.cond_proj(encoder_hidden_states.mean(dim=1)).unsqueeze(-1).unsqueeze(-1)
        h = h + 0.05 * c_tok
        b, c, hh, ww = h.shape
        seq = h.flatten(2).transpose(1, 2)
        for blk in self.transformer_blocks:
            seq = blk(seq)
        h2 = seq.transpose(1, 2).reshape(b, c, hh, ww)
        out8 = self.proj_out(h2).unsqueeze(2)
        return (out8,)


class _MockAutoencoderKL(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self.enc = nn.Conv2d(3, 4, kernel_size=8, stride=8)
        self.dec = nn.ConvTranspose2d(4, 3, kernel_size=8, stride=8)

    def encode(self, x_m11: torch.Tensor):
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=self.enc(x_m11)))

    def decode(self, z_4d: torch.Tensor, return_dict: bool = False):
        _ = return_dict
        return (torch.tanh(self.dec(z_4d)),)


class _MockScheduler:
    def __init__(self, num_train_timesteps: int = 1000) -> None:
        self.config = SimpleNamespace(num_train_timesteps=num_train_timesteps)
        betas = torch.linspace(1e-4, 0.02, num_train_timesteps, dtype=torch.float32)
        self.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.init_noise_sigma = 1.0
        self.timesteps = torch.tensor([750, 250], dtype=torch.long)

    def set_timesteps(self, n_steps: int, device=None) -> None:
        ts = torch.linspace(900, 50, max(1, int(n_steps)), dtype=torch.long)
        self.timesteps = ts.to(device=device) if device is not None else ts

    def scale_model_input(self, sample: torch.Tensor, timestep) -> torch.Tensor:
        _ = timestep
        return sample

    def step(self, model_output_4d: torch.Tensor, timestep, sample_4d: torch.Tensor):
        _ = timestep
        return SimpleNamespace(prev_sample=(sample_4d - 0.15 * model_output_4d).clamp(-4.0, 4.0))


def _build_mock_p1_generator(magnification: str = "4X", dit_dtype: torch.dtype = torch.float32) -> CTUMPGuidedDVSTGenerator:
    cfg = PivotP1Config(
        magnification=magnification,
        dora_rank=16,
        dora_alpha=16.0,
        dora_last_n_blocks=8,
        num_inference_steps=2,
        guidance_scale=(1.35, 1.35),
        cone_warmup_steps=1,
        dit_window_size=128,
        dit_window_overlap=32,
        allow_download=False,
        gradient_checkpointing=False,
    )
    return CTUMPGuidedDVSTGenerator(
        cfg,
        unet=_MockPixArt8ChUNet(dim=16, n_blocks=12).to(dtype=dit_dtype),
        vae=_MockAutoencoderKL().to(dtype=dit_dtype),
        train_scheduler=_MockScheduler(1000),
        infer_scheduler=_MockScheduler(1000),
        tone_prompt_embeds=torch.randn(4, 8, 32),
    )


class TestPivotP1ArchitectureAndInvariants(unittest.TestCase):
    """Test suite verifying `Pivot P1` (`#309/#310/#313` + `BUG-B1..B6`) modules `P1.1`..`P1.5` & E2E train."""

    def setUp(self) -> None:
        self.scratch_root = WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_b" / ".scratch" / "ut_pivot_p1"
        if self.scratch_root.exists():
            shutil.rmtree(self.scratch_root)
        self.scratch_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.scratch_root.exists():
            shutil.rmtree(self.scratch_root)

    def test_p1_1_exterior_glass_mask_preserves_interior_crypt_lumina_and_dark_cores(self) -> None:
        """Verify `m_ext_glass` locks exterior glass while keeping `0.0` inside biopsy crypt lumina (`<1600 px^2`)."""
        img = torch.full((1, 3, 128, 128), 0.94, dtype=torch.float32)
        img[:, :, 20:108, 20:108] = 0.72
        img[:, :, 52:72, 52:72] = 0.94
        img[:, :, 60:64, 60:64] = 0.65

        out = flatfield_and_exterior_glass_mask_fp32(img, magnification="10X", max_cavity_area_px=1600)
        m_ext = out["m_ext_glass"]
        self.assertGreater(float(m_ext[0, 0, 3, 3].item()), 0.90)
        self.assertAlmostEqual(float(m_ext[0, 0, 56, 56].item()), 0.0, places=5)
        self.assertAlmostEqual(float(m_ext[0, 0, 61, 61].item()), 0.0, places=5)

        dark_core = torch.full((1, 3, 64, 64), 0.22, dtype=torch.float32)
        out_dark = flatfield_and_exterior_glass_mask_fp32(dark_core, magnification="4X")
        self.assertLess(float(out_dark["x_ff_01"].mean().item()), 0.45)

    def test_p1_2_dynamic_virtual_10x_scale_s_handles_1920_2048_and_2688_4x(self) -> None:
        """Verify `#310.4` dynamic `s = clamp(2.0 * 1920 / W, 1.25, 2.25)` on `1920`, `2048`, `2688`, and `10X`."""
        self.assertAlmostEqual(compute_virtual_10x_scale_s(3840, "10X"), 1.0, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(1920, "4X"), 2.0, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(2048, "4X"), 1.875, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(2688, "4X"), 2.0 * 1920.0 / 2688.0, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(5000, "4X"), 1.25, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(1000, "4X"), 2.25, places=5)

    def test_p1_3_beer_lambert_cone_calibrator_fp32_buffer_and_stain_cone_lock(self) -> None:
        """Verify `#310.1` `register_buffer('knot_x')`, `<= +-18 deg` vectors, and `theta_H/E <= 2.5 deg`."""
        cal = CTUMPBeerLambertConeCalibrator(magnification="4X")
        bufs = dict(cal.named_buffers())
        params = dict(cal.named_parameters())
        for b_key in ("knot_x", "v_h_ctu", "v_e_ctu", "i0_ctu"):
            self.assertIn(b_key, bufs)
            self.assertNotIn(b_key, params)

        with torch.no_grad():
            cal.delta_vh_src.fill_(500.0)
            cal.delta_ve_src.fill_(-500.0)
        vh_p, ve_p = cal.current_source_vectors_fp32()
        ang_h = math.degrees(math.acos(float(torch.dot(vh_p, cal.v_h_src_init).clamp(-1.0, 1.0).item())))
        ang_e = math.degrees(math.acos(float(torch.dot(ve_p, cal.v_e_src_init).clamp(-1.0, 1.0).item())))
        self.assertLessEqual(ang_h, MAX_SRC_VECTOR_ANGLE_DEG + 1e-3)
        self.assertLessEqual(ang_e, MAX_SRC_VECTOR_ANGLE_DEG + 1e-3)

        with torch.no_grad():
            cal.delta_vh_src.zero_()
            cal.delta_ve_src.zero_()
        vh_s, ve_s = cal.current_source_vectors_fp32()
        ch_in = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        ce_in = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        ce_in[:, :, 20:108, 20:108] = 0.68
        ch_in[:, :, 24:64, 24:96] = 1.20
        ce_in[:, :, 24:64, 24:96] = 0.02
        od_in = ch_in * vh_s.detach().view(1, 3, 1, 1) + ce_in * ve_s.detach().view(1, 3, 1, 1)
        rgb_src = (0.965 * torch.pow(10.0, -od_in)).clamp(0.01, 1.0).detach().requires_grad_(True)
        m_ext = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        m_ext[:, :, :18, :] = 1.0

        rgb_out, ch_f, ce_f = cal(rgb_src, m_ext_glass=m_ext)
        (rgb_out.mean() + 2.0 * ch_f.mean() + 0.5 * ce_f.mean()).backward()
        self.assertTrue(bool(torch.isfinite(rgb_out).all().item()))
        self.assertIsNotNone(cal.log_slopes_h.grad)
        self.assertIsNotNone(cal.delta_vh_src.grad)
        self.assertIsNotNone(cal.delta_ve_src.grad)
        self.assertGreater(float(cal.delta_vh_src.grad.norm().item()), 1e-6)
        self.assertGreater(float(cal.delta_ve_src.grad.norm().item()), 1e-6)

        vh_t, ve_t, _ = get_ctump_stain_vectors("4X")
        self.assertEqual(vh_t.shape[0], 3)
        self.assertEqual(ve_t.shape[0], 3)
        cone_stats = compute_ctump_beer_lambert_stats(rgb_out.detach(), magnification="4X")
        glass_diag = compute_he_stain_and_glass_diagnostics(rgb_out.detach())
        self.assertLess(float(cone_stats["theta_H_deg"]), 2.5)
        self.assertLess(float(cone_stats["theta_E_deg"]), 2.5)
        self.assertGreaterEqual(float(glass_diag["glass_cleanliness"]), 0.964)

    def test_p1_4_dora_last8_8ch_slice_bug_b6_bf16_and_two_stream_sdedit_gradients(self) -> None:
        """Verify `DoRALinear` Rank-16 on last 8 blocks, `#310.2` 8-ch slice, `BUG-B6` `bf16` VAL, & Two-Stream grads."""
        gen = _build_mock_p1_generator(magnification="4X")
        self.assertEqual(gen.num_dora_injected, 32)
        self.assertNotIsInstance(gen.unet.transformer_blocks[3].attn1.to_q, DoRALinear)
        self.assertIsInstance(gen.unet.transformer_blocks[4].attn1.to_q, DoRALinear)
        self.assertIsInstance(gen.unet.transformer_blocks[11].attn2.to_v, DoRALinear)

        gen.set_p1_stage("cone_warmup")
        self.assertFalse(any(p.requires_grad for p in gen.unet.parameters()))
        self.assertTrue(all(p.requires_grad for p in gen.cone_calibrator.parameters()))

        gen.set_p1_stage("joint_dora")
        dora_params = [p for n, p in gen.unet.named_parameters() if "lora_B" in n]
        self.assertEqual(len(dora_params), 32)
        self.assertTrue(all(p.requires_grad and p.dtype == torch.float32 for p in dora_params))

        disc = MultiScaleSpectralPatchDiscriminator()
        degrad = Phase0AntiStegoDegradModule(magnification="4X")
        suite = PivotP1LossSuite(magnification="4X")

        x_m11 = torch.rand(2, 3, 128, 128) * 2.0 - 1.0
        y_m11 = torch.rand(2, 3, 128, 128) * 2.0 - 1.0

        out1 = suite.execute_p1_microstep(
            step_idx=0, generator=gen, discriminator=disc, degrad_module=degrad, x_real_m11=x_m11, y_real_m11=y_m11
        )
        self.assertEqual(out1["stream"], "paired_0px")
        out1["loss_g"].backward()
        self.assertTrue(bool(torch.isfinite(out1["loss_g"]).item()))

        gen.zero_grad(set_to_none=True)
        out2 = suite.execute_p1_microstep(
            step_idx=1, generator=gen, discriminator=disc, degrad_module=degrad, x_real_m11=x_m11, y_real_m11=y_m11
        )
        self.assertEqual(out2["stream"], "real_sdedit")
        self.assertGreaterEqual(int(out2["timesteps"].min().item()), 250)
        self.assertLessEqual(int(out2["timesteps"].max().item()), 500)
        out2["loss_g"].backward()
        self.assertTrue(bool(torch.isfinite(out2["loss_g"]).item()))
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in dora_params))

        loss_d = suite.compute_discriminator_loss(disc, out2["d_real_01"], out2["d_fake_01"])
        self.assertTrue(bool(torch.isfinite(loss_d).item()))

        # BUG-B6 & BUG-B6b: Mixed FP32 pos_embed.proj + bf16 DiT blocks in both joint_dora and cone_warmup!
        gen_bf16 = _build_mock_p1_generator(magnification="10X", dit_dtype=torch.bfloat16).eval()
        self.assertEqual(gen_bf16.unet.pos_embed.proj.weight.dtype, torch.float32)
        with torch.no_grad():
            val_pred = gen_bf16(torch.zeros(1, 3, 64, 64, dtype=torch.float32))
        self.assertEqual(tuple(val_pred.shape), (1, 3, 64, 64))
        gen_bf16.set_p1_stage("cone_warmup")
        self.assertEqual(gen_bf16._base_param_dtype(gen_bf16.unet), torch.bfloat16)
        with torch.no_grad():
            val_pred_wu = gen_bf16(torch.zeros(1, 3, 64, 64, dtype=torch.float32))
        self.assertEqual(tuple(val_pred_wu.shape), (1, 3, 64, 64))

    def test_p1_5_tiled_infer_z_global_e2e_training_resume_and_bundle_pack(self) -> None:
        """Verify `Z_global` tiled inference, offline guard (`#29`), `colab_runner` bundle, and E2E train+VAL+resume."""
        with self.assertRaises(FileNotFoundError):
            ensure_dvst_assets_on_colab(
                dvst_repo_dir=self.scratch_root / "missing_repo",
                pretrained_dir=self.scratch_root / "missing_weights",
                allow_download=False,
            )

        gen = _build_mock_p1_generator(magnification="4X").eval()
        slide_01 = torch.full((3, 96, 128), 0.85, dtype=torch.float32)
        slide_01[:, 20:76, 24:104] = 0.62
        pred_full = tiled_infer.infer(gen, slide_01, tile_size=64, overlap=16, blend_space="od")
        self.assertEqual(tuple(pred_full.shape), (3, 96, 128))
        self.assertIsNotNone(gen._cached_z_global)
        self.assertTrue(bool(torch.isfinite(pred_full).all().item()))

        data_dir = self.scratch_root / "mini_cohort" / "10X"
        manifest_p = self.scratch_root / "mini_manifest.json"
        p_train = "a1b2c3d4e5f6"
        p_val = "f6e5d4c3b2a1"
        manifest_p.write_text(
            json.dumps(
                {
                    "schema_version": "test_v1",
                    "split_seed": 2026,
                    "hash_algo": "sha256_12",
                    "splits": {"train": [p_train], "val": [p_val], "test": ["111122223333"]},
                    "subsplits": {"train_core_bilateral": [p_train], "val_bilateral": [p_val]},
                    "bilateral_10x_hashes": [p_train, p_val],
                }
            ),
            encoding="utf-8",
        )
        rng = np.random.default_rng(2026)
        for pat_hash in (p_train, p_val):
            tho_dir = data_dir / pat_hash / "tho_A"
            he_dir = data_dir / pat_hash / "he_A"
            tho_dir.mkdir(parents=True, exist_ok=True)
            he_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(2):
                tho = np.full((96, 96, 3), 240, dtype=np.uint8)
                tho[16:80, 16:80] = rng.integers(95, 165, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(tho, mode="RGB").save(tho_dir / f"slide_{idx}.png")

                he = np.full((96, 96, 3), 246, dtype=np.uint8)
                he[16:80, 16:80, 0] = rng.integers(190, 230, size=(64, 64), dtype=np.uint8)
                he[16:80, 16:80, 1] = rng.integers(100, 150, size=(64, 64), dtype=np.uint8)
                he[16:80, 16:80, 2] = rng.integers(165, 205, size=(64, 64), dtype=np.uint8)
                he[32:48, 32:48] = np.array([95, 70, 155], dtype=np.uint8)
                Image.fromarray(he, mode="RGB").save(he_dir / f"slide_{idx}.png")

        out_dir = self.scratch_root / "p1_run"
        drive_dir = self.scratch_root / "p1_drive"
        # BUG-B8: Save at step=1 in cone_warmup (1 param group) -> resume cleanly into joint_dora (2 param groups)
        cfg1 = PivotP1TrainConfig(
            job_id="slot_b_p1_e2e_smoke",
            magnification="10X",
            data_root=str(self.scratch_root / "mini_cohort"),
            manifest_path=str(manifest_p),
            output_dir=str(out_dir),
            drive_sync_dir=str(drive_dir),
            crop_size=64,
            batch_size=1,
            grad_accum_steps=1,
            num_workers=0,
            max_steps=1,
            cone_warmup_steps=1,
            val_every_steps=1,
            ckpt_every_steps=1,
            val_tile_size=64,
            val_tile_overlap=16,
            precision="fp32",
        )
        res1 = run_pivot_p1_training(cfg1, injected_generator=_build_mock_p1_generator("10X"))
        self.assertEqual(res1["status"], "COMPLETED")
        self.assertEqual(res1["final_step"], 1)
        self.assertTrue((drive_dir / "COMPLETED.json").is_file())
        self.assertTrue((drive_dir / "val_preds" / "step_000001" / "val_preds_manifest.json").is_file())

        cfg2 = PivotP1TrainConfig(
            **{
                **cfg1.__dict__,
                "manifest_path": "",
                "output_dir": str(self.scratch_root / "p1_run_resumed"),
                "max_steps": 3,
                "val_every_steps": 3,
                "ckpt_every_steps": 3,
            }
        )
        old_env_mf = os.environ.get("CTUP_MANIFEST_PATH")
        os.environ["CTUP_MANIFEST_PATH"] = str(manifest_p)
        try:
            from tools.vs_methods.pivot_p1.train import build_arg_parser as build_p1_parser

            parsed_env = build_p1_parser().parse_args(["--data-root", str(data_dir), "--output-dir", str(out_dir)])
            self.assertEqual(parsed_env.manifest_path, str(manifest_p))
            res2 = run_pivot_p1_training(cfg2, injected_generator=_build_mock_p1_generator("10X"))
        finally:
            if old_env_mf is None:
                os.environ.pop("CTUP_MANIFEST_PATH", None)
            else:
                os.environ["CTUP_MANIFEST_PATH"] = old_env_mf
        self.assertEqual(res2["final_step"], 3)

        tar_out = self.scratch_root / "slot_b_p1_bundle.tar.gz"
        pack_rep = build_slot_b_job_bundle(
            output_tar_gz=tar_out,
            job_id="slot_b_p1_dvst_ctump_4x_smoke",
            scratch_dir=self.scratch_root,
        )
        self.assertGreater(int(pack_rep["bytes"]), 10_000)
        with tarfile.open(tar_out, "r:gz") as tf:
            names = set(tf.getnames())
        self.assertIn("tools/vs_methods/pivot_p1/models_losses.py", names)
        self.assertIn("tools/vs_methods/pivot_p1/train.py", names)
        self.assertIn("tools/vs_methods/slot_b/pivot_p1.py", names)


if __name__ == "__main__":
    unittest.main()

"""Unit & E2E Verification Suite for Slot B Pivot P1: CTUMP-Guided Multi-Scale D-VST."""

from __future__ import annotations

import json
import math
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
from tools.vs_methods.slot_b.colab_runner import WORKSPACE_ROOT, build_slot_b_job_bundle
from tools.vs_methods.slot_b.data_eval import compute_ctump_beer_lambert_stats
from tools.vs_methods.slot_b.common_physics import (
    CTUMP_SLIDE_I0_RGB,
    get_ctump_stain_vectors,
    slide_synced_group_norm,
)
from tools.vs_methods.slot_b.models_losses import (
    DoRALinear,
    MultiScaleSpectralPatchDiscriminator,
    Phase0AntiStegoDegradModule,
    SLOT_B_METHOD_REGISTRY,
)
from tools.vs_methods.slot_b.pivot_p1 import (
    CTUMPBeerLambertConeCalibrator,
    CTUMPGuidedDVSTGenerator,
    MAX_SRC_VECTOR_ANGLE_DEG,
    PivotP1Config,
    PivotP1LossSuite,
    compute_virtual_10x_scale_s,
    downsample_od_lanczos_bicubic_antialias,
    ensure_dvst_assets_on_colab,
    flatfield_and_exterior_glass_mask_fp32,
    run_pivot_p1_slot_b_training,
    sample_x0_hat_timesteps_250_500,
)
from tools.vs_methods.slot_b.train import build_arg_parser


class _MockAttn(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.to_q(x) + self.to_v(x))


class _MockDiTBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.attn1 = _MockAttn(dim)
        self.attn2 = _MockAttn(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * (self.attn1(x) + self.attn2(x))


class _MockPixArt8ChDiT(nn.Module):
    """Mock 12-block D-VST PixArt DiT returning 8-ch `[eps_4ch, sigma_4ch]` (`learn_sigma=True`)."""

    def __init__(self, dim: int = 16, n_blocks: int = 12) -> None:
        super().__init__()
        self.pos_embed = nn.Module()
        self.pos_embed.proj = nn.Conv2d(4, dim, kernel_size=1)
        self.attn_adapter = nn.Conv2d(3, dim, kernel_size=8, stride=8)
        self.cond_proj = nn.Linear(32, dim)
        self.transformer_blocks = nn.ModuleList([_MockDiTBlock(dim) for _ in range(n_blocks)])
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


class _MockVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self.enc = nn.Conv2d(3, 4, kernel_size=8, stride=8)
        self.gn = nn.GroupNorm(2, 4)
        self.dec = nn.ConvTranspose2d(4, 3, kernel_size=8, stride=8)

    def encode(self, x_m11: torch.Tensor):
        z = self.gn(self.enc(x_m11))
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=z))

    def decode(self, z_4d: torch.Tensor, return_dict: bool = False):
        _ = return_dict
        return (torch.tanh(self.dec(self.gn(z_4d))),)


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


def _make_mock_p1_gen(magnification: str = "4X", dit_window_size: int = 128) -> CTUMPGuidedDVSTGenerator:
    cfg = PivotP1Config(
        magnification=magnification,
        dora_rank=16,
        dora_alpha=16.0,
        dora_last_n_blocks=8,
        num_inference_steps=2,
        guidance_scale=(1.35, 1.35),
        cone_warmup_steps=1,
        dit_window_size=dit_window_size,
        dit_window_overlap=dit_window_size // 4,
        dit_sub_batch_size=2,
        allow_download=False,
        gradient_checkpointing=False,
    )
    return CTUMPGuidedDVSTGenerator(
        cfg,
        unet=_MockPixArt8ChDiT(dim=16, n_blocks=12),
        vae=_MockVAE(),
        train_scheduler=_MockScheduler(1000),
        infer_scheduler=_MockScheduler(1000),
        tone_prompt_embeds=torch.randn(4, 8, 32),
    )


class TestSlotBPivotP1DVST(unittest.TestCase):
    """Comprehensive verification for Slot B `Pivot P1` (`PIVOT_PLAN.md` §2 + Notes 1-4)."""

    def setUp(self) -> None:
        self.scratch_root = WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_b" / ".scratch" / "ut_sb_p1"
        if self.scratch_root.exists():
            shutil.rmtree(self.scratch_root)
        self.scratch_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.scratch_root.exists():
            shutil.rmtree(self.scratch_root)

    def test_note1_fp32_cone_calibrator_buffers_18deg_bound_and_exterior_glass_lock(self) -> None:
        """Verify Note 1: `register_buffer` for `v_ctump`, `<= +-18 deg` `v_src` clamp, and `G4 >= 0.968`."""
        cal = CTUMPBeerLambertConeCalibrator(magnification="4X")
        bufs = dict(cal.named_buffers())
        params = dict(cal.named_parameters())

        # v_ctump (v_H, v_E, i0) & knot_x MUST be immutable buffers, NEVER trainable parameters
        for b_name in ("v_h_ctu", "v_e_ctu", "i0_ctu", "knot_x", "v_h_src_init", "v_e_src_init"):
            self.assertIn(b_name, bufs)
            self.assertNotIn(b_name, params)

        # Adversarial +-1000 perturbation on delta_vh_src / delta_ve_src stays strictly <= 18.0 deg
        for val in (-1000.0, -50.0, 50.0, 1000.0):
            with torch.no_grad():
                cal.delta_vh_src.copy_(torch.tensor([val, -val, 0.7 * val]))
                cal.delta_ve_src.copy_(torch.tensor([-0.8 * val, val, -val]))
            vh_s, ve_s = cal.current_source_vectors_fp32()
            cos_h = float(torch.dot(vh_s, cal.v_h_src_init).clamp(-1.0, 1.0).item())
            cos_e = float(torch.dot(ve_s, cal.v_e_src_init).clamp(-1.0, 1.0).item())
            ang_h = math.degrees(math.acos(cos_h))
            ang_e = math.degrees(math.acos(cos_e))
            self.assertLessEqual(ang_h, MAX_SRC_VECTOR_ANGLE_DEG + 1e-3)
            self.assertLessEqual(ang_e, MAX_SRC_VECTOR_ANGLE_DEG + 1e-3)

        # Exterior biopsy-hull glass mask keeps interior crypt lumina 0.0 and locks exterior glass >= 0.968
        img = torch.full((1, 3, 128, 128), 0.94, dtype=torch.float32)
        img[:, :, 20:108, 20:108] = 0.70
        img[:, :, 52:72, 52:72] = 0.94  # 400 px^2 interior open crypt lumen (< 1600 px^2)
        p11 = flatfield_and_exterior_glass_mask_fp32(img, magnification="4X", max_cavity_area_px=1600)
        self.assertGreater(float(p11["m_ext_glass"][0, 0, 2, 2].item()), 0.95)
        self.assertAlmostEqual(float(p11["m_ext_glass"][0, 0, 60, 60].item()), 0.0, places=5)

        # Reset source perturbations to baseline and synthesize biphasic H&E (>15% pure H, >30% pure E)
        with torch.no_grad():
            cal.delta_vh_src.zero_()
            cal.delta_ve_src.zero_()
        vh_s, ve_s = cal.current_source_vectors_fp32()
        ch_in = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        ce_in = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
        ce_in[:, :, 20:108, 20:108] = 0.68  # Pure Eosin lamina propria
        ch_in[:, :, 24:64, 24:96] = 1.20  # Pure Hematoxylin nuclear zone (>15% area for Macenko 1-99% SVD)
        ce_in[:, :, 24:64, 24:96] = 0.02
        od_in = ch_in * vh_s.detach().view(1, 3, 1, 1) + ce_in * ve_s.detach().view(1, 3, 1, 1)
        rgb_src = (0.965 * torch.pow(10.0, -od_in)).clamp(0.01, 1.0).detach().requires_grad_(True)

        rgb_out, ch_f, ce_f = cal(rgb_src, m_ext_glass=p11["m_ext_glass"])
        self.assertEqual(rgb_out.dtype, torch.float32)
        (rgb_out.mean() + 2.0 * ch_f.mean() + 0.5 * ce_f.mean()).backward()
        self.assertIsNotNone(cal.log_slopes_h.grad)
        # BUG-B4b regression check: non-zero gradient on delta_vh_src & delta_ve_src right at zeros(3) initialization!
        self.assertIsNotNone(cal.delta_vh_src.grad)
        self.assertIsNotNone(cal.delta_ve_src.grad)
        self.assertGreater(float(cal.delta_vh_src.grad.norm().item()), 1e-6)
        self.assertGreater(float(cal.delta_ve_src.grad.norm().item()), 1e-6)

        cone_stats = compute_ctump_beer_lambert_stats(rgb_out.detach(), magnification="4X")
        glass_diag = compute_he_stain_and_glass_diagnostics(rgb_out.detach())
        self.assertLess(float(cone_stats["theta_H_deg"]), 2.5)
        self.assertLess(float(cone_stats["theta_E_deg"]), 2.5)
        self.assertGreaterEqual(float(glass_diag["glass_cleanliness"]), 0.968 - 0.004)

    def test_note2_8ch_dit_slice_dora_rank16_and_t_250_500_two_stream_training(self) -> None:
        """Verify Note 2: `eps_pred = out[:, :4]` from 8-ch DiT, `DoRA Rank-16`, and `t in [250, 500]`."""
        t_samples = sample_x0_hat_timesteps_250_500(256, 1000, device=torch.device("cpu"))
        self.assertGreaterEqual(int(t_samples.min().item()), 250)
        self.assertLessEqual(int(t_samples.max().item()), 500)

        gen = _make_mock_p1_gen("4X")
        self.assertEqual(gen.num_dora_injected, 32)
        dora_q = gen.unet.transformer_blocks[-1].attn1.to_q
        self.assertIsInstance(dora_q, DoRALinear)
        self.assertEqual(dora_q.rank, 16)

        gen.set_p1_stage("cone_warmup")
        self.assertFalse(any(p.requires_grad for p in gen.unet.parameters()))
        gen.set_p1_stage("joint_dora")
        dora_b_params = [p for n, p in gen.unet.named_parameters() if "lora_B" in n]
        self.assertEqual(len(dora_b_params), 32)
        self.assertTrue(all(p.requires_grad and p.dtype == torch.float32 for p in dora_b_params))

        disc = MultiScaleSpectralPatchDiscriminator(in_channels=3, base_channels=16, num_scales=2)
        degrad = Phase0AntiStegoDegradModule(magnification="4X", hidden_dim=16).eval()
        suite = PivotP1LossSuite(magnification="4X")

        x_m11 = torch.rand(2, 3, 64, 64) * 2.0 - 1.0
        y_m11 = torch.rand(2, 3, 64, 64) * 2.0 - 1.0

        for s_idx, expected_stream in ((0, "paired_0px"), (1, "real_sdedit")):
            gen.zero_grad(set_to_none=True)
            out = suite.execute_p1_microstep(
                step_idx=s_idx,
                generator=gen,
                discriminator=disc,
                degrad_module=degrad,
                x_real_m11=x_m11,
                y_real_m11=y_m11,
            )
            self.assertEqual(out["stream"], expected_stream)
            self.assertGreaterEqual(int(out["timesteps"].min().item()), 250)
            self.assertLessEqual(int(out["timesteps"].max().item()), 500)
            out["loss_g"].backward()
            self.assertTrue(bool(torch.isfinite(out["loss_g"]).item()))
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in dora_b_params))

    def test_note4_virtual_10x_pitch_bridge_25pct_2d_hann_and_od_downsample(self) -> None:
        """Verify Note 4: dynamic `s = clamp(2.0 * 1920 / W_in, 1.25, 2.25)`, 25% 2D Hann stitch, and OD downsample."""
        self.assertAlmostEqual(compute_virtual_10x_scale_s(1920, "4X"), 2.0, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(2048, "4X"), 1.875, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(2688, "4X"), 2.0 * 1920.0 / 2688.0, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(3840, "4X"), 1.25, places=5)
        self.assertAlmostEqual(compute_virtual_10x_scale_s(3840, "10X"), 1.0, places=5)

        c_up = torch.rand(1, 2, 128, 128, dtype=torch.float32) * 0.8 + 0.1
        c_down = downsample_od_lanczos_bicubic_antialias(c_up, target_hw=(64, 64))
        self.assertEqual(tuple(c_down.shape), (1, 2, 64, 64))
        self.assertAlmostEqual(float(c_down.mean().item()), float(c_up.mean().item()), places=2)

        # BUG-B6 regression check: bf16 frozen DiT + promoted FP32 pos_embed.proj/attn_adapter during un-autocasted VAL
        bf16_unet = _MockPixArt8ChDiT(dim=16, n_blocks=12).to(dtype=torch.bfloat16)
        bf16_vae = _MockVAE().to(dtype=torch.bfloat16)
        gen_bf16 = CTUMPGuidedDVSTGenerator(
            PivotP1Config(
                magnification="10X",
                dora_rank=8,
                dora_alpha=8.0,
                dora_last_n_blocks=8,
                num_inference_steps=2,
                dit_window_size=64,
                dit_window_overlap=16,
                allow_download=False,
                gradient_checkpointing=False,
            ),
            unet=bf16_unet,
            vae=bf16_vae,
            train_scheduler=_MockScheduler(1000),
            infer_scheduler=_MockScheduler(1000),
            tone_prompt_embeds=torch.randn(2, 8, 32),
        ).eval()
        self.assertEqual(gen_bf16.unet.pos_embed.proj.weight.dtype, torch.float32)
        with torch.no_grad():
            val_out = gen_bf16(torch.zeros(1, 3, 64, 64, dtype=torch.float32))
        self.assertEqual(tuple(val_out.shape), (1, 3, 64, 64))
        self.assertTrue(bool(torch.isfinite(val_out).all().item()))
        # BUG-B6b regression check: cone_warmup (pos_embed.proj requires_grad=False) still detects bf16 unet_dt!
        gen_bf16.set_p1_stage("cone_warmup")
        self.assertEqual(gen_bf16._base_param_dtype(gen_bf16.unet), torch.bfloat16)
        with torch.no_grad():
            val_warmup = gen_bf16(torch.zeros(1, 3, 64, 64, dtype=torch.float32))
        self.assertEqual(tuple(val_warmup.shape), (1, 3, 64, 64))
        self.assertTrue(bool(torch.isfinite(val_warmup).all().item()))

        # Force 4X 2.0x upsampling (96x96 -> 192x192 > 128x128 dit_window_size) to exercise 25% 2D Hann stitching
        gen = _make_mock_p1_gen("4X", dit_window_size=128).eval()
        slide_01 = torch.full((3, 96, 96), 0.86, dtype=torch.float32)
        slide_01[:, 16:80, 16:80] = 0.64
        with slide_synced_group_norm(gen, (slide_01.unsqueeze(0) * 2.0 - 1.0), enabled=True):
            pred = tiled_infer.infer(gen, slide_01, tile_size=96, overlap=24, blend_space="od")
        self.assertEqual(tuple(pred.shape), (3, 96, 96))
        self.assertTrue(bool(torch.isfinite(pred).all().item()))

    def test_slot_b_registry_cli_e2e_train_resume_val_preds_and_bundle(self) -> None:
        """Verify Slot B registry/CLI wiring, Rule #29 offline guard, E2E train+resume+`val_preds`, and bundle."""
        self.assertIn("p1_dvst_ctump_guided", SLOT_B_METHOD_REGISTRY)
        parsed = build_arg_parser().parse_args(["--method", "p1_dvst_ctump_guided", "--magnification", "4X", "--smoke"])
        self.assertEqual(parsed.method, "p1_dvst_ctump_guided")

        with self.assertRaises(FileNotFoundError):
            ensure_dvst_assets_on_colab(
                dvst_repo_dir=self.scratch_root / "no_repo",
                pretrained_dir=self.scratch_root / "no_weights",
                allow_download=False,
            )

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

        work_dir = self.scratch_root / "work"
        drive_dir = self.scratch_root / "drive_shared"
        # BUG-B8 regression check: save checkpoint at step=1 DURING cone_warmup (cone_warmup_steps=1 -> 1 param group),
        # then resume cleanly to step=3 in joint_dora (2 param groups) without ValueError!
        res1 = run_pivot_p1_slot_b_training(
            job_id="slot_b_p1_ut_smoke",
            magnification="10X",
            data_roots=[data_dir],
            manifest_path=manifest_p,
            local_work_dir=work_dir,
            drive_run_dir=drive_dir,
            patch_size=64,
            batch_size=1,
            grad_accum_steps=1,
            num_workers=0,
            max_steps=1,
            cone_warmup_steps=1,
            eval_every_steps=1,
            ckpt_every_steps=1,
            precision="fp32",
            allow_download=False,
            smoke=True,
            injected_generator=_make_mock_p1_gen("10X", dit_window_size=64),
        )
        self.assertEqual(res1["final_step"], 1)
        self.assertTrue((drive_dir / "COMPLETED.json").is_file())
        self.assertTrue((drive_dir / "val_preds" / "step_000001" / "val_preds_manifest.json").is_file())

        # Resume from cone_warmup checkpoint (1 param group) -> transitions to joint_dora (2 param groups) through step 3!
        res2 = run_pivot_p1_slot_b_training(
            job_id="slot_b_p1_ut_smoke",
            magnification="10X",
            data_roots=[data_dir],
            manifest_path=manifest_p,
            local_work_dir=self.scratch_root / "work_resumed",
            drive_run_dir=drive_dir,
            patch_size=64,
            batch_size=1,
            grad_accum_steps=1,
            num_workers=0,
            max_steps=3,
            cone_warmup_steps=1,
            eval_every_steps=3,
            ckpt_every_steps=3,
            precision="fp32",
            allow_download=False,
            smoke=True,
            injected_generator=_make_mock_p1_gen("10X", dit_window_size=64),
        )
        self.assertEqual(res2["final_step"], 3)

        # Verify colab_runner packs tools/vs_methods/slot_b/pivot_p1.py into deterministic PAX tar.gz
        tar_out = self.scratch_root / "slot_b_p1_code.tar.gz"
        pack = build_slot_b_job_bundle(
            output_tar_gz=tar_out,
            job_id="slot_b_p1_dvst_4x_smoke",
            train_args=("--method", "p1_dvst_ctump_guided", "--magnification", "4X", "--smoke"),
            scratch_dir=self.scratch_root,
        )
        self.assertGreater(int(pack["bytes"]), 10_000)
        with tarfile.open(tar_out, "r:gz") as tf:
            members = set(tf.getnames())
        self.assertIn("tools/vs_methods/slot_b/pivot_p1.py", members)
        self.assertIn("tools/vs_methods/slot_b/core.py", members)

    def test_dvst_diffusers030_gradient_checkpointing_and_attn_adapter_dora_compat(self) -> None:
        """Verify BUG-B9 (`diffusers>=0.30` `enable_gradient_checkpointing(enable=True)`) & `attn_adapter` DoRA."""
        from tools.vs_methods.slot_b.pivot_p1 import (
            _install_compat_gradient_checkpointing,
            _patch_dvst_repo_for_py313,
            inject_dora_into_last_dit_blocks,
        )

        # 1. File patcher upgrades both model.py and dit_attention.py idempotently
        fake_repo = self.scratch_root / "fake_dvst"
        mod_dir = fake_repo / "models" / "dvst_modules"
        mod_dir.mkdir(parents=True, exist_ok=True)
        (mod_dir / "model.py").write_text(
            'ckpt = torch.load(checkpoint_path, map_location="cpu")\n'
            'mm = torch.load(motion_module, map_location="cpu")\n',
            encoding="utf-8",
        )
        (mod_dir / "dit_attention.py").write_text(
            'sd = torch.load(model_file, map_location="cpu")\n'
            "class DiTNetModel:\n"
            "    def _set_gradient_checkpointing(self, module, value=False):\n"
            '        if hasattr(module, "gradient_checkpointing"):\n'
            "            module.gradient_checkpointing = value\n",
            encoding="utf-8",
        )
        _patch_dvst_repo_for_py313(fake_repo)
        _patch_dvst_repo_for_py313(fake_repo)  # idempotent second call
        dtxt = (mod_dir / "dit_attention.py").read_text(encoding="utf-8")
        self.assertIn("enable=None, gradient_checkpointing_func=None", dtxt)
        self.assertIn("weights_only=False", dtxt)
        self.assertEqual((mod_dir / "model.py").read_text(encoding="utf-8").count("weights_only=False"), 2)

        # 2. Runtime monkey-patch rescues unpatched old-signature DiTNetModel under diffusers>=0.30
        class _LegacyDiffusers024DiT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gradient_checkpointing = False
                self.transformer_blocks = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "attn1": nn.ModuleDict({"to_q": nn.Linear(16, 16), "to_v": nn.Linear(16, 16)}),
                                "attn_adapter": nn.ModuleDict(
                                    {
                                        "to_q": nn.Linear(16, 16),
                                        "to_k": nn.Linear(16, 16),
                                        "to_v": nn.Linear(16, 16),
                                        "to_out": nn.Linear(16, 16),
                                    }
                                ),
                            }
                        )
                        for _ in range(10)
                    ]
                )

            def _set_gradient_checkpointing(self, module: nn.Module, value: bool = False) -> None:
                if hasattr(module, "gradient_checkpointing"):
                    setattr(module, "gradient_checkpointing", value)

            def enable_gradient_checkpointing(self, gradient_checkpointing_func: object = None) -> None:
                # Exact diffusers>=0.30 call signature that crashed upstream D-VST!
                self._set_gradient_checkpointing(  # type: ignore[call-arg]
                    enable=True, gradient_checkpointing_func=gradient_checkpointing_func
                )

        leg_dit = _LegacyDiffusers024DiT()
        with self.assertRaises(TypeError):
            leg_dit.enable_gradient_checkpointing()
        _install_compat_gradient_checkpointing(leg_dit, enabled=True)
        self.assertTrue(leg_dit.gradient_checkpointing)

        # 3. Real D-VST `attn_adapter` (no `attn2`) receives exact 32 DoRA layers across last 8 blocks
        n_dora = inject_dora_into_last_dit_blocks(leg_dit, rank=8, alpha=8.0, last_n_blocks=8)
        self.assertEqual(n_dora, 32)
        self.assertIsInstance(leg_dit.transformer_blocks[-1]["attn_adapter"]["to_q"], DoRALinear)
        self.assertFalse(leg_dit.transformer_blocks[-1]["attn_adapter"]["to_q"].weight.requires_grad)

    def test_v31_slide_global_glass_lock_dry_transmittance_adapter_and_v30_resume(self) -> None:
        """Verify Pivot P1 v3.1: Slide-Global Glass Lock (vignette+dust), `gamma_dry` `[0.22,0.90]`, & v3.0->v3.1 resume."""
        from tools.vs_methods.slot_b.pivot_p1 import (
            DryToMountedTransmittanceAdapter,
            compute_od_quantile_match_loss,
            compute_slide_global_flatfield_and_ext_glass_fp32,
        )

        # 1. DryToMountedTransmittanceAdapter: init 0.40, clamp [0.22, 0.90], dark stroma lift, FP32 gradient
        dta = DryToMountedTransmittanceAdapter(gamma_init=0.40)
        g_init = dta.current_gamma_dry_fp32()
        self.assertAlmostEqual(float(g_init.mean().item()), 0.40, places=5)
        x_dry = torch.tensor([[[[0.12, 0.24], [0.48, 0.965]]]]).expand(1, 3, 2, 2).clone().requires_grad_(True)
        x_mnt = dta(x_dry)
        self.assertGreater(float(x_mnt[0, 0, 0, 1].item()), 0.53)  # 0.24 dry stroma lifted to ~0.55 coverslipped
        self.assertLess(float(x_mnt[0, 0, 0, 0].item()), float(x_mnt[0, 0, 0, 1].item()))
        self.assertLess(float(x_mnt[0, 0, 0, 1].item()), float(x_mnt[0, 0, 1, 0].item()))
        x_mnt.mean().backward()
        self.assertIsNotNone(dta.raw_gamma_dry.grad)
        self.assertGreater(float(dta.raw_gamma_dry.grad.norm().item()), 1e-5)

        for extreme in (-1000.0, 1000.0):
            with torch.no_grad():
                dta.raw_gamma_dry.fill_(extreme)
            g_ext = float(dta.current_gamma_dry_fp32().mean().item())
            self.assertGreaterEqual(g_ext, 0.22 - 1e-6)
            self.assertLessEqual(g_ext, 0.90 + 1e-6)

        # 2. Slide-Global Exterior Glass Lock: radial 4X corner vignetting (0.56) + 2x2 dust speck + interior lumen
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 128), torch.linspace(-1.0, 1.0, 192), indexing="ij"
        )
        rad2 = (xx * xx + yy * yy) / 2.0  # 0.0 center -> 1.0 corners
        vig_glass = (0.95 - 0.39 * rad2).clamp(0.55, 0.95)  # corners drop to 0.56!
        slide_01 = vig_glass.unsqueeze(0).repeat(3, 1, 1)
        slide_01[:, 36:96, 56:136] = 0.24  # dark dry unmounted biopsy core
        slide_01[:, 58:72, 88:102] = 0.92  # 196 px^2 interior open crypt lumen (< 1600 px^2)
        slide_01[:, 6:8, 6:8] = 0.32  # 2x2 isolated dust speck on corner glass!

        sg = compute_slide_global_flatfield_and_ext_glass_fp32(slide_01, magnification="4X")
        self.assertGreater(float(sg["m_ext_glass_cpu"][0, 0, 2, 2].item()), 0.98)  # vignetted 0.56 corner locked!
        self.assertGreater(float(sg["m_ext_glass_cpu"][0, 0, 6, 6].item()), 0.98)  # 2x2 dust speck opened & locked!
        self.assertAlmostEqual(float(sg["m_ext_glass_cpu"][0, 0, 64, 95].item()), 0.0, places=5)  # interior lumen safe!

        gen4 = _make_mock_p1_gen("4X", dit_window_size=128).eval()
        with gen4.slide_global_lock(slide_01):
            pred_locked = tiled_infer.infer(gen4, slide_01, tile_size=64, overlap=16, blend_space="od")
        # Corner glass pixel (2, 2) must equal pure CTUMP_SLIDE_I0_RGB (~0.965) despite 0.56 vignette & 0 tissue in tile!
        self.assertGreater(float(pred_locked[:, 2, 2].mean().item()), 0.962)

        # 3. Upgraded asymmetric counterstain OD quantile loss preserves royal indigo nuclei on Eosin counterstain
        #    (C_H=0.95, C_E=0.18 -> 0 loss) while penalizing sub-nuclear grey C_H haze in Eosin stroma (C_E=0.55, C_H=0.18)
        mask_one = torch.ones((1, 1, 32, 32), dtype=torch.float32)
        ref_ch = torch.full((1, 1, 32, 32), 0.01, dtype=torch.float32)
        ref_ce = torch.full((1, 1, 32, 32), 0.55, dtype=torch.float32)
        ref_ch[:, :, :8, :] = 0.95  # 25% royal indigo nuclei
        ref_ce[:, :, :8, :] = 0.18  # real cytoplasmic Eosin counterstain underneath nuclei!
        ref_ch[:, :, 8:14, :] = 0.0
        ref_ce[:, :, 8:14, :] = 0.02  # translucent white goblet mucin vacuoles!
        l_good = compute_od_quantile_match_loss(ref_ch, ref_ce, ref_ch, ref_ce, mask_one, mask_one)
        hazy_ch = ref_ch.clone()
        hazy_ch[:, :, 14:, :] = 0.19  # sub-nuclear grey C_H haze (< 0.45 * 0.55) polluting Eosin stroma
        hazy_ch.requires_grad_(True)
        l_hazy = compute_od_quantile_match_loss(hazy_ch, ref_ce, ref_ch, ref_ce, mask_one, mask_one)
        l_hazy.backward()
        self.assertLess(float(l_good.item()), 1e-5)
        self.assertGreater(float(l_hazy.item()), 0.15)
        self.assertIsNotNone(hazy_ch.grad)
        self.assertGreater(float(hazy_ch.grad[:, :, 14:, :].mean().item()), 0.0)

        # 4. Seamless v3.0 -> v3.1 hot-resume compatibility (missing dry_transmittance_adapter + shorter opt_g group)
        data_dir = self.scratch_root / "v30_cohort" / "10X"
        manifest_p = self.scratch_root / "v30_manifest.json"
        p_tr, p_va = "123456abcdef", "fedcba654321"
        manifest_p.write_text(
            json.dumps(
                {
                    "schema_version": "test_v1",
                    "split_seed": 2026,
                    "hash_algo": "sha256_12",
                    "splits": {"train": [p_tr], "val": [p_va], "test": ["000011112222"]},
                    "subsplits": {"train_core_bilateral": [p_tr], "val_bilateral": [p_va]},
                    "bilateral_10x_hashes": [p_tr, p_va],
                }
            ),
            encoding="utf-8",
        )
        rng = np.random.default_rng(7)
        for ph in (p_tr, p_va):
            for sub in ("tho_A", "he_A"):
                d = data_dir / ph / sub
                d.mkdir(parents=True, exist_ok=True)
                arr = rng.integers(90, 235, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(d / "s0.png")

        drv = self.scratch_root / "v30_drive"
        run_pivot_p1_slot_b_training(
            job_id="slot_b_p1_v30_compat",
            magnification="10X",
            data_roots=[data_dir],
            manifest_path=manifest_p,
            local_work_dir=self.scratch_root / "v30_w1",
            drive_run_dir=drv,
            patch_size=64,
            batch_size=1,
            grad_accum_steps=1,
            num_workers=0,
            max_steps=1,
            cone_warmup_steps=0,
            eval_every_steps=1,
            ckpt_every_steps=1,
            precision="fp32",
            allow_download=False,
            smoke=True,
            injected_generator=_make_mock_p1_gen("10X", dit_window_size=64),
        )
        ckpt_f = drv / "checkpoints" / "last_checkpoint.pth"
        sidecar = ckpt_f.with_name(ckpt_f.name + ".sha256.json")
        if sidecar.is_file():
            sidecar.unlink()
        raw_p = torch.load(ckpt_f, map_location="cpu", weights_only=False)
        raw_p["model_state_dict"] = {
            k: v for k, v in raw_p["model_state_dict"].items() if not k.startswith("dry_transmittance_adapter.")
        }
        if raw_p["optimizers"]["opt_g"]["param_groups"][0]["params"]:
            dropped_id = raw_p["optimizers"]["opt_g"]["param_groups"][0]["params"].pop()
            raw_p["optimizers"]["opt_g"]["state"].pop(dropped_id, None)
        torch.save(raw_p, ckpt_f)

        res_resumed = run_pivot_p1_slot_b_training(
            job_id="slot_b_p1_v30_compat",
            magnification="10X",
            data_roots=[data_dir],
            manifest_path=manifest_p,
            local_work_dir=self.scratch_root / "v30_w2",
            drive_run_dir=drv,
            patch_size=64,
            batch_size=1,
            grad_accum_steps=1,
            num_workers=0,
            max_steps=2,
            cone_warmup_steps=0,
            eval_every_steps=2,
            ckpt_every_steps=2,
            precision="fp32",
            allow_download=False,
            smoke=True,
            injected_generator=_make_mock_p1_gen("10X", dit_window_size=64),
        )
        self.assertEqual(res_resumed["final_step"], 2)


if __name__ == "__main__":
    unittest.main()

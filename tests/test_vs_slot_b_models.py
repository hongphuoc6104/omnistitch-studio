"""Unit & Integration Tests for Slot B (`@trainer-2`) Models & FP32 Loss Suites (`models_losses.py`).

Strictly obeys Disk Rule #29 and Global Rule 2:
- Zero writes to `/tmp`, `~/`, or `~/.cache` (0 disk writes required).
- Zero network/weight downloads on local host (`use_sd_turbo_pretrained=False` or local mock backbone).
- Completes in `< 3s` on CPU with 100% AST-verified `self.assert*` statements.
"""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn as nn

from tools.vs_bench import infer as vs_bench_infer
from tools.vs_methods.slot_b.common_physics import CTUMP_SLIDE_I0_RGB, GlandStructureExtractor
from tools.vs_methods.slot_b.ema_ckpt import PrecisionRuntime
from tools.vs_methods.slot_b.models_losses import (
    SLOT_B_METHOD_REGISTRY,
    SYNTH_SIM2REAL_TURBO_ALIASES,
    DoRAConv2d,
    DoRALinear,
    MultiScaleSpectralPatchDiscriminator,
    Phase0AntiStegoDegradModule,
    SDTurboSeveredSkipGenerator,
    SeveredSkipConvNeXtTurboGenerator,
    SlotBMethodConfig,
    SynthPairSim2RealLossSuite,
    build_slot_b_method,
    execute_training_microstep,
)


def _make_synthetic_histology_pair(
    batch_size: int = 2,
    h: int = 64,
    w: int = 64,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create synthetic `(x_tho_m11, y_he_m11)` with clean exterior glass border and central biopsy."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Clean glass border (~I_0 = 0.968) and darker central tissue region with nuclear blobs
    x_01 = torch.full((batch_size, 3, h, w), 0.96, dtype=torch.float32)
    y_01 = torch.tensor(CTUMP_SLIDE_I0_RGB, dtype=torch.float32).view(1, 3, 1, 1).repeat(batch_size, 1, h, w)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, dtype=torch.float32),
        indexing="ij",
    )
    tissue_box = ((yy.abs() < 0.62) & (xx.abs() < 0.62)).float().view(1, 1, h, w)
    nuc_grid = (torch.sin(yy * 18.0) * torch.sin(xx * 18.0)).clamp(min=0.0).view(1, 1, h, w)
    stroma_wave = (0.5 + 0.5 * torch.cos(yy * 7.0 + xx * 5.0)).view(1, 1, h, w)

    noise_x = 0.04 * torch.randn((batch_size, 3, h, w), generator=gen)
    x_tissue = (0.45 - 0.14 * nuc_grid - 0.08 * stroma_wave + noise_x).clamp(0.12, 0.85)
    x_01 = x_01 * (1.0 - tissue_box) + x_tissue * tissue_box

    # Independent 2D Eosin stroma density + Hematoxylin nuclear peaks (realistic 2-stain GI mucosa)
    stroma_rgb = torch.tensor([0.90, 0.50, 0.78], dtype=torch.float32).view(1, 3, 1, 1) * (0.82 + 0.25 * stroma_wave)
    nuclei_rgb = torch.tensor([0.32, 0.24, 0.58], dtype=torch.float32).view(1, 3, 1, 1)
    he_tissue = stroma_rgb * (1.0 - 0.75 * nuc_grid) + nuclei_rgb * (0.75 * nuc_grid)
    he_tissue = (he_tissue + 0.02 * torch.randn((batch_size, 3, h, w), generator=gen)).clamp(0.08, 0.95)
    y_01 = y_01 * (1.0 - tissue_box) + he_tissue * tissue_box

    return x_01 * 2.0 - 1.0, y_01 * 2.0 - 1.0


class _MockTinyVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 8, kernel_size=3, stride=2, padding=1),
        )
        self.quant_conv = nn.Conv2d(8, 8, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(4, 8, kernel_size=1)
        self.decoder = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Upsample(scale_factor=4.0, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )


class _MockTinyUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(4, 16, kernel_size=3, padding=1)
        self.gn = nn.GroupNorm(4, 16)
        self.cross_proj = nn.Linear(12, 16)
        self.conv_out = nn.Conv2d(16, 4, kernel_size=3, padding=1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> SimpleNamespace:
        _ = timestep
        h = torch.nn.functional.silu(self.gn(self.conv_in(sample)))
        ctx = self.cross_proj(encoder_hidden_states.mean(dim=1)).unsqueeze(-1).unsqueeze(-1)
        out = self.conv_out(h + ctx)
        return SimpleNamespace(sample=out)


class TestSlotBModelsAndLosses(unittest.TestCase):
    def test_dora_linear_and_conv2d_fp32_decomposition(self) -> None:
        torch.manual_seed(2026)
        base_lin = nn.Linear(12, 8)
        dora_lin = DoRALinear(12, 8, rank=4, alpha=8.0, base_layer=base_lin, freeze_base=True)
        self.assertFalse(dora_lin.weight.requires_grad)
        self.assertTrue(dora_lin.lora_A.requires_grad)
        self.assertTrue(dora_lin.lora_B.requires_grad)
        self.assertTrue(dora_lin.m.requires_grad)

        x_lin = torch.randn(3, 12)
        # At initialization (lora_B == 0), DoRA output must match base_layer identically
        with torch.no_grad():
            diff_init = (dora_lin(x_lin) - base_lin(x_lin)).abs().max().item()
        self.assertLess(diff_init, 1e-5)

        base_conv = nn.Conv2d(6, 10, kernel_size=3, padding=1)
        dora_conv = DoRAConv2d(6, 10, kernel_size=3, padding=1, rank=4, alpha=8.0, base_layer=base_conv, freeze_base=True)
        self.assertFalse(dora_conv.weight.requires_grad)

        opt = torch.optim.AdamW(
            [p for p in list(dora_lin.parameters()) + list(dora_conv.parameters()) if p.requires_grad],
            lr=1e-2,
        )
        x_img = torch.randn(2, 6, 16, 16)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            y1 = dora_lin(x_lin).float().pow(2).mean() + dora_conv(x_img).float().pow(2).mean()
        y1.backward()
        self.assertIsNone(dora_lin.weight.grad)
        self.assertIsNotNone(dora_lin.lora_B.grad)
        self.assertGreater(float(dora_conv.lora_B.grad.abs().sum().item()), 0.0)
        opt.step()
        opt.zero_grad()

        # Step 2: once lora_B != 0, lora_A receives active nonzero gradients as well
        y2 = dora_lin(x_lin).pow(2).mean() + dora_conv(x_img).pow(2).mean()
        y2.backward()
        self.assertGreater(float(dora_lin.lora_A.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(dora_conv.lora_A.grad.abs().sum().item()), 0.0)

    def test_phase0_anti_stego_degrad_module_and_audit(self) -> None:
        torch.manual_seed(2026)
        x_tho_m11, y_he_m11 = _make_synthetic_histology_pair(batch_size=2, h=64, w=64)
        x_real_01 = (x_tho_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        y_he_01 = (y_he_m11 * 0.5 + 0.5).clamp(0.0, 1.0)

        degrad = Phase0AntiStegoDegradModule(magnification="10X", hidden_dim=16, num_blocks=2)
        out = degrad(y_he_01, deterministic=True, return_dict=True)
        self.assertIsInstance(out, dict)
        self.assertEqual(tuple(out["tho_hyb_m11"].shape), (2, 3, 64, 64))
        self.assertEqual(tuple(out["feats_5ch"].shape), (2, 5, 64, 64))
        self.assertGreaterEqual(float(out["tho_hyb_m11"].min().item()), -1.0001)
        self.assertLessEqual(float(out["tho_hyb_m11"].max().item()), 1.0001)

        # Calibration loss backward check
        degrad.train()
        cal_loss = degrad.compute_calibration_loss(y_he_01, x_real_01)
        self.assertEqual(cal_loss.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(cal_loss).item()))
        cal_loss.backward()
        grad_total = sum(
            float(p.grad.abs().sum().item()) for p in degrad.parameters() if p.grad is not None
        )
        self.assertGreater(grad_total, 0.0)

        # Steganography audit check (stain-blind 5-ch bottleneck + STE uint8 -> low fragility drop)
        audit = degrad.audit_steganography(y_he_01)
        self.assertIn("stego_fragility_drop", audit)
        self.assertIn("probe_r2_clean", audit)
        self.assertTrue(bool(audit["stego_gate_pass"]))
        self.assertLessEqual(float(audit["stego_fragility_drop"]), 0.04)

    def test_m3_severed_skip_zero_leak_phase2_freeze_and_masked_ttt(self) -> None:
        torch.manual_seed(2026)
        cfg = SlotBMethodConfig(
            method_id="m3_synth_sim2real_turbo",
            magnification="10X",
            patch_size=64,
            dora_rank=4,
            base_channels=16,
            phase=1,
            freeze_decoder_phase2=True,
        )
        bundle = build_slot_b_method(cfg)
        self.assertIn("m3_synth_sim2real_turbo", SLOT_B_METHOD_REGISTRY)
        gen: SeveredSkipConvNeXtTurboGenerator = bundle["generator"]
        disc: MultiScaleSpectralPatchDiscriminator = bundle["discriminator"]
        loss_suite: SynthPairSim2RealLossSuite = bundle["loss_suite"]
        degrad: Phase0AntiStegoDegradModule = bundle["degrad_module"]
        self.assertIsInstance(gen, SeveredSkipConvNeXtTurboGenerator)
        self.assertIsInstance(disc, MultiScaleSpectralPatchDiscriminator)
        self.assertIsInstance(loss_suite, SynthPairSim2RealLossSuite)
        self.assertIsInstance(degrad, Phase0AntiStegoDegradModule)

        # 1. Verify hard-severed 1:1 and 1/2 skips have weight=0 and requires_grad=False
        for sk in (gen.skip_1_1, gen.skip_1_2):
            self.assertFalse(sk.weight.requires_grad)
            self.assertFalse(sk.bias.requires_grad)
            self.assertEqual(float(sk.weight.abs().max().item()), 0.0)

        # Functional proof of 0 leak from 1:1 & 1/2 encoder stages into decoder:
        # Lock <= 1/4 encoder features (e4, e8, b16) and gland_extractor outputs, then perturb 1:1 input
        x_a, y_he_m11 = _make_synthetic_histology_pair(batch_size=2, h=64, w=64)
        fixed_gland = gen.gland_extractor(x_a)
        with torch.no_grad():
            _, _, fixed_e4, fixed_e8, fixed_b16 = gen.encode_deep_features(x_a)

        hooks = [
            gen.gland_extractor.register_forward_hook(lambda _m, _i, _o: fixed_gland),
            gen.encoder_down_1_4.register_forward_hook(lambda _m, _i, _o: fixed_e4),
            gen.encoder_down_1_8.register_forward_hook(lambda _m, _i, _o: fixed_e8),
            gen.bottleneck.register_forward_hook(lambda _m, _i, _o: fixed_b16),
        ]
        try:
            x_probe = x_a.clone().detach().requires_grad_(True)
            out_a = gen(x_probe, deterministic=True)
            if out_a.requires_grad:
                (out_a.sum()).backward()
            # Zero gradient flows through 1:1 or 1/2 when <= 1/4 pathways are clamped!
            grad_leak = 0.0 if x_probe.grad is None else float(x_probe.grad.abs().max().item())
            self.assertEqual(grad_leak, 0.0)

            checker = torch.ones_like(x_a)
            checker[:, :, ::2, 1::2] = -1.0
            checker[:, :, 1::2, ::2] = -1.0
            out_b = gen((x_a + 0.35 * checker).clamp(-1.0, 1.0), deterministic=True)
            self.assertEqual(float((out_a.detach() - out_b.detach()).abs().max().item()), 0.0)
        finally:
            for h in hooks:
                h.remove()

        # 2. Phase 1 & Phase 2 microstep execution + set_sim2real_phase(2) ADDA Decoder lock
        rt = PrecisionRuntime.auto_detect(requested="bf16", device="cpu")
        s1 = execute_training_microstep(
            method_id="m3_synth_sim2real_turbo",
            phase=1,
            generator=gen,
            discriminator=disc,
            loss_suite=loss_suite,
            degrad_module=degrad,
            precision=rt,
            x_real_m11=x_a,
            y_real_m11=y_he_m11,
        )
        self.assertEqual(s1["loss_g"].dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(s1["loss_g"]).item()))
        self.assertTrue(bool(torch.isfinite(s1["loss_d"]).item()))

        gen.set_sim2real_phase(2)
        for p in gen.decoder.parameters():
            self.assertFalse(p.requires_grad)
        for p in gen.bl_head.parameters():
            self.assertFalse(p.requires_grad)
        self.assertTrue(any(p.requires_grad for p in gen.encoder_down_1_4.parameters()))

        dec_before = {k: v.detach().clone() for k, v in gen.decoder.state_dict().items()}
        bl_before = {k: v.detach().clone() for k, v in gen.bl_head.state_dict().items()}
        enc_before = {k: v.detach().clone() for k, v in gen.input_norm.state_dict().items()}

        opt_p2 = torch.optim.AdamW([p for p in gen.parameters() if p.requires_grad], lr=5e-3)
        opt_p2.zero_grad()
        s2 = execute_training_microstep(
            method_id="m3_synth_sim2real_turbo",
            phase=2,
            generator=gen,
            discriminator=disc,
            loss_suite=loss_suite,
            degrad_module=degrad,
            precision=rt,
            x_real_m11=x_a,
            y_real_m11=y_he_m11,
            x_serial_m11=x_a,
            y_serial_m11=y_he_m11,
            pair_iou=torch.tensor([0.72, 0.30], dtype=torch.float32),
            replay_ratio=0.5,
        )
        self.assertEqual(s2["loss_g"].dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(s2["loss_g"]).item()))
        rt.backward(s2["loss_g"])
        rt.optimizer_step(opt_p2, clip_params=[p for p in gen.parameters() if p.requires_grad])

        for k, v in gen.decoder.state_dict().items():
            self.assertTrue(torch.equal(v, dec_before[k]))
        for k, v in gen.bl_head.state_dict().items():
            self.assertTrue(torch.equal(v, bl_before[k]))
        enc_changed = any(not torch.equal(v, enc_before[k]) for k, v in gen.input_norm.state_dict().items())
        self.assertTrue(enc_changed)

        # 3. slide_level_masked_ttt calibrates N_phi inside context and restores phi in finally
        phi_orig = {k: v.detach().clone() for k, v in gen.input_norm.state_dict().items()}
        with gen.slide_level_masked_ttt(x_a, steps=3, lr=2e-2):
            adapted = any(not torch.equal(v, phi_orig[k]) for k, v in gen.input_norm.state_dict().items())
            self.assertTrue(adapted)
            out_ttt = gen(x_a, deterministic=True)
            self.assertEqual(tuple(out_ttt.shape), (2, 3, 64, 64))

        for k, v in gen.input_norm.state_dict().items():
            self.assertTrue(torch.equal(v, phi_orig[k]))

        # Verify restoration even if an exception occurs inside the TTT block
        with self.assertRaises(RuntimeError):
            with gen.slide_level_masked_ttt(x_a, steps=2, lr=2e-2):
                raise RuntimeError("simulated inference abort")
        for k, v in gen.input_norm.state_dict().items():
            self.assertTrue(torch.equal(v, phi_orig[k]))

    def test_sd_turbo_severed_skip_wrapper_with_mock_backbone(self) -> None:
        torch.manual_seed(2026)
        cfg = SlotBMethodConfig(
            method_id="m3_synth_sim2real_turbo",
            magnification="4X",
            dora_rank=4,
            use_sd_turbo_pretrained=True,
            phase=1,
        )
        sd_gen = SDTurboSeveredSkipGenerator(
            cfg,
            vae=_MockTinyVAE(),
            unet=_MockTinyUNet(),
            prompt_embeds=torch.randn(1, 8, 12),
        )
        self.assertFalse(hasattr(sd_gen, "text_encoder"))
        self.assertEqual(float(sd_gen.skip_1_1.weight.abs().max().item()), 0.0)
        self.assertFalse(sd_gen.skip_1_1.weight.requires_grad)

        x_m11, _ = _make_synthetic_histology_pair(batch_size=2, h=64, w=64)
        with sd_gen.slide_level_masked_ttt(x_m11, steps=2):
            y_out = sd_gen(x_m11, deterministic=True)
        self.assertEqual(tuple(y_out.shape), (2, 3, 64, 64))
        self.assertEqual(y_out.dtype, torch.float32)

        sd_gen.set_sim2real_phase(1)
        self.assertTrue(any(p.requires_grad for p in sd_gen.vae_decoder.parameters()))
        sd_gen.set_sim2real_phase(2)
        self.assertTrue(all(not p.requires_grad for p in sd_gen.vae_decoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in sd_gen.dec_refine.parameters()))
        self.assertTrue(all(not p.requires_grad for p in sd_gen.bl_head.parameters()))
        self.assertTrue(any(p.requires_grad for p in sd_gen.unet.parameters()))

        # Verify BF16 frozen base weights work seamlessly when called with FP32 inputs outside autocast
        sd_bf16 = SDTurboSeveredSkipGenerator(
            cfg,
            vae=_MockTinyVAE().to(torch.bfloat16),
            unet=_MockTinyUNet().to(torch.bfloat16),
            prompt_embeds=torch.randn(1, 8, 12),
        ).eval()
        with torch.no_grad():
            y_bf16_out = sd_bf16(x_m11.float(), deterministic=True)
        self.assertEqual(tuple(y_bf16_out.shape), (2, 3, 64, 64))
        self.assertEqual(y_bf16_out.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(y_bf16_out).all().item()))

    def test_registry_aliases_and_vs_bench_infer_compatibility(self) -> None:
        torch.manual_seed(2026)
        for alias in ("m2_synth_sim2real_turbo", "m3_synth_sim2real_turbo", "synth_sim2real_turbo"):
            self.assertIn(alias, SLOT_B_METHOD_REGISTRY)
            self.assertIn(alias, SYNTH_SIM2REAL_TURBO_ALIASES)
            self.assertIs(SLOT_B_METHOD_REGISTRY[alias], SLOT_B_METHOD_REGISTRY["m2_synth_sim2real_turbo"])

        bundle = build_slot_b_method(
            SlotBMethodConfig(method_id="m2_synth_sim2real_turbo", magnification="4X", patch_size=48, base_channels=16, dora_rank=4)
        )
        self.assertIsInstance(bundle["generator"], SeveredSkipConvNeXtTurboGenerator)
        self.assertIsInstance(bundle["discriminator"], MultiScaleSpectralPatchDiscriminator)
        self.assertIsInstance(bundle["loss_suite"], SynthPairSim2RealLossSuite)
        self.assertIsInstance(bundle["degrad_module"], Phase0AntiStegoDegradModule)

        # Verify m2_beerlambert_uot_cfm is NOT duplicated in Slot B per #201/#204
        self.assertNotIn("m2_beerlambert_uot_cfm", SLOT_B_METHOD_REGISTRY)
        with self.assertRaises(ValueError):
            build_slot_b_method(SlotBMethodConfig(method_id="m2_beerlambert_uot_cfm"))

        # Verify pure blank glass locks strictly to slide white I_0 (fixes #186 glass=0.885)
        gen: SeveredSkipConvNeXtTurboGenerator = bundle["generator"].eval()
        blank_glass_m11 = torch.full((1, 3, 48, 48), 0.94, dtype=torch.float32)
        glass_out = gen(blank_glass_m11, deterministic=True, return_dict=True)
        self.assertEqual(float(glass_out["conc"].abs().max().item()), 0.0)
        i0_ref = torch.tensor(CTUMP_SLIDE_I0_RGB, dtype=torch.float32).view(1, 3, 1, 1)
        self.assertLess(float((glass_out["he_01"] - i0_ref).abs().max().item()), 1e-5)

        # Verify 100% plug-and-play compatibility with tools.vs_bench.infer (tiled OD blending)
        x_m11, y_m11 = _make_synthetic_histology_pair(batch_size=2, h=48, w=48)
        fov_u8 = np.clip(((x_m11[0].permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        fov_72 = np.pad(fov_u8, ((12, 12), (12, 12), (0, 0)), mode="edge")

        he_fov = vs_bench_infer(gen, fov_72, tile_size=48, overlap=16, blend_space="od")
        self.assertEqual(he_fov.shape, (72, 72, 3))
        self.assertEqual(he_fov.dtype, np.uint8)
        # Exterior border glass cleanliness >= 0.94 (240/255)
        self.assertGreaterEqual(float(he_fov[:6, :6].mean()) / 255.0, 0.94)

        # Verify microstep works directly under alias "m2_synth_sim2real_turbo"
        gen.train()
        rt = PrecisionRuntime.auto_detect(requested="bf16", device="cpu")
        step_m2 = execute_training_microstep(
            method_id="m2_synth_sim2real_turbo",
            phase=1,
            generator=bundle["generator"],
            discriminator=bundle["discriminator"],
            loss_suite=bundle["loss_suite"],
            degrad_module=bundle["degrad_module"],
            precision=rt,
            x_real_m11=x_m11,
            y_real_m11=y_m11,
        )
        self.assertEqual(step_m2["loss_g"].dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(step_m2["loss_g"]).item()))

        # Verify 4X Rayleigh null-space guard zeroes DoG nuclear ring channel
        g_4x = GlandStructureExtractor(magnification="4X")(x_m11)
        self.assertEqual(float(g_4x["dog_band_1_4"].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

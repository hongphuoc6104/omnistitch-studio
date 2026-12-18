"""CPU unit & E2E tests for HE-CUT fine-tuning & projected discriminator infrastructure.

Covers:
1. ``FreezeSchedule`` DSL parsing, half-open intervals, presets, and strict validation.
2. Disjoint ``ResnetGenerator`` partitioning (``enc``/``res``/``dec`` for ``antialias=True/False``),
   progressive unfreezing, discriminative per-group LR multipliers, and frozen-BN ``eval()``
   stat preservation.
3. ``load_partial_init`` across HE-CUT ``G_ema`` checkpoints, ``antialias`` 0 <-> 1 remapping,
   official CUT/CycleGAN ``conv_block`` checkpoints (shape-skipping incompatible ``ConvTranspose2d``
   decoder weights), dict/prefix/callable key maps, and non-finite tensor rejection.
4. ``ProjectedDiscriminator``: RAW RGB normalization (zero white balance; ImageNet vs Kaiko
   ``[-1, 1]`` norm), multi-scale spectral-norm heads returning ``List[Tensor]`` compatible with
   ``losses.py`` (``lsgan_d_loss``, ``lsgan_g_loss``, ``LeCamEMA``), frozen-backbone isolation
   under ``D.train()``/``D.requires_grad_(True)``, gradient flow through frozen encoder to ``G``,
   progressive unfreezing of last ``N`` blocks after ``K`` iters, ``bf16`` autocast + explicit
   bfloat16 safety, HF ViT token reshaping (with CLS + register tokens), and offline fallback.
5. ``build_discriminator`` (``patch`` / ``projected_kaiko`` / ``projected_phikon`` / ``both``),
   Anti-Goodhart orthogonal default, and 4-step CPU E2E CUT training loop combining partial init,
   ``FreezeSchedule``, and ``CombinedDiscriminator``.
"""

from __future__ import annotations

import copy
import math
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

from tools.vs_methods.he_cut.finetune import (
    FreezeSchedule,
    GroupState,
    build_discriminator_param_groups,
    build_generator_param_groups,
    load_partial_init,
    parse_freeze_spec,
    partition_generator_groups,
)
from tools.vs_methods.he_cut.losses import (
    LeCamEMA,
    PatchNCELoss,
    lsgan_d_loss,
    lsgan_g_loss,
    multilayer_nce,
)
from tools.vs_methods.he_cut.networks import (
    MultiScalePatchDiscriminator,
    PatchSampleMLP,
    ResnetGenerator,
    feature_channels,
)
from tools.vs_methods.he_cut.proj_disc import (
    BACKBONE_SPECS,
    CombinedDiscriminator,
    HFViTAdapter,
    ProjectedDiscriminator,
    TinyConvPyramidEncoder,
    _tokens_to_2d,
    build_discriminator,
    resolve_backbone_spec,
)


class _MockHFViTNet(nn.Module):
    """Tiny HF DINOv2-like model emitting ``hidden_states`` with CLS + register tokens."""

    def __init__(self, hidden_size: int = 32, num_layers: int = 4, num_reg: int = 2, grid: int = 4) -> None:
        super().__init__()
        self.grid = grid
        self.num_reg = num_reg
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            num_register_tokens=num_reg,
        )
        self.patch_proj = nn.Conv2d(3, hidden_size, kernel_size=1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.reg_tokens = nn.Parameter(torch.zeros(1, num_reg, hidden_size))
        self.encoder = SimpleNamespace(
            layer=nn.ModuleList(
                nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU())
                for _ in range(num_layers)
            )
        )
        self.layers_holder = self.encoder.layer  # register as child module
        self.layernorm = nn.LayerNorm(hidden_size)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True, return_dict: bool = True):
        b = pixel_values.shape[0]
        feat = nn.functional.adaptive_avg_pool2d(self.patch_proj(pixel_values), (self.grid, self.grid))
        tokens = feat.flatten(2).transpose(1, 2)  # (B, grid*grid, C)
        prefix = torch.cat(
            [self.cls_token.expand(b, -1, -1), self.reg_tokens.expand(b, -1, -1)], dim=1
        )
        h = torch.cat([prefix, tokens], dim=1)
        states = [h]
        for blk in self.encoder.layer:
            h = h + blk(h)
            states.append(h)
        states[-1] = self.layernorm(states[-1])
        return SimpleNamespace(last_hidden_state=states[-1], hidden_states=tuple(states))


class TestFreezeSchedule(unittest.TestCase):
    def test_parse_spec_intervals_and_validation(self) -> None:
        spec = "enc:0-10000=frozen,10000+=lr0.1;res:0+=lr1.0;dec:0+=lr1.0;d:0-500=frozen,500+=lr0.5"
        rules = parse_freeze_spec(spec)
        self.assertEqual(set(rules.keys()), {"enc", "res", "dec", "d"})

        sched = FreezeSchedule(spec)
        self.assertTrue(sched.is_active)
        self.assertEqual(sched.state_at("enc", 0), GroupState(True, 0.0))
        self.assertEqual(sched.state_at("enc", 9999), GroupState(True, 0.0))
        self.assertEqual(sched.state_at("enc", 10000), GroupState(False, 0.1))
        self.assertEqual(sched.state_at("res", 0), GroupState(False, 1.0))
        self.assertEqual(sched.state_at("dec", 25000), GroupState(False, 1.0))
        self.assertEqual(sched.state_at("d", 499), GroupState(True, 0.0))
        self.assertEqual(sched.state_at("d", 500), GroupState(False, 0.5))

        # Empty / none specs are valid no-ops
        empty = FreezeSchedule("")
        self.assertFalse(empty.is_active)
        self.assertEqual(empty.state_at("enc", 0), GroupState(False, 1.0))
        self.assertFalse(FreezeSchedule("none").is_active)

        # Named preset resolves cleanly
        preset = FreezeSchedule("warm_enc_10k")
        self.assertTrue(preset.state_at("enc", 5000).frozen)
        self.assertAlmostEqual(preset.state_at("enc", 10000).lr_mult, 0.1)

        # 'g' alias expands to enc/res/dec without overriding explicit sub-group
        alias_sched = FreezeSchedule("g:0-100=frozen,100+=lr0.2;dec:0+=lr1.0")
        self.assertTrue(alias_sched.state_at("enc", 50).frozen)
        self.assertTrue(alias_sched.state_at("res", 50).frozen)
        self.assertFalse(alias_sched.state_at("dec", 50).frozen)

        # Invalid specs raise ValueError
        for bad in (
            "unknown:0+=lr1.0",
            "enc:100-50=frozen",
            "enc:0-100=frozen,50-200=lr0.1",
            "enc:0+=lr-0.5",
            "enc:0+=bogus",
            "enc_missing_colon",
            "enc:0+=lr1.0;enc:10+=lr0.5",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                parse_freeze_spec(bad)

    def test_progressive_unfreeze_discriminative_lr_and_frozen_bn_eval(self) -> None:
        torch.manual_seed(0)
        for aa in (True, False):
            gen_chk = ResnetGenerator(ngf=8, n_blocks=2, antialias=aa)
            parts = partition_generator_groups(gen_chk)
            self.assertEqual(set(parts.keys()), {"enc", "res", "dec"})
            self.assertGreater(len(parts["enc"]), 0)
            self.assertEqual(len(parts["res"]), 2)
            self.assertGreater(len(parts["dec"]), 0)

        gen = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        disc = MultiScalePatchDiscriminator(ndf=8, num_scales=2)
        base_lr = 2e-4
        opt_g = torch.optim.Adam(build_generator_param_groups(gen, base_lr), lr=base_lr)
        opt_d = torch.optim.Adam(build_discriminator_param_groups(disc, base_lr), lr=base_lr)

        spec = "enc:0-3=frozen,3+=lr0.1;res:0+=lr0.5;dec:0+=lr1.0;d:0-2=frozen,2+=lr0.5"
        sched = FreezeSchedule(spec, gen=gen, disc=disc)

        parts = partition_generator_groups(gen)
        enc_bns = [m for mod in parts["enc"] for m in mod.modules() if isinstance(m, nn.BatchNorm2d)]
        dec_bns = [m for mod in parts["dec"] for m in mod.modules() if isinstance(m, nn.BatchNorm2d)]
        self.assertGreater(len(enc_bns), 0)
        self.assertGreater(len(dec_bns), 0)

        enc_w_init = [p.detach().clone() for mod in parts["enc"] for p in mod.parameters()]
        dec_w_init = [p.detach().clone() for mod in parts["dec"] for p in mod.parameters()]
        enc_rm_init = [bn.running_mean.detach().clone() for bn in enc_bns]
        enc_rv_init = [bn.running_var.detach().clone() for bn in enc_bns]

        # Step it=0 (enc frozen, d frozen, res=0.5x, dec=1.0x)
        gen.train()
        disc.train()
        sched.apply(it=0, base_lr=base_lr, opt_g=opt_g, opt_d=opt_d)

        self.assertTrue(sched.has_trainable_g(0))
        self.assertFalse(sched.has_trainable_d(0))
        self.assertTrue(sched.has_trainable_d(2))

        for bn in enc_bns:
            self.assertFalse(bn.training)
        for bn in dec_bns:
            self.assertTrue(bn.training)
        for mod in parts["enc"]:
            for p in mod.parameters():
                self.assertFalse(p.requires_grad)

        lr_by_name = {pg["group_name"]: pg["lr"] for pg in opt_g.param_groups}
        self.assertAlmostEqual(lr_by_name["enc"], 0.0)
        self.assertAlmostEqual(lr_by_name["res"], base_lr * 0.5)
        self.assertAlmostEqual(lr_by_name["dec"], base_lr * 1.0)
        self.assertAlmostEqual(opt_d.param_groups[0]["lr"], 0.0)

        # Forward + backward + optimizer step while enc is frozen
        x = torch.randn(2, 3, 32, 32)
        out = gen(x)
        loss = (out ** 2).mean()
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()

        # Frozen enc weights and BN running stats MUST be bit-exact unchanged
        for p_now, p0 in zip([p for mod in parts["enc"] for p in mod.parameters()], enc_w_init):
            self.assertTrue(torch.equal(p_now, p0))
        for bn, rm0, rv0 in zip(enc_bns, enc_rm_init, enc_rv_init):
            self.assertTrue(torch.equal(bn.running_mean, rm0))
            self.assertTrue(torch.equal(bn.running_var, rv0))
        # Unfrozen dec weights MUST have updated
        dec_moved = any(
            not torch.equal(p_now, p0)
            for p_now, p0 in zip([p for mod in parts["dec"] for p in mod.parameters()], dec_w_init)
        )
        self.assertTrue(dec_moved)

        # Step it=3: enc unfreezes at 0.1x LR and BN returns to train mode
        gen.train()
        disc.train()
        sched.apply(it=3, base_lr=base_lr, opt_g=opt_g, opt_d=opt_d)
        lr_by_name = {pg["group_name"]: pg["lr"] for pg in opt_g.param_groups}
        self.assertAlmostEqual(lr_by_name["enc"], base_lr * 0.1)
        self.assertAlmostEqual(opt_d.param_groups[0]["lr"], base_lr * 0.5)
        for bn in enc_bns:
            self.assertTrue(bn.training)

        out2 = gen(x)
        loss2 = (out2 ** 2).mean()
        opt_g.zero_grad(set_to_none=True)
        loss2.backward()
        opt_g.step()

        enc_moved = any(
            not torch.equal(p_now, p0)
            for p_now, p0 in zip([p for mod in parts["enc"] for p in mod.parameters()], enc_w_init)
        )
        self.assertTrue(enc_moved)
        bn_updated = any(not torch.equal(bn.running_mean, rm0) for bn, rm0 in zip(enc_bns, enc_rm_init))
        self.assertTrue(bn_updated)

        # Log dict + state dict round-trip
        logs = sched.log_dict(3, base_lr)
        self.assertTrue(all(math.isfinite(v) for v in logs.values()))
        self.assertAlmostEqual(logs["lr_enc"], base_lr * 0.1)
        st = sched.state_dict()
        sched2 = FreezeSchedule(st["spec"], gen=gen, disc=disc)
        sched2.load_state_dict(st)
        self.assertEqual(sched2.last_it, 3)


class TestLoadPartialInit(unittest.TestCase):
    def test_he_cut_file_and_cross_antialias_load(self) -> None:
        torch.manual_seed(1)
        src_no_aa = ResnetGenerator(ngf=8, n_blocks=3, antialias=False)
        dst_aa = ResnetGenerator(ngf=8, n_blocks=3, antialias=True)

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "g_ema_025000.pth"
            torch.save({"it": 25000, "G_ema": src_no_aa.state_dict()}, ckpt_path)
            rep = load_partial_init(dst_aa, ckpt_path)

        self.assertEqual(rep.source_key, "G_ema")
        self.assertGreater(rep.num_loaded, 20)
        self.assertEqual(len(rep.skipped_shape), 0)
        self.assertEqual(len(rep.skipped_nonfinite), 0)
        # Verify Conv1, Down1, Down2, ResBlock 0, UpBlock 0, and output 7x7 conv copied exactly
        self.assertTrue(torch.equal(dst_aa.model[1].weight, src_no_aa.model[1].weight))
        self.assertTrue(torch.equal(dst_aa.model[5].weight, src_no_aa.model[4].weight))
        self.assertTrue(torch.equal(dst_aa.model[9].weight, src_no_aa.model[7].weight))
        self.assertTrue(
            torch.equal(dst_aa.model[12].body[1].weight, src_no_aa.model[10].body[1].weight)
        )
        self.assertTrue(torch.equal(dst_aa.model[18].weight, src_no_aa.model[16].weight))

    def test_official_cut_remap_shape_check_and_nonfinite_guard(self) -> None:
        torch.manual_seed(2)
        dst = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        orig_up_w = dst.model[14].conv[1].weight.detach().clone()

        # Synthetic official CUT ResNet checkpoint (conv_block + mismatched ConvTranspose2d + NaN key)
        fake_cut_sd = {
            "module.model.1.weight": torch.full_like(dst.model[1].weight, 0.25),
            "module.model.4.weight": torch.full_like(dst.model[5].weight, -0.15),
            "module.model.7.weight": torch.full_like(dst.model[9].weight, 0.35),
            "module.model.10.conv_block.1.weight": torch.full_like(dst.model[12].body[1].weight, 0.45),
            "module.model.11.conv_block.5.weight": torch.full_like(dst.model[13].body[5].weight, -0.25),
            # Official ConvTranspose2d has incompatible shape (in, out, k, k) -> skipped
            "module.model.12.weight": torch.randn(32, 16, 3, 3),
            # Final 7x7 conv -> maps to model.17
            "module.model.18.weight": torch.full_like(dst.model[17].weight, 0.12),
            "module.model.18.bias": torch.tensor([float("nan"), 0.0, 0.0]),  # non-finite -> rejected!
            "module.extra_unused.weight": torch.randn(4, 4),
        }
        rep = load_partial_init(dst, {"netG": fake_cut_sd}, key_map="cut_official")
        self.assertEqual(rep.source_key, "netG")
        self.assertIn("model.1.weight", rep.loaded)
        self.assertIn("model.5.weight", rep.loaded)
        self.assertIn("model.9.weight", rep.loaded)
        self.assertIn("model.12.body.1.weight", rep.loaded)
        self.assertIn("model.13.body.5.weight", rep.loaded)
        self.assertIn("model.17.weight", rep.loaded)
        self.assertIn("model.17.bias", rep.skipped_nonfinite)
        self.assertIn("module.extra_unused.weight", rep.skipped_unmapped)
        self.assertTrue(torch.allclose(dst.model[12].body[1].weight, torch.full_like(dst.model[12].body[1].weight, 0.45)))
        # UpBlock weight untouched
        self.assertTrue(torch.equal(dst.model[14].conv[1].weight, orig_up_w))
        self.assertIn("loaded=", rep.summary())
        self.assertEqual(rep.to_dict()["num_loaded"], rep.num_loaded)

    def test_explicit_dict_prefix_and_shape_mismatch_skip(self) -> None:
        torch.manual_seed(3)
        dst = ResnetGenerator(ngf=8, n_blocks=1, antialias=True)
        orig_conv1 = dst.model[1].weight.detach().clone()
        src = {
            "ext_enc.1.weight": torch.randn(16, 3, 7, 7),  # wrong out-channels -> shape skip!
            "custom_out_w": torch.full_like(dst.model[16].weight, 0.33),
        }
        rep = load_partial_init(
            dst,
            src,
            {"ext_enc.": "model.", "custom_out_w": "model.16.weight"},
        )
        self.assertEqual(rep.loaded, ["model.16.weight"])
        self.assertEqual(len(rep.skipped_shape), 1)
        self.assertEqual(rep.skipped_shape[0][0], "model.1.weight")
        self.assertTrue(torch.equal(dst.model[1].weight, orig_conv1))
        self.assertTrue(torch.allclose(dst.model[16].weight, torch.full_like(dst.model[16].weight, 0.33)))


class TestProjectedDiscriminator(unittest.TestCase):
    def test_raw_rgb_norm_orthogonal_specs_and_hf_vit_adapter(self) -> None:
        # Verify backbone specs & Anti-Goodhart orthogonal flags
        self.assertIn("kaiko_vitb8", BACKBONE_SPECS)
        self.assertIn("ctranspath", BACKBONE_SPECS)
        self.assertIn("lunit_dino", BACKBONE_SPECS)
        self.assertTrue(resolve_backbone_spec("kaiko_vitb8").orthogonal_to_phikon)
        self.assertFalse(resolve_backbone_spec("owkin/phikon-v2").orthogonal_to_phikon)

        # Verify _tokens_to_2d strips CLS + register tokens cleanly
        tok = torch.randn(2, 1 + 2 + 16, 32)
        grid = _tokens_to_2d(tok, num_prefix_tokens=3)
        self.assertEqual(tuple(grid.shape), (2, 32, 4, 4))

        # Mock HF transformers.AutoModel so HFViTAdapter runs 100% offline on CPU
        mock_net = _MockHFViTNet(hidden_size=32, num_layers=4, num_reg=2, grid=4)
        fake_tf = SimpleNamespace(
            AutoModel=SimpleNamespace(from_pretrained=lambda *a, **kw: mock_net)
        )
        with mock.patch.dict("sys.modules", {"transformers": fake_tf}):
            disc = ProjectedDiscriminator(
                encoder_name="owkin/phikon-v2",
                head_ch=16,
                input_size=32,
                allow_fallback=False,
            )
        self.assertEqual(disc.backend_name, "hf:owkin/phikon-v2")
        self.assertEqual(disc.num_scales, 4)

        # RAW RGB preprocessing: dark gray glass (-0.4) vs brighter gray glass (+0.4) must stay distinct (zero WB!)
        dark = torch.full((1, 3, 32, 32), -0.4)
        bright = torch.full((1, 3, 32, 32), 0.4)
        p_dark = disc.preprocess(dark)
        p_bright = disc.preprocess(bright)
        self.assertGreater(float((p_bright - p_dark).mean().item()), 1.0)
        # Exact ImageNet norm check on channel 0 for value -0.4 -> 0.30 in [0,1]
        expected_c0 = (0.30 - 0.485) / 0.229
        self.assertAlmostEqual(float(p_dark[0, 0, 0, 0].item()), expected_c0, places=5)

        # Kaiko preset uses [-1, 1] (mean=0.5, std=0.5)
        kaiko_d = ProjectedDiscriminator(
            encoder_name="kaiko_vitb8",
            encoder=TinyConvPyramidEncoder(base_ch=8, num_stages=4),
            head_ch=16,
            input_size=32,
        )
        self.assertTrue(torch.allclose(kaiko_d.preprocess(dark), dark, atol=1e-5))

    def test_lsgan_lecam_grad_isolation_and_progressive_block_unfreeze(self) -> None:
        torch.manual_seed(4)
        enc = TinyConvPyramidEncoder(base_ch=8, num_stages=4)
        disc = ProjectedDiscriminator(
            encoder_name="kaiko_vitb8",
            encoder=enc,
            head_ch=16,
            input_size=32,
            unfreeze_last_n=1,
            unfreeze_after=2,
            encoder_lr_mult=0.1,
        )
        base_lr = 2e-4
        opt_d = torch.optim.Adam(disc.param_groups(base_lr), lr=base_lr)
        lecam = LeCamEMA(decay=0.99)

        # Encoder starts completely frozen and in eval() even after D.train() & D.requires_grad_(True)
        disc.train()
        disc.requires_grad_(True)
        self.assertEqual(disc.unfrozen_blocks, 0)
        for p in disc.encoder.parameters():
            self.assertFalse(p.requires_grad)
        for m in disc.encoder.modules():
            self.assertFalse(m.training)

        enc_snap = [p.detach().clone() for p in disc.encoder.parameters()]
        head_snap = [p.detach().clone() for p in disc.heads.parameters()]

        # 1) D step at it=0 (encoder frozen; heads learn)
        real_b = torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0)
        fake_b = torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0)
        disc.maybe_unfreeze(0, opt_d=opt_d, base_lr=base_lr)
        d_both = disc(torch.cat([real_b, fake_b.detach()], 0))
        self.assertIsInstance(d_both, list)
        self.assertEqual(len(d_both), 4)
        d_real = [o[:2] for o in d_both]
        d_fake = [o[2:] for o in d_both]
        loss_d = lsgan_d_loss(d_real, d_fake) + 0.1 * lecam(d_real, d_fake)
        self.assertTrue(torch.isfinite(loss_d))

        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        # Heads updated, encoder strictly unchanged
        self.assertTrue(any(not torch.equal(p, p0) for p, p0 in zip(disc.heads.parameters(), head_snap)))
        for p, p0 in zip(disc.encoder.parameters(), enc_snap):
            self.assertTrue(torch.equal(p, p0))

        # 2) G step: D.eval() & D.requires_grad_(False), gradient MUST flow through frozen encoder to input x
        disc.eval()
        disc.requires_grad_(False)
        fake_req = torch.randn(2, 3, 32, 32, requires_grad=True)
        loss_g = lsgan_g_loss(disc(fake_req))
        self.assertTrue(torch.isfinite(loss_g))
        loss_g.backward()
        self.assertIsNotNone(fake_req.grad)
        self.assertGreater(float(fake_req.grad.abs().sum().item()), 0.0)
        for p in disc.parameters():
            self.assertFalse(p.requires_grad)

        # 3) At it=2: unfreeze last 1 block (block 3); blocks 0..2 stay frozen & eval
        disc.train()
        disc.requires_grad_(True)
        changed = disc.maybe_unfreeze(2, opt_d=opt_d, base_lr=base_lr)
        self.assertTrue(changed)
        self.assertEqual(disc.unfrozen_blocks, 1)
        blocks = disc.encoder.get_blocks()
        for blk in blocks[:-1]:
            self.assertFalse(blk.training)
            for p in blk.parameters():
                self.assertFalse(p.requires_grad)
        self.assertTrue(blocks[-1].training)
        for p in blocks[-1].parameters():
            self.assertTrue(p.requires_grad)

        lr_map = {pg["group_name"]: pg["lr"] for pg in opt_d.param_groups}
        self.assertAlmostEqual(lr_map["d_enc"], base_lr * 0.1)

        last_blk_snap = [p.detach().clone() for p in blocks[-1].parameters()]
        first_blk_snap = [p.detach().clone() for p in blocks[0].parameters()]
        d_both2 = disc(torch.cat([real_b, fake_b.detach()], 0))
        loss_d2 = lsgan_d_loss([o[:2] for o in d_both2], [o[2:] for o in d_both2])
        opt_d.zero_grad(set_to_none=True)
        loss_d2.backward()
        opt_d.step()

        self.assertTrue(any(not torch.equal(p, p0) for p, p0 in zip(blocks[-1].parameters(), last_blk_snap)))
        for p, p0 in zip(blocks[0].parameters(), first_blk_snap):
            self.assertTrue(torch.equal(p, p0))

    def test_bf16_safety_and_offline_fallback(self) -> None:
        torch.manual_seed(5)
        disc = ProjectedDiscriminator(
            encoder_name="tiny",
            head_ch=16,
            input_size=32,
            shift_jitter=3,
        )
        disc.train()
        x = torch.randn(2, 3, 32, 32, requires_grad=True)

        # 1) CPU bfloat16 autocast forward + backward
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outs = disc(x)
            loss = lsgan_g_loss(outs)
        self.assertTrue(all(o.dtype == torch.float32 and torch.isfinite(o).all() for o in outs))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        # 2) Explicit bfloat16 tensor input without autocast
        x_bf16 = torch.randn(2, 3, 32, 32, dtype=torch.bfloat16)
        outs2 = disc(x_bf16)
        self.assertTrue(all(o.dtype == torch.float32 and torch.isfinite(o).all() for o in outs2))

        # 3) Offline fallback when HF / timm / torch.hub fail
        with mock.patch("torch.hub.load", side_effect=RuntimeError("offline")):
            with mock.patch.dict("sys.modules", {"transformers": None, "timm": None}):
                fb = ProjectedDiscriminator(
                    encoder_name="owkin/phikon-v2",
                    head_ch=16,
                    input_size=64,
                    allow_fallback=True,
                )
                self.assertIn("torchvision:", fb.backend_name)
                outs_fb = fb(torch.randn(1, 3, 64, 64))
                self.assertEqual(len(outs_fb), 4)

                with self.assertRaises(RuntimeError):
                    ProjectedDiscriminator(
                        encoder_name="owkin/phikon-v2",
                        head_ch=16,
                        input_size=64,
                        allow_fallback=False,
                    )

    def test_build_discriminator_modes_and_e2e_finetune_loop(self) -> None:
        torch.manual_seed(6)
        # Verify factory modes & Anti-Goodhart default on 'both' / 'projected_kaiko'
        d_patch = build_discriminator("patch", ndf=8, d_scales=2)
        self.assertIsInstance(d_patch, MultiScalePatchDiscriminator)

        mock_enc_a = TinyConvPyramidEncoder(base_ch=8, num_stages=4)
        d_kaiko = build_discriminator(
            "projected_kaiko", proj_encoder=mock_enc_a, proj_head_ch=16, proj_input_size=32
        )
        self.assertIsInstance(d_kaiko, ProjectedDiscriminator)
        self.assertEqual(d_kaiko.encoder_name, "kaiko_vitb8")

        mock_enc_b = TinyConvPyramidEncoder(base_ch=8, num_stages=4)
        d_phikon = build_discriminator(
            "projected_phikon", proj_encoder=mock_enc_b, proj_head_ch=16, proj_input_size=32
        )
        self.assertIsInstance(d_phikon, ProjectedDiscriminator)
        self.assertEqual(d_phikon.encoder_name, "owkin/phikon-v2")

        mock_enc_c = TinyConvPyramidEncoder(base_ch=8, num_stages=4)
        d_both = build_discriminator(
            "both",
            ndf=8,
            d_scales=2,
            proj_encoder=mock_enc_c,
            proj_head_ch=16,
            proj_input_size=32,
            proj_unfreeze_last_n=1,
            proj_unfreeze_after=2,
        )
        self.assertIsInstance(d_both, CombinedDiscriminator)
        self.assertEqual(d_both.proj_disc.encoder_name, "kaiko_vitb8")
        self.assertEqual(d_both.num_scales, 6)  # 2 patch + 4 proj

        with self.assertRaises(ValueError):
            build_discriminator("invalid_d_type")

        # 4-step CPU E2E mini CUT fine-tuning loop: partial init + FreezeSchedule + CombinedDiscriminator
        pretrained = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        gen = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        rep = load_partial_init(gen, {"G_ema": pretrained.state_dict()})
        self.assertEqual(rep.num_loaded, rep.num_total_target)

        fm = PatchSampleMLP(feature_channels(gen), nc=16)
        nce = PatchNCELoss(0.07)
        lecam = LeCamEMA(0.99)
        base_lr = 2e-4
        opt_g = torch.optim.Adam(build_generator_param_groups(gen, base_lr), lr=base_lr)
        opt_d = torch.optim.Adam(build_discriminator_param_groups(d_both, base_lr), lr=base_lr)
        opt_f = torch.optim.Adam(fm.parameters(), lr=base_lr)

        sched = FreezeSchedule(
            "enc:0-2=frozen,2+=lr0.1;res:0+=lr1.0;dec:0+=lr1.0",
            gen=gen,
            disc=d_both,
        )
        enc_mods = partition_generator_groups(gen)["enc"]
        enc_init = [p.detach().clone() for m in enc_mods for p in m.parameters()]
        d_blocks = d_both.proj_disc.encoder.get_blocks()
        d_blk0_init = [p.detach().clone() for p in d_blocks[0].parameters()]
        d_blk_last_init = [p.detach().clone() for p in d_blocks[-1].parameters()]

        for it in range(4):
            real_a = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
            real_b = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)

            gen.train()
            d_both.train()
            d_both.requires_grad_(True)
            sched.apply(it=it, base_lr=base_lr, opt_g=opt_g, opt_d=opt_d)

            fake_b, fk_raw = gen.forward_with_feats(real_a, gen.nce_layers)
            fk = [f.detach() for f in fk_raw]

            # D step
            d_out = d_both(torch.cat([real_b, fake_b.detach()], 0))
            self.assertEqual(len(d_out), 6)
            d_real = [o[:2] for o in d_out]
            d_fake = [o[2:] for o in d_out]
            loss_d = lsgan_d_loss(d_real, d_fake) + 0.1 * lecam(d_real, d_fake)
            self.assertTrue(torch.isfinite(loss_d))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # G + F step
            d_both.eval()
            d_both.requires_grad_(False)
            loss_gan = lsgan_g_loss(d_both(fake_b))
            fq = gen.encode(fake_b, gen.nce_layers)
            with torch.no_grad():
                sk, ids = fm(fk, num_patches=16)
            sq, _ = fm(fq, num_patches=16, patch_ids=ids)
            loss_nce = multilayer_nce(nce, sq, sk, batch=2)
            loss_g = loss_gan + 0.5 * loss_nce
            self.assertTrue(torch.isfinite(loss_g))
            opt_g.zero_grad(set_to_none=True)
            opt_f.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            opt_f.step()

            if it == 1:
                # Through iter 1: G enc & all D encoder blocks stayed strictly frozen
                for p, p0 in zip([p for m in enc_mods for p in m.parameters()], enc_init):
                    self.assertTrue(torch.equal(p, p0))
                for p, p0 in zip(d_blocks[-1].parameters(), d_blk_last_init):
                    self.assertTrue(torch.equal(p, p0))

        # After iter 3: G enc unfroze & updated; last D encoder block unfroze & updated; block 0 stayed frozen
        self.assertTrue(
            any(not torch.equal(p, p0) for p, p0 in zip([p for m in enc_mods for p in m.parameters()], enc_init))
        )
        self.assertTrue(
            any(not torch.equal(p, p0) for p, p0 in zip(d_blocks[-1].parameters(), d_blk_last_init))
        )
        for p, p0 in zip(d_blocks[0].parameters(), d_blk0_init):
            self.assertTrue(torch.equal(p, p0))

    def test_pretrained_catalog_presets_and_schedule_driven_d_enc(self) -> None:
        torch.manual_seed(7)
        # 1) Exact HF casing for CTransPath (verified HTTP 200 in PRETRAINED_CATALOG.md)
        ct_spec = resolve_backbone_spec("ctranspath")
        self.assertIsNotNone(ct_spec)
        self.assertEqual(ct_spec.model_id, "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath")

        # 2) Top-3 catalog FreezeSchedule presets
        s_ft = FreezeSchedule("cut_10x_ft_4x")
        self.assertTrue(s_ft.state_at("enc", 4999).frozen)
        self.assertAlmostEqual(s_ft.state_at("enc", 5000).lr_mult, 0.2)
        self.assertAlmostEqual(s_ft.state_at("enc", 15000).lr_mult, 0.5)
        self.assertAlmostEqual(s_ft.state_at("res", 0).lr_mult, 0.25)
        self.assertAlmostEqual(s_ft.state_at("res", 2500).lr_mult, 1.0)

        s_ct = FreezeSchedule("proj_ctranspath_10x")
        self.assertTrue(s_ct.state_at("d_enc", 39999).frozen)
        self.assertAlmostEqual(s_ct.state_at("d_enc", 40000).lr_mult, 0.05)

        # 3) dsd_resnet & bt_rn50_stem partial init presets
        gen = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        orig_bn_rm = gen.model[2].running_mean.detach().clone()
        rep_stem = load_partial_init(
            gen,
            {
                "conv1.weight": torch.full_like(gen.model[1].weight, 0.19),
                "bn1.running_mean": torch.ones_like(gen.model[2].running_mean) * 9.0,
            },
            key_map="bt_rn50_stem",
        )
        self.assertEqual(rep_stem.loaded, ["model.1.weight"])
        self.assertTrue(torch.allclose(gen.model[1].weight, torch.full_like(gen.model[1].weight, 0.19)))
        self.assertTrue(torch.equal(gen.model[2].running_mean, orig_bn_rm))

        rep_dsd = load_partial_init(
            gen,
            {"model_body.0.conv_block.1.weight": torch.full_like(gen.model[12].body[1].weight, -0.22)},
            key_map="dsd_resnet",
        )
        self.assertEqual(rep_dsd.loaded, ["model.12.body.1.weight"])
        self.assertTrue(
            torch.allclose(gen.model[12].body[1].weight, torch.full_like(gen.model[12].body[1].weight, -0.22))
        )

        # 4) FreezeSchedule-driven d_enc unfreeze enables autograd even when proj_unfreeze_after is large
        enc = TinyConvPyramidEncoder(base_ch=8, num_stages=4)
        disc = ProjectedDiscriminator(
            encoder_name="ctranspath",
            encoder=enc,
            head_ch=16,
            input_size=32,
            unfreeze_last_n=1,
            unfreeze_after=999_999,
        )
        base_lr = 2e-4
        opt_d = torch.optim.Adam(build_discriminator_param_groups(disc, base_lr), lr=base_lr)
        sched = FreezeSchedule("d_head:0+=lr1.0;d_enc:0-2=frozen,2+=lr0.05", disc=disc)
        last_blk = disc.encoder.get_blocks()[-1]
        last_init = [p.detach().clone() for p in last_blk.parameters()]

        x = torch.randn(4, 3, 32, 32).clamp(-1.0, 1.0)
        disc.train()
        disc.requires_grad_(True)
        sched.apply(it=2, base_lr=base_lr, opt_d=opt_d)
        self.assertTrue(last_blk.training)
        lr_map = {pg["group_name"]: pg["lr"] for pg in opt_d.param_groups}
        self.assertAlmostEqual(lr_map["d_enc"], base_lr * 0.05)

        outs = disc(x)
        loss = lsgan_d_loss([o[:2] for o in outs], [o[2:] for o in outs])
        opt_d.zero_grad(set_to_none=True)
        loss.backward()
        opt_d.step()
        self.assertTrue(any(not torch.equal(p, p0) for p, p0 in zip(last_blk.parameters(), last_init)))


if __name__ == "__main__":
    unittest.main()

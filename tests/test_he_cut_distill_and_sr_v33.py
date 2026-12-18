"""Unit & E2E tests for GATE-CAL-02/04 sharpness upgrades in distill_realtime.py & sr_train_stage2_v3.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.vs_methods.he_cut.distill_realtime import (  # noqa: E402
    BeerLambertHematoxylinProminenceLoss,
    BeerLambertODGradHaarLoss,
    RealtimeDistillTrainer,
    SoftNuclearDominanceDiceLoss,
    build_argparser as build_distill_argparser,
    load_student,
    tissue_log_lapvar_loss,
    verify_fp16_stability,
)
from tools.vs_methods.he_cut.downstream_parity import (  # noqa: E402
    _tolerant_dice,
    extract_nuclear_morphometry,
)
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.sr_net import build_sr_generator  # noqa: E402
from tools.vs_methods.he_cut.sr_train_stage2_v3 import (  # noqa: E402
    SRStage2V3Trainer,
    build_argparser as build_sr_v3_argparser,
)


def _make_synthetic_he_half_glass_half_tissue(h: int = 80, w: int = 80) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build [-1, 1] synthetic H&E patch: left half open glass [0.72], right half sharp H&E nuclei+stroma."""
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    img = np.full((h, w, 3), 0.72, dtype=np.float32)
    tis = xx >= (w // 2)
    # Pink Eosin stroma + crisp purple Hematoxylin chromatin texture
    eosin = np.array([0.82, 0.50, 0.70], dtype=np.float32)
    img[tis] = eosin
    chrom = 0.5 + 0.5 * np.sin(xx * 1.15) * np.cos(yy * 1.15)
    nuc = tis & (chrom > 0.72)
    img[nuc] = np.array([0.24, 0.16, 0.46], dtype=np.float32)
    # Fine chromatin rim detail
    fine = tis & (((yy.astype(int) + xx.astype(int)) % 4) == 0) & (chrom > 0.45)
    img[fine] = np.clip(img[fine] * 0.72, 0.05, 0.95)

    m_tis = torch.from_numpy(tis.astype(np.float32)).view(1, 1, h, w)
    m_glass = 1.0 - m_tis
    t_m11 = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
    return t_m11, m_tis, m_glass


class TestDistillSharpnessAndSRv33(unittest.TestCase):
    """Tests for GATE-CAL-04 student sharpness polish & GATE-CAL-02 SR Stage-2 v3.3 fixes."""

    def test_beer_lambert_od_grad_haar_loss_zero_glass_grad_and_sharpness_sensitivity(self) -> None:
        crit = BeerLambertODGradHaarLoss(mag="10X")
        target_m11, m_tis, m_glass = _make_synthetic_he_half_glass_half_tissue(80, 80)

        # Identical target -> exact zero loss
        loss_id, logs_id = crit(target_m11, target_m11, m_tissue=m_tis, m_glass=m_glass)
        self.assertAlmostEqual(float(loss_id.item()), 0.0, places=6)
        self.assertAlmostEqual(logs_id["od_grad_scharr"], 0.0, places=6)

        # Blurred student prediction on tissue, clean glass
        t_np = ((target_m11[0].permute(1, 2, 0).numpy() + 1.0) * 0.5).astype(np.float32)
        blur_np = cv2.GaussianBlur(t_np, (7, 7), 1.8)
        # Keep open glass unblurred on left half
        blur_np[:, :36] = t_np[:, :36]
        pred_m11 = (torch.from_numpy(blur_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0).requires_grad_(True)

        loss_b, logs_b = crit(pred_m11, target_m11, m_tissue=m_tis, m_glass=m_glass)
        loss_b.backward()
        self.assertGreater(float(loss_b.item()), 0.05)
        self.assertGreater(logs_b["od_grad_scharr"], 0.03)
        self.assertGreater(logs_b["od_grad_haar"], 0.01)

        # EXACT 0.0 gradient on interior open brightfield glass (no glass speckle!)
        assert pred_m11.grad is not None
        glass_grad_max = float(pred_m11.grad[:, :, 6:74, 4:34].abs().max().item())
        tis_grad_mean = float(pred_m11.grad[:, :, 6:74, 46:74].abs().mean().item())
        tis_grad_max = float(pred_m11.grad[:, :, 6:74, 46:74].abs().max().item())
        self.assertEqual(glass_grad_max, 0.0)
        self.assertGreater(tis_grad_mean, 1e-5)
        self.assertGreater(tis_grad_max, 1e-4)

        # 100% open-glass patch & extreme pitch-black OD=3.5 fold stay 100% finite
        glass_only = torch.full((1, 3, 64, 64), 0.44, requires_grad=True)
        lg, _ = crit(glass_only, glass_only.detach(), m_tissue=torch.zeros(1, 1, 64, 64), m_glass=torch.ones(1, 1, 64, 64))
        lg.backward()
        self.assertEqual(float(lg.item()), 0.0)
        assert glass_only.grad is not None
        self.assertEqual(float(glass_only.grad.abs().max().item()), 0.0)

        dark_fold = torch.full_like(target_m11, -1.0, requires_grad=True)
        ld, _ = crit(dark_fold, target_m11, m_tissue=m_tis, m_glass=m_glass)
        ld.backward()
        self.assertTrue(bool(torch.isfinite(ld).item()))
        assert dark_fold.grad is not None
        self.assertTrue(bool(torch.isfinite(dark_fold.grad).all().item()))

    def test_tissue_log_lapvar_loss_shift_invariant_and_zero_glass_grad(self) -> None:
        target_m11, m_tis, _ = _make_synthetic_he_half_glass_half_tissue(80, 80)

        # Blurred student (simulating pure-L1 LapR ~ 0.31 over-smoothing)
        t_np = ((target_m11[0].permute(1, 2, 0).numpy() + 1.0) * 0.5).astype(np.float32)
        blur_np = cv2.GaussianBlur(t_np, (7, 7), 1.8)
        blur_np[:, :36] = t_np[:, :36]
        pred_blur = (torch.from_numpy(blur_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0).requires_grad_(True)

        l_blur, logs_blur = tissue_log_lapvar_loss(pred_blur, target_m11, m_tissue=m_tis, mag="10X")
        l_blur.backward()
        self.assertGreater(float(l_blur.item()), 0.75)
        self.assertLess(logs_blur["tissue_lap_ratio"], 0.45)

        # EXACT 0.0 gradient on interior open brightfield glass
        assert pred_blur.grad is not None
        self.assertEqual(float(pred_blur.grad[:, :, 6:74, 4:34].abs().max().item()), 0.0)
        self.assertGreater(float(pred_blur.grad[:, :, 6:74, 46:74].abs().mean().item()), 1e-4)

        # Shift-invariance check: 2-px shifted sharp tissue (simulating cross-capture elastic cover-glass warp)
        shifted = torch.roll(target_m11, shifts=(2, 2), dims=(-2, -1))
        m_tis_shift = m_tis.clone()
        m_tis_shift[:, :, :, :44] = 0.0  # evaluate strictly inside tissue interior away from rolled seam
        l_shift, logs_shift = tissue_log_lapvar_loss(shifted, target_m11, m_tissue=m_tis_shift, mag="10X")
        self.assertLess(float(l_shift.item()), 0.08)
        self.assertGreater(logs_shift["tissue_lap_ratio"], 0.92)
        self.assertLess(logs_shift["tissue_lap_ratio"], 1.08)

        # Glass-only batch stays finite with 0.0 loss and 0.0 grad
        g_only = torch.full((1, 3, 64, 64), 0.44, requires_grad=True)
        lg, g_logs = tissue_log_lapvar_loss(g_only, g_only.detach(), m_tissue=torch.zeros(1, 1, 64, 64))
        lg.backward()
        self.assertEqual(float(lg.item()), 0.0)
        self.assertEqual(g_logs["tissue_lap_ratio"], 1.0)

    def test_distill_realtime_resume_student_sharpness_losses_and_fp16_safe(self) -> None:
        torch.manual_seed(303)
        with tempfile.TemporaryDirectory(prefix="test_distill_v3_sharp_") as tmp:
            root = Path(tmp)
            bank_dir = root / "bank"
            bank_dir.mkdir(parents=True)
            rng = np.random.default_rng(303)
            # Textured THÔ tiles with both bright glass & high-contrast tissue
            yy, xx = np.meshgrid(np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32), indexing="ij")
            tiles = []
            for k in range(4):
                arr = np.full((64, 64, 3), 184.0, dtype=np.float32)
                tis = xx >= 26
                tex = 115.0 + 38.0 * np.sin((xx + k * 3) * 0.9) * np.cos((yy + k * 2) * 0.9)
                arr[tis] = np.clip(tex[tis, None] + rng.normal(0.0, 4.0, (int(tis.sum()), 3)), 30.0, 210.0)
                tiles.append(arr.astype(np.uint8))
            bank_arr = np.stack(tiles, axis=0)
            np.save(bank_dir / "train_tho.npy", bank_arr)
            np.save(bank_dir / "val_tho.npy", bank_arr[:2])

            teacher = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
            # Bias final RGB head slightly toward pink-magenta H&E contrast so tissue mask & sharpness losses fire live
            with torch.no_grad():
                for m in reversed(list(teacher.modules())):
                    if isinstance(m, torch.nn.Conv2d) and m.out_channels == 3 and m.bias is not None:
                        m.bias.copy_(torch.tensor([0.35, -0.35, 0.30]))
                        m.weight.mul_(3.5)
                        break
            teacher_ckpt = root / "teacher_10x.pth"
            torch.save(
                {"it": 5000, "G_ema": teacher.state_dict(), "args": {"ngf": 16, "n_blocks": 2, "antialias": 1}},
                teacher_ckpt,
            )

            # Stage 1: train base micro_webgpu (BoundedGLU) for 1 iter
            run1 = root / "run_base"
            ap = build_distill_argparser()
            a1 = ap.parse_args(
                [
                    "--arch", "micro_webgpu",
                    "--mag", "10X",
                    "--teacher-ckpt", str(teacher_ckpt),
                    "--bank-dir", str(bank_dir),
                    "--run-dir", str(run1),
                    "--iters", "1",
                    "--batch", "2",
                    "--crop", "64",
                    "--lr", "4e-4",
                    "--dust-lock", "0",
                    "--w-od-grad", "0.0",
                    "--w-log-lapvar", "0.0",
                    "--amp", "0",
                    "--workers", "0",
                    "--log-every", "1",
                    "--eval-every", "1",
                    "--ckpt-every", "1",
                    "--onnx-h", "64",
                    "--onnx-w", "64",
                ]
            )
            tr1 = RealtimeDistillTrainer(a1)
            tr1.fit()
            base_ckpt = run1 / "student_best.pth"
            fused_ckpt = run1 / "micro_webgpu_10x_fused.pth"
            self.assertTrue(base_ckpt.is_file())
            self.assertTrue(fused_ckpt.is_file())

            # Guardrail 1: reject fused checkpoint for --resume-student
            a_bad_fused = ap.parse_args(
                [
                    "--arch", "micro_webgpu", "--mag", "10X", "--teacher-ckpt", str(teacher_ckpt),
                    "--resume-student", str(fused_ckpt), "--bank-dir", str(bank_dir),
                    "--run-dir", str(root / "bad_fused"), "--iters", "1", "--amp", "0",
                ]
            )
            with self.assertRaises(ValueError):
                RealtimeDistillTrainer(a_bad_fused)

            # Guardrail 2: reject arch mismatch for --resume-student
            a_bad_arch = ap.parse_args(
                [
                    "--arch", "repatto_he", "--mag", "10X", "--teacher-ckpt", str(teacher_ckpt),
                    "--resume-student", str(base_ckpt), "--bank-dir", str(bank_dir),
                    "--run-dir", str(root / "bad_arch"), "--iters", "1", "--amp", "0",
                ]
            )
            with self.assertRaises(RuntimeError):
                RealtimeDistillTrainer(a_bad_arch)

            # Guardrail 3: reject gate_mode mismatch for --resume-student
            a_bad_gate = ap.parse_args(
                [
                    "--arch", "micro_webgpu", "--gate-mode", "simple", "--mag", "10X",
                    "--teacher-ckpt", str(teacher_ckpt), "--resume-student", str(base_ckpt),
                    "--bank-dir", str(bank_dir), "--run-dir", str(root / "bad_gate"),
                    "--iters", "1", "--amp", "0",
                ]
            )
            with self.assertRaises(RuntimeError):
                RealtimeDistillTrainer(a_bad_gate)

            # Stage 2: warm-start sharpness polish with --resume-student + --w-od-grad + --w-log-lapvar
            run2 = root / "run_v3_sharp"
            a2 = ap.parse_args(
                [
                    "--arch", "micro_webgpu",
                    "--mag", "10X",
                    "--teacher-ckpt", str(teacher_ckpt),
                    "--resume-student", str(base_ckpt),
                    "--bank-dir", str(bank_dir),
                    "--run-dir", str(run2),
                    "--iters", "2",
                    "--batch", "2",
                    "--crop", "64",
                    "--lr", "2e-4",
                    "--dust-lock", "0",
                    "--w-od-grad", "0.50",
                    "--w-log-lapvar", "0.25",
                    "--amp", "0",
                    "--workers", "0",
                    "--log-every", "1",
                    "--eval-every", "2",
                    "--ckpt-every", "2",
                    "--onnx-h", "64",
                    "--onnx-w", "64",
                ]
            )
            tr2 = RealtimeDistillTrainer(a2)
            self.assertTrue(tr2._warm_started)
            self.assertEqual(tr2.it, 0)
            # Student weights start bit-identical to Stage-1 EMA checkpoint
            self.assertEqual(
                float((tr2.student.out_conv.weight.detach() - tr1.student_ema.out_conv.weight.detach()).abs().max().item()),
                0.0,
            )

            export_info = tr2.fit()
            self.assertEqual(tr2.it, 2)
            self.assertTrue(bool(export_info.get("fp16_safe", False)))
            log_row = json.loads((run2 / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("od_grad", log_row)
            self.assertIn("log_lapvar", log_row)
            self.assertIn("tissue_lap_ratio", log_row)
            self.assertGreater(log_row["od_grad"], 0.0)
            self.assertGreaterEqual(log_row["log_lapvar"], 0.0)
            eval_row = json.loads((run2 / "eval.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("val_tissue_lap_ratio", eval_row)
            self.assertEqual(eval_row["val_nonfinite_px"], 0)

            fp16_audit = verify_fp16_stability(tr2.student_ema)
            self.assertTrue(fp16_audit["fp16_safe"])
            self.assertEqual(fp16_audit["fp16_nonfinite_tensors"], 0)

            fused_loaded = load_student(run2 / "micro_webgpu_10x_fused.pth", device="cpu")
            self.assertTrue(fused_loaded.is_fused)
            self.assertEqual(fused_loaded.gate_mode, "glu")

    def test_sr_train_stage2_v33_hf_thresh_135_and_tissue_lapvar_loss_e2e(self) -> None:
        torch.manual_seed(404)
        ap = build_sr_v3_argparser()
        with tempfile.TemporaryDirectory(prefix="test_sr_v33_") as tmp:
            root = Path(tmp)
            sr_bank = root / "sr_bank"
            real_bank = root / "real_10x"
            sr_bank.mkdir(parents=True)
            real_bank.mkdir(parents=True)
            run_dir = root / "run_v33"

            # Verify GATE-CAL-02 default CLI thresholds
            parsed_def = ap.parse_args(["--bank-dir", str(sr_bank), "--run-dir", str(run_dir)])
            self.assertAlmostEqual(parsed_def.auto_damp_hf_thresh, 1.35, places=4)
            self.assertAlmostEqual(parsed_def.w_tissue_lapvar, 0.20, places=4)

            rng = np.random.default_rng(404)
            x4 = rng.integers(80, 190, size=(4, 32, 32, 3), dtype=np.uint8)
            y10_t, mt_t, mg_t = _make_synthetic_he_half_glass_half_tissue(80, 80)
            y10_u8 = np.clip(((y10_t[0].permute(1, 2, 0).numpy() + 1.0) * 127.5), 0.0, 255.0).astype(np.uint8)
            y10 = np.stack([y10_u8] * 4, axis=0)
            mt_u8 = np.stack([(mt_t[0, 0].numpy() * 255.0).astype(np.uint8)] * 4, axis=0)
            mg_u8 = np.stack([(mg_t[0, 0].numpy() * 255.0).astype(np.uint8)] * 4, axis=0)
            for sp in ("train", "val"):
                np.save(sr_bank / f"{sp}_sr_x4x.npy", x4)
                np.save(sr_bank / f"{sp}_sr_y10x_he.npy", y10)
                np.save(sr_bank / f"{sp}_sr_m_tissue.npy", mt_u8)
                np.save(sr_bank / f"{sp}_sr_m_glass.npy", mg_u8)
            np.save(real_bank / "train_he.npy", y10)

            stage1_net = build_sr_generator("convnext_liif_25x", ngf=16, n_blocks=2, scale=2.5, use_base_head=True).eval()
            stage1_net.attach_frozen_4x_base(ResnetGenerator(ngf=8, n_blocks=2, antialias=True))
            stage1_ckpt = root / "stage1_v21.pth"
            torch.save({"it": 4000, "G_ema": stage1_net.state_dict()}, stage1_ckpt)

            args = ap.parse_args(
                [
                    "--sr-arch", "convnext_liif_25x",
                    "--init-sr-ckpt", str(stage1_ckpt),
                    "--bank-dir", str(sr_bank),
                    "--real-10x-bank-dir", str(real_bank),
                    "--run-dir", str(run_dir),
                    "--iters", "3",
                    "--batch", "2",
                    "--workers", "0",
                    "--ngf", "16",
                    "--n-blocks", "2",
                    "--ndf", "16",
                    "--d-type", "both",
                    "--proj-backbone", "tiny",
                    "--proj-head-ch", "16",
                    "--proj-input-size", "48",
                    "--proj-dual-scale", "1",
                    "--proj-shift-jitter", "3",
                    "--d-wavelet", "1",
                    "--d-burnin-iters", "1",
                    "--freeze-trunk-iters", "2",
                    "--adv-ramp-start", "1",
                    "--adv-ramp-end", "2",
                    "--r3-reg-every", "1",
                    "--lambda-dists", "0.0",
                    "--lambda-swd", "0.40",
                    "--swd-proj", "32",
                    "--swd-quantiles", "32",
                    "--w-tissue-lapvar", "0.25",
                    "--focus-gate-drop-pct", "0.0",
                    "--log-every", "1",
                    "--panel-every", "3",
                    "--eval-every", "3",
                    "--save-every", "3",
                    "--amp", "0",
                ]
            )
            tr = SRStage2V3Trainer(args)
            self.assertAlmostEqual(tr.auto_damp_hf_thresh, 1.35, places=4)
            self.assertAlmostEqual(tr.eff_w_tissue_lapvar, 0.25, places=4)

            tr.fit()
            self.assertEqual(tr.it, 3)

            log_rows = [json.loads(ln) for ln in (run_dir / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()]
            self.assertIn("tis_lapvar", log_rows[-1])
            self.assertIn("tissue_lap_ratio", log_rows[-1])
            self.assertGreater(log_rows[-1]["tis_lapvar"], 0.0)

            eval_row = json.loads((run_dir / "eval.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("val_tissue_lap_ratio", eval_row)
            self.assertGreaterEqual(eval_row["val_tissue_lap_ratio"], 0.0)
            self.assertEqual(eval_row["auto_damped"], False)

            # Verify Auto-Damp damps w_tissue_lapvar and persists cleanly across save/try_resume
            prev_tlap = tr.eff_w_tissue_lapvar
            tr.trigger_auto_damp("hf_checkerboard_breach")
            self.assertLess(tr.eff_w_tissue_lapvar, prev_tlap)
            tr.save()

            tr2 = SRStage2V3Trainer(args)
            self.assertTrue(tr2.try_resume())
            self.assertAlmostEqual(tr2.eff_w_tissue_lapvar, tr.eff_w_tissue_lapvar, places=5)

    def test_beer_lambert_hematoxylin_prominence_loss_paired_and_shift_tolerant_zero_glass_grad(self) -> None:
        target_m11, m_tis, m_glass = _make_synthetic_he_half_glass_half_tissue(96, 96)

        for paired_mode in (True, False):
            crit = BeerLambertHematoxylinProminenceLoss(mag="10X", paired_mode=paired_mode)

            # Identical target -> exact zero loss
            l_id, logs_id = crit(target_m11, target_m11, m_tissue=m_tis, m_glass=m_glass)
            self.assertAlmostEqual(float(l_id.item()), 0.0, places=5)
            self.assertAlmostEqual(logs_id["ch_prom_he"], 0.0, places=5)

            # Blurred + Hematoxylin-attenuated prediction (simulating student chromatin wash-out)
            t_np = ((target_m11[0].permute(1, 2, 0).numpy() + 1.0) * 0.5).astype(np.float32)
            blur_np = cv2.GaussianBlur(t_np, (7, 7), 1.8)
            # Blend tissue toward pale pink Eosin to reduce C_H peak & H/E ratio
            blur_np[:, 48:] = 0.65 * blur_np[:, 48:] + 0.35 * np.array([0.82, 0.50, 0.70], dtype=np.float32)
            blur_np[:, :44] = t_np[:, :44]
            pred_m11 = (torch.from_numpy(blur_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0).requires_grad_(True)

            loss_b, logs_b = crit(pred_m11, target_m11, m_tissue=m_tis, m_glass=m_glass)
            loss_b.backward()
            self.assertGreater(float(loss_b.item()), 0.05)
            self.assertGreater(logs_b["ch_prom_q92"], 0.02)
            self.assertGreater(logs_b["ch_prom_he"], 0.02)

            # EXACT 0.0 gradient on ALL open brightfield glass pixels (even within sigma=3.0 radius!)
            assert pred_m11.grad is not None
            glass_grad_max = float(pred_m11.grad[:, :, :, :46].abs().max().item())
            tis_grad_max = float(pred_m11.grad[:, :, 6:90, 52:90].abs().max().item())
            self.assertEqual(glass_grad_max, 0.0)
            self.assertGreater(tis_grad_max, 1e-4)

            # Glass-only & extreme pitch-black OD=3.5 fold remain 100% finite
            g_only = torch.full((1, 3, 64, 64), 0.44, requires_grad=True)
            lg, _ = crit(
                g_only, g_only.detach(), m_tissue=torch.zeros(1, 1, 64, 64), m_glass=torch.ones(1, 1, 64, 64)
            )
            lg.backward()
            self.assertEqual(float(lg.item()), 0.0)
            assert g_only.grad is not None
            self.assertEqual(float(g_only.grad.abs().max().item()), 0.0)

            dark_fold = torch.full_like(target_m11, -1.0, requires_grad=True)
            ld, _ = crit(dark_fold, target_m11, m_tissue=m_tis, m_glass=m_glass)
            ld.backward()
            self.assertTrue(bool(torch.isfinite(ld).item()))
            assert dark_fold.grad is not None
            self.assertTrue(bool(torch.isfinite(dark_fold.grad).all().item()))

        # Shift-tolerance check: 2-px shifted sharp H&E has low loss in paired_mode=False
        crit_st = BeerLambertHematoxylinProminenceLoss(mag="10X", paired_mode=False)
        shifted = torch.roll(target_m11, shifts=(2, 2), dims=(-2, -1))
        m_tis_shift = m_tis.clone()
        m_tis_shift[:, :, :, :52] = 0.0
        l_shift, _ = crit_st(shifted, target_m11, m_tissue=m_tis_shift, m_glass=m_glass)
        self.assertLess(float(l_shift.item()), 0.08)

        # Regression: BF16 autocast (e.g. sr_train_stage2_v3.py on L4/G4) must execute in pure FP32
        # (never downcasting Scharr conv2d to bfloat16 before torch.quantile)
        for paired_mode in (True, False):
            crit_bf16 = BeerLambertHematoxylinProminenceLoss(mag="10X", paired_mode=paired_mode)
            pred_fp = (target_m11.clone() * 0.85).requires_grad_(True)
            l_fp, logs_fp = crit_bf16(pred_fp, target_m11, m_tissue=m_tis, m_glass=m_glass)

            pred_bf = (target_m11.clone() * 0.85).requires_grad_(True)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                l_bf, logs_bf = crit_bf16(pred_bf, target_m11, m_tissue=m_tis, m_glass=m_glass)
            l_bf.backward()
            self.assertEqual(l_bf.dtype, torch.float32)
            self.assertAlmostEqual(float(l_bf.item()), float(l_fp.item()), places=5)
            self.assertAlmostEqual(logs_bf["ch_prom_rim"], logs_fp["ch_prom_rim"], places=5)
            self.assertTrue(bool(torch.isfinite(l_bf).item()))
            assert pred_bf.grad is not None
            self.assertTrue(bool(torch.isfinite(pred_bf.grad).all().item()))

    def test_distill_v4_chromatin_and_sr_v34_replace_frozen_4x_base_e2e(self) -> None:
        torch.manual_seed(505)
        with tempfile.TemporaryDirectory(prefix="test_w54_e2e_") as tmp:
            root = Path(tmp)
            # 1) Distill CLI default --w-ch-prom 0.45 & live logging
            ap_d = build_distill_argparser()
            d_bank = root / "d_bank"
            d_bank.mkdir(parents=True)
            y10_t, mt_t, mg_t = _make_synthetic_he_half_glass_half_tissue(80, 80)
            y10_u8 = np.clip(((y10_t[0].permute(1, 2, 0).numpy() + 1.0) * 127.5), 0.0, 255.0).astype(np.uint8)
            np.save(d_bank / "train_tho.npy", np.stack([y10_u8[:64, :64]] * 2, axis=0))
            np.save(d_bank / "val_tho.npy", np.stack([y10_u8[:64, :64]] * 2, axis=0))

            teacher = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
            with torch.no_grad():
                for m in reversed(list(teacher.modules())):
                    if isinstance(m, torch.nn.Conv2d) and m.out_channels == 3 and m.bias is not None:
                        m.bias.copy_(torch.tensor([0.35, -0.35, 0.30]))
                        m.weight.mul_(3.5)
                        break
            t_ckpt = root / "teacher_10x.pth"
            torch.save(
                {"it": 5000, "G_ema": teacher.state_dict(), "args": {"ngf": 16, "n_blocks": 2, "antialias": 1}},
                t_ckpt,
            )
            a_d = ap_d.parse_args(
                [
                    "--arch", "micro_webgpu", "--mag", "10X",
                    "--teacher-ckpt", str(t_ckpt), "--bank-dir", str(d_bank),
                    "--run-dir", str(root / "run_d_v4"), "--iters", "1", "--batch", "2",
                    "--crop", "64", "--dust-lock", "0", "--amp", "0", "--workers", "0",
                    "--log-every", "1", "--eval-every", "1", "--ckpt-every", "1",
                    "--onnx-h", "64", "--onnx-w", "64",
                ]
            )
            self.assertAlmostEqual(a_d.w_ch_prom, 0.45, places=4)
            tr_d = RealtimeDistillTrainer(a_d)
            tr_d.fit()
            d_log = json.loads((root / "run_d_v4" / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("ch_prom", d_log)
            self.assertIn("ch_prom_q92", d_log)
            self.assertGreaterEqual(d_log["ch_prom"], 0.0)

            # 2) SR Stage-2 --replace-frozen-4x-base bit-exact swap + ch_prom + base_reproj live E2E
            sr_bank = root / "sr_bank"
            real_bank = root / "real_10x"
            sr_bank.mkdir(parents=True)
            real_bank.mkdir(parents=True)
            rng = np.random.default_rng(505)
            x4 = rng.integers(80, 190, size=(4, 32, 32, 3), dtype=np.uint8)
            y10 = np.stack([y10_u8] * 4, axis=0)
            mt_u8 = np.stack([(mt_t[0, 0].numpy() * 255.0).astype(np.uint8)] * 4, axis=0)
            mg_u8 = np.stack([(mg_t[0, 0].numpy() * 255.0).astype(np.uint8)] * 4, axis=0)
            for sp in ("train", "val"):
                np.save(sr_bank / f"{sp}_sr_x4x.npy", x4)
                np.save(sr_bank / f"{sp}_sr_y10x_he.npy", y10)
                np.save(sr_bank / f"{sp}_sr_m_tissue.npy", mt_u8)
                np.save(sr_bank / f"{sp}_sr_m_glass.npy", mg_u8)
            np.save(real_bank / "train_he.npy", y10)

            old_base = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
            new_base = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
            with torch.no_grad():
                for p in new_base.parameters():
                    p.fill_(0.1234)
            sr_net = build_sr_generator("convnext_liif_25x", ngf=16, n_blocks=2, scale=2.5, use_base_head=True).eval()
            sr_net.attach_frozen_4x_base(old_base)
            sr_ckpt = root / "sr_v33.pth"
            new_base_ckpt = root / "wiseft_4x_v54.pth"
            torch.save({"it": 2500, "G_ema": sr_net.state_dict()}, sr_ckpt)
            torch.save({"it": 2500, "G_ema": new_base.state_dict()}, new_base_ckpt)

            ap_sr = build_sr_v3_argparser()
            a_sr = ap_sr.parse_args(
                [
                    "--sr-arch", "convnext_liif_25x",
                    "--init-sr-ckpt", str(sr_ckpt),
                    "--replace-frozen-4x-base", str(new_base_ckpt),
                    "--bank-dir", str(sr_bank),
                    "--real-10x-bank-dir", str(real_bank),
                    "--run-dir", str(root / "run_sr_v34"),
                    "--iters", "2", "--batch", "2", "--workers", "0",
                    "--ngf", "16", "--n-blocks", "2", "--ndf", "16",
                    "--d-type", "both", "--proj-backbone", "tiny", "--proj-head-ch", "16",
                    "--proj-input-size", "48", "--proj-dual-scale", "1", "--proj-shift-jitter", "3",
                    "--d-wavelet", "1", "--d-burnin-iters", "0", "--freeze-trunk-iters", "1",
                    "--adv-ramp-start", "0", "--adv-ramp-end", "1", "--r3-reg-every", "1",
                    "--lambda-dists", "0.0", "--lambda-swd", "0.20", "--swd-proj", "16", "--swd-quantiles", "16",
                    "--focus-gate-drop-pct", "0.0", "--log-every", "1", "--panel-every", "2",
                    "--eval-every", "2", "--save-every", "2", "--amp", "0",
                ]
            )
            self.assertAlmostEqual(a_sr.w_ch_prom, 0.35, places=4)
            self.assertAlmostEqual(a_sr.lambda_base_reproj, 1.50, places=4)

            tr_sr = SRStage2V3Trainer(a_sr)
            # Bit-exact verification that BOTH G & G_ema now hold new_base (NOT old_base) and remain frozen!
            self.assertIsNotNone(tr_sr.G.frozen_4x_base)
            self.assertIsNotNone(tr_sr.G_ema.frozen_4x_base)
            for p_g, p_ema, p_ref in zip(
                tr_sr.G.frozen_4x_base.parameters(),
                tr_sr.G_ema.frozen_4x_base.parameters(),
                new_base.parameters(),
            ):
                self.assertFalse(p_g.requires_grad)
                self.assertFalse(p_ema.requires_grad)
                self.assertEqual(float((p_g.detach() - p_ref.detach()).abs().max().item()), 0.0)
                self.assertEqual(float((p_ema.detach() - p_ref.detach()).abs().max().item()), 0.0)

            tr_sr.fit()
            sr_log = json.loads((root / "run_sr_v34" / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("ch_prom", sr_log)
            self.assertIn("base_reproj", sr_log)
            self.assertGreater(sr_log["ch_prom"], 0.0)
            self.assertGreaterEqual(sr_log["base_reproj"], 0.0)
            sr_eval = json.loads((root / "run_sr_v34" / "eval.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("val_base_reproj_l1", sr_eval)
            # Frozen 4X base must remain bit-unchanged after training steps!
            for p_g, p_ref in zip(tr_sr.G.frozen_4x_base.parameters(), new_base.parameters()):
                self.assertEqual(float((p_g.detach() - p_ref.detach()).abs().max().item()), 0.0)

    def test_soft_nuclear_dominance_dice_loss_bf16_zero_glass_grad_and_e2e_distill(self) -> None:
        torch.manual_seed(606)
        crit = SoftNuclearDominanceDiceLoss(mag="10X")
        target_m11, m_tis, m_glass = _make_synthetic_he_half_glass_half_tissue(96, 96)

        # 1) Identical target -> exact zero loss & unit soft Dice
        l_id, logs_id = crit(target_m11, target_m11, m_tissue=m_tis, m_glass=m_glass)
        self.assertAlmostEqual(float(l_id.item()), 0.0, places=5)
        self.assertAlmostEqual(logs_id["nuc_dice_soft"], 1.0, places=5)
        self.assertAlmostEqual(logs_id["nuc_hdom_l1"], 0.0, places=5)

        # 2) Washed-out student (pink-diluted blurred nuclei) -> strong loss, exact 0.0 glass grad
        t_np = ((target_m11[0].permute(1, 2, 0).numpy() + 1.0) * 0.5).astype(np.float32)
        wash_np = cv2.GaussianBlur(t_np, (5, 5), 1.4)
        wash_np[:, 48:] = 0.55 * wash_np[:, 48:] + 0.45 * np.array([0.82, 0.50, 0.70], dtype=np.float32)
        wash_np[:, :46] = t_np[:, :46]
        pred_m11 = (torch.from_numpy(wash_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0).requires_grad_(True)

        l_w, logs_w = crit(pred_m11, target_m11, m_tissue=m_tis, m_glass=m_glass)
        l_w.backward()
        self.assertGreater(float(l_w.item()), 0.10)
        self.assertLess(logs_w["nuc_dice_soft"], 0.85)
        self.assertGreater(logs_w["nuc_hdom_l1"], 0.02)
        assert pred_m11.grad is not None
        self.assertEqual(float(pred_m11.grad[:, :, :, :46].abs().max().item()), 0.0)
        # Per-pixel grad exceeds pixelwise L1 scale (3.6e-5 on 96x96x3) strictly inside tissue
        self.assertGreater(float(pred_m11.grad[:, :, 6:90, 52:90].abs().max().item()), 5e-5)

        # 3) +/-1 px shift tolerance keeps soft tolerant Dice high
        shifted = torch.roll(target_m11, shifts=(1, 0), dims=(-2, -1))
        m_tis_shift = m_tis.clone()
        m_tis_shift[:, :, :, :52] = 0.0
        _, logs_shift = crit(shifted, target_m11, m_tissue=m_tis_shift, m_glass=m_glass)
        self.assertGreater(logs_shift["nuc_dice_soft"], 0.90)

        # 4) Glass-only & extreme dark OD=3.5 fold stay finite with 0 glass grad
        g_only = torch.full((1, 3, 64, 64), 0.44, requires_grad=True)
        lg, _ = crit(g_only, g_only.detach(), m_tissue=torch.zeros(1, 1, 64, 64), m_glass=torch.ones(1, 1, 64, 64))
        lg.backward()
        self.assertEqual(float(lg.item()), 0.0)
        assert g_only.grad is not None
        self.assertEqual(float(g_only.grad.abs().max().item()), 0.0)

        dark_fold = torch.full_like(target_m11, -1.0, requires_grad=True)
        ld, _ = crit(dark_fold, target_m11, m_tissue=m_tis, m_glass=m_glass)
        ld.backward()
        self.assertTrue(bool(torch.isfinite(ld).item()))
        assert dark_fold.grad is not None
        self.assertTrue(bool(torch.isfinite(dark_fold.grad).all().item()))

        # 5) BF16 autocast safety (never triggers torch.quantile BF16 RuntimeError)
        pred_fp = pred_m11.detach().clone().requires_grad_(True)
        l_fp, logs_fp = crit(pred_fp, target_m11, m_tissue=m_tis, m_glass=m_glass)
        pred_bf = pred_m11.detach().clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            l_bf, logs_bf = crit(pred_bf, target_m11, m_tissue=m_tis, m_glass=m_glass)
        l_bf.backward()
        self.assertEqual(l_bf.dtype, torch.float32)
        self.assertAlmostEqual(float(l_bf.item()), float(l_fp.item()), places=5)
        self.assertAlmostEqual(logs_bf["nuc_dice_soft"], logs_fp["nuc_dice_soft"], places=5)
        assert pred_bf.grad is not None
        self.assertTrue(bool(torch.isfinite(pred_bf.grad).all().item()))

        # 6) Causal proof on real downstream_parity.py metrics (lifts paired_nuclear_dice_tol2 & h_dominant_frac)
        def _to_u8(t_bchw: torch.Tensor) -> np.ndarray:
            return np.clip((t_bchw[0].detach().permute(1, 2, 0).numpy() + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)

        # Build realistic 10X H&E patch with discrete r=4 px epithelial nuclei (area ~50 px inside [12, 260])
        real_np = np.full((96, 96, 3), 0.72, dtype=np.float32)
        real_np[:, 32:] = np.array([0.82, 0.50, 0.70], dtype=np.float32)
        for cy in (16, 34, 52, 70, 82):
            for cx in (46, 64, 82):
                cv2.circle(real_np, (cx, cy), 4, (0.24, 0.16, 0.48), -1)
        real_t = torch.from_numpy(real_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
        mt_real = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
        mt_real[:, :, :, 32:] = 1.0
        mg_real = 1.0 - mt_real

        # Heavily pink-washed student misses most nuclei on extract_nuclear_morphometry
        washed_np = cv2.GaussianBlur(real_np, (7, 7), 1.8)
        washed_np[:, 32:] = 0.30 * washed_np[:, 32:] + 0.70 * np.array([0.82, 0.50, 0.70], dtype=np.float32)
        washed_np[:, :30] = real_np[:, :30]
        washed_t = torch.from_numpy(washed_np.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0

        tea_nm = extract_nuclear_morphometry(_to_u8(real_t), mag="10X", return_mask=True)
        pre_nm = extract_nuclear_morphometry(_to_u8(washed_t), mag="10X", return_mask=True)
        self.assertGreaterEqual(tea_nm["nuclear_count"], 8)
        dice_before = _tolerant_dice(pre_nm["nuclear_mask"], tea_nm["nuclear_mask"], tol_px=2)
        self.assertLess(dice_before, 0.50)

        opt_var = washed_t.clone().requires_grad_(True)
        opt = torch.optim.Adam([opt_var], lr=0.06)
        for _ in range(25):
            opt.zero_grad()
            l_opt, _ = crit(opt_var, real_t, m_tissue=mt_real, m_glass=mg_real)
            l_opt.backward()
            opt.step()
            with torch.no_grad():
                opt_var.clamp_(-1.0, 1.0)

        post_nm = extract_nuclear_morphometry(_to_u8(opt_var), mag="10X", return_mask=True)
        dice_after = _tolerant_dice(post_nm["nuclear_mask"], tea_nm["nuclear_mask"], tol_px=2)
        self.assertGreater(dice_after, dice_before + 0.25)
        self.assertGreater(post_nm["h_dominant_frac"], pre_nm["h_dominant_frac"] + 0.03)

        # 7) CLI default (--w-nuc-dice 0.0) & E2E trainer run with --w-nuc-dice 0.45 (0 extra inference params)
        with tempfile.TemporaryDirectory(prefix="test_w56_nuc_dice_") as tmp:
            root = Path(tmp)
            bank = root / "bank"
            bank.mkdir(parents=True)
            t_u8 = _to_u8(target_m11)[:64, :64]
            np.save(bank / "train_tho.npy", np.stack([t_u8] * 2, axis=0))
            np.save(bank / "val_tho.npy", np.stack([t_u8] * 2, axis=0))

            teacher = ResnetGenerator(ngf=16, n_blocks=2, antialias=True).eval()
            with torch.no_grad():
                for m in reversed(list(teacher.modules())):
                    if isinstance(m, torch.nn.Conv2d) and m.out_channels == 3 and m.bias is not None:
                        m.bias.copy_(torch.tensor([0.35, -0.35, 0.30]))
                        m.weight.mul_(3.5)
                        break
            t_ckpt = root / "teacher_10x.pth"
            torch.save(
                {"it": 5000, "G_ema": teacher.state_dict(), "args": {"ngf": 16, "n_blocks": 2, "antialias": 1}},
                t_ckpt,
            )

            ap = build_distill_argparser()
            a_def = ap.parse_args(
                [
                    "--arch", "micro_webgpu", "--mag", "10X",
                    "--teacher-ckpt", str(t_ckpt), "--bank-dir", str(bank),
                    "--run-dir", str(root / "run_def"), "--iters", "1", "--batch", "2",
                    "--crop", "64", "--dust-lock", "0", "--amp", "0", "--workers", "0",
                    "--log-every", "1", "--eval-every", "1", "--ckpt-every", "1",
                    "--onnx-h", "64", "--onnx-w", "64",
                ]
            )
            self.assertEqual(a_def.w_nuc_dice, 0.0)

            a_on = ap.parse_args(
                [
                    "--arch", "micro_webgpu", "--mag", "10X",
                    "--teacher-ckpt", str(t_ckpt), "--bank-dir", str(bank),
                    "--run-dir", str(root / "run_on"), "--iters", "1", "--batch", "2",
                    "--crop", "64", "--dust-lock", "0", "--w-nuc-dice", "0.45",
                    "--amp", "0", "--workers", "0", "--log-every", "1", "--eval-every", "1",
                    "--ckpt-every", "1", "--onnx-h", "64", "--onnx-w", "64",
                ]
            )
            exp_def = RealtimeDistillTrainer(a_def).fit()
            exp_on = RealtimeDistillTrainer(a_on).fit()
            self.assertEqual(exp_def["params"], exp_on["params"])
            log_on = json.loads((root / "run_on" / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            eval_on = json.loads((root / "run_on" / "eval.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
            self.assertIn("nuc_dice", log_on)
            self.assertIn("nuc_dice_soft", log_on)
            self.assertIn("nuc_hdom_l1", log_on)
            self.assertIn("val_nuc_dice_soft", eval_on)
            self.assertGreaterEqual(log_on["nuc_dice"], 0.0)


if __name__ == "__main__":
    unittest.main()

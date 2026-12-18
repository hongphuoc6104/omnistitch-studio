"""Unit and E2E tests for Slot B `data_eval.py` (`@sb-data-eval`, `#194` & `#204`).

Covers:
1. Hard `ValueError` veto on `split == 'test'` (`guard_no_test_split`, `SlotBTrainDataConfig`,
   `evaluate_slot_b_on_val`) and strict `4X` vs `10X` separation.
2. 1:1 native sensor clarity QC (`Var(Laplacian_255) >= 25.0`) measured BEFORE `0.7000x`
   (`2688x1512 -> 3840x2160` `1/0.7x` `cv2.INTER_CUBIC`) physical pixel-pitch normalization.
3. `unpaired` + `misaligned_paired` ($3 \times 3$ `cv2.warpPerspective` + detached `g_pair`)
   train loaders and `synth_pair_fn` (`physics_simulator.py`) + `Dual-Source Spatial CutMix`.
4. All 7 `CTU_P-EVAL v1.0` clinical veto gates (`G1–G7`, including magnification-calibrated
   `G2` `10X <= 3.5 / 5.0` & `4X <= 7.8 / 10.0` per `#204`, CTUMP 4X/10X stain vectors,
   `BIGR` & 50%-shifted `OCE`, 10X Hematoxylin nuclear `D_nuc, A_nuc, C_nuc`, and `AQuA-CTU`
   cycle drift) + lexicographic `J_rank`.
5. End-to-end `evaluate_slot_b_on_val` via `tools.vs_bench.infer(..., blend_space='od')`
   and 1:1 native-pixel PNG panel export (`THÔ | Virtual H&E | Ref H&E`).

All scratch files reside strictly under `docs_nckh/research/trainer/slot_b/.scratch_test_eval`
(`0` bytes in `/tmp` or `~/`, `0` network downloads) and are removed in `tearDown`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import unittest

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from tools.vs_bench.data import WORKSPACE_ROOT, anonymize_patient_id
from tools.vs_methods.slot_b import data_eval


SCRATCH_ROOT = (
    WORKSPACE_ROOT / "docs_nckh" / "research" / "trainer" / "slot_b" / ".scratch_test_eval"
)


def _synthesize_ctump_he_and_tho_pair(
    h: int = 96,
    w: int = 96,
    mag: str = "10X",
    shift_xy: tuple[int, int] = (4, -3),
    blurry_he: bool = False,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic Beer-Lambert CTUMP H&E (nuclei + eosin stroma + open lumen + glass) & dry THÔ."""
    rng = np.random.default_rng(seed)
    vh, ve = data_eval.get_ctump_stain_vectors(mag)
    i0 = np.asarray(data_eval.CTUMP_SLIDE_I0_RGB, dtype=np.float32).reshape(1, 1, 3)

    c_h = np.zeros((h, w), dtype=np.float32)
    c_e = np.zeros((h, w), dtype=np.float32)

    # Central tissue island leaving clean outer glass border
    margin = max(8, min(h, w) // 8)
    c_e[margin : h - margin, margin : w - margin] = 0.42 + 0.08 * rng.random(
        (h - 2 * margin, w - 2 * margin), dtype=np.float32
    )

    # Open white gland lumen in center
    cy, cx = h // 2, w // 2
    lum_r = max(5, min(h, w) // 10)
    cv2.circle(c_e, (cx, cy), lum_r, 0.0, -1)

    # Crisp circular Hematoxylin nuclei arranged around stroma/gland
    nuc_r = 4
    step_xy = 13
    for ny in range(margin + 6, h - margin - 6, step_xy):
        for nx in range(margin + 6, w - margin - 6, step_xy):
            if (ny - cy) ** 2 + (nx - cx) ** 2 <= (lum_r + 3) ** 2:
                continue
            nuc_layer = np.zeros((h, w), dtype=np.float32)
            cv2.circle(nuc_layer, (nx, ny), nuc_r, 0.82, -1)
            c_h = np.maximum(c_h, nuc_layer)
            c_e = np.where(nuc_layer > 0.1, 0.14, c_e)

    od_he = c_h[..., None] * vh.reshape(1, 1, 3) + c_e[..., None] * ve.reshape(1, 1, 3)
    he_01 = np.clip(i0 * np.power(10.0, -od_he), 0.0, 1.0).astype(np.float32)
    if blurry_he:
        he_01 = cv2.GaussianBlur(he_01, (21, 21), sigmaX=7.5)

    # Dry unstained THÔ frame (shifted slightly for serial misaligned_paired)
    rho_dry = 0.50 * c_h + 0.55 * c_e
    grit = (rng.standard_normal((h, w)).astype(np.float32) * 0.03) * (rho_dry > 0.05)
    tho_lum = np.where(rho_dry > 0.02, np.clip(0.74 * np.power(10.0, -0.48 * rho_dry) + grit, 0.15, 0.92), 0.78)
    tho_01 = np.stack([tho_lum * 0.99, tho_lum * 1.01, tho_lum * 0.995], axis=-1).astype(np.float32)
    tho_01 = np.clip(tho_01, 0.0, 1.0)

    dx, dy = shift_xy
    if dx != 0 or dy != 0:
        H_shift = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]], dtype=np.float64)
        glass_fill = tuple(float(x) for x in i0.ravel())
        he_shifted = cv2.warpPerspective(
            he_01,
            H_shift,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=glass_fill,
        )
    else:
        he_shifted = he_01

    return tho_01, np.clip(he_shifted, 0.0, 1.0).astype(np.float32)


def _save_rgb_png(path: Path, rgb_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.rint(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, format="PNG")


class _MockBeerLambertGenerator(nn.Module):
    """Lightweight deterministic generator mapping unstained [-1,1] -> valid CTUMP 10X H&E [-1,1]."""

    def __init__(self, mag: str = "10X") -> None:
        super().__init__()
        vh, ve = data_eval.get_ctump_stain_vectors(mag)
        self.register_buffer("vh", torch.tensor(vh, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("ve", torch.tensor(ve, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("i0", torch.tensor(data_eval.CTUMP_SLIDE_I0_RGB, dtype=torch.float32).view(1, 3, 1, 1))
        self.gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x_m11: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        _ = deterministic
        x_01 = (x_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        lum = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]
        # Smooth out 1-2 px dry micro-grit so |edge_corr_with_input| stays low while preserving glands & nuclei
        lum_s = torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(lum, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1
        )
        tissue_drop = torch.clamp((0.75 - lum_s) / 0.45, 0.0, 1.5) * self.gain
        c_h = torch.clamp((tissue_drop - 0.52) * 1.55, 0.0, 1.2)
        c_e = torch.clamp(tissue_drop * 0.65 - 0.35 * c_h, 0.0, 1.1)
        od = c_h * self.vh + c_e * self.ve
        rgb_01 = (self.i0 * torch.pow(10.0, -od)).clamp(0.0, 1.0)
        return rgb_01 * 2.0 - 1.0


class TestSlotBDataEval(unittest.TestCase):
    def setUp(self) -> None:
        if SCRATCH_ROOT.exists():
            shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if SCRATCH_ROOT.exists():
            shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)

    def _build_mini_cohort(self, include_blurry_train_he: bool = False) -> tuple[Path, Path]:
        data_root = SCRATCH_ROOT / "clinical_mini"
        # Distinct patient codes for train (2), val (2), and sealed test (1)
        train_codes = ("1101", "1102")
        val_codes = ("2201", "2202")
        test_codes = ("9901",)

        for idx, code in enumerate(train_codes):
            tho, he_sharp = _synthesize_ctump_he_and_tho_pair(96, 96, "10X", shift_xy=(3, -2), seed=10 + idx)
            _save_rgb_png(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_THO_A" / "f0.png", tho)
            _save_rgb_png(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_A" / "f0.png", he_sharp)

        if include_blurry_train_he:
            _, he_blur = _synthesize_ctump_he_and_tho_pair(96, 96, "10X", blurry_he=True, seed=99)
            _save_rgb_png(data_root / "10X" / "1101-YCT26" / "1101-YCT26_B" / "blurry.png", he_blur)

        for idx, code in enumerate(val_codes):
            tho, he_val = _synthesize_ctump_he_and_tho_pair(96, 96, "10X", shift_xy=(2, 2), seed=40 + idx)
            _save_rgb_png(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_THO_A" / "v0.png", tho)
            _save_rgb_png(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_A" / "v0.png", he_val)

        for code in test_codes:
            tho_t, he_t = _synthesize_ctump_he_and_tho_pair(96, 96, "10X", seed=88)
            _save_rgb_png(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_THO_A" / "t0.png", tho_t)
            _save_rgb_png(data_root / "10X" / f"{code}-YCT26" / f"{code}-YCT26_A" / "t0.png", he_t)

        manifest_payload = {
            "schema_version": "ctup_test_v1",
            "split_seed": 2026,
            "hash_algo": "sha256_12",
            "splits": {
                "train": [anonymize_patient_id(c) for c in train_codes],
                "val": [anonymize_patient_id(c) for c in val_codes],
                "test": [anonymize_patient_id(c) for c in test_codes],
            },
        }
        manifest_path = SCRATCH_ROOT / "mini_manifest.json"
        manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
        return data_root, manifest_path

    def test_guard_no_test_split_and_config_invariants(self) -> None:
        with self.assertRaises(ValueError):
            data_eval.guard_no_test_split("test")
        with self.assertRaises(ValueError):
            data_eval.guard_no_test_split("TEST", allow_test_token="invalid_token")

        self.assertEqual(
            data_eval.guard_no_test_split("test", allow_test_token="COORDINATOR_APPROVED_FINAL_TEST"),
            "test",
        )
        self.assertEqual(data_eval.guard_no_test_split("train"), "train")
        self.assertEqual(data_eval.guard_no_test_split("val"), "val")

        # Train config strictly blocks both 'test' and 'val' and forbids mixing 4X & 10X
        with self.assertRaises(ValueError):
            data_eval.SlotBTrainDataConfig(data_roots=[SCRATCH_ROOT], split="test")
        with self.assertRaises(ValueError):
            data_eval.SlotBTrainDataConfig(data_roots=[SCRATCH_ROOT], split="val")
        with self.assertRaises(ValueError):
            data_eval.SlotBTrainDataConfig(data_roots=[SCRATCH_ROOT], magnification="4X_10X")

        # Output path containment blocks /tmp writes (#29)
        with self.assertRaises(ValueError):
            data_eval._validate_safe_output_path("/tmp/forbidden_slot_b_out.png")

    def test_focus_qc_before_07x_pitch_normalization(self) -> None:
        # 1. Verify exact 2688x1512 (0.7000x) -> 3840x2160 (1.42857x INTER_CUBIC) normalization
        frame_07x = np.full((1512, 2688, 3), 0.75, dtype=np.float32)
        up_01, was_up = data_eval.normalize_pitch_07x_rgb01(frame_07x)
        self.assertTrue(was_up)
        self.assertEqual(up_01.shape, (2160, 3840, 3))

        native_small = np.full((96, 96, 3), 0.75, dtype=np.float32)
        same_01, was_up_small = data_eval.normalize_pitch_07x_rgb01(native_small)
        self.assertFalse(was_up_small)
        self.assertEqual(same_01.shape, (96, 96, 3))

        # 2. Verify blurry H&E (< 25.0) is rejected at 1:1 native pixels before sampling
        _, sharp_he = _synthesize_ctump_he_and_tho_pair(96, 96, "10X", blurry_he=False, seed=1)
        _, blurry_he = _synthesize_ctump_he_and_tho_pair(96, 96, "10X", blurry_he=True, seed=1)
        sharp_lap = data_eval.compute_native_laplacian_var_255(sharp_he, is_he=True)
        blur_lap = data_eval.compute_native_laplacian_var_255(blurry_he, is_he=True)
        self.assertGreaterEqual(sharp_lap, 25.0)
        self.assertLess(blur_lap, 25.0)

        data_root, manifest_path = self._build_mini_cohort(include_blurry_train_he=True)
        loaders = data_eval.build_slot_b_train_loaders(
            data_roots=[data_root],
            manifest_path=manifest_path,
            magnification="10X",
            patch_size=64,
            batch_size=2,
            min_he_laplacian_var_255=25.0,
            seed=2026,
        )
        batch_u = next(iter(loaders["unpaired_loader"]))
        self.assertTrue(all("blurry.png" not in p for p in batch_u["he_path"]))
        self.assertTrue(torch.all(batch_u["he_native_laplacian_var_255"] >= 25.0))

    def test_train_loaders_3x3_detached_g_pair_and_synth_cutmix(self) -> None:
        # Verify CASE-042 gradient detachment on g_pair even when input tensor requires_grad=True
        iou_req_grad = torch.tensor([0.30, 0.60, 0.80], dtype=torch.float32, requires_grad=True)
        g_out = data_eval.compute_detached_pair_gate(iou_req_grad)
        self.assertFalse(g_out.requires_grad)
        self.assertAlmostEqual(float(g_out[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(g_out[1].item()), 0.25, places=5)
        self.assertAlmostEqual(float(g_out[2].item()), 1.0, places=6)

        data_root, manifest_path = self._build_mini_cohort(include_blurry_train_he=False)
        test_hash = anonymize_patient_id("9901")
        val_hashes = {anonymize_patient_id("2201"), anonymize_patient_id("2202")}

        cfg = data_eval.SlotBTrainDataConfig(
            data_roots=[data_root],
            manifest_path=manifest_path,
            magnification="10X",
            patch_size=64,
            batch_size=2,
            enable_synth_pairs=True,
            synth_replay_ratio=0.50,
            cutmix_prob=1.0,
            seed=2026,
        )
        loaders = data_eval.build_slot_b_train_loaders(cfg)
        self.assertTrue(bool(loaders["manifest_sha256"]))
        self.assertIsNotNone(loaders.unpaired)
        self.assertIsNotNone(loaders.misaligned_paired)

        # Zero val/test patient leakage in train datasets
        active_train_hashes = loaders.unpaired.dataset.patient_hashes
        self.assertNotIn(test_hash, active_train_hashes)
        self.assertEqual(len(active_train_hashes & val_hashes), 0)

        b_mis = next(iter(loaders["misaligned_loader"]))
        self.assertEqual(tuple(b_mis["unstained"].shape), (2, 3, 64, 64))
        self.assertEqual(tuple(b_mis["transform_3x3"].shape), (2, 3, 3))
        self.assertFalse(b_mis["g_pair"].requires_grad)
        self.assertTrue(torch.all(b_mis["pair_iou"] >= 0.45))
        self.assertTrue(torch.all(b_mis["g_pair"] > 0.0))

        # Verify physics_simulator synth_pair_fn 5-tuple & Dual-Source Spatial CutMix outputs
        self.assertEqual(tuple(b_mis["tho_synth"].shape), (2, 3, 64, 64))
        self.assertEqual(tuple(b_mis["he_canon"].shape), (2, 3, 64, 64))
        self.assertEqual(tuple(b_mis["c_h"].shape), (2, 1, 64, 64))
        self.assertEqual(tuple(b_mis["c_e"].shape), (2, 1, 64, 64))
        self.assertEqual(tuple(b_mis["m_he_tissue"].shape), (2, 1, 64, 64))
        self.assertFalse(b_mis["sup_mask_0px"].requires_grad)
        self.assertEqual(int(b_mis["is_synth_replay"].sum().item()), 1)

    def test_gates_g1_to_g7_and_j_rank_veto_logic(self) -> None:
        ideal_10x = {
            "edge_corr_with_input": 0.14,
            "macro_corr_with_input": 0.84,
            "tissue_mask_dice": 0.94,
            "spectral_anisotropy_ratio": 2.1,
            "theta_H_deg": 3.2,
            "theta_E_deg": 2.8,
            "E_res": 0.04,
            "gray_mud_frac": 0.01,
            "he_biphasic_sep": 1.65,
            "green_dip_violation_pct": 0.2,
            "glass_cleanliness": 0.96,
            "lumen_white_pct": 4.5,
            "ref_lumen_white_pct": 4.6,
            "laplacian_var_255": 78.0,
            "blur_hallucination_ratio": 0.95,
            "BIGR": 1.05,
            "delta_od_shift": 0.012,
            "D_nuc": 24.0,
            "A_nuc": 48.0,
            "C_nuc": 0.81,
            "D_nuc_rel_err": 0.08,
            "aqua_reject_rate": 0.0,
            "histofid_floor_ratio_pathology": 1.15,
            "kid_pathology_mean": 0.002,
            "w1_c_h": 0.03,
            "w1_c_e": 0.04,
            "w1_morph_tilde": 0.06,
            "dists_pathology": 0.12,
        }
        res_ok = data_eval.evaluate_slot_b_Gates_G1_G7(ideal_10x, magnification="10X")
        self.assertTrue(res_ok["all_gates_pass"])
        self.assertTrue(res_ok["all_targets_pass"])
        self.assertEqual(res_ok["num_failed_gates"], 0)
        self.assertAlmostEqual(res_ok["J_rank"], res_ok["j_rank_raw"], places=6)

        # Verify #204 magnification-calibrated G2: aniso=6.5 FAILS at 10X (>5.0) but PASSES at 4X (<=7.8)
        aniso_65 = {**ideal_10x, "spectral_anisotropy_ratio": 6.5, "laplacian_var_255": 175.0}
        res_10x_g2 = data_eval.evaluate_slot_b_Gates_G1_G7(aniso_65, magnification="10X")
        res_4x_g2 = data_eval.evaluate_slot_b_Gates_G1_G7(aniso_65, magnification="4X")
        self.assertFalse(res_10x_g2["gates"]["G2"]["pass"])
        self.assertTrue(res_4x_g2["gates"]["G2"]["pass"])
        self.assertIsNone(res_4x_g2["gates"]["G7"]["C_nuc"])
        self.assertGreater(res_10x_g2["J_rank"], res_ok["J_rank"] + 900.0)

        # Verify G1 (tinting), G3 (stain), G4 (glass), G5 (clarity), G6 (seam), G7 (circularity/AQuA) vetoes
        bad_all = {
            **ideal_10x,
            "edge_corr_with_input": 0.62,
            "spectral_anisotropy_ratio": 14.0,
            "theta_E_deg": 25.0,
            "glass_cleanliness": 0.78,
            "laplacian_var_255": 12.0,
            "BIGR": 1.48,
            "C_nuc": 0.38,
            "aqua_reject_rate": 0.35,
        }
        res_bad = data_eval.evaluate_slot_b_Gates_G1_G7(bad_all, magnification="10X")
        self.assertFalse(res_bad["all_gates_pass"])
        self.assertEqual(res_bad["num_failed_gates"], 7)

    def test_evaluate_slot_b_on_val_e2e_and_panel_png(self) -> None:
        data_root, manifest_path = self._build_mini_cohort(include_blurry_train_he=False)
        model = _MockBeerLambertGenerator("10X")
        out_dir = SCRATCH_ROOT / "val_eval_out"

        # Hard-locked to split='val'
        with self.assertRaises(ValueError):
            data_eval.evaluate_slot_b_on_val(
                model, [data_root], "10X", out_dir, step=10, split="test", manifest_path=manifest_path
            )
        with self.assertRaises(ValueError):
            data_eval.evaluate_slot_b_on_val(
                model, [data_root], "10X", out_dir, step=10, split="train", manifest_path=manifest_path
            )

        # Fast lightweight 32-D deterministic feature fn keeps full E2E val test < 0.5s on CPU
        def _fast_feat_fn(rgb_01: torch.Tensor) -> torch.Tensor:
            pooled = torch.nn.functional.adaptive_avg_pool2d(rgb_01, (4, 4)).flatten(1)
            return pooled

        report = data_eval.evaluate_slot_b_on_val(
            model=model,
            data_roots=[data_root],
            magnification="10X",
            output_dir=out_dir,
            step=100,
            manifest_path=manifest_path,
            tile_size=64,
            overlap=16,
            halo_pad=8,
            allow_download=False,
            panel_crop_size=64,
            crop_eval_size=64,
            oce_audit_samples=1,
            custom_pathology_extractor=_fast_feat_fn,
            save_preds_dir=out_dir / "val_preds" / "step_000100",
        )
        self.assertGreaterEqual(int(report.get("n_val_preds_saved", 0)), 1)
        self.assertTrue((out_dir / "val_preds" / "step_000100" / "val_preds_manifest.json").is_file())

        self.assertEqual(report["split"], "val")
        self.assertEqual(report["magnification"], "10X")
        self.assertTrue(math.isfinite(float(report["J_rank"])))
        self.assertEqual(report["j_rank"], report["J_rank"])
        self.assertIn("all_pass", report["gates"])

        m = report["metrics"]
        for req_key in (
            "ssim",
            "ssim_tissue",
            "scm",
            "psnr",
            "psnr_tissue",
            "lpips",
            "dists_pathology",
            "fid_pathology",
            "kid_pathology_mean",
            "cmmd_pathology",
            "histofid_floor_ratio_pathology",
            "theta_H_deg",
            "theta_E_deg",
            "E_res",
            "green_dip_violation_pct",
            "BIGR",
            "delta_od_shift",
            "D_nuc",
            "A_nuc",
            "C_nuc",
            "aqua_mean_drift",
        ):
            self.assertIn(req_key, m, f"Missing required metric key: {req_key}")

        panel_p = Path(report["panel_path"])
        json_p = Path(report["metrics_json_path"])
        self.assertTrue(panel_p.is_file())
        self.assertTrue(json_p.is_file())
        with Image.open(panel_p) as pim:
            self.assertEqual(pim.mode, "RGB")
            # 3 columns of 1:1 64px crops + two 2px vertical separators = 196px width
            self.assertEqual(pim.size[0], 64 * 3 + 4)
            self.assertGreater(pim.size[1], 64)

    def test_nuclear_morphology_bigr_aqua_and_offline_fallback(self) -> None:
        tho_01, he_round_01 = _synthesize_ctump_he_and_tho_pair(128, 128, "10X", shift_xy=(0, 0), seed=5)
        morph_round = data_eval.compute_10x_nuclear_morphology(he_round_01)
        self.assertGreater(morph_round["D_nuc"], 0.0)
        self.assertGreater(morph_round["A_nuc"], 10.0)
        self.assertGreaterEqual(morph_round["C_nuc"], 0.55)

        # Elongated 1D zebra stripes must fail circularity (< 0.55)
        vh, ve = data_eval.get_ctump_stain_vectors("10X")
        i0 = np.asarray(data_eval.CTUMP_SLIDE_I0_RGB, dtype=np.float32).reshape(1, 1, 3)
        c_h_stripe = np.zeros((128, 128), dtype=np.float32)
        c_e_stripe = np.full((128, 128), 0.35, dtype=np.float32)
        for y0 in range(20, 108, 14):
            cv2.line(c_h_stripe, (18, y0), (96, y0 + 8), 0.85, thickness=2)
        stripe_rgb = np.clip(
            i0 * np.power(10.0, -(c_h_stripe[..., None] * vh + c_e_stripe[..., None] * ve)), 0.0, 1.0
        ).astype(np.float32)
        morph_stripe = data_eval.compute_10x_nuclear_morphology(stripe_rgb)
        self.assertLess(morph_stripe["C_nuc"], 0.55)

        # BIGR seam detector: clean image ~1.0 vs artificial tile boundary step jump > 1.25
        bigr_clean = data_eval.compute_bigr_tile_seam_ratio(he_round_01, tile_size=64, overlap=16)
        seamed = he_round_01.copy()
        seamed[64:, :, :] = np.clip(seamed[64:, :, :] * 0.55, 0.0, 1.0)
        bigr_seamed = data_eval.compute_bigr_tile_seam_ratio(seamed, tile_size=64, overlap=0)
        self.assertLessEqual(bigr_clean, 1.25)
        self.assertGreater(bigr_seamed, 1.25)

        # AQuA-CTU drift: matched anatomy has lower drift than erased blank-glass hallucination
        aq_good = data_eval.compute_aqua_ctu_drift(he_round_01, tho_01, magnification="10X")
        blank_he = np.broadcast_to(i0, he_round_01.shape).copy()
        aq_halluc = data_eval.compute_aqua_ctu_drift(blank_he, tho_01, magnification="10X")
        self.assertLess(aq_good["aqua_mean_drift"], aq_halluc["aqua_mean_drift"])

        # Offline PathologyFeatureExtractor fallback (Rule #29: allow_download=False -> 0 network downloads)
        ext = data_eval.PathologyFeatureExtractor(backend="phikon_v2", allow_download=False, device="cpu")
        self.assertIn("offline_fallback", ext.loaded_source)


if __name__ == "__main__":
    unittest.main()

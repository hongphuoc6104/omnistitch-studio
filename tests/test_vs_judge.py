"""Unit & E2E verification suite for frozen independent `CTU_P-EVAL v1.0` judge (`@judge`, `#241`, `#251`)."""

from __future__ import annotations

import ast
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from tools.vs_bench import (
    DEFAULT_MANIFEST_PATH,
    FROZEN_CTUP_EVAL_V1_SPEC,
    WORKSPACE_ROOT,
    compute_file_sha256,
    evaluate_frozen_7_gates,
    flatfield_white_balance_to_ctump_i0,
    get_judge_integrity_metadata,
    load_patient_split_manifest,
    run_frozen_judge,
)
from tools.vs_bench import judge as judge_mod


TEST_JUDGE_SCRATCH_ROOT = WORKSPACE_ROOT / "docs_nckh" / "research" / "judge" / ".test_vs_judge_tmp"


def _save_png(path: Path, rgb_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _synth_ctump_pair(
    mag: str = "10X",
    seed: int = 0,
    h: int = 384,
    w: int = 384,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize `(tho_01, ctump_he_01)` respecting CTUMP Beer-Lambert vectors & Rayleigh physics."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    gland_env = 0.50 + 0.34 * np.sin(2.0 * np.pi * 2.5 * yy) * np.cos(2.0 * np.pi * 2.5 * xx)

    box = np.zeros((h, w), dtype=np.float32)
    box[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8] = 1.0
    t_soft = cv2.GaussianBlur(box, (15, 15), 3.8)

    # Isotropic circular 7px mucosal crypt lumens (bridged by 9x9 closing, radially isotropic in 2D-FFT)
    yp_l, xp_l = np.ogrid[:h, :w]
    crypt_lumens_raw = np.zeros((h, w), dtype=np.float32)
    for cy_f in (0.28, 0.44, 0.60, 0.74):
        for cx_f in (0.28, 0.44, 0.60, 0.74):
            cy_l = cy_f * h + float(rng.uniform(-4.0, 4.0))
            cx_l = cx_f * w + float(rng.uniform(-4.0, 4.0))
            d2_l = (yp_l - cy_l) ** 2 + (xp_l - cx_l) ** 2
            crypt_lumens_raw[d2_l <= 3.6 ** 2] = 1.0
    slits_tho = cv2.GaussianBlur(np.roll(crypt_lumens_raw, shift=3, axis=0), (9, 9), 2.2)
    slits_he = cv2.GaussianBlur(crypt_lumens_raw, (5, 5), 1.3)

    # Unstained THÔ: macro envelope + meso ripples (preserving adaptive tissue mask) + 3.3px dry Mie-Fresnel micro-scatter
    mag_k = mag.upper()
    micro_amp = 0.016 if mag_k == "10X" else 0.028
    dry_ripples = (
        0.052 * np.sin(2.0 * np.pi * 27.0 * (xx + 0.41 * yy))
        + 0.038 * np.cos(2.0 * np.pi * 23.0 * (yy - 0.33 * xx))
        + micro_amp * np.sin(2.0 * np.pi * 113.0 * (xx - 0.29 * yy))
    )
    dry_noise = cv2.GaussianBlur(rng.normal(0.0, 0.030, (h, w)).astype(np.float32), (3, 3), 0.7)
    tho_tissue = t_soft * (1.0 - 0.92 * slits_tho)
    tho_drop = tho_tissue * (0.20 + 0.24 * gland_env) + (tho_tissue > 0.35) * (dry_ripples + dry_noise) * tho_tissue
    tho_lum = np.clip(0.966 - tho_drop, 0.24, 0.972)
    tho = np.stack([tho_lum * 0.996, tho_lum * 0.998, tho_lum * 0.992], axis=-1).astype(np.float32)

    # CTUMP Beer-Lambert H&E
    v_spec = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"][mag_k]
    vh = np.asarray(v_spec["v_h"], dtype=np.float32)
    vh /= np.linalg.norm(vh)
    ve = np.asarray(v_spec["v_e"], dtype=np.float32)
    ve /= np.linalg.norm(ve)
    i0 = np.asarray(FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"], dtype=np.float32)

    he_active = t_soft * (1.0 - slits_he)
    stroma_tex = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (5, 5), 1.15)
    e_tex_gain = 0.11 if mag_k == "10X" else 0.22
    c_e = he_active * np.clip(0.36 + 0.44 * gland_env + e_tex_gain * stroma_tex, 0.06, 1.38)

    yp, xp = np.ogrid[:h, :w]
    nuc_map = np.zeros((h, w), dtype=np.float32)
    spacing = 17 if mag_k == "10X" else 14
    r_lo, r_hi = (4.2, 5.0) if mag_k == "10X" else (3.1, 3.8)
    amp = 0.68 if mag_k == "10X" else 0.72
    for gy in range(h // 8 + 10, (7 * h) // 8 - 10, spacing):
        for gx in range(w // 8 + 10, (7 * w) // 8 - 10, spacing):
            cy_i = gy + float(rng.uniform(-3.0, 3.0))
            cx_i = gx + float(rng.uniform(-3.0, 3.0))
            iy, ix = int(round(cy_i)), int(round(cx_i))
            if he_active[iy, ix] < 0.75:
                continue
            r_i = float(rng.uniform(r_lo, r_hi))
            ang_i = float(rng.uniform(0.0, np.pi))
            ca_i, sa_i = float(np.cos(ang_i)), float(np.sin(ang_i))
            y0_n, y1_n = max(0, iy - 9), min(h, iy + 10)
            x0_n, x1_n = max(0, ix - 9), min(w, ix + 10)
            dy_i = yp[y0_n:y1_n, :] - cy_i
            dx_i = xp[:, x0_n:x1_n] - cx_i
            du_i = dx_i * ca_i + dy_i * sa_i
            dv_i = -dx_i * sa_i + dy_i * ca_i
            # Realistic biological oval GI nuclei (aspect ratio ~1.30:1 -> circularity ~0.82 in [0.70, 0.88])
            d2 = (du_i / (r_i * 1.14)) ** 2 + (dv_i / (r_i * 0.88)) ** 2
            sub = nuc_map[y0_n:y1_n, x0_n:x1_n]
            sub[d2 <= 1.0] = np.maximum(sub[d2 <= 1.0], amp)

    psf_sigma = 1.45 if mag_k == "10X" else 1.30
    c_h = cv2.GaussianBlur(nuc_map, (5, 5), psf_sigma) * he_active
    c_e = np.clip(c_e * (1.0 - np.clip(c_h / 0.45, 0.0, 0.96)), 0.0, 1.5)

    od = c_h[..., None] * vh[None, None, :] + c_e[..., None] * ve[None, None, :]
    he = np.clip(i0[None, None, :] * np.power(10.0, -od), 0.02, 1.0).astype(np.float32)
    return tho, he


class TestVSJudgeFrozenProtocol(unittest.TestCase):
    """Comprehensive test suite for `omnistitch-studio/tools/vs_bench/judge.py`."""

    def setUp(self) -> None:
        TEST_JUDGE_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        self.scratch_dir = Path(tempfile.mkdtemp(prefix="run_", dir=str(TEST_JUDGE_SCRATCH_ROOT)))

    def tearDown(self) -> None:
        if hasattr(self, "scratch_dir") and self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir, ignore_errors=True)
        try:
            if TEST_JUDGE_SCRATCH_ROOT.exists() and not any(TEST_JUDGE_SCRATCH_ROOT.iterdir()):
                TEST_JUDGE_SCRATCH_ROOT.rmdir()
        except OSError:
            pass

    def test_ast_zero_vs_methods_imports_and_frozen_thresholds_integrity(self) -> None:
        judge_file = Path(judge_mod.__file__).resolve()
        source = judge_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(judge_file))

        imported_modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imported_modules.append(node.module or "")

        for mod_name in imported_modules:
            self.assertNotIn("vs_methods", mod_name, f"judge.py must NEVER import from vs_methods: {mod_name}")

        # Single frozen threshold table must reject runtime mutation
        with self.assertRaises(TypeError):
            FROZEN_CTUP_EVAL_V1_SPEC["gates"]["G3"]["target"]["stain_angle_h_deg_max"] = 15.0  # type: ignore[index]

        meta = get_judge_integrity_metadata()
        self.assertEqual(meta["judge_py_sha256"], compute_file_sha256(judge_file))
        self.assertEqual(len(meta["thresholds_sha256"]), 64)

        # Regression #236: theta_H = 12.25 deg > 6.0 deg MUST fail Gate G3 even if <= 15 deg hard veto
        reg_236 = {
            "edge_corr_with_input": 0.1230,
            "macro_corr_with_input": 0.9641,
            "tissue_mask_dice": 0.9021,
            "spectral_anisotropy_ratio": 3.3148,
            "ctump_stain_angle_h_deg": 12.25,
            "ctump_stain_angle_e_deg": 0.49,
            "ctump_beer_lambert_rel_residual": 0.01,
            "gray_mud_frac": 0.0,
            "green_dip_violation_pct": 0.0,
            "he_biphasic_sep": 1.60,
            "glass_cleanliness": 0.9687,
            "lumen_white_pct": 22.96,
            "ref_lumen_white_pct": 22.0,
            "intraluminal_debris_retention": 0.90,
            "laplacian_var_255": 163.94,
            "blur_hallucination_ratio": 1.0,
            "bigr": 1.0030,
            "oce_od_shift": 0.00688,
            "gland_envelope_dice": 0.9021,
            "aqua_mean_drift": 0.0551,
            "aqua_reject_pct": 0.0,
        }
        v_236 = evaluate_frozen_7_gates(reg_236, mag="4X")
        self.assertFalse(v_236["all_gates_pass"])
        self.assertFalse(v_236["gates"]["G3"]["pass"])
        self.assertIn("G3", v_236["failed_gates"])

    def test_valid_ctump_diagnostic_he_passes_all_7_gates_and_ref_sanity_cli(self) -> None:
        for mag_cli in ("10x", "4x"):
            sub = self.scratch_dir / f"valid_{mag_cli}"
            in_dir, pred_dir, ref_dir = sub / "in", sub / "pred", sub / "ref"
            for i in range(3):
                tho, he_pred = _synth_ctump_pair(mag=mag_cli, seed=10 + i)
                _, he_ref = _synth_ctump_pair(mag=mag_cli, seed=40 + i)
                _save_png(in_dir / f"slide_{i:02d}.png", tho)
                _save_png(pred_dir / f"slide_{i:02d}.png", he_pred)
                _save_png(ref_dir / f"ref_{i:02d}.png", he_ref)

            out_json = sub / "judge.json"
            rc = judge_mod.main(
                [
                    "--pred-dir",
                    str(pred_dir),
                    "--input-dir",
                    str(in_dir),
                    "--ref-dir",
                    str(ref_dir),
                    "--mag",
                    mag_cli,
                    "--out",
                    str(out_json),
                    "--offline",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))

            self.assertEqual(payload["integrity"]["judge_py_sha256"], compute_file_sha256(judge_mod.__file__))
            self.assertTrue(
                payload["verdict"]["all_gates_pass"],
                f"Expected 7/7 pass for valid {mag_cli}, got failed={payload['verdict']['failed_gates']} "
                f"gates={payload['gates']}",
            )
            self.assertEqual(payload["verdict"]["n_gates_passed"], 7)
            self.assertIsNotNone(payload["verdict"]["j_rank"])

            # Verify #251 ref_sanity pass-rate >= 90% on real/CTUMP H&E and explicit warm_eosin exclusion
            ref_sanity = payload["ref_sanity"]
            self.assertTrue(ref_sanity["all_gates_ge_90pct"], f"ref_sanity failed: {ref_sanity}")
            for gid, rate in ref_sanity["per_gate_pass_rate"].items():
                self.assertGreaterEqual(rate, 0.90, f"ref_sanity {gid} rate {rate} < 0.90")
            self.assertLess(
                ref_sanity["excluded_legacy_metrics_on_real_he"]["ruifrok_stroma_warm_eosin_frac_mean"],
                0.05,
            )

            # Verify decoupled foundation evaluator blocks are cleanly separated
            fe = payload["foundation_evaluators"]
            self.assertIn("phikon_v2", fe)
            self.assertIn("lunit_dino_vits16", fe)
            self.assertIn("lunit_bt_rn50_diagnostic", fe)
            self.assertFalse(fe["phikon_v2"]["teacher_overlap_warning"])
            self.assertTrue(fe["lunit_bt_rn50_diagnostic"]["teacher_overlap_warning"])

    def test_edge_case_grayscale_image_fails_g3_and_g7(self) -> None:
        sub = self.scratch_dir / "edge_gray"
        in_dir, pred_dir, ref_dir = sub / "in", sub / "pred", sub / "ref"
        for i in range(2):
            tho, he = _synth_ctump_pair(mag="10X", seed=100 + i)
            lum = 0.299 * he[..., 0] + 0.587 * he[..., 1] + 0.114 * he[..., 2]
            gray_rgb = np.repeat(lum[..., None], 3, axis=-1)
            _save_png(in_dir / f"s_{i}.png", tho)
            _save_png(pred_dir / f"s_{i}.png", gray_rgb)
            _save_png(ref_dir / f"r_{i}.png", he)

        res = run_frozen_judge(
            pred_dir=pred_dir,
            input_dir=in_dir,
            ref_dir=ref_dir,
            mag="10x",
            out_json=sub / "judge_gray.json",
            allow_download=False,
            device="cpu",
        )
        self.assertFalse(res["verdict"]["all_gates_pass"])
        self.assertIsNone(res["verdict"]["j_rank"])
        self.assertFalse(res["gates"]["G3"]["pass"])
        self.assertGreater(res["metrics"]["gray_mud_frac"], 0.50)
        self.assertGreaterEqual(res["metrics"]["ctump_stain_angle_h_deg"], 45.0)
        self.assertFalse(res["gates"]["G7"]["pass"])
        self.assertEqual(res["metrics"]["nuclear_circularity_median"], 0.0)

    def test_edge_case_copy_input_tinting_fails_g1(self) -> None:
        sub = self.scratch_dir / "edge_copy"
        in_dir, pred_dir, ref_dir = sub / "in", sub / "pred", sub / "ref"
        for i in range(2):
            tho, he = _synth_ctump_pair(mag="10X", seed=200 + i)
            # Color-LUT dry-scatter tinting copying 1:1 input edges directly into pink/violet RGB
            tinted_copy = np.stack(
                [np.clip(tho[..., 0] * 0.98, 0, 1), np.clip(tho[..., 1] * 0.65, 0, 1), np.clip(tho[..., 2] * 0.92, 0, 1)],
                axis=-1,
            )
            _save_png(in_dir / f"s_{i}.png", tho)
            _save_png(pred_dir / f"s_{i}.png", tho if i == 0 else tinted_copy)
            _save_png(ref_dir / f"r_{i}.png", he)

        res = run_frozen_judge(
            pred_dir=pred_dir,
            input_dir=in_dir,
            ref_dir=ref_dir,
            mag="10x",
            allow_download=False,
            device="cpu",
        )
        self.assertFalse(res["verdict"]["all_gates_pass"])
        self.assertFalse(res["gates"]["G1"]["pass"])
        self.assertFalse(res["gates"]["G1"]["hard_veto_pass"])
        self.assertGreater(abs(res["metrics"]["edge_corr_with_input"]), 0.60)

    def test_edge_case_fft_zebra_stripes_fails_g2(self) -> None:
        sub = self.scratch_dir / "edge_fft"
        in_dir, pred_dir, ref_dir = sub / "in", sub / "pred", sub / "ref"
        h, w = 384, 384
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        zebra = 0.22 * np.sin(2.0 * np.pi * (xx + yy) / 7.0)

        for i in range(2):
            tho, he = _synth_ctump_pair(mag="4X", seed=300 + i, h=h, w=w)
            striped = he.copy()
            striped[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8] = np.clip(
                striped[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8]
                + zebra[h // 8 : (7 * h) // 8, w // 8 : (7 * w) // 8, None],
                0.02,
                0.98,
            )
            _save_png(in_dir / f"s_{i}.png", tho)
            _save_png(pred_dir / f"s_{i}.png", striped)
            _save_png(ref_dir / f"r_{i}.png", he)

        for mag_test in ("10x", "4x"):
            res = run_frozen_judge(
                pred_dir=pred_dir,
                input_dir=in_dir,
                ref_dir=ref_dir,
                mag=mag_test,
                allow_download=False,
                device="cpu",
            )
            self.assertFalse(res["gates"]["G2"]["pass"])
            self.assertFalse(res["gates"]["G2"]["hard_veto_pass"])
            self.assertGreater(res["metrics"]["spectral_anisotropy_ratio"], 10.0)

    def test_seam_jump_vignette_white_balance_and_test_split_hard_seal(self) -> None:
        # 1. Gate G6 catches tile-level OD jump (`#39b` InstanceNorm2d tile seam) & G5 catches defocused blur hallucination
        sub = self.scratch_dir / "seam_and_seal"
        in_dir, pred_dir, ref_dir = sub / "in", sub / "pred", sub / "ref"
        tho, he = _synth_ctump_pair(mag="4X", seed=401, h=512, w=512)
        tho_defocused = tho.copy()
        tho_defocused[64:256, 64:448] = cv2.GaussianBlur(tho_defocused[64:256, 64:448], (25, 25), 7.0)
        seamed = he.copy()
        seamed[:256, :256] = np.clip(seamed[:256, :256] * 0.62, 0.02, 1.0)
        _save_png(in_dir / "fov_0.png", tho_defocused)
        _save_png(pred_dir / "fov_0.png", seamed)
        _save_png(ref_dir / "ref_0.png", he)

        res_seam = run_frozen_judge(
            pred_dir=pred_dir,
            input_dir=in_dir,
            ref_dir=ref_dir,
            mag="4x",
            tile_size=256,
            overlap=32,
            allow_download=False,
            device="cpu",
        )
        self.assertFalse(res_seam["gates"]["G6"]["pass"])

        # 1b. Gate G5 catches focus hallucination when input THÔ has optically defocused blocks (sigma=2.2 wipes 1-4px focus)
        tho_blur = tho.copy()
        tho_blur[64:320, 64:448] = cv2.GaussianBlur(tho_blur[64:320, 64:448], (9, 9), 2.2)
        _save_png(in_dir / "fov_0.png", tho_blur)
        _save_png(pred_dir / "fov_0.png", he)
        res_blur = run_frozen_judge(
            pred_dir=pred_dir,
            input_dir=in_dir,
            ref_dir=ref_dir,
            mag="4x",
            allow_download=False,
            device="cpu",
        )
        self.assertFalse(res_blur["gates"]["G5"]["pass"])
        self.assertGreater(res_blur["metrics"]["blur_hallucination_ratio"], 1.25)

        # 2. 2D flat-field white-balance restores 4X ~16-22% vignetted MKTV8 glass (center 0.64 -> corner 0.50)
        yy, xx = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256), indexing="ij")
        vignette = (0.64 - 0.07 * (xx * xx + yy * yy)).astype(np.float32)
        raw_4x = np.clip(he[:256, :256] * vignette[..., None], 0.0, 1.0)
        wb_4x = flatfield_white_balance_to_ctump_i0(torch.from_numpy(raw_4x.transpose(2, 0, 1)).unsqueeze(0))
        self.assertGreater(float(wb_4x[:, :, :16, :16].mean().item()), 0.93)

        dense_pink = torch.tensor([0.82, 0.34, 0.90], dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 128, 128)
        wb_dense = flatfield_white_balance_to_ctump_i0(dense_pink)
        self.assertAlmostEqual(float(wb_dense.mean().item()), float(dense_pink.mean().item()), places=4)

        # 3. Sealed TEST split enforcement (`#181/#241` "Không chạm TEST split")
        manifest = load_patient_split_manifest(DEFAULT_MANIFEST_PATH)
        sealed_test_hash = manifest.splits["test"][0]
        leaky_pred_dir = sub / "leaky_test_preds" / sealed_test_hash
        _save_png(leaky_pred_dir / "fov_0.png", he)
        with self.assertRaises(PermissionError):
            run_frozen_judge(
                pred_dir=sub / "leaky_test_preds",
                input_dir=in_dir,
                ref_dir=ref_dir,
                mag="4x",
                manifest_path=DEFAULT_MANIFEST_PATH,
                allow_download=False,
                device="cpu",
            )

    def test_topographic_watershed_crypt_ring_pastel_collapse_and_pii_redaction(self) -> None:
        # 1. Touching palisading epithelial nuclei around a 10X GI crypt ring split into oval nuclei in [0.70, 0.88]
        v_10x = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"]["10X"]
        vh = np.asarray(v_10x["v_h"], dtype=np.float32)
        vh /= np.linalg.norm(vh)
        ve = np.asarray(v_10x["v_e"], dtype=np.float32)
        ve /= np.linalg.norm(ve)
        i0 = np.asarray(FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"], dtype=np.float32)

        h, w = 256, 256
        c_e = np.full((h, w), 0.52, dtype=np.float32)
        c_h = np.zeros((h, w), dtype=np.float32)
        yp, xp = np.ogrid[:h, :w]
        for ring_cx, ring_cy in ((78.0, 78.0), (178.0, 78.0), (78.0, 178.0), (178.0, 178.0)):
            d_lumen = (yp - ring_cy) ** 2 + (xp - ring_cx) ** 2
            c_e[d_lumen <= 14.0 ** 2] = 0.01
            for k in range(14):
                ang = 2.0 * np.pi * k / 14.0
                ny = ring_cy + 21.5 * np.sin(ang)
                nx = ring_cx + 21.5 * np.cos(ang)
                ca, sa = np.cos(ang), np.sin(ang)
                du = (xp - nx) * ca + (yp - ny) * sa
                dv = -(xp - nx) * sa + (yp - ny) * ca
                r2_ell = (du / 4.4) ** 2 + (dv / 5.4) ** 2
                profile = np.clip(1.0 - 0.55 * r2_ell, 0.0, 1.0) * (r2_ell <= 1.0)
                c_h = np.maximum(c_h, 0.72 * profile.astype(np.float32))
        c_h = cv2.GaussianBlur(c_h, (3, 3), 0.9)
        od_ring = c_h[..., None] * vh[None, None, :] + c_e[..., None] * ve[None, None, :]
        he_ring = np.clip(i0[None, None, :] * np.power(10.0, -od_ring), 0.02, 1.0).astype(np.float32)

        nm_ring = judge_mod.segment_nuclei_morphometry_10x(he_ring)
        self.assertGreaterEqual(len(nm_ring["circularities"]), 40)
        med_circ = float(np.median(nm_ring["circularities"]))
        self.assertGreaterEqual(med_circ, 0.70)
        self.assertLessEqual(med_circ, 0.88)

        # Elongated Turing stripes / worms MUST fail circularity (< 0.55)
        c_h_worm = np.zeros((h, w), dtype=np.float32)
        for wy in range(40, 220, 28):
            for wx in range(48, 208, 48):
                cv2.ellipse(c_h_worm, (wx, wy), (15, 3), 25.0, 0.0, 360.0, 0.75, -1)
        c_h_worm = cv2.GaussianBlur(c_h_worm, (3, 3), 0.8)
        od_worm = c_h_worm[..., None] * vh[None, None, :] + c_e[..., None] * ve[None, None, :]
        he_worm = np.clip(i0[None, None, :] * np.power(10.0, -od_worm), 0.02, 1.0).astype(np.float32)
        nm_worm = judge_mod.segment_nuclei_morphometry_10x(he_worm)
        self.assertGreater(len(nm_worm["circularities"]), 0)
        self.assertLess(float(np.median(nm_worm["circularities"])), 0.55)

        # 2. Blurry washed-out pastel collapse (`LapVar ~ 30`) fails G5 & G7 AND specimen codes are redacted (#295.1)
        sub = self.scratch_dir / "pastel_and_pii"
        in_dir, pred_dir, ref_dir = sub / "in", sub / "pred", sub / "ref"
        tho, he = _synth_ctump_pair(mag="4X", seed=515, h=384, w=384)
        pastel_blur = cv2.GaussianBlur(0.86 * np.ones_like(he) + 0.14 * he, (19, 19), 5.0)
        _save_png(in_dir / "9999_yct26_tho_a.png", tho)
        _save_png(pred_dir / "9999_yct26_tho_a.png", pastel_blur)
        _save_png(ref_dir / "ref_clean.png", he)

        out_json = sub / "judge_pii.json"
        res_p = run_frozen_judge(
            pred_dir=pred_dir,
            input_dir=in_dir,
            ref_dir=ref_dir,
            mag="4x",
            out_json=out_json,
            manifest_path=None,
            allow_download=False,
            device="cpu",
        )
        self.assertFalse(res_p["gates"]["G5"]["pass"])
        self.assertFalse(res_p["gates"]["G7"]["pass"])
        self.assertGreater(res_p["metrics"]["aqua_reject_pct"], 50.0)
        raw_json_text = out_json.read_text(encoding="utf-8")
        self.assertNotIn("yct26", raw_json_text.lower())
        self.assertIn("anon_pred_id", raw_json_text)

    def test_empirical_ctump_4x_10x_ref_sanity_ge_90pct_and_adversarial_vetoes(self) -> None:
        # 1. Realistic 4X CTUMP VAL ref cohort: inter-patient Hematoxylin shift (~8.5 deg),
        #    dimmer-condenser 2688-mode frames (raw LapVar ~58 alongside ~190 -> bootstrap min ~104),
        #    and narrow biopsy strips crossing tile seams next to empty glass.
        sub_4x = self.scratch_dir / "emp_ref_4x"
        in_4x, pred_4x, ref_4x = sub_4x / "in", sub_4x / "pred", sub_4x / "ref"
        v_4x = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"]["4X"]
        vh4 = np.asarray(v_4x["v_h"], dtype=np.float32)
        vh4 /= np.linalg.norm(vh4)
        ve4 = np.asarray(v_4x["v_e"], dtype=np.float32)
        ve4 /= np.linalg.norm(ve4)
        # Rotate v_h by ~8.8 deg within biological CTUMP inter-patient bath range (<= 10.6 deg, < 12.25 deg #236)
        vh4_pat = np.array([vh4[0] * 0.86, vh4[1] * 1.07, vh4[2] * 1.28], dtype=np.float32)
        vh4_pat /= np.linalg.norm(vh4_pat)
        i0 = np.asarray(FROZEN_CTUP_EVAL_V1_SPEC["ctump_slide_i0_rgb"], dtype=np.float32)

        for idx in range(5):
            tho, he_clean = _synth_ctump_pair(mag="4X", seed=610 + idx, h=384, w=384)
            _save_png(in_4x / f"p{idx:02d}" / "fov.png", tho)
            _save_png(pred_4x / f"p{idx:02d}" / "fov.png", he_clean)

            # Real ref slide with inter-patient v_H, narrow biopsy border, and condenser exposure variation
            t_he = torch.from_numpy(he_clean.transpose(2, 0, 1)).unsqueeze(0)
            ch_t, ce_t, _, _ = judge_mod.deconvolve_he_beer_lambert(
                t_he, v_h=tuple(v_4x["v_h"]), v_e=tuple(v_4x["v_e"]), i0_rgb=tuple(i0.tolist())
            )
            ch_np = (ch_t[0, 0].numpy() / np.log(10.0)).astype(np.float32)
            ce_np = (ce_t[0, 0].numpy() / np.log(10.0)).astype(np.float32)
            if idx >= 3:
                # Dimmer condenser exposure (~0.66x glass white) reproducing cfb05fff77b9 raw LapVar ~60
                exposure = 0.66
                ch_np = cv2.GaussianBlur(ch_np, (3, 3), 0.75) * 0.82
            else:
                exposure = 0.96
            od_ref = ch_np[..., None] * vh4_pat[None, None, :] + ce_np[..., None] * ve4[None, None, :]
            he_ref = np.clip((i0[None, None, :] * exposure) * np.power(10.0, -od_ref), 0.02, 1.0).astype(np.float32)
            _save_png(ref_4x / f"rpat_{idx:02d}" / "ref.png", he_ref)

        res_4x = run_frozen_judge(
            pred_dir=pred_4x,
            input_dir=in_4x,
            ref_dir=ref_4x,
            mag="4x",
            manifest_path=None,
            tile_size=192,
            overlap=32,
            allow_download=False,
            device="cpu",
        )
        self.assertTrue(res_4x["ref_sanity"]["all_gates_ge_90pct"], f"4X ref_sanity failed: {res_4x['ref_sanity']}")

        # 2. Realistic 10X CTUMP VAL ref cohort: columnar 2.1:1 palisading GI crypt nuclei (~36 px^2, C_nuc ~0.63),
        #    inter-patient nuclear density heterogeneity (mucosa vs muscularis), and narrow tissue strips across seams.
        sub_10x = self.scratch_dir / "emp_ref_10x"
        in_10x, pred_10x, ref_10x = sub_10x / "in", sub_10x / "pred", sub_10x / "ref"
        v_10x = FROZEN_CTUP_EVAL_V1_SPEC["ctump_stain_vectors"]["10X"]
        vh10 = np.asarray(v_10x["v_h"], dtype=np.float32)
        vh10 /= np.linalg.norm(vh10)
        ve10 = np.asarray(v_10x["v_e"], dtype=np.float32)
        ve10 /= np.linalg.norm(ve10)
        vh10_pat = np.array([vh10[0] * 0.93, vh10[1] * 1.04, vh10[2] * 1.15], dtype=np.float32)
        vh10_pat /= np.linalg.norm(vh10_pat)

        h10, w10 = 512, 512
        yp10, xp10 = np.ogrid[:h10, :w10]
        for p_idx in range(5):
            tho10, he10_pred = _synth_ctump_pair(mag="10X", seed=710 + p_idx, h=h10, w=w10)
            _save_png(in_10x / f"p{p_idx:02d}" / "fov.png", tho10)
            _save_png(pred_10x / f"p{p_idx:02d}" / "fov.png", he10_pred)

            for s_idx in range(2):
                rng_s = np.random.default_rng(800 + p_idx * 10 + s_idx)
                t_box = np.zeros((h10, w10), dtype=np.float32)
                # Narrow diagonal/curved biopsy strip so tile seam flanks partially cross empty glass
                y_lo = 36 if s_idx == 0 else 52
                t_box[y_lo : h10 - 44, 32 : w10 - 32] = 1.0
                t_mask = cv2.GaussianBlur(t_box, (15, 15), 3.5)
                ce_s = t_mask * np.clip(
                    0.48 + 0.14 * cv2.GaussianBlur(rng_s.normal(0.0, 1.0, (h10, w10)).astype(np.float32), (7, 7), 1.4),
                    0.08,
                    1.15,
                )
                # Full 256x256 ROI pale goblet-mucin crypt zone (ce ~ 0.042 -> od_chroma < 0.04) reproducing real 10X GI mucosa
                mucin_zone = np.zeros((h10, w10), dtype=np.float32)
                mucin_zone[y_lo : 252, 36:252] = 1.0
                mucin_zone = cv2.GaussianBlur(mucin_zone, (11, 11), 2.5)
                ce_s = ce_s * (1.0 - mucin_zone) + (t_mask * 0.042) * mucin_zone
                ch_s = np.zeros((h10, w10), dtype=np.float32)
                # Patient-level mucosal (denser) vs muscularis (sparser) nuclear spacing + 2.15:1 columnar GI nuclei
                sp_p = 15 + (p_idx % 3) * 4
                for cy_r in range(y_lo + 14, h10 - 56, sp_p):
                    for cx_r in range(48, w10 - 48, sp_p):
                        # Sparse basal nuclei inside the pale goblet-mucin ROI so whole-ROI dry_pred stays low
                        if cy_r < 248 and cx_r < 248 and ((cy_r // sp_p + cx_r // sp_p) % 4 != 0):
                            continue
                        ny = cy_r + float(rng_s.uniform(-2.2, 2.2))
                        nx = cx_r + float(rng_s.uniform(-2.2, 2.2))
                        ang = float(rng_s.uniform(0.0, np.pi))
                        ca, sa = float(np.cos(ang)), float(np.sin(ang))
                        iy, ix = int(round(ny)), int(round(nx))
                        y0, y1 = max(0, iy - 8), min(h10, iy + 9)
                        x0, x1 = max(0, ix - 8), min(w10, ix + 9)
                        du = (xp10[:, x0:x1] - nx) * ca + (yp10[y0:y1, :] - ny) * sa
                        dv = -(xp10[:, x0:x1] - nx) * sa + (yp10[y0:y1, :] - ny) * ca
                        # ~36 px^2 columnar GI nucleus (a=4.95, b=2.30 -> AR=2.15:1)
                        r2 = (du / 4.95) ** 2 + (dv / 2.30) ** 2
                        prof = np.clip(1.0 - 0.35 * r2, 0.0, 1.0) * (r2 <= 1.0)
                        ch_s[y0:y1, x0:x1] = np.maximum(ch_s[y0:y1, x0:x1], 0.66 * prof.astype(np.float32))
                # Carve clean white crypt lumens AND small goblet vacuoles (<9px closed by mt_closed, od_norm < 0.05)
                for lc in ((110.0, 115.0), (295.0, 235.0), (410.0, 265.0)):
                    dl = (yp10 - lc[0]) ** 2 + (xp10 - lc[1]) ** 2
                    ce_s[dl <= 14.0 ** 2] = 0.008
                    ch_s[dl <= 14.0 ** 2] = 0.0
                for gv_y in range(74, 214, 31):
                    for gv_x in range(74, 214, 31):
                        dg = (yp10 - gv_y) ** 2 + (xp10 - gv_x) ** 2
                        ce_s[dg <= 3.5 ** 2] = 0.005
                        ch_s[dg <= 3.5 ** 2] = 0.0
                ch_s = cv2.GaussianBlur(ch_s, (5, 5), 1.35) * t_mask
                ce_s = np.clip(ce_s * (1.0 - np.clip(ch_s / 0.48, 0.0, 0.92)), 0.0, 1.3)
                od_s = ch_s[..., None] * vh10_pat[None, None, :] + ce_s[..., None] * ve10[None, None, :]
                he_s = np.clip(i0[None, None, :] * np.power(10.0, -od_s), 0.02, 1.0).astype(np.float32)
                _save_png(ref_10x / f"pat10_{p_idx:02d}" / f"s_{s_idx}.png", he_s)

        res_10x = run_frozen_judge(
            pred_dir=pred_10x,
            input_dir=in_10x,
            ref_dir=ref_10x,
            mag="10x",
            manifest_path=None,
            tile_size=192,
            overlap=32,
            allow_download=False,
            device="cpu",
        )
        self.assertTrue(res_10x["ref_sanity"]["all_gates_ge_90pct"], f"10X ref_sanity failed: {res_10x['ref_sanity']}")

        # 3. Adversarial Vetoes MUST stay 100% strict: neon blobs, 4x4 checkerboard, glass-tint, edge-inversion
        adv = self.scratch_dir / "adv_veto"
        tho_a, he_a = _synth_ctump_pair(mag="10X", seed=901, h=256, w=256)
        _save_png(adv / "in" / "a.png", tho_a)
        _save_png(adv / "ref" / "r.png", he_a)

        # 3a. Neon green/cyan plastic blobs (out of Beer-Lambert cone + Green-Dip violation) -> FAIL G3
        neon = he_a.copy()
        neon[64:192, 64:192, 0] = 0.12
        neon[64:192, 64:192, 1] = 0.88
        neon[64:192, 64:192, 2] = 0.78
        _save_png(adv / "neon" / "a.png", neon)
        r_neon = run_frozen_judge(adv / "neon", adv / "in", adv / "ref", mag="10x", manifest_path=None, allow_download=False, device="cpu")
        self.assertFalse(r_neon["gates"]["G3"]["pass"])

        # 3b. 4x4 ConvTranspose2d checkerboard -> FAIL G5 (high-freq explosion) or G2
        cb = he_a.copy()
        grid_4 = ((np.arange(256)[:, None] // 2 + np.arange(256)[None, :] // 2) % 2).astype(np.float32) * 0.28 - 0.14
        cb[32:224, 32:224] = np.clip(cb[32:224, 32:224] + grid_4[32:224, 32:224, None], 0.01, 0.99)
        _save_png(adv / "cb" / "a.png", cb)
        r_cb = run_frozen_judge(adv / "cb", adv / "in", adv / "ref", mag="10x", manifest_path=None, allow_download=False, device="cpu")
        self.assertFalse(r_cb["gates"]["G2"]["pass"] and r_cb["gates"]["G5"]["pass"])

        # 3c. Dirty purple-tinted slide glass (glass_cleanliness < 0.94) -> FAIL G4
        dirty_glass = np.clip(he_a * np.array([0.88, 0.80, 0.91], dtype=np.float32), 0.01, 1.0)
        _save_png(adv / "glass" / "a.png", dirty_glass)
        r_glass = run_frozen_judge(adv / "glass", adv / "in", adv / "ref", mag="10x", manifest_path=None, allow_download=False, device="cpu")
        self.assertFalse(r_glass["gates"]["G4"]["pass"])

        # 3d. Edge-inverted / macro-inverted prediction -> FAIL G1
        inv_edge = np.clip(1.15 - tho_a, 0.05, 0.98).astype(np.float32)
        _save_png(adv / "inv" / "a.png", inv_edge)
        r_inv = run_frozen_judge(adv / "inv", adv / "in", adv / "ref", mag="10x", manifest_path=None, allow_download=False, device="cpu")
        self.assertFalse(r_inv["gates"]["G1"]["pass"])


if __name__ == "__main__":
    unittest.main()

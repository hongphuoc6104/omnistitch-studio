"""Pre-flight verification suite for WiSE-FT, Master Clinical Gate, and 51.84 MP WSI Streaming.

Covers production invariants audited in ``OPUS3_WISEFT_AND_GATE_PREFLIGHT_AUDIT.md``:
1. ``wise_ft_soup.py``: exhaustive 142-key stage classification on 9-block antialiased
   ``ResnetGenerator``, ``num_batches_tracked`` ``torch.int64`` scalar preservation,
   positive ``running_var`` floor under task-vector extrapolation, exact even-batch
   SWA-BN CMA equivalence to single-batch population stats, and staged/synthetic
   checkpoint pre-flight integrity.
2. ``wsi_stain_cli.py``: exact ``3840x2160 -> 9600x5400`` (``51.84 MP``) 2.5x SR
   parity-locked tile schedule (``8x13 = 104`` even-start tiles, ``0`` overhang, exact
   1D Partition-of-Unity ``== 1.0``), ``ConvNeXtLIIFSR25xGenerator`` (standalone and
   with ``attach_frozen_4x_base``) Zero-RCE safe-loader + ``stain_wsi_streaming`` E2E,
   and workspace symlink/traversal containment.
3. ``suite_gate_runner.py``: paired directory stem alignment & synchronized subsampling,
   patient-clustered ``ΔKID`` U-statistic & baseline alignment checks, strict fail-closed
   enforcement for missing required tracks/pillars/CMCC-v3, and workspace containment.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_he_cut_downstream_parity import _make_gi_mucosa_phantom  # noqa: E402
from tools.vs_methods.he_cut.cross_mag_color import export_cmcc_webgl2_profile_json  # noqa: E402
from tools.vs_methods.he_cut.distill_realtime import MicroHEWebGPU  # noqa: E402
from tools.vs_methods.he_cut.downstream_parity import VERDICT_PASS, VERDICT_REFINE  # noqa: E402
from tools.vs_methods.he_cut.infer import load_generator, make_1d_blend_weights  # noqa: E402
from tools.vs_methods.he_cut.model_profiler import export_safe_state_dict  # noqa: E402
from tools.vs_methods.he_cut.networks import ResnetGenerator  # noqa: E402
from tools.vs_methods.he_cut.sr_net import build_sr_generator  # noqa: E402
from tools.vs_methods.he_cut.suite_gate_runner import (  # noqa: E402
    _iter_aligned_paired_sources,
    _load_feature_array,
    _patient_cluster_paired_kid_delta_ci,
    evaluate_single_track,
    evaluate_track_tournament_kid,
    run_clinical_suite_gate,
)
from tools.vs_methods.he_cut.tournament import patient_cluster_kid_ci  # noqa: E402
from tools.vs_methods.he_cut.wise_ft_soup import (  # noqa: E402
    STAGE_NAMES,
    _tiles_u8_to_m11_tensor,
    build_resnet_stage_map,
    classify_resnet_generator_stage,
    compute_basin_connectivity_stats,
    interpolate_state_dicts_wise_ft,
    main as wise_ft_main,
    recalibrate_batchnorm_stats,
    save_wise_ft_checkpoint,
    score_virtual_he_tiles_forensic,
)
from tools.vs_methods.he_cut.wsi_stain_cli import (  # noqa: E402
    WSIModelRunner,
    _compute_wsi_trust_summary_streaming,
    _resolve_contained_path,
    compute_tile_starts_aligned,
    main as wsi_cli_main,
    stain_wsi_streaming,
    write_wsi_image_streaming,
)


def _make_varied_tiles(n: int = 8, side: int = 48, seed: int = 101) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    tiles: list[np.ndarray] = []
    for k in range(n):
        base = np.full((side, side, 3), [120 + 12 * (k % 5), 95 + 10 * (k % 4), 140 + 8 * (k % 6)], dtype=np.float32)
        base += rng.normal(0.0, 6.0, size=(side, side, 3)).astype(np.float32)
        tiles.append(np.clip(np.rint(base), 0.0, 255.0).astype(np.uint8))
    return tiles


class TestWiSEFTAndGatePreflight(unittest.TestCase):
    def test_wiseft_resnet9_stage_map_completeness_nbt_int64_and_swabn_even_batch_exactness(self) -> None:
        torch.manual_seed(31)
        g0 = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        sd0 = {k: v.detach().clone() for k, v in g0.state_dict().items()}
        self.assertEqual(len(sd0), 142)

        # Every single module with parameters/buffers in 9-block antialiased ResnetGenerator
        # must map accurately to its true semantic stage (0 misclassifications).
        stage_hits = {s: 0 for s in STAGE_NAMES}
        for idx, mod in enumerate(g0.model):
            mod_keys = [k for k in sd0 if k.startswith(f"model.{idx}.")]
            if not mod_keys:
                continue
            mod_cls = type(mod).__name__
            if idx < g0._res_start:
                expected_stage = "encoder"
            elif idx < g0._res_start + 4:
                expected_stage = "res_early"
            elif idx < g0._res_start + 9:
                expected_stage = "res_late"
            elif mod_cls == "UpBlock":
                expected_stage = "decoder"
            else:
                expected_stage = "head"
            for mk in mod_keys:
                got = classify_resnet_generator_stage(mk)
                self.assertEqual(got, expected_stage, msg=f"Key {mk} ({mod_cls}) mapped to {got}, expected {expected_stage}")
                stage_hits[got] += 1
        for st in STAGE_NAMES:
            self.assertGreater(stage_hits[st], 0, msg=f"Stage {st} had zero keys")

        # Same-dtype int64 num_batches_tracked preservation + positive running_var floor
        sd_a = {k: v.clone() for k, v in sd0.items()}
        sd_b = {k: v.clone() for k, v in sd0.items()}
        for k, v in sd0.items():
            if v.is_floating_point() and not k.endswith(".filt"):
                sd_a[k] = v + 0.02 * torch.randn_like(v)
                sd_b[k] = v + 0.02 * torch.randn_like(v)
                if k.endswith("running_var"):
                    sd_a[k] = sd_a[k].abs().clamp(min=0.05)
                    sd_b[k] = sd_b[k].abs().clamp(min=0.05)
            elif k.endswith("num_batches_tracked"):
                sd_a[k] = torch.tensor(20000, dtype=torch.int64)
                sd_b[k] = torch.tensor(42500, dtype=torch.int64)

        basin = compute_basin_connectivity_stats(sd_a, sd_b, sd_base=sd0)
        self.assertGreater(basin["weight_cosine"], 0.90)
        self.assertEqual(set(basin["stages"].keys()), set(STAGE_NAMES))

        sd_mix = interpolate_state_dicts_wise_ft(
            sd_a,
            sd_b,
            sd_base=sd0,
            task_weights={
                "encoder": (0.95, 0.10),
                "res_early": (0.90, 0.15),
                "res_late": (0.65, 0.65),
                "decoder": (0.25, 0.95),
                "head": (0.20, 1.00),
            },
        )
        nbt_keys = [k for k in sd_mix if k.endswith("num_batches_tracked")]
        self.assertEqual(len(nbt_keys), 23)
        for k in nbt_keys:
            self.assertEqual(sd_mix[k].dtype, torch.int64)
            self.assertEqual(sd_mix[k].ndim, 0)
            self.assertEqual(int(sd_mix[k].item()), 42500)
        for k, v in sd_mix.items():
            if v.is_floating_point():
                self.assertTrue(bool(torch.isfinite(v).all().item()), msg=f"Non-finite tensor: {k}")
            if k.endswith("running_var"):
                self.assertGreaterEqual(float(v.min().item()), 1e-5)

        # Even-batch SWA-BN CMA (N % batch_size == 0) must match single-batch population mean exactly
        tiles = _make_varied_tiles(n=8, side=48, seed=103)
        g_single = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        g_mini = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
        g_single.load_state_dict(sd_mix, strict=True)
        g_mini.load_state_dict(sd_mix, strict=True)

        recalibrate_batchnorm_stats(g_single, tiles, batch_size=8, device=torch.device("cpu"))
        recalibrate_batchnorm_stats(g_mini, tiles, batch_size=4, device=torch.device("cpu"))
        self.assertFalse(g_mini.training)
        mean_diff = float((g_single.model[2].running_mean - g_mini.model[2].running_mean).abs().max().item())
        self.assertLess(mean_diff, 1e-5)

    def test_wsi_stain_cli_51mp_9600x5400_schedule_pou_and_sr_safe_loader_e2e(self) -> None:
        # 1) Exact 3840x2160 -> 9600x5400 (51.84 MP) 2.5x SR tile schedule & 1D Partition-of-Unity
        h_in, w_in = 2160, 3840
        scale = 2.5
        h_out, w_out = int(round(h_in * scale)), int(round(w_in * scale))
        self.assertEqual((h_out, w_out), (5400, 9600))

        y_starts = compute_tile_starts_aligned(h_in, 384, 96, align_multiple=2)
        x_starts = compute_tile_starts_aligned(w_in, 384, 96, align_multiple=2)
        self.assertEqual(len(y_starts), 8)
        self.assertEqual(len(x_starts), 13)
        self.assertEqual(len(y_starts) * len(x_starts), 104)
        self.assertTrue(all(y % 2 == 0 for y in y_starts))
        self.assertTrue(all(x % 2 == 0 for x in x_starts))
        self.assertEqual(y_starts[-1] + 384, h_in)
        self.assertEqual(x_starts[-1] + 384, w_in)

        # Verify 1D blend coverage (min >= 1.0, zero gaps) & normalized Partition-of-Unity without allocating 51.84 MP RAM
        for axis_name, starts, out_len, max_wsum in (
            ("Y", y_starts, h_out, 1.05),   # trailing tiles [1440, 1728, 1776] have 113-px 3-way overlap (acc/wsum normalized)
            ("X", x_starts, w_out, 1.0001), # exact 2-way Partition-of-Unity across all 9600 cols
        ):
            spans = [(int(round(s * scale)), min(out_len, int(round((s + 384) * scale)))) for s in starts]
            wsum_1d = np.zeros(out_len, dtype=np.float64)
            w_tiles: list[tuple[int, int, np.ndarray]] = []
            for idx, (o0, o1) in enumerate(spans):
                prev_end = spans[idx - 1][1] if idx > 0 else None
                next_start = spans[idx + 1][0] if (idx + 1 < len(spans)) else None
                w1d = make_1d_blend_weights(o1 - o0, prev_end, next_start, o0, mode="cosine").astype(np.float64)
                wsum_1d[o0:o1] += w1d
                w_tiles.append((o0, o1, w1d))
            self.assertAlmostEqual(float(wsum_1d.min()), 1.0, places=5, msg=f"{axis_name} uncovered gap")
            self.assertLessEqual(float(wsum_1d.max()), max_wsum, msg=f"{axis_name} excessive weight pileup")
            # After acc/wsum normalization, weights must form an exact 1.000000 convex partition everywhere
            norm_sum = np.zeros(out_len, dtype=np.float64)
            for o0, o1, w1d in w_tiles:
                norm_sum[o0:o1] += w1d / wsum_1d[o0:o1]
            self.assertAlmostEqual(float(norm_sum.min()), 1.0, places=6)
            self.assertAlmostEqual(float(norm_sum.max()), 1.0, places=6)

        # 2) ConvNeXt-LIIF 2.5x (with attached frozen 4X ResNet base) Zero-RCE safe export -> WSIModelRunner -> E2E
        with tempfile.TemporaryDirectory(prefix="test_pf_wsi_") as td:
            root = Path(td).resolve()
            sr_net = build_sr_generator("convnext_liif_25x", ngf=16, n_blocks=2, scale=2.5, use_base_head=True)
            base_4x = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
            sr_net.attach_frozen_4x_base(base_4x)

            safe_p = root / "sr_v32.safe.pth"
            manifest = export_safe_state_dict(sr_net, safe_p)
            self.assertEqual(manifest["metadata"]["arch"], "convnext_liif_25x")
            self.assertTrue(manifest["metadata"]["has_frozen_4x_base"])
            self.assertEqual(float(manifest["metadata"]["scale"]), 2.5)

            runner = WSIModelRunner.from_path(safe_p, device="cpu", workspace_root=root, amp=False)
            self.assertAlmostEqual(runner.scale, 2.5, places=6)

            inp = np.full((80, 120, 3), 172, dtype=np.uint8)
            stained, meta = stain_wsi_streaming(
                runner,
                inp,
                mag="4X",
                tile_in=64,
                overlap_in=16,
                batch_size=2,
                dust_lock=400,
                compute_trust=True,
            )
            self.assertEqual(stained.shape, (200, 300, 3))
            self.assertEqual(stained.dtype, np.uint8)
            self.assertEqual(meta["dust_lock_area"], 2500)
            self.assertEqual(meta["dust_lock_area_input_mag"], 400)
            self.assertEqual(meta["align_multiple"], 2)

            # Workspace containment blocks escaping path and relative symlink
            outside = root.parent / "escape_outside.png"
            with self.assertRaisesRegex(ValueError, "escapes workspace_root"):
                _resolve_contained_path(outside, workspace_root=root, allowed_exts=[".png"])
            real_img = root / "ok.png"
            real_img.write_bytes(b"png")
            sym_img = root / "sym.png"
            sym_img.symlink_to(real_img)
            with self.assertRaisesRegex(ValueError, "Symlink"):
                _resolve_contained_path(sym_img, workspace_root=root, reject_symlinks=True, allowed_exts=[".png"])

    def test_suite_gate_runner_paired_dirs_cluster_delta_and_fail_closed_guards(self) -> None:
        im_a = _make_gi_mucosa_phantom(96, 96, mag="10X", seed=401)
        im_b = _make_gi_mucosa_phantom(96, 96, mag="10X", seed=402)
        im_c = _make_gi_mucosa_phantom(96, 96, mag="10X", seed=403)

        # 1) Paired directory stem validation & synchronized subsampling
        with tempfile.TemporaryDirectory(prefix="test_pf_gate_") as td:
            root = Path(td).resolve()
            pdir, rdir, extra_dir = root / "pred", root / "real", root / "lr4x"
            pdir.mkdir()
            rdir.mkdir()
            extra_dir.mkdir()
            for stem, arr in (("PAT_01_001", im_a), ("PAT_02_002", im_b), ("PAT_03_003", im_c)):
                Image.fromarray(arr).save(pdir / f"{stem}.png")
                Image.fromarray(arr).save(rdir / f"{stem}.png")
                Image.fromarray(arr).save(extra_dir / f"{stem}.png")

            p_it, r_it, extras, pids_p, pids_r = _iter_aligned_paired_sources(
                pred_dir=pdir,
                real_dir=rdir,
                extra_sources={"pred_4x": (None, extra_dir, None)},
                max_images=2,
                seed=2026,
                workspace_root=root,
            )
            p_list, r_list, e_list = list(p_it), list(r_it), list(extras["pred_4x"])
            self.assertEqual(len(p_list), 2)
            self.assertEqual(len(r_list), 2)
            self.assertEqual(len(e_list), 2)
            self.assertEqual(pids_p, pids_r)
            for pa, ra, ea in zip(p_list, r_list, e_list):
                self.assertTrue(np.array_equal(pa, ra))
                self.assertTrue(np.array_equal(pa, ea))

            # Mismatched stem must fail closed immediately
            (rdir / "PAT_03_003.png").unlink()
            Image.fromarray(im_c).save(rdir / "PAT_99_999.png")
            with self.assertRaisesRegex(ValueError, "stem mismatch"):
                _iter_aligned_paired_sources(pred_dir=pdir, real_dir=rdir, workspace_root=root)

        # 2) Patient-clustered paired ΔKID for C >= 3 patients & baseline misalignment rejection
        rng = np.random.default_rng(2026)
        centers = rng.normal(size=(4, 12)) * 0.4
        rf = np.vstack([centers[i] + rng.normal(scale=0.15, size=(6, 12)) for i in range(4)])
        gf = np.vstack([centers[i] + rng.normal(scale=0.15, size=(6, 12)) for i in range(4)])
        bf = np.vstack([centers[i] + 0.90 + rng.normal(scale=0.18, size=(6, 12)) for i in range(4)])
        pids = [f"PAT_{i + 1:02d}" for i in range(4) for _ in range(6)]
        delta_res = _patient_cluster_paired_kid_delta_ci(gf, bf, rf, pids, pids, n_boot=150, seed=2026)
        self.assertLess(delta_res["delta"], 0.0)
        self.assertGreater(delta_res["std"], 0.0)
        self.assertLess(delta_res["ci_low"], delta_res["ci_high"])
        self.assertTrue(delta_res["significant_better"])

        with self.assertRaisesRegex(ValueError, "order does not match"):
            evaluate_track_tournament_kid(
                pred_feats=gf,
                real_feats=rf,
                baseline_feats=bf,
                pred_patients=pids,
                real_patients=pids,
                baseline_patients=list(reversed(pids)),
                n_boot=50,
            )

        # 3) Strict fail-closed enforcement under allow_partial_pillars=False
        rep_10x = evaluate_single_track(
            "10X",
            {"mode": "unpaired", "pred_images": [im_a, im_b], "real_images": [im_a, im_b]},
            allow_partial_pillars=False,
        )
        failed_10x = {c["metric"] for c in rep_10x["failed_checks"]}
        self.assertEqual(rep_10x["verdict"], VERDICT_REFINE)
        self.assertIn("kid_phikon_v2", failed_10x)
        self.assertIn("cp_prdc_manifold", failed_10x)

        rep_lv = evaluate_single_track(
            "LIVE_VIEW_STUDENT",
            {"mode": "paired", "pred_images": [im_a, im_b], "real_images": [im_a, im_b]},
            allow_partial_pillars=False,
        )
        failed_lv = {c["metric"] for c in rep_lv["failed_checks"]}
        self.assertEqual(rep_lv["verdict"], VERDICT_REFINE)
        self.assertIn("fp16_safe", failed_lv)
        self.assertIn("fps", failed_lv)

        verdict_missing = run_clinical_suite_gate(
            {
                "tracks": {
                    "LIVE_VIEW_STUDENT": {
                        "mode": "paired",
                        "pred_images": [im_a, im_b],
                        "real_images": [im_a, im_b],
                        "external_metrics": {"fps": 60.0, "fp16_safe": True},
                    }
                }
            },
            required_tracks=("10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT"),
            require_cross_mag=True,
        )
        self.assertEqual(verdict_missing["verdict"], VERDICT_REFINE)
        self.assertFalse(verdict_missing["unlock_clinical_studio"])
        self.assertTrue(any("CROSS_MAG_COLOR" in r for r in verdict_missing["blocking_reasons"]))
        self.assertTrue(any("10X" in r for r in verdict_missing["blocking_reasons"]))

    def test_wiseft_staged_or_synthetic_checkpoint_preflight_integrity(self) -> None:
        staged_dir = REPO_ROOT.parent / "docs_nckh" / "research" / "he_cut" / "runs" / "wiseft_4x_v52"
        staged_ckpts = sorted(staged_dir.glob("wiseft_4x_v52_*.pth")) if staged_dir.is_dir() else []

        if staged_ckpts:
            # Audit every real staged WiSE-FT 4X v5.2 candidate directly (read-only)
            self.assertGreaterEqual(len(staged_ckpts), 4)
            for ckpt_p in staged_ckpts:
                raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
                self.assertEqual(int(raw["it"]), 2500, msg=f"Unexpected it in {ckpt_p.name}")
                sd = raw["G_ema"]
                self.assertEqual(len(sd), 142, msg=f"Unexpected tensor count in {ckpt_p.name}")
                for k, v in sd.items():
                    if k.endswith("num_batches_tracked"):
                        self.assertEqual(v.dtype, torch.int64, msg=f"Non-int64 nbt in {ckpt_p.name}:{k}")
                    elif v.is_floating_point():
                        self.assertEqual(v.dtype, torch.float32, msg=f"Unexpected dtype in {ckpt_p.name}:{k}")
                        self.assertTrue(bool(torch.isfinite(v).all().item()), msg=f"Non-finite in {ckpt_p.name}:{k}")
                    if k.endswith("running_var"):
                        self.assertGreater(float(v.min().item()), 0.0, msg=f"Non-positive running_var in {ckpt_p.name}:{k}")
        else:
            # CI fallback when local research checkpoints are absent: verify full save -> load_generator cycle
            with tempfile.TemporaryDirectory(prefix="test_pf_ckpt_") as td:
                g = ResnetGenerator(ngf=8, n_blocks=9, antialias=True)
                p = save_wise_ft_checkpoint(g, Path(td) / "wiseft_syn.pth", it=2500)
                loaded = load_generator(p, torch.device("cpu"))
                self.assertIsInstance(loaded, ResnetGenerator)
                self.assertEqual(len(loaded.state_dict()), 142)

    def test_opus3_fixes_pf_sg_01_to_07_unpaired_tho_bool_stems_c2_and_fail_closed(self) -> None:
        im_a = _make_gi_mucosa_phantom(96, 96, mag="10X", seed=501)
        im_b = _make_gi_mucosa_phantom(96, 96, mag="10X", seed=502)
        im_c = _make_gi_mucosa_phantom(96, 96, mag="10X", seed=503)

        # PF-SG-01 (P0): Unpaired 10X mode MUST reject mismatched pred vs pred_tho lengths!
        with self.assertRaisesRegex(ValueError, "Paired sample count mismatch"):
            evaluate_single_track(
                "10X",
                {
                    "mode": "unpaired",
                    "pred_images": [im_a, im_b],
                    "real_images": [im_a, im_b, im_c],
                    "pred_tho_images": [im_a, im_b, im_c],
                },
                allow_partial_pillars=True,
            )

        # PF-SG-02 (P0): JSON string "false" for fp16_safe MUST fail closed!
        rep_str_false = evaluate_single_track(
            "LIVE_VIEW_STUDENT",
            {
                "mode": "paired",
                "pred_images": [im_a, im_b],
                "real_images": [im_a, im_b],
                "external_metrics": {"fps": 60.0, "fp16_safe": "false"},
            },
            allow_partial_pillars=True,
        )
        self.assertEqual(rep_str_false["verdict"], VERDICT_REFINE)
        fp16_chk = [c for c in rep_str_false["checks"] if c["metric"] == "fp16_safe"][0]
        self.assertFalse(fp16_chk["passed"])

        # PF-SG-03 (P1): Dotted stems with different extensions pair cleanly; duplicate stems rejected!
        with tempfile.TemporaryDirectory(prefix="test_pf_sg03_") as td:
            root = Path(td).resolve()
            pdir, rdir = root / "p", root / "r"
            pdir.mkdir()
            rdir.mkdir()
            Image.fromarray(im_a).save(pdir / "case1.bmp")
            Image.fromarray(im_b).save(pdir / "case1.c.png")
            Image.fromarray(im_a).save(rdir / "case1.png")
            Image.fromarray(im_b).save(rdir / "case1.c.png")
            pi, ri, _, _, _ = _iter_aligned_paired_sources(pred_dir=pdir, real_dir=rdir, workspace_root=root)
            for x, y in zip(pi, ri):
                self.assertTrue(np.array_equal(x, y))

            # Duplicate stem across extensions MUST raise ValueError
            Image.fromarray(im_c).save(pdir / "case1.jpg")
            Image.fromarray(im_c).save(rdir / "case1.tif")
            with self.assertRaisesRegex(ValueError, "Duplicate image stems"):
                _iter_aligned_paired_sources(pred_dir=pdir, real_dir=rdir, workspace_root=root)

        # PF-SG-04 (P1): pred_image_patients sliced with sampled idxs under max_images > 0 (and wrong len rejected)
        imgs6 = [im_a, im_b, im_c, im_a, im_b, im_c]
        pids6 = ["PAT_01", "PAT_01", "PAT_02", "PAT_02", "PAT_03", "PAT_03"]
        rep_sub = evaluate_single_track(
            "10X",
            {
                "mode": "unpaired",
                "pred_images": imgs6,
                "real_images": imgs6,
                "pred_image_patients": pids6,
                "real_image_patients": pids6,
            },
            default_max_images=3,
            allow_partial_pillars=True,
        )
        self.assertEqual(rep_sub["n_pred"], 3)
        with self.assertRaisesRegex(ValueError, "pred_image_patients length"):
            evaluate_single_track(
                "10X",
                {"mode": "unpaired", "pred_images": imgs6, "real_images": imgs6, "pred_image_patients": ["P1", "P2"]},
                default_max_images=3,
                allow_partial_pillars=True,
            )

        # PF-SG-05 (P1): C=2 paired_domains=True & disjoint patient ID sets MUST raise ValueError
        rng = np.random.default_rng(7)
        f1 = rng.normal(size=(8, 8))
        f2 = rng.normal(size=(8, 8))
        fb = rng.normal(size=(8, 8)) + 0.5
        p_c2 = ["PAT_01"] * 4 + ["PAT_02"] * 4
        with self.assertRaisesRegex(ValueError, ">= 3 shared patients"):
            _patient_cluster_paired_kid_delta_ci(f1, fb, f2, p_c2, p_c2, n_boot=50, paired_domains=True)
        with self.assertRaisesRegex(ValueError, ">= 3 shared patients"):
            patient_cluster_kid_ci(torch.from_numpy(f1), torch.from_numpy(f2), p_c2, p_c2, n_boot=50, paired_domains=True)
        p_disj_a = [f"PAT_{i:02d}" for i in range(1, 5) for _ in range(2)]
        p_disj_b = [f"PAT_{i:02d}" for i in range(5, 9) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "identical patient ID sets"):
            _patient_cluster_paired_kid_delta_ci(f1, fb, f2, p_disj_a, p_disj_b, n_boot=50, paired_domains=True)
        with self.assertRaisesRegex(ValueError, "identical patient ID sets"):
            patient_cluster_kid_ci(torch.from_numpy(f1), torch.from_numpy(f2), p_disj_a, p_disj_b, n_boot=50, paired_domains=True)

        # PF-SG-06 & PF-SG-07: SR fail-closed, strict RFC-8259 JSON on NaN fps, alias dedup, NaN feature rejection
        rep_sr_skip = evaluate_single_track(
            "SR_25X",
            {"mode": "paired", "run_sr_metrics": False, "pred_images": [im_a, im_b], "real_images": [im_a, im_b]},
            allow_partial_pillars=False,
        )
        self.assertEqual(rep_sr_skip["verdict"], VERDICT_REFINE)
        self.assertIn("frc_sr_band_auc", {c["metric"] for c in rep_sr_skip["failed_checks"]})

        verdict_dedup = run_clinical_suite_gate(
            {
                "tracks": {
                    "LIVE_VIEW_STUDENT": {
                        "mode": "paired",
                        "pred_images": [im_a, im_b],
                        "real_images": [im_a, im_b],
                        "external_metrics": {"fps": float("nan"), "fp16_safe": True},
                    }
                }
            },
            required_tracks=("LIVE_VIEW_STUDENT", "live_view", "student"),
            require_cross_mag=False,
            allow_partial_pillars=False,
        )
        self.assertEqual(verdict_dedup["tracks_total"], 1)
        self.assertEqual(verdict_dedup["verdict"], VERDICT_REFINE)
        # Strict JSON serialization without NaN must succeed
        dumped = json.dumps(verdict_dedup, allow_nan=False)
        self.assertIn("NEEDS_WAVE5_REFINEMENT", dumped)

        bad_feats = np.ones((4, 4), dtype=np.float64)
        bad_feats[1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            _load_feature_array(bad_feats)

    def test_opus3_fixes_pf_wsi_00_to_05_raw_pth_arch_10x_cmcc_overhang_folds_and_abs_symlink(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_pf_wsi_fixes_") as td:
            root = Path(td).resolve()

            # PF-WSI-00: Raw .pth path exported via export_safe_state_dict auto-infers arch -> loads cleanly!
            g_raw = ResnetGenerator(ngf=8, n_blocks=2, antialias=True).eval()
            raw_pth = root / "raw_resnet.pth"
            torch.save({"G_ema": g_raw.state_dict(), "it": 1000}, str(raw_pth))
            safe_p = root / "from_raw.safe.pth"
            mf = export_safe_state_dict(raw_pth, safe_p)
            self.assertEqual(mf["metadata"]["arch"], "resnet_he_cut")
            self.assertEqual(mf["metadata"]["n_blocks"], 2)
            runner_raw = WSIModelRunner.from_path(safe_p, device="cpu", workspace_root=root, amp=False)
            self.assertAlmostEqual(runner_raw.scale, 1.0, places=6)

            # PF-WSI-01: --mag 10X --cmcc-profile MUST NOT apply u_W_4x_mat3 onto 10X tissue!
            stu = MicroHEWebGPU(gate_mode="glu").eval()
            safe_stu = root / "stu.safe.pth"
            export_safe_state_dict(stu, safe_stu, deploy_fuse_if_supported=True)
            W_big_4x = np.zeros((18, 3), dtype=np.float64)
            W_big_4x[0:3, :] = np.array([[0.35, -0.25, 0.0], [0.0, 0.30, -0.20], [-0.15, 0.0, 0.35]])
            cmcc_p = root / "cmcc.json"
            export_cmcc_webgl2_profile_json(W_big_4x, out_path=cmcc_p)

            img_10x = np.full((64, 64, 3), [150, 120, 160], dtype=np.uint8)
            in_tif = root / "in_10x.png"
            Image.fromarray(img_10x).save(in_tif)
            out_a = root / "out_porc_only.png"
            out_b = root / "out_with_cmcc_10x.png"
            wsi_cli_main(["--model", str(safe_stu), "--mag", "10X", "--input", str(in_tif), "--out", str(out_a), "--cmcc-porcelain", "1", "--dust-lock", "0", "--device", "cpu", "--amp", "0", "--workspace-root", str(root)])
            wsi_cli_main(["--model", str(safe_stu), "--mag", "10X", "--input", str(in_tif), "--out", str(out_b), "--cmcc-profile", str(cmcc_p), "--dust-lock", "0", "--device", "cpu", "--amp", "0", "--workspace-root", str(root)])
            arr_a = np.array(Image.open(out_a))
            arr_b = np.array(Image.open(out_b))
            self.assertEqual(int(np.max(np.abs(arr_a.astype(np.int16) - arr_b.astype(np.int16)))), 0)

            # PF-WSI-02 & PF-WSI-03: Odd-size reflect overhang filled & disconnected dark fold NOT punched in streaming mode!
            class _EchoNoBlackCheck(nn.Module):
                scale = 1.0

                def __init__(self) -> None:
                    super().__init__()
                    self.min_seen = 1.0
                    self.dummy = nn.Parameter(torch.zeros(1))

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    x01 = (x + 1.0) * 0.5
                    self.min_seen = min(self.min_seen, float(x01.min().item()))
                    return x

            # Large-mode streaming (max_ram_pixels=1000 < 256*256 -> exact_ext_in=None)
            img_fold = np.full((256, 256, 3), [170, 172, 168], dtype=np.uint8)
            img_fold[:, :16] = 0          # true exterior black border on left
            img_fold[110:134, 28:48] = 2  # disconnected interior dark tissue fold just 12 px from border!
            echo_runner = WSIModelRunner.from_module(_EchoNoBlackCheck().eval(), device="cpu", amp=False)
            out_fold, _ = stain_wsi_streaming(
                echo_runner,
                img_fold,
                mag="4X",
                tile_in=128,
                overlap_in=16,
                fill_black_border=True,
                exterior_output="black",
                dust_lock=0,
                max_ram_pixels=1000,
                compute_trust=False,
            )
            # Outer left wedge restored black (0), disconnected interior dark fold 12 px inside MUST NOT be punched to 0!
            self.assertEqual(int(out_fold[:, :14].max()), 0)
            self.assertGreater(int(out_fold[115:129, 32:44].min()), 0, msg="PF-WSI-03 punched disconnected dark fold!")

            # PF-WSI-04: Absolute path with sym_dir/.. MUST be rejected!
            real_dir = root / "real_dir"
            real_dir.mkdir()
            ok_png = real_dir / "ok.png"
            ok_png.write_bytes(b"png")
            sym_dir = root / "sym_dir"
            sym_dir.symlink_to(real_dir)
            abs_sneaky = Path(str(root) + "/sym_dir/../real_dir/ok.png")
            with self.assertRaisesRegex(ValueError, "Symlink"):
                _resolve_contained_path(abs_sneaky, workspace_root=root, reject_symlinks=True, allowed_exts=[".png"])

            # PF-WSI-05: Float32 [0, 1] -> PNG scales to uint8 properly (not pitch-black 0!), and 2.5x SR Trust ROI even-aligned
            f32_img = np.full((32, 32, 3), 0.75, dtype=np.float32)
            out_f32_png = root / "f32_out.png"
            write_wsi_image_streaming(f32_img, out_f32_png)
            back_u8 = np.array(Image.open(out_f32_png))
            self.assertGreaterEqual(int(back_u8.min()), 190)

            dummy_in = np.full((2160, 3840, 3), 170, dtype=np.uint8)
            dummy_out = np.full((5400, 9600, 3), 210, dtype=np.uint8)
            tsum = _compute_wsi_trust_summary_streaming(dummy_in, dummy_out, mag="4X", max_dust_area=400, max_eval_side=1024)
            self.assertEqual(tsum["trust_eval_mode"], "center_roi_408x408")

    def test_opus3_fixes_pf_wf_01_to_05_dynamic_stages_sample_weighted_swabn_rollback_and_clean_meta(self) -> None:
        # PF-WF-01: Dynamic stage map works on antialias=False AND n_blocks=6; save -> load_generator works on n_blocks=6
        for aa, nb in ((False, 9), (True, 6)):
            g = ResnetGenerator(ngf=8, n_blocks=nb, antialias=aa)
            sd = g.state_dict()
            smap = build_resnet_stage_map(sd.keys())
            for idx, mod in enumerate(g.model):
                mks = [k for k in sd if k.startswith(f"model.{idx}.")]
                if not mks:
                    continue
                cls_name = type(mod).__name__
                if idx < g._res_start:
                    exp = "encoder"
                elif idx < g._res_start + (nb // 2):
                    exp = "res_early"
                elif idx < g._res_start + nb:
                    exp = "res_late"
                elif cls_name == "UpBlock":
                    exp = "decoder"
                else:
                    exp = "head"
                for k in mks:
                    self.assertEqual(classify_resnet_generator_stage(k, stage_map=smap), exp)

        with tempfile.TemporaryDirectory(prefix="test_pf_wf_fixes_") as td:
            root = Path(td).resolve()
            g6 = ResnetGenerator(ngf=8, n_blocks=6, antialias=True)
            p6 = save_wise_ft_checkpoint(
                g6,
                root / "g6.pth",
                it=2500,
                template_meta={"G": {"stale": 1}, "D": {"stale": 2}, "opt_G": {"stale": 3}, "best_kid": 0.99},
            )
            raw6 = torch.load(str(p6), map_location="cpu", weights_only=True)
            # PF-WF-04: Zero stale G/D/opt_G/best_kid keys leaked!
            for forbidden in ("G", "D", "opt_G", "best_kid"):
                self.assertNotIn(forbidden, raw6)
            self.assertEqual(raw6["args"]["n_blocks"], 6)
            loaded6 = load_generator(p6, torch.device("cpu"))
            self.assertEqual(loaded6.n_blocks, 6)

            # PF-WF-05: CLI --name-prefix emits custom prefix (e.g. wiseft_10x_v52)
            pa = save_wise_ft_checkpoint(g6, root / "a.pth", it=3000)
            pb = save_wise_ft_checkpoint(g6, root / "b.pth", it=3000)
            out10 = root / "out10"
            res10 = wise_ft_main(
                ["--ckpt-a", str(pa), "--ckpt-b", str(pb), "--recal-bn-samples", "0", "--name-prefix", "wiseft_10x_v52", "--out-dir", str(out10), "--workspace-root", str(root)]
            )
            self.assertTrue(all(k.startswith("wiseft_10x_v52_") for k in res10["candidates"]))

        # PF-WF-02: Unequal trailing batch (17 tiles, bs=16 vs exact bs=17) exact sample-weighted CMA + rollback on error
        torch.manual_seed(77)
        dark_tile = np.full((32, 32, 3), 30, dtype=np.uint8)
        white_tile = np.full((32, 32, 3), 240, dtype=np.uint8)
        tiles_17 = [dark_tile] * 16 + [white_tile]
        g_ref = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        g_unbal = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        g_unbal.load_state_dict(g_ref.state_dict())

        recalibrate_batchnorm_stats(g_ref, tiles_17, batch_size=17, device=torch.device("cpu"))
        recalibrate_batchnorm_stats(g_unbal, tiles_17, batch_size=16, device=torch.device("cpu"))
        rm_diff = float((g_ref.model[2].running_mean - g_unbal.model[2].running_mean).abs().max().item())
        self.assertLess(rm_diff, 1e-4, msg=f"PF-WF-02 trailing batch bias not fixed: diff={rm_diff}")

        # Rollback check when mid-pass error occurs
        g_rb = ResnetGenerator(ngf=8, n_blocks=2, antialias=True)
        g_rb.model[2].running_mean.fill_(3.14)
        bad_tiles = [dark_tile, np.zeros((16, 16, 3), dtype=np.uint8)]
        with self.assertRaises(ValueError):
            recalibrate_batchnorm_stats(g_rb, bad_tiles, batch_size=2, device=torch.device("cpu"))
        self.assertAlmostEqual(float(g_rb.model[2].running_mean[0].item()), 3.14, places=5)

        # PF-WF-03: int64 nbt with float32 partner, partial alpha dict, NaN rejection, float [0,1] tile conversion
        sd_a = {k: v.clone() for k, v in g_ref.state_dict().items()}
        sd_b = {k: v.clone() for k, v in g_ref.state_dict().items()}
        sd_b["model.2.num_batches_tracked"] = torch.tensor(500.0, dtype=torch.float32)
        sd_mix = interpolate_state_dicts_wise_ft(sd_a, sd_b, alpha={"decoder": 0.9})
        self.assertEqual(sd_mix["model.2.num_batches_tracked"].dtype, torch.int64)

        sd_b["model.1.weight"][0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            interpolate_state_dicts_wise_ft(sd_a, sd_b, alpha=0.5)

        f01_t = _tiles_u8_to_m11_tensor([np.full((16, 16, 3), 0.75, dtype=np.float32)])
        self.assertAlmostEqual(float(f01_t.mean().item()), 0.5, places=5)

        # PF-WF-05: score_virtual_he_tiles_forensic fails closed when pred glass is NaN vs finite ref glass
        dark_only = [np.full((64, 64, 3), 40, dtype=np.uint8)]
        sc = score_virtual_he_tiles_forensic(dark_only, ref_lap_median=1.0, ref_glass_luma_median=0.72)
        self.assertFalse(sc["safety_pass_est"])


if __name__ == "__main__":
    unittest.main()

"""CPU unit and synthetic E2E tests for the HE-CUT A/B tournament harness.

Covers:
1. RunRegistry defaults (HE-CUT baseline, CUT+aux-10X->4X, ASP-LF-CUT, UNSB, RegGAN-CUT),
   extra-suspect registration, Drive path contract, JSON round-trip, and Stage-1 job export.
2. FrozenValBank sealed-test guard (rejects test splits) and deterministic RAW val loading.
3. Unbiased polynomial KID + 95% bootstrap CI determinism and separation.
4. Independent TournamentScorer on tiny fake checkpoints (ResnetGenerator + custom loaders):
   - Verifies self-reported train metrics (eval.jsonl / checkpoint best_kid) are NEVER used.
   - Computes both Phikon-v2 and Inception KID with 95% CI, 1:1 LapVar ratio, and gray-glass
     luminance error on RAW pred vs RAW real (no white balance).
   - Verifies side-by-side 1:1 native panel PNG exact dimensions (zero resizing).
   - Verifies Stage-1 top-2 promotion and Stage-2 winner gate (non-overlapping 95% CI +
     safety gates + explicit visual check approval).
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image
import torch

from tools.vs_methods.he_cut.networks import ResnetGenerator
from tools.vs_methods.he_cut.tournament import (
    DEFAULT_DRIVE_ROOT,
    STAGE1_ITERS,
    STAGE2_ITERS,
    CandidateScore,
    FrozenValBank,
    RunRegistry,
    RunSpec,
    TournamentScorer,
    add_lit_suspects_shortlist,
    build_default_stage1_registry,
    compute_glass_artifact_fraction,
    estimate_tissue_laplacian_var,
    evaluate_stage_promotion_and_winner,
    kid_bootstrap_ci,
    register_loader,
)


def _make_synthetic_crop(
    crop: int,
    is_he: bool,
    seed: int,
    glass_val: float = 178.0,
) -> np.ndarray:
    """Create a (crop, crop, 3) uint8 synthetic crop with gray glass + textured tissue."""
    rng = np.random.default_rng(seed)
    img = np.full((crop, crop, 3), glass_val, dtype=np.float32)
    yy, xx = np.ogrid[:crop, :crop]
    tissue = ((yy - crop * 0.55) ** 2 + (xx - crop * 0.55) ** 2) <= (crop * 0.36) ** 2
    tex = rng.normal(0.0, 22.0, size=(crop, crop, 1)).astype(np.float32)
    spots = (np.sin(yy * 0.55) * np.cos(xx * 0.55))[..., None] * 18.0
    if is_he:
        base = np.array([188.0, 92.0, 168.0], dtype=np.float32)
        tissue_rgb = base + tex + spots * np.array([-0.6, -0.4, 0.3], dtype=np.float32)
    else:
        base = np.array([112.0, 114.0, 110.0], dtype=np.float32)
        tissue_rgb = base + tex + spots
    img[tissue] = tissue_rgb[tissue]
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _make_fake_val_bank(bank_dir: Path, n: int = 12, crop: int = 48) -> Path:
    """Write a tiny frozen val bank (val_tho.npy, val_he.npy, val_meta.json)."""
    bank_dir.mkdir(parents=True, exist_ok=True)
    tho = np.stack([_make_synthetic_crop(crop, is_he=False, seed=100 + i) for i in range(n)], axis=0)
    he = np.stack([_make_synthetic_crop(crop, is_he=True, seed=500 + i) for i in range(n)], axis=0)
    np.save(str(bank_dir / "val_tho.npy"), tho)
    np.save(str(bank_dir / "val_he.npy"), he)
    meta = {
        "mag": "4X",
        "split": "val",
        "crop": crop,
        "domains": {"tho": {"n": n, "patients": 5}, "he": {"n": n, "patients": 5}},
    }
    (bank_dir / "val_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bank_dir


class _FakeFeatureExtractor:
    """Deterministic lightweight CPU feature extractor (no network weights required)."""

    def __init__(self, name: str, dim: int = 16, seed: int = 7) -> None:
        self.name = name
        self.net = True  # marks extractor ready
        rng = np.random.default_rng(seed)
        self.proj = torch.from_numpy(rng.normal(0.0, 1.0, size=(6, dim)).astype(np.float32))

    @torch.no_grad()
    def __call__(self, x_m11: torch.Tensor) -> torch.Tensor:
        x = x_m11.float().clamp(-1.0, 1.0)
        mean_c = x.mean(dim=(2, 3))  # (B, 3)
        std_c = x.std(dim=(2, 3))  # (B, 3)
        stats = torch.cat([mean_c, std_c], dim=1)  # (B, 6)
        return (stats @ self.proj).double().cpu()


class TestHeCutTournament(unittest.TestCase):
    def test_default_registry_and_extra_suspect_roundtrip(self) -> None:
        reg = build_default_stage1_registry()
        runs = reg.all()
        expected_order = [
            # Wave 1
            "he_cut_4x_v1",
            "he_cut_10x_v1",
            "asp_lf_cut_4x_v1",
            "asp_lf_cut_10x_v1",
            # Wave 4 (Nyquist-clean 4X H&E stage2 polish)
            "morph_native_kaiko_4x_v4",
            # Wave 2 (Morph v2 + Projected-D v1 + UNSB)
            "morph_kaiko_4x_v2",
            "morph_free_kaiko_10x_v2",
            "morph_kaiko_10x_v1",
            "morph_asp_kaiko_4x_v2",
            "morph_free_kaiko_4x_v2",
            "morph_reg_kaiko_4x_v2",
            "proj_kaiko_cut_4x_v1",
            "asp_kaiko_cut_4x_v1",
            "proj_ctranspath_asp_10x_v1",
            "unsb_4x_v1",
            "unsb_10x_v1",
            # Wave 3
            "cut_10x_ft_4x_v1",
            "reggan_cut_4x_v1",
            "reggan_cut_10x_v1",
        ]
        self.assertEqual([r.run_id for r in runs], expected_order)
        # 11 Stage-1 candidates for 4X (+ 1 Stage-2 morph_native_kaiko_4x_v4), 7 Stage-1 candidates for 10X
        self.assertEqual(len(reg.filter(mag="4X", stage="stage1")), 11)
        self.assertEqual(len(reg.filter(mag="4X", stage="stage2")), 1)
        self.assertEqual(len(reg.filter(mag="10X", stage="stage1")), 7)
        for r in runs:
            if r.stage == "stage1":
                self.assertEqual(r.iters, STAGE1_ITERS)
                self.assertIn(r.train_iters, (50_000, STAGE2_ITERS))
                self.assertEqual(r.ckpt_name, "g_ema_025000.pth")
            else:
                self.assertEqual(r.iters, 5000)
                self.assertEqual(r.ckpt_name, "g_ema_005000.pth")
            self.assertIn(r.milestone_every, (2500, 5000))
            self.assertTrue(r.drive_dir.startswith(DEFAULT_DRIVE_ROOT + "/"))

        # Verify morph_kaiko v2/v4 flags (#253/#262/#318/#451)
        for rid in (
            "morph_native_kaiko_4x_v4",
            "morph_kaiko_4x_v2",
            "morph_asp_kaiko_4x_v2",
            "morph_reg_kaiko_4x_v2",
            "morph_free_kaiko_4x_v2",
            "morph_kaiko_10x_v1",
            "morph_free_kaiko_10x_v2",
        ):
            fl = reg.get(rid).flags
            self.assertIn("--nce-mode", fl)
            self.assertIn("deep_pool2", fl)
            self.assertIn("--proj-dual-scale", fl)
            self.assertIn("--lambda-glass", fl)
            self.assertNotIn("phikon", " ".join(fl).lower())
        self.assertIn("--he-native-only", reg.get("morph_native_kaiko_4x_v4").bank_flags)

        # Verify exact Wave 2-3 CLI flags matching train.py (#100/#109/#113) & Anti-Goodhart rule
        self.assertEqual(
            reg.get("proj_kaiko_cut_4x_v1").flags,
            ["--d-type", "both", "--proj-backbone", "kaiko_vitb8", "--proj-shift-jitter", "7", "--freeze-spec", "proj_kaiko_4x"],
        )
        self.assertEqual(
            reg.get("asp_kaiko_cut_4x_v1").flags,
            ["--phase2", "asp_lf", "--d-type", "both", "--proj-backbone", "kaiko_vitb8", "--proj-shift-jitter", "7", "--freeze-spec", "proj_kaiko_4x"],
        )
        self.assertTrue(reg.get("asp_kaiko_cut_4x_v1").with_pairbank)
        self.assertIn("--with-pairbank", reg.get("asp_kaiko_cut_4x_v1").colab_launch_command())
        self.assertEqual(
            reg.get("proj_ctranspath_asp_10x_v1").flags,
            ["--phase2", "asp_lf", "--d-type", "both", "--proj-backbone", "ctranspath", "--freeze-spec", "proj_ctranspath_10x"],
        )
        ft_flags = reg.get("cut_10x_ft_4x_v1").flags
        self.assertIn("--init-key-map", ft_flags)
        self.assertIn("he_cut", ft_flags)
        self.assertIn("cut_10x_ft_4x", ft_flags)
        self.assertIn("0.2", ft_flags)
        for rid in ("proj_kaiko_cut_4x_v1", "asp_kaiko_cut_4x_v1", "proj_ctranspath_asp_10x_v1"):
            self.assertNotIn("phikon", " ".join(reg.get(rid).flags).lower())

        # Register an extra suspect (e.g. proposed by @lit-suspects)
        added = reg.register_extra_suspect(
            candidate="flsesim",
            mags=("4X", "10X"),
            flags=["--extra-loss", "flsesim"],
            notes="Extra suspect from @lit-suspects",
        )
        self.assertEqual(len(added), 2)
        self.assertEqual(len(reg.filter(mag="4X", stage="stage1")), 12)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "registry.json"
            reg.save(p)
            loaded = RunRegistry.load(p)
            self.assertEqual(len(loaded), len(reg))
            self.assertEqual(loaded.get("flsesim_4x_v1").flags, ["--extra-loss", "flsesim"])

        jobs = reg.export_stage1_jobs()
        self.assertEqual(len(jobs), 20)
        self.assertEqual(jobs[0]["run_id"], "he_cut_4x_v1")
        self.assertEqual(jobs[0]["train_iters"], STAGE2_ITERS)
        self.assertEqual(jobs[0]["stage1_eval_iters"], STAGE1_ITERS)
        self.assertIn("--iters 100000", jobs[0]["colab_launch_cmd"])
        self.assertIn("--milestone-every 5000", jobs[0]["colab_launch_cmd"])
        self.assertIn("tools.vs_methods.he_cut.train_unsb", [j["entry"] for j in jobs])

        # Stage-2 promotion continues the exact same run_id / drive_dir at 100k
        s2_specs = reg.to_stage2_specs(["asp_lf_cut_4x_v1", "unsb_4x_v1"], control_baseline_run_id="he_cut_4x_v1")
        self.assertEqual([s.run_id for s in s2_specs], ["asp_lf_cut_4x_v1", "unsb_4x_v1", "he_cut_4x_v1"])
        for s in s2_specs:
            self.assertEqual(s.stage, "stage2")
            self.assertEqual(s.iters, STAGE2_ITERS)
            self.assertEqual(s.ckpt_name, "g_ema_100000.pth")

        # Verify optional Wave-4 shortlist helper adds cut_aux_10x_4x_v1 + remaining suspects
        ext_reg = add_lit_suspects_shortlist(build_default_stage1_registry())
        self.assertIn("cut_aux_10x_4x_v1", [r.run_id for r in ext_reg.all()])
        self.assertIn("uot_mlca_cut_10x_v1", [r.run_id for r in ext_reg.all()])

    def test_frozen_val_bank_enforces_sealed_test_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_dir = Path(td) / "4X_test"
            _make_fake_val_bank(bad_dir, n=6, crop=32)
            with self.assertRaises(ValueError):
                FrozenValBank(bad_dir)

            meta_bad = Path(td) / "4X_sneaky"
            _make_fake_val_bank(meta_bad, n=6, crop=32)
            (meta_bad / "val_meta.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                FrozenValBank(meta_bad)

            good_dir = Path(td) / "4X_val"
            _make_fake_val_bank(good_dir, n=8, crop=36)
            bank = FrozenValBank(good_dir, eval_crop=34, max_n=6)
            self.assertEqual(bank.crop, 32)  # rounded down to multiple of 4
            self.assertEqual(bank.n_tho, 6)
            self.assertEqual(bank.n_he, 6)

            # Sealed test split requires explicit allow_sealed_test=True
            test_dir = Path(td) / "4X_sealed_test"
            test_dir.mkdir(parents=True, exist_ok=True)
            tho = np.stack([_make_synthetic_crop(36, is_he=False, seed=10 + i) for i in range(6)], axis=0)
            he = np.stack([_make_synthetic_crop(36, is_he=True, seed=50 + i) for i in range(6)], axis=0)
            np.save(str(test_dir / "test_tho.npy"), tho)
            np.save(str(test_dir / "test_he.npy"), he)
            (test_dir / "test_meta.json").write_text(json.dumps({"split": "test"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                FrozenValBank(test_dir, split="test", allow_sealed_test=False)
            t_bank = FrozenValBank(test_dir, eval_crop=32, max_n=6, split="test", allow_sealed_test=True)
            self.assertEqual(t_bank.split, "test")
            self.assertEqual(t_bank.n_tho, 6)

    def test_kid_bootstrap_ci_determinism_and_separation(self) -> None:
        rng = np.random.default_rng(42)
        real_a = torch.from_numpy(rng.normal(0.0, 1.0, size=(40, 16)))
        real_b = torch.from_numpy(rng.normal(0.0, 1.0, size=(40, 16)))
        shifted = torch.from_numpy(rng.normal(2.5, 1.0, size=(40, 16)))

        k_same_1 = kid_bootstrap_ci(real_a, real_b, n_boot=60, sub_size=24, seed=2026)
        k_same_2 = kid_bootstrap_ci(real_a, real_b, n_boot=60, sub_size=24, seed=2026)
        k_shift = kid_bootstrap_ci(shifted, real_b, n_boot=60, sub_size=24, seed=2026)

        self.assertAlmostEqual(k_same_1["kid"], k_same_2["kid"], places=10)
        self.assertLessEqual(k_same_1["ci_low"], k_same_1["kid"])
        self.assertLessEqual(k_same_1["kid"], k_same_1["ci_high"])
        # Shifted distribution must have strictly non-overlapping higher CI
        self.assertLess(k_same_1["ci_high"], k_shift["ci_low"])

    def test_e2e_tournament_scorer_independent_metrics_panel_and_promotion(self) -> None:
        # Register two custom fake loaders to test generic loader dispatch & safety gates
        def _load_fake_he_like(ckpt_path: Path, device: torch.device, kwargs: Dict[str, Any]):
            # Maps unstained THÔ -> H&E-like pink/purple tissue while preserving gray glass!
            @torch.no_grad()
            def _fn(x_m11: torch.Tensor) -> torch.Tensor:
                x01 = (x_m11.to(device).float() + 1.0) * 0.5
                luma = 0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3]
                is_tissue = (luma < 0.62).float()
                he_tint = torch.cat(
                    [
                        (x01[:, 0:1] * 1.65).clamp(0.0, 1.0),
                        (x01[:, 1:2] * 0.82).clamp(0.0, 1.0),
                        (x01[:, 2:3] * 1.48).clamp(0.0, 1.0),
                    ],
                    dim=1,
                )
                out01 = is_tissue * he_tint + (1.0 - is_tissue) * x01
                return out01 * 2.0 - 1.0

            return _fn

        def _load_fake_blurry_white(ckpt_path: Path, device: torch.device, kwargs: Dict[str, Any]):
            # Constant near-white output -> violates both LapVar ratio and gray-glass luma error
            @torch.no_grad()
            def _fn(x_m11: torch.Tensor) -> torch.Tensor:
                return torch.full_like(x_m11.to(device).float(), 0.94)

            return _fn

        register_loader("test_he_like", _load_fake_he_like)
        register_loader("test_blurry_white", _load_fake_blurry_white)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bank_dir = _make_fake_val_bank(root / "bank_4x", n=14, crop=64)
            bank = FrozenValBank(bank_dir, eval_crop=64, max_n=14)

            # 1) Baseline: real tiny ResnetGenerator saved as g_ema_025000.pth
            #    Also inject a fake self-reported eval.jsonl & best_kid=-999 to prove they are ignored!
            base_dir = root / "runs" / "s1_4x_he_cut"
            base_dir.mkdir(parents=True, exist_ok=True)
            gen = ResnetGenerator(ngf=8, n_blocks=1, antialias=True)
            base_ckpt = base_dir / "g_ema_025000.pth"
            torch.save(
                {
                    "it": STAGE1_ITERS,
                    "best_kid": -999.0,  # bogus self-reported metric; MUST be ignored
                    "G_ema": gen.state_dict(),
                    "args": {"ngf": 8, "n_blocks": 1, "antialias": True},
                },
                base_ckpt,
            )
            (base_dir / "eval.jsonl").write_text(
                json.dumps({"it": STAGE1_ITERS, "kid": -999.0}) + "\n", encoding="utf-8"
            )

            # 2) Strong candidate using custom loader
            good_dir = root / "runs" / "s1_4x_asp_lf_cut"
            good_dir.mkdir(parents=True, exist_ok=True)
            good_ckpt = good_dir / "g_ema_025000.pth"
            torch.save({"it": STAGE1_ITERS}, good_ckpt)

            # 3) Broken blurry white-glass candidate
            bad_dir = root / "runs" / "s1_4x_blurry"
            bad_dir.mkdir(parents=True, exist_ok=True)
            bad_ckpt = bad_dir / "g_ema_025000.pth"
            torch.save({"it": STAGE1_ITERS}, bad_ckpt)

            specs = [
                RunSpec(
                    run_id="s1_4x_he_cut",
                    candidate="he_cut",
                    mag="4X",
                    stage="stage1",
                    loader_type="cut_resnet",
                    iters=STAGE1_ITERS,
                    drive_dir=str(base_dir),
                    is_baseline=True,
                ),
                RunSpec(
                    run_id="s1_4x_asp_lf_cut",
                    candidate="asp_lf_cut",
                    mag="4X",
                    stage="stage1",
                    loader_type="test_he_like",
                    iters=STAGE1_ITERS,
                    drive_dir=str(good_dir),
                    is_baseline=False,
                ),
                RunSpec(
                    run_id="s1_4x_blurry",
                    candidate="blurry_cand",
                    mag="4X",
                    stage="stage1",
                    loader_type="test_blurry_white",
                    iters=STAGE1_ITERS,
                    drive_dir=str(bad_dir),
                    is_baseline=False,
                ),
            ]

            scorer = TournamentScorer(
                bank=bank,
                device="cpu",
                phikon_extractor=_FakeFeatureExtractor("phikon-v2", dim=16, seed=11),
                inception_extractor=_FakeFeatureExtractor("inception-v3", dim=16, seed=22),
                n_boot=40,
                sub_size=10,
                seed=2026,
                batch_size=8,
            )

            out_dir = root / "tournament_out"
            lb = scorer.run_tournament(
                specs=specs,
                out_dir=out_dir,
                stage="stage1",
                promote_top_k=2,
                n_panels=4,
            )

            # Outputs exist
            self.assertTrue((out_dir / "leaderboard.json").is_file())
            self.assertTrue((out_dir / "leaderboard.md").is_file())
            panel_path = Path(lb["panel_path"])
            self.assertTrue(panel_path.is_file())

            # Panel is strictly 1:1 native resolution: width = (2 + 3) * 64, height = 28 + 4 * 64
            with Image.open(panel_path) as im:
                self.assertEqual(im.size, (5 * 64, 28 + 4 * 64))

            # Self-reported train metrics were NOT used
            self.assertFalse(lb["protocol"]["self_reported_train_metrics_used"])
            self.assertFalse(lb["protocol"]["white_balance"])
            by_id = {r["run_id"]: r for r in lb["rankings"]}
            self.assertGreater(by_id["s1_4x_he_cut"]["primary_kid"], -1.0)  # never -999.0!

            # Both Phikon-v2 and Inception KIDs computed with finite 95% CIs
            for r in lb["rankings"]:
                self.assertTrue(math.isfinite(r["kid_phikon_v2"]["kid"]))
                self.assertTrue(math.isfinite(r["kid_inception"]["kid"]))
                self.assertLessEqual(r["kid_phikon_v2"]["ci_low"], r["kid_phikon_v2"]["ci_high"])

            # Good candidate ranks #1 and is promoted in Stage-1 top-2
            self.assertEqual(lb["rankings"][0]["run_id"], "s1_4x_asp_lf_cut")
            self.assertEqual(len(lb["stage1_promotion"]["promoted_run_ids"]), 2)
            self.assertIn("s1_4x_asp_lf_cut", lb["stage1_promotion"]["promoted_run_ids"])

            # Blurry white candidate MUST fail safety gates (LapVar ratio ~0 + glass luma err > 0.05)
            self.assertFalse(by_id["s1_4x_blurry"]["safety_passed"])
            self.assertLess(by_id["s1_4x_blurry"]["lap_var_ratio"], 0.1)
            self.assertGreater(by_id["s1_4x_blurry"]["glass_luma_err"], 0.15)

            md_text = (out_dir / "leaderboard.md").read_text(encoding="utf-8")
            self.assertIn("KID Phikon-v2 [95% CI]", md_text)
            self.assertIn("Tissue LapVar Ratio", md_text)
            self.assertIn("Glass Artifact Frac", md_text)
            self.assertIn("s1_4x_asp_lf_cut", md_text)
            # Additive metrics present and finite on healthy synthetic candidate
            self.assertTrue(math.isfinite(by_id["s1_4x_asp_lf_cut"]["tissue_lap_var_ratio"]))
            self.assertTrue(math.isfinite(by_id["s1_4x_asp_lf_cut"]["glass_artifact_frac"]))
            self.assertLess(by_id["s1_4x_asp_lf_cut"]["glass_artifact_frac"], 0.05)

    def test_tissue_lap_var_isolates_tissue_from_glass_sensor_noise(self) -> None:
        # Clean synthetic crop vs same crop with camera-like shot noise added ONLY on empty glass
        base_crop = _make_synthetic_crop(128, is_he=True, seed=123, glass_val=178.0)
        noisy_glass_crop = base_crop.copy()
        yy, xx = np.ogrid[:128, :128]
        pure_glass = ((yy - 128 * 0.55) ** 2 + (xx - 128 * 0.55) ** 2) > (128 * 0.44) ** 2
        rng = np.random.default_rng(999)
        # Camera shot noise std ~4 gray levels (~10-15 LapVar on glass, matching MKTV8 measurements)
        noise = rng.normal(0.0, 4.0, size=(128, 128, 1))
        noisy_glass_crop[pure_glass] = np.clip(
            noisy_glass_crop[pure_glass].astype(np.float32) + noise[pure_glass], 0, 255
        ).astype(np.uint8)

        lv_clean = estimate_tissue_laplacian_var(base_crop)
        lv_noisy_glass = estimate_tissue_laplacian_var(noisy_glass_crop)
        self.assertIsNotNone(lv_clean)
        self.assertIsNotNone(lv_noisy_glass)
        assert lv_clean is not None and lv_noisy_glass is not None
        # Tissue-only LapVar stays invariant despite empty-glass camera shot noise
        ratio = lv_clean / max(lv_noisy_glass, 1e-8)
        self.assertGreater(ratio, 0.90)
        self.assertLess(ratio, 1.10)

        # Edge case: pure empty glass crop (< 5% tissue) returns None cleanly
        empty_glass = np.full((64, 64, 3), 178, dtype=np.uint8)
        self.assertIsNone(estimate_tissue_laplacian_var(empty_glass))

    def test_glass_artifact_frac_detects_neon_and_black_collapse(self) -> None:
        tho = _make_synthetic_crop(96, is_he=False, seed=321, glass_val=178.0)

        # 1) Clean prediction: neutral gray glass -> ~0.0 artifact fraction
        clean_pred = tho.copy()
        frac_clean, n_px = compute_glass_artifact_fraction([tho], [clean_pred], erode_px=4)
        self.assertGreater(n_px, 500)
        self.assertAlmostEqual(frac_clean, 0.0, places=6)

        # 2) Neon magenta splatter in top-left empty glass corner -> detected
        neon_pred = tho.copy()
        neon_pred[:24, :24] = np.array([245, 20, 235], dtype=np.uint8)  # chroma ~0.88 > 0.35
        frac_neon, _ = compute_glass_artifact_fraction([tho], [neon_pred], erode_px=4)
        self.assertGreater(frac_neon, 0.10)

        # 3) Jet-black collapse in top-left empty glass corner -> detected
        black_pred = tho.copy()
        black_pred[:24, :24] = np.array([4, 4, 4], dtype=np.uint8)  # luma ~0.016 < 0.08
        frac_black, _ = compute_glass_artifact_fraction([tho], [black_pred], erode_px=4)
        self.assertGreater(frac_black, 0.10)

        # 4) Edge case: dense tissue crop with zero eroded glass returns (nan, 0)
        dense_tho = np.full((32, 32, 3), 80, dtype=np.uint8)
        dense_tho[::2, ::2] = 40
        frac_none, n_none = compute_glass_artifact_fraction([dense_tho], [dense_tho], erode_px=4)
        self.assertEqual(n_none, 0)
        self.assertTrue(math.isnan(frac_none))

    def test_stage2_winner_requires_non_overlapping_ci_safety_and_visual_check(self) -> None:
        def _mk(
            run_id: str,
            is_base: bool,
            kid_val: float,
            ci_lo: float,
            ci_hi: float,
            safe: bool = True,
            vis: str = "pending",
        ) -> CandidateScore:
            k = {"kid": kid_val, "std": 0.01, "ci_low": ci_lo, "ci_high": ci_hi, "n": 200, "n_boot": 100}
            return CandidateScore(
                run_id=run_id,
                candidate="he_cut" if is_base else "asp_lf_cut",
                mag="4X",
                stage="stage2",
                is_baseline=is_base,
                ckpt_path=f"/fake/{run_id}/g_ema_100000.pth",
                target_iters=STAGE2_ITERS,
                ckpt_iters=STAGE2_ITERS,
                seed=2026,
                kid_phikon_v2=k,
                kid_inception=k,
                primary_metric="kid_phikon_v2",
                primary_kid=kid_val,
                primary_ci_low=ci_lo,
                primary_ci_high=ci_hi,
                pred_lap_var_median=120.0,
                real_he_lap_var_median=120.0,
                lap_var_ratio=1.0,
                pred_glass_luma=0.62,
                real_he_glass_luma=0.62,
                glass_luma_err=0.0,
                glass_luma_diff=0.0,
                safety_passed=safe,
                safety_reasons=[] if safe else ["lap_var_ratio out of bounds"],
                visual_check=vis,
            )

        base = _mk("s2_4x_he_cut", True, 0.080, 0.070, 0.090)

        # Case 1: Beats baseline with non-overlapping CI + safe, but visual pending -> provisional
        cand_pending = _mk("s2_4x_asp_lf_cut", False, 0.050, 0.042, 0.058, safe=True, vis="pending")
        _, dec1 = evaluate_stage_promotion_and_winner([base, cand_pending], stage="stage2")
        self.assertEqual(dec1["status"], "provisional_pending_visual")
        self.assertTrue(dec1["beats_baseline_non_overlapping_ci"])

        # Case 2: Visual check passed -> official winner
        cand_win = _mk("s2_4x_asp_lf_cut", False, 0.050, 0.042, 0.058, safe=True, vis="passed")
        _, dec2 = evaluate_stage_promotion_and_winner([base, cand_win], stage="stage2")
        self.assertEqual(dec2["status"], "winner")
        self.assertEqual(dec2["winner_run_id"], "s2_4x_asp_lf_cut")

        # Case 3: Overlapping 95% CI -> baseline retained
        cand_overlap = _mk("s2_4x_asp_lf_cut", False, 0.068, 0.060, 0.076, safe=True, vis="passed")
        _, dec3 = evaluate_stage_promotion_and_winner([base, cand_overlap], stage="stage2")
        self.assertEqual(dec3["status"], "baseline_retained")
        self.assertEqual(dec3["winner_run_id"], "s2_4x_he_cut")

        # Case 4: Non-overlapping CI but failed visual check -> baseline retained
        cand_vis_fail = _mk("s2_4x_asp_lf_cut", False, 0.050, 0.042, 0.058, safe=True, vis="failed")
        _, dec4 = evaluate_stage_promotion_and_winner([base, cand_vis_fail], stage="stage2")
        self.assertEqual(dec4["status"], "baseline_retained")


if __name__ == "__main__":
    unittest.main()

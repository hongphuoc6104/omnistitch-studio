"""Unit & E2E Smoke Tests for Track C (`DryBridge-MRL + CALIFUSE-CRC`).

Covers all 4 `AGENTS.md` Engineering Invariants (`3x3` homogeneous projective transforms,
native `1:1` Laplacian clarity inspection, memory-safe chunked WSI-MIL streaming, and
biophysical heme/stain fidelity), `LAW-01` patient-leakage guard, `LAW-04` Phikon-v2 teacher
ban, `CALIFUSE` multi-FM JSD + orthogonal subspace OOD detection, non-occluding `Cividis`
contours, and `weights_only=True` E2E checkpoint round-trip in `<4s` on CPU.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import tifffile
import torch

try:
    from trust_histology.track_c_foundation import (  # type: ignore[import-not-found]
        CIVIDIS_CONTOUR_RGB_UINT8,
        CTransPathConvStem,
        CalifuseConformalGate,
        DebiasedUnbalancedSinkhornLoss,
        DryBridgeMRLStudent,
        FrozenPFMTeacherEnsemble,
        MultiViewOverlapEquivarianceLoss,
        OrthogonalSubspaceOODDetector,
        TrackCConfig,
        TrackCLossSuite,
        TrackCTrainer,
        WholeStripGatedABMIL,
        build_physical_unstained_tensor,
        compute_califuse_jsd,
        compute_native_laplacian_variance,
        render_cividis_deferral_contour,
        warp_tensor_homography_3x3,
    )
    from trust_histology.track_c_foundation.trainer import (  # type: ignore[import-not-found]
        _TrackCBoundedUInt8Cache,
    )
except ImportError:
    from track_c_foundation import (
        CIVIDIS_CONTOUR_RGB_UINT8,
        CTransPathConvStem,
        CalifuseConformalGate,
        DebiasedUnbalancedSinkhornLoss,
        DryBridgeMRLStudent,
        FrozenPFMTeacherEnsemble,
        MultiViewOverlapEquivarianceLoss,
        OrthogonalSubspaceOODDetector,
        TrackCConfig,
        TrackCLossSuite,
        TrackCTrainer,
        WholeStripGatedABMIL,
        build_physical_unstained_tensor,
        compute_califuse_jsd,
        compute_native_laplacian_variance,
        render_cividis_deferral_contour,
        warp_tensor_homography_3x3,
    )
    from track_c_foundation.trainer import _TrackCBoundedUInt8Cache


class TestTrackCFoundation(unittest.TestCase):
    """Comprehensive verification suite for Track C (`DryBridge-MRL + CALIFUSE-CRC`)."""

    def test_physical_5ch_tensor_and_hc04_heme_qband_contrast(self) -> None:
        srgb = torch.full((2, 3, 64, 64), 0.75, dtype=torch.float32)
        # Sample 0: HC-04 extravasated erythrocyte patch (strong green Q-band absorption -> R > G)
        srgb[0, 0, 16:48, 16:48] = 0.66
        srgb[0, 1, 16:48, 16:48] = 0.42
        srgb[0, 2, 16:48, 16:48] = 0.50
        # Sample 1: Neutral refractive dry epithelial tissue (achromatic scatter -> R == G)
        srgb[1, :, 16:48, 16:48] = 0.52

        u_phys, m_tis, delta_heme, l_bg = build_physical_unstained_tensor(srgb)
        self.assertEqual(tuple(u_phys.shape), (2, 5, 64, 64))
        self.assertTrue(bool(torch.isfinite(u_phys).all().item()))
        self.assertGreater(float(delta_heme[0, 0, 24:40, 24:40].mean().item()), 0.15)
        self.assertLess(abs(float(delta_heme[1, 0, 24:40, 24:40].mean().item())), 1e-4)
        self.assertGreater(float(m_tis[0, 0, 24:40, 24:40].mean().item()), 0.55)
        self.assertGreater(float(l_bg.min().item()), 0.10)

    def test_native_1to1_laplacian_clarity_invariant(self) -> None:
        with self.assertRaises(ValueError):
            compute_native_laplacian_variance(torch.rand(1, 3, 32, 32), is_native_1to1=False)

        smooth = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)
        checker = smooth.clone()
        checker[:, :, ::2, ::2] = 0.85
        v_smooth = compute_native_laplacian_variance(smooth)
        v_sharp = compute_native_laplacian_variance(checker)
        self.assertAlmostEqual(float(v_smooth.item()), 0.0, places=5)
        self.assertGreater(float(v_sharp.item()), 1000.0)

    def test_student_haar_stem_matryoshka_slices_and_delta_debiasing(self) -> None:
        student = DryBridgeMRLStudent(
            teacher_dims={"kaiko_vitb8": 128, "ctranspath": 128},
            nested_dims=(32, 64, 128),
            num_classes=4,
            variant="tiny",
            embed_dim=128,
            delta_rank=4,
        )
        x = torch.rand(3, 3, 64, 64)
        out = student(x)
        self.assertEqual(tuple(out["stride4_feat"].shape[-2:]), (16, 16))  # type: ignore[union-attr]
        self.assertEqual(tuple(out["stride8_feat"].shape[-2:]), (8, 8))  # type: ignore[union-attr]
        self.assertEqual(tuple(out["morph_logits"].shape), (3, 4, 16, 16))  # type: ignore[union-attr]

        nested = out["teacher_nested"]["kaiko_vitb8"]  # type: ignore[index]
        for dim_d in (32, 64, 128):
            sl = nested[dim_d]
            self.assertEqual(tuple(sl.shape), (3, dim_d))
            norms = torch.norm(sl, p=2, dim=-1)
            self.assertTrue(bool(torch.allclose(norms, torch.ones_like(norms), atol=1e-4)))

        # Verify DELTA nuisance basis orthogonalizes z_shared cleanly
        basis = torch.randn(128, 4)
        student.set_delta_nuisance_basis(basis)
        out_clean = student(x)
        z_clean: torch.Tensor = out_clean["z_shared"]  # type: ignore[assignment]
        proj_leak = torch.norm(z_clean @ student.delta_nuisance_basis, p=2).item()
        self.assertLess(proj_leak, 1e-4)

    def test_strict_3x3_homography_invariant_rejects_2x3_truncation(self) -> None:
        feat = torch.rand(2, 8, 32, 32)
        bad_affine_2x3 = torch.eye(2, 3).unsqueeze(0).repeat(2, 1, 1)
        with self.assertRaises(ValueError):
            warp_tensor_homography_3x3(feat, bad_affine_2x3)

        identity_3x3 = torch.eye(3).unsqueeze(0).repeat(2, 1, 1)
        warped, valid = warp_tensor_homography_3x3(feat, identity_3x3)
        self.assertTrue(bool(torch.allclose(warped, feat, atol=1e-5)))
        self.assertAlmostEqual(float(valid.mean().item()), 1.0, places=5)

    def test_law04_phikon_ban_and_frozen_teacher_immutability(self) -> None:
        with self.assertRaises(ValueError):
            FrozenPFMTeacherEnsemble(teacher_keys=("phikon_v2",), pretrained=False)
        with self.assertRaises(ValueError):
            DryBridgeMRLStudent(teacher_dims={"owkin/phikon-v2": 1024}, variant="tiny")

        ensemble = FrozenPFMTeacherEnsemble(
            teacher_keys=("kaiko_vitb8", "ctranspath"),
            pretrained=False,
        )
        ensemble.train(True)  # Attempt to unfreeze/toggle training mode
        for net in ensemble.teachers.values():
            self.assertFalse(net.training)
            for p in net.parameters():
                self.assertFalse(p.requires_grad)

        embs = ensemble(torch.rand(2, 3, 96, 96))
        self.assertEqual(tuple(embs["kaiko_vitb8"].shape), (2, 768))
        self.assertEqual(tuple(embs["ctranspath"].shape), (2, 768))

    def test_debiased_unbalanced_sinkhorn_nonnegativity(self) -> None:
        uot = DebiasedUnbalancedSinkhornLoss(eps=0.10, rho=0.50, num_iters=25)
        torch.manual_seed(2026)
        bag_a = torch.randn(12, 32)
        bag_b = torch.randn(12, 32) + 2.5
        same_div = float(uot(bag_a, bag_a).item())
        shift_div = float(uot(bag_a, bag_b).item())
        self.assertLess(same_div, 1e-4)
        self.assertGreater(shift_div, 0.05)

    def test_whole_strip_gated_abmil_streaming_chunk_invariance_and_unc_suppression(self) -> None:
        torch.manual_seed(2026)
        mil = WholeStripGatedABMIL(embed_dim=64, attn_dim=32, num_classes=3, init_unc_penalty=3.0)
        bag = torch.randn(37, 64)
        unc = torch.zeros(37)
        unc[5] = 4.0  # Flag tile #5 as high hallucination uncertainty

        res_small_chunk = mil(bag, tile_uncertainties=unc, chunk_size=5)
        res_full_chunk = mil(bag, tile_uncertainties=unc, chunk_size=64)
        self.assertTrue(
            bool(
                torch.allclose(
                    res_small_chunk["slide_logits"],
                    res_full_chunk["slide_logits"],
                    atol=1e-5,
                )
            )
        )
        res_no_unc = mil(bag, tile_uncertainties=torch.zeros_like(unc), chunk_size=16)
        self.assertLess(
            float(res_small_chunk["attention_weights"][5].item()),
            float(res_no_unc["attention_weights"][5].item()),
        )

    def test_califuse_jsd_ood_ghost_crypt_detection_and_cividis_contour(self) -> None:
        # Identical teacher predictions -> JSD == 0; conflicting teachers -> JSD > 0.4
        same_logits = {
            "t1": torch.tensor([[4.0, -2.0, -2.0]]),
            "t2": torch.tensor([[4.0, -2.0, -2.0]]),
        }
        conflict_logits = {
            "t1": torch.tensor([[6.0, -4.0, -4.0]]),
            "t2": torch.tensor([[-4.0, 6.0, -4.0]]),
        }
        self.assertLess(float(compute_califuse_jsd(same_logits).item()), 1e-5)
        self.assertGreater(float(compute_califuse_jsd(conflict_logits).item()), 0.50)

        # Orthogonal subspace OOD catches stealth Ghost-Crypt anomaly out of principal GI plane
        gen = torch.Generator().manual_seed(2026)
        factors = torch.randn(40, 4, generator=gen)
        proj_mat = torch.randn(4, 32, generator=gen)
        z_in = factors @ proj_mat + 0.01 * torch.randn(40, 32, generator=gen)
        z_ghost_crypt = torch.randn(8, 32, generator=gen) * 3.0

        det = OrthogonalSubspaceOODDetector(subspace_dim=4).fit(z_in)
        s_in = det.score(z_in)
        s_ood = det.score(z_ghost_crypt)
        self.assertGreater(float(s_ood.min().item()), float(s_in.max().item()))

        # Patient-cluster conformal calibration + LAW-01 patient leakage guard
        gate = CalifuseConformalGate(subspace_dim=4)
        gate.fit_ood_subspace(z_in)
        cal_res = gate.calibrate_patient_clusters(
            scores=[0.1, 0.15, 0.2, 0.8, 0.9, 0.12, 0.18, 0.85],
            errors=[0.0, 0.0, 0.02, 0.9, 1.0, 0.0, 0.01, 0.95],
            patient_ids=["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
            alpha=0.30,
        )
        self.assertIn("tau_hat", cal_res)
        self.assertLess(float(cal_res["e_aurc"]), 0.15)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            gate.evaluate_heldout_patients(
                scores=[0.1, 0.5],
                errors=[0.0, 0.4],
                patient_ids=["P2", "P9"],  # P2 overlaps with calibration set -> LAW-01!
            )

        held_res = gate.evaluate_heldout_patients(
            scores=[0.11, 0.14, 0.92, 0.88],
            errors=[0.0, 0.01, 0.95, 0.90],
            patient_ids=["P10", "P10", "P11", "P11"],
        )
        self.assertTrue(bool(held_res["risk_bound_satisfied"]))

        # Non-occluding Cividis contour preserves 100% exact interior pixels (0.000 Delta E_00)
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 1
        rendered = render_cividis_deferral_contour(img, mask, border_thickness=1)
        self.assertTrue(np.array_equal(rendered[11:21, 11:21], img[11:21, 11:21]))
        self.assertTrue(
            np.array_equal(rendered[8, 12], np.array(CIVIDIS_CONTOUR_RGB_UINT8, dtype=np.uint8))
        )

    def test_e2e_trainer_smoke_test_and_weights_only_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrackCConfig(
                out_dir=tmpdir,
                variant="tiny",
                teachers=("kaiko_vitb8", "ctranspath"),
                pretrained_teachers=False,
                crop_size=64,
                batch_size=4,
                iters=2,
                smoke_test=True,
                seed=2026,
            )
            trainer = TrackCTrainer(cfg, device=torch.device("cpu"))
            result = trainer.train()

            self.assertEqual(int(result["final_step"]), 2)  # type: ignore[arg-type]
            ckpt_path = Path(tmpdir) / "checkpoint_latest.pt"
            metrics_path = Path(tmpdir) / "metrics.jsonl"
            summary_path = Path(tmpdir) / "val_conformal_summary.json"
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(metrics_path.is_file())
            self.assertTrue(summary_path.is_file())

            # Verify strict PyTorch weights_only=True deserialization safety
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertEqual(int(loaded["step"]), 2)
            self.assertTrue(bool(trainer.student.delta_basis_active.item()))

            lines = [
                json.loads(line)
                for line in metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(lines), 2)
            self.assertTrue(np.isfinite(lines[-1]["loss_total"]))

    def test_zero_leakage_sha256_12_manifest_directory_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            train_code = "alpha_case"
            val_code = "beta_case"
            train_hash = hashlib.sha256(train_code.encode("utf-8")).hexdigest()[:12]
            val_hash = hashlib.sha256(val_code.encode("utf-8")).hexdigest()[:12]

            for sub, code in [("10X_THO", train_code), ("10X_HE", train_code), ("10X_HE", val_code)]:
                d = root / sub / code
                d.mkdir(parents=True, exist_ok=True)
                arr = np.random.randint(30, 220, size=(72, 72, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / "fov_01.png")

            manifest = {
                "schema_version": "ctup_cohort_manifest_v1.0",
                "splits": {"train": [train_hash], "val": [val_hash], "test": []},
            }
            m_path = Path(tmpdir) / "manifest.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")

            cfg = TrackCConfig(
                data_root=str(root),
                patient_manifest=str(m_path),
                out_dir=str(Path(tmpdir) / "out"),
                variant="tiny",
                teachers=("kaiko_vitb8",),
                pretrained_teachers=False,
                crop_size=64,
                batch_size=2,
                iters=1,
                smoke_test=False,
                seed=2026,
            )
            trainer = TrackCTrainer(cfg, device=torch.device("cpu"))
            res = trainer.train()
            self.assertEqual(int(res["final_step"]), 1)  # type: ignore[arg-type]
            self.assertEqual(
                int(res["conformal_summary"]["num_calibration_patients"]),  # type: ignore[index]
                1,
            )

    def test_track_c_bounded_uint8_cache_hit_and_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rng = np.random.default_rng(2026)
            paths = []
            arrays = []
            for idx in range(5):
                p = tmp / f"tile_{idx}.tif"
                arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                tifffile.imwrite(str(p), arr)
                paths.append(p)
                arrays.append(arr)

            frame_bytes = arrays[0].nbytes
            cache = _TrackCBoundedUInt8Cache(enabled=False)
            cache.max_bytes = 4 * frame_bytes

            # Load 4 frames -> fills exact budget
            for idx in range(4):
                got = cache.get_rgb_u8(paths[idx])
                self.assertTrue(np.array_equal(got, arrays[idx]))
            self.assertEqual(cache.used_bytes, 4 * frame_bytes)
            self.assertEqual(len(cache._store), 4)

            # Touch tile_0 so tile_1 becomes the least-recently-used entry, verifying cache hit
            with mock.patch.object(
                tifffile, "imread", side_effect=AssertionError("Unexpected disk read on cache hit")
            ):
                hit0 = cache.get_rgb_u8(paths[0])
            self.assertTrue(np.array_equal(hit0, arrays[0]))

            # Load tile_4 -> evicts tile_1 while staying strictly within max_bytes
            got4 = cache.get_rgb_u8(paths[4])
            self.assertTrue(np.array_equal(got4, arrays[4]))
            self.assertLessEqual(cache.used_bytes, cache.max_bytes)
            self.assertEqual(len(cache._store), 4)
            self.assertIn(str(paths[0]), cache._store)
            self.assertIn(str(paths[4]), cache._store)
            self.assertNotIn(str(paths[1]), cache._store)

            # Oversized frame (> max_bytes // 4) is returned without entering cache or exceeding budget
            big_path = tmp / "oversized.tif"
            big_arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            tifffile.imwrite(str(big_path), big_arr)
            got_big = cache.get_rgb_u8(big_path)
            self.assertTrue(np.array_equal(got_big, big_arr))
            self.assertNotIn(str(big_path), cache._store)
            self.assertLessEqual(cache.used_bytes, cache.max_bytes)

            # High-RAM (avail >= 120 GiB) scales up to min(96 GiB, 56% avail); mid-RAM stays conservative
            import psutil
            from types import SimpleNamespace

            gib = 1024 ** 3
            with mock.patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(available=170 * gib)):
                self.assertEqual(_TrackCBoundedUInt8Cache(enabled=True).max_bytes, int(170 * gib * 0.56))
            with mock.patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(available=200 * gib)):
                self.assertEqual(_TrackCBoundedUInt8Cache(enabled=True).max_bytes, 96 * gib)
            with mock.patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(available=64 * gib)):
                self.assertEqual(_TrackCBoundedUInt8Cache(enabled=True).max_bytes, int(64 * gib * 0.28))

    def test_ctranspath_convstem_and_fail_fast_pretrained_guard(self) -> None:
        # CTransPathConvStem handles both timm>=0.9 NHWC and legacy flattened token layouts
        x = torch.randn(2, 3, 224, 224)
        stem_nhwc = CTransPathConvStem(
            img_size=224, patch_size=4, in_chans=3, embed_dim=96,
            norm_layer=torch.nn.LayerNorm, output_fmt="NHWC",
        )
        y_nhwc = stem_nhwc(x)
        self.assertEqual(tuple(y_nhwc.shape), (2, 56, 56, 96))

        stem_flat = CTransPathConvStem(
            img_size=224, patch_size=4, in_chans=3, embed_dim=96,
            norm_layer=torch.nn.LayerNorm, flatten=True, output_fmt=None,
        )
        y_flat = stem_flat(x)
        self.assertEqual(tuple(y_flat.shape), (2, 56 * 56, 96))

        # Verify FrozenPFMTeacherEnsemble passes embed_layer=CTransPathConvStem for ctranspath
        # and fails fast when pretrained=True & allow_mock_fallback=False if creation fails.
        fake_calls = []

        class _FakeTimm:
            @staticmethod
            def create_model(model_id: str, **kwargs: object) -> torch.nn.Module:
                fake_calls.append((model_id, dict(kwargs)))
                if "CTransPath" in model_id:
                    assert kwargs.get("embed_layer") is CTransPathConvStem
                return torch.nn.Sequential(
                    torch.nn.AdaptiveAvgPool2d(1),
                    torch.nn.Flatten(),
                    torch.nn.Linear(3, 768),
                )

        with mock.patch.dict("sys.modules", {"timm": _FakeTimm}):
            ens = FrozenPFMTeacherEnsemble(
                teacher_keys=("kaiko_vitb8", "ctranspath"),
                pretrained=True,
                allow_mock_fallback=False,
            )
        self.assertTrue(all(ens.using_pretrained.values()))
        self.assertEqual(len(fake_calls), 2)
        self.assertIs(fake_calls[1][1].get("embed_layer"), CTransPathConvStem)

        class _FailingTimm:
            @staticmethod
            def create_model(model_id: str, **kwargs: object) -> torch.nn.Module:
                raise RuntimeError("simulated offline failure")

        with mock.patch.dict("sys.modules", {"timm": _FailingTimm}):
            with self.assertRaises(RuntimeError):
                FrozenPFMTeacherEnsemble(
                    teacher_keys=("ctranspath",),
                    pretrained=True,
                    allow_mock_fallback=False,
                )

    def test_paired_serial_routing_prevents_collapse_and_converges(self) -> None:
        # Regression test for Bug C2: when serial unstained crops are present alongside paired
        # (dry_a, dry_b, he_crops), pointwise MRL/MuCoDi/overlap/intra-NCE must operate strictly
        # on paired views while serial_student_out feeds only distributional UOT + var-cov.
        torch.manual_seed(2026)
        loss_fn = MultiViewOverlapEquivarianceLoss()
        z_good = torch.randn(128, 768)
        z_collapsed = torch.randn(128, 768) * 0.01
        self.assertLess(float(loss_fn._var_cov_reg(z_good).item()), 0.15)
        self.assertGreater(float(loss_fn._var_cov_reg(z_collapsed).item()), 0.90)

        student = DryBridgeMRLStudent(
            teacher_dims={"kaiko_vitb8": 64, "ctranspath": 64},
            nested_dims=(32, 64),
            num_classes=4,
            variant="tiny",
            embed_dim=64,
        )
        suite = TrackCLossSuite(
            teacher_dims={"kaiko_vitb8": 64, "ctranspath": 64},
            nested_dims=(32, 64),
            queue_size=64,
        )
        opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-2)

        # Build deterministic structured batches with smooth frozen-teacher targets paired to dry_a
        # alongside completely unpaired serial_dry crops.
        bsz = 8
        yy = torch.linspace(0.0, 6.28, 64)
        xx = torch.linspace(0.0, 6.28, 64)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        eye_h = torch.eye(3).unsqueeze(0).repeat(bsz, 1, 1)
        pat_ids = [f"P{b % 4}" for b in range(bsz)]
        w1 = torch.randn(64, 64) / 8.0
        w2 = torch.randn(64, 64) / 8.0

        history = []
        for step in range(36):
            dry_a = torch.zeros((bsz, 3, 64, 64))
            off = 0.13 * float(step)
            for b in range(bsz):
                pat = 0.5 + 0.35 * torch.sin((1.5 + 0.5 * b) * gx + 0.7 * b + off) * torch.cos(
                    (1.2 + 0.3 * b) * gy - off
                )
                dry_a[b] = pat.unsqueeze(0).repeat(3, 1, 1).clamp(0.05, 0.95)
            dry_b = (dry_a * 0.96).clamp(0.0, 1.0)
            serial_dry = torch.flip(dry_a, dims=[0, 2, 3])  # completely unpaired!
            feat = torch.nn.functional.adaptive_avg_pool2d(dry_a[:, 0:1], (8, 8)).flatten(1)
            t_targets = {"kaiko_vitb8": feat @ w1, "ctranspath": feat @ w2}

            opt.zero_grad(set_to_none=True)
            out_a = student(dry_a)
            out_b = student(dry_b)
            serial_out = student(serial_dry)
            loss, metrics = suite(
                out_view_a=out_a,
                out_view_b=out_b,
                teacher_targets_a=t_targets,
                homography_a_to_b_3x3=eye_h,
                patient_ids=pat_ids,
                serial_he_teacher_bag=t_targets,
                serial_student_out=serial_out,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            history.append(metrics)

        first_metrics = history[0]
        tail = history[-5:]
        tail_mean = {k: sum(float(m[k]) for m in tail) / len(tail) for k in tail[0]}
        self.assertLess(tail_mean["loss_total"], first_metrics["loss_total"])
        self.assertLess(tail_mean["loss_mrl"], 0.18)
        self.assertGreater(tail_mean["mrl_cos_sim"], 0.80)
        self.assertLess(tail_mean["loss_mucodi"], first_metrics["loss_mucodi"])
        self.assertLess(tail_mean["loss_intra_nce"], 1.1)
        self.assertLess(tail_mean["loss_var_cov"], 0.25)
        self.assertGreater(tail_mean["z_shared_std"], 0.75)
        self.assertGreater(tail_mean["stride8_std"], 0.40)

    def test_track_c_crc_fixes_eval_checkpoint_haar_bias_abmil_guard_and_lapvar_parity(self) -> None:
        from trust_histology.data.cohort_loader import compute_native_laplacian_variance as lap_cohort
        from trust_histology.track_c_foundation import HaarDeGritStem, evaluate_track_c_checkpoint
        from trust_histology.track_c_foundation.conformal_gate import compute_selective_risk_coverage_metrics
        from trust_histology.track_c_foundation.trainer import _DirectoryOrSyntheticBatchSource

        # 1. Unified ksize=3 Laplacian parity with cohort_loader (AGENTS.md §2.2)
        rng = np.random.default_rng(2026)
        img_hwc = rng.uniform(0.1, 0.9, size=(64, 64, 3)).astype(np.float32)
        v_coh = lap_cohort(img_hwc)
        v_tc = float(compute_native_laplacian_variance(torch.from_numpy(img_hwc).permute(2, 0, 1).unsqueeze(0)).item())
        self.assertLess(abs(v_tc - v_coh) / max(v_coh, 1e-6), 1e-4)

        # 2. HaarDeGritStem prior-initializes HH attenuation < 0.30 and LL > 0.65 (zero ckpt schema break)
        stem = HaarDeGritStem(in_channels=5, out_channels=32).eval()
        _, fgate = stem(torch.zeros(1, 5, 32, 32))
        self.assertGreater(float(fgate[:, 0::4].mean().item()), 0.65)
        self.assertLess(float(fgate[:, 3::4].mean().item()), 0.30)

        # 3. WholeStripGatedABMIL rejects 3D (B, N, 1) tile_uncertainties silent broadcasting
        mil = WholeStripGatedABMIL(embed_dim=32, attn_dim=16, num_classes=3)
        with self.assertRaises(ValueError):
            mil(torch.randn(2, 10, 32), tile_uncertainties=torch.zeros(2, 10, 1))

        # 4. CalifuseConformalGate: tie-averaged AURC, infeasible alpha guard, and teacher_logits=None mode
        rc1 = compute_selective_risk_coverage_metrics([0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 1.0, 1.0])
        rc2 = compute_selective_risk_coverage_metrics([0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(rc1["aurc"], rc2["aurc"], places=8)

        gate = CalifuseConformalGate(w_jsd=0.0, w_orth=0.60, w_disp=0.40, subspace_dim=4)
        z_fit = torch.randn(16, 32)
        gate.fit_ood_subspace(z_fit)
        sc_t = gate.compute_nonconformity_score(
            z_shared=torch.randn(8, 32),
            teacher_logits=None,
            z_counterfactual_view=torch.randn(8, 32),
            teacher_embeddings={"kaiko_vitb8": torch.randn(8, 32)},
            teacher_embeddings_cf={"kaiko_vitb8": torch.randn(8, 32)},
        )
        self.assertEqual(tuple(sc_t.shape), (8,))
        # 5 patients with alpha=0.10 < 1/6=0.1667 -> infeasible, vacuous_zero_coverage=True, risk_bound_satisfied=False
        cal_inf = gate.calibrate_patient_clusters(
            scores=[0.1, 0.2, 0.3, 0.4, 0.5],
            errors=[0.0, 0.0, 0.1, 0.2, 0.3],
            patient_ids=["P1", "P2", "P3", "P4", "P5"],
            alpha=0.10,
        )
        self.assertFalse(bool(cal_inf["feasible"]))
        self.assertTrue(bool(cal_inf["vacuous_zero_coverage"]))
        held_inf = gate.evaluate_heldout_patients([0.1, 0.2], [0.0, 0.0], ["P6", "P7"])
        self.assertFalse(bool(held_inf["risk_bound_satisfied"]))

        # 5. Periodic val_every + read-only eval_checkpoint CLI (patient-disjoint, post-DELTA symmetric, no ckpt overwrite)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "train_out"
            cfg = TrackCConfig(
                out_dir=str(out_dir),
                variant="tiny",
                teachers=("kaiko_vitb8", "ctranspath"),
                pretrained_teachers=False,
                crop_size=64,
                batch_size=4,
                iters=2,
                val_every=1,
                save_every=1,
                smoke_test=True,
                seed=2026,
            )
            trainer = TrackCTrainer(cfg, device=torch.device("cpu"))
            res = trainer.train()
            step1_summary = out_dir / "val_conformal_step_000001.json"
            self.assertTrue(step1_summary.is_file())
            self.assertTrue(bool(res["conformal_summary"]["score_fit_patient_disjoint"]))  # type: ignore[index]
            self.assertTrue(bool(res["conformal_summary"]["post_delta_symmetric"]))  # type: ignore[index]
            self.assertEqual(res["conformal_summary"]["jsd_mode"], "disabled_untrained_classifiers")  # type: ignore[index]

            ckpt_path = out_dir / "checkpoint_latest.pt"
            orig_bytes = ckpt_path.read_bytes()
            eval_dir = Path(tmpdir) / "eval_out"
            eval_res = evaluate_track_c_checkpoint(
                [
                    "--checkpoint", str(ckpt_path),
                    "--out-dir", str(eval_dir),
                    "--device", "cpu",
                    "--batch-size", "4",
                    "--num-val-batches", "2",
                    "--conformal-alpha", "0.35",
                    "--no-pretrained-teachers",
                    "--allow-mock-teachers",
                    "--allow-synthetic",
                    "--eval-test",
                ]
            )
            self.assertTrue((eval_dir / "val_conformal_summary.json").is_file())
            self.assertEqual(ckpt_path.read_bytes(), orig_bytes)
            self.assertIn("heldout_test", eval_res)
            self.assertTrue(bool(eval_res["score_fit_patient_disjoint"]))

            # 6. Manifest `patients` / `hash_to_split` schema support (no silent leak fallback!)
            data_root = Path(tmpdir) / "manifest_test"
            (data_root / "HE" / "case_a").mkdir(parents=True)
            (data_root / "HE" / "case_b").mkdir(parents=True)
            Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8)).save(data_root / "HE" / "case_a" / "im.png")
            Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8)).save(data_root / "HE" / "case_b" / "im.png")
            ha = hashlib.sha256(b"case_a").hexdigest()[:12]
            hb = hashlib.sha256(b"case_b").hexdigest()[:12]
            m_h2s = Path(tmpdir) / "h2s_manifest.json"
            m_h2s.write_text(json.dumps({"hash_to_split": {ha: "train", hb: "val"}}), encoding="utf-8")
            src_val = _DirectoryOrSyntheticBatchSource(
                TrackCConfig(data_root=str(data_root), patient_manifest=str(m_h2s), smoke_test=False),
                split="val",
            )
            self.assertEqual(len(src_val.he_files), 1)
            self.assertEqual(src_val.he_files[0][1], hb)

    def test_cross_conformal_lopo_and_kfold_break_c5_wall_at_alpha_005_and_010(self) -> None:
        rng = np.random.default_rng(2026)
        # 25 non-test patients x 6 samples each; low scores -> near-zero loss, high scores -> high loss
        n_pats = 25
        per_pat = 6
        pids = [f"PAT_DEV_{p:02d}" for p in range(n_pats) for _ in range(per_pat)]
        scores = rng.uniform(0.0, 1.0, size=n_pats * per_pat)
        errors = np.where(scores < 0.55, 0.0, np.clip((scores - 0.45) * 1.4, 0.0, 1.0))

        gate_lopo = CalifuseConformalGate(w_jsd=0.0, w_orth=0.6, w_disp=0.4, subspace_dim=4)
        lopo_res = gate_lopo.calibrate_cross_conformal(
            scores=scores.tolist(),
            errors=errors.tolist(),
            patient_ids=pids,
            alpha=0.05,
            n_folds=None,
            eval_alphas=(0.05, 0.10),
        )
        self.assertEqual(lopo_res["method"], "lopo_cross_conformal")
        self.assertEqual(int(lopo_res["num_folds"]), n_pats)  # type: ignore[arg-type]
        self.assertTrue(bool(lopo_res["feasible"]))
        self.assertTrue(bool(lopo_res["all_folds_feasible"]))
        self.assertFalse(bool(lopo_res["vacuous_zero_coverage"]))
        self.assertTrue(bool(lopo_res["risk_controlled"]))
        self.assertGreater(float(lopo_res["calibrated_cluster_coverage"]), 0.40)  # type: ignore[arg-type]
        self.assertLessEqual(float(lopo_res["finite_sample_upper_risk"]), 0.05 + 1e-9)  # type: ignore[arg-type]
        for a_key in ("0.05", "0.10"):
            entry = lopo_res["alpha_grid"][a_key]  # type: ignore[index]
            self.assertTrue(bool(entry["feasible"]))
            self.assertFalse(bool(entry["vacuous_zero_coverage"]))
            self.assertGreater(float(entry["calibrated_cluster_coverage"]), 0.40)

        # Leak-free out-of-fold embedding CV-CRC + cv_minmax / cv_mean held-out test evaluation
        gen = torch.Generator().manual_seed(2026)
        base_proj = torch.randn(4, 32, generator=gen)
        n_total = n_pats * per_pat
        z_a = torch.randn(n_total, 4, generator=gen) @ base_proj
        is_ood = torch.tensor(scores >= 0.55)
        z_a[is_ood] = z_a[is_ood] + torch.randn(int(is_ood.sum().item()), 32, generator=gen) * 2.5
        z_b = z_a + 0.05 * torch.randn(n_total, 32, generator=gen)

        gate_cv = CalifuseConformalGate(w_jsd=0.0, w_orth=0.6, w_disp=0.4, subspace_dim=4)
        cv_res, delta_b = gate_cv.calibrate_cross_conformal_embeddings(
            z_raw_a=z_a,
            z_raw_b=z_b,
            errors=errors.tolist(),
            patient_ids=pids,
            delta_rank=4,
            alpha=0.10,
            n_folds=5,
            eval_alphas=(0.05, 0.10),
            val_patient_ids=[f"PAT_DEV_{p:02d}" for p in range(20, 25)],
        )
        self.assertEqual(cv_res["method"], "kfold_cross_conformal")
        self.assertEqual(cv_res["exchangeability_scope"], "dev_pooled_oof_calibrated")
        self.assertTrue(bool(cv_res["oof_score_fit_patient_disjoint"]))
        self.assertTrue(bool(cv_res["feasible"]))
        self.assertGreater(float(cv_res["calibrated_cluster_coverage"]), 0.35)  # type: ignore[arg-type]
        self.assertEqual(tuple(delta_b.shape), (32, 4))

        # Held-out test patients strictly disjoint from dev patients (LAW-01)
        test_pids = [f"PAT_TEST_{p:02d}" for p in range(6) for _ in range(4)]
        zt_a = torch.randn(24, 4, generator=gen) @ base_proj
        zt_b = zt_a + 0.05 * torch.randn(24, 32, generator=gen)
        held_mm = gate_cv.evaluate_heldout_patients_cv(
            zt_a, zt_b, errors=[0.0] * 24, patient_ids=test_pids, aggregation="cv_minmax"
        )
        held_mn = gate_cv.evaluate_heldout_patients_cv(
            zt_a, zt_b, errors=[0.0] * 24, patient_ids=test_pids, aggregation="cv_mean"
        )
        self.assertEqual(held_mm["cv_test_aggregation"], "cv_minmax")
        self.assertEqual(held_mn["cv_test_aggregation"], "cv_mean")
        self.assertTrue(bool(held_mm["risk_bound_satisfied"]))
        self.assertGreater(float(held_mm["cluster_coverage"]), 0.30)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gate_cv.evaluate_heldout_patients_cv(
                zt_a[:4], zt_b[:4], errors=[0.0] * 4, patient_ids=["PAT_DEV_00"] * 4
            )

    def test_fit_frozen_mrl_probes_haar_hh_reg_and_real_12k_strict_load(self) -> None:
        from trust_histology.track_c_foundation import (
            HaarDeGritStem,
            build_hungarian_teacher_soft_prototypes,
            evaluate_track_c_checkpoint,
            fit_frozen_mrl_probes,
        )

        # 1. HaarDeGritStem HH spectral attenuation loss & AdamW no-decay on freq_gate bias
        bad_gate = torch.full((2, 20, 16, 16), 0.50, requires_grad=True)
        good_gate = torch.full((2, 20, 16, 16), 0.50)
        good_gate[:, 0::4] = 0.75
        good_gate[:, 3::4] = 0.15
        loss_bad, m_bad = HaarDeGritStem.compute_hh_attenuation_loss(bad_gate)
        loss_good, m_good = HaarDeGritStem.compute_hh_attenuation_loss(good_gate)
        self.assertGreater(float(loss_bad.item()), float(loss_good.item()) * 10.0)
        self.assertGreater(m_bad["haar_hh_to_ll_ratio"], 0.95)
        self.assertLess(m_good["haar_hh_to_ll_ratio"], 0.25)
        loss_bad.backward()
        self.assertIsNotNone(bad_gate.grad)
        self.assertGreater(float(bad_gate.grad[:, 3::4].abs().mean().item()), 1e-6)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrackCConfig(
                out_dir=tmpdir, variant="tiny", teachers=("kaiko_vitb8", "ctranspath"),
                pretrained_teachers=False, crop_size=64, batch_size=4, iters=1, smoke_test=True,
            )
            tr = TrackCTrainer(cfg, device=torch.device("cpu"))
            # Verify AdamW parameter-group hygiene: 1D freq_gate bias has weight_decay == 0.0
            no_decay_ids = {
                id(p) for pg in tr.optimizer.param_groups if float(pg["weight_decay"]) == 0.0
                for p in pg["params"]
            }
            self.assertIn(id(tr.student.stem.freq_gate[1].bias), no_decay_ids)  # type: ignore[index]

        # 2. fit_frozen_mrl_probes fits califuse_classifiers + ABMIL with 0.0 backbone drift
        torch.manual_seed(2026)
        student = DryBridgeMRLStudent(
            teacher_dims={"kaiko_vitb8": 64, "ctranspath": 64},
            nested_dims=(32, 64),
            num_classes=4,
            variant="tiny",
            embed_dim=64,
        )
        mil = WholeStripGatedABMIL(embed_dim=64, attn_dim=32, num_classes=4)
        centers = torch.eye(4, 64) * 3.0
        labels = torch.arange(4).repeat_interleave(12)
        z_tr = centers[labels] + 0.15 * torch.randn(48, 64)
        emb_tr = {
            "kaiko_vitb8": z_tr + 0.10 * torch.randn(48, 64),
            "ctranspath": z_tr + 0.12 * torch.randn(48, 64),
        }
        pids_tr = [f"P{i // 4:02d}" for i in range(48)]
        soft_q, aligned_c = build_hungarian_teacher_soft_prototypes(emb_tr, num_classes=4, seed=2026)
        self.assertEqual(set(soft_q.keys()), {"kaiko_vitb8", "ctranspath"})
        self.assertEqual(tuple(aligned_c["kaiko_vitb8"].shape), (4, 64))

        probe_res = fit_frozen_mrl_probes(
            student,
            mil,
            z_shared_train=z_tr,
            teacher_embeddings_train=emb_tr,
            tile_labels_train=labels,
            patient_ids_train=pids_tr,
            tile_uncertainties_train=torch.linspace(0.0, 1.0, 48),
            epochs=40,
            lr=2e-2,
            seed=2026,
        )
        self.assertTrue(bool(probe_res["backbone_frozen_verified"]))
        self.assertEqual(float(probe_res["backbone_max_abs_diff"]), 0.0)
        self.assertGreater(float(probe_res["per_teacher_probes"]["kaiko_vitb8"]["train_acc_final"]), 0.90)
        self.assertLess(
            float(probe_res["abmil_train_loss_final"]), float(probe_res["abmil_train_loss_initial"])
        )

        # 3. CLI eval_checkpoint with --cross-conformal --fit-frozen-probes --eval-test (read-only on ckpt)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_p = Path(tmpdir) / "smoke.pt"
            torch.save(
                {
                    "step": 2,
                    "student_state_dict": student.state_dict(),
                    "mil_state_dict": mil.state_dict(),
                    "config_json": json.dumps(
                        {"variant": "tiny", "teachers": ["kaiko_vitb8", "ctranspath"], "num_classes": 4, "crop_size": 64}
                    ),
                },
                ckpt_p,
            )
            # Re-verify using tiny embed_dim=256 matching TrackCTrainer tiny variant
            tr_tiny = TrackCTrainer(
                TrackCConfig(
                    out_dir=tmpdir, variant="tiny", teachers=("kaiko_vitb8", "ctranspath"),
                    pretrained_teachers=False, crop_size=64, batch_size=4, iters=1, smoke_test=True,
                ),
                device=torch.device("cpu"),
            )
            tr_tiny.save_checkpoint(ckpt_p)
            orig_bytes = ckpt_p.read_bytes()
            eval_out = Path(tmpdir) / "cc_eval"
            cc_res = evaluate_track_c_checkpoint(
                [
                    "--checkpoint", str(ckpt_p),
                    "--out-dir", str(eval_out),
                    "--device", "cpu",
                    "--batch-size", "16",
                    "--crop-size", "64",
                    "--cross-conformal",
                    "--cross-conformal-folds", "5",
                    "--fit-frozen-probes",
                    "--probe-epochs", "15",
                    "--eval-test",
                    "--conformal-alpha", "0.10",
                    "--eval-alphas", "0.05,0.10",
                    "--synthetic-n-patients", "25",
                    "--no-pretrained-teachers",
                    "--allow-mock-teachers",
                    "--allow-synthetic",
                ]
            )
            self.assertEqual(ckpt_p.read_bytes(), orig_bytes)
            self.assertTrue(bool(cc_res["feasible"]))
            self.assertTrue(bool(cc_res["probe_calibration"]["backbone_frozen_verified"]))  # type: ignore[index]
            self.assertIn("0.05", cc_res["alpha_grid"])  # type: ignore[operator]
            self.assertIn("0.10", cc_res["alpha_grid"])  # type: ignore[operator]
            self.assertIn("heldout_test", cc_res)

        # 4. Strict checkpoint compatibility check against real mirrored 12k Track C checkpoint if present
        real_ckpt = (
            Path.home()
            / "Desktop"
            / "CTU_P"
            / "weights_archive"
            / "lvtn_trust_calibrated_2026"
            / "track_c_foundation_conformal_10x"
            / "checkpoint_latest.pt"
        )
        if real_ckpt.is_file():
            payload = torch.load(real_ckpt, map_location="cpu", weights_only=True)
            cfg_d = json.loads(payload["config_json"])
            real_student = DryBridgeMRLStudent(
                teacher_dims={"kaiko_vitb8": 768, "ctranspath": 768},
                num_classes=int(cfg_d.get("num_classes", 4)),
                variant=str(cfg_d.get("variant", "base")),
                embed_dim=768,
            )
            real_mil = WholeStripGatedABMIL(embed_dim=768, attn_dim=256, num_classes=int(cfg_d.get("num_classes", 4)))
            real_student.load_state_dict(payload["student_state_dict"], strict=True)
            real_mil.load_state_dict(payload["mil_state_dict"], strict=True)
            self.assertEqual(int(payload["step"]), 12000)


if __name__ == "__main__":
    unittest.main()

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
        CalifuseConformalGate,
        DebiasedUnbalancedSinkhornLoss,
        DryBridgeMRLStudent,
        FrozenPFMTeacherEnsemble,
        OrthogonalSubspaceOODDetector,
        TrackCConfig,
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
        CalifuseConformalGate,
        DebiasedUnbalancedSinkhornLoss,
        DryBridgeMRLStudent,
        FrozenPFMTeacherEnsemble,
        OrthogonalSubspaceOODDetector,
        TrackCConfig,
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


if __name__ == "__main__":
    unittest.main()

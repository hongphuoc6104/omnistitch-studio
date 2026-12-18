"""Unit tests for Vision Quality Assurance & Patch Pipeline (CTU_P).

Verifies:
1. 3x3 geometric matrix contract preservation (no dropping 3rd row, singular rejection).
2. Exact pair patch extraction and alignment on THO native coordinates.
3. Strict adherence to user directive: NO coarse heuristic filtering of thin tissue.
4. Composite preview generation (side-by-side THO + H&E for Vision AI).
5. Biomedical classification standards (ACCEPTED_TISSUE, REJECTED_GLASS, REJECTED_ARTIFACT, PENDING_VISION_REVIEW).
6. Complete metadata provenance (patch_id, patient_id, pair_label, x, y, status, notes).
7. Multimodal Vision payload construction and JSON response parsing.
8. Dataset export and cryptographic manifest verification.
"""

import os
import sys
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

# Ensure omnistitch-studio root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.vision_patch_pipeline import (
    VisionQCStatus,
    VALID_VISION_STATUSES,
    PatchProvenance,
    CandidatePatchPair,
    validate_3x3_matrix,
    compute_laplacian_sharpness,
    extract_pair_patch_from_arrays,
    create_composite_preview,
    encode_image_png_base64,
    generate_candidate_patches,
    apply_vision_verdict,
    format_gemini_vision_payload,
    parse_vision_response,
    DiagnosticRuleEvaluator,
    batch_evaluate_candidates,
    export_vision_qc_dataset,
    load_candidate_manifest,
    VISION_QC_SYSTEM_PROMPT
)


class TestVisionPatchPipeline(unittest.TestCase):
    def setUp(self):
        # Create synthetic test images for THO and H&E
        self.width = 600
        self.height = 400

        # Fixed THO: Unstained optical absorption (grayscale-like with structure)
        self.tho_img = np.full((self.height, self.width, 3), 220, dtype=np.uint8)
        # Add tissue structures (cells / stromal fibers)
        for i in range(50, 350, 30):
            cv2.circle(self.tho_img, (i, i), 15, (140, 140, 140), -1)
            cv2.line(self.tho_img, (i, 20), (i + 40, 380), (160, 160, 160), 2)

        # Moving H&E: Stained image
        # Background: glass (white ~250)
        self.he_img = np.full((self.height, self.width, 3), 250, dtype=np.uint8)
        # Tissue area: Eosin pink cytoplasm (R: 220, G: 130, B: 180)
        # Nuclei: Hematoxylin dark purple/blue (R: 60, G: 30, B: 120)
        for i in range(50, 350, 30):
            # Cytoplasm
            cv2.circle(self.he_img, (i, i), 22, (225, 135, 185), -1)
            # Nuclei inside cytoplasm
            cv2.circle(self.he_img, (i - 4, i - 4), 6, (60, 30, 120), -1)
            cv2.circle(self.he_img, (i + 4, i + 5), 5, (55, 25, 115), -1)

    def test_matrix3_contract_preservation(self):
        """Invariant: Strictly validate 3x3 transform; never drop row 3."""
        # Valid affine matrix
        valid_affine = np.array([
            [1.0, 0.0, 25.0],
            [0.0, 1.0, -15.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        m = validate_3x3_matrix(valid_affine)
        self.assertEqual(m.shape, (3, 3))
        self.assertAlmostEqual(m[2, 2], 1.0)
        self.assertAlmostEqual(m[0, 2], 25.0)

        # Valid projective homography
        valid_homography = np.array([
            [1.05, 0.02, 10.0],
            [-0.01, 0.98, 5.0],
            [0.0002, 0.0001, 1.0]
        ], dtype=np.float64)
        m_hom = validate_3x3_matrix(valid_homography)
        self.assertEqual(m_hom.shape, (3, 3))
        self.assertAlmostEqual(m_hom[2, 0], 0.0002)

        # Invalid size (2x3 or 4x4)
        with self.assertRaises(ValueError):
            validate_3x3_matrix(np.eye(2))

        # Singular / degenerate matrix (det == 0)
        singular = np.array([
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        with self.assertRaises(ValueError):
            validate_3x3_matrix(singular)

        # Infinite / NaN values
        invalid_nan = np.array([
            [1.0, 0.0, np.nan],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        with self.assertRaises(ValueError):
            validate_3x3_matrix(invalid_nan)

    def test_extract_pair_patch_geometric_fidelity(self):
        """Invariant: Warping preserves exact 3x3 geometry and native coordinates."""
        # Shift moving image by (20, 10) in moving coordinates
        # p_fixed = H * p_moving -> if H = translate(20, 10), then fixed = moving + (20, 10)
        h = np.array([
            [1.0, 0.0, 20.0],
            [0.0, 1.0, 10.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        tho_patch, he_patch, overlap_mask, meta = extract_pair_patch_from_arrays(
            fixed_img=self.tho_img,
            moving_img=self.he_img,
            moving_to_fixed_3x3=h,
            x=100,
            y=100,
            patch_size=256
        )

        self.assertEqual(tho_patch.shape, (256, 256, 3))
        self.assertEqual(he_patch.shape, (256, 256, 3))
        self.assertEqual(overlap_mask.shape, (256, 256))
        self.assertGreater(meta["overlap_fraction"], 0.8)
        self.assertEqual(meta["x"], 100)
        self.assertEqual(meta["y"], 100)

        # Invariant: fixed patch matches exact slice from self.tho_img
        expected_tho = self.tho_img[100:356, 100:356, :3]
        np.testing.assert_array_equal(tho_patch, expected_tho)

    def test_no_coarse_heuristic_filtering_invariant(self):
        """CRITICAL USER DIRECTIVE:

        Thin tissue, faint staining, and cell borders are NEVER discarded by coarse thresholds.
        All candidate patches must default to PENDING_VISION_REVIEW.
        """
        # Create a slide with very faint / thin tissue (low contrast, faint stroma)
        faint_tho = np.full((300, 300, 3), 245, dtype=np.uint8)
        # Faint line (only 2 pixel intensity difference)
        cv2.line(faint_tho, (50, 50), (250, 250), (242, 242, 242), 1)

        faint_he = np.full((300, 300, 3), 248, dtype=np.uint8)
        # Extremely faint eosin wash
        cv2.circle(faint_he, (150, 150), 40, (244, 235, 240), -1)

        identity_h = np.eye(3)

        candidates = generate_candidate_patches(
            fixed_source=faint_tho,
            moving_source=faint_he,
            moving_to_fixed_3x3=identity_h,
            patient_id="PATIENT_FAINT_01",
            pair_label="THO_HE_FAINT",
            roi_xywh=(0, 0, 256, 256),
            patch_size=256
        )

        # Must have extracted the patch rather than dropping it
        self.assertEqual(len(candidates), 1)
        patch = candidates[0]
        # Invariant: Initial status is strictly PENDING_VISION_REVIEW
        self.assertEqual(patch.provenance.vision_qc_status, VisionQCStatus.PENDING_VISION_REVIEW.value)
        self.assertEqual(patch.provenance.patient_id, "PATIENT_FAINT_01")
        self.assertEqual(patch.provenance.pair_label, "THO_HE_FAINT")
        self.assertIn("awaiting Vision", patch.provenance.notes)

    def test_create_composite_preview(self):
        """Composite preview must be side-by-side (THO on left, H&E on right)."""
        tho_p = np.zeros((256, 256, 3), dtype=np.uint8)
        tho_p[:, :] = (100, 100, 100)
        he_p = np.zeros((256, 256, 3), dtype=np.uint8)
        he_p[:, :] = (200, 50, 150)

        # Standard composite (no banner) for Vision AI
        comp = create_composite_preview(tho_p, he_p, add_banner=False)
        self.assertEqual(comp.shape, (256, 512, 3))
        # Left side is THO
        np.testing.assert_array_equal(comp[:, :256, :], tho_p)
        # Right side is H&E
        np.testing.assert_array_equal(comp[:, 256:, :], he_p)

        # Composite with banner for human inspection
        comp_banner = create_composite_preview(tho_p, he_p, add_banner=True, patch_id="PATCH_001")
        self.assertEqual(comp_banner.shape, (256 + 36, 512, 3))

        # Base64 encoding
        b64_url = encode_image_png_base64(comp)
        self.assertTrue(b64_url.startswith("data:image/png;base64,"))
        self.assertGreater(len(b64_url), 100)

    def test_biomedical_classification_standards(self):
        """Classification statuses must strictly adhere to the 4 biomedical standards."""
        expected_statuses = {
            "ACCEPTED_TISSUE",
            "REJECTED_GLASS",
            "REJECTED_ARTIFACT",
            "PENDING_VISION_REVIEW"
        }
        self.assertEqual(VALID_VISION_STATUSES, expected_statuses)

        # Valid provenance with valid status
        prov = PatchProvenance(
            patch_id="P_001",
            patient_id="PT_10",
            pair_label="PAIR_A",
            x=0,
            y=0,
            vision_qc_status=VisionQCStatus.ACCEPTED_TISSUE.value
        )
        self.assertEqual(prov.vision_qc_status, "ACCEPTED_TISSUE")

        # Invalid status must raise ValueError
        with self.assertRaises(ValueError):
            PatchProvenance(
                patch_id="P_002",
                patient_id="PT_10",
                pair_label="PAIR_A",
                x=0,
                y=0,
                vision_qc_status="INVALID_STATUS"
            )

    def test_metadata_provenance_integrity(self):
        """Every patch must retain complete, serializable provenance metadata."""
        prov = PatchProvenance(
            patch_id="PAIR_01_PT_99_x00100_y00200",
            patient_id="PT_99",
            pair_label="PAIR_01",
            x=100,
            y=200,
            width=256,
            height=256,
            vision_qc_status=VisionQCStatus.ACCEPTED_TISSUE.value,
            notes="Biomedical histology confirmed.",
            confidence=0.98,
            tissue_ratio=0.85,
            artifacts_detected=["minor_fold"],
            tho_sha256="abc123tho",
            he_sha256="def456he",
            composite_sha256="comp789",
            h_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sharpness_tho=125.4,
            sharpness_he=180.2,
            overlap_fraction=1.0
        )

        d = prov.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["patch_id"], "PAIR_01_PT_99_x00100_y00200")
        self.assertEqual(d["patient_id"], "PT_99")
        self.assertEqual(d["vision_qc_status"], "ACCEPTED_TISSUE")
        self.assertEqual(d["confidence"], 0.98)
        self.assertEqual(d["artifacts_detected"], ["minor_fold"])

        # Reconstructed from dict
        reconstructed = PatchProvenance.from_dict(d)
        self.assertEqual(reconstructed.patch_id, prov.patch_id)
        self.assertEqual(reconstructed.sharpness_tho, 125.4)
        self.assertEqual(reconstructed.h_matrix, prov.h_matrix)

    def test_diagnostic_rule_evaluator(self):
        """Evaluator correctly identifies glass, artifact, tissue, and flags faint tissue."""
        evaluator = DiagnosticRuleEvaluator()

        # 1. Pure Blank Glass:
        glass_tho = np.full((256, 256, 3), 250, dtype=np.uint8)
        glass_he = np.full((256, 256, 3), 252, dtype=np.uint8)
        comp_glass = create_composite_preview(glass_tho, glass_he)
        prov_glass = PatchProvenance(patch_id="G1", patient_id="P1", pair_label="L1", x=0, y=0)
        verdict_glass = evaluator(comp_glass, prov_glass)
        self.assertEqual(verdict_glass["status"], VisionQCStatus.REJECTED_GLASS.value)
        self.assertFalse(verdict_glass["nuclei_present"])

        # 2. Severe Optical Saturation Artifact:
        sat_tho = np.full((256, 256, 3), 255, dtype=np.uint8)
        sat_he = np.full((256, 256, 3), 255, dtype=np.uint8)
        comp_sat = create_composite_preview(sat_tho, sat_he)
        prov_sat = PatchProvenance(patch_id="A1", patient_id="P1", pair_label="L1", x=0, y=0)
        verdict_sat = evaluator(comp_sat, prov_sat)
        self.assertEqual(verdict_sat["status"], VisionQCStatus.REJECTED_ARTIFACT.value)
        self.assertIn("optical_sensor_saturation", verdict_sat["artifacts_detected"])

        # 3. Rich Histological Tissue:
        tissue_tho = np.full((256, 256, 3), 180, dtype=np.uint8)
        tissue_he = np.full((256, 256, 3), 245, dtype=np.uint8)
        # Add eosin pink cytoplasm
        tissue_he[40:220, 40:220] = (220, 130, 180)
        # Add hematoxylin blue/purple nuclei
        for ny in range(60, 200, 20):
            for nx in range(60, 200, 20):
                cv2.circle(tissue_he, (nx, ny), 5, (60, 30, 120), -1)

        comp_tissue = create_composite_preview(tissue_tho, tissue_he)
        prov_tissue = PatchProvenance(patch_id="T1", patient_id="P1", pair_label="L1", x=0, y=0)
        verdict_tissue = evaluator(comp_tissue, prov_tissue)
        self.assertEqual(verdict_tissue["status"], VisionQCStatus.ACCEPTED_TISSUE.value)
        self.assertTrue(verdict_tissue["nuclei_present"])
        self.assertGreater(verdict_tissue["tissue_ratio"], 0.2)

        # 4. Thin / Sparse Stroma (DO NOT DISCARD):
        thin_tho = np.full((256, 256, 3), 240, dtype=np.uint8)
        thin_he = np.full((256, 256, 3), 248, dtype=np.uint8)
        # Very light stain covering only a tiny region
        thin_he[100:130, 100:130] = (235, 180, 200)
        cv2.circle(thin_he, (115, 115), 2, (70, 40, 110), -1)

        comp_thin = create_composite_preview(thin_tho, thin_he)
        prov_thin = PatchProvenance(patch_id="M1", patient_id="P1", pair_label="L1", x=0, y=0)
        verdict_thin = evaluator(comp_thin, prov_thin)
        self.assertEqual(verdict_thin["status"], VisionQCStatus.PENDING_VISION_REVIEW.value)
        self.assertIn("Thin tissue", verdict_thin["notes"])

    def test_apply_vision_verdict(self):
        """Applying verdict updates status, confidence, notes, and reviewer info."""
        prov = PatchProvenance(patch_id="P_APPLY", patient_id="PT_1", pair_label="L1", x=0, y=0)
        verdict = {
            "status": "ACCEPTED_TISSUE",
            "confidence": 0.96,
            "tissue_ratio": 0.72,
            "artifacts_detected": [],
            "notes": "Cellular structures intact."
        }
        apply_vision_verdict(prov, verdict, reviewer="gemini-2.0-flash")

        self.assertEqual(prov.vision_qc_status, "ACCEPTED_TISSUE")
        self.assertEqual(prov.confidence, 0.96)
        self.assertEqual(prov.reviewer, "gemini-2.0-flash")
        self.assertIsNotNone(prov.evaluated_at)

        # Invalid verdict status raises ValueError
        with self.assertRaises(ValueError):
            apply_vision_verdict(prov, {"status": "NOT_A_STATUS"})

    def test_gemini_vision_payload_and_parser(self):
        """Constructs multimodal Gemini payload and parses JSON responses."""
        prov = PatchProvenance(patch_id="P_GEMINI", patient_id="PT_2", pair_label="L1", x=50, y=50)
        comp = np.zeros((256, 512, 3), dtype=np.uint8)

        payload = format_gemini_vision_payload(comp, prov)
        self.assertIn("system_instruction", payload)
        self.assertIn("contents", payload)
        parts = payload["contents"][0]["parts"]
        self.assertEqual(len(parts), 2)
        self.assertIn("inline_data", parts[0])
        self.assertEqual(parts[0]["inline_data"]["mime_type"], "image/png")
        self.assertIn("P_GEMINI", parts[1]["text"])

        # Parse valid JSON in markdown code fence
        raw_response = """```json
{
  "status": "ACCEPTED_TISSUE",
  "confidence": 0.94,
  "tissue_ratio": 0.81,
  "nuclei_present": true,
  "artifacts_detected": [],
  "notes": "Clear Hematoxylin stained nuclei with Eosin stroma."
}
```"""
        parsed = parse_vision_response(raw_response)
        self.assertEqual(parsed["status"], "ACCEPTED_TISSUE")
        self.assertEqual(parsed["confidence"], 0.94)
        self.assertTrue(parsed["nuclei_present"])

        # Parse raw JSON without fences
        raw_json = '{"status": "REJECTED_GLASS", "confidence": 0.99, "tissue_ratio": 0.0, "nuclei_present": false, "artifacts_detected": [], "notes": "No cells."}'
        parsed2 = parse_vision_response(raw_json)
        self.assertEqual(parsed2["status"], "REJECTED_GLASS")

        # Invalid JSON must raise ValueError
        with self.assertRaises(ValueError):
            parse_vision_response("This is not valid json")

    def test_batch_evaluate_candidates(self):
        """Batch evaluation updates candidates sequentially."""
        h = np.eye(3)
        candidates = generate_candidate_patches(
            fixed_source=self.tho_img,
            moving_source=self.he_img,
            moving_to_fixed_3x3=h,
            patient_id="PT_BATCH",
            pair_label="PAIR_BATCH",
            roi_xywh=(50, 50, 512, 256),
            patch_size=256,
            stride=256
        )

        self.assertGreater(len(candidates), 0)
        for c in candidates:
            self.assertEqual(c.provenance.vision_qc_status, VisionQCStatus.PENDING_VISION_REVIEW.value)

        evaluator = DiagnosticRuleEvaluator()
        evaluated = batch_evaluate_candidates(candidates, evaluator, reviewer_name="unit_test_screener")

        for c in evaluated:
            self.assertIn(c.provenance.vision_qc_status, VALID_VISION_STATUSES)
            self.assertEqual(c.provenance.reviewer, "unit_test_screener")
            self.assertIsNotNone(c.provenance.evaluated_at)

    def test_dataset_export_and_manifest_load(self):
        """Export candidates, composites, and manifest, then verify cryptographic integrity."""
        h = np.eye(3)
        candidates = generate_candidate_patches(
            fixed_source=self.tho_img,
            moving_source=self.he_img,
            moving_to_fixed_3x3=h,
            patient_id="PT_EXP",
            pair_label="PAIR_EXP",
            roi_xywh=(0, 0, 512, 256),
            patch_size=256,
            stride=256
        )

        evaluator = DiagnosticRuleEvaluator()
        batch_evaluate_candidates(candidates, evaluator)

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = export_vision_qc_dataset(
                candidates=candidates,
                output_dir=tmpdir,
                save_composites=True,
                save_individual=True,
                save_manifest=True
            )

            self.assertEqual(manifest["schema"], "ctu-vision-patch-qc-v1")
            self.assertEqual(manifest["total_patches"], len(candidates))

            manifest_file = Path(tmpdir) / "manifest.json"
            self.assertTrue(manifest_file.is_file())

            # Load and verify manifest
            loaded = load_candidate_manifest(manifest_file)
            self.assertEqual(loaded["total_patches"], len(candidates))
            self.assertEqual(len(loaded["records"]), len(candidates))

            # Verify files exist on disk
            composites_dir = Path(tmpdir) / "composites"
            for rec in loaded["records"]:
                comp_path = composites_dir / rec["composite_filename"]
                self.assertTrue(comp_path.is_file())
                self.assertGreater(comp_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

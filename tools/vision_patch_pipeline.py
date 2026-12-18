"""Vision Quality Assurance & High-Precision Patch Pipeline for CTU_P.

Architectural Purpose:
Extracts, aligns, and inspects paired 256x256 histological patches (THO unstained <-> H&E stained)
on a unified 3x3 projective/affine coordinate frame. Generates side-by-side composite previews
specifically structured for multimodal Vision AI evaluation (e.g., Gemini Flash).

Core Biomedical Directives & Invariants:
1. Strict 3x3 Coordinate Contract: Moving (H&E) is warped into Fixed (THO) native space
   using validated 3x3 affine/homography transforms. Third row is never discarded.
2. NO Coarse Heuristic Cutoffs: Naive intensity or Laplacian cutoffs MUST NOT discard thin tissue,
   sparse stroma, or peripheral cell boundaries. All candidate patches default to PENDING_VISION_REVIEW
   and are exclusively categorized through rigorous visual inspection.
3. Biomedical Classification Standards:
   - ACCEPTED_TISSUE: Contains genuine cellular structures with Hematoxylin (nuclei) and Eosin (cytoplasm/stroma).
   - REJECTED_GLASS: Empty glass slide background devoid of biological cells or stroma.
   - REJECTED_ARTIFACT: Severe non-biological artifacts (air bubbles, folds, severe tears, sensor saturation).
   - PENDING_VISION_REVIEW: Thin/sparse stroma, faint staining, or marginal tissue requiring pathologist review.
4. Cryptographic Provenance: Full provenance recording per patch (patch_id, patient_id, pair_label,
   x, y, 3x3 matrix, sha256 checksums, and vision QC verdicts).
"""

import os
import sys
import json
import base64
import hashlib
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple, Callable, Union

import cv2
import numpy as np

# Ensure omnistitch-studio root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.serial_pairing import matrix3, transform_points
from backend.io_utils import read_image, save_tiff, resolve_file_path


# =====================================================================
# Status Standards & Constants
# =====================================================================

class VisionQCStatus(str, Enum):
    ACCEPTED_TISSUE = "ACCEPTED_TISSUE"
    REJECTED_GLASS = "REJECTED_GLASS"
    REJECTED_ARTIFACT = "REJECTED_ARTIFACT"
    PENDING_VISION_REVIEW = "PENDING_VISION_REVIEW"


VALID_VISION_STATUSES = {status.value for status in VisionQCStatus}
DEFAULT_PATCH_SIZE = 256
MIN_SCORE_PIXELS = 20


# =====================================================================
# Provenance Data Structures
# =====================================================================

@dataclass
class PatchProvenance:
    """Immutable audit record and metadata provenance for a paired patch."""
    patch_id: str
    patient_id: str
    pair_label: str
    x: int
    y: int
    width: int = DEFAULT_PATCH_SIZE
    height: int = DEFAULT_PATCH_SIZE
    vision_qc_status: str = VisionQCStatus.PENDING_VISION_REVIEW.value
    notes: str = ""
    confidence: Optional[float] = None
    tissue_ratio: Optional[float] = None
    artifacts_detected: List[str] = field(default_factory=list)
    tho_source: Optional[str] = None
    he_source: Optional[str] = None
    tho_sha256: Optional[str] = None
    he_sha256: Optional[str] = None
    composite_sha256: Optional[str] = None
    composite_filename: Optional[str] = None
    h_matrix: Optional[List[List[float]]] = None
    sharpness_tho: Optional[float] = None
    sharpness_he: Optional[float] = None
    overlap_fraction: Optional[float] = None
    extracted_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    evaluated_at: Optional[str] = None
    reviewer: Optional[str] = None

    def __post_init__(self):
        if self.vision_qc_status not in VALID_VISION_STATUSES:
            raise ValueError(
                f"Invalid vision_qc_status: {self.vision_qc_status}. Must be one of {sorted(VALID_VISION_STATUSES)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PatchProvenance":
        filtered = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**filtered)


@dataclass
class CandidatePatchPair:
    """In-memory paired patch candidate with provenance and image arrays."""
    provenance: PatchProvenance
    tho_patch: np.ndarray          # (H, W, 3) uint8
    he_patch: np.ndarray           # (H, W, 3) uint8
    overlap_mask: np.ndarray       # (H, W) uint8
    composite_image: np.ndarray    # (H, 2*W, 3) uint8 side-by-side


# =====================================================================
# Coordinate Contract & Geometric Warping
# =====================================================================

def validate_3x3_matrix(values: Any) -> np.ndarray:
    """Validate and normalize a finite, invertible 3x3 projective or affine matrix.

    Integrates with backend.serial_pairing.matrix3.
    """
    return matrix3(values)


def compute_laplacian_sharpness(
    patch: np.ndarray,
    mask: Optional[np.ndarray] = None,
    min_pixels: int = MIN_SCORE_PIXELS
) -> Optional[float]:
    """Calculate variance of Laplacian on un-downsampled native patch pixels.

    Mirrors backend.patch_inspector precision:
    - Erode boundaries to prevent artificial edge padding variance spikes.
    - Computes unbiased variance over valid pixels only.
    """
    if patch.ndim == 3:
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    else:
        gray = patch

    lap = cv2.Laplacian(gray, cv2.CV_64F)

    if mask is not None:
        valid_binary = (mask >= 250).astype(np.uint8)
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        eroded_mask = cv2.erode(valid_binary, edge_kernel, iterations=1)
        score_weights = eroded_mask.astype(np.float64)
    else:
        score_weights = np.ones(gray.shape, dtype=np.float64)

    effective_pixels = float(np.sum(score_weights))
    if effective_pixels < min_pixels:
        return None

    weighted_mean = float(np.sum(lap * score_weights) / effective_pixels)
    sharpness_score = float(np.sum(((lap - weighted_mean) ** 2) * score_weights) / effective_pixels)
    return round(sharpness_score, 2)


def sha256_array(arr: np.ndarray) -> str:
    """Compute cryptographic SHA256 hex digest of contiguous array bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def extract_pair_patch_from_arrays(
    fixed_img: np.ndarray,
    moving_img: np.ndarray,
    moving_to_fixed_3x3: Any,
    x: int,
    y: int,
    patch_size: int = DEFAULT_PATCH_SIZE,
    fixed_mask: Optional[np.ndarray] = None,
    moving_mask: Optional[np.ndarray] = None,
    border_value: int = 255
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Extract 256x256 paired patch on the common 3x3 coordinate frame.

    Args:
        fixed_img: THO image (H_f, W_f, 3) in native space.
        moving_img: H&E image (H_m, W_m, 3).
        moving_to_fixed_3x3: Valid 3x3 transform where p_fixed = H * p_moving.
        x: Top-left X coordinate in fixed native space.
        y: Top-left Y coordinate in fixed native space.
        patch_size: Square patch size (default: 256).
        fixed_mask: Optional camera valid mask for fixed image (H_f, W_f).
        moving_mask: Optional camera valid mask for moving image (H_m, W_m).
        border_value: Padding pixel value for unobserved areas (default: 255 white).

    Returns:
        (tho_patch, he_patch, overlap_mask, metadata_dict)
    """
    h_mat = validate_3x3_matrix(moving_to_fixed_3x3)
    fh, fw = fixed_img.shape[:2]
    mh, mw = moving_img.shape[:2]

    if patch_size <= 0:
        raise ValueError(f"Invalid patch_size: {patch_size}")

    # 1. Extract Fixed (THO) patch
    x2 = x + patch_size
    y2 = y + patch_size

    # Prepare fixed crop with safe border handling
    tho_patch = np.full((patch_size, patch_size, 3), border_value, dtype=np.uint8)
    tho_valid = np.zeros((patch_size, patch_size), dtype=np.uint8)

    src_x1 = max(0, x)
    src_y1 = max(0, y)
    src_x2 = min(fw, x2)
    src_y2 = min(fh, y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        dst_x1 = src_x1 - x
        dst_y1 = src_y1 - y
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)

        tho_patch[dst_y1:dst_y2, dst_x1:dst_x2] = fixed_img[src_y1:src_y2, src_x1:src_x2, :3]
        if fixed_mask is not None:
            tho_valid[dst_y1:dst_y2, dst_x1:dst_x2] = (fixed_mask[src_y1:src_y2, src_x1:src_x2] > 0).astype(np.uint8) * 255
        else:
            tho_valid[dst_y1:dst_y2, dst_x1:dst_x2] = 255

    # 2. Warp Moving (H&E) patch into ROI
    # ROI coordinates: [0, patch_size] where (u, v) corresponds to (x + u, y + v) in fixed native
    to_roi = np.array([
        [1.0, 0.0, -float(x)],
        [0.0, 1.0, -float(y)],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Calculate inverse corners in moving image space to define bounded support
    inv_h = np.linalg.inv(h_mat)
    fixed_corners = np.array([
        [x, y],
        [x2, y],
        [x2, y2],
        [x, y2]
    ], dtype=np.float64)
    moving_corners = transform_points(inv_h, fixed_corners)

    m_left = max(0, min(mw, int(np.floor(moving_corners[:, 0].min())) - 2))
    m_top = max(0, min(mh, int(np.floor(moving_corners[:, 1].min())) - 2))
    m_right = max(m_left, min(mw, int(np.ceil(moving_corners[:, 0].max())) + 3))
    m_bottom = max(m_top, min(mh, int(np.ceil(moving_corners[:, 1].max())) + 3))

    he_patch = np.full((patch_size, patch_size, 3), border_value, dtype=np.uint8)
    he_valid = np.zeros((patch_size, patch_size), dtype=np.uint8)

    if m_right > m_left and m_bottom > m_top:
        moving_crop = moving_img[m_top:m_bottom, m_left:m_right, :3]
        if moving_mask is not None:
            moving_mask_crop = (moving_mask[m_top:m_bottom, m_left:m_right] > 0).astype(np.uint8) * 255
        else:
            moving_mask_crop = np.full((m_bottom - m_top, m_right - m_left), 255, dtype=np.uint8)

        from_crop = np.array([
            [1.0, 0.0, float(m_left)],
            [0.0, 1.0, float(m_top)],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        local_warp = to_roi @ h_mat @ from_crop

        he_patch = cv2.warpPerspective(
            moving_crop,
            local_warp,
            (patch_size, patch_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(border_value, border_value, border_value)
        )
        he_valid = cv2.warpPerspective(
            moving_mask_crop,
            local_warp,
            (patch_size, patch_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    # 3. Intersect valid capture coverage (never assuming anatomical ground truth)
    overlap_mask = np.minimum(tho_valid, he_valid)
    overlap_fraction = float(np.mean(overlap_mask > 0))

    meta = {
        "x": int(x),
        "y": int(y),
        "patch_size": int(patch_size),
        "moving_to_fixed_3x3": h_mat.tolist(),
        "moving_support_xyxy": [m_left, m_top, m_right, m_bottom],
        "overlap_fraction": round(overlap_fraction, 4)
    }

    return tho_patch, he_patch, overlap_mask, meta


# =====================================================================
# Composite Preview Generation
# =====================================================================

def create_composite_preview(
    tho_patch: np.ndarray,
    he_patch: np.ndarray,
    add_banner: bool = False,
    patch_id: Optional[str] = None
) -> np.ndarray:
    """Create a high-fidelity side-by-side composite preview (THO on left, H&E on right).

    Designed specifically for Multimodal Vision QA (e.g. Gemini 1.5/2.0 Flash/Pro).
    Default output format is pure (H, 2*W, 3) RGB image preserving exact pixel scale.
    """
    if tho_patch.shape != he_patch.shape:
        raise ValueError(
            f"Mismatched patch dimensions: THO {tho_patch.shape} vs HE {he_patch.shape}"
        )

    h, w = tho_patch.shape[:2]

    # Side-by-side composite
    composite = np.concatenate([tho_patch, he_patch], axis=1)

    if not add_banner:
        return composite

    # Optional annotated banner for human pathologist visual screening
    banner_height = 36
    annotated = np.full((h + banner_height, 2 * w, 3), 245, dtype=np.uint8)
    annotated[banner_height:, :, :] = composite

    # Draw divider line between THO and H&E
    cv2.line(annotated, (w, 0), (w, h + banner_height), (180, 180, 180), 2)

    # Text headers
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(annotated, "THO (Unstained)", (12, 24), font, 0.6, (40, 40, 40), 2, cv2.LINE_AA)
    label_he = f"H&E (Stained) | {patch_id}" if patch_id else "H&E (Stained)"
    cv2.putText(annotated, label_he, (w + 12, 24), font, 0.55, (100, 20, 60), 2, cv2.LINE_AA)

    return annotated


def encode_image_png_base64(image_rgb: np.ndarray) -> str:
    """Encode RGB image array to base64 PNG data URL string."""
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR) if image_rgb.ndim == 3 else image_rgb
    success, encoded_buf = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image to PNG format")
    b64_str = base64.b64encode(encoded_buf).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


# =====================================================================
# Candidate Patch Grid Generator (Preserving All Tissue)
# =====================================================================

def generate_candidate_patches(
    fixed_source: Union[str, np.ndarray],
    moving_source: Union[str, np.ndarray],
    moving_to_fixed_3x3: Any,
    patient_id: str,
    pair_label: str,
    roi_xywh: Optional[Tuple[int, int, int, int]] = None,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: Optional[int] = None,
    min_overlap: float = 0.05,
    fixed_mask_source: Optional[Union[str, np.ndarray]] = None,
    moving_mask_source: Optional[Union[str, np.ndarray]] = None,
    workspace_root: Optional[str] = None
) -> List[CandidatePatchPair]:
    """Extract all candidate patch pairs over an ROI on the common 3x3 coordinate system.

    CRITICAL INVARIANT:
    NO heuristic cutoffs are applied. Thin tissue, faint staining, and peripheral cell borders
    are preserved with status PENDING_VISION_REVIEW until Vision evaluation.
    Only patches with zero/negligible camera overlap (< min_overlap) are excluded from processing.
    """
    # Load sources if file paths
    fixed_path_str = None
    moving_path_str = None

    if isinstance(fixed_source, (str, Path)):
        fixed_path_str = str(fixed_source)
        resolved_fixed = resolve_file_path(fixed_path_str, workspace_root)
        fixed_img = read_image(resolved_fixed)
    else:
        fixed_img = fixed_source

    if isinstance(moving_source, (str, Path)):
        moving_path_str = str(moving_source)
        resolved_moving = resolve_file_path(moving_path_str, workspace_root)
        moving_img = read_image(resolved_moving)
    else:
        moving_img = moving_source

    fixed_mask = None
    if fixed_mask_source is not None:
        if isinstance(fixed_mask_source, (str, Path)):
            resolved_mask = resolve_file_path(str(fixed_mask_source), workspace_root)
            fixed_mask = read_image(resolved_mask)
        else:
            fixed_mask = fixed_mask_source

    moving_mask = None
    if moving_mask_source is not None:
        if isinstance(moving_mask_source, (str, Path)):
            resolved_mmask = resolve_file_path(str(moving_mask_source), workspace_root)
            moving_mask = read_image(resolved_mmask)
        else:
            moving_mask = moving_mask_source

    fh, fw = fixed_img.shape[:2]
    h_mat = validate_3x3_matrix(moving_to_fixed_3x3)

    if stride is None:
        stride = patch_size
    if stride <= 0:
        raise ValueError(f"Invalid stride: {stride}")

    if roi_xywh is not None:
        rx, ry, rw, rh = roi_xywh
        start_x = max(0, rx)
        start_y = max(0, ry)
        end_x = min(fw, rx + rw)
        end_y = min(fh, ry + rh)
    else:
        start_x, start_y = 0, 0
        end_x, end_y = fw, fh

    candidates: List[CandidatePatchPair] = []

    for y in range(start_y, end_y, stride):
        for x in range(start_x, end_x, stride):
            tho_patch, he_patch, overlap_mask, meta = extract_pair_patch_from_arrays(
                fixed_img=fixed_img,
                moving_img=moving_img,
                moving_to_fixed_3x3=h_mat,
                x=x,
                y=y,
                patch_size=patch_size,
                fixed_mask=fixed_mask,
                moving_mask=moving_mask
            )

            overlap_fraction = meta["overlap_fraction"]
            if overlap_fraction < min_overlap:
                continue

            # Generate structured patch ID
            patch_id = f"{pair_label}_{patient_id}_x{x:05d}_y{y:05d}"

            # Calculate SHA256 checksums
            tho_hash = sha256_array(tho_patch)
            he_hash = sha256_array(he_patch)

            # Generate composite preview
            composite = create_composite_preview(tho_patch, he_patch, add_banner=False, patch_id=patch_id)
            comp_hash = sha256_array(composite)

            # Compute diagnostic sharpness without using it as a hard cutoff
            sharpness_tho = compute_laplacian_sharpness(tho_patch, overlap_mask)
            sharpness_he = compute_laplacian_sharpness(he_patch, overlap_mask)

            provenance = PatchProvenance(
                patch_id=patch_id,
                patient_id=patient_id,
                pair_label=pair_label,
                x=x,
                y=y,
                width=patch_size,
                height=patch_size,
                vision_qc_status=VisionQCStatus.PENDING_VISION_REVIEW.value,
                notes="Candidate extracted awaiting Vision Quality Assurance review.",
                tho_source=fixed_path_str,
                he_source=moving_path_str,
                tho_sha256=tho_hash,
                he_sha256=he_hash,
                composite_sha256=comp_hash,
                composite_filename=f"{patch_id}_composite.png",
                h_matrix=h_mat.tolist(),
                sharpness_tho=sharpness_tho,
                sharpness_he=sharpness_he,
                overlap_fraction=overlap_fraction
            )

            candidates.append(
                CandidatePatchPair(
                    provenance=provenance,
                    tho_patch=tho_patch,
                    he_patch=he_patch,
                    overlap_mask=overlap_mask,
                    composite_image=composite
                )
            )

    return candidates


# =====================================================================
# Biomedical Vision Assessment Protocol & Gemini Model Schema
# =====================================================================

VISION_QC_SYSTEM_PROMPT = """You are an expert digital pathology assistant conducting strict Vision Quality Assurance (Vision QC) on paired microscopic tissue patches.

INPUT:
A side-by-side composite image of a microscopic section:
- Left: THO (Unstained optical absorption / phase contrast, fixed reference).
- Right: H&E (Stained with Hematoxylin and Eosin, aligned moving section).

CLASSIFICATION CRITERIA (Strict Biomedical Standard):
1. ACCEPTED_TISSUE:
   - Contains genuine biological histological tissue.
   - Shows cell nuclei (stained dark purple/blue by Hematoxylin) and cytoplasm/stroma (stained pink/red by Eosin).
   - Cellular structure and tissue architecture are recognizable and structurally preserved.
2. REJECTED_GLASS:
   - Pure blank glass or empty slide background.
   - Complete absence of biological cells, nuclei, or stroma.
3. REJECTED_ARTIFACT:
   - Major non-biological artifacts: large air bubbles, severe tissue folding/wrinkles, extensive tears, optical glare/sensor saturation obscuring the view.
4. PENDING_VISION_REVIEW:
   - Thin or sparse connective tissue/stroma, faint staining, peripheral cell boundary, or ambiguous areas where cellular presence is faint or borderline.
   - CRITICAL DIRECTIVE: NEVER classify faint or thin tissue as glass without confirmation. Flag as PENDING_VISION_REVIEW for expert pathologist inspection.

OUTPUT REQUIREMENT:
Return a JSON object conforming strictly to:
{
  "status": "ACCEPTED_TISSUE" | "REJECTED_GLASS" | "REJECTED_ARTIFACT" | "PENDING_VISION_REVIEW",
  "confidence": <float between 0.0 and 1.0>,
  "tissue_ratio": <float between 0.0 and 1.0>,
  "nuclei_present": <boolean>,
  "artifacts_detected": [<string>, ...],
  "notes": "<concise explanation of histological assessment>"
}
"""


def apply_vision_verdict(
    provenance: PatchProvenance,
    verdict: Dict[str, Any],
    reviewer: str = "vision_evaluator"
) -> PatchProvenance:
    """Validate and apply a structured Vision QC verdict to patch provenance."""
    status = verdict.get("status")
    if status not in VALID_VISION_STATUSES:
        raise ValueError(
            f"Invalid status '{status}' in vision verdict. Must be one of {sorted(VALID_VISION_STATUSES)}"
        )

    provenance.vision_qc_status = status
    provenance.confidence = float(verdict.get("confidence", 1.0)) if verdict.get("confidence") is not None else None
    provenance.tissue_ratio = float(verdict.get("tissue_ratio", 0.0)) if verdict.get("tissue_ratio") is not None else None
    provenance.artifacts_detected = list(verdict.get("artifacts_detected", []))
    provenance.notes = str(verdict.get("notes", ""))
    provenance.evaluated_at = datetime.now(timezone.utc).isoformat()
    provenance.reviewer = reviewer

    return provenance


def format_gemini_vision_payload(
    composite_image: np.ndarray,
    provenance: PatchProvenance,
    system_prompt: str = VISION_QC_SYSTEM_PROMPT
) -> Dict[str, Any]:
    """Construct standard multimodal request payload for Gemini Vision API.

    Compatible with google.genai or REST API endpoints.
    """
    image_bgr = cv2.cvtColor(composite_image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("Failed to encode composite image to PNG")
    b64_image = base64.b64encode(encoded).decode("utf-8")

    user_prompt = (
        f"Perform Vision QC on candidate patch pair {provenance.patch_id} "
        f"(Patient: {provenance.patient_id}, Location: ({provenance.x}, {provenance.y})). "
        f"Examine cellular nuclei, eosinophilic stroma, and artifacts. "
        f"Return strict JSON according to the specification."
    )

    return {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": b64_image
                        }
                    },
                    {
                        "text": user_prompt
                    }
                ]
            }
        ],
        "generation_config": {
            "response_mime_type": "application/json",
            "temperature": 0.1
        }
    }


def parse_vision_response(response_text: str) -> Dict[str, Any]:
    """Extract and validate JSON verdict from Vision model response."""
    cleaned = response_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-len("```")].strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON from vision response: {exc}\nRaw: {response_text[:200]}") from exc

    if not isinstance(data, dict) or "status" not in data:
        raise ValueError("Vision response JSON missing required 'status' field")

    status = data["status"]
    if status not in VALID_VISION_STATUSES:
        raise ValueError(f"Invalid status '{status}' in parsed vision response")

    return data


# =====================================================================
# Built-in Diagnostic Rule Evaluator (Testing & Assistive Fallback)
# =====================================================================

class DiagnosticRuleEvaluator:
    """Deterministic biomedical screener adhering strictly to the user directive:

    NEVER applies hard cutoffs to discard thin tissue or marginal cell boundaries.
    Only certifies clear glass, severe optical saturation, or unambiguous tissue.
    Any borderline, sparse, or thin case is kept as PENDING_VISION_REVIEW.
    """

    def __init__(self, glass_threshold: float = 246.0, artifact_saturation_threshold: float = 254.0):
        self.glass_threshold = glass_threshold
        self.artifact_saturation_threshold = artifact_saturation_threshold

    def __call__(self, composite_image: np.ndarray, provenance: PatchProvenance) -> Dict[str, Any]:
        h, w = composite_image.shape[:2]
        single_w = w // 2
        tho_patch = composite_image[:, :single_w]
        he_patch = composite_image[:, single_w:]

        # Analyze H&E channels (R, G, B)
        r = he_patch[:, :, 0].astype(np.float64)
        g = he_patch[:, :, 1].astype(np.float64)
        b = he_patch[:, :, 2].astype(np.float64)

        # 1. Severe Optical Saturation Artifact Detection (sensor dynamic range clipping)
        is_saturated = (r >= self.artifact_saturation_threshold) & (g >= self.artifact_saturation_threshold) & (b >= self.artifact_saturation_threshold)
        if float(np.mean(is_saturated)) > 0.98 and np.std(r) < 1.0:
            return {
                "status": VisionQCStatus.REJECTED_ARTIFACT.value,
                "confidence": 0.95,
                "tissue_ratio": 0.0,
                "nuclei_present": False,
                "artifacts_detected": ["optical_sensor_saturation"],
                "notes": "Severe optical sensor saturation / glare obscuring tissue."
            }

        # 2. Blank Glass Detection:
        # Uniformly white/near-white on all channels with virtually no variance or stain
        is_near_white = (r >= self.glass_threshold) & (g >= self.glass_threshold) & (b >= self.glass_threshold)
        white_fraction = float(np.mean(is_near_white))

        if white_fraction > 0.995:
            # Further verify no cellular nuclei in either THO or H&E
            tho_gray = cv2.cvtColor(tho_patch, cv2.COLOR_RGB2GRAY)
            if np.std(tho_gray) < 4.0 and np.std(b) < 4.0:
                return {
                    "status": VisionQCStatus.REJECTED_GLASS.value,
                    "confidence": 0.99,
                    "tissue_ratio": 0.0,
                    "nuclei_present": False,
                    "artifacts_detected": [],
                    "notes": "Blank glass slide background without cellular or stromal structures."
                }

        # 3. Cellular Stain Signatures:
        # Hematoxylin nuclei: B > R and absorption in R (dark nuclei)
        # Eosin cytoplasm/stroma: Pink/magenta hue with strong Green absorption (R > G, B > G, R > 120)
        nuclei_pixels = (b > r + 10) & (r < 180)
        eosin_pixels = (r > g + 12) & (r > 120)

        nuclei_ratio = float(np.mean(nuclei_pixels))
        eosin_ratio = float(np.mean(eosin_pixels))
        tissue_ratio = nuclei_ratio + eosin_ratio

        if nuclei_ratio > 0.02 and eosin_ratio > 0.05:
            return {
                "status": VisionQCStatus.ACCEPTED_TISSUE.value,
                "confidence": 0.95,
                "tissue_ratio": round(min(1.0, tissue_ratio), 4),
                "nuclei_present": True,
                "artifacts_detected": [],
                "notes": f"Cell nuclei (Hematoxylin: {nuclei_ratio:.1%}) and cytoplasm/stroma (Eosin: {eosin_ratio:.1%}) identified; tissue architecture intact."
            }

        # 4. Strict Directive Compliance:
        # If thin tissue, sparse stroma, faint stain, or ambiguous border:
        # DO NOT DISCARD! Keep as PENDING_VISION_REVIEW
        return {
            "status": VisionQCStatus.PENDING_VISION_REVIEW.value,
            "confidence": 0.70,
            "tissue_ratio": round(min(1.0, tissue_ratio), 4),
            "nuclei_present": bool(nuclei_ratio > 0.005),
            "artifacts_detected": [],
            "notes": "Thin tissue, sparse stroma, or faint staining detected. Preserved without coarse filtering for visual review."
        }


# =====================================================================
# Batch Evaluation & Dataset Publishing
# =====================================================================

def batch_evaluate_candidates(
    candidates: List[CandidatePatchPair],
    evaluator: Callable[[np.ndarray, PatchProvenance], Dict[str, Any]],
    reviewer_name: str = "vision_evaluator"
) -> List[CandidatePatchPair]:
    """Execute Vision Quality Assurance evaluation across all candidates."""
    for candidate in candidates:
        verdict = evaluator(candidate.composite_image, candidate.provenance)
        apply_vision_verdict(candidate.provenance, verdict, reviewer=reviewer_name)
    return candidates


def export_vision_qc_dataset(
    candidates: List[CandidatePatchPair],
    output_dir: Union[str, Path],
    save_composites: bool = True,
    save_individual: bool = True,
    save_manifest: bool = True
) -> Dict[str, Any]:
    """Export evaluated candidate patches, previews, and cryptographic manifest to disk."""
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    composites_dir = out_path / "composites"
    tho_dir = out_path / "tho"
    he_dir = out_path / "he"

    if save_composites:
        composites_dir.mkdir(exist_ok=True)
    if save_individual:
        tho_dir.mkdir(exist_ok=True)
        he_dir.mkdir(exist_ok=True)

    records = []
    status_counts: Dict[str, int] = {s.value: 0 for s in VisionQCStatus}

    for candidate in candidates:
        prov = candidate.provenance
        status_counts[prov.vision_qc_status] = status_counts.get(prov.vision_qc_status, 0) + 1

        if save_composites:
            comp_file = composites_dir / f"{prov.patch_id}_composite.png"
            cv2.imwrite(str(comp_file), cv2.cvtColor(candidate.composite_image, cv2.COLOR_RGB2BGR))
            prov.composite_filename = comp_file.name

        if save_individual:
            tho_file = tho_dir / f"{prov.patch_id}_THO.png"
            he_file = he_dir / f"{prov.patch_id}_HE.png"
            cv2.imwrite(str(tho_file), cv2.cvtColor(candidate.tho_patch, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(he_file), cv2.cvtColor(candidate.he_patch, cv2.COLOR_RGB2BGR))

        records.append(prov.to_dict())

    manifest = {
        "schema": "ctu-vision-patch-qc-v1",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total_patches": len(candidates),
        "status_distribution": status_counts,
        "records": records
    }

    if save_manifest:
        manifest_file = out_path / "manifest.json"
        with manifest_file.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest


def load_candidate_manifest(manifest_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate candidate manifest JSON."""
    p = Path(manifest_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Manifest not found: {p}")

    with p.open("r", encoding="utf-8") as f:
        doc = json.load(f)

    if doc.get("schema") != "ctu-vision-patch-qc-v1":
        raise ValueError(f"Unsupported manifest schema: {doc.get('schema')}")

    return doc

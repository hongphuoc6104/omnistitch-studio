"""Multi-view physical overlap graph & homogeneous 3x3 homography crop sampler.

Strictly enforces **AGENTS.md Engineering Invariant #1**:
- All geometric transforms use full homogeneous ``3x3`` matrices (``float64``) normalized
  such that ``H[2, 2] == 1.0`` and ``|det(H)| > 1e-12``.
- Truncated ``2x3`` affine matrices are explicitly rejected.
- All image warping executes exclusively via ``cv2.warpPerspective`` (never ``warpAffine``).

Exploits CTUMP's ``4,440+`` intra-slide spanning-tree overlap edges (``3,376 train /
428 val / 636 test``) providing repeated physical observations of the exact same cells
under differing vignetting, exposure, and focus margins as a zero-ground-truth geometric
consistency and hallucination calibration oracle.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .cohort_loader import (
    assert_patient_disjoint,
    compute_native_laplacian_variance,
    resolve_contained_path,
)


# =============================================================================
# 1. Strict 3x3 Homogeneous Matrix Contract (AGENTS.md Invariant #1)
# =============================================================================
def validate_homography_3x3(H: Union[np.ndarray, Sequence[Sequence[float]]]) -> np.ndarray:
    """Validate and normalize a homogeneous ``3x3`` projective/affine transform matrix.

    Raises:
        ValueError: If ``H`` is not ``(3, 3)`` (e.g., rejects truncated ``2x3`` matrices),
            contains non-finite entries, has ``|H[2, 2]| <= 1e-12``, or is singular.
    """
    mat = np.asarray(H, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(
            f"Strict 3x3 homogeneous matrix contract violated: got shape {mat.shape} "
            "(2x3 truncated matrices are forbidden)"
        )
    if not bool(np.isfinite(mat).all()):
        raise ValueError("Homography matrix contains non-finite values")
    if abs(float(mat[2, 2])) <= 1e-12:
        raise ValueError(f"Homography H[2, 2] must be non-zero, got {mat[2, 2]!r}")
    normed = mat / float(mat[2, 2])
    det = float(np.linalg.det(normed))
    if abs(det) <= 1e-12:
        raise ValueError(f"Homography matrix is singular (det={det:.3e})")
    return normed


def compose_homographies_3x3(H_ab: np.ndarray, H_bc: np.ndarray) -> np.ndarray:
    """Compose ``H_ac = H_ab @ H_bc`` strictly in homogeneous ``3x3`` float64 coordinates."""
    a = validate_homography_3x3(H_ab)
    b = validate_homography_3x3(H_bc)
    return validate_homography_3x3(a @ b)


def invert_homography_3x3(H: np.ndarray) -> np.ndarray:
    """Compute exact inverse of a validated ``3x3`` homogeneous matrix."""
    mat = validate_homography_3x3(H)
    return validate_homography_3x3(np.linalg.inv(mat))


def project_points_3x3(points_xy: np.ndarray, H_3x3: np.ndarray) -> np.ndarray:
    """Project ``(N, 2)`` Euclidean ``(x, y)`` coordinates via homogeneous ``3x3`` matrix."""
    H = validate_homography_3x3(H_3x3)
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) points array, got {pts.shape}")
    hom = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    proj = (H @ hom.T).T
    w = proj[:, 2:3]
    if np.any(np.abs(w) <= 1e-12):
        raise ValueError("Projective transformation mapped points to infinity (w ≈ 0)")
    return proj[:, :2] / w


def warp_perspective_3x3(
    image: np.ndarray,
    H_3x3: np.ndarray,
    out_hw: Tuple[int, int],
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: Union[int, float, Tuple[float, ...]] = 0,
) -> np.ndarray:
    """Warp ``image`` into target canvas ``(H_out, W_out)`` strictly via ``cv2.warpPerspective``."""
    H = validate_homography_3x3(H_3x3)
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"out_hw must be positive integers, got {out_hw}")
    return cv2.warpPerspective(
        np.asarray(image),
        H,
        dsize=(out_w, out_h),
        flags=int(interpolation),
        borderMode=int(border_mode),
        borderValue=border_value,
    )


def compute_overlap_polygon_and_bbox(
    hw_a: Tuple[int, int],
    hw_b: Tuple[int, int],
    H_b_to_a: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], float]:
    """Compute warped ``B -> A`` valid mask, tight overlap bbox ``(x0, y0, x1, y1)``, and IoU."""
    H = validate_homography_3x3(H_b_to_a)
    ha, wa = int(hw_a[0]), int(hw_a[1])
    hb, wb = int(hw_b[0]), int(hw_b[1])
    mask_b = np.full((hb, wb), 255, dtype=np.uint8)
    warped_b = warp_perspective_3x3(
        mask_b, H, (ha, wa), interpolation=cv2.INTER_NEAREST, border_value=0
    )
    valid = warped_b > 127
    inter_area = float(np.sum(valid))
    if inter_area <= 0.0:
        return valid, (0, 0, 0, 0), 0.0

    ys, xs = np.nonzero(valid)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    # Estimate warped B area via projected corners
    corners_b = np.asarray(
        [[0.0, 0.0], [float(wb), 0.0], [float(wb), float(hb)], [0.0, float(hb)]],
        dtype=np.float64,
    )
    proj = project_points_3x3(corners_b, H)
    area_b_proj = 0.5 * abs(
        float(
            np.dot(proj[:, 0], np.roll(proj[:, 1], -1))
            - np.dot(proj[:, 1], np.roll(proj[:, 0], -1))
        )
    )
    union_area = max(float(ha * wa) + area_b_proj - inter_area, 1.0)
    iou = float(np.clip(inter_area / union_area, 0.0, 1.0))
    return valid, (x0, y0, x1, y1), iou


def estimate_homography_3x3_ransac(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    max_features: int = 1000,
    ransac_reproj_thresh: float = 3.0,
) -> Tuple[np.ndarray, int, float]:
    """Estimate homogeneous ``3x3`` homography ``H_b_to_a`` via ORB + RANSAC."""
    gray_a = (
        cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY) if img_a.ndim == 3 else np.asarray(img_a)
    )
    gray_b = (
        cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY) if img_b.ndim == 3 else np.asarray(img_b)
    )
    orb = cv2.ORB_create(nfeatures=int(max_features))
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        raise ValueError("Insufficient ORB keypoints to estimate 3x3 homography")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des_b, des_a), key=lambda m: m.distance)
    if len(matches) < 8:
        raise ValueError(f"Insufficient ORB matches ({len(matches)} < 8)")

    top_k = matches[: min(len(matches), 250)]
    pts_b = np.float32([kp_b[m.queryIdx].pt for m in top_k]).reshape(-1, 1, 2)
    pts_a = np.float32([kp_a[m.trainIdx].pt for m in top_k]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_reproj_thresh)
    )
    if H is None or mask is None:
        raise ValueError("RANSAC failed to estimate a valid 3x3 homography")
    H_valid = validate_homography_3x3(H)
    inliers = mask.ravel().astype(bool)
    n_inliers = int(np.sum(inliers))
    if n_inliers < 4:
        raise ValueError(f"Too few RANSAC inliers ({n_inliers})")

    proj_b = project_points_3x3(pts_b.reshape(-1, 2)[inliers], H_valid)
    reproj_err = float(np.mean(np.linalg.norm(proj_b - pts_a.reshape(-1, 2)[inliers], axis=1)))
    return H_valid, n_inliers, reproj_err


# =============================================================================
# 2. Multi-View Overlap Graph Data Structures & Crop Extractor
# =============================================================================
@dataclass(frozen=True)
class OverlapEdge:
    """Single physical intra-slide overlap pair connecting two sensor FOVs via ``3x3`` H."""

    edge_id: str
    patient_uid: str
    split: str
    magnification: str
    stain_domain: str
    src_frame_a: str
    src_frame_b: str
    H_b_to_a: np.ndarray
    overlap_iou: float = 0.0
    reproj_error_px: float = 0.0
    focus_var_a: float = 0.0
    focus_var_b: float = 0.0
    vignette_delta: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "H_b_to_a", validate_homography_3x3(self.H_b_to_a))
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"Invalid edge split: {self.split!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "patient_uid": self.patient_uid,
            "split": self.split,
            "magnification": self.magnification,
            "stain_domain": self.stain_domain,
            "src_frame_a": self.src_frame_a,
            "src_frame_b": self.src_frame_b,
            "H_b_to_a": self.H_b_to_a.tolist(),
            "overlap_iou": float(self.overlap_iou),
            "reproj_error_px": float(self.reproj_error_px),
            "focus_var_a": float(self.focus_var_a),
            "focus_var_b": float(self.focus_var_b),
            "vignette_delta": float(self.vignette_delta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OverlapEdge":
        return cls(
            edge_id=str(data["edge_id"]),
            patient_uid=str(data["patient_uid"]),
            split=str(data["split"]),
            magnification=str(data.get("magnification", "10X")),
            stain_domain=str(data.get("stain_domain", "unstained")),
            src_frame_a=str(data["src_frame_a"]),
            src_frame_b=str(data["src_frame_b"]),
            H_b_to_a=validate_homography_3x3(data["H_b_to_a"]),
            overlap_iou=float(data.get("overlap_iou", 0.0)),
            reproj_error_px=float(data.get("reproj_error_px", 0.0)),
            focus_var_a=float(data.get("focus_var_a", 0.0)),
            focus_var_b=float(data.get("focus_var_b", 0.0)),
            vignette_delta=float(data.get("vignette_delta", 0.0)),
        )


@dataclass
class OverlapGraph:
    """Patient-disjoint collection of physical intra-slide overlap edges."""

    edges: List[OverlapEdge] = field(default_factory=list)
    schema_version: str = "ctup_overlap_graph_v1"

    def __post_init__(self) -> None:
        self.validate_patient_disjoint()

    def validate_patient_disjoint(self) -> None:
        tr = [e.patient_uid for e in self.edges if e.split == "train"]
        va = [e.patient_uid for e in self.edges if e.split == "val"]
        te = [e.patient_uid for e in self.edges if e.split == "test"]
        assert_patient_disjoint(tr, va, te)

    def filter_edges(
        self,
        *,
        split: Optional[str] = None,
        magnification: Optional[str] = None,
        stain_domain: Optional[str] = None,
        max_reproj_error_px: Optional[float] = None,
    ) -> List[OverlapEdge]:
        out: List[OverlapEdge] = []
        for edge in self.edges:
            if split is not None and edge.split != split:
                continue
            if magnification is not None and edge.magnification != magnification:
                continue
            if stain_domain is not None and edge.stain_domain != stain_domain:
                continue
            if max_reproj_error_px is not None and edge.reproj_error_px > float(max_reproj_error_px):
                continue
            out.append(edge)
        return out

    def split_summary(self) -> Dict[str, int]:
        counts = {"train": 0, "val": 0, "test": 0}
        for edge in self.edges:
            counts[edge.split] += 1
        return counts

    def save_json(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "split_summary": self.split_summary(),
            "edges": [e.to_dict() for e in self.edges],
        }
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return out_path

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "OverlapGraph":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)

        schema_ver = str(raw.get("schema_version", "ctup_overlap_graph_v1"))
        if "edges" in raw and isinstance(raw["edges"], list):
            edges = [OverlapEdge.from_dict(item) for item in raw["edges"]]
            return cls(edges=edges, schema_version=schema_ver)

        # Support grouped spanning-tree format (ctup_overlap_manifest_v1.0: 3,376/428/636)
        if "groups" in raw and isinstance(raw["groups"], list):
            edges = []
            eye3 = np.eye(3, dtype=np.float64)
            for g in raw["groups"]:
                pat_uid = str(g["patient_uid"])
                split = str(g["split"])
                mag = str(g.get("magnification", "10X"))
                raw_stain = str(g.get("stain", "unstained")).lower()
                domain = "he" if ("he" in raw_stain or "h&e" in raw_stain) else "unstained"
                g_hash = str(g.get("group_hash", "grp"))
                for comp in g.get("components", []):
                    comp_id = str(comp.get("component_id", "comp"))
                    frames_by_id = {
                        str(fr["source_id"]): str(fr.get("file", fr["source_id"]))
                        for fr in comp.get("frames", [])
                    }
                    for e_idx, pair in enumerate(comp.get("chain_edges", [])):
                        if isinstance(pair, Mapping):
                            src_a = str(pair["src_a"])
                            src_b = str(pair["src_b"])
                            H_mat = validate_homography_3x3(pair.get("H_b_to_a", eye3))
                        else:
                            src_a = str(pair[0])
                            src_b = str(pair[1])
                            H_mat = eye3
                        edges.append(
                            OverlapEdge(
                                edge_id=f"{g_hash}_{comp_id}_{e_idx:04d}",
                                patient_uid=pat_uid,
                                split=split,
                                magnification=mag,
                                stain_domain=domain,
                                src_frame_a=frames_by_id.get(src_a, src_a),
                                src_frame_b=frames_by_id.get(src_b, src_b),
                                H_b_to_a=H_mat,
                            )
                        )
            return cls(edges=edges, schema_version=schema_ver)

        raise ValueError(f"Unsupported overlap manifest format in {path}")

    @classmethod
    def build_synthetic(
        cls,
        *,
        n_train_edges: int = 12,
        n_val_edges: int = 4,
        n_test_edges: int = 4,
        seed: int = 2026,
    ) -> "OverlapGraph":
        """Build a deterministic patient-disjoint synthetic overlap graph for CPU tests."""
        rng = np.random.default_rng(int(seed))
        edges: List[OverlapEdge] = []
        specs = [
            ("train", int(n_train_edges), 1),
            ("val", int(n_val_edges), 36),
            ("test", int(n_test_edges), 41),
        ]
        for split, n_edges, pat_base in specs:
            for idx in range(n_edges):
                pat_num = pat_base + (idx % 5)
                tx = float(rng.uniform(-24.0, 24.0))
                ty = float(rng.uniform(-24.0, 24.0))
                theta = float(rng.uniform(-0.04, 0.04))
                c, s = math.cos(theta), math.sin(theta)
                H = np.asarray(
                    [
                        [c, -s, tx],
                        [s, c, ty],
                        [1e-6 * float(rng.uniform(-1.0, 1.0)), 1e-6 * float(rng.uniform(-1.0, 1.0)), 1.0],
                    ],
                    dtype=np.float64,
                )
                edges.append(
                    OverlapEdge(
                        edge_id=f"{split}_edge_{idx:04d}",
                        patient_uid=f"PAT_{pat_num:02d}",
                        split=split,
                        magnification="10X",
                        stain_domain="unstained",
                        src_frame_a=f"{split}/PAT_{pat_num:02d}/fov_{idx:03d}_a.png",
                        src_frame_b=f"{split}/PAT_{pat_num:02d}/fov_{idx:03d}_b.png",
                        H_b_to_a=H,
                        overlap_iou=0.62,
                        reproj_error_px=0.35,
                        focus_var_a=110.0,
                        focus_var_b=96.0,
                        vignette_delta=0.14,
                    )
                )
        return cls(edges=edges, schema_version="ctup_overlap_graph_synthetic_v1")


def extract_aligned_overlap_crop_pair(
    img_a: np.ndarray,
    img_b: np.ndarray,
    H_b_to_a: np.ndarray,
    *,
    crop_size: int = 256,
    rng: Optional[np.random.Generator] = None,
    min_valid_fraction: float = 0.50,
) -> Dict[str, Any]:
    """Extract an aligned same-cell overlap pair ``(crop_a, crop_b_warped)`` via ``3x3`` warp.

    Strictly uses ``cv2.warpPerspective`` on the full homogeneous ``3x3`` matrix
    ``T_crop @ H_b_to_a`` so ``crop_b_warped`` lands in the exact native coordinate frame
    of ``crop_a`` without double resampling.
    """
    H = validate_homography_3x3(H_b_to_a)
    ha, wa = int(img_a.shape[0]), int(img_a.shape[1])
    hb, wb = int(img_b.shape[0]), int(img_b.shape[1])
    cs = min(int(crop_size), ha, wa)

    valid_full, (x0, y0, x1, y1), iou = compute_overlap_polygon_and_bbox((ha, wa), (hb, wb), H)
    if iou <= 0.0:
        raise ValueError("Frames A and B have zero physical overlap under H_b_to_a")

    gen = rng if rng is not None else np.random.default_rng(2026)

    # Sample crop top-left within overlap bounding box to maximize valid same-cell pixels
    best_origin: Optional[Tuple[int, int]] = None
    best_frac = -1.0
    max_x = max(0, wa - cs)
    max_y = max(0, ha - cs)
    cand_x_lo = min(max_x, max(0, x0))
    cand_x_hi = min(max_x, max(cand_x_lo, x1 - cs))
    cand_y_lo = min(max_y, max(0, y0))
    cand_y_hi = min(max_y, max(cand_y_lo, y1 - cs))

    for _ in range(16):
        cx0 = int(gen.integers(cand_x_lo, cand_x_hi + 1))
        cy0 = int(gen.integers(cand_y_lo, cand_y_hi + 1))
        frac = float(np.mean(valid_full[cy0 : cy0 + cs, cx0 : cx0 + cs]))
        if frac > best_frac:
            best_frac = frac
            best_origin = (cx0, cy0)
        if frac >= min_valid_fraction:
            break

    assert best_origin is not None
    cx0, cy0 = best_origin
    crop_a = np.ascontiguousarray(img_a[cy0 : cy0 + cs, cx0 : cx0 + cs])

    # Compose exact crop translation T(-cx0, -cy0) with H_b_to_a in 3x3 homogeneous coords
    T_crop = np.asarray(
        [[1.0, 0.0, -float(cx0)], [0.0, 1.0, -float(cy0)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_crop = compose_homographies_3x3(T_crop, H)

    crop_b_warped = warp_perspective_3x3(
        img_b, H_crop, (cs, cs), interpolation=cv2.INTER_LINEAR, border_value=0
    )
    valid_mask = (
        warp_perspective_3x3(
            np.full((hb, wb), 255, dtype=np.uint8),
            H_crop,
            (cs, cs),
            interpolation=cv2.INTER_NEAREST,
            border_value=0,
        )
        > 127
    )

    valid_fraction = float(np.mean(valid_mask))
    if valid_fraction < 1e-4:
        raise ValueError("Extracted crop has negligible valid overlap pixels")

    focus_a = compute_native_laplacian_variance(crop_a, tissue_mask=valid_mask.astype(np.float64))
    # AGENTS.md §2.2: measure focus_b strictly on unwarped native 1:1 sensor pixels of img_b
    # (never on bilinearly interpolated crop_b_warped, which suppresses Laplacian variance ~15%).
    H_a_crop_to_b = np.linalg.inv(H_crop)
    mask_b_full = (
        warp_perspective_3x3(
            (valid_mask.astype(np.uint8) * 255),
            H_a_crop_to_b,
            (hb, wb),
            interpolation=cv2.INTER_NEAREST,
            border_value=0,
        )
        > 127
    )
    ys_b, xs_b = np.nonzero(mask_b_full)
    if ys_b.size >= 16:
        y0_b = max(0, int(ys_b.min()) - 1)
        y1_b = min(hb, int(ys_b.max()) + 2)
        x0_b = max(0, int(xs_b.min()) - 1)
        x1_b = min(wb, int(xs_b.max()) + 2)
        native_b_roi = np.ascontiguousarray(img_b[y0_b:y1_b, x0_b:x1_b])
        mask_b_roi = mask_b_full[y0_b:y1_b, x0_b:x1_b].astype(np.float64)
        focus_b = compute_native_laplacian_variance(native_b_roi, tissue_mask=mask_b_roi)
    else:
        focus_b = compute_native_laplacian_variance(img_b)

    return {
        "crop_a": crop_a,
        "crop_b_warped": crop_b_warped,
        "valid_mask": valid_mask,
        "H_crop_b_to_a": H_crop,
        "origin_xy": (cx0, cy0),
        "valid_fraction": valid_fraction,
        "overlap_iou": iou,
        "focus_var_a": focus_a,
        "focus_var_b": focus_b,
    }


def _synthesize_overlap_frame_pair(
    frame_hw: Tuple[int, int],
    H_b_to_a: np.ndarray,
    rng: np.random.Generator,
    vignette_delta: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a physically warped pair ``(img_a, img_b)`` obeying ``H_b_to_a`` + vignetting."""
    h, w = int(frame_hw[0]), int(frame_hw[1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Underlying ground-truth tissue scene on canvas A
    scene = np.full((h, w, 3), 0.76, dtype=np.float32)
    for _ in range(5):
        cy = float(rng.uniform(0.15 * h, 0.85 * h))
        cx = float(rng.uniform(0.15 * w, 0.85 * w))
        rad = float(rng.uniform(0.08 * h, 0.18 * h))
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        scene[(dist >= rad * 0.5) & (dist <= rad)] *= 0.78
    for _ in range(18):
        cy = float(rng.uniform(10, h - 10))
        cx = float(rng.uniform(10, w - 10))
        rad = float(rng.uniform(2.5, 5.0))
        scene[((yy - cy) ** 2 + (xx - cx) ** 2) <= rad * rad] *= 0.62

    # View A: center-bright with gentle vignette
    rad_a = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
    img_a_f = np.clip(scene * (1.0 - 0.05 * rad_a[..., None]), 0.02, 0.99)
    img_a = np.round(img_a_f * 255.0).astype(np.uint8)

    # View B: warp scene A -> B via exact inverse H_a_to_b and apply stronger corner vignetting
    H_a_to_b = invert_homography_3x3(H_b_to_a)
    scene_b = warp_perspective_3x3(
        scene,
        H_a_to_b,
        (h, w),
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_REFLECT_101,
    )
    rad_b = ((xx - 0.35 * w) / (0.65 * w)) ** 2 + ((yy - 0.35 * h) / (0.65 * h)) ** 2
    gain_b = 1.0 - float(vignette_delta) * np.clip(rad_b, 0.0, 1.5)[..., None]
    noise_b = rng.normal(0.0, 0.01, size=(h, w, 3)).astype(np.float32)
    img_b = np.round(np.clip(scene_b * gain_b + noise_b, 0.02, 0.99) * 255.0).astype(np.uint8)
    return img_a, img_b


class OverlapPairDataset(Dataset):
    """PyTorch Dataset yielding aligned same-cell multi-view overlap pairs ``(view_a, view_b)``."""

    def __init__(
        self,
        graph: OverlapGraph,
        split: str = "train",
        *,
        data_root: Optional[Union[str, Path]] = None,
        crop_size: int = 128,
        synthetic: bool = False,
        seed: int = 2026,
    ) -> None:
        self.graph = graph
        self.split = split
        self.edges = graph.filter_edges(split=split)
        if not self.edges:
            raise ValueError(f"OverlapGraph has 0 edges for split={split!r}")
        self.data_root = Path(data_root).resolve() if data_root is not None else None
        self.crop_size = int(crop_size)
        self.synthetic = bool(synthetic) or (self.data_root is None)
        if not self.synthetic and self.data_root is not None and not self.data_root.is_dir():
            raise FileNotFoundError(
                f"OverlapPairDataset data_root directory does not exist: {str(self.data_root)!r}"
            )
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.edges)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        edge = self.edges[int(index)]
        rng = np.random.default_rng(self.seed + int(index) * 131)

        if not self.synthetic and self.data_root is not None:
            pa = resolve_contained_path(self.data_root, edge.src_frame_a, require_image_ext=True)
            pb = resolve_contained_path(self.data_root, edge.src_frame_b, require_image_ext=True)
            bgr_a = cv2.imread(str(pa), cv2.IMREAD_COLOR)
            if bgr_a is None:
                raise FileNotFoundError(f"Failed to read overlap frame A: {pa}")
            bgr_b = cv2.imread(str(pb), cv2.IMREAD_COLOR)
            if bgr_b is None:
                raise FileNotFoundError(f"Failed to read overlap frame B: {pb}")
            img_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)
        else:
            side = max(self.crop_size + 64, 192)
            img_a, img_b = _synthesize_overlap_frame_pair(
                (side, side), edge.H_b_to_a, rng, vignette_delta=edge.vignette_delta
            )

        pair = extract_aligned_overlap_crop_pair(
            img_a,
            img_b,
            edge.H_b_to_a,
            crop_size=self.crop_size,
            rng=rng,
            min_valid_fraction=0.45,
        )

        view_a = (
            torch.from_numpy(pair["crop_a"].astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .contiguous()
        )
        view_b = (
            torch.from_numpy(pair["crop_b_warped"].astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .contiguous()
        )
        valid_mask = torch.from_numpy(pair["valid_mask"].astype(np.float32)[None, ...])

        return {
            "view_a": view_a,
            "view_b_warped": view_b,
            "valid_mask": valid_mask,
            "H_crop_b_to_a": torch.from_numpy(pair["H_crop_b_to_a"].astype(np.float64)),
            "edge_id": edge.edge_id,
            "patient_uid": edge.patient_uid,
            "split": edge.split,
            "focus_var_a": float(pair["focus_var_a"]),
            "focus_var_b": float(pair["focus_var_b"]),
        }

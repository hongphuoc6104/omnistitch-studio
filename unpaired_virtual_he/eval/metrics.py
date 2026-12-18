"""Unpaired KID sweep, feature-manifold distances, and native 1:1 crop photometry (Table 3-4).

Corresponds to Section 3.4, Table 3 (raw unpaired sweep), and Table 4 (A1-A6, B1-B6).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def polynomial_mmd_kid(feats_fake: np.ndarray, feats_real: np.ndarray) -> float:
    """Unbiased cubic-polynomial MMD^2 (Kernel Inception Distance; Binkowski et al., ICLR 2018)."""
    x = np.asarray(feats_fake, dtype=np.float64)
    y = np.asarray(feats_real, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"Expected matching 2D feature matrices, got {x.shape} vs {y.shape}")
    m, d = x.shape
    n = y.shape[0]
    if m < 2 or n < 2:
        raise ValueError(f"KID requires >= 2 samples per set, got m={m}, n={n}")

    inv_d = 1.0 / float(d)
    k_xx = (x @ x.T * inv_d + 1.0) ** 3
    k_yy = (y @ y.T * inv_d + 1.0) ** 3
    k_xy = (x @ y.T * inv_d + 1.0) ** 3

    sum_xx = (float(k_xx.sum()) - float(np.trace(k_xx))) / float(m * (m - 1))
    sum_yy = (float(k_yy.sum()) - float(np.trace(k_yy))) / float(n * (n - 1))
    sum_xy = float(k_xy.mean())
    return float(sum_xx + sum_yy - 2.0 * sum_xy)


def compute_kid_bootstrap(
    feats_fake: np.ndarray,
    feats_real: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Full-bank unbiased KID with deterministic bootstrap 95% confidence interval (Table 3)."""
    x = np.asarray(feats_fake, dtype=np.float64)
    y = np.asarray(feats_real, dtype=np.float64)
    point = polynomial_mmd_kid(x, y)

    m, d = x.shape
    n = y.shape[0]
    inv_d = 1.0 / float(d)
    k_xx = (x @ x.T * inv_d + 1.0) ** 3
    k_yy = (y @ y.T * inv_d + 1.0) ** 3
    k_xy = (x @ y.T * inv_d + 1.0) ** 3

    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        ix = rng.integers(0, m, size=m)
        iy = rng.integers(0, n, size=n)
        s_xx = k_xx[np.ix_(ix, ix)]
        s_yy = k_yy[np.ix_(iy, iy)]
        s_xy = k_xy[np.ix_(ix, iy)]
        t_xx = (float(s_xx.sum()) - float(np.trace(s_xx))) / float(m * (m - 1))
        t_yy = (float(s_yy.sum()) - float(np.trace(s_yy))) / float(n * (n - 1))
        boots[b] = t_xx + t_yy - 2.0 * float(s_xy.mean())

    lo, hi = [float(v) for v in np.percentile(boots, [2.5, 97.5])]
    return {
        "kid": round(point, 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "n_fake": int(m),
        "n_real": int(n),
        "n_boot": int(n_boot),
    }


def phikon_manifold_distances(
    feats_a: np.ndarray,
    feats_b: np.ndarray,
    feats_real: np.ndarray,
    *,
    k_nn: int = 5,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Paired per-crop cosine centroid distance, k-NN distance, and cubic kernel similarity."""
    fa = np.asarray(feats_a, dtype=np.float64)
    fb = np.asarray(feats_b, dtype=np.float64)
    fr = np.asarray(feats_real, dtype=np.float64)
    na = fa / np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-12)
    nb = fb / np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-12)
    nr = fr / np.maximum(np.linalg.norm(fr, axis=1, keepdims=True), 1e-12)

    centroid = nr.mean(axis=0)
    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
    d_cos_a = 1.0 - (na @ centroid)
    d_cos_b = 1.0 - (nb @ centroid)

    sim_ar = na @ nr.T
    sim_br = nb @ nr.T
    k = min(max(1, int(k_nn)), nr.shape[0])
    d_knn_a = 1.0 - np.partition(sim_ar, -k, axis=1)[:, -k:].mean(axis=1)
    d_knn_b = 1.0 - np.partition(sim_br, -k, axis=1)[:, -k:].mean(axis=1)

    dim = float(fa.shape[1])
    k_poly_a = (((fa @ fr.T) / dim + 1.0) ** 3).mean(axis=1)
    k_poly_b = (((fb @ fr.T) / dim + 1.0) ** 3).mean(axis=1)
    return {
        "cosine_dist_to_real_centroid": (d_cos_a, d_cos_b),
        "knn5_cosine_dist_to_real": (d_knn_a, d_knn_b),
        "poly3_kernel_sim_to_real": (k_poly_a, k_poly_b),
    }


def split_spatial_blocks(rgb_u8: np.ndarray, block: int = 96) -> List[np.ndarray]:
    """Partition an image into non-overlapping ``block x block`` spatial blocks (Table 4)."""
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    out: List[np.ndarray] = []
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            out.append(rgb_u8[y : y + block, x : x + block])
    return out


def tissue_laplacian_var(
    rgb_u8: np.ndarray,
    tissue_mask: Optional[np.ndarray] = None,
    erode_px: int = 0,
) -> float:
    """Compute native 1:1 Laplacian variance strictly inside tissue pixels (never downsampled)."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    if tissue_mask is None:
        m = (gray < 228).astype(np.uint8)
    else:
        m = (np.asarray(tissue_mask) > 0).astype(np.uint8)
    if erode_px > 0:
        k = 2 * int(erode_px) + 1
        m = cv2.erode(m, np.ones((k, k), dtype=np.uint8), iterations=1)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    if int(m.sum()) >= 32:
        return float(np.var(lap[m > 0]))
    return float(np.var(lap))


def gland_sobel_p90(rgb_u8: np.ndarray) -> float:
    """90th-percentile Sobel gradient magnitude quantifying glandular-edge contrast (Section 4.2)."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    return float(np.percentile(gmag, 90.0))


def glass_luma_and_chroma_error(
    pred_u8: np.ndarray,
    input_u8: np.ndarray,
    glass_mask: np.ndarray,
) -> Dict[str, float]:
    """Measure open-glass luminance drift and residual chroma error on unstained glass."""
    mg = np.asarray(glass_mask) > 0
    if int(mg.sum()) < 16:
        return {"glass_luma_err": 0.0, "glass_chroma_err": 0.0}
    p01 = pred_u8[mg].astype(np.float32) / 255.0
    i01 = input_u8[mg].astype(np.float32) / 255.0
    l_p = 0.299 * p01[:, 0] + 0.587 * p01[:, 1] + 0.114 * p01[:, 2]
    l_i = 0.299 * i01[:, 0] + 0.587 * i01[:, 1] + 0.114 * i01[:, 2]
    luma_err = float(np.mean(np.abs(l_p - l_i)))
    chroma_err = float(np.median(p01.max(axis=1) - p01.min(axis=1)))
    return {
        "glass_luma_err": round(luma_err, 5),
        "glass_chroma_err": round(chroma_err, 5),
    }

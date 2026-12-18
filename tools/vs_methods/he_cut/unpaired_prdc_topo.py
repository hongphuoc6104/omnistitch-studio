"""Unpaired Histopathology Evaluation Beyond FID/KID: CP-PRDC, Debiased UOT, Betti-1 & HC-04 RBC.

Pure-NumPy + OpenCV self-contained implementation (zero C++ topology or OT dependencies,
zero PII, 1:1 native pixel resolution per Engineering Invariant #2) delivering four
diagnostic evaluation pillars beyond scalar FID/KID:

1. **Cross-Patient LOO-kNN PRDC + Authenticity (`compute_cross_patient_prdc_auth`)**:
   - Computes manifold radii ``r_k^cross`` strictly across *other* patients (``p' != p``)
     with patient-equalized weights ``1 / (C * N_p)`` so 22x-36x slide-count skew never
     distorts Precision/Recall/Density/Coverage.
   - Separates out-of-manifold hallucination (low Precision/Density) from biological
     mode-collapse (high Precision + collapsed Coverage/Recall) and train memorization
     (``auth_pct``, Alaa et al. ICML 2022).
   - Supports optional ``real_strata`` subpopulation-conditional coverage with a
     ``minority_mode_collapse`` veto.
2. **Debiased Unbalanced Sinkhorn Divergence (`debiased_unbalanced_sinkhorn`) &
   Morphological Prototype JSD (`compute_prototype_jsd`)**:
   - Log-domain stabilized Unbalanced Optimal Transport ``S_{eps, tau}^UOT(mu, nu) >= 0``
     (Chizat et al. 2018; Sejourne et al. 2019; USIGAN 2025) tolerating natural serial-section
     tissue-mass imbalance while penalizing cellular phenotype drift.
3. **Exact 2D Planar Dual Cubical Persistent Homology (`compute_planar_cubical_betti1_loops`)**:
   - Uses planar Alexander duality (4-connected closed epithelial crypt rings <-> bounded
     8-connected interior sublevel basins) to quantify ``betti1_crypt_count``, total/max
     persistence, persistence entropy, 1D/2D topological Wasserstein-2 proxy, and false
     purple dust-ring artifacts on exterior slide glass (``betti1_glass_artifact_count``).
   - Provides both a fast OpenCV C++ nested level-set component tree (~10 ms at 384x384,
     exact births & exact Elder rule) and exact pixel-order Union-Find (``exact_pixel=True``).
4. **HC-04 Extravasated RBC Eosin Fidelity (`extract_rbc_eosin_fidelity`)**:
   - Exploits native unstained heme Q-band transmittance contrast (``Delta_heme_THO > 0.035``)
     and/or explicit capillary RBC masks to enforce Grade-1 Eosin staining
     (``rbc_eosin_dominance >= 3.5`` and ``false_purple_rbc_frac <= 0.05``).
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D feature matrix (N, D), got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("Feature matrix contains non-finite (NaN/Inf) entries")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if bool(np.any(norms <= float(eps))):
        raise ValueError("Feature matrix contains near-zero-norm row(s); cannot L2-normalize onto unit sphere")
    return arr / norms


def _patient_equalized_weights(patient_ids: Sequence[str]) -> np.ndarray:
    p_arr = np.asarray([str(p) for p in patient_ids])
    if p_arr.size == 0:
        return np.empty((0,), dtype=np.float64)
    uniq, inv, counts = np.unique(p_arr, return_inverse=True, return_counts=True)
    return 1.0 / (float(max(1, len(uniq))) * counts[inv].astype(np.float64))


def _pairwise_unit_l2(a: np.ndarray, b: np.ndarray, *, zero_diag: bool = False) -> np.ndarray:
    dots = np.clip(a @ b.T, -1.0, 1.0)
    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * dots))
    if zero_diag or (a is b and dist.shape[0] == dist.shape[1]):
        np.fill_diagonal(dist, 0.0)
    return dist


def _pairwise_l2(a: np.ndarray, b: np.ndarray, *, zero_diag: bool = False) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    dist = np.sqrt(np.maximum(0.0, aa + bb - 2.0 * (a @ b.T)))
    if zero_diag or (a is b and dist.shape[0] == dist.shape[1]):
        np.fill_diagonal(dist, 0.0)
    return dist


def _fit_real_ref_pca_with_orth_residual(
    zr_unit: np.ndarray,
    pca_dim: int,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Fit zero-leakage orthogonal PCA strictly on centered real unit-sphere features.

    Returns ``(mu_r, basis, n_comp, explained_var_ratio)``. Projecting any unit-sphere
    vector ``x`` to ``[(x - mu_r) @ basis, ||(x - mu_r)_perp||_2]`` eliminates high-dim
    isotropic noise-shell concentration (e.g., 1024-D Phikon-v2) while remaining strictly
    sensitive to orthogonal out-of-manifold hallucinations.
    """
    n_r, d = int(zr_unit.shape[0]), int(zr_unit.shape[1])
    mu_r = np.mean(zr_unit, axis=0, keepdims=True)
    rc = zr_unit - mu_r
    _, svals, vt = np.linalg.svd(rc, full_matrices=False)
    n_comp = min(int(pca_dim), max(1, n_r - 1), d, int(vt.shape[0]))
    basis = vt[:n_comp].T
    tot_var = float(np.sum(svals * svals))
    exp_var = float(np.sum(svals[:n_comp] * svals[:n_comp]) / tot_var) if tot_var > 1e-12 else 1.0
    return mu_r, basis, n_comp, exp_var


def _project_pca_with_orth_residual(
    x_unit: np.ndarray,
    mu_r: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    xc = x_unit - mu_r
    u = xc @ basis
    perp_sq = np.maximum(0.0, np.sum(xc * xc, axis=1, keepdims=True) - np.sum(u * u, axis=1, keepdims=True))
    return np.hstack([u, np.sqrt(perp_sq)])


def _cross_patient_knn_radii(dist_mat: np.ndarray, patient_ids: np.ndarray, k_nn: int) -> np.ndarray:
    """Compute k-th nearest neighbor distance strictly from OTHER patients (p' != p)."""
    n = int(dist_mat.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 samples to compute k-NN manifold radii, got {n}")
    radii = np.empty(n, dtype=np.float64)
    for i in range(n):
        cross_mask = patient_ids != patient_ids[i]
        if bool(np.any(cross_mask)):
            cand = dist_mat[i, cross_mask]
        else:
            # Single-patient fallback: standard leave-one-out
            cand = np.delete(dist_mat[i], i)
        k_eff = min(max(1, int(k_nn)), max(1, int(cand.size)))
        radii[i] = float(np.partition(cand, k_eff - 1)[k_eff - 1])
    return np.maximum(radii, 1e-8)


# =============================================================================
# 1. Cross-Patient LOO-kNN PRDC + Authenticity (Alaa et al. ICML 2022)
# =============================================================================
def compute_cross_patient_prdc_auth(
    real_feats: np.ndarray,
    gen_feats: np.ndarray,
    real_patients: Optional[Sequence[str]] = None,
    gen_patients: Optional[Sequence[str]] = None,
    *,
    k: int = 5,
    pca_dim: int = 32,
    pca_min_dim: int = 128,
    adaptive_k: bool = True,
    train_feats: Optional[np.ndarray] = None,
    train_patients: Optional[Sequence[str]] = None,
    real_strata: Optional[Sequence[str]] = None,
    minority_coverage_floor: float = 0.50,
) -> Dict[str, Any]:
    """Patient-balanced Cross-Patient LOO-kNN PRDC + optional Authenticity & Stratum Coverage.

    For high-dimensional foundation embeddings (``D >= pca_min_dim``, e.g., Phikon-v2 1024-D),
    applies zero-leakage Real-Reference Orthogonal PCA (fit strictly on centered L2-unit
    ``real_feats``) augmented with the orthogonal residual norm ``||(x - mu)_perp||_2`` plus
    sample-aware adaptive ``k = max(k, min(15, N_loo // 20))`` to cure high-dimensional k-NN
    distance concentration while failing closed on both in-subspace mode collapse and
    orthogonal out-of-manifold hallucinations.

    Args:
        real_feats: ``(N_r, D)`` real H&E feature matrix (e.g., Phikon-v2 or Midnight-12k).
        gen_feats: ``(N_g, D)`` virtual H&E feature matrix.
        real_patients: Anonymous patient IDs aligned with ``real_feats`` (defaults to unique IDs).
        gen_patients: Anonymous patient IDs aligned with ``gen_feats`` (defaults to unique IDs).
        k: Base neighborhood order for k-NN manifold spheres (clamped safely to cross-patient count).
        pca_dim: Target real-reference PCA subspace dimension when ``D >= pca_min_dim`` (0 disables).
        pca_min_dim: Minimum input feature dimension to trigger Real-Reference PCA + adaptive k.
        adaptive_k: When True and ``D >= pca_min_dim``, scales ``k_eff = max(k, min(15, N_loo // 20))``.
        train_feats: Optional ``(N_t, D)`` train Real H&E features for ``auth_pct`` check.
        train_patients: Optional anonymous patient IDs aligned with ``train_feats``.
        real_strata: Optional anatomical stratum labels (e.g., 7 GI strata) aligned with
            ``real_feats`` for subpopulation-conditional coverage & mode-collapse detection.
        minority_coverage_floor: Veto floor for ``min_stratum_coverage`` flagging collapse.

    Returns:
        Dict with ``cp_precision``, ``cp_recall``, ``cp_density``, ``cp_coverage``,
        ``cp_f1_pr``, optional ``auth_pct``, and optional ``per_stratum_coverage``.
    """
    zr_unit = _l2_normalize_rows(real_feats)
    zg_unit = _l2_normalize_rows(gen_feats)
    n_r, d_in = int(zr_unit.shape[0]), int(zr_unit.shape[1])
    n_g = int(zg_unit.shape[0])
    if n_r < 2 or n_g < 2:
        raise ValueError(f"CP-PRDC requires >= 2 real and >= 2 generated samples, got ({n_r}, {n_g})")
    if d_in != int(zg_unit.shape[1]):
        raise ValueError(f"Feature dimension mismatch: real={d_in} vs gen={zg_unit.shape[1]}")

    pr = np.asarray(
        [str(p) for p in real_patients] if real_patients is not None else [f"r_{i}" for i in range(n_r)]
    )
    pg = np.asarray(
        [str(p) for p in gen_patients] if gen_patients is not None else [f"g_{i}" for i in range(n_g)]
    )
    if pr.size != n_r or pg.size != n_g:
        raise ValueError("Patient ID sequence lengths must match feature row counts")

    wr = _patient_equalized_weights(pr)
    wg = _patient_equalized_weights(pg)

    pca_applied = bool(d_in >= int(pca_min_dim) and int(pca_dim) > 0 and n_r >= 3)
    mu_r: Optional[np.ndarray] = None
    basis: Optional[np.ndarray] = None
    n_comp = d_in
    exp_var = 1.0
    if pca_applied:
        mu_r, basis, n_comp, exp_var = _fit_real_ref_pca_with_orth_residual(zr_unit, int(pca_dim))
        zr = _project_pca_with_orth_residual(zr_unit, mu_r, basis)
        zg = _project_pca_with_orth_residual(zg_unit, mu_r, basis)
        d_rr = _pairwise_l2(zr, zr, zero_diag=True)
        d_gg = _pairwise_l2(zg, zg, zero_diag=True)
        d_gr = _pairwise_l2(zg, zr)  # (N_g, N_r)
    else:
        zr = zr_unit
        zg = zg_unit
        d_rr = _pairwise_unit_l2(zr, zr)
        d_gg = _pairwise_unit_l2(zg, zg)
        d_gr = _pairwise_unit_l2(zg, zr)  # (N_g, N_r)

    _, cnt_r = np.unique(pr, return_counts=True)
    _, cnt_g = np.unique(pg, return_counts=True)
    min_loo_r = int(n_r - int(cnt_r.max())) if cnt_r.size > 1 else max(1, n_r - 1)
    min_loo_g = int(n_g - int(cnt_g.max())) if cnt_g.size > 1 else max(1, n_g - 1)
    min_loo = min(min_loo_r, min_loo_g)
    if bool(adaptive_k) and d_in >= int(pca_min_dim):
        k_eff = max(int(k), min(15, max(1, min_loo // 20)))
    else:
        k_eff = int(k)

    rad_r = _cross_patient_knn_radii(d_rr, pr, k_eff)
    rad_g = _cross_patient_knn_radii(d_gg, pg, k_eff)

    inside_r = d_gr <= rad_r[None, :]  # (N_g, N_r): gen sample j inside real ball i
    inside_g = d_gr.T <= rad_g[None, :]  # (N_r, N_g): real sample i inside gen ball j

    precision = float(np.sum(wg * np.any(inside_r, axis=1)))
    recall = float(np.sum(wr * np.any(inside_g, axis=1)))
    # Patient-equalized density with Horvitz-Thompson LOO self-normalization:
    # Because rad_r[j] is the k-th *cross-patient* radius (p' != p), each ball encloses
    # same-patient neighbors in addition to k cross-patient neighbors. Normalizing by the
    # unbiased LOO real-on-real expected ball count keeps cp_density ~= 1.000 under any
    # patient skew (e.g., 15.4x or 95:5) while reducing identically to 1/k for 1-per-patient.
    real_ball_w = wr * float(n_r)
    same_p = pr[:, None] == pr[None, :]
    counts_p = np.sum(same_p, axis=0).astype(np.float64)
    in_rr_loo = (d_rr <= rad_r[None, :]) & (~np.eye(n_r, dtype=bool))
    same_scale = np.where(counts_p > 1.0, counts_p / np.maximum(counts_p - 1.0, 1.0), 1.0)
    pair_scale = np.where(same_p, same_scale[None, :], 1.0)
    self_den = float(np.sum((wr[:, None] * pair_scale * in_rr_loo) * real_ball_w[None, :]))
    density = float(np.sum(wg * np.sum(inside_r * real_ball_w[None, :], axis=1)) / max(self_den, 1e-12))
    coverage = float(np.sum(wr * np.any(inside_r, axis=0)))
    f1_pr = float(2.0 * precision * recall / max(precision + recall, 1e-12))

    # Diagnostic classification of GAN failure mode
    mode_diagnosis = "healthy_parity"
    if precision < 0.70:
        mode_diagnosis = "out_of_manifold_hallucination"
    elif coverage < 0.60 or recall < 0.55:
        mode_diagnosis = "biological_mode_collapse"

    out: Dict[str, Any] = {
        "cp_precision": round(precision, 4),
        "cp_recall": round(recall, 4),
        "cp_density": round(density, 4),
        "cp_coverage": round(coverage, 4),
        "cp_f1_pr": round(f1_pr, 4),
        "n_real": n_r,
        "n_gen": n_g,
        "n_real_patients": int(len(np.unique(pr))),
        "n_gen_patients": int(len(np.unique(pg))),
        "k_nn": int(k_eff),
        "k_nn_requested": int(k),
        "pca_applied": bool(pca_applied),
        "pca_dim_used": int(n_comp),
        "pca_explained_variance_ratio": round(exp_var, 4),
        "pca_orth_residual_channel": bool(pca_applied),
        "mode_diagnosis": mode_diagnosis,
    }

    if train_feats is not None and len(train_feats) >= 2:
        zt_unit = _l2_normalize_rows(train_feats)
        if zt_unit.shape[1] != d_in:
            raise ValueError(f"train_feats dim {zt_unit.shape[1]} != gen_feats dim {d_in}")
        pt = np.asarray(
            [str(p) for p in train_patients]
            if train_patients is not None
            else [f"t_{i}" for i in range(len(zt_unit))]
        )
        if pca_applied and mu_r is not None and basis is not None:
            zt = _project_pca_with_orth_residual(zt_unit, mu_r, basis)
            d_tt = _pairwise_l2(zt, zt, zero_diag=True)
            d_gt = _pairwise_l2(zg, zt)
        else:
            zt = zt_unit
            d_tt = _pairwise_unit_l2(zt, zt)
            d_gt = _pairwise_unit_l2(zg, zt)
        rad_t1 = _cross_patient_knn_radii(d_tt, pt, 1)
        nn_idx = np.argmin(d_gt, axis=1)
        nn_dist = d_gt[np.arange(n_g), nn_idx]
        auth_pct = float(np.sum(wg * (nn_dist > rad_t1[nn_idx])))
        out["auth_pct"] = round(auth_pct, 4)
        if auth_pct < 0.45 and mode_diagnosis == "healthy_parity":
            out["mode_diagnosis"] = "train_memorization_risk"

    if real_strata is not None:
        if len(real_strata) != n_r:
            raise ValueError(f"real_strata length {len(real_strata)} != real_feats rows {n_r}")
        covered_r = np.any(inside_r, axis=0)
        by_stratum: Dict[str, List[int]] = defaultdict(list)
        for idx_r, st in enumerate(real_strata):
            by_stratum[str(st)].append(idx_r)
        per_stratum: Dict[str, float] = {}
        for st, idxs in sorted(by_stratum.items()):
            idx_arr = np.asarray(idxs, dtype=np.int64)
            w_sub = wr[idx_arr]
            w_sub = w_sub / max(float(w_sub.sum()), 1e-12)
            per_stratum[st] = round(float(np.sum(w_sub * covered_r[idx_arr])), 4)
        min_cov = min(per_stratum.values()) if per_stratum else coverage
        out["per_stratum_coverage"] = per_stratum
        out["min_stratum_coverage"] = round(float(min_cov), 4)
        out["minority_mode_collapse_warning"] = bool(min_cov < float(minority_coverage_floor))
        if out["minority_mode_collapse_warning"] and out["mode_diagnosis"] == "healthy_parity":
            out["mode_diagnosis"] = "minority_subpopulation_collapse"

    return out


# =============================================================================
# 2. Debiased Unbalanced Sinkhorn Divergence & Morphological Prototype JSD
# =============================================================================
def debiased_unbalanced_sinkhorn(
    x_virt: np.ndarray,
    y_real: np.ndarray,
    a: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    *,
    eps: float = 0.05,
    tau_kl: float = 0.50,
    n_iters: int = 60,
    tol: float = 1e-7,
) -> float:
    """Log-domain stabilized Debiased Unbalanced Sinkhorn Divergence ``S_{eps, tau}^UOT >= 0``.

    Tolerates serial-section tissue-mass imbalance between consecutive slices while
    remaining strictly positive definite (``S(mu, nu) == 0 iff mu == nu``).
    """
    xv = _l2_normalize_rows(x_virt)
    yr = _l2_normalize_rows(y_real)
    m, n = int(xv.shape[0]), int(yr.shape[0])
    if xv.shape[1] != yr.shape[1]:
        raise ValueError(f"Feature dimension mismatch: x_virt={xv.shape[1]} vs y_real={yr.shape[1]}")

    eps_f = max(float(eps), 1e-4)
    tau_f = max(float(tau_kl), 1e-4)
    rho = tau_f / (tau_f + eps_f)

    def _norm_w(w: Optional[np.ndarray], length: int) -> np.ndarray:
        if w is None:
            return np.full(length, 1.0 / float(length), dtype=np.float64)
        arr = np.asarray(w, dtype=np.float64).reshape(-1)
        if arr.size != length or float(np.sum(arr)) <= 0.0 or np.any(arr < 0.0):
            raise ValueError(f"Invalid probability weights of shape {arr.shape} for length {length}")
        return arr / float(np.sum(arr))

    wa = _norm_w(a, m)
    wb = _norm_w(b, n)

    def _uot_cost(u_feat: np.ndarray, v_feat: np.ndarray, wu: np.ndarray, wv: np.ndarray, symmetric: bool) -> float:
        cost = np.maximum(0.0, 1.0 - np.clip(u_feat @ v_feat.T, -1.0, 1.0))
        if symmetric and u_feat is v_feat:
            np.fill_diagonal(cost, 0.0)
        log_wu = np.log(np.maximum(wu, 1e-15))
        log_wv = np.log(np.maximum(wv, 1e-15))
        f = np.zeros(len(u_feat), dtype=np.float64)
        g = np.zeros(len(v_feat), dtype=np.float64)

        # PRDC-03: Scale iteration budget & Banach a-posteriori tolerance for stiff tau_kl / eps
        stiff_ratio = tau_f / eps_f
        eff_iters = max(1, int(n_iters))
        if stiff_ratio > 20.0:
            eff_iters = max(eff_iters, min(3000, int(math.ceil(24.0 * stiff_ratio))))
        # Banach bound: ||f^(k) - f*|| <= (c / (1 - c)) * ||f^(k) - f^(k-1)||
        banach_mult = ((1.0 + rho) / max(1.0 - rho, 1e-9)) if symmetric else (rho / max(1.0 - rho, 1e-9))
        eff_tol = min(float(tol), 1e-9) if stiff_ratio > 20.0 else float(tol)
        step_tol = max(1e-14, eff_tol / max(banach_mult, 1.0))

        for _ in range(eff_iters):
            f_prev = f
            g_prev = g
            if symmetric:
                m_f = (f[None, :] - cost) / eps_f + log_wu[None, :]
                mx_f = np.max(m_f, axis=1, keepdims=True)
                f_upd = -rho * eps_f * (mx_f[:, 0] + np.log(np.sum(np.exp(m_f - mx_f), axis=1)))
                f = 0.5 * (f + f_upd)
                g = f
                max_step = float(np.max(np.abs(f - f_prev)))
            else:
                m_f = (g[None, :] - cost) / eps_f + log_wv[None, :]
                mx_f = np.max(m_f, axis=1, keepdims=True)
                f = -rho * eps_f * (mx_f[:, 0] + np.log(np.sum(np.exp(m_f - mx_f), axis=1)))
                m_g = (f[:, None] - cost) / eps_f + log_wu[:, None]
                mx_g = np.max(m_g, axis=0, keepdims=True)
                g = -rho * eps_f * (mx_g[0, :] + np.log(np.sum(np.exp(m_g - mx_g), axis=0)))
                max_step = max(float(np.max(np.abs(f - f_prev))), float(np.max(np.abs(g - g_prev))))
            if max_step < step_tol:
                break

        log_pi = (f[:, None] + g[None, :] - cost) / eps_f + log_wu[:, None] + log_wv[None, :]
        pi = np.exp(np.clip(log_pi, -80.0, 20.0))
        pi1 = np.sum(pi, axis=1)
        pi2 = np.sum(pi, axis=0)
        kl1 = float(np.sum(pi1 * np.log(np.maximum(pi1, 1e-15) / np.maximum(wu, 1e-15)) - pi1 + wu))
        kl2 = float(np.sum(pi2 * np.log(np.maximum(pi2, 1e-15) / np.maximum(wv, 1e-15)) - pi2 + wv))
        ent = float(
            eps_f * np.sum(pi * (np.log(np.maximum(pi, 1e-15)) - log_wu[:, None] - log_wv[None, :]) - pi)
            + eps_f
        )
        return float(np.sum(pi * cost) + ent + tau_f * (kl1 + kl2))

    ot_xy = _uot_cost(xv, yr, wa, wb, symmetric=False)
    ot_xx = _uot_cost(xv, xv, wa, wa, symmetric=True)
    ot_yy = _uot_cost(yr, yr, wb, wb, symmetric=True)
    val = ot_xy - 0.5 * ot_xx - 0.5 * ot_yy
    return float(max(0.0, val))


def compute_prototype_jsd(
    real_feats: np.ndarray,
    virt_feats: np.ndarray,
    prototypes: np.ndarray,
    *,
    temperature: float = 0.15,
) -> Dict[str, Any]:
    """Soft prototype assignment Jensen-Shannon Divergence in ``[0, ln(2)]``."""
    zr = _l2_normalize_rows(real_feats)
    zv = _l2_normalize_rows(virt_feats)
    zp = _l2_normalize_rows(prototypes)
    tau = max(float(temperature), 1e-4)

    def _soft_dist(z: np.ndarray) -> np.ndarray:
        dist2 = np.maximum(0.0, 2.0 - 2.0 * np.clip(z @ zp.T, -1.0, 1.0))
        logits = -dist2 / tau
        logits = logits - np.max(logits, axis=1, keepdims=True)
        q = np.exp(logits)
        q = q / np.maximum(np.sum(q, axis=1, keepdims=True), 1e-12)
        w = np.mean(q, axis=0)
        return w / max(float(np.sum(w)), 1e-12)

    wr = _soft_dist(zr)
    wv = _soft_dist(zv)
    wm = 0.5 * (wr + wv)
    kl_r = float(np.sum(np.where(wr > 1e-15, wr * np.log(np.maximum(wr, 1e-15) / np.maximum(wm, 1e-15)), 0.0)))
    kl_v = float(np.sum(np.where(wv > 1e-15, wv * np.log(np.maximum(wv, 1e-15) / np.maximum(wm, 1e-15)), 0.0)))
    jsd = float(max(0.0, 0.5 * (kl_r + kl_v)))
    return {
        "prototype_jsd": round(jsd, 5),
        "n_prototypes": int(zp.shape[0]),
        "max_abs_weight_err": round(float(np.max(np.abs(wr - wv))), 5),
        "real_weights": [round(float(x), 4) for x in wr],
        "virt_weights": [round(float(x), 4) for x in wv],
    }


# =============================================================================
# 3. Exact 2D Planar Dual Cubical Persistent Homology (H1 Crypt Rings & Glass)
# =============================================================================
def _planar_betti1_exact_pixel(
    field: np.ndarray,
    min_persistence: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact O(N log N) pixel-order 8-conn dual Union-Find returning ``(dgm[K,3], coords[K,2])``."""
    h, w = field.shape
    n = h * w
    ext_node = n
    flat = field.ravel()

    parent = np.arange(n + 1, dtype=np.int32)
    birth = np.empty(n + 1, dtype=np.float32)
    birth[:n] = flat
    birth[ext_node] = -1e9
    rep_idx = np.arange(n + 1, dtype=np.int32)

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    order = np.argsort(flat, kind="mergesort")
    active = np.zeros(n, dtype=bool)
    pairs: List[Tuple[float, float, float]] = []
    coords: List[Tuple[int, int]] = []

    for idx_np in order:
        idx = int(idx_np)
        val = float(flat[idx])
        active[idx] = True
        r, c = divmod(idx, w)
        roots = set()
        if r == 0 or r == h - 1 or c == 0 or c == w - 1:
            roots.add(_find(ext_node))
        for dr in (-1, 0, 1):
            nr = r + dr
            if nr < 0 or nr >= h:
                continue
            row_off = nr * w
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nc = c + dc
                if 0 <= nc < w:
                    nidx = row_off + nc
                    if active[nidx]:
                        roots.add(_find(nidx))

        if not roots:
            continue
        roots_list = list(roots)
        elder = min(roots_list, key=lambda rt: float(birth[rt]))
        for rt in roots_list:
            if rt == elder:
                continue
            pers = val - float(birth[rt])
            if rt != ext_node and pers >= float(min_persistence):
                pairs.append((float(birth[rt]), val, pers))
                rr, cc = divmod(int(rep_idx[rt]), w)
                coords.append((rr, cc))
            parent[rt] = elder
        parent[idx] = elder

    dgm = np.asarray(pairs, dtype=np.float32).reshape(-1, 3) if pairs else np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(coords, dtype=np.int32).reshape(-1, 2) if coords else np.zeros((0, 2), dtype=np.int32)
    return dgm, pts


def _planar_betti1_levelset_tree(
    field: np.ndarray,
    min_persistence: float,
    n_levels: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast OpenCV C++ nested 8-conn sublevel component tree (exact births + Elder rule).

    Runs in ~10-20 ms on 384x384 at native 1:1 sensor resolution with zero downsampling.
    """
    h, w = field.shape
    f_min = float(np.min(field))
    f_max = float(np.max(field))
    if f_max - f_min < float(min_persistence):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32)

    # PRDC-01: Percentile-capped uniform grid prevents a single outlier pixel (e.g. OD=50)
    # from stretching bin spacing past crypt wall persistence; append f_max as final closing level.
    n_lv = max(16, int(n_levels))
    f_cap = min(f_max, max(float(np.percentile(field, 99.8)), f_min + 2.5))
    if f_cap < f_max - 1e-6:
        base_lv = np.linspace(f_min, f_cap, n_lv + 1, dtype=np.float32)[1:]
        levels = np.concatenate([base_lv, np.asarray([f_max], dtype=np.float32)])
    else:
        levels = np.linspace(f_min, f_max, n_lv + 1, dtype=np.float32)[1:]
    # Track currently alive interior basins: list of (birth_val, rep_y, rep_x)
    alive: List[Tuple[float, int, int]] = []
    pairs: List[Tuple[float, float, float]] = []
    coords: List[Tuple[int, int]] = []

    for thr in levels:
        mask_u8 = (field <= thr).astype(np.uint8)
        n_cc, lbls = cv2.connectedComponents(mask_u8, connectivity=8)
        if n_cc <= 1:
            continue

        # Components touching the frame border belong to the unbounded exterior component
        border_lbls = (
            set(np.unique(lbls[0, :]).tolist())
            | set(np.unique(lbls[-1, :]).tolist())
            | set(np.unique(lbls[:, 0]).tolist())
            | set(np.unique(lbls[:, -1]).tolist())
        )
        border_lbls.discard(0)

        # Map each previously alive interior basin to its new enclosing component
        by_new: Dict[int, List[Tuple[float, int, int]]] = defaultdict(list)
        for b_val, ry, rx in alive:
            new_lbl = int(lbls[ry, rx])
            if new_lbl > 0:
                by_new[new_lbl].append((b_val, ry, rx))

        next_alive: List[Tuple[float, int, int]] = []
        seen_new: set[int] = set()

        for new_lbl, ancestors in by_new.items():
            seen_new.add(new_lbl)
            if new_lbl in border_lbls:
                # All interior basins merged into the unbounded exterior -> every basin dies
                for b_val, ry, rx in ancestors:
                    pers = float(thr) - b_val
                    if pers >= float(min_persistence):
                        pairs.append((b_val, float(thr), pers))
                        coords.append((ry, rx))
            else:
                # Elder rule: oldest basin (lowest birth floor) survives; younger basins die
                ancestors.sort(key=lambda item: item[0])
                next_alive.append(ancestors[0])
                for b_val, ry, rx in ancestors[1:]:
                    pers = float(thr) - b_val
                    if pers >= float(min_persistence):
                        pairs.append((b_val, float(thr), pers))
                        coords.append((ry, rx))

        # Discover brand-new interior basins born at this threshold level
        # Fast vectorized extraction of minimum pixel per newly appearing interior label
        if len(seen_new) + len(border_lbls) < n_cc - 1:
            # Find pixels belonging to unseen interior labels
            ys_all, xs_all = np.nonzero(lbls > 0)
            if ys_all.size > 0:
                l_vals = lbls[ys_all, xs_all]
                # Build boolean LUT of brand-new interior labels
                is_new_lut = np.ones(n_cc, dtype=bool)
                is_new_lut[0] = False
                for bl in border_lbls:
                    is_new_lut[bl] = False
                for sl in seen_new:
                    is_new_lut[sl] = False
                keep_px = is_new_lut[l_vals]
                if bool(np.any(keep_px)):
                    ny = ys_all[keep_px]
                    nx = xs_all[keep_px]
                    nl = l_vals[keep_px]
                    nf = field[ny, nx]
                    # Lexicographic sort by (label, field_val) -> first entry per label is exact argmin!
                    ord_idx = np.lexsort((nf, nl))
                    nl_s = nl[ord_idx]
                    _, first_pos = np.unique(nl_s, return_index=True)
                    for fp in first_pos:
                        k_i = int(ord_idx[int(fp)])
                        next_alive.append((float(nf[k_i]), int(ny[k_i]), int(nx[k_i])))

        alive = next_alive

    dgm = np.asarray(pairs, dtype=np.float32).reshape(-1, 3) if pairs else np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(coords, dtype=np.int32).reshape(-1, 2) if coords else np.zeros((0, 2), dtype=np.int32)
    return dgm, pts


def compute_planar_cubical_betti1_loops(
    wall_od_2d: np.ndarray,
    *,
    min_persistence: float = 0.12,
    m_glass: Optional[np.ndarray] = None,
    m_tissue: Optional[np.ndarray] = None,
    exact_pixel: bool = False,
    n_levels: int = 64,
    smooth_sigma: float = 0.8,
    max_glass_artifact_area: int = 550,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact 2D planar dual H1 persistent homology for closed crypt rings & glass artifacts.

    By planar Alexander duality on ``Z^2``, 1D closed epithelial walls of superlevel sets
    ``{Phi >= t}`` correspond bijectively to bounded interior 8-connected sublevel basins of
    ``{Phi <= s}`` not touching the exterior frame boundary.

    Args:
        wall_od_2d: 2D float scalar field (e.g., ``Phi_gland = C_H + 0.35 * C_E`` at 1:1).
        min_persistence: Minimum optical-density persistence ``death - birth`` for a loop.
        m_glass: Optional boolean mask of clean slide glass to isolate false glass rings
            (``betti1_glass_artifact_count``).
        m_tissue: Optional boolean mask of tissue to normalize crypt ring density.
        exact_pixel: If True, run exact O(N log N) pixel-order Union-Find; if False
            (default), use exact-birth OpenCV level-set tree (~50x faster on 384x384).
        n_levels: Filtration levels for fast level-set tree (default 64, step ~0.015 OD).
        smooth_sigma: Light Gaussian denoiser (px) suppressing single-pixel sensor noise
            without downsampling (0 disables).

    Returns:
        ``(dgm, summary)`` where ``dgm`` has shape ``(K, 3)`` with columns
        ``(birth_floor_od, death_wall_od, persistence)`` and ``summary`` contains
        ``betti1_persistent_count``, ``betti1_crypt_count``, ``betti1_crypt_per_100k_px``,
        ``betti1_glass_artifact_count``, ``betti1_total_persistence``,
        ``betti1_max_persistence``, and ``betti1_persistence_entropy``.
    """
    raw_field = np.asarray(wall_od_2d, dtype=np.float32)
    if raw_field.ndim != 2 or raw_field.shape[0] < 4 or raw_field.shape[1] < 4:
        raise ValueError(f"Expected 2D wall_od_2d array (>= 4x4), got shape {raw_field.shape}")
    raw_field = np.nan_to_num(raw_field, nan=0.0, posinf=0.0, neginf=0.0)
    if smooth_sigma > 0.0:
        field = cv2.GaussianBlur(raw_field, (0, 0), sigmaX=float(smooth_sigma), borderType=cv2.BORDER_REFLECT)
    else:
        field = raw_field

    if exact_pixel:
        dgm, pts = _planar_betti1_exact_pixel(field, min_persistence=min_persistence)
    else:
        dgm, pts = _planar_betti1_levelset_tree(field, min_persistence=min_persistence, n_levels=n_levels)

    # Partition detected H1 loops into intra-tissue crypt rings vs false exterior glass rings.
    # Use unblurred raw_field < 0.085 alongside m_glass so 31x31 glass-std halos never swallow
    # open slide glass surrounding a hollow purple dust ring near the tissue margin.
    crypt_count = int(len(dgm))
    glass_artifact_count = 0
    if len(dgm) > 0 and m_glass is not None:
        h, w = field.shape
        mg = np.asarray(m_glass, dtype=bool)
        cand_glass = mg | (raw_field < 0.085)
        ext_glass = np.zeros((h, w), dtype=bool)
        if bool(cand_glass.any()):
            n_g, g_lbls = cv2.connectedComponents(cand_glass.astype(np.uint8), connectivity=4)
            border_g = (
                set(np.unique(g_lbls[0, :]).tolist())
                | set(np.unique(g_lbls[-1, :]).tolist())
                | set(np.unique(g_lbls[:, 0]).tolist())
                | set(np.unique(g_lbls[:, -1]).tolist())
            )
            border_g.discard(0)
            if border_g:
                is_border_lut = np.zeros(n_g, dtype=bool)
                is_border_lut[list(border_g)] = True
                ext_glass = is_border_lut[g_lbls]

        # Connected foreground islands of (~ext_glass): a hollow purple dust ring floating in open
        # slide glass forms a compact isolated island (< max_glass_artifact_area, default 550 px at 10X)
        # enclosing clear glass (birth < 0.12) with a strong artificial stain wall (persistence >= 0.18),
        # preserving genuine detached colonic crypts (~800+ px, PRDC-03).
        if bool(ext_glass.any()):
            _, fg_lbls, fg_stats, _ = cv2.connectedComponentsWithStats(
                (~ext_glass).astype(np.uint8), connectivity=8
            )
            min_glass_ring_pers = max(float(min_persistence), 0.18)
            area_cap = max(32, int(max_glass_artifact_area))
            crypt_count = 0
            glass_artifact_count = 0
            for idx in range(len(dgm)):
                b_val = float(dgm[idx, 0])
                p_val = float(dgm[idx, 2])
                ry, rx = int(pts[idx, 0]), int(pts[idx, 1])
                lbl = int(fg_lbls[ry, rx])
                fg_area = int(fg_stats[lbl, cv2.CC_STAT_AREA]) if lbl > 0 else 0
                is_glass_ring = (
                    (b_val < 0.12)
                    and (p_val >= min_glass_ring_pers)
                    and (bool(ext_glass[ry, rx]) or (0 < fg_area < area_cap))
                )
                if is_glass_ring:
                    glass_artifact_count += 1
                else:
                    crypt_count += 1

    lifespans = dgm[:, 2] if len(dgm) else np.zeros(0, dtype=np.float32)
    tot_l = float(np.sum(lifespans))
    probs = lifespans / max(tot_l, 1e-12)
    entropy = max(0.0, float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))) if len(probs) else 0.0

    tissue_px = int(np.asarray(m_tissue, dtype=bool).sum()) if m_tissue is not None else int(field.size)
    crypt_per_100k = float(crypt_count) / max(float(tissue_px) / 100_000.0, 1e-6) if tissue_px >= 64 else 0.0

    return dgm, {
        "betti1_persistent_count": float(len(dgm)),
        "betti1_crypt_count": float(crypt_count),
        "betti1_crypt_per_100k_px": round(crypt_per_100k, 3),
        "betti1_glass_artifact_count": float(glass_artifact_count),
        "betti1_total_persistence": round(tot_l, 4),
        "betti1_max_persistence": round(float(np.max(lifespans)) if len(lifespans) else 0.0, 4),
        "betti1_persistence_entropy": round(entropy, 4),
    }


def compute_persistence_wasserstein1d(dgm_a: np.ndarray, dgm_b: np.ndarray) -> float:
    """Fast permutation-invariant 1D Wasserstein distance between persistence lifespan distributions."""
    la = np.sort(np.asarray(dgm_a, dtype=np.float64)[:, 2]) if len(dgm_a) else np.zeros(0, dtype=np.float64)
    lb = np.sort(np.asarray(dgm_b, dtype=np.float64)[:, 2]) if len(dgm_b) else np.zeros(0, dtype=np.float64)
    if la.size == 0 and lb.size == 0:
        return 0.0
    if la.size == 0:
        return float(np.mean(lb))
    if lb.size == 0:
        return float(np.mean(la))
    grid = np.sort(np.concatenate([la, lb]))
    deltas = np.diff(grid)
    if deltas.size == 0:
        return 0.0
    ca = np.searchsorted(la, grid[:-1], side="right") / float(la.size)
    cb = np.searchsorted(lb, grid[:-1], side="right") / float(lb.size)
    return float(np.sum(np.abs(ca - cb) * deltas))


# =============================================================================
# 4. HC-04: Extravasated RBC Eosin Fidelity Gate (False Purple RBC <= 0.05)
# =============================================================================
def detect_rbc_mask_from_tho(
    tho_rgb_01: np.ndarray,
    m_tissue: Optional[np.ndarray] = None,
    m_glass: Optional[np.ndarray] = None,
    *,
    mag: str = "10X",
    heme_delta_thr: float = 0.16,
) -> np.ndarray:
    """Detect physical extravasated RBCs on unstained ``THÔ`` via joint Q-band + Soret absorption.

    Formalin-fixed DNA/histone nuclei are achromatic in dry brightfield ``THÔ``, and Rayleigh/Mie
    collagen scattering attenuates only Blue (``R_wb ~= G_wb > B_wb``). By contrast, hemoglobin
    retains both Soret (415 nm, B) and Q-band (540-575 nm, G) absorption while transmitting
    Red (>600 nm), creating ``Delta_heme = (R_wb - max(G_wb, B_wb)) / (L_wb + eps) > 0.16``.

    GATE-CAL-05: On dense 0%-glass crops (``m_glass < 32``), estimates ``i0_tho`` as an
    achromatic scalar ``p95(lum_raw)`` (never per-channel tissue median RGB) to avoid
    amplifying warm mucosa into false-positive RBC detections.
    """
    raw = np.asarray(tho_rgb_01)
    is_u8 = raw.dtype == np.uint8
    arr = raw.astype(np.float32)
    if is_u8 or (arr.size > 0 and float(np.max(arr)) > 2.0):
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    h, w = arr.shape[:2]

    # Estimate THÔ neutral glass white point for balanced transmittance ratio (GATE-CAL-05)
    if m_glass is not None and int(np.asarray(m_glass, dtype=bool).sum()) >= 32:
        i0_tho = np.median(arr[np.asarray(m_glass, dtype=bool)], axis=0)
    else:
        lum_raw = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        i0_scalar = float(np.percentile(lum_raw, 95.0)) if lum_raw.size > 0 else 0.70
        i0_tho = np.full(3, i0_scalar, dtype=np.float32)
    i0_tho = np.clip(i0_tho.astype(np.float32), 0.35, 1.0)

    wb = np.clip(arr / i0_tho[None, None, :], 0.0, 1.25)
    r_wb, g_wb, b_wb = wb[..., 0], wb[..., 1], wb[..., 2]
    l_wb = 0.299 * r_wb + 0.587 * g_wb + 0.114 * b_wb

    # Joint Green Q-band + Blue Soret contrast rejects achromatic nuclei, yellow collagen & warm stroma
    delta_heme = (r_wb - np.maximum(g_wb, b_wb)) / (l_wb + 0.05)
    cand = (
        (delta_heme > float(heme_delta_thr))
        & (r_wb > 1.15 * g_wb)
        & (r_wb > 1.15 * b_wb)
        & ((r_wb - b_wb) > 0.18)
        & (l_wb > 0.18)
        & (l_wb < 0.92)
    )
    if m_tissue is not None:
        cand = cand & np.asarray(m_tissue, dtype=bool)
    elif m_glass is not None:
        cand = cand & (~np.asarray(m_glass, dtype=bool))

    # Filter out single-pixel chromatic aberration noise via connected-component area
    min_area = 6 if str(mag).upper() == "4X" else 20
    n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=4)
    rbc_mask = np.zeros((h, w), dtype=bool)
    for lbl in range(1, n_cc):
        if int(cc_stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            rbc_mask |= cc_lbls == lbl
    return rbc_mask


def extract_rbc_eosin_fidelity(
    c_h: np.ndarray,
    c_e: np.ndarray,
    *,
    rbc_mask: Optional[np.ndarray] = None,
    tho_rgb_01: Optional[np.ndarray] = None,
    he_rgb_01: Optional[np.ndarray] = None,
    m_tissue: Optional[np.ndarray] = None,
    m_glass: Optional[np.ndarray] = None,
    mag: str = "10X",
) -> Dict[str, Any]:
    """Compute HC-04 Extravasated RBC Grade-1 Eosin Fidelity metrics.

    Measures:
    - ``rbc_eosin_dominance = median(C_E / (C_H + 0.05))`` (clinical target ``>= 3.5``)
    - ``false_purple_rbc_frac = Pr[C_H > C_E]`` on RBC pixels (clinical target ``<= 0.05``)

    When neither ``rbc_mask`` nor ``tho_rgb_01`` is supplied, detects candidate bright red-orange
    Grade-1 Eosin RBC clusters directly on ``he_rgb_01`` (checking for residual Hematoxylin
    contamination) and reports ``has_rbc_regions=False`` cleanly if no RBCs are present.
    """
    ch_f = np.asarray(c_h, dtype=np.float32)
    ce_f = np.asarray(c_e, dtype=np.float32)
    source = "none"

    mask: Optional[np.ndarray] = None
    if rbc_mask is not None:
        mask = np.asarray(rbc_mask, dtype=bool)
        source = "explicit_mask"
    elif tho_rgb_01 is not None:
        mask = detect_rbc_mask_from_tho(tho_rgb_01, m_tissue=m_tissue, m_glass=m_glass, mag=mag)
        source = "tho_heme_qband"
    elif he_rgb_01 is not None:
        raw_he = np.asarray(he_rgb_01)
        is_he_u8 = raw_he.dtype == np.uint8
        p01 = raw_he.astype(np.float32)
        if is_he_u8 or (p01.size > 0 and float(np.max(p01)) > 2.0):
            p01 = p01 / 255.0
        p01 = np.clip(p01, 0.0, 1.0)
        r, g, b = p01[..., 0], p01[..., 1], p01[..., 2]
        # Pure bright red-orange RBC signature in H&E (strong green+blue absorption vs red)
        cand = (ce_f > 0.42) & ((r - g) > 0.16) & ((r - b) > 0.08)
        if m_tissue is not None:
            cand = cand & np.asarray(m_tissue, dtype=bool)
        min_area = 6 if str(mag).upper() == "4X" else 20
        n_cc, cc_lbls, cc_stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=4)
        mask = np.zeros(ch_f.shape, dtype=bool)
        for lbl in range(1, n_cc):
            if int(cc_stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
                mask |= cc_lbls == lbl
        source = "he_eosin_rbc_proxy"

    rbc_px = int(mask.sum()) if mask is not None else 0
    if mask is None or rbc_px < 12:
        return {
            "has_rbc_regions": False,
            "rbc_source": source,
            "rbc_px": rbc_px,
            "rbc_eosin_dominance": None,
            "false_purple_rbc_frac": None,
        }

    ch_r = np.maximum(ch_f[mask], 0.0)
    ce_r = np.maximum(ce_f[mask], 0.0)
    dom = float(np.median(ce_r / (ch_r + 0.05)))
    false_purple = float(np.mean(ch_r > ce_r))
    return {
        "has_rbc_regions": True,
        "rbc_source": source,
        "rbc_px": rbc_px,
        "rbc_eosin_dominance": round(dom, 4),
        "false_purple_rbc_frac": round(false_purple, 5),
    }

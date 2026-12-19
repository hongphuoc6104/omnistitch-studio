"""Hallucination detection, 4-way Sim2Real audit, LOPO Conformal Risk Control & Cividis contours.

Implements the unified verification core shared across all 3 thesis tracks:
1. **Zero-GT Same-Cell Overlap Hallucination Sensor (``Δ_overlap``)**:
   Measures Beer-Lambert OD / chromophore ``(C_H, C_E)`` divergence and semantic label
   flip rates across overlapping sensor views of the exact same physical cells.
2. **4-Way Sim2Real Cellular Recovery vs. Phantom Hallucination Audit**:
   Separates ``TP_correct`` (true recovery), ``TP_misclass`` (semantic shift),
   ``FP_phantom`` (hallucinated phantom nuclei, including acellular ghost-crypt / RBC
   negative controls), and ``FN_missed`` with stratified ``4-major`` vs ``2-rare`` PQ/DQ/SQ.
3. **Patient-Cluster LOPO Conformal Selective Risk Control**:
   Finite-sample cluster-exchangeable calibration of deferral threshold ``tau_hat``
   bounding expected patient-cluster hallucination risk ``E[R_halluc(tau_hat)] <= alpha``,
   plus exact tie-aware ``AURC``, ``Oracle-AURC``, ``E-AURC``, Spearman ``rho``, and AUROC.
4. **Non-Occluding ``Cividis`` Risk Contour Renderer**:
   Draws colorblind-safe ``Cividis`` iso-risk outlines strictly on contour boundary pixels
   with guaranteed ``0.000`` interior ``ΔE_00`` (bit-exact preservation of histology pixels).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from trust_histology.data.cohort_loader import (
    CTUMP_10X_HE_VECTORS,
    rgb_to_optical_density,
    unmix_he_concentrations,
)

# Colorblind-safe Cividis key anchors (Nuñez et al., PLOS ONE 2018) in [0, 255] RGB
_CIVIDIS_ANCHORS_T = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_CIVIDIS_ANCHORS_RGB = np.asarray(
    [
        [0, 32, 76],
        [65, 77, 107],
        [124, 123, 120],
        [189, 175, 111],
        [255, 233, 69],
    ],
    dtype=np.float64,
)


def _cividis_rgb_u8(level_01: float) -> Tuple[int, int, int]:
    """Interpolate a colorblind-safe Cividis RGB triplet for scalar ``level_01`` in ``[0, 1]``."""
    t = float(np.clip(level_01, 0.0, 1.0))
    r = int(round(float(np.interp(t, _CIVIDIS_ANCHORS_T, _CIVIDIS_ANCHORS_RGB[:, 0]))))
    g = int(round(float(np.interp(t, _CIVIDIS_ANCHORS_T, _CIVIDIS_ANCHORS_RGB[:, 1]))))
    b = int(round(float(np.interp(t, _CIVIDIS_ANCHORS_T, _CIVIDIS_ANCHORS_RGB[:, 2]))))
    return (r, g, b)


# =============================================================================
# 1. Zero-GT Same-Cell Overlap Hallucination Sensor (Δ_overlap)
# =============================================================================
def compute_overlap_hallucination_sensor(
    pred_a: np.ndarray,
    pred_b_warped: np.ndarray,
    valid_mask: np.ndarray,
    *,
    tissue_mask: Optional[np.ndarray] = None,
    class_map_a: Optional[np.ndarray] = None,
    class_map_b_warped: Optional[np.ndarray] = None,
    stain_matrix: np.ndarray = CTUMP_10X_HE_VECTORS,
    i0: Union[float, Sequence[float], np.ndarray] = 1.0,
) -> Dict[str, Any]:
    """Compute zero-GT same-cell overlap divergence ``Δ_overlap`` and optional label flip rate.

    Args:
        pred_a: Predicted H&E RGB image ``(H, W, 3)`` on view A.
        pred_b_warped: Predicted H&E RGB image ``(H, W, 3)`` from view B warped via ``3x3``
            homography into view A's exact coordinate frame.
        valid_mask: Boolean or float ``(H, W)`` overlap support mask.
        tissue_mask: Optional tissue support ``(H, W)`` restricting statistics to tissue.
        class_map_a: Optional integer class/segmentation map ``(H, W)`` on view A.
        class_map_b_warped: Optional warped integer class/segmentation map ``(H, W)``.
        stain_matrix: ``(2, 3)`` Beer-Lambert H&E stain basis matrix.

    Returns:
        Dictionary with pixel-wise ``delta_overlap_map`` and scalar summary metrics
        (``delta_overlap_mean``, ``delta_overlap_p95``, ``delta_od_l1``, ``delta_h_mean``,
        ``delta_e_mean``, ``flip_rate``, ``agree_rate``, ``n_eval_pixels``).
    """
    a = np.asarray(pred_a, dtype=np.float32)
    b = np.asarray(pred_b_warped, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(
            f"Expected matching (H, W, 3) RGB predictions, got {a.shape} vs {b.shape}"
        )

    vm = np.asarray(valid_mask, dtype=np.float32) > 0.5
    if vm.shape != a.shape[:2]:
        raise ValueError(f"valid_mask shape {vm.shape} does not match image {a.shape[:2]}")
    if tissue_mask is not None:
        tm = np.asarray(tissue_mask, dtype=np.float32) > 0.5
        if tm.shape != a.shape[:2]:
            raise ValueError(f"tissue_mask shape {tm.shape} does not match image {a.shape[:2]}")
        eval_mask = vm & tm
    else:
        eval_mask = vm

    od_a = rgb_to_optical_density(a, i0=i0)
    od_b = rgb_to_optical_density(b, i0=i0)
    ch_a, ce_a, res_a = unmix_he_concentrations(od_a, stain_matrix=stain_matrix)
    ch_b, ce_b, res_b = unmix_he_concentrations(od_b, stain_matrix=stain_matrix)

    delta_od_map = np.mean(np.abs(od_a - od_b), axis=-1).astype(np.float32)
    delta_h_map = np.abs(ch_a - ch_b).astype(np.float32)
    delta_e_map = np.abs(ce_a - ce_b).astype(np.float32)
    delta_res_map = np.abs(res_a - res_b).astype(np.float32)
    delta_overlap_map = (
        0.5 * delta_od_map + 0.35 * delta_h_map + 0.15 * delta_e_map
    ).astype(np.float32)
    delta_overlap_map = np.where(vm, delta_overlap_map, 0.0).astype(np.float32)

    n_eval = int(np.sum(eval_mask))
    if n_eval == 0:
        raise ValueError("Overlap evaluation mask has 0 active pixels")

    vals = delta_overlap_map[eval_mask]
    result: Dict[str, Any] = {
        "delta_overlap_map": delta_overlap_map,
        "delta_overlap_mean": float(np.mean(vals)),
        "delta_overlap_median": float(np.median(vals)),
        "delta_overlap_p95": float(np.percentile(vals, 95.0)),
        "delta_od_l1": float(np.mean(delta_od_map[eval_mask])),
        "delta_h_mean": float(np.mean(delta_h_map[eval_mask])),
        "delta_e_mean": float(np.mean(delta_e_map[eval_mask])),
        "delta_offcone_mean": float(np.mean(delta_res_map[eval_mask])),
        "n_eval_pixels": n_eval,
        "flip_rate": None,
        "agree_rate": None,
    }

    if class_map_a is not None and class_map_b_warped is not None:
        ca = np.asarray(class_map_a)
        cb = np.asarray(class_map_b_warped)
        if ca.shape != a.shape[:2] or cb.shape != a.shape[:2]:
            raise ValueError("class_map_a and class_map_b_warped must match image spatial shape")
        flips = ca[eval_mask] != cb[eval_mask]
        flip_rate = float(np.mean(flips))
        result["flip_rate"] = flip_rate
        result["agree_rate"] = 1.0 - flip_rate

    return result


# =============================================================================
# 2. 4-Way Sim2Real Cellular Recovery vs. Phantom Hallucination Audit
# =============================================================================
def _instance_majority_classes(inst_map: np.ndarray, type_map: np.ndarray) -> Dict[int, int]:
    """Return majority non-zero class ID for each instance ID > 0."""
    inst = np.asarray(inst_map, dtype=np.int64)
    typ = np.asarray(type_map, dtype=np.int64)
    out: Dict[int, int] = {}
    for uid in np.unique(inst):
        if uid <= 0:
            continue
        cls_vals = typ[inst == uid]
        cls_nz = cls_vals[cls_vals > 0]
        if cls_nz.size == 0:
            out[int(uid)] = 0
        else:
            vals, counts = np.unique(cls_nz, return_counts=True)
            out[int(uid)] = int(vals[int(np.argmax(counts))])
    return out


def audit_sim2real_cellular_hallucination(
    gt_inst_map: np.ndarray,
    gt_type_map: np.ndarray,
    pred_inst_map: np.ndarray,
    pred_type_map: np.ndarray,
    *,
    ghost_crypt_mask: Optional[np.ndarray] = None,
    iou_thresh: float = 0.5,
    major_classes: Sequence[int] = (1, 2, 3, 4),
    rare_classes: Sequence[int] = (5, 6),
) -> Dict[str, Any]:
    """4-way cellular recovery vs. hallucination audit with stratified Panoptic Quality.

    Separates every predicted/ground-truth nucleus into four mutually exclusive outcomes:
    1. ``tp_correct``: Matched nucleus (``IoU >= iou_thresh``) with exact class match.
    2. ``tp_misclass``: Matched nucleus with wrong class label (semantic shift).
    3. ``fp_phantom``: Unmatched predicted nucleus (hallucinated phantom cell).
    4. ``fn_missed``: Unmatched ground-truth nucleus.

    Additionally audits phantom nuclei hallucinated inside ``ghost_crypt_mask`` (acellular
    ischemic ghost crypts or anucleate RBC negative controls).
    """
    gt_inst = np.asarray(gt_inst_map, dtype=np.int64)
    gt_type = np.asarray(gt_type_map, dtype=np.int64)
    pr_inst = np.asarray(pred_inst_map, dtype=np.int64)
    pr_type = np.asarray(pred_type_map, dtype=np.int64)
    if not (gt_inst.shape == gt_type.shape == pr_inst.shape == pr_type.shape) or gt_inst.ndim != 2:
        raise ValueError("All instance and type maps must be 2D arrays with identical shapes")

    gt_ids = [int(v) for v in np.unique(gt_inst) if v > 0]
    pr_ids = [int(v) for v in np.unique(pr_inst) if v > 0]
    n_gt = len(gt_ids)
    n_pr = len(pr_ids)

    gt_cls = _instance_majority_classes(gt_inst, gt_type)
    pr_cls = _instance_majority_classes(pr_inst, pr_type)

    gt_areas = {gid: int(np.sum(gt_inst == gid)) for gid in gt_ids}
    pr_areas = {pid: int(np.sum(pr_inst == pid)) for pid in pr_ids}

    # Fast pairwise IoU matrix via co-occurring non-zero pixels
    iou_mat = np.zeros((n_gt, n_pr), dtype=np.float64)
    if n_gt > 0 and n_pr > 0:
        gt_idx_map = {gid: i for i, gid in enumerate(gt_ids)}
        pr_idx_map = {pid: j for j, pid in enumerate(pr_ids)}
        both_nz = (gt_inst > 0) & (pr_inst > 0)
        if bool(np.any(both_nz)):
            g_flat = gt_inst[both_nz]
            p_flat = pr_inst[both_nz]
            pairs, counts = np.unique(
                np.stack([g_flat, p_flat], axis=1), axis=0, return_counts=True
            )
            for (gid, pid), inter in zip(pairs, counts):
                i = gt_idx_map[int(gid)]
                j = pr_idx_map[int(pid)]
                union = gt_areas[int(gid)] + pr_areas[int(pid)] - int(inter)
                iou_mat[i, j] = float(inter) / float(max(union, 1))

        # Optimal maximum-IoU bipartite matching
        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        matched_pairs: List[Tuple[int, int, float]] = []
        matched_gt = set()
        matched_pr = set()
        for r, c in zip(row_ind, col_ind):
            score = float(iou_mat[r, c])
            if score >= float(iou_thresh):
                gid = gt_ids[int(r)]
                pid = pr_ids[int(c)]
                matched_pairs.append((gid, pid, score))
                matched_gt.add(gid)
                matched_pr.add(pid)
    else:
        matched_pairs = []
        matched_gt = set()
        matched_pr = set()

    tp_correct = 0
    tp_misclass = 0
    iou_sum_all = 0.0
    iou_sum_correct = 0.0
    for gid, pid, score in matched_pairs:
        iou_sum_all += score
        if gt_cls[gid] == pr_cls[pid]:
            tp_correct += 1
            iou_sum_correct += score
        else:
            tp_misclass += 1

    fp_phantom_ids = [pid for pid in pr_ids if pid not in matched_pr]
    fp_phantom_set = set(fp_phantom_ids)
    fn_missed_ids = [gid for gid in gt_ids if gid not in matched_gt]
    tp_total = tp_correct + tp_misclass
    fp_phantom = len(fp_phantom_ids)
    fn_missed = len(fn_missed_ids)

    # Panoptic metrics (binary detection & class-exact recovery)
    dq = (2.0 * tp_total) / float(max(2 * tp_total + fp_phantom + fn_missed, 1)) if (n_gt + n_pr) > 0 else 1.0
    sq = (iou_sum_all / float(tp_total)) if tp_total > 0 else 0.0
    pq = dq * sq

    dq_cls = (
        (2.0 * tp_correct) / float(max(2 * tp_correct + (fp_phantom + tp_misclass) + (fn_missed + tp_misclass), 1))
        if (n_gt + n_pr) > 0
        else 1.0
    )
    sq_cls = (iou_sum_correct / float(tp_correct)) if tp_correct > 0 else 0.0
    pq_cls = dq_cls * sq_cls

    # Per-class stratified PQ (4-major optical-resolvable vs 2-rare optical-cutoff classes)
    # Uses per-class optimal matching (CoNIC/HoVer-Net standard) so a cross-class overlap cannot
    # rob a valid same-class match when iou_thresh <= 0.5.
    all_classes = sorted(set(major_classes) | set(rare_classes))
    per_class_pq: Dict[int, Optional[float]] = {}
    for cid in all_classes:
        c_gt_idx = [i for i, gid in enumerate(gt_ids) if gt_cls[gid] == cid]
        c_pr_idx = [j for j, pid in enumerate(pr_ids) if pr_cls[pid] == cid]
        if not c_gt_idx and not c_pr_idx:
            per_class_pq[int(cid)] = None
            continue
        c_tp_scores: List[float] = []
        if c_gt_idx and c_pr_idx:
            sub_iou = iou_mat[np.ix_(c_gt_idx, c_pr_idx)]
            r_sub, c_sub = linear_sum_assignment(-sub_iou)
            for rr, cc in zip(r_sub, c_sub):
                sc = float(sub_iou[rr, cc])
                if sc >= float(iou_thresh):
                    c_tp_scores.append(sc)
        c_fp = len(c_pr_idx) - len(c_tp_scores)
        c_fn = len(c_gt_idx) - len(c_tp_scores)
        c_dq = (2.0 * len(c_tp_scores)) / float(max(2 * len(c_tp_scores) + c_fp + c_fn, 1))
        c_sq = (sum(c_tp_scores) / float(len(c_tp_scores))) if c_tp_scores else 0.0
        per_class_pq[int(cid)] = float(c_dq * c_sq)

    major_vals = [per_class_pq[c] for c in major_classes if per_class_pq.get(c) is not None]
    rare_vals = [per_class_pq[c] for c in rare_classes if per_class_pq.get(c) is not None]

    # Ghost-crypt / acellular negative-control phantom hallucination audit
    ghost_fp_count = 0
    ghost_total_pred = 0
    if ghost_crypt_mask is not None:
        gcm = np.asarray(ghost_crypt_mask, dtype=np.float32) > 0.5
        if gcm.shape != gt_inst.shape:
            raise ValueError(f"ghost_crypt_mask shape {gcm.shape} must match {gt_inst.shape}")
        for pid in pr_ids:
            pm = pr_inst == pid
            if float(np.mean(gcm[pm])) >= 0.5:
                ghost_total_pred += 1
                if pid in fp_phantom_set:
                    ghost_fp_count += 1

    return {
        "n_gt": n_gt,
        "n_pred": n_pr,
        "tp_correct": tp_correct,
        "tp_misclass": tp_misclass,
        "fp_phantom": fp_phantom,
        "fn_missed": fn_missed,
        "dq": float(dq),
        "sq": float(sq),
        "pq": float(pq),
        "class_exact_pq": float(pq_cls),
        "precision": float(tp_total / max(n_pr, 1)),
        "recall": float(tp_total / max(n_gt, 1)),
        "phantom_hallucination_rate": float(fp_phantom / max(n_pr, 1)),
        "semantic_recovery_rate": float(tp_correct / max(n_gt, 1)),
        "misclassification_rate": float(tp_misclass / max(tp_total, 1)),
        "per_class_pq": per_class_pq,
        "mpq_4major": float(np.mean(major_vals)) if major_vals else None,
        "mpq_2rare": float(np.mean(rare_vals)) if rare_vals else None,
        "ghost_crypt_fp_count": ghost_fp_count,
        "ghost_total_pred": ghost_total_pred,
        "ghost_crypt_hallucination_rate": float(ghost_fp_count / max(n_pr, 1)) if ghost_crypt_mask is not None else None,
    }


# =============================================================================
# 3. Patient-Cluster LOPO Conformal Selective Risk Control (AURC / E-AURC)
# =============================================================================
def _average_ranks(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (float(i + 1) + float(j))
        i = j
    return ranks


def compute_spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation coefficient in ``[-1, 1]``."""
    ax = np.asarray(x, dtype=np.float64).reshape(-1)
    ay = np.asarray(y, dtype=np.float64).reshape(-1)
    if ax.size != ay.size or ax.size < 2:
        return 0.0
    if not (bool(np.isfinite(ax).all()) and bool(np.isfinite(ay).all())):
        raise ValueError("compute_spearman_corr inputs must contain finite numbers")
    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(dx, dy)) / denom, -1.0, 1.0))


def compute_binary_auroc_auprc(
    scores: Sequence[float],
    labels: Sequence[Union[bool, int]],
) -> Dict[str, Any]:
    """Exact tie-aware Mann-Whitney AUROC and step AUPRC (pure NumPy)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1) != 0
    if s.size != y.size or s.size == 0:
        raise ValueError("scores and labels must be non-empty equal-length sequences")
    if not bool(np.isfinite(s).all()):
        raise ValueError("scores must contain only finite numbers")
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {"applicable": False, "auroc": None, "auprc": None, "n_pos": n_pos, "n_neg": n_neg}

    ranks = _average_ranks(s)
    auroc = (float(np.sum(ranks[y])) - 0.5 * float(n_pos * (n_pos + 1))) / float(n_pos * n_neg)
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order].astype(np.int64)
    distinct = np.flatnonzero(np.diff(s_desc) != 0)
    ends = np.concatenate([distinct, np.asarray([s_desc.size - 1], dtype=np.int64)])
    tps = np.cumsum(y_desc)[ends].astype(np.float64)
    fps = (ends + 1).astype(np.float64) - tps
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / float(n_pos)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    auprc = float(np.sum((rec - rec_prev) * prec))
    return {
        "applicable": True,
        "auroc": float(np.clip(auroc, 0.0, 1.0)),
        "auprc": float(np.clip(auprc, 0.0, 1.0)),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def _tie_averaged_aurc(order_scores: np.ndarray, losses: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact tie-averaged Area Under Risk-Coverage Curve (AURC)."""
    n = int(losses.size)
    # Group equal scores and replace each tied group's losses with the group mean
    order = np.argsort(order_scores, kind="mergesort")
    s_sorted = order_scores[order]
    l_sorted = losses[order].copy()
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            l_sorted[i:j] = float(np.mean(l_sorted[i:j]))
        i = j

    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / float(n)
    selective_risks = np.cumsum(l_sorted) / ks
    aurc = float(np.mean(selective_risks))
    return aurc, coverages, selective_risks


def compute_selective_risk_coverage(
    scores: Sequence[float],
    losses: Sequence[float],
    *,
    high_risk_quantile: float = 0.80,
) -> Dict[str, Any]:
    """Compute exact tie-averaged ``AURC``, ``Oracle-AURC``, ``E-AURC``, and risk-at-coverage.

    Lower uncertainty ``scores`` are accepted first (higher score => higher hallucination risk).
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    ell = np.asarray(losses, dtype=np.float64).reshape(-1)
    if s.size != ell.size or s.size == 0:
        raise ValueError("scores and losses must be non-empty arrays of identical length")
    if not (bool(np.isfinite(s).all()) and bool(np.isfinite(ell).all())):
        raise ValueError("scores and losses must contain only finite numbers")
    if float(np.min(ell)) < 0.0:
        raise ValueError("losses must be non-negative")

    aurc, cov, sel_risk = _tie_averaged_aurc(s, ell)
    oracle_aurc, _, _ = _tie_averaged_aurc(ell, ell)
    e_aurc = max(0.0, aurc - oracle_aurc)

    def _risk_at_cov(target_cov: float) -> float:
        idx = int(np.clip(math.ceil(target_cov * ell.size) - 1, 0, ell.size - 1))
        return float(sel_risk[idx])

    thresh_hi = float(np.quantile(ell, float(high_risk_quantile)))
    high_risk_labels = ell > thresh_hi
    if not bool(np.any(high_risk_labels)) and float(np.max(ell)) > float(np.min(ell)):
        high_risk_labels = ell >= thresh_hi
    roc = compute_binary_auroc_auprc(s, high_risk_labels)

    return {
        "n_samples": int(ell.size),
        "full_coverage_risk": float(np.mean(ell)),
        "aurc": float(aurc),
        "oracle_aurc": float(oracle_aurc),
        "e_aurc": float(e_aurc),
        "risk_at_cov_80": _risk_at_cov(0.80),
        "risk_at_cov_90": _risk_at_cov(0.90),
        "risk_at_cov_95": _risk_at_cov(0.95),
        "spearman_rho": compute_spearman_corr(s, ell),
        "high_risk_auroc": roc["auroc"],
        "high_risk_auprc": roc["auprc"],
        "coverages": cov.tolist(),
        "selective_risks": sel_risk.tolist(),
    }


def enforce_zero_leakage_calibration_eval(
    cal_patient_ids: Iterable[str],
    eval_patient_ids: Iterable[str],
) -> None:
    """Reject any patient overlap between conformal calibration and evaluation cohorts."""
    cal_set = {str(p).strip() for p in cal_patient_ids if str(p).strip()}
    eval_set = {str(p).strip() for p in eval_patient_ids if str(p).strip()}
    overlap = cal_set & eval_set
    if overlap:
        raise ValueError(
            f"Conformal calibration/evaluation patient leakage detected: {sorted(overlap)}"
        )


def _cluster_accepted_risk(
    scores: np.ndarray,
    losses: np.ndarray,
    patient_ids: Sequence[str],
    tau: float,
) -> Tuple[float, float, int]:
    """Compute unweighted mean patient-cluster accepted loss ``(1/C) Σ_c L̄_c(tau)`` & coverage."""
    by_pat: Dict[str, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        by_pat.setdefault(str(pid), []).append(idx)
    c_count = len(by_pat)
    if c_count == 0:
        raise ValueError("At least one patient cluster is required")

    pat_losses: List[float] = []
    pat_covs: List[float] = []
    for idxs in by_pat.values():
        s_c = scores[idxs]
        l_c = losses[idxs]
        acc = s_c <= tau
        # Selective risk contribution: accepted samples incur their loss, deferred incur 0
        pat_losses.append(float(np.mean(np.where(acc, l_c, 0.0))))
        pat_covs.append(float(np.mean(acc)))
    return float(np.mean(pat_losses)), float(np.mean(pat_covs)), c_count


def calibrate_patient_cluster_conformal_threshold(
    scores: Sequence[float],
    losses: Sequence[float],
    patient_ids: Sequence[str],
    *,
    alpha: float = 0.05,
    loss_bound: float = 1.0,
) -> Dict[str, Any]:
    """Calibrate finite-sample patient-cluster Conformal Risk Control threshold ``tau_hat``.

    Finds the largest threshold ``tau_hat`` (maximizing clinical acceptance coverage) such that:
        ``R_hat_C(tau) = (Σ_{c=1}^C L̄_c(tau) + B) / (C + 1) <= alpha``
    guaranteeing ``E[L̄_test(tau_hat)] <= alpha`` under patient-level exchangeability.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    ell = np.asarray(losses, dtype=np.float64).reshape(-1)
    pids = [str(p) for p in patient_ids]
    if not (s.size == ell.size == len(pids)) or s.size == 0:
        raise ValueError("scores, losses, and patient_ids must have identical non-empty lengths")
    if not (bool(np.isfinite(s).all()) and bool(np.isfinite(ell).all())):
        raise ValueError("scores and losses must contain only finite numbers")
    if float(np.min(ell)) < 0.0 or float(np.max(ell)) > float(loss_bound) + 1e-12:
        raise ValueError(f"losses must lie in [0, loss_bound={loss_bound}]")
    if not (0.0 < float(alpha) <= float(loss_bound)):
        raise ValueError(f"alpha must lie in (0, loss_bound], got {alpha}")

    unique_pats = sorted(set(pids))
    n_clusters = len(unique_pats)
    min_achievable_alpha = float(loss_bound) / float(n_clusters + 1)

    if min_achievable_alpha > float(alpha) + 1e-12:
        # Finite JSON-safe reject-all threshold strictly below all calibration & bounded test scores
        reject_all_tau = min(-1e9, float(np.nextafter(float(np.min(s)), -np.inf)) - 1.0)
        return {
            "tau_hat": reject_all_tau,
            "feasible": False,
            "alpha": float(alpha),
            "loss_bound": float(loss_bound),
            "n_clusters": n_clusters,
            "min_achievable_alpha": min_achievable_alpha,
            "cal_upper_risk_bound": min_achievable_alpha,
            "cal_empirical_cluster_risk": 0.0,
            "cal_coverage": 0.0,
        }

    # L̄_c(tau) is monotone non-decreasing in tau, so the CRC upper bound is too: binary-search the
    # largest valid candidate (O(N log N)) instead of an O(U * N) linear scan. The reject-all
    # fallback uses np.nextafter so it stays strictly below min(score) for any score magnitude
    # (a fixed `- 1e-9` offset is swallowed by float64 rounding once |score| > ~1e7).
    unique_scores = np.unique(s)
    reject_all_tau = min(-1e9, float(np.nextafter(float(unique_scores[0]), -np.inf)) - 1.0)
    candidates = [reject_all_tau] + [float(v) for v in unique_scores]

    def _upper(tau_val: float) -> Tuple[float, float, float, int]:
        emp_r, cov_r, c_cnt_r = _cluster_accepted_risk(s, ell, pids, tau_val)
        return (emp_r * float(c_cnt_r) + float(loss_bound)) / float(c_cnt_r + 1), emp_r, cov_r, c_cnt_r

    chosen_tau = candidates[0]
    chosen_upper, chosen_emp, chosen_cov, _ = _upper(chosen_tau)

    lo, hi = 1, len(candidates) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        upper_bound, emp_risk, cov, _ = _upper(candidates[mid])
        if upper_bound <= float(alpha) + 1e-12:
            chosen_tau = candidates[mid]
            chosen_upper = upper_bound
            chosen_emp = emp_risk
            chosen_cov = cov
            lo = mid + 1
        else:
            hi = mid - 1

    return {
        "tau_hat": float(chosen_tau),
        "feasible": True,
        "alpha": float(alpha),
        "loss_bound": float(loss_bound),
        "n_clusters": n_clusters,
        "min_achievable_alpha": min_achievable_alpha,
        "cal_upper_risk_bound": float(chosen_upper),
        "cal_empirical_cluster_risk": float(chosen_emp),
        "cal_coverage": float(chosen_cov),
    }


def evaluate_lopo_conformal_risk_control(
    scores: Sequence[float],
    losses: Sequence[float],
    patient_ids: Sequence[str],
    *,
    alpha: float = 0.15,
    loss_bound: float = 1.0,
) -> Dict[str, Any]:
    """Run Leave-One-Patient-Out (LOPO) Conformal Selective Risk Control evaluation."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    ell = np.asarray(losses, dtype=np.float64).reshape(-1)
    pids = [str(p) for p in patient_ids]
    if not (s.size == ell.size == len(pids)) or s.size == 0:
        raise ValueError("scores, losses, and patient_ids must have identical non-empty lengths")
    if not (bool(np.isfinite(s).all()) and bool(np.isfinite(ell).all())):
        raise ValueError("scores and losses must contain only finite numbers")
    unique_pats = sorted(set(pids))
    if len(unique_pats) < 2:
        raise ValueError("LOPO evaluation requires at least 2 distinct patients")

    fold_results: List[Dict[str, Any]] = []
    for held_out in unique_pats:
        cal_mask = np.asarray([p != held_out for p in pids], dtype=bool)
        eval_mask = ~cal_mask
        cal_pids = [p for p, keep in zip(pids, cal_mask) if keep]
        eval_pids = [p for p, keep in zip(pids, eval_mask) if keep]
        enforce_zero_leakage_calibration_eval(cal_pids, eval_pids)

        cal = calibrate_patient_cluster_conformal_threshold(
            s[cal_mask], ell[cal_mask], cal_pids, alpha=alpha, loss_bound=loss_bound
        )
        tau = float(cal["tau_hat"])
        if bool(cal["feasible"]):
            eval_risk, eval_cov, _ = _cluster_accepted_risk(
                s[eval_mask], ell[eval_mask], eval_pids, tau
            )
        else:
            eval_risk, eval_cov = 0.0, 0.0
        fold_results.append(
            {
                "held_out_patient": held_out,
                "tau_hat": tau,
                "feasible": bool(cal["feasible"]),
                "eval_cluster_risk": float(eval_risk),
                "eval_coverage": float(eval_cov),
            }
        )

    mean_risk = float(np.mean([f["eval_cluster_risk"] for f in fold_results]))
    mean_cov = float(np.mean([f["eval_coverage"] for f in fold_results]))
    n_feasible_folds = sum(1 for f in fold_results if bool(f["feasible"]))
    all_folds_feasible = n_feasible_folds == len(fold_results)
    # Each LOPO fold calibrates on C_cal = n_patients - 1 clusters -> min alpha = B / (C_cal + 1) = B / n_patients.
    min_achievable_alpha = float(loss_bound) / float(len(unique_pats))
    vacuous_zero_coverage = bool(mean_cov <= 1e-12)
    rc_summary = compute_selective_risk_coverage(s, ell)

    return {
        "n_patients": len(unique_pats),
        "alpha": float(alpha),
        "loss_bound": float(loss_bound),
        "min_achievable_alpha": min_achievable_alpha,
        "n_feasible_folds": int(n_feasible_folds),
        "all_folds_feasible": bool(all_folds_feasible),
        "vacuous_zero_coverage": vacuous_zero_coverage,
        "lopo_mean_cluster_risk": mean_risk,
        "lopo_mean_coverage": mean_cov,
        # Honest CRC check: infeasible alpha (< B / n_patients -> 0% coverage) must NEVER report risk_controlled=True
        "risk_controlled": bool(all_folds_feasible and mean_risk <= float(alpha) + 1e-12),
        "aurc": float(rc_summary["aurc"]),
        "oracle_aurc": float(rc_summary["oracle_aurc"]),
        "e_aurc": float(rc_summary["e_aurc"]),
        "spearman_rho": float(rc_summary["spearman_rho"]),
        "folds": fold_results,
    }


# =============================================================================
# 4. Non-Occluding Cividis Risk Contour Renderer (0.000 Interior ΔE_00)
# =============================================================================
def render_non_occluding_cividis_contours(
    rgb_u8: np.ndarray,
    risk_map: np.ndarray,
    *,
    thresholds: Sequence[float] = (0.50, 0.75, 0.90),
    contour_thickness: int = 2,
) -> Dict[str, Any]:
    """Render non-occluding colorblind-safe ``Cividis`` iso-risk contours over RGB histology.

    Guarantees that **100% of pixels strictly inside high-risk regions (not on the contour
    boundary) remain bit-exact identical to ``rgb_u8``** (``interior_max_abs_diff == 0``,
    ``interior_delta_e == 0.000``), preventing diagnostic occlusion and anchoring bias.
    """
    img = np.asarray(rgb_u8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {img.shape}")
    if img.dtype != np.uint8:
        f = img.astype(np.float32)
        if f.size > 0 and float(np.nanmax(f)) <= 1.5:
            f = f * 255.0
        img_u8 = np.clip(np.round(f), 0, 255).astype(np.uint8)
    else:
        img_u8 = img.copy()

    rmap = np.asarray(risk_map, dtype=np.float32)
    if rmap.shape != img_u8.shape[:2]:
        raise ValueError(
            f"risk_map shape {rmap.shape} must match image spatial shape {img_u8.shape[:2]}"
        )

    levels = sorted(float(t) for t in thresholds)
    if not levels:
        raise ValueError("thresholds must contain at least one iso-risk level")

    overlay = img_u8.copy()
    contour_mask = np.zeros(img_u8.shape[:2], dtype=bool)
    thickness = max(1, int(contour_thickness))
    k_diam = 2 * thickness + 1
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))

    for level in levels:
        binary = (rmap >= level).astype(np.uint8)
        if not bool(np.any(binary)):
            continue
        # Strictly exterior contour ring (captures outer boundaries AND inner holes via CCOMP/morphology):
        # never encroaches inward into `rmap >= level`, guaranteeing zero interior occlusion of that level.
        contours, _ = cv2.findContours(binary * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        dilated = cv2.dilate(binary, dil_kernel, iterations=1)
        draw_bool = (dilated > 0) & (binary == 0)
        if not bool(np.any(draw_bool)):
            # Fallback if region fills the entire image border-to-border: draw 1px perimeter only
            eroded = cv2.erode(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
            draw_bool = (binary > 0) & (eroded == 0)
        color = _cividis_rgb_u8(level)
        overlay[draw_bool] = np.asarray(color, dtype=np.uint8)
        contour_mask |= draw_bool

    high_risk_union = rmap >= levels[0]
    highest_level_mask = rmap >= levels[-1]
    interior_unchanged_mask = high_risk_union & (~contour_mask)
    if bool(np.any(interior_unchanged_mask)):
        interior_diff = np.abs(
            overlay[interior_unchanged_mask].astype(np.int32)
            - img_u8[interior_unchanged_mask].astype(np.int32)
        )
        interior_max_abs_diff = int(np.max(interior_diff))
    else:
        interior_max_abs_diff = 0

    # Non-tautological check on the highest-risk core (NO `~contour_mask` subtraction!):
    if bool(np.any(highest_level_mask)):
        core_diff = np.abs(
            overlay[highest_level_mask].astype(np.int32)
            - img_u8[highest_level_mask].astype(np.int32)
        )
        highest_level_interior_max_abs_diff = int(np.max(core_diff))
    else:
        highest_level_interior_max_abs_diff = 0

    n_union = int(np.sum(high_risk_union))
    interior_occlusion_fraction = (
        float(np.sum(high_risk_union & contour_mask)) / float(n_union) if n_union > 0 else 0.0
    )

    return {
        "overlay_u8": overlay,
        "contour_mask": contour_mask,
        "interior_unchanged_mask": interior_unchanged_mask,
        "contour_pixel_count": int(np.sum(contour_mask)),
        "interior_pixel_count": int(np.sum(interior_unchanged_mask)),
        "interior_max_abs_diff": interior_max_abs_diff,
        "highest_level_interior_max_abs_diff": highest_level_interior_max_abs_diff,
        "interior_occlusion_fraction": interior_occlusion_fraction,
        "thresholds": levels,
    }

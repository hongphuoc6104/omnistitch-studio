"""`CALIFUSE-CRC` Conformal Hallucination & On-Cone OOD Gate for Track C.

Combines three orthogonal epistemic uncertainty signals to distinguish true context-recoverable
histological semantics from optical null-space hallucinations (`Ghost Crypts` coagulative
necrosis, `HC-01..05` forceps crush / electrocautery / packed RBC clots, `OD > 2.5` folds):
  1. Multi-Teacher Head Disagreement (`CALIFUSE`, `arXiv:2611.26159`): Jensen-Shannon
     Divergence across teacher-specific diagnostic distributions.
  2. Foundation Orthogonal Subspace Residual (`|| (I - U_k U_k^T)(z - mu_GI) ||_2 / sigma_perp`):
     Detects stealth on-cone OOD anomalies invisible to Beer-Lambert color checks.
  3. Multi-View Overlap / Dihedral `D4` Embedding Dispersion.

Calibrates deferral threshold `tau_hat` strictly at the **patient-cluster level** (`LAW-01`
zero patient overlap between `val` and `test`), computing `AURC`, `E-AURC`, finite-sample
upper selective risk bounds, and non-occluding **`Cividis #FDEA45`** deferral contours
(`0.000` interior `Delta E_00`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Accessible deuteranopia-safe Cividis highlight yellow (#FDEA45) for non-occluding contours
CIVIDIS_CONTOUR_RGB_UINT8: Tuple[int, int, int] = (253, 234, 69)


def compute_califuse_jsd(
    teacher_logits: Mapping[str, torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Jensen-Shannon Divergence `JSD(p_1, ..., p_M)` across teacher-specific heads.

    Returns:
        Normalized JSD score in `[0, 1]` of shape `(B,)`.
    """
    if not teacher_logits:
        raise ValueError("teacher_logits cannot be empty")
    probs = [F.softmax(logits.float(), dim=-1) for logits in teacher_logits.values()]
    if len(probs) == 1:
        # Fallback to normalized predictive entropy if only 1 teacher head is active
        p = probs[0].clamp_min(eps)
        ent = -(p * torch.log(p)).sum(dim=-1)
        return ent / max(math.log(float(p.shape[-1])), 1e-6)

    m_count = len(probs)
    p_bar = torch.stack(probs, dim=0).mean(dim=0).clamp_min(eps)
    h_bar = -(p_bar * torch.log(p_bar)).sum(dim=-1)

    h_mean = torch.zeros_like(h_bar)
    for p in probs:
        pc = p.clamp_min(eps)
        h_mean = h_mean - (pc * torch.log(pc)).sum(dim=-1) / float(m_count)

    jsd = (h_bar - h_mean).clamp_min(0.0)
    return (jsd / math.log(float(m_count))).clamp(0.0, 1.0)


def fit_delta_counterfactual_basis(
    z_view_a: torch.Tensor,
    z_view_b: torch.Tensor,
    rank: int = 8,
) -> torch.Tensor:
    """Extract top-`rank` nuisance directions from physical same-cell counterfactual pairs (`DELTA`).

    Given embeddings `(z_view_a, z_view_b)` of the exact same physical cells captured under
    different vignetting / exposure positions (`3,376` CTUMP overlap edges), their difference
    `Delta z = z_a - z_b` spans pure optical nuisance variance with zero biological change.

    Returns:
        Orthonormal basis `V_nuis` of shape `(D, r_eff)`.
    """
    if z_view_a.shape != z_view_b.shape or z_view_a.ndim != 2:
        raise ValueError("z_view_a and z_view_b must have identical 2D shape (N, D)")
    diffs = (z_view_a.float() - z_view_b.float())
    diffs = diffs - diffs.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(diffs, full_matrices=False)
    r_eff = min(int(rank), vh.shape[0])
    return vh[:r_eff].T.contiguous()


class OrthogonalSubspaceOODDetector:
    """Principal GI Mucosal Subspace OOD Detector catching On-Cone Stealth (`Ghost Crypts`)."""

    def __init__(self, subspace_dim: int = 32, eps: float = 1e-6) -> None:
        self.subspace_dim = int(subspace_dim)
        self.eps = float(eps)
        self.mean_: Optional[torch.Tensor] = None
        self.basis_: Optional[torch.Tensor] = None
        self.sigma_perp_: float = 1.0

    @torch.no_grad()
    def fit(self, z_in_dist: torch.Tensor) -> "OrthogonalSubspaceOODDetector":
        if z_in_dist.ndim != 2 or z_in_dist.shape[0] < 4:
            raise ValueError("z_in_dist must be 2D (N >= 4, D)")
        zf = z_in_dist.float()
        mu = zf.mean(dim=0, keepdim=True)
        centered = zf - mu
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        k = min(self.subspace_dim, max(1, min(zf.shape[0] - 2, vh.shape[0] - 1)))
        u_k = vh[:k].T.contiguous()  # (D, k)

        proj = (centered @ u_k) @ u_k.T
        perp = centered - proj
        norms = torch.norm(perp, p=2, dim=-1)
        self.mean_ = mu.detach().clone()
        self.basis_ = u_k.detach().clone()
        self.sigma_perp_ = float(torch.quantile(norms, 0.50).item() + self.eps)
        return self

    @torch.no_grad()
    def score(self, z: torch.Tensor) -> torch.Tensor:
        if self.mean_ is None or self.basis_ is None:
            raise RuntimeError("OrthogonalSubspaceOODDetector must be fit() before score()")
        zf = z.float()
        mu = self.mean_.to(zf.device)
        u_k = self.basis_.to(zf.device)
        centered = zf - mu
        perp = centered - (centered @ u_k) @ u_k.T
        return torch.norm(perp, p=2, dim=-1) / max(self.sigma_perp_, self.eps)


def _tie_averaged_sorted_losses(order_scores: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Sort `losses` by ascending `order_scores`, replacing each tied-score group by its mean.

    Makes `AURC` invariant to the arbitrary input order of samples sharing an identical score
    (e.g. a saturated `tanh` OOD residual or constant JSD), which plain `argsort` does not.
    """
    order = np.argsort(order_scores, kind="mergesort")
    s_sorted = order_scores[order]
    l_sorted = losses[order].astype(np.float64, copy=True)
    n = int(l_sorted.size)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            l_sorted[i:j] = float(np.mean(l_sorted[i:j]))
        i = j
    return l_sorted


def compute_selective_risk_coverage_metrics(
    scores: Sequence[float],
    losses: Sequence[float],
) -> Dict[str, float]:
    """Compute exact tie-averaged `AURC`, `Oracle-AURC`, and Excess AURC (`E-AURC`)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    ell = np.asarray(losses, dtype=np.float64).reshape(-1)
    if s.size == 0 or s.size != ell.size:
        raise ValueError("scores and losses must be non-empty 1D arrays of equal length")
    if not (np.isfinite(s).all() and np.isfinite(ell).all()):
        raise ValueError("scores and losses must be finite")

    n = s.size
    ks = np.arange(1, n + 1, dtype=np.float64)
    cum_risks = np.cumsum(_tie_averaged_sorted_losses(s, ell)) / ks
    aurc = float(np.mean(cum_risks))

    oracle_risks = np.cumsum(np.sort(ell, kind="mergesort")) / ks
    oracle_aurc = float(np.mean(oracle_risks))
    return {
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": max(0.0, aurc - oracle_aurc),
        "full_coverage_risk": float(np.mean(ell)),
    }


class CalifuseConformalGate:
    """Patient-Clustered Conformal Selective Risk Gate (`CALIFUSE-CRC`)."""

    def __init__(
        self,
        w_jsd: float = 0.45,
        w_orth: float = 0.35,
        w_disp: float = 0.20,
        subspace_dim: int = 24,
    ) -> None:
        self.w_jsd = float(w_jsd)
        self.w_orth = float(w_orth)
        self.w_disp = float(w_disp)
        self.ood_detector = OrthogonalSubspaceOODDetector(subspace_dim=subspace_dim)
        self.tau_hat_: Optional[float] = None
        self.cal_patients_: Tuple[str, ...] = ()
        self.cal_feasible_: bool = False
        self.target_alpha_: float = 0.10
        self.loss_bound_: float = 1.0

    def fit_ood_subspace(self, z_cal_in_dist: torch.Tensor) -> None:
        self.ood_detector.fit(z_cal_in_dist)

    @torch.no_grad()
    def compute_nonconformity_score(
        self,
        z_shared: torch.Tensor,
        teacher_logits: Optional[Mapping[str, torch.Tensor]] = None,
        z_counterfactual_view: Optional[torch.Tensor] = None,
        teacher_embeddings: Optional[Mapping[str, torch.Tensor]] = None,
        teacher_embeddings_cf: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute composite `CALIFUSE-CRC` non-conformity score `S_total(x)`.

        When `teacher_logits` is omitted or `w_jsd == 0` (e.g., Stage-1 self-supervised checkpoints
        where `califuse_classifiers` are untrained), skips untrained-classifier JSD noise and
        combines the orthogonal subspace OOD residual with shared + multi-teacher counterfactual
        embedding dispersion.
        """
        orth = self.ood_detector.score(z_shared)
        # Squash normalized orthogonal residual smoothly to [0, 2] scale while preserving monotonicity
        orth_scaled = torch.tanh(0.35 * orth) * 2.0

        use_jsd = (self.w_jsd > 0.0) and (teacher_logits is not None) and (len(teacher_logits) > 0)
        jsd = compute_califuse_jsd(teacher_logits) if use_jsd else torch.zeros_like(orth_scaled)  # type: ignore[arg-type]

        disp_terms: List[torch.Tensor] = []
        if z_counterfactual_view is not None:
            u1 = F.normalize(z_shared.float(), p=2, dim=-1, eps=1e-6)
            u2 = F.normalize(z_counterfactual_view.float(), p=2, dim=-1, eps=1e-6)
            disp_terms.append((1.0 - (u1 * u2).sum(dim=-1)).clamp(0.0, 2.0))
        if teacher_embeddings is not None and teacher_embeddings_cf is not None:
            for k, ea in teacher_embeddings.items():
                if k in teacher_embeddings_cf:
                    ua = F.normalize(ea.float(), p=2, dim=-1, eps=1e-6)
                    ub = F.normalize(teacher_embeddings_cf[k].float(), p=2, dim=-1, eps=1e-6)
                    disp_terms.append((1.0 - (ua * ub).sum(dim=-1)).clamp(0.0, 2.0))
        if disp_terms:
            disp = torch.stack(disp_terms, dim=0).mean(dim=0)
        else:
            disp = torch.zeros_like(orth_scaled)

        if use_jsd:
            return self.w_jsd * jsd + self.w_orth * orth_scaled + self.w_disp * disp
        denom = max(self.w_orth + self.w_disp, 1e-8)
        return (self.w_orth / denom) * orth_scaled + (self.w_disp / denom) * disp

    @staticmethod
    def _cluster_crc_stats(
        s_arr: np.ndarray,
        e_arr: np.ndarray,
        pat_index: Sequence[np.ndarray],
        tau: float,
    ) -> Tuple[float, float, float]:
        """Return `(mean_c L_c(tau), mean_c coverage_c, mean_c conditional selective risk_c)`.

        `L_c(tau) = mean_i(e_i * 1{s_i <= tau})` (deferred samples incur 0 loss) is monotone
        non-decreasing in `tau`, which is exactly what Conformal Risk Control requires. The
        conditional selective risk `mean(e | accepted)` is reported for transparency only (it is
        NOT monotone in `tau` and cannot carry a CRC guarantee).
        """
        crc_losses: List[float] = []
        covs: List[float] = []
        sel_risks: List[float] = []
        for idx in pat_index:
            acc = s_arr[idx] <= tau
            e_c = e_arr[idx]
            crc_losses.append(float(np.mean(np.where(acc, e_c, 0.0))))
            covs.append(float(np.mean(acc)))
            sel_risks.append(float(np.mean(e_c[acc])) if bool(np.any(acc)) else 0.0)
        return float(np.mean(crc_losses)), float(np.mean(covs)), float(np.mean(sel_risks))

    def calibrate_patient_clusters(
        self,
        scores: Sequence[float],
        errors: Sequence[float],
        patient_ids: Sequence[str],
        alpha: float = 0.10,
        loss_bound: float = 1.0,
    ) -> Dict[str, object]:
        """Calibrate finite-sample patient-cluster Conformal Risk Control threshold `tau_hat`.

        Selects the largest `tau` (max clinical acceptance) such that
            `(sum_c L_c(tau) + B) / (C + 1) <= alpha`,  `L_c(tau) = mean(e * 1{s <= tau})`,
        guaranteeing `E[L_test(tau_hat)] <= alpha` under patient-level exchangeability
        (Angelopoulos et al., CRC). When `B / (C + 1) > alpha` no threshold can certify the
        target with only `C` calibration patients: `feasible=False`, every sample is deferred
        (`tau_hat` below the minimum score) and `min_achievable_alpha` is reported honestly.
        """
        s_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        e_arr = np.asarray(errors, dtype=np.float64).reshape(-1)
        p_arr = np.asarray([str(p) for p in patient_ids])
        if not (s_arr.size == e_arr.size == p_arr.size and s_arr.size > 0):
            raise ValueError("scores, errors, and patient_ids must have identical non-zero length")
        if not (np.isfinite(s_arr).all() and np.isfinite(e_arr).all()):
            raise ValueError("scores and errors must contain only finite numbers")
        bound = float(loss_bound)
        if not bound > 0.0:
            raise ValueError(f"loss_bound must be > 0, got {loss_bound}")
        if float(np.min(e_arr)) < 0.0 or float(np.max(e_arr)) > bound + 1e-12:
            raise ValueError(f"errors must lie in [0, loss_bound={bound}] for a valid CRC bound")
        if not (0.0 < float(alpha) < bound):
            raise ValueError(f"alpha must lie in (0, loss_bound), got {alpha}")

        unique_pats = sorted(set(p_arr.tolist()))
        c_clusters = len(unique_pats)
        pat_index = [np.flatnonzero(p_arr == pat) for pat in unique_pats]
        self.cal_patients_ = tuple(unique_pats)
        self.target_alpha_ = float(alpha)
        self.loss_bound_ = bound

        min_achievable_alpha = bound / float(c_clusters + 1)
        feasible = bool(min_achievable_alpha <= float(alpha) + 1e-12)

        # Reject-all threshold strictly below all calibration & bounded unseen test scores (JSON-safe).
        reject_all_tau = min(-1e9, float(np.nextafter(float(np.min(s_arr)), -np.inf)) - 1.0)
        chosen_tau = reject_all_tau
        chosen_upper_risk = min_achievable_alpha
        chosen_emp_risk = 0.0
        chosen_cov = 0.0
        chosen_sel_risk = 0.0

        if feasible:
            # L_c(tau) is monotone non-decreasing in tau -> binary search the largest valid tau.
            uniq = np.unique(s_arr)
            lo, hi = 0, int(uniq.size) - 1
            best = -1
            while lo <= hi:
                mid = (lo + hi) // 2
                emp, _, _ = self._cluster_crc_stats(s_arr, e_arr, pat_index, float(uniq[mid]))
                upper = (emp * float(c_clusters) + bound) / float(c_clusters + 1)
                if upper <= float(alpha) + 1e-12:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best >= 0:
                chosen_tau = float(uniq[best])
                chosen_emp_risk, chosen_cov, chosen_sel_risk = self._cluster_crc_stats(
                    s_arr, e_arr, pat_index, chosen_tau
                )
                chosen_upper_risk = (chosen_emp_risk * float(c_clusters) + bound) / float(c_clusters + 1)

        self.tau_hat_ = chosen_tau
        self.cal_feasible_ = bool(feasible)
        rc_metrics = compute_selective_risk_coverage_metrics(s_arr, e_arr)
        return {
            "tau_hat": chosen_tau,
            "feasible": feasible,
            "vacuous_zero_coverage": bool(chosen_cov <= 1e-12),
            "num_calibration_patients": c_clusters,
            "num_calibration_samples": int(s_arr.size),
            "target_alpha": float(alpha),
            "loss_bound": bound,
            "min_achievable_alpha": min_achievable_alpha,
            "calibrated_cluster_coverage": chosen_cov,
            "calibrated_cluster_crc_risk": chosen_emp_risk,
            "calibrated_cluster_selective_risk": chosen_sel_risk,
            "finite_sample_upper_risk": chosen_upper_risk,
            **rc_metrics,
        }

    def evaluate_heldout_patients(
        self,
        scores: Sequence[float],
        errors: Sequence[float],
        patient_ids: Sequence[str],
    ) -> Dict[str, object]:
        """Evaluate fixed `tau_hat` on unseen held-out patients (`LAW-01` zero patient overlap)."""
        if self.tau_hat_ is None:
            raise RuntimeError("Call calibrate_patient_clusters() before evaluate_heldout_patients()")
        test_pats = set(str(p) for p in patient_ids)
        overlap = test_pats.intersection(set(self.cal_patients_))
        if overlap:
            raise ValueError(
                f"LAW-01 patient leakage detected between calibration and test sets: {sorted(overlap)}"
            )

        s_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        e_arr = np.asarray(errors, dtype=np.float64).reshape(-1)
        p_arr = np.asarray([str(p) for p in patient_ids])
        if not (s_arr.size == e_arr.size == p_arr.size and s_arr.size > 0):
            raise ValueError("scores, errors, and patient_ids must have identical non-zero length")
        if self.cal_feasible_:
            accepted = s_arr <= float(self.tau_hat_)
            pat_index = [np.flatnonzero(p_arr == pat) for pat in sorted(test_pats)]
            crc_risk, cov, sel_risk = self._cluster_crc_stats(s_arr, e_arr, pat_index, float(self.tau_hat_))
        else:
            accepted = np.zeros(s_arr.shape, dtype=bool)
            crc_risk, cov, sel_risk = 0.0, 0.0, 0.0

        rc = compute_selective_risk_coverage_metrics(s_arr, e_arr)
        return {
            "tau_hat": float(self.tau_hat_),
            "calibration_feasible": bool(self.cal_feasible_),
            "vacuous_zero_coverage": bool(cov <= 1e-12),
            "num_test_patients": len(test_pats),
            "accepted_fraction": float(np.mean(accepted)),
            "deferred_fraction": float(1.0 - np.mean(accepted)),
            "cluster_coverage": cov,
            # CRC-guaranteed quantity: mean_c mean_i(e_i * 1{accepted_i}) (deferred incur 0 loss)
            "empirical_cluster_crc_risk": crc_risk,
            # Transparency only: mean_c E[e | accepted] (not CRC-certified, not monotone in tau)
            "empirical_cluster_selective_risk": sel_risk,
            "risk_bound_satisfied": bool(self.cal_feasible_ and crc_risk <= self.target_alpha_ + 1e-12),
            **rc,
        }


def render_cividis_deferral_contour(
    rgb_uint8: np.ndarray,
    defer_mask: np.ndarray,
    border_thickness: int = 2,
) -> np.ndarray:
    """Render non-occluding `Cividis #FDEA45` deferral contour preserving `0.000` interior `Delta E_00`.

    Only draws a discrete morphological perimeter ring around deferred regions (`S > tau_hat`),
    leaving 100% of interior tissue pixels completely untouched to avoid pathologist anchoring
    bias and stain color distortion (`AGENTS.md` Invariant #4 & Ergonomics Guideline `#22`).
    """
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 image, got shape {rgb_uint8.shape}")
    if defer_mask.shape != rgb_uint8.shape[:2]:
        raise ValueError("defer_mask spatial shape must match rgb_uint8[:2]")

    out = np.array(rgb_uint8, dtype=np.uint8, copy=True)
    m = (defer_mask > 0).astype(np.uint8)
    if not np.any(m):
        return out

    # Pure-NumPy morphological erosion to extract strictly exterior/perimeter ring pixels
    t = max(1, int(border_thickness))
    padded = np.pad(m, pad_width=t, mode="constant", constant_values=0)
    eroded = np.ones_like(m, dtype=np.uint8)
    h, w = m.shape
    for dy in range(-t, t + 1):
        for dx in range(-t, t + 1):
            if dx * dx + dy * dy <= t * t:
                eroded &= padded[t + dy : t + dy + h, t + dx : t + dx + w]

    contour = (m == 1) & (eroded == 0)
    out[contour] = np.array(CIVIDIS_CONTOUR_RGB_UINT8, dtype=np.uint8)
    return out

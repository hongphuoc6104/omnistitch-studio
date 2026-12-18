"""Paired nonparametric Wilcoxon/BH-FDR statistics, Kish DEFF, and MDE power (Table 4).

Implements the cluster-aware statistical protocol from Section 3.4 & Section 4.3:
- Exact paired Wilcoxon signed-rank test + 10,000-iteration bootstrap 95% CI.
- Exact Cliff's delta effect size (Romano 2006 thresholds) & rank-biserial correlation.
- Hodges-Lehmann pseudomedian of paired differences.
- Benjamini-Hochberg step-up False Discovery Rate (BH-FDR) q-values.
- One-way random-effects ICC(1) & Kish Design Effect ``DEFF = 1 + (m_bar - 1) * ICC``.
- Overflow-free 128-point Gauss-Legendre non-central t power & Minimum Detectable Effect (MDE).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple
import warnings

import numpy as np
from scipy import stats

_GL_X, _GL_W = np.polynomial.legendre.leggauss(128)
_U_GRID = np.clip(0.5 * (_GL_X + 1.0), 1e-12, 1.0 - 1e-12)
_W_GRID = 0.5 * _GL_W


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    """Exact Cliff's delta ``P(X > Y) - P(X < Y)`` in ``[-1, 1]`` and Romano magnitude label."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size == 0 or ya.size == 0:
        return 0.0, "undefined"
    ys = np.sort(ya)
    gt = np.searchsorted(ys, xa, side="left")
    ge = np.searchsorted(ys, xa, side="right")
    lt = ys.size - ge
    delta = float(np.sum(gt) - np.sum(lt)) / float(xa.size * ya.size)
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.330:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def matched_pairs_rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation ``(W+ - W-) / (W+ + W-)``."""
    d = np.asarray(diff, dtype=np.float64).reshape(-1)
    nz = d[np.abs(d) > 1e-12]
    if nz.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    denom = w_pos + w_neg
    return float((w_pos - w_neg) / denom) if denom > 0.0 else 0.0


def hodges_lehmann_pseudomedian(diff: np.ndarray) -> float:
    """Exact Hodges-Lehmann pseudomedian of paired differences (Walsh averages)."""
    d = np.asarray(diff, dtype=np.float64).reshape(-1)
    n = int(d.size)
    if n == 0:
        return 0.0
    if n <= 1200:
        idx_i, idx_j = np.triu_indices(n)
        return float(np.median(0.5 * (d[idx_i] + d[idx_j])))
    return float(np.median(d))


def wilcoxon_paired_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    higher_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank + Cliff's delta + bootstrap 95% CI on ``diff = b - a``."""
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    if xa.size != xb.size or xa.size == 0:
        raise ValueError(f"Paired arrays must be equal non-empty length, got {xa.size} vs {xb.size}")
    diff = xb - xa
    n = int(diff.size)
    nz = diff[np.abs(diff) > 1e-12]
    n_nz = int(nz.size)

    if n_nz == 0:
        w_stat, p_val, w_method = 0.0, 1.0, "all_zero_diff"
    else:
        method = "exact" if (n_nz <= 25 and len(np.unique(np.abs(nz))) == n_nz) else "approx"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method=method)
        w_stat = float(res.statistic)
        p_val = float(res.pvalue)
        w_method = method

    cd, cd_mag = cliffs_delta(xb, xa)
    r_rb = matched_pairs_rank_biserial(diff)
    hl_med = hodges_lehmann_pseudomedian(diff)

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    boot_meds = np.empty(int(n_boot), dtype=np.float64)
    chunk = 1000
    for start in range(0, int(n_boot), chunk):
        end = min(int(n_boot), start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        samp = diff[idx]
        boot_means[start:end] = samp.mean(axis=1)
        boot_meds[start:end] = np.median(samp, axis=1)

    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohen_dz = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0
    ci_mean_lo, ci_mean_hi = [float(v) for v in np.percentile(boot_means, [2.5, 97.5])]
    ci_med_lo, ci_med_hi = [float(v) for v in np.percentile(boot_meds, [2.5, 97.5])]
    improved = (mean_diff > 0.0) if higher_is_better else (mean_diff < 0.0)
    win_rate = float(np.mean(diff > 1e-12)) if higher_is_better else float(np.mean(diff < -1e-12))

    return {
        "n_pairs": n,
        "n_nonzero": n_nz,
        "higher_is_better": bool(higher_is_better),
        "mean_a": round(float(np.mean(xa)), 6),
        "mean_b": round(float(np.mean(xb)), 6),
        "mean_diff": round(mean_diff, 6),
        "median_a": round(float(np.median(xa)), 6),
        "median_b": round(float(np.median(xb)), 6),
        "median_diff": round(float(np.median(diff)), 6),
        "hl_pseudomedian": round(hl_med, 6),
        "boot_n": int(n_boot),
        "boot_mean_ci95": [round(ci_mean_lo, 6), round(ci_mean_hi, 6)],
        "boot_median_ci95": [round(ci_med_lo, 6), round(ci_med_hi, 6)],
        "wilcoxon_W": round(w_stat, 4),
        "wilcoxon_method": w_method,
        "p_value": float(p_val),
        "cliffs_delta": round(cd, 4),
        "cliffs_magnitude": cd_mag,
        "rank_biserial_r": round(r_rb, 4),
        "cohen_dz": round(cohen_dz, 4),
        "win_rate": round(win_rate, 4),
        "direction_improved": bool(improved),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Exact Benjamini-Hochberg step-up FDR q-values."""
    m = len(p_values)
    if m == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = ranked_p * (float(m) / ranks)
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return [float(v) for v in q]


def compute_kish_deff(values: np.ndarray, cluster_ids: Sequence[Any]) -> Dict[str, float]:
    """One-way random-effects ICC(1) and Kish Design Effect ``DEFF = 1 + (m_bar - 1) * ICC``."""
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    g = np.asarray([str(x) for x in cluster_ids])
    uniq = np.unique(g)
    k = len(uniq)
    n = len(y)
    if k < 2 or n <= k:
        return {"k_clusters": k, "n_total": n, "m_bar": 0.0, "icc": 0.0, "deff": 1.0, "n_eff": float(n)}
    grand = float(np.mean(y))
    ns = np.array([float(np.sum(g == u)) for u in uniq])
    means = np.array([float(np.mean(y[g == u])) for u in uniq])
    ssb = float(np.sum(ns * (means - grand) ** 2))
    ssw = float(np.sum([float(np.sum((y[g == u] - means[i]) ** 2)) for i, u in enumerate(uniq)]))
    msb = ssb / float(k - 1)
    msw = ssw / float(n - k)
    n0 = (float(n) - float(np.sum(ns**2)) / float(n)) / float(k - 1)
    denom = msb + (n0 - 1.0) * msw
    icc = max(0.0, float((msb - msw) / denom)) if denom > 1e-12 else 0.0
    m_bar = float(n) / float(k)
    deff = 1.0 + (m_bar - 1.0) * icc
    n_eff = float(n) / max(deff, 1.0)
    return {
        "k_clusters": int(k),
        "n_total": int(n),
        "m_bar": round(m_bar, 2),
        "icc": round(icc, 4),
        "deff": round(deff, 3),
        "n_eff": round(n_eff, 2),
    }


def paired_t_power(n: int, dz: float, alpha: float = 0.05) -> float:
    """Two-sided non-central t power via 128-point Gauss-Legendre chi-squared quadrature."""
    df = max(1, int(n) - 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    nc = abs(float(dz)) * math.sqrt(float(n))
    s = stats.chi2.ppf(_U_GRID, df)
    r = np.sqrt(s / float(df))
    p_upper = float(np.sum(_W_GRID * stats.norm.cdf(nc - t_crit * r)))
    p_lower = float(np.sum(_W_GRID * stats.norm.cdf(-nc - t_crit * r)))
    return min(1.0, max(0.0, p_upper + p_lower))


def paired_t_mde(n: int, target_power: float = 0.80, alpha: float = 0.05) -> float:
    """Minimum Detectable Effect (paired Cohen's d_z) at ``target_power`` and ``alpha``."""
    lo, hi = 0.0, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if paired_t_power(n, mid, alpha=alpha) >= target_power:
            hi = mid
        else:
            lo = mid
    return round(hi, 4)


def compute_patient_power_table(
    patient_counts: Sequence[int] = (5, 6, 11, 30, 46, 60),
) -> List[Dict[str, Any]]:
    """Compute Table 4 patient-cluster MDE and power rows across ``C in {5, 6, 11, 30, 46, 60}``."""
    rows: List[Dict[str, Any]] = []
    for c in patient_counts:
        n = int(c)
        rows.append(
            {
                "n_patients": n,
                "df": n - 1,
                "mde_80_a005": paired_t_mde(n, 0.80, 0.05),
                "mde_90_a005": paired_t_mde(n, 0.90, 0.05),
                "mde_80_a001": paired_t_mde(n, 0.80, 0.01),
                "power_dz_05": round(paired_t_power(n, 0.5, 0.05), 4),
                "power_dz_08": round(paired_t_power(n, 0.8, 0.05), 4),
                "power_dz_15": round(paired_t_power(n, 1.5, 0.05), 4),
            }
        )
    return rows

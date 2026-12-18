"""Reproducible 600 DPI, 1:1 print-scale, pure-black (#000000) figure builder (Fig. 2-5).

Generates publication-ready figures strictly adhering to visual quality invariants:
- Exact 1:1 print width (4.80 in for Springer CCIS/LNCS EN; 6.30 in for A4 Vietnamese report).
- 600 DPI raster export + TrueType-embedded vector PDF (``pdf.fonttype = 42``, 0 Type-3 fonts).
- Pure ``#000000`` text ink on ``#FFFFFF`` background, font size >= 10.0 pt (floor >= 9.5 pt).
- 100% pure unguarded raw generator metrics (Table 2 13-stage divergence & Table 3 Pareto sweep).

CLI usage:
    python3 -m unpaired_virtual_he.figures.build_paper_figures --out-dir ./paper_figures --lang en
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ..blending.weight_blending import BLEND_PRESETS
from ..models.resnet_generator import STAGE_13_ORDER

COL_BLACK = "#000000"
COL_WHITE = "#FFFFFF"
COL_HEM = "#5A2A82"
COL_EOS = "#C94B82"
COL_FROZEN = "#C4CBD4"
COL_BAND_BG = "#ECEFF4"

DPI_EXPORT = 600
WIDTH_EN_IN = 4.80
WIDTH_VI_IN = 6.30

# Exact verified 13-stage divergence data from Table 2 (computed directly on parent checkpoints)
TABLE2_13STAGE_DRIFT: Dict[str, Dict[str, List[float]]] = {
    "10x": {
        "rel_drift_pct": [4.33, 4.82, 4.66, 5.10, 5.25, 5.53, 5.67, 5.64, 5.60, 5.29, 6.45, 4.55, 6.29],
        "angle_deg": [2.48, 2.75, 2.66, 2.92, 3.00, 3.16, 3.24, 3.22, 3.20, 3.02, 3.69, 2.60, 3.59],
    },
    "4x": {
        "rel_drift_pct": [6.01, 6.13, 6.20, 6.01, 6.29, 6.84, 7.18, 7.62, 7.81, 7.70, 9.03, 6.92, 7.95],
        "angle_deg": [3.45, 3.51, 3.55, 3.45, 3.60, 3.92, 4.12, 4.37, 4.48, 4.41, 5.18, 3.97, 4.56],
    },
}

# Exact verified 100% raw unguarded Pareto points from Table 3 (0 post-inference filtering)
TABLE3_RAW_PARETO: Dict[str, List[Dict[str, Any]]] = {
    "10x": [
        {"label": "G_struct", "lap_tis": 0.903, "kid": 0.00803, "star": False},
        {"label": "a=0.20", "lap_tis": 0.983, "kid": 0.00887, "star": False},
        {"label": "a=0.25", "lap_tis": 0.999, "kid": 0.00911, "star": True},
        {"label": "a=0.30", "lap_tis": 1.017, "kid": 0.00937, "star": False},
        {"label": "a=0.55", "lap_tis": 1.143, "kid": 0.01063, "star": False},
        {"label": "G_adv", "lap_tis": 1.255, "kid": 0.01254, "star": False},
    ],
    "4x": [
        {"label": "G_struct", "lap_tis": 0.618, "kid": 0.01144, "star": False},
        {"label": "Tail", "lap_tis": 0.918, "kid": 0.01559, "star": True},
        {"label": "5-tier", "lap_tis": 0.936, "kid": 0.01588, "star": False},
        {"label": "Ramp", "lap_tis": 0.942, "kid": 0.01648, "star": False},
        {"label": "Balanced", "lap_tis": 0.939, "kid": 0.01808, "star": False},
        {"label": "Uniform", "lap_tis": 0.854, "kid": 0.02032, "star": False},
        {"label": "G_adv", "lap_tis": 1.029, "kid": 0.02677, "star": False},
    ],
}


def _configure_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": COL_BLACK,
            "axes.labelcolor": COL_BLACK,
            "xtick.color": COL_BLACK,
            "ytick.color": COL_BLACK,
            "axes.edgecolor": COL_BLACK,
            "figure.facecolor": COL_WHITE,
            "axes.facecolor": COL_WHITE,
        }
    )


def assert_figure_readability(
    fig: plt.Figure,
    *,
    expected_width_in: float,
    min_fontsize_pt: float = 9.5,
) -> Dict[str, Any]:
    """Programmatic readability audit verifying #000000 ink, font floor, and print width."""
    w_in, h_in = [float(v) for v in fig.get_size_inches()]
    if abs(w_in - float(expected_width_in)) > 0.05:
        raise AssertionError(f"Figure width {w_in:.3f} in != expected {expected_width_in:.3f} in")

    n_texts = 0
    min_seen = 999.0
    for txt in fig.findobj(match=matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        fs = float(txt.get_fontsize())
        min_seen = min(min_seen, fs)
        if fs < float(min_fontsize_pt):
            raise AssertionError(f"Text {txt.get_text()!r} has font size {fs:.1f} pt < {min_fontsize_pt} pt")
        rgba = mcolors.to_rgba(txt.get_color())
        if max(rgba[0], rgba[1], rgba[2]) > 0.05:
            raise AssertionError(f"Non-black text ink {rgba} on {txt.get_text()!r}")
        n_texts += 1

    return {
        "width_in": round(w_in, 3),
        "height_in": round(h_in, 3),
        "n_text_artists": n_texts,
        "min_fontsize_pt": round(min_seen if n_texts else 0.0, 2),
    }


def build_mechanism_figure(
    out_stem: Path,
    *,
    lang: str = "en",
    drift_data: Optional[Dict[str, Dict[str, List[float]]]] = None,
    pareto_data: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Build 3-panel mechanism figure: (a) Layer Mixing, (b) 13-Stage Drift, (c) Raw Pareto."""
    _configure_rcparams()
    is_vi = str(lang).strip().lower() == "vi"
    width_in = WIDTH_VI_IN if is_vi else WIDTH_EN_IN
    height_in = 5.90 if is_vi else 5.20

    drift = drift_data or TABLE2_13STAGE_DRIFT
    pareto = pareto_data or TABLE3_RAW_PARETO

    fig = plt.figure(figsize=(width_in, height_in), dpi=DPI_EXPORT, facecolor=COL_WHITE)
    gs = fig.add_gridspec(3, 1, height_ratios=[0.95, 1.15, 1.15], hspace=0.55)
    x_idx = np.arange(len(STAGE_13_ORDER))
    short_labels = ["enc", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "u1", "u2", "hd"]

    # (a) Stage-selective mixing coefficients (10x uniform vs 4x sparse synthesis tail)
    ax0 = fig.add_subplot(gs[0])
    a10 = [BLEND_PRESETS["10x_deployed"][s] for s in STAGE_13_ORDER]
    a4 = [BLEND_PRESETS["4x_deployed"][s] for s in STAGE_13_ORDER]
    w_bar = 0.38
    ax0.bar(x_idx - w_bar / 2, a10, width=w_bar, color=COL_HEM, edgecolor=COL_BLACK, linewidth=0.7, label="10×")
    ax0.bar(x_idx + w_bar / 2, a4, width=w_bar, color=COL_EOS, edgecolor=COL_BLACK, linewidth=0.7, label="4×")
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels(short_labels, fontsize=10.0)
    ax0.set_ylabel(r"$\alpha_b$", fontsize=10.5)
    ax0.set_ylim(0.0, 1.70)
    ax0.set_title("(a) Trộn theo tầng" if is_vi else "(a) Layer Mixing", fontsize=11.0, fontweight="bold", loc="left")
    ax0.legend(frameon=False, fontsize=10.0, ncol=2, loc="upper left")
    ax0.tick_params(axis="both", labelsize=10.0)

    # (b) 13-stage relative weight drift (%)
    ax1 = fig.add_subplot(gs[1])
    ax1.plot(x_idx, drift["10x"]["rel_drift_pct"], "-o", color=COL_HEM, linewidth=1.8, markersize=4.5, label="10×")
    ax1.plot(x_idx, drift["4x"]["rel_drift_pct"], "-s", color=COL_EOS, linewidth=1.8, markersize=4.5, label="4×")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(short_labels, fontsize=10.0)
    ax1.set_ylabel("Lệch (%)" if is_vi else "Drift (%)", fontsize=10.5)
    ax1.set_ylim(3.5, 10.2)
    ax1.set_title("(b) Độ lệch trọng số" if is_vi else "(b) Weight Drift", fontsize=11.0, fontweight="bold", loc="left")
    ax1.legend(frameon=False, fontsize=10.0, ncol=2, loc="upper left")
    ax1.tick_params(axis="both", labelsize=10.0)

    # (c) Sharpness vs. KID raw Pareto scatter
    ax2 = fig.add_subplot(gs[2])
    ax2.axvspan(0.85, 1.25, color=COL_BAND_BG, zorder=0)
    for mag_key, color, marker, lbl in (("10x", COL_HEM, "o", "10×"), ("4x", COL_EOS, "s", "4×")):
        pts = pareto[mag_key]
        xs = [p["lap_tis"] for p in pts]
        ys = [p["kid"] * 1000.0 for p in pts]
        ax2.plot(xs, ys, "-", color=color, linewidth=1.4, alpha=0.85)
        ax2.scatter(xs, ys, color=color, marker=marker, s=36, edgecolor=COL_BLACK, linewidth=0.6, label=lbl, zorder=3)
        for p in pts:
            if p.get("star"):
                ax2.scatter(
                    [p["lap_tis"]],
                    [p["kid"] * 1000.0],
                    color=color,
                    marker="*",
                    s=140,
                    edgecolor=COL_BLACK,
                    linewidth=0.8,
                    zorder=4,
                )
    ax2.set_xlabel("Độ nét mô" if is_vi else "Tissue Sharpness", fontsize=10.5)
    ax2.set_ylabel(r"KID ($\times 10^{-3}$)", fontsize=10.5)
    ax2.set_title("(c) Độ nét và KID" if is_vi else "(c) Sharpness vs. KID", fontsize=11.0, fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=10.0, ncol=2, loc="upper left")
    ax2.tick_params(axis="both", labelsize=10.0)

    fig.subplots_adjust(left=0.14, right=0.97, top=0.94, bottom=0.09)
    qa = assert_figure_readability(fig, expected_width_in=width_in, min_fontsize_pt=9.5)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(str(png_path), dpi=DPI_EXPORT, facecolor=COL_WHITE)
    fig.savefig(str(pdf_path), facecolor=COL_WHITE)
    plt.close(fig)
    qa["png_path"] = str(png_path)
    qa["pdf_path"] = str(pdf_path)
    return qa


def build_multiscale_comparison_plate(
    panels: Sequence[Tuple[str, np.ndarray]],
    out_path: Path,
    *,
    width_in: float = WIDTH_EN_IN,
) -> Dict[str, Any]:
    """Compose a horizontal row of native 1:1 histology panels with >=10.5 pt #000000 headers."""
    if not panels:
        raise ValueError("panels must be non-empty")
    _configure_rcparams()
    n = len(panels)
    h_in = max(1.6, width_in / float(n) * 1.18)
    fig, axes = plt.subplots(1, n, figsize=(width_in, h_in), dpi=DPI_EXPORT, facecolor=COL_WHITE)
    if n == 1:
        axes = [axes]
    for ax, (title, rgb_u8) in zip(axes, panels):
        ax.imshow(np.asarray(rgb_u8, dtype=np.uint8))
        ax.set_title(str(title), fontsize=10.5, fontweight="bold", pad=4.0, color=COL_BLACK)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(COL_BLACK)
            sp.set_linewidth(0.7)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.08)
    qa = assert_figure_readability(fig, expected_width_in=width_in, min_fontsize_pt=10.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=DPI_EXPORT, facecolor=COL_WHITE)
    plt.close(fig)
    qa["out_path"] = str(out_path)
    return qa


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build 600 DPI pure-black paper figures.")
    ap.add_argument("--out-dir", required=True, help="Output directory for PNG/PDF figures")
    ap.add_argument("--lang", default="en", choices=("en", "vi"), help="Figure language")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    qa = build_mechanism_figure(out_dir / f"fig2_mechanism_{args.lang}", lang=args.lang)
    print(f"Built {qa['png_path']} & {qa['pdf_path']} | QA={qa}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

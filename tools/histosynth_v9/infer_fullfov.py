"""Full-FOV tiled inference, KPI computation, and 5-column validation panels for CTU-HistoSynth v9.0."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .data_pipeline import (
        extract_coarse_structural_envelope,
        normalize_gt_and_extract_chromatic_mask,
        sample_tissue_dense_crop,
    )
    from .losses import deconvolve_he_concentrations
else:
    _STUDIO_ROOT = Path(__file__).resolve().parents[2]
    if str(_STUDIO_ROOT) not in sys.path:
        sys.path.insert(0, str(_STUDIO_ROOT))
    from tools.histosynth_v9.data_pipeline import (
        extract_coarse_structural_envelope,
        normalize_gt_and_extract_chromatic_mask,
        sample_tissue_dense_crop,
    )
    from tools.histosynth_v9.losses import deconvolve_he_concentrations

__all__ = [
    "build_validation_rows_for_slide",
    "compute_histosynth_kpis",
    "infer_fullfov_tiled",
    "render_histosynth_validation_panel",
]

_LAPLACIAN_KERNEL = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=torch.float32,
).view(1, 1, 3, 3)

_PANEL_COLUMN_TITLES = (
    "1. THO Input",
    "2. Coarse Structural Envelope",
    "3. Predicted Dye Map (C_H Violet / C_E Pink)",
    "4. HistoSynth v9 Generated H&E",
    "5. Real GT H&E (Tissue-Rich Reference)",
)


def _compute_tile_starts(length: int, tile_len: int, overlap: int) -> List[int]:
    """Generate sorted tile start indices covering [0, length) with >= overlap."""
    if length <= tile_len:
        return [0]
    stride = max(1, tile_len - overlap)
    starts = list(range(0, length - tile_len + 1, stride))
    if starts[-1] + tile_len < length:
        starts.append(length - tile_len)
    return starts


def _make_1d_blend_weights(
    win_len: int,
    overlap: int,
    has_prev: bool,
    has_next: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a 1D raised-cosine taper that forms a partition of unity on overlaps."""
    w = torch.ones(win_len, device=device, dtype=dtype)
    if overlap <= 0:
        return w
    ramp_len = min(overlap, win_len // 2)
    if ramp_len <= 0:
        return w
    t = torch.linspace(0.0, math.pi, ramp_len + 2, device=device, dtype=dtype)[1:-1]
    ramp_in = 0.5 * (1.0 - torch.cos(t))
    if has_prev:
        w[:ramp_len] = ramp_in
    if has_next:
        w[-ramp_len:] = torch.flip(ramp_in, dims=[0])
    return w.clamp(min=1e-4)


@torch.no_grad()
def infer_fullfov_tiled(
    netG: nn.Module,
    x_m11: torch.Tensor,
    tile_size: int = 1024,
    overlap: int = 128,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    struct_3ch: Optional[torch.Tensor] = None,
    m_glass: Optional[torch.Tensor] = None,
    m_tissue: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run deterministic Full-FOV inference using 2D cosine-windowed overlapping tiles.

    Uses a single forward pass when ``max(H, W) <= tile_size`` and overlapping
    raised-cosine tiles (``tile_size x tile_size`` with ``overlap``) otherwise,
    keeping GPU VRAM bounded and eliminating tile seam artifacts.

    Args:
        netG: Trained ``HistoSynthGenerator`` instance.
        x_m11: Input THÔ image tensor in ``[-1, 1]`` of shape ``(B, 3, H, W)`` or ``(3, H, W)``.
        tile_size: Maximum tile side length in native pixels.
        overlap: Overlap width in pixels between adjacent tiles.
        use_amp: Whether to enable automatic mixed precision during generator forward.
        amp_dtype: Autocast dtype (``torch.bfloat16`` or ``torch.float16``).

    Returns:
        Tuple ``(rec_full_m11, conc_full_2ch)`` matching input batch dimension.
    """
    was_3d = x_m11.ndim == 3
    if was_3d:
        x_in = x_m11.unsqueeze(0)
    elif x_m11.ndim == 4:
        x_in = x_m11
    else:
        raise ValueError(f"Expected 3D or 4D x_m11 tensor, got {tuple(x_m11.shape)}")

    if tile_size < 32:
        raise ValueError(f"tile_size must be >= 32, got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile_size, got {overlap}")

    was_training = netG.training
    netG.eval()
    try:
        try:
            net_device = next(netG.parameters()).device
        except StopIteration:
            net_device = x_in.device

        b, _, h, w = x_in.shape
        out_device = x_in.device
        amp_enabled = bool(use_amp and (net_device.type == "cuda" or amp_dtype == torch.bfloat16))

        if max(h, w) <= tile_size:
            x_dev = x_in.to(device=net_device, dtype=torch.float32)
            with torch.amp.autocast(device_type=net_device.type, dtype=amp_dtype, enabled=amp_enabled):
                rec_dev = netG(x_dev, deterministic=True)
            conc_dev = getattr(netG, "last_stain_conc", None)
            if conc_dev is None:
                d_h, d_e = deconvolve_he_concentrations(((rec_dev.float() + 1.0) * 0.5).clamp(0.0, 1.0))
                conc_dev = torch.cat([d_h, d_e], dim=1)
            rec_full = rec_dev.float().to(out_device)
            conc_full = conc_dev.float().to(out_device)
            if was_3d:
                return rec_full.squeeze(0), conc_full.squeeze(0)
            return rec_full, conc_full

        # Compute full-frame structural envelope & masks on net_device (GPU if available)
        # so 31x31 LCN/glass statistics execute in sub-millisecond time and stay 100% consistent.
        if struct_3ch is not None and m_glass is not None and m_tissue is not None:
            struct_full = struct_3ch if struct_3ch.ndim == 4 else struct_3ch.unsqueeze(0)
            m_glass_full = m_glass if m_glass.ndim == 4 else m_glass.unsqueeze(0)
            m_tissue_full = m_tissue if m_tissue.ndim == 4 else m_tissue.unsqueeze(0)
        else:
            struct_full, m_glass_full, m_tissue_full = extract_coarse_structural_envelope(
                x_in.to(device=net_device, dtype=torch.float32)
            )

        tile_h = min(tile_size, h)
        tile_w = min(tile_size, w)
        y_starts = _compute_tile_starts(h, tile_h, overlap)
        x_starts = _compute_tile_starts(w, tile_w, overlap)

        rec_accum = torch.zeros((b, 3, h, w), device=out_device, dtype=torch.float32)
        conc_accum = torch.zeros((b, 2, h, w), device=out_device, dtype=torch.float32)
        weight_accum = torch.zeros((1, 1, h, w), device=out_device, dtype=torch.float32)

        for yi, y0 in enumerate(y_starts):
            y1 = y0 + tile_h
            wy = _make_1d_blend_weights(
                tile_h,
                overlap,
                has_prev=(yi > 0),
                has_next=(yi + 1 < len(y_starts)),
                device=out_device,
                dtype=torch.float32,
            )
            for xi, x0 in enumerate(x_starts):
                x1 = x0 + tile_w
                wx = _make_1d_blend_weights(
                    tile_w,
                    overlap,
                    has_prev=(xi > 0),
                    has_next=(xi + 1 < len(x_starts)),
                    device=out_device,
                    dtype=torch.float32,
                )
                w2d = (wy[:, None] * wx[None, :]).view(1, 1, tile_h, tile_w)

                x_tile = x_in[:, :, y0:y1, x0:x1].to(device=net_device, dtype=torch.float32)
                s_tile = struct_full[:, :, y0:y1, x0:x1].to(device=net_device, dtype=torch.float32)
                mg_tile = m_glass_full[:, :, y0:y1, x0:x1].to(device=net_device, dtype=torch.float32)
                mt_tile = m_tissue_full[:, :, y0:y1, x0:x1].to(device=net_device, dtype=torch.float32)

                with torch.amp.autocast(device_type=net_device.type, dtype=amp_dtype, enabled=amp_enabled):
                    rec_tile = netG(
                        x_tile,
                        struct_3ch=s_tile,
                        m_glass=mg_tile,
                        m_tissue=mt_tile,
                        deterministic=True,
                    )
                conc_tile = getattr(netG, "last_stain_conc", None)
                if conc_tile is None:
                    d_h, d_e = deconvolve_he_concentrations(
                        ((rec_tile.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                    )
                    conc_tile = torch.cat([d_h, d_e], dim=1)

                rec_cpu = rec_tile.float().to(out_device)
                conc_cpu = conc_tile.float().to(out_device)
                rec_accum[:, :, y0:y1, x0:x1] += rec_cpu * w2d
                conc_accum[:, :, y0:y1, x0:x1] += conc_cpu * w2d
                weight_accum[:, :, y0:y1, x0:x1] += w2d

        denom = weight_accum.clamp(min=1e-6)
        rec_full = (rec_accum / denom).clamp(-1.0, 1.0)
        conc_full = (conc_accum / denom).clamp(min=0.0)
        netG.last_stain_conc = conc_full.to(device=net_device)

        if was_3d:
            return rec_full.squeeze(0), conc_full.squeeze(0)
        return rec_full, conc_full
    finally:
        if was_training:
            netG.train()


def _ensure_4d_tensor(t: torch.Tensor, expected_c: int) -> torch.Tensor:
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4 or t.shape[1] != expected_c:
        raise ValueError(f"Expected shape (B, {expected_c}, H, W), got {tuple(t.shape)}")
    return t


def _rgb_luminance(rgb_01: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]


@torch.no_grad()
def compute_histosynth_kpis(
    rec_01: torch.Tensor,
    x_01: torch.Tensor,
    m_tissue: torch.Tensor,
) -> Dict[str, float]:
    """Compute native-resolution HistoSynth v9 evaluation KPIs.

    Metrics:
        - ``lap_var``: Variance of 3x3 Laplacian * 1000 inside tissue.
        - ``edge_corr_with_input``: Pearson correlation of 3x3 Laplacian between
          ``rec_01`` and ``x_01`` inside tissue (verifying decoupling < 0.25).
        - ``lumen_white_pct``: Percentage of open white crypt/goblet lumens
          inside morphologically closed tissue mask.
        - ``he_biphasic_sep``: Difference between 85th percentile ``D_H - D_E``
          in nuclei and 15th percentile ``D_H - D_E`` in pink stroma.
        - ``glass_cleanliness``: Mean RGB brightness on ``1 - m_tissue`` glass pixels.
    """
    rec = _ensure_4d_tensor(rec_01, 3).float().clamp(0.0, 1.0)
    xin = _ensure_4d_tensor(x_01, 3).float().clamp(0.0, 1.0)
    mt = _ensure_4d_tensor(m_tissue, 1).float().to(device=rec.device).clamp(0.0, 1.0)
    xin = xin.to(device=rec.device)

    lum_rec = _rgb_luminance(rec)
    lum_x = _rgb_luminance(xin)

    lap_k = _LAPLACIAN_KERNEL.to(device=rec.device, dtype=rec.dtype)
    lap_rec = F.conv2d(F.pad(lum_rec, (1, 1, 1, 1), mode="reflect"), lap_k)
    lap_x = F.conv2d(F.pad(lum_x, (1, 1, 1, 1), mode="reflect"), lap_k)

    # Exclude 1-pixel reflection border and keep interior tissue
    tissue_bool = mt > 0.35
    if rec.shape[-2] > 4 and rec.shape[-1] > 4:
        interior = torch.zeros_like(tissue_bool)
        interior[:, :, 1:-1, 1:-1] = True
        eval_mask = tissue_bool & interior
    else:
        eval_mask = tissue_bool
    if int(eval_mask.sum().item()) < 16:
        eval_mask = torch.ones_like(tissue_bool)

    lr_vals = lap_rec[eval_mask]
    lx_vals = lap_x[eval_mask]
    lap_var = float(lr_vals.var(unbiased=False).item()) * 1000.0

    lr_c = lr_vals - lr_vals.mean()
    lx_c = lx_vals - lx_vals.mean()
    denom = float(torch.sqrt((lr_c * lr_c).sum() * (lx_c * lx_c).sum()).item())
    if denom > 1e-10:
        edge_corr = float((lr_c * lx_c).sum().item()) / denom
        edge_corr = max(-1.0, min(1.0, edge_corr))
    else:
        edge_corr = 0.0

    # Morphological closing captures internal white goblet vacuoles & crypt lumens
    mt_dil = F.max_pool2d(mt, kernel_size=9, stride=1, padding=4)
    mt_closed = -F.max_pool2d(-mt_dil, kernel_size=9, stride=1, padding=4)
    mt_eff = torch.maximum(mt, mt_closed) > 0.35
    if int(mt_eff.sum().item()) < 16:
        mt_eff = torch.ones_like(mt_eff)

    chroma_rec = rec.max(dim=1, keepdim=True).values - rec.min(dim=1, keepdim=True).values
    is_lumen = (lum_rec > 0.82) & (chroma_rec < 0.14)
    lumen_white_pct = float(is_lumen[mt_eff].float().mean().item()) * 100.0

    d_h, d_e = deconvolve_he_concentrations(rec)
    dh_minus_de = d_h - d_e
    tissue_diff = dh_minus_de[tissue_bool]
    if tissue_diff.numel() < 16:
        tissue_diff = dh_minus_de.reshape(-1)

    nuc_mask = tissue_bool & (d_h > 0.25) & (d_h > d_e)
    stroma_mask = tissue_bool & (d_e > 0.20) & (d_e >= d_h)

    nuc_vals = dh_minus_de[nuc_mask] if int(nuc_mask.sum().item()) >= 8 else tissue_diff
    str_vals = dh_minus_de[stroma_mask] if int(stroma_mask.sum().item()) >= 8 else tissue_diff

    # Subsample before quantile for speed & PyTorch quantile element limit on 8MP Full-FOV
    if nuc_vals.numel() > 100_000:
        nuc_vals = nuc_vals[:: max(1, nuc_vals.numel() // 100_000)]
    if str_vals.numel() > 100_000:
        str_vals = str_vals[:: max(1, str_vals.numel() // 100_000)]

    q85_nuc = float(torch.quantile(nuc_vals.float(), 0.85).item())
    q15_str = float(torch.quantile(str_vals.float(), 0.15).item())
    he_biphasic_sep = q85_nuc - q15_str

    glass_bool = (1.0 - mt) > 0.5
    if int(glass_bool.sum().item()) > 0:
        glass_rgb = rec.masked_select(glass_bool.expand_as(rec))
        glass_cleanliness = float(glass_rgb.mean().item())
    else:
        glass_cleanliness = 0.965

    return {
        "lap_var": round(lap_var, 4),
        "edge_corr_with_input": round(edge_corr, 4),
        "lumen_white_pct": round(lumen_white_pct, 4),
        "he_biphasic_sep": round(he_biphasic_sep, 4),
        "glass_cleanliness": round(glass_cleanliness, 4),
    }


def _to_01_chw(tensor: torch.Tensor) -> torch.Tensor:
    """Convert (C, H, W) or (1, C, H, W) tensor in [-1, 1] or [0, 1] to float32 [0, 1] (C, H, W)."""
    t = tensor.detach().cpu().float()
    if t.ndim == 4:
        t = t[0]
    if t.ndim != 3:
        raise ValueError(f"Expected 3D or 4D image tensor, got {tuple(tensor.shape)}")
    if float(t.min().item()) < -0.05:
        t = (t + 1.0) * 0.5
    return t.clamp(0.0, 1.0)


def _render_dye_map_rgb(conc: torch.Tensor) -> torch.Tensor:
    """Visualize 2-channel [C_H, C_E] concentrations as Violet (H) / Pink (E) RGB on white."""
    c = conc.detach().cpu().float()
    if c.ndim == 4:
        c = c[0]
    if c.ndim == 3 and c.shape[0] >= 2:
        c_h = c[0].clamp(min=0.0)
        c_e = c[1].clamp(min=0.0)
    elif c.ndim == 3 and c.shape[0] == 3:
        return _to_01_chw(c)
    else:
        raise ValueError(f"Expected (2, H, W) stain concentration tensor, got {tuple(conc.shape)}")

    # Soft Beer-Lambert-inspired false color: C_H -> deep violet, C_E -> rose pink
    bg = 0.97
    h_strength = (1.0 - torch.exp(-1.15 * c_h)).clamp(0.0, 1.0)
    e_strength = (1.0 - torch.exp(-1.15 * c_e)).clamp(0.0, 1.0)

    r = (bg - h_strength * (bg - 0.34) - e_strength * (bg - 0.95)).clamp(0.0, 1.0)
    g = (bg - h_strength * (bg - 0.08) - e_strength * (bg - 0.30)).clamp(0.0, 1.0)
    b = (bg - h_strength * (bg - 0.68) - e_strength * (bg - 0.62)).clamp(0.0, 1.0)
    return torch.stack([r, g, b], dim=0)


def _tensor_to_pil_tile(
    rgb_01_chw: torch.Tensor,
    target_w: int,
    target_h: int,
    preserve_aspect: bool = True,
) -> Image.Image:
    """Convert (3, H, W) tensor in [0, 1] to a clean RGB PIL tile."""
    arr = (rgb_01_chw.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    if pil.size == (target_w, target_h):
        return pil
    if not preserve_aspect:
        return pil.resize((target_w, target_h), Image.Resampling.BILINEAR)

    src_w, src_h = pil.size
    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (246, 246, 246))
    off_x = (target_w - new_w) // 2
    off_y = (target_h - new_h) // 2
    canvas.paste(resized, (off_x, off_y))
    return canvas


def build_validation_rows_for_slide(
    tho_full_m11: torch.Tensor,
    struct_full_m11: torch.Tensor,
    conc_full_2ch: torch.Tensor,
    rec_full_m11: torch.Tensor,
    gt_full_m11: torch.Tensor,
    slide_label: str = "Slide 0",
    crop_size: int = 384,
) -> List[Dict[str, object]]:
    """Build both Full-FOV Overview and 1:1 Native 384x384 Crop rows for one slide."""
    tho = tho_full_m11.detach().cpu()
    struct = struct_full_m11.detach().cpu()
    conc = conc_full_2ch.detach().cpu()
    rec = rec_full_m11.detach().cpu()
    gt = gt_full_m11.detach().cpu()

    if tho.ndim == 4:
        tho = tho[0]
    if struct.ndim == 4:
        struct = struct[0]
    if conc.ndim == 4:
        conc = conc[0]
    if rec.ndim == 4:
        rec = rec[0]
    if gt.ndim == 4:
        gt = gt[0]

    # Normalize GT for crisp reference visualization
    gt_01 = ((gt + 1.0) * 0.5).clamp(0.0, 1.0)
    gt_wb_01, _, _ = normalize_gt_and_extract_chromatic_mask(gt_01.unsqueeze(0))
    gt_wb_m11 = gt_wb_01.squeeze(0) * 2.0 - 1.0

    overview_row: Dict[str, object] = {
        "title": f"{slide_label} | Full-FOV Overview ({tho.shape[-1]}x{tho.shape[-2]})",
        "tho": tho,
        "struct": struct,
        "conc": conc,
        "rec": rec,
        "gt": gt_wb_m11,
        "is_crop": False,
    }

    # Find highest-tissue 1:1 native 384x384 window on THO and GT independently.
    # Reuse channel 2 of struct_full_m11 (which already encodes m_tissue * 2 - 1)
    # and evaluate window sums via fast separable 1D box pooling.
    _, h, w = tho.shape
    ch = min(crop_size, h)
    cw = min(crop_size, w)

    mt_full = ((struct[2:3].unsqueeze(0) + 1.0) * 0.5).clamp(0.0, 1.0)
    if h > ch or w > cw:
        stride = max(16, min(ch, cw) // 4)
        dens_h = F.avg_pool2d(mt_full, kernel_size=(1, cw), stride=(1, stride))
        dens = F.avg_pool2d(dens_h, kernel_size=(ch, 1), stride=(stride, 1)).squeeze(0).squeeze(0)
        best_flat = int(torch.argmax(dens).item())
        gy, gx = divmod(best_flat, dens.shape[1])
        y0 = min(h - ch, gy * stride)
        x0 = min(w - cw, gx * stride)
    else:
        y0, x0 = 0, 0

    gt_crop_m11, _ = sample_tissue_dense_crop(
        gt_wb_m11, crop_size=min(crop_size, gt_wb_m11.shape[-2], gt_wb_m11.shape[-1]), is_gt=True, num_candidates=16
    )

    crop_row: Dict[str, object] = {
        "title": f"{slide_label} | 1:1 Native {cw}x{ch} Tissue-Rich Cellular Crop",
        "tho": tho[:, y0 : y0 + ch, x0 : x0 + cw],
        "struct": struct[:, y0 : y0 + ch, x0 : x0 + cw],
        "conc": conc[:, y0 : y0 + ch, x0 : x0 + cw],
        "rec": rec[:, y0 : y0 + ch, x0 : x0 + cw],
        "gt": gt_crop_m11,
        "is_crop": True,
    }
    return [overview_row, crop_row]


def render_histosynth_validation_panel(
    save_path: Path,
    rows_data: List[Dict[str, object]],
    metrics_summary: Optional[Dict[str, float]] = None,
) -> Path:
    """Render a 5-column visual inspection sheet and save it to ``save_path``.

    Columns:
        1. ``THO Input``
        2. ``Coarse Structural Envelope``
        3. ``Predicted Dye Map (C_H Violet / C_E Pink)``
        4. ``HistoSynth v9 Generated H&E``
        5. ``Real GT H&E (Tissue-Rich Reference)``
    """
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows_data:
        raise ValueError("rows_data must contain at least one validation row.")

    tile_size = 384
    gap = 12
    margin = 16
    row_label_h = 26
    col_header_h = 34
    summary_h = 44 if metrics_summary else 0

    n_cols = 5
    n_rows = len(rows_data)
    canvas_w = margin * 2 + n_cols * tile_size + (n_cols - 1) * gap
    canvas_h = (
        margin * 2
        + summary_h
        + col_header_h
        + n_rows * (row_label_h + tile_size + gap)
    )

    sheet = Image.new("RGB", (canvas_w, canvas_h), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    y_cursor = margin
    if metrics_summary:
        parts = [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics_summary.items()]
        banner_text = "CTU-HistoSynth v9.0 Validation KPIs | " + " | ".join(parts)
        draw.rectangle(
            [margin, y_cursor, canvas_w - margin, y_cursor + summary_h - 8],
            fill=(30, 34, 48),
        )
        draw.text((margin + 10, y_cursor + 11), banner_text, fill=(240, 244, 255), font=font)
        y_cursor += summary_h

    for col_idx, title in enumerate(_PANEL_COLUMN_TITLES):
        x0 = margin + col_idx * (tile_size + gap)
        draw.rectangle([x0, y_cursor, x0 + tile_size, y_cursor + col_header_h - 4], fill=(228, 232, 240))
        draw.text((x0 + 8, y_cursor + 8), title, fill=(20, 24, 36), font=font)
    y_cursor += col_header_h

    for row_idx, row in enumerate(rows_data):
        row_title = str(row.get("title") or row.get("label") or f"Validation Row {row_idx}")
        draw.text((margin, y_cursor + 4), row_title, fill=(35, 38, 50), font=font)
        y_cursor += row_label_h

        tho_t = row.get("tho", row.get("input"))
        struct_t = row.get("struct")
        conc_t = row.get("conc", row.get("stain_conc"))
        rec_t = row.get("rec")
        gt_t = row.get("gt")

        if tho_t is None or rec_t is None or gt_t is None:
            raise KeyError("Each row in rows_data must contain 'tho'/'input', 'rec', and 'gt' tensors.")

        tho_01 = _to_01_chw(tho_t)  # type: ignore[arg-type]
        rec_01 = _to_01_chw(rec_t)  # type: ignore[arg-type]
        gt_01 = _to_01_chw(gt_t)  # type: ignore[arg-type]

        if struct_t is None:
            struct_m11, _, _ = extract_coarse_structural_envelope((tho_01 * 2.0 - 1.0).unsqueeze(0))
            struct_01 = _to_01_chw(struct_m11.squeeze(0))
        else:
            struct_01 = _to_01_chw(struct_t)  # type: ignore[arg-type]

        if conc_t is None:
            d_h, d_e = deconvolve_he_concentrations(rec_01.unsqueeze(0))
            conc_rgb_01 = _render_dye_map_rgb(torch.cat([d_h, d_e], dim=1).squeeze(0))
        else:
            conc_rgb_01 = _render_dye_map_rgb(conc_t)  # type: ignore[arg-type]

        is_crop = bool(row.get("is_crop", False))
        col_tensors: Sequence[torch.Tensor] = (tho_01, struct_01, conc_rgb_01, rec_01, gt_01)
        for col_idx, col_t in enumerate(col_tensors):
            x0 = margin + col_idx * (tile_size + gap)
            pil_tile = _tensor_to_pil_tile(
                col_t,
                target_w=tile_size,
                target_h=tile_size,
                preserve_aspect=not is_crop or (col_t.shape[-1] != tile_size or col_t.shape[-2] != tile_size),
            )
            sheet.paste(pil_tile, (x0, y_cursor))
            draw.rectangle([x0, y_cursor, x0 + tile_size - 1, y_cursor + tile_size - 1], outline=(190, 196, 210))

        y_cursor += tile_size + gap

    sheet.save(out_path, format="PNG")
    return out_path

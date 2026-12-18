"""Streaming 51.84 MP tiled inference & 3-arm comparison panel for 4X THÔ -> 10X H&E SR.

Maps full-FOV 4X THÔ (``3840x2160`` -> ``9600x5400 = 51.84 MP``) with:
- Disk-backed ``np.memmap`` accumulators (``acc.dat``, ``wsum.dat``) whenever output
  exceeds ``max_ram_pixels`` (default ``25_000_000``, enforcing AGENTS.md Invariant #3).
- 2D Raised-Cosine Partition-of-Unity blending in output coordinates (``tile_in=512``,
  ``overlap_in=64`` -> ``tile_out=1280``, ``overlap_out=160``; ``0`` tile seams, ``< 2.5 GB`` VRAM).
- Integrated ``apply_isolated_micro_dust_lock`` (default ``max_dust_area=400`` on 4X input).
- Automated 3-arm comparison board:
  ``Bicubic 2.5x of 4X Champion`` vs ``SR 4X->10X Stainer`` vs ``10X Champion on True 10X FOV``
  annotated with 1:1 native sensor Laplacian variance (AGENTS.md Invariant #2).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from tools.vs_bench.data import VALID_IMAGE_EXTS, load_native_rgb_01

from .infer import (
    _collect_inputs,
    _pad_to_multiple,
    _resolve_device,
    apply_isolated_micro_dust_lock,
    apply_saturated_glare_chromatic_guard,
    apply_saturated_glare_chromatic_guard_streaming,
    compute_tile_starts,
    infer_tiled,
    load_generator,
    make_1d_blend_weights,
)
from .patch_bank import crop_laplacian_var, normalize_pixel_pitch
from .sr_eval_metrics import evaluate_isotopic_triplet
from .sr_net import (
    DEFAULT_SR_SCALE,
    SUPPORTED_SR_ARCHS,
    ConvNeXtLIIFSR25xGenerator,
    RRDBSR25xGenerator,
    ResnetSR25xGenerator,
    build_sr_generator,
)
from .sr_pair_builder import extract_isotopic_sr_crops, register_4x_10x_tho_3x3

DEFAULT_SR_MAX_RAM_PIXELS = 25_000_000


def load_sr_generator(
    ckpt_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    sr_arch: Optional[str] = None,
) -> Union[ResnetSR25xGenerator, RRDBSR25xGenerator, ConvNeXtLIIFSR25xGenerator]:
    """Load an EMA (or raw) SR generator checkpoint in ``eval()`` mode (auto-detects ``sr_arch``)."""
    dev = _resolve_device(device)
    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    if isinstance(payload, dict) and ("G_ema" in payload or "G" in payload):
        sd = payload.get("G_ema") or payload["G"]
        args = payload.get("args") or {}
    elif isinstance(payload, dict):
        sd = payload
        args = {}
    else:
        raise ValueError(f"Unrecognized SR checkpoint format at {ckpt_path}")

    # Resolve sr_arch from explicit override -> checkpoint args -> state_dict key signature
    arch = str(sr_arch or args.get("sr_arch") or "").strip().lower()
    if not arch:
        if any(k.startswith("rrdb_body.") for k in sd):
            arch = "rrdb_25x"
        elif any(k.startswith("cnx_body.") for k in sd):
            arch = "convnext_liif_25x"
        else:
            arch = "resnet_ps"

    scale = float(args.get("scale", DEFAULT_SR_SCALE))
    inferred_base = any(k.startswith("base_head.") for k in sd)
    use_base_head = bool(args["use_base_head"]) if "use_base_head" in args else inferred_base

    if arch == "rrdb_25x":
        w_first = sd.get("conv_first.proj.weight", sd.get("conv_first.weight"))
        ngf = int(args.get("ngf", w_first.shape[0] if w_first is not None else 64))
        inferred_blocks = len({int(k.split(".")[1]) for k in sd if k.startswith("rrdb_body.")})
        n_blocks = int(args.get("n_blocks", inferred_blocks if inferred_blocks > 0 else 8))
        growth_ch = int(sd["rrdb_body.0.rdb1.conv1.weight"].shape[0]) if "rrdb_body.0.rdb1.conv1.weight" in sd else None
        gen = build_sr_generator(
            "rrdb_25x",
            ngf=ngf,
            n_blocks=n_blocks,
            scale=scale,
            use_base_head=use_base_head,
            growth_ch=growth_ch,
        ).to(dev)
    elif arch == "convnext_liif_25x":
        w_stem = sd.get("stem.proj.weight", sd.get("stem.weight"))
        ngf = int(args.get("ngf", w_stem.shape[0] if w_stem is not None else 64))
        n_fine = len({int(k.split(".")[1]) for k in sd if k.startswith("cnx_body.")})
        n_macro = len({int(k.split(".")[1]) for k in sd if k.startswith("macro_body.")})
        inferred_blocks = n_fine + n_macro
        n_blocks = int(args.get("n_blocks", inferred_blocks if inferred_blocks > 0 else 8))
        gen = build_sr_generator(
            "convnext_liif_25x",
            ngf=ngf,
            n_blocks=n_blocks,
            scale=scale,
            use_base_head=use_base_head,
        ).to(dev)
    else:
        ngf = int(args.get("ngf", sd["trunk.1.weight"].shape[0]))
        inferred_blocks = sum(1 for k in sd if k.startswith("trunk.") and k.endswith(".body.1.weight"))
        n_blocks = int(args.get("n_blocks", inferred_blocks if inferred_blocks > 0 else 9))
        inferred_aa = any(k.startswith("trunk.") and k.endswith(".filt") for k in sd)
        antialias = bool(args["antialias"]) if "antialias" in args else inferred_aa
        gen = build_sr_generator(
            "resnet_ps",
            ngf=ngf,
            n_blocks=n_blocks,
            antialias=antialias,
            scale=scale,
            use_base_head=use_base_head,
        ).to(dev)

    # If checkpoint carries an embedded frozen_4x_base prior, attach matching ResnetGenerator first
    frozen_prefix = "frozen_4x_base."
    if hasattr(gen, "attach_frozen_4x_base") and any(k.startswith(frozen_prefix) for k in sd):
        sub_sd = {k[len(frozen_prefix) :]: v for k, v in sd.items() if k.startswith(frozen_prefix)}
        from .sr_net import _build_resnet_from_sd

        gen.attach_frozen_4x_base(_build_resnet_from_sd(sub_sd).to(dev))

    gen.load_state_dict(sd, strict=True)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


@torch.no_grad()
def sr_infer_tiled(
    model: nn.Module,
    rgb: np.ndarray,
    tile_in: int = 512,
    overlap_in: int = 64,
    scale: Optional[float] = None,
    device: Optional[Union[str, torch.device]] = None,
    blend: str = "cosine",
    amp: bool = True,
    max_ram_pixels: int = DEFAULT_SR_MAX_RAM_PIXELS,
    dust_lock: int = 400,
    min_glass_surround: float = 0.85,
    feather_px: int = 2,
    out_memmap_path: Optional[Union[str, Path]] = None,
    glare_guard: bool = True,
    glare_halo_radius_px: int = 48,
) -> np.ndarray:
    """Run streaming 2.5x SR tiled inference on an RGB ``(H, W, 3)`` array.

    Automatically allocates disk-backed ``np.memmap`` accumulators whenever
    ``h_out * w_out > max_ram_pixels`` (e.g. ``9600x5400 = 51.84 MP``).
    Accepts ``uint8`` in ``[0, 255]`` or float in ``[0, 1]`` and returns an array of
    shape ``(round(scale*H), round(scale*W), 3)`` with matching dtype.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array (H, W, 3), got shape {rgb.shape}")
    eff_scale = float(scale if scale is not None else getattr(model, "scale", DEFAULT_SR_SCALE))
    if eff_scale <= 0:
        raise ValueError(f"scale must be > 0, got {eff_scale}")
    if tile_in < 8:
        raise ValueError(f"tile_in must be >= 8, got {tile_in}")
    if overlap_in < 0 or overlap_in >= tile_in:
        raise ValueError(f"overlap_in must satisfy 0 <= overlap_in < tile_in, got {overlap_in} vs {tile_in}")

    is_u8 = rgb.dtype == np.uint8
    h_in, w_in = int(rgb.shape[0]), int(rgb.shape[1])
    h_out = int(round(float(h_in) * eff_scale))
    w_out = int(round(float(w_in) * eff_scale))

    # Enforce even/mult-4 tile grid parity so y0 * 2.5 is always exact integer (zero -0.5px seam).
    pad_b = (-h_in) % 4 if abs(eff_scale - 2.5) < 1e-3 else 0
    pad_r = (-w_in) % 4 if abs(eff_scale - 2.5) < 1e-3 else 0
    h_work, w_work = h_in + pad_b, w_in + pad_r
    if pad_b > 0 or pad_r > 0:
        rgb_work = np.pad(rgb, ((0, pad_b), (0, pad_r), (0, 0)), mode="reflect")
    else:
        rgb_work = rgb

    th = min(int(tile_in), h_work)
    tw = min(int(tile_in), w_work)
    if abs(eff_scale - 2.5) < 1e-3:
        th = max(4, (th // 4) * 4) if h_work >= 4 else h_work
        tw = max(4, (tw // 4) * 4) if w_work >= 4 else w_work
    ov_y = min(int(overlap_in), th - 1) if th > 1 else 0
    ov_x = min(int(overlap_in), tw - 1) if tw > 1 else 0
    if abs(eff_scale - 2.5) < 1e-3:
        ov_y = (ov_y // 4) * 4 if th > 4 else ov_y
        ov_x = (ov_x // 4) * 4 if tw > 4 else ov_x

    if device is None:
        p = next(model.parameters(), None)
        dev = p.device if p is not None else _resolve_device("auto")
    else:
        dev = _resolve_device(device)

    was_training = model.training
    model.eval()
    use_amp = dev.type == "cuda" and bool(amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    y_starts = compute_tile_starts(h_work, th, ov_y)
    x_starts = compute_tile_starts(w_work, tw, ov_x)
    h_work_out = int(round(float(h_work) * eff_scale))
    w_work_out = int(round(float(w_work) * eff_scale))

    y_out_spans: List[Tuple[int, int]] = [
        (int(round(y0 * eff_scale)), min(h_work_out, int(round((y0 + th) * eff_scale)))) for y0 in y_starts
    ]
    x_out_spans: List[Tuple[int, int]] = [
        (int(round(x0 * eff_scale)), min(w_work_out, int(round((x0 + tw) * eff_scale)))) for x0 in x_starts
    ]

    use_memmap = (h_work_out * w_work_out) > int(max_ram_pixels)
    tmpdir_ctx = tempfile.TemporaryDirectory(prefix="he_cut_sr_infer_") if use_memmap else None
    acc: Any = None
    wsum: Any = None
    try:
        if use_memmap and tmpdir_ctx is not None:
            td = Path(tmpdir_ctx.name)
            acc = np.memmap(str(td / "acc.dat"), dtype=np.float32, mode="w+", shape=(h_work_out, w_work_out, 3))
            wsum = np.memmap(str(td / "wsum.dat"), dtype=np.float32, mode="w+", shape=(h_work_out, w_work_out))
            # Zero in row chunks to avoid peaking RAM during memmap init
            for rs in range(0, h_work_out, 512):
                re = min(h_work_out, rs + 512)
                acc[rs:re] = 0.0
                wsum[rs:re] = 0.0
        else:
            acc = np.zeros((h_work_out, w_work_out, 3), dtype=np.float32)
            wsum = np.zeros((h_work_out, w_work_out), dtype=np.float32)

        for yi, y0 in enumerate(y_starts):
            yo0, yo1 = y_out_spans[yi]
            tho = yo1 - yo0
            prev_yo_end = y_out_spans[yi - 1][1] if yi > 0 else None
            next_yo_start = y_out_spans[yi + 1][0] if (yi + 1 < len(y_out_spans)) else None
            wy = make_1d_blend_weights(tho, prev_yo_end, next_yo_start, yo0, mode=blend)

            for xi, x0 in enumerate(x_starts):
                xo0, xo1 = x_out_spans[xi]
                two = xo1 - xo0
                prev_xo_end = x_out_spans[xi - 1][1] if xi > 0 else None
                next_xo_start = x_out_spans[xi + 1][0] if (xi + 1 < len(x_out_spans)) else None
                wx = make_1d_blend_weights(two, prev_xo_end, next_xo_start, xo0, mode=blend)
                w2d = wy[:, None] * wx[None, :]  # (tho, two)

                patch = np.ascontiguousarray(rgb_work[y0 : y0 + th, x0 : x0 + tw])
                t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(dev, dtype=torch.float32)
                t = (t / 127.5 - 1.0) if is_u8 else (t * 2.0 - 1.0)
                t_pad, ph, pw = _pad_to_multiple(t, mult=4)

                with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    pred = model(t_pad)
                pred = pred.float().clamp(-1.0, 1.0)

                # Slice exact unpadded output extent matching (tho, two)
                if int(pred.shape[-2]) != tho or int(pred.shape[-1]) != two:
                    if ph > 0 or pw > 0:
                        pred = pred[:, :, :tho, :two]
                    if int(pred.shape[-2]) != tho or int(pred.shape[-1]) != two:
                        pred = F.interpolate(
                            pred, size=(tho, two), mode="bicubic", align_corners=False, antialias=True
                        ).clamp(-1.0, 1.0)

                pred_01 = ((pred[0] + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()
                acc[yo0:yo1, xo0:xo1] += pred_01 * w2d[..., None]
                wsum[yo0:yo1, xo0:xo1] += w2d

        out_dtype = np.uint8 if is_u8 else np.float32
        if out_memmap_path is not None:
            omp = Path(out_memmap_path)
            omp.parent.mkdir(parents=True, exist_ok=True)
            out: np.ndarray = np.lib.format.open_memmap(
                str(omp), mode="w+", dtype=out_dtype, shape=(h_out, w_out, 3)
            )
        else:
            out = np.empty((h_out, w_out, 3), dtype=out_dtype)

        row_step = 512
        for rs in range(0, h_out, row_step):
            re = min(h_out, rs + row_step)
            blk = np.clip(acc[rs:re, :w_out] / np.maximum(wsum[rs:re, :w_out, None], 1e-8), 0.0, 1.0)
            if is_u8:
                out[rs:re] = np.clip(blk * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            else:
                out[rs:re] = blk.astype(np.float32)

        if int(dust_lock) > 0:
            out = apply_isolated_micro_dust_lock(
                rgb,
                out,
                max_dust_area=int(dust_lock),
                min_glass_surround=float(min_glass_surround),
                feather_px=int(feather_px),
                in_place=(out_memmap_path is not None),
            )
        if bool(glare_guard):
            if use_memmap or (out_memmap_path is not None):
                out = apply_saturated_glare_chromatic_guard_streaming(
                    rgb,
                    out,
                    halo_radius_px=int(glare_halo_radius_px),
                    in_place=True,
                )
            else:
                out = apply_saturated_glare_chromatic_guard(
                    rgb,
                    out,
                    halo_radius_px=int(glare_halo_radius_px),
                    in_place=False,
                )
        if out_memmap_path is not None and hasattr(out, "flush"):
            out.flush()

        return out
    finally:
        model.train(was_training)
        if tmpdir_ctx is not None:
            del acc, wsum
            tmpdir_ctx.cleanup()


def sr_infer_file(
    model: nn.Module,
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    tile_in: int = 512,
    overlap_in: int = 64,
    scale: Optional[float] = None,
    device: Optional[Union[str, torch.device]] = None,
    blend: str = "cosine",
    amp: bool = True,
    max_ram_pixels: int = DEFAULT_SR_MAX_RAM_PIXELS,
    dust_lock: int = 400,
    min_glass_surround: float = 0.85,
    feather_px: int = 2,
    normalize_2688: bool = True,
    glare_guard: bool = True,
    glare_halo_radius_px: int = 48,
) -> Path:
    """Load one native 4X THÔ slide, run streaming 2.5x SR inference, and save output."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgb_01 = load_native_rgb_01(src)
    if normalize_2688:
        rgb_01, _ = normalize_pixel_pitch(rgb_01)
    rgb_u8 = np.clip(rgb_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    out_u8 = sr_infer_tiled(
        model,
        rgb_u8,
        tile_in=tile_in,
        overlap_in=overlap_in,
        scale=scale,
        device=device,
        blend=blend,
        amp=amp,
        max_ram_pixels=max_ram_pixels,
        dust_lock=dust_lock,
        min_glass_surround=min_glass_surround,
        feather_px=feather_px,
        glare_guard=glare_guard,
        glare_halo_radius_px=glare_halo_radius_px,
    )
    if dst.suffix.lower() in (".tif", ".tiff"):
        need_bigtiff = out_u8.nbytes > (2 * 1024 * 1024 * 1024)
        tifffile.imwrite(
            str(dst),
            out_u8,
            tile=(512, 512),
            compression="deflate",
            bigtiff=need_bigtiff,
        )
    else:
        Image.fromarray(out_u8).save(dst)
    return dst


def _annotate_panel_tile(img_u8: np.ndarray, title: str) -> np.ndarray:
    """Add a clean dark header banner above a uint8 RGB panel image without altering tissue pixels."""
    h, w = int(img_u8.shape[0]), int(img_u8.shape[1])
    banner_h = 34
    canvas = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
    canvas[:banner_h] = 24
    canvas[banner_h:] = img_u8
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.text((10, 10), title, fill=(240, 240, 240))
    return np.asarray(pil, dtype=np.uint8)


@torch.no_grad()
def build_sr_comparison_panel(
    crop_4x_tho_u8: np.ndarray,
    sr_model: nn.Module,
    model_4x_champ: Optional[nn.Module] = None,
    crop_10x_tho_u8: Optional[np.ndarray] = None,
    model_10x_champ: Optional[nn.Module] = None,
    out_png: Optional[Union[str, Path]] = None,
    scale: float = DEFAULT_SR_SCALE,
    device: Optional[Union[str, torch.device]] = None,
    amp: bool = True,
    dust_lock_4x: int = 400,
    dust_lock_10x: int = 900,
    glare_guard: bool = True,
) -> Dict[str, Any]:
    """Generate 3-arm comparison panel & 1:1 LapVar metrics.

    Compares:
    1. ``Bicubic 2.5x of 4X Champion`` (Arm A)
    2. ``SR 4X->10X Stainer`` (Arm B)
    3. ``10X Champion on True 10X FOV`` (Arm C, when ``crop_10x_tho_u8`` & ``model_10x_champ`` provided)
    """
    h4, w4 = int(crop_4x_tho_u8.shape[0]), int(crop_4x_tho_u8.shape[1])
    h_out = int(round(float(h4) * float(scale)))
    w_out = int(round(float(w4) * float(scale)))

    # Arm B: SR 4X->10X Stainer
    arm_b = sr_infer_tiled(
        sr_model,
        crop_4x_tho_u8,
        tile_in=min(512, max(h4, w4)),
        overlap_in=min(64, max(8, min(h4, w4) // 4)),
        scale=scale,
        device=device,
        amp=amp,
        dust_lock=dust_lock_4x,
        glare_guard=glare_guard,
    )
    lap_b = crop_laplacian_var(arm_b)

    columns: List[np.ndarray] = []
    metrics: Dict[str, Any] = {
        "out_hw": [h_out, w_out],
        "lap_var_sr_4x_to_10x": round(lap_b, 4),
    }

    # Arm A: Bicubic 2.5x of 4X Champion (or raw 4X THÔ bicubic if 4X champion omitted)
    arm_a_for_eval: Optional[np.ndarray] = None
    pred_4x_native: Optional[np.ndarray] = None
    if model_4x_champ is not None:
        pred_4x = infer_tiled(
            model_4x_champ,
            crop_4x_tho_u8,
            tile=min(1024, max(h4, w4)),
            overlap=min(128, max(8, min(h4, w4) // 4)),
            device=device,
            amp=amp,
            dust_lock=dust_lock_4x,
            glare_guard=glare_guard,
            glare_halo_radius_px=20,
        )
        pred_4x_native = pred_4x
        arm_a = cv2.resize(pred_4x, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
        arm_a_for_eval = arm_a
        lap_a = crop_laplacian_var(arm_a)
        metrics["lap_var_bicubic_4x_champ"] = round(lap_a, 4)
        columns.append(_annotate_panel_tile(arm_a, f"Arm A: Bicubic 2.5x of 4X Champ | LapVar={lap_a:.1f}"))
    else:
        raw_up = cv2.resize(crop_4x_tho_u8, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
        arm_a_for_eval = raw_up
        lap_raw = crop_laplacian_var(raw_up)
        metrics["lap_var_4x_tho_bicubic"] = round(lap_raw, 4)
        columns.append(_annotate_panel_tile(raw_up, f"Input: 4X THO Bicubic 2.5x | LapVar={lap_raw:.1f}"))

    columns.append(_annotate_panel_tile(arm_b, f"Arm B: SR 4X->10X Stainer | LapVar={lap_b:.1f}"))

    # Arm C: 10X Champion on True 10X FOV
    if crop_10x_tho_u8 is not None and model_10x_champ is not None:
        c10 = crop_10x_tho_u8
        if c10.shape[:2] != (h_out, w_out):
            c10 = cv2.resize(c10, (w_out, h_out), interpolation=cv2.INTER_AREA)
        arm_c = infer_tiled(
            model_10x_champ,
            c10,
            tile=min(1024, max(h_out, w_out)),
            overlap=min(128, max(8, min(h_out, w_out) // 4)),
            device=device,
            amp=amp,
            dust_lock=dust_lock_10x,
            glare_guard=glare_guard,
        )
        lap_c = crop_laplacian_var(arm_c)
        diff_bc = np.abs(arm_b.astype(np.float32) - arm_c.astype(np.float32)) / 255.0
        mse_bc = float(np.mean(diff_bc * diff_bc))
        psnr_bc = float(-10.0 * math.log10(max(mse_bc, 1e-10)))
        metrics["lap_var_10x_champ_true_fov"] = round(lap_c, 4)
        metrics["lap_ratio_b_over_c"] = round(lap_b / max(1e-6, lap_c), 4)
        metrics["l1_b_vs_c"] = round(float(diff_bc.mean()), 5)
        metrics["psnr_b_vs_c"] = round(psnr_bc, 3)
        if arm_a_for_eval is not None and min(h_out, w_out) >= 24:
            metrics["q1_triplet_eval"] = evaluate_isotopic_triplet(
                arm_a_for_eval,
                arm_b,
                arm_c,
                pred_4x_native=pred_4x_native,
            )
        columns.append(_annotate_panel_tile(arm_c, f"Arm C: 10X Champ True 10X FOV | LapVar={lap_c:.1f}"))

    # Concatenate with 4px dark separators
    sep = np.full((columns[0].shape[0], 4, 3), 16, dtype=np.uint8)
    pieces: List[np.ndarray] = []
    for idx, col in enumerate(columns):
        if idx > 0:
            pieces.append(sep)
        pieces.append(col)
    panel = np.concatenate(pieces, axis=1)

    if out_png is not None:
        p = Path(out_png)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(panel).save(p)
        metrics["panel_path"] = str(p)
        p.with_suffix(".json").write_text(json.dumps(metrics, indent=2))

    metrics["panel_u8"] = panel
    return metrics


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Streaming 51.84 MP SR 4X->10X Virtual Staining inference")
    ap.add_argument("--ckpt", required=True, help="SR generator checkpoint (g_ema_*.pth)")
    ap.add_argument(
        "--sr-arch",
        default="",
        choices=["", *SUPPORTED_SR_ARCHS],
        help="Optional SR architecture override (auto-detected from checkpoint if omitted)",
    )
    ap.add_argument("--input", required=True, help="Input 4X THÔ file or directory")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--tile-in", type=int, default=512, help="Input 4X tile size (512 -> 1280 output)")
    ap.add_argument("--overlap-in", type=int, default=64, help="Input 4X overlap (64 -> 160 output)")
    ap.add_argument("--scale", type=float, default=DEFAULT_SR_SCALE)
    ap.add_argument("--blend", choices=["cosine", "linear"], default="cosine")
    ap.add_argument("--ext", choices=["tif", "png"], default="tif")
    ap.add_argument("--max-ram-pixels", type=int, default=DEFAULT_SR_MAX_RAM_PIXELS)
    ap.add_argument("--dust-lock", type=int, default=400, help="Micro-dust lock max area on 4X input (0 disables)")
    ap.add_argument("--dust-surround", type=float, default=0.85)
    ap.add_argument("--dust-feather", type=int, default=2)
    ap.add_argument(
        "--glare-guard",
        type=int,
        default=1,
        help="Enable Guard v2.2 Beer-Lambert saturated lumen glare chromatic guard (1/0)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", type=int, default=1)
    # Optional 3-arm comparison panel flags
    ap.add_argument("--ckpt-4x", default="", help="Optional 4X champion checkpoint for Arm A comparison")
    ap.add_argument("--ckpt-10x", default="", help="Optional 10X champion checkpoint for Arm C comparison")
    ap.add_argument("--input-10x", default="", help="Optional co-localized 10X THÔ slide for Arm C comparison")
    ap.add_argument("--compare-crop-4x", type=int, default=320, help="4X ROI side (px) for comparison panel")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    dev = _resolve_device(a.device)
    sr_model = load_sr_generator(a.ckpt, device=dev, sr_arch=(a.sr_arch or None))
    inp = Path(a.input)
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    items = _collect_inputs(inp)
    if not items:
        raise FileNotFoundError(f"No supported image files found under {inp}")

    t0 = time.time()
    for i, (src, rel) in enumerate(items, 1):
        dst = (out_root / rel).with_suffix(f".{a.ext}")
        sr_infer_file(
            sr_model,
            src,
            dst,
            tile_in=a.tile_in,
            overlap_in=a.overlap_in,
            scale=a.scale,
            device=dev,
            blend=a.blend,
            amp=bool(a.amp),
            max_ram_pixels=a.max_ram_pixels,
            dust_lock=a.dust_lock,
            min_glass_surround=a.dust_surround,
            feather_px=a.dust_feather,
            glare_guard=bool(a.glare_guard),
        )
        print(f"[sr_infer] {i}/{len(items)} {src.name} -> {dst}", flush=True)

    # Optional automatic 3-arm comparison board on first input
    if a.ckpt_4x or (a.ckpt_10x and a.input_10x):
        m4 = load_generator(a.ckpt_4x, device=dev) if a.ckpt_4x else None
        m10 = load_generator(a.ckpt_10x, device=dev) if a.ckpt_10x else None
        src4 = items[0][0]
        img4, _ = normalize_pixel_pitch(load_native_rgb_01(src4))
        c4_side = int(a.compare_crop_4x)
        c10_side = int(round(c4_side * float(a.scale)))

        crop4_u8: Optional[np.ndarray] = None
        crop10_u8: Optional[np.ndarray] = None
        if a.input_10x and Path(a.input_10x).is_file():
            img10, _ = normalize_pixel_pitch(load_native_rgb_01(Path(a.input_10x)))
            reg = register_4x_10x_tho_3x3(img4, img10, nominal_scale=float(a.scale))
            if reg.accepted:
                pairs = extract_isotopic_sr_crops(
                    img4, img10, reg.H_10x_to_4x, crop_4x=c4_side, crop_10x=c10_side, max_crops=1
                )
                if pairs:
                    crop4_u8, crop10_u8, _, _ = pairs[0]
        if crop4_u8 is None:
            h4, w4 = img4.shape[:2]
            ch, cw = min(c4_side, h4), min(c4_side, w4)
            y0, x0 = (h4 - ch) // 2, (w4 - cw) // 2
            crop4_u8 = np.clip(img4[y0 : y0 + ch, x0 : x0 + cw] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        cmp_png = out_root / f"compare_3arm_{src4.stem}.png"
        res = build_sr_comparison_panel(
            crop4_u8,
            sr_model=sr_model,
            model_4x_champ=m4,
            crop_10x_tho_u8=crop10_u8,
            model_10x_champ=m10,
            out_png=cmp_png,
            scale=a.scale,
            device=dev,
            amp=bool(a.amp),
            dust_lock_4x=a.dust_lock,
            glare_guard=bool(a.glare_guard),
        )
        print(
            f"[sr_compare] saved {cmp_png} metrics={json.dumps({k: v for k, v in res.items() if k != 'panel_u8'})}",
            flush=True,
        )

    print(f"[sr_infer] done {len(items)} files in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

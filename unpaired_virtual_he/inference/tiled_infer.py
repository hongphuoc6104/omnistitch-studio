"""Pure raw cosine-windowed tiled inference for blended ResNet-9 virtual H&E generators.

Implements Section 3.3 / Algorithm 1 deployment inference with:
- Zero-RCE checkpoint loading (``torch.load(..., weights_only=True)`` by default).
- Strictly raw generator output (zero post-inference filtering).
- Overlapping tiles weighted by raised-cosine or linear ramps (smooth seam-free fusion).
- Automatic disk-backed ``np.memmap`` accumulation when pixel count exceeds ``max_ram_pixels``.
- Native 1:1 sensor-crop Laplacian variance ``Var(∇²I)`` and open-glass chroma measurement.

CLI usage:
    python3 -m unpaired_virtual_he.inference.tiled_infer \\
        --ckpt /path/to/10x_blended_u18_deployed.safe.pth \\
        --input /path/to/unstained.png \\
        --out /path/to/virtual_he.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blending.weight_blending import build_generator_from_state_dict, load_safe_state_dict
from ..models.resnet_generator import ResnetGenerator
from .background import compute_adaptive_tissue_glass_masks

DEFAULT_MAX_RAM_PIXELS = 32_000_000


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_generator_safe(
    ckpt_path: Union[str, Path],
    *,
    device: Optional[Union[str, torch.device]] = None,
    allow_legacy_pickle: bool = False,
) -> ResnetGenerator:
    """Load a ResNet-9 checkpoint safely in eval() mode with frozen BatchNorm stats."""
    dev = _resolve_device(device)
    sd = load_safe_state_dict(ckpt_path, allow_legacy_pickle=allow_legacy_pickle)
    return build_generator_from_state_dict(sd, device=dev)


def compute_tile_starts(length: int, tile: int, overlap: int) -> List[int]:
    """Compute sorted tile start indices covering ``[0, length)`` with ``>= overlap``."""
    if tile <= 0:
        raise ValueError(f"tile must be > 0, got {tile}")
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile, got {overlap} vs {tile}")
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def make_1d_cosine_weights(
    tile_len: int,
    prev_end: Optional[int],
    next_start: Optional[int],
    tile_start: int,
    mode: str = "cosine",
) -> np.ndarray:
    """Build smooth 1D overlap ramp weights (``cosine`` or ``linear``) summing to 1."""
    if mode not in ("cosine", "linear"):
        raise ValueError(f"blend mode must be 'cosine' or 'linear', got {mode!r}")
    w = np.ones(tile_len, dtype=np.float32)
    tile_end = tile_start + tile_len

    if prev_end is not None and prev_end > tile_start:
        ov_left = min(tile_len, prev_end - tile_start)
        if ov_left > 0:
            t = (np.arange(ov_left, dtype=np.float32) + 0.5) / float(ov_left)
            w[:ov_left] = (0.5 * (1.0 - np.cos(math.pi * t))) if mode == "cosine" else t

    if next_start is not None and next_start < tile_end:
        ov_right = min(tile_len, tile_end - next_start)
        if ov_right > 0:
            t = (np.arange(ov_right, dtype=np.float32) + 0.5) / float(ov_right)
            ramp_out = (0.5 * (1.0 + np.cos(math.pi * t))) if mode == "cosine" else (1.0 - t)
            w[-ov_right:] = np.minimum(w[-ov_right:], ramp_out)

    return np.clip(w, 1e-6, 1.0)


def _pad_to_multiple(x: torch.Tensor, mult: int = 4) -> Tuple[torch.Tensor, int, int]:
    h, w = int(x.shape[2]), int(x.shape[3])
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, 0, 0
    mode = "reflect" if (ph < h and pw < w) else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode), ph, pw


def _close_memmap(arr: Any) -> None:
    if isinstance(arr, np.memmap):
        try:
            arr.flush()
        except Exception:
            pass
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


@torch.no_grad()
def infer_tiled_raw(
    model: nn.Module,
    rgb: np.ndarray,
    *,
    tile: int = 512,
    overlap: int = 64,
    device: Optional[Union[str, torch.device]] = None,
    blend: str = "cosine",
    max_ram_pixels: int = DEFAULT_MAX_RAM_PIXELS,
) -> np.ndarray:
    """Run pure raw cosine-windowed tiled inference without post-inference filtering."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array (H, W, 3), got shape {rgb.shape}")
    if tile < 4:
        raise ValueError(f"tile must be >= 4, got {tile}")
    if overlap < 0 or overlap >= tile:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile, got {overlap} vs {tile}")

    is_u8 = rgb.dtype == np.uint8
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    th = min(int(tile), h)
    tw = min(int(tile), w)
    ov_y = min(int(overlap), th - 1) if th > 1 else 0
    ov_x = min(int(overlap), tw - 1) if tw > 1 else 0

    if device is None:
        p = next(model.parameters(), None)
        dev = p.device if p is not None else _resolve_device("auto")
    else:
        dev = _resolve_device(device)

    was_training = model.training
    model.eval()
    ys = compute_tile_starts(h, th, ov_y)
    xs = compute_tile_starts(w, tw, ov_x)
    use_mmap = (h * w) > int(max_ram_pixels)

    tmp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    acc: Any = None
    wsum: Any = None
    try:
        if use_mmap:
            tmp_dir = tempfile.TemporaryDirectory(prefix="vhe_tiled_")
            acc = np.memmap(Path(tmp_dir.name) / "acc.dat", dtype=np.float32, mode="w+", shape=(h, w, 3))
            wsum = np.memmap(Path(tmp_dir.name) / "wsum.dat", dtype=np.float32, mode="w+", shape=(h, w))
            acc[:] = 0.0
            wsum[:] = 0.0
        else:
            acc = np.zeros((h, w, 3), dtype=np.float32)
            wsum = np.zeros((h, w), dtype=np.float32)

        for yi, y0 in enumerate(ys):
            y1 = min(h, y0 + th)
            prev_y_end = (ys[yi - 1] + th) if yi > 0 else None
            next_y_start = ys[yi + 1] if (yi + 1) < len(ys) else None
            wy = make_1d_cosine_weights(y1 - y0, prev_y_end, next_y_start, y0, mode=blend)

            for xi, x0 in enumerate(xs):
                x1 = min(w, x0 + tw)
                prev_x_end = (xs[xi - 1] + tw) if xi > 0 else None
                next_x_start = xs[xi + 1] if (xi + 1) < len(xs) else None
                wx = make_1d_cosine_weights(x1 - x0, prev_x_end, next_x_start, x0, mode=blend)

                patch = rgb[y0:y1, x0:x1]
                p01 = patch.astype(np.float32) / 255.0 if is_u8 else np.clip(patch.astype(np.float32), 0.0, 1.0)
                t_in = torch.from_numpy(np.ascontiguousarray(p01.transpose(2, 0, 1))).unsqueeze(0).to(dev)
                t_in = t_in * 2.0 - 1.0
                t_pad, ph, pw = _pad_to_multiple(t_in, mult=4)
                t_out = model(t_pad).float().clamp(-1.0, 1.0)
                if ph:
                    t_out = t_out[:, :, :-ph, :]
                if pw:
                    t_out = t_out[:, :, :, :-pw]
                pred_01 = ((t_out[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5).astype(np.float32)

                w2d = wy[:, None] * wx[None, :]
                acc[y0:y1, x0:x1] += pred_01 * w2d[:, :, None]
                wsum[y0:y1, x0:x1] += w2d

        out_01 = np.empty((h, w, 3), dtype=np.float32)
        row_step = 512
        for y0 in range(0, h, row_step):
            y1 = min(h, y0 + row_step)
            denom = np.maximum(wsum[y0:y1], 1e-6)[:, :, None]
            out_01[y0:y1] = np.clip(acc[y0:y1] / denom, 0.0, 1.0)
    finally:
        _close_memmap(acc)
        _close_memmap(wsum)
        if tmp_dir is not None:
            tmp_dir.cleanup()
        model.train(was_training)

    if is_u8:
        return np.clip(np.rint(out_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    return out_01


def compute_native_frame_metrics(unstained_u8: np.ndarray, virtual_he_u8: np.ndarray) -> Dict[str, Any]:
    """Compute native 1:1 sensor-pixel tissue sharpness Var(∇²I) and open-glass chroma error."""
    u01 = unstained_u8.astype(np.float32) / 255.0
    u_t = torch.from_numpy(u01).permute(2, 0, 1).contiguous()
    mg_t, mt_t = compute_adaptive_tissue_glass_masks(u_t)
    m_tissue = mt_t.squeeze(0).cpu().numpy() >= 0.5
    m_glass = mg_t.squeeze(0).cpu().numpy() >= 0.5

    gray_in = cv2.cvtColor(unstained_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_he = cv2.cvtColor(virtual_he_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap_in = cv2.Laplacian(gray_in, cv2.CV_32F, ksize=3)
    lap_he = cv2.Laplacian(gray_he, cv2.CV_32F, ksize=3)

    if int(m_tissue.sum()) >= 32:
        var_in = float(np.var(lap_in[m_tissue]) * 1e4)
        var_he = float(np.var(lap_he[m_tissue]) * 1e4)
    else:
        var_in = float(np.var(lap_in) * 1e4)
        var_he = float(np.var(lap_he) * 1e4)

    if int(m_glass.sum()) >= 32:
        i0_rgb = [float(np.median(unstained_u8[..., c][m_glass])) for c in range(3)]
        he_glass = virtual_he_u8[m_glass].astype(np.float32) / 255.0
        glass_chroma_err = float(np.median(he_glass.max(axis=1) - he_glass.min(axis=1)))
    else:
        i0_rgb = [float(np.percentile(unstained_u8[..., c], 95.0)) for c in range(3)]
        glass_chroma_err = 0.0

    h, w = int(unstained_u8.shape[0]), int(unstained_u8.shape[1])
    return {
        "height_px": h,
        "width_px": w,
        "tissue_fraction": round(float(m_tissue.mean()), 4),
        "glass_fraction": round(float(m_glass.mean()), 4),
        "estimated_i0_rgb_u8": [round(v, 1) for v in i0_rgb],
        "native_tissue_lapvar_in": round(var_in, 3),
        "native_tissue_lapvar_he": round(var_he, 3),
        "lapvar_gain_ratio": round(var_he / max(var_in, 1e-6), 3),
        "glass_chroma_err": round(glass_chroma_err, 5),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pure raw cosine-windowed tiled Virtual H&E inference.")
    ap.add_argument("--ckpt", required=True, help="Path to .safe.pth generator checkpoint")
    ap.add_argument("--input", required=True, help="Input unstained brightfield image")
    ap.add_argument("--out", required=True, help="Output PNG path for virtual H&E image")
    ap.add_argument("--tile", type=int, default=512, help="Tile size (default: 512)")
    ap.add_argument("--overlap", type=int, default=64, help="Tile overlap in pixels (default: 64)")
    ap.add_argument("--device", default="auto", help="Device: auto, cpu, cuda")
    ap.add_argument("--allow-legacy-pickle", action="store_true", help="Allow legacy dict checkpoints")
    args = ap.parse_args(argv)

    model = load_generator_safe(args.ckpt, device=args.device, allow_legacy_pickle=args.allow_legacy_pickle)
    with Image.open(args.input) as im:
        rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    t0 = time.perf_counter()
    pred_u8 = infer_tiled_raw(model, rgb_u8, tile=args.tile, overlap=args.overlap, device=args.device)
    elapsed = time.perf_counter() - t0
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred_u8, mode="RGB").save(str(out_p))
    metrics = compute_native_frame_metrics(rgb_u8, pred_u8)
    print(f"Saved {out_p} in {elapsed:.2f}s | metrics={metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

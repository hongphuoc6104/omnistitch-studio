"""Method-agnostic Full-FOV & WSI cosine-blended tiled inference engine (`infer`).

Provides the universal plug-and-play inference contract for CTU_P virtual staining:
    `image_he = infer(model, image_unstained, ...)`

Key architectural guarantees:
1. Universal model compatibility: accepts any PyTorch `nn.Module` (CycleGAN, CUT,
   DCLGAN, StegoGAN, RegGAN, DGR, D-VST, UNSB, Diffusion, Flow Matching, HistoSynth)
   or Python callable `(tile) -> tile`, preserving input type (`np.ndarray` vs
   `torch.Tensor`), shape, dtype (`uint8`/`uint16`/`float32`), and dynamic range.
2. Exact 2D raised-cosine Partition of Unity (`sum_i w_i(y, x) == 1.0` everywhere)
   with reflection padding to architecture `pad_multiple` (default 32) and optional
   Beer-Lambert Optical-Density blending (`blend_space="rgb" | "od"`).
3. Cross-tile stain consistency (`stabilize_instance_norm=True`): optional context
   manager calibrating `nn.InstanceNorm2d` statistics once on a tissue-rich global
   reference view so glass-heavy border tiles never jump in stain density (#39).
4. Coordinate-locked spatial noise (`seed_spatial_noise=True`): slices overlapping
   tiles from a single slide-wide deterministic noise field so multi-step bridge /
   diffusion models remain phase-coherent across tile seams.
5. Streaming gigapixel WSI BigTIFF export (`stream_infer_wsi_tiff`) using disk-backed
   `np.memmap` accumulators (zero monolithic RAM allocation, AGENTS.md Invariant 3).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import math
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (
    SLIDE_WHITE_01,
    WORKSPACE_ROOT,
    compute_adaptive_tissue_glass_masks,
    contained_path,
    sample_native_tissue_patch,
)


@dataclass(frozen=True)
class SlideTileContext:
    """Slide-wide precomputed masks and tissue statistics shared across all tiles."""

    slide_hw: Tuple[int, int]
    tile_box_yx: Tuple[int, int, int, int]  # (y0, y1, x0, x1)
    tissue_rgb_mean_01: Tuple[float, float, float]
    tissue_rgb_std_01: Tuple[float, float, float]
    m_glass_tile: torch.Tensor
    m_tissue_tile: torch.Tensor


def compute_tile_starts(length: int, tile_len: int, overlap: int) -> List[int]:
    """Compute sorted tile start coordinates covering `[0, length)` with `>= overlap`."""
    if tile_len <= 0:
        raise ValueError(f"tile_len must be > 0, got {tile_len}")
    if overlap < 0 or overlap >= tile_len:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile_len, got {overlap} vs {tile_len}")
    if length <= tile_len:
        return [0]
    stride = tile_len - overlap
    starts = list(range(0, length - tile_len + 1, stride))
    if starts[-1] + tile_len < length:
        starts.append(length - tile_len)
    return starts


def make_1d_cosine_weights(
    tile_len: int,
    prev_end: Optional[int],
    next_start: Optional[int],
    tile_start: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create exact 1D raised-cosine Partition-of-Unity weights for arbitrary tile overlaps.

    Handles both uniform stride overlaps and the shorter/longer tail overlap of the
    final boundary-clamped tile (`starts[-1] = length - tile_len`), guaranteeing
    `sum_i w_i(x) == 1.0` at every pixel `x in [0, length)`.
    """
    w = torch.ones(tile_len, device=device, dtype=dtype)
    tile_end = tile_start + tile_len

    if prev_end is not None and prev_end > tile_start:
        ov_left = min(tile_len, prev_end - tile_start)
        if ov_left > 0:
            t = (torch.arange(ov_left, device=device, dtype=dtype) + 0.5) / float(ov_left)
            ramp_in = 0.5 * (1.0 - torch.cos(math.pi * t))
            w[:ov_left] = ramp_in

    if next_start is not None and next_start < tile_end:
        ov_right = min(tile_len, tile_end - next_start)
        if ov_right > 0:
            t = (torch.arange(ov_right, device=device, dtype=dtype) + 0.5) / float(ov_right)
            ramp_out = 0.5 * (1.0 + torch.cos(math.pi * t))
            w[-ov_right:] = torch.minimum(w[-ov_right:], ramp_out)

    return w.clamp(min=1e-6)


def build_2d_cosine_window(
    tile_h: int,
    tile_w: int,
    y_starts: Sequence[int],
    x_starts: Sequence[int],
    yi: int,
    xi: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build separable `(1, 1, tile_h, tile_w)` raised-cosine blend weight window."""
    y0 = y_starts[yi]
    x0 = x_starts[xi]
    prev_y_end = (y_starts[yi - 1] + tile_h) if yi > 0 else None
    next_y_start = y_starts[yi + 1] if (yi + 1 < len(y_starts)) else None
    prev_x_end = (x_starts[xi - 1] + tile_w) if xi > 0 else None
    next_x_start = x_starts[xi + 1] if (xi + 1 < len(x_starts)) else None

    wy = make_1d_cosine_weights(tile_h, prev_y_end, next_y_start, y0, device=device, dtype=dtype)
    wx = make_1d_cosine_weights(tile_w, prev_x_end, next_x_start, x0, device=device, dtype=dtype)
    return (wy[:, None] * wx[None, :]).view(1, 1, tile_h, tile_w)


@contextmanager
def slide_level_instance_norm(
    model: Any,
    x_full_m11: torch.Tensor,
    enabled: bool = True,
    calib_patch_size: int = 512,
) -> Iterator[None]:
    """Calibrate `nn.InstanceNorm2d` layers once on a tissue-rich global patch (#39 fix).

    Standard `InstanceNorm2d(track_running_stats=False)` normalizes each tile by its
    own spatial mean/variance, causing visible rectangular stain jumps between
    glass-dominated edge tiles and dense tissue tiles. When ``enabled=True``, this
    context manager measures per-layer `(mean, var)` on a tissue-dense reference crop
    of the slide and locks all tiles to those slide-level statistics during inference,
    restoring the exact original module state afterwards.
    """
    if not enabled or not isinstance(model, nn.Module):
        yield
        return

    in_layers: List[nn.InstanceNorm2d] = [
        m for m in model.modules() if isinstance(m, nn.InstanceNorm2d)
    ]
    if not in_layers:
        yield
        return

    try:
        dev = next(model.parameters()).device
    except StopIteration:
        dev = x_full_m11.device

    ref_side = min(calib_patch_size, int(x_full_m11.shape[-2]), int(x_full_m11.shape[-1]))
    ref_side = max(32, (ref_side // 32) * 32) if ref_side >= 32 else ref_side
    ref_crop, _, _ = sample_native_tissue_patch(
        x_full_m11[0:1].cpu(), patch_size=ref_side, is_he=False, num_candidates=12
    )
    ref_crop = ref_crop.to(device=dev, dtype=torch.float32)

    captured_stats: Dict[nn.InstanceNorm2d, Tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def _make_capture_hook(layer: nn.InstanceNorm2d):
        def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _out: Any) -> None:
            feat = inputs[0].detach().float()
            mu = feat.mean(dim=(2, 3), keepdim=True)
            var = feat.var(dim=(2, 3), unbiased=False, keepdim=True)
            captured_stats[layer] = (mu, var)

        return _hook

    for layer in in_layers:
        hooks.append(layer.register_forward_hook(_make_capture_hook(layer)))

    try:
        with torch.no_grad():
            _invoke_model_tile(model, ref_crop, accepted_kwargs=_inspect_model_kwargs(model))
    except Exception:
        for h in hooks:
            h.remove()
        yield
        return

    for h in hooks:
        h.remove()

    if not captured_stats:
        yield
        return

    orig_forwards: Dict[nn.InstanceNorm2d, Callable[..., torch.Tensor]] = {}
    for layer, (mu, var) in captured_stats.items():
        orig_forwards[layer] = layer.forward

        def _make_locked_forward(
            lyr: nn.InstanceNorm2d, fixed_mu: torch.Tensor, fixed_var: torch.Tensor
        ) -> Callable[[torch.Tensor], torch.Tensor]:
            def _locked_fwd(inp: torch.Tensor) -> torch.Tensor:
                inv_std = torch.rsqrt(fixed_var.to(inp.device, inp.dtype) + lyr.eps)
                normed = (inp - fixed_mu.to(inp.device, inp.dtype)) * inv_std
                if lyr.affine and lyr.weight is not None and lyr.bias is not None:
                    w = lyr.weight.view(1, -1, 1, 1).to(inp.dtype)
                    b = lyr.bias.view(1, -1, 1, 1).to(inp.dtype)
                    normed = normed * w + b
                return normed

            return _locked_fwd

        layer.forward = _make_locked_forward(layer, mu, var)  # type: ignore[method-assign]

    try:
        yield
    finally:
        for layer, orig_fn in orig_forwards.items():
            layer.forward = orig_fn  # type: ignore[method-assign]


def _inspect_model_kwargs(model: Any) -> Tuple[set, bool]:
    """Return `(accepted_param_names, accepts_var_keyword)` for `model.forward` or `model`."""
    target = model.forward if isinstance(model, nn.Module) else model
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return set(), False
    names = set()
    has_var_kw = False
    for name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        else:
            names.add(name)
    return names, has_var_kw


def _extract_primary_tensor(raw_out: Any) -> torch.Tensor:
    if isinstance(raw_out, torch.Tensor):
        return raw_out
    if isinstance(raw_out, (tuple, list)) and raw_out:
        if isinstance(raw_out[0], torch.Tensor):
            return raw_out[0]
    if isinstance(raw_out, dict):
        for key in ("he", "image_he", "rec", "pred", "output", "sample", "images"):
            if key in raw_out and isinstance(raw_out[key], torch.Tensor):
                return raw_out[key]
        for val in raw_out.values():
            if isinstance(val, torch.Tensor):
                return val
    raise TypeError(f"Model output could not be unpacked to a torch.Tensor: {type(raw_out)}")


def _pad_tile_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, int, int]:
    """Pad `(B, C, H, W)` tile with reflection (or replicate) up to a multiple of `multiple`."""
    if multiple <= 1:
        return x, 0, 0
    _, _, h, w = x.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, 0, 0
    mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), pad_h, pad_w


def _invoke_model_tile(
    model: Any,
    x_tile_m11: torch.Tensor,
    accepted_kwargs: Tuple[set, bool],
    model_range: str = "[-1,1]",
    pad_multiple: int = 32,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Invoke `model` on one `(B, 3, th, tw)` tile and return float32 `[0, 1]` `(B, 3, th, tw)`."""
    orig_h, orig_w = int(x_tile_m11.shape[-2]), int(x_tile_m11.shape[-1])
    x_pad_m11, pad_h, pad_w = _pad_tile_to_multiple(x_tile_m11, pad_multiple)

    if model_range == "[0,1]":
        x_in = (x_pad_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
    elif model_range == "[0,255]":
        x_in = (x_pad_m11 * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0
    else:
        x_in = x_pad_m11

    kw_names, has_var_kw = accepted_kwargs
    call_kwargs: Dict[str, Any] = {}
    if extra_kwargs:
        for k, v in extra_kwargs.items():
            if has_var_kw or k in kw_names:
                if isinstance(v, torch.Tensor) and v.ndim == 4 and (pad_h > 0 or pad_w > 0):
                    if v.shape[-2] == orig_h and v.shape[-1] == orig_w:
                        mode = "reflect" if (pad_h < orig_h and pad_w < orig_w) else "replicate"
                        v = F.pad(v, (0, pad_w, 0, pad_h), mode=mode)
                call_kwargs[k] = v
    if "deterministic" in kw_names and "deterministic" not in call_kwargs:
        call_kwargs["deterministic"] = True

    if not isinstance(model, nn.Module) and callable(model):
        raw = model(x_in, **call_kwargs) if call_kwargs else model(x_in)
        if isinstance(raw, np.ndarray):
            t_out = torch.from_numpy(np.ascontiguousarray(raw)).float()
            if t_out.ndim == 3 and t_out.shape[-1] == 3:
                t_out = t_out.permute(2, 0, 1).unsqueeze(0)
            elif t_out.ndim == 4 and t_out.shape[-1] == 3:
                t_out = t_out.permute(0, 3, 1, 2)
        else:
            t_out = _extract_primary_tensor(raw).float()
    else:
        raw = model(x_in, **call_kwargs) if call_kwargs else model(x_in)
        t_out = _extract_primary_tensor(raw).float()

    t_out = t_out[:, :3, :orig_h, :orig_w]
    if model_range == "[0,1]":
        out_01 = t_out.clamp(0.0, 1.0)
    elif model_range == "[0,255]":
        out_01 = (t_out / 255.0).clamp(0.0, 1.0)
    else:
        out_01 = (t_out * 0.5 + 0.5).clamp(0.0, 1.0)
    return out_01


@torch.no_grad()
def infer(
    model: Any,
    image_unstained: Union[np.ndarray, torch.Tensor],
    tile_size: int = 1024,
    overlap: int = 128,
    halo_pad: int = 0,
    batch_size: int = 1,
    model_range: str = "[-1,1]",
    pad_multiple: int = 32,
    blend_space: str = "rgb",
    stabilize_instance_norm: bool = False,
    lock_empty_glass: bool = False,
    seed_spatial_noise: bool = True,
    seed: int = 2026,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    device: Optional[Union[str, torch.device]] = None,
) -> Union[np.ndarray, torch.Tensor]:
    """Universal Full-FOV tiled virtual staining inference (`infer(model, image_unstained) -> image_he`).

    Args:
        model: Any PyTorch `nn.Module` generator or callable mapping unstained RGB tiles to H&E.
        image_unstained: Input unstained image as NumPy `(H, W, 3)` (`uint8`/`uint16`/`float32`)
            or Torch `(3, H, W)` / `(B, 3, H, W)` (`[-1, 1]` or `[0, 1]`).
        tile_size: Tile side length in 1:1 native pixels (default 1024).
        overlap: Overlap width in pixels for 2D raised-cosine blending (default 128).
        batch_size: Number of tiles processed per forward batch (default 1).
        model_range: Expected model input/output range: `"[-1,1]"` (default), `"[0,1]"`, or `"[0,255]"`.
        pad_multiple: Reflect-pad each tile to multiple of this stride before forward (default 32).
        blend_space: `"rgb"` (exact linear Partition of Unity) or `"od"` (Beer-Lambert optical density).
        stabilize_instance_norm: Lock `nn.InstanceNorm2d` layers to slide-wide tissue stats (#39).
        lock_empty_glass: Smoothly blend detected empty exterior glass toward clean slide white `0.965`.
        seed_spatial_noise: Provide coordinate-locked spatial noise across overlapping tiles.
        seed: Deterministic RNG seed for stochastic bridge/diffusion models.
        use_amp: Enable `torch.amp.autocast` on device.
        amp_dtype: Autocast dtype (`torch.bfloat16` recommended per CASE-034).
        device: Execution device override (defaults to `model`'s parameter device).

    Returns:
        `image_he` matching the exact container type (`np.ndarray` vs `torch.Tensor`),
        spatial dimensions `(H, W)`, dtype, and value range of `image_unstained`.
    """
    if tile_size < 32:
        raise ValueError(f"tile_size must be >= 32, got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < tile_size, got {overlap}")
    if halo_pad < 0:
        raise ValueError(f"halo_pad must be >= 0, got {halo_pad}")
    if blend_space not in ("rgb", "od"):
        raise ValueError(f"blend_space must be 'rgb' or 'od', got {blend_space!r}")

    # 1. Normalize input representation while tracking exact return format
    is_numpy = isinstance(image_unstained, np.ndarray)
    np_dtype = image_unstained.dtype if is_numpy else None
    input_was_m11 = False
    was_3d_tensor = False
    orig_device = torch.device("cpu")

    if is_numpy:
        arr = image_unstained
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected (H, W, 3) NumPy image, got shape {arr.shape}")
        rgb = arr[:, :, :3]
        if rgb.dtype == np.uint8:
            x_01 = torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        elif rgb.dtype == np.uint16:
            x_01 = torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(2, 0, 1).unsqueeze(0) / 65535.0
        else:
            tf = torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(2, 0, 1).unsqueeze(0)
            if float(tf.min().item()) < -0.05:
                input_was_m11 = True
                x_01 = (tf * 0.5 + 0.5).clamp(0.0, 1.0)
            elif float(tf.max().item()) > 2.0:
                x_01 = (tf / 255.0).clamp(0.0, 1.0)
            else:
                x_01 = tf.clamp(0.0, 1.0)
    elif isinstance(image_unstained, torch.Tensor):
        orig_device = image_unstained.device
        t = image_unstained.detach().float()
        if t.ndim == 3:
            was_3d_tensor = True
            t = t.unsqueeze(0)
        elif t.ndim != 4:
            raise ValueError(f"Expected 3D or 4D torch.Tensor, got shape {tuple(t.shape)}")
        if float(t.min().item()) < -0.05:
            input_was_m11 = True
            x_01 = (t[:, :3] * 0.5 + 0.5).clamp(0.0, 1.0)
        else:
            x_01 = t[:, :3].clamp(0.0, 1.0)
    else:
        raise TypeError(f"Unsupported image_unstained type: {type(image_unstained)}")

    x_m11 = (x_01 * 2.0 - 1.0).cpu()
    bsz, _, h, w = x_m11.shape

    # 2. Resolve execution device & eval mode guard
    was_training = False
    if isinstance(model, nn.Module):
        was_training = model.training
        model.eval()
        if device is not None:
            net_device = torch.device(device)
        else:
            try:
                net_device = next(model.parameters()).device
            except StopIteration:
                net_device = orig_device
    else:
        net_device = torch.device(device) if device is not None else torch.device("cpu")

    amp_enabled = bool(use_amp and (net_device.type == "cuda" or amp_dtype == torch.bfloat16))
    accepted_kw = _inspect_model_kwargs(model)
    kw_names, has_var_kw = accepted_kw

    try:
        # 3. Precompute slide-level glass/tissue masks and global tissue stats on full frame
        m_glass_full, m_tissue_full = compute_adaptive_tissue_glass_masks(x_01.cpu())
        t_sel = (m_tissue_full > 0.35).expand_as(x_01.cpu())
        if bool(t_sel.any()):
            t_px = x_01.cpu().masked_select(t_sel).view(3, -1)
            t_mean = tuple(float(v) for v in t_px.mean(dim=1).tolist())
            t_std = tuple(float(v) for v in t_px.std(dim=1, unbiased=False).tolist())
        else:
            t_mean = (0.75, 0.75, 0.75)
            t_std = (0.15, 0.15, 0.15)

        # Optional HistoSynth-compatible full-frame coarse structural envelope if requested by model
        struct_full: Optional[torch.Tensor] = None
        if "struct_3ch" in kw_names:
            try:
                from tools.histosynth_v9.data_pipeline import extract_coarse_structural_envelope

                struct_full, m_glass_full, m_tissue_full = extract_coarse_structural_envelope(
                    x_m11.to(net_device)
                )
                struct_full = struct_full.cpu()
                m_glass_full = m_glass_full.cpu()
                m_tissue_full = m_tissue_full.cpu()
            except Exception:
                struct_full = None

        # Optional coordinate-locked spatial noise tensor for stochastic diffusion/bridge models
        global_noise: Optional[torch.Tensor] = None
        if seed_spatial_noise and ("noise" in kw_names or has_var_kw):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
            if "noise" in kw_names:
                global_noise = torch.randn((bsz, 3, h, w), generator=gen, dtype=torch.float32)

        tile_h = min(tile_size, h)
        tile_w = min(tile_size, w)
        y_starts = compute_tile_starts(h, tile_h, min(overlap, tile_h - 1))
        x_starts = compute_tile_starts(w, tile_w, min(overlap, tile_w - 1))

        accum = torch.zeros((bsz, 3, h, w), dtype=torch.float32)
        weight_sum = torch.zeros((1, 1, h, w), dtype=torch.float32)

        coords_grid: List[Tuple[int, int, int, int]] = [
            (yi, y0, xi, x0)
            for yi, y0 in enumerate(y_starts)
            for xi, x0 in enumerate(x_starts)
        ]

        with slide_level_instance_norm(model, x_m11, enabled=stabilize_instance_norm):
            for start_idx in range(0, len(coords_grid), max(1, batch_size)):
                chunk = coords_grid[start_idx : start_idx + max(1, batch_size)]

                if len(chunk) == 1 or bsz > 1:
                    for yi, y0, xi, x0 in chunk:
                        y1, x1 = y0 + tile_h, x0 + tile_w
                        w2d = build_2d_cosine_window(
                            tile_h, tile_w, y_starts, x_starts, yi, xi, device=torch.device("cpu")
                        )
                        hy0, hy1 = max(0, y0 - halo_pad), min(h, y1 + halo_pad)
                        hx0, hx1 = max(0, x0 - halo_pad), min(w, x1 + halo_pad)
                        top_crop, left_crop = y0 - hy0, x0 - hx0

                        x_tile = x_m11[:, :, hy0:hy1, hx0:hx1].to(net_device)
                        mg_t = m_glass_full[:, :, hy0:hy1, hx0:hx1].to(net_device)
                        mt_t = m_tissue_full[:, :, hy0:hy1, hx0:hx1].to(net_device)

                        extra: Dict[str, Any] = {
                            "m_glass": mg_t,
                            "m_tissue": mt_t,
                            "slide_context": SlideTileContext(
                                slide_hw=(h, w),
                                tile_box_yx=(hy0, hy1, hx0, hx1),
                                tissue_rgb_mean_01=t_mean,
                                tissue_rgb_std_01=t_std,
                                m_glass_tile=mg_t,
                                m_tissue_tile=mt_t,
                            ),
                        }
                        if struct_full is not None:
                            extra["struct_3ch"] = struct_full[:, :, hy0:hy1, hx0:hx1].to(net_device)
                        if global_noise is not None:
                            extra["noise"] = global_noise[:, :, hy0:hy1, hx0:hx1].to(net_device)
                        if seed_spatial_noise:
                            torch.manual_seed(int(seed) + y0 * 10007 + x0)

                        with torch.amp.autocast(
                            device_type=net_device.type, dtype=amp_dtype, enabled=amp_enabled
                        ):
                            pred_halo = _invoke_model_tile(
                                model,
                                x_tile,
                                accepted_kwargs=accepted_kw,
                                model_range=model_range,
                                pad_multiple=pad_multiple,
                                extra_kwargs=extra,
                            ).cpu()
                        pred_01 = pred_halo[
                            :, :, top_crop : top_crop + tile_h, left_crop : left_crop + tile_w
                        ]

                        if blend_space == "od":
                            val_to_blend = -torch.log(pred_01.clamp(min=1e-4, max=1.0))
                        else:
                            val_to_blend = pred_01
                        accum[:, :, y0:y1, x0:x1] += val_to_blend * w2d
                        weight_sum[:, :, y0:y1, x0:x1] += w2d
                else:
                    # Batched single-slide tile execution (`bsz == 1`, `len(chunk) > 1`)
                    tiles_batch = torch.cat(
                        [x_m11[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] for _, y0, _, x0 in chunk],
                        dim=0,
                    ).to(net_device)
                    mg_batch = torch.cat(
                        [m_glass_full[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] for _, y0, _, x0 in chunk],
                        dim=0,
                    ).to(net_device)
                    mt_batch = torch.cat(
                        [m_tissue_full[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] for _, y0, _, x0 in chunk],
                        dim=0,
                    ).to(net_device)
                    extra_b: Dict[str, Any] = {"m_glass": mg_batch, "m_tissue": mt_batch}
                    if struct_full is not None:
                        extra_b["struct_3ch"] = torch.cat(
                            [struct_full[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] for _, y0, _, x0 in chunk],
                            dim=0,
                        ).to(net_device)
                    if global_noise is not None:
                        extra_b["noise"] = torch.cat(
                            [global_noise[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] for _, y0, _, x0 in chunk],
                            dim=0,
                        ).to(net_device)

                    with torch.amp.autocast(
                        device_type=net_device.type, dtype=amp_dtype, enabled=amp_enabled
                    ):
                        preds_01 = _invoke_model_tile(
                            model,
                            tiles_batch,
                            accepted_kwargs=accepted_kw,
                            model_range=model_range,
                            pad_multiple=pad_multiple,
                            extra_kwargs=extra_b,
                        ).cpu()

                    for ci, (yi, y0, xi, x0) in enumerate(chunk):
                        y1, x1 = y0 + tile_h, x0 + tile_w
                        w2d = build_2d_cosine_window(
                            tile_h, tile_w, y_starts, x_starts, yi, xi, device=torch.device("cpu")
                        )
                        p_single = preds_01[ci : ci + 1]
                        val_to_blend = (
                            -torch.log(p_single.clamp(min=1e-4, max=1.0))
                            if blend_space == "od"
                            else p_single
                        )
                        accum[:, :, y0:y1, x0:x1] += val_to_blend * w2d
                        weight_sum[:, :, y0:y1, x0:x1] += w2d

        blended = accum / weight_sum.clamp(min=1e-6)
        if blend_space == "od":
            out_01 = torch.exp(-blended.clamp(min=0.0)).clamp(0.0, 1.0)
        else:
            out_01 = blended.clamp(0.0, 1.0)

        if lock_empty_glass:
            out_01 = out_01 * m_tissue_full + SLIDE_WHITE_01 * m_glass_full
            out_01 = out_01.clamp(0.0, 1.0)

        # 4. Format output matching `image_unstained` contract
        if is_numpy:
            hwc = out_01[0].permute(1, 2, 0).numpy()
            if np_dtype == np.uint8:
                return np.clip(np.round(hwc * 255.0), 0.0, 255.0).astype(np.uint8)
            if np_dtype == np.uint16:
                return np.clip(np.round(hwc * 65535.0), 0.0, 65535.0).astype(np.uint16)
            if input_was_m11:
                return (hwc * 2.0 - 1.0).astype(np_dtype)
            return hwc.astype(np_dtype)

        out_t = (out_01 * 2.0 - 1.0) if input_was_m11 else out_01
        out_t = out_t.to(orig_device)
        return out_t.squeeze(0) if was_3d_tensor else out_t
    finally:
        if isinstance(model, nn.Module) and was_training:
            model.train()


@torch.no_grad()
def stream_infer_wsi_tiff(
    model: Any,
    input_tiff_path: Union[str, Path],
    output_tiff_path: Union[str, Path],
    tile_size: int = 1024,
    overlap: int = 128,
    model_range: str = "[-1,1]",
    pad_multiple: int = 32,
    scratch_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Stream tiled cosine-blended WSI inference using disk-backed `np.memmap` (AGENTS.md Invariant 3).

    Never allocates full-slide float32 buffers in RAM; temporary memmaps reside strictly
    inside `WORKSPACE_ROOT` (never `/tmp`, complying with Rule #29) and are unlinked on exit.
    """
    in_p = contained_path(WORKSPACE_ROOT, input_tiff_path)
    out_p = contained_path(WORKSPACE_ROOT, output_tiff_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    base_scratch = (
        contained_path(WORKSPACE_ROOT, scratch_dir)
        if scratch_dir is not None
        else out_p.parent
    )
    base_scratch.mkdir(parents=True, exist_ok=True)

    # Map source TIFF without monolithic RAM copy when memory-mappable
    try:
        src_view = tifffile.memmap(str(in_p), mode="r")
    except Exception:
        src_view = tifffile.imread(str(in_p))

    if src_view.ndim == 2:
        h, w = src_view.shape
        is_gray = True
    else:
        h, w = int(src_view.shape[0]), int(src_view.shape[1])
        is_gray = False
    src_scale = 65535.0 if src_view.dtype == np.uint16 else 255.0

    tile_h = min(tile_size, h)
    tile_w = min(tile_size, w)
    y_starts = compute_tile_starts(h, tile_h, min(overlap, max(0, tile_h - 1)))
    x_starts = compute_tile_starts(w, tile_w, min(overlap, max(0, tile_w - 1)))

    was_training = False
    if isinstance(model, nn.Module):
        was_training = model.training
        model.eval()
        try:
            net_device = torch.device(device) if device is not None else next(model.parameters()).device
        except StopIteration:
            net_device = torch.device("cpu")
    else:
        net_device = torch.device(device) if device is not None else torch.device("cpu")

    accepted_kw = _inspect_model_kwargs(model)

    try:
        with tempfile.TemporaryDirectory(prefix=".vs_wsi_mmap_", dir=str(base_scratch)) as tmp_d:
            tmp_root = Path(tmp_d)
            acc_mm = np.memmap(tmp_root / "accum.f32", dtype=np.float32, mode="w+", shape=(h, w, 3))
            wgt_mm = np.memmap(tmp_root / "weight.f32", dtype=np.float32, mode="w+", shape=(h, w, 1))
            out_mm = np.memmap(tmp_root / "out.u8", dtype=np.uint8, mode="w+", shape=(h, w, 3))

            for yi, y0 in enumerate(y_starts):
                y1 = y0 + tile_h
                for xi, x0 in enumerate(x_starts):
                    x1 = x0 + tile_w
                    raw_patch = np.asarray(src_view[y0:y1, x0:x1])
                    if is_gray:
                        raw_patch = np.repeat(raw_patch[..., None], 3, axis=2)
                    else:
                        raw_patch = raw_patch[:, :, :3]
                    patch_01 = np.clip(raw_patch.astype(np.float32) / src_scale, 0.0, 1.0)
                    x_tile_m11 = (
                        torch.from_numpy(np.ascontiguousarray(patch_01.transpose(2, 0, 1)))
                        .unsqueeze(0)
                        .to(net_device)
                        * 2.0
                        - 1.0
                    )

                    pred_01 = _invoke_model_tile(
                        model,
                        x_tile_m11,
                        accepted_kwargs=accepted_kw,
                        model_range=model_range,
                        pad_multiple=pad_multiple,
                    )[0].permute(1, 2, 0).cpu().numpy()

                    w2d = (
                        build_2d_cosine_window(
                            tile_h, tile_w, y_starts, x_starts, yi, xi, device=torch.device("cpu")
                        )[0, 0]
                        .numpy()[..., None]
                    )
                    acc_mm[y0:y1, x0:x1, :] += pred_01 * w2d
                    wgt_mm[y0:y1, x0:x1, :] += w2d

            # Normalize strip-by-strip into uint8 memmap and write tiled BigTIFF
            strip_h = 256
            for sy in range(0, h, strip_h):
                ey = min(h, sy + strip_h)
                norm_strip = acc_mm[sy:ey] / np.maximum(wgt_mm[sy:ey], 1e-6)
                out_mm[sy:ey] = np.clip(np.round(norm_strip * 255.0), 0.0, 255.0).astype(np.uint8)

            out_mm.flush()
            bigtiff_flag = (h * w * 3) >= (2 * 1024 * 1024 * 1024)
            tw_out = 256 if (h >= 256 and w >= 256) else None
            tifffile.imwrite(
                str(out_p),
                out_mm,
                bigtiff=bigtiff_flag,
                photometric="rgb",
                tile=(tw_out, tw_out) if tw_out else None,
                compression="deflate",
            )

        return {
            "input_path": str(in_p),
            "output_path": str(out_p),
            "shape_hwc": [h, w, 3],
            "num_tiles": len(y_starts) * len(x_starts),
            "bigtiff": bigtiff_flag,
        }
    finally:
        if isinstance(model, nn.Module) and was_training:
            model.train()

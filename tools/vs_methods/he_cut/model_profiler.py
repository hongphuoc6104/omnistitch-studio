"""CLAIM-2024 / Nature BME Compute Profiler & Zero-RCE Safe Weights Utility for HE-CUT.

Provides two production-critical capabilities with zero third-party profiler dependencies
(pure PyTorch + stdlib):

1. **Exact Analytic Compute, Footprint & Latency Profiler** (:func:`profile_model_compute`,
   :func:`profile_fleet`):
   - Counts exact ``trainable_params``, ``frozen_params``, ``total_params``, and
     ``deployed_params`` (via ``.deploy_fuse()`` when supported, e.g. ``RepAttoHE`` and
     ``MicroHEWebGPU``).
   - Computes exact multiply-accumulate operations (``MACs``; ``FLOPs = 2 * MACs``) across
     ``Conv2d``, ``ConvTranspose2d``, ``Linear``, ``BlurPool``, and
     ``FrequencyGatedDeGritStem`` binomial filters via forward hooks at a small memory-safe
     reference tile, then analytically scales to:
       - ``GMACs @ 384x384`` (standard tile),
       - ``TFLOPs @ 4K (3840x2160)`` (4K FOV),
       - ``TFLOPs @ 51.84 MP SR (9600x5400)`` (full 2.5x SR output from 4K 4X input, or
         51.84 MP 10X mosaic for 1:1 models)
     with zero gigapixel RAM allocation (``AGENTS.md`` Invariant #3).
   - Reports FP32/FP16 parameter footprints, optional on-disk ``.pth`` / ``.onnx`` sizes,
     calibrated inference latency (median/p90 ms), and CLAIM-2024 Markdown tables.
2. **Zero-RCE Safe Weights Delivery** (:func:`export_safe_state_dict`,
   :func:`verify_safe_weights_manifest`, :func:`load_safe_state_dict`,
   :func:`load_safe_model`):
   - Strips arbitrary Python objects, optimizer states, RNG blobs, and Parameter subclasses
     into a pure ``dict[str, torch.Tensor]`` file paired with a JSON-primitive
     ``*.manifest.json`` SHA-256 sidecar.
   - Enforces streaming ``1 MiB`` SHA-256 verification (constant-time ``hmac.compare_digest``)
     BEFORE invoking ``torch.load(..., weights_only=True)`` with **ZERO fallback** to
     unsafe ``weights_only=False`` unpickling (eliminates pickle RCE in clinical deployment).

Usage:
    python3 -m tools.vs_methods.he_cut.model_profiler --out-json /tmp/fleet_profile.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .distill_realtime import MicroHEWebGPU, RepAttoHE, _BaseEdgeStudent, build_student
from .networks import BlurPool, ResnetGenerator
from .sr_net import (
    ConvNeXtLIIFSR25xGenerator,
    FrequencyGatedDeGritStem,
    RRDBSR25xGenerator,
    ResnetSR25xGenerator,
    build_sr_generator,
)

SAFE_WEIGHTS_SCHEMA = "ctup_safe_weights_v1"
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming SHA-256 chunks (Invariant #3)

SUPPORTED_FLEET_ARCHS: Tuple[str, ...] = (
    "resnet_he_cut",
    "convnext_liif_25x",
    "rrdb_25x",
    "resnet_ps",
    "repatto_he",
    "micro_webgpu",
)


# =============================================================================
# 1. Exact Hook-Based MAC / FLOP & Parameter Counter (Zero External Deps)
# =============================================================================
def count_model_parameters(model: nn.Module) -> Dict[str, int]:
    """Return exact trainable, frozen, total, and post-``deploy_fuse`` deployed param counts."""
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    frozen = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    total = trainable + frozen
    deployed = total
    if hasattr(model, "deploy_fuse") and callable(getattr(model, "deploy_fuse")):
        fused = copy.deepcopy(model).cpu().eval()
        fused.deploy_fuse()
        deployed = sum(int(p.numel()) for p in fused.parameters())
    return {
        "trainable_params": int(trainable),
        "frozen_params": int(frozen),
        "total_params": int(total),
        "deployed_params": int(deployed),
    }


def _extract_primary_tensor(obj: Any) -> Optional[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], torch.Tensor):
        return obj[0]
    return None


@torch.no_grad()
def measure_macs_at_shape(
    model: nn.Module,
    input_hw: Tuple[int, int],
    *,
    device: Optional[Union[str, torch.device]] = None,
    use_deployed: bool = True,
) -> Dict[str, Any]:
    """Measure exact per-image MACs & FLOPs (``2 * MACs``) at ``(1, 3, H, W)`` via forward hooks."""
    h, w = int(input_hw[0]), int(input_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"input_hw must be positive, got {input_hw}")

    net = copy.deepcopy(model).eval()
    if use_deployed and hasattr(net, "deploy_fuse") and callable(getattr(net, "deploy_fuse")):
        net.deploy_fuse()

    if device is None:
        p = next(net.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
    else:
        dev = torch.device(device)
    net = net.to(dev)

    macs_conv_linear = 0
    macs_fixed_filter = 0
    layer_counts: Dict[str, int] = {}
    hooks: List[Any] = []

    def _hook_conv2d(mod: nn.Conv2d, _inp: Any, out: Any) -> None:
        nonlocal macs_conv_linear
        t_out = _extract_primary_tensor(out)
        if t_out is None or t_out.ndim != 4:
            return
        b, c_out, oh, ow = t_out.shape
        kh, kw = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        c_in_per_grp = int(mod.in_channels) // max(1, int(mod.groups))
        macs = int(b) * int(c_out) * int(oh) * int(ow) * c_in_per_grp * int(kh) * int(kw)
        macs_conv_linear += macs
        layer_counts["Conv2d"] = layer_counts.get("Conv2d", 0) + 1

    def _hook_conv_t2d(mod: nn.ConvTranspose2d, inp: Any, _out: Any) -> None:
        nonlocal macs_conv_linear
        t_in = _extract_primary_tensor(inp)
        if t_in is None or t_in.ndim != 4:
            return
        b, c_in, ih, iw = t_in.shape
        kh, kw = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
        c_out_per_grp = int(mod.out_channels) // max(1, int(mod.groups))
        macs = int(b) * int(c_in) * int(ih) * int(iw) * c_out_per_grp * int(kh) * int(kw)
        macs_conv_linear += macs
        layer_counts["ConvTranspose2d"] = layer_counts.get("ConvTranspose2d", 0) + 1

    def _hook_linear(mod: nn.Linear, inp: Any, _out: Any) -> None:
        nonlocal macs_conv_linear
        t_in = _extract_primary_tensor(inp)
        if t_in is None or t_in.ndim < 2:
            return
        batch_elems = 1
        for dim in t_in.shape[:-1]:
            batch_elems *= int(dim)
        macs = batch_elems * int(mod.in_features) * int(mod.out_features)
        macs_conv_linear += macs
        layer_counts["Linear"] = layer_counts.get("Linear", 0) + 1

    def _hook_blurpool(mod: BlurPool, _inp: Any, out: Any) -> None:
        nonlocal macs_fixed_filter
        t_out = _extract_primary_tensor(out)
        if t_out is None or t_out.ndim != 4:
            return
        b, c, oh, ow = t_out.shape
        macs_fixed_filter += int(b) * int(c) * int(oh) * int(ow) * 9
        layer_counts["BlurPool"] = layer_counts.get("BlurPool", 0) + 1

    def _hook_degrit_stem(mod: FrequencyGatedDeGritStem, _inp: Any, out: Any) -> None:
        nonlocal macs_fixed_filter
        t_out = _extract_primary_tensor(out)
        if t_out is None or t_out.ndim != 4:
            return
        b, c, oh, ow = t_out.shape
        # Accounts for the fixed 3x3 depthwise binomial filter F.conv2d inside forward()
        macs_fixed_filter += int(b) * int(c) * int(oh) * int(ow) * 9
        layer_counts["DeGritBinomial"] = layer_counts.get("DeGritBinomial", 0) + 1

    for mod in net.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_hook_conv2d))
        elif isinstance(mod, nn.ConvTranspose2d):
            hooks.append(mod.register_forward_hook(_hook_conv_t2d))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_hook_linear))
        elif isinstance(mod, BlurPool):
            hooks.append(mod.register_forward_hook(_hook_blurpool))
        elif isinstance(mod, FrequencyGatedDeGritStem):
            hooks.append(mod.register_forward_hook(_hook_degrit_stem))

    x = torch.zeros((1, 3, h, w), device=dev, dtype=torch.float32)
    try:
        y = net(x)
    finally:
        for hk in hooks:
            hk.remove()

    t_y = _extract_primary_tensor(y)
    out_hw = (int(t_y.shape[-2]), int(t_y.shape[-1])) if (t_y is not None and t_y.ndim == 4) else (h, w)
    total_macs = int(macs_conv_linear + macs_fixed_filter)
    return {
        "input_hw": [h, w],
        "output_hw": [out_hw[0], out_hw[1]],
        "scale_x": round(float(out_hw[1]) / float(w), 4),
        "scale_y": round(float(out_hw[0]) / float(h), 4),
        "total_macs": total_macs,
        "conv_linear_macs": int(macs_conv_linear),
        "fixed_filter_macs": int(macs_fixed_filter),
        "gmacs": round(float(total_macs) / 1e9, 6),
        "gflops": round(float(2 * total_macs) / 1e9, 6),
        "macs_per_input_px": float(total_macs) / float(h * w),
        "layer_counts": layer_counts,
    }


@torch.no_grad()
def benchmark_inference_latency(
    model: nn.Module,
    input_hw: Tuple[int, int] = (384, 384),
    *,
    device: Optional[Union[str, torch.device]] = None,
    warmup: int = 2,
    runs: int = 5,
    fp16: bool = False,
    use_deployed: bool = True,
) -> Dict[str, Any]:
    """Measure calibrated single-tile wall-clock latency (median / p90 ms & throughput FPS)."""
    net = copy.deepcopy(model).eval()
    if use_deployed and hasattr(net, "deploy_fuse") and callable(getattr(net, "deploy_fuse")):
        net.deploy_fuse()
    dev = torch.device(device) if device is not None else torch.device("cpu")
    dtype = torch.float16 if bool(fp16) else torch.float32
    net = net.to(device=dev, dtype=dtype)
    x = torch.randn((1, 3, int(input_hw[0]), int(input_hw[1])), device=dev, dtype=dtype).clamp(-1.0, 1.0)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    for _ in range(max(0, int(warmup))):
        _ = net(x)
    _sync()

    times_ms: List[float] = []
    for _ in range(max(1, int(runs))):
        t0 = time.perf_counter()
        _ = net(x)
        _sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    mid = len(times_sorted) // 2
    med_ms = (
        times_sorted[mid]
        if (len(times_sorted) % 2 == 1)
        else 0.5 * (times_sorted[mid - 1] + times_sorted[mid])
    )
    p90_idx = min(len(times_sorted) - 1, int(math.ceil(0.90 * len(times_sorted))) - 1)
    p90_ms = times_sorted[max(0, p90_idx)]
    return {
        "device": str(dev),
        "dtype": "fp16" if bool(fp16) else "fp32",
        "bench_hw": [int(input_hw[0]), int(input_hw[1])],
        "median_ms": round(float(med_ms), 3),
        "p90_ms": round(float(p90_ms), 3),
        "fps": round(1000.0 / max(float(med_ms), 1e-6), 2),
    }


def profile_model_compute(
    model: nn.Module,
    *,
    name: str = "model",
    ref_hw: Optional[Tuple[int, int]] = None,
    device: Optional[Union[str, torch.device]] = None,
    measure_latency: bool = False,
    latency_hw: Tuple[int, int] = (384, 384),
    latency_runs: int = 3,
    ckpt_path: Optional[Union[str, Path]] = None,
    onnx_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute complete CLAIM-2024 / Nature BME compute, memory, footprint & scaling profile.

    Analytically extrapolates exact MACs measured at a memory-safe reference resolution to:
      - ``gmacs_384x384`` (384x384 input tile),
      - ``tflops_4k_3840x2160`` (3840x2160 4K output FOV: 3840x2160 input for 1:1 models;
        1536x864 input -> 3840x2160 output for 2.5x SR models),
      - ``tflops_51_84mp_sr`` (3840x2160 4X input -> 9600x5400 51.84 MP SR output for 2.5x SR;
        9600x5400 full 51.84 MP mosaic for 1:1 models).
    """
    params = count_model_parameters(model)
    scale = float(getattr(model, "scale", 1.0))
    # Default reference tile divisible by 8 (and by 4 for 2.5x SR so exact fractional scale holds)
    if ref_hw is None:
        eff_ref_hw = (128, 128) if scale > 1.0 else (128, 128)
    else:
        eff_ref_hw = (int(ref_hw[0]), int(ref_hw[1]))

    mac_info = measure_macs_at_shape(model, eff_ref_hw, device=device, use_deployed=True)
    macs_per_in_px = float(mac_info["macs_per_input_px"])
    out_scale = max(float(mac_info["scale_x"]), 1e-6)

    # 1) Exact GMACs at 384x384 input tile (and native 160x160->400x400 SR training tile)
    macs_384 = macs_per_in_px * float(384 * 384)
    gmacs_384 = macs_384 / 1e9
    gflops_384 = (2.0 * macs_384) / 1e9

    # 2) Exact TFLOPs for 4K (3840x2160) FOV:
    #    - 1:1 model: 3840x2160 input -> 3840x2160 output (8.2944 MP)
    #    - 2.5x SR model: 1536x864 input -> 3840x2160 output (4K output FOV)
    in_px_for_4k_out = float(3840 * 2160) / (out_scale * out_scale)
    tflops_4k_out = (2.0 * macs_per_in_px * in_px_for_4k_out) / 1e12
    # Also exact TFLOPs for 4K (3840x2160) INPUT (which for 2.5x SR yields 9600x5400 = 51.84 MP!)
    tflops_4k_in = (2.0 * macs_per_in_px * float(3840 * 2160)) / 1e12
    # Exact TFLOPs for 51.84 MP (9600x5400) output:
    #    - 2.5x SR model: 3840x2160 input -> 9600x5400 output (== tflops_4k_in!)
    #    - 1:1 model: 9600x5400 mosaic input -> 9600x5400 output
    in_px_for_51_84mp_out = float(9600 * 5400) / (out_scale * out_scale)
    tflops_51_84mp = (2.0 * macs_per_in_px * in_px_for_51_84mp_out) / 1e12

    deployed_p = params["deployed_params"]
    profile: Dict[str, Any] = {
        "name": str(name),
        "class_name": type(model).__name__,
        "scale": round(out_scale, 4),
        "has_frozen_4x_base": bool(getattr(model, "frozen_4x_base", None) is not None),
        **params,
        "fp32_weight_mb": round(float(deployed_p * 4) / (1024.0 * 1024.0), 4),
        "fp16_weight_mb": round(float(deployed_p * 2) / (1024.0 * 1024.0), 4),
        "fp16_weight_kb": round(float(deployed_p * 2) / 1024.0, 2),
        "ref_hw": mac_info["input_hw"],
        "ref_out_hw": mac_info["output_hw"],
        "macs_per_input_px": round(macs_per_in_px, 2),
        "gmacs_384x384": round(gmacs_384, 4),
        "gflops_384x384": round(gflops_384, 4),
        "tflops_4k_3840x2160": round(tflops_4k_in if out_scale <= 1.05 else tflops_4k_out, 4),
        "tflops_51_84mp_sr": round(tflops_51_84mp, 4),
        "layer_counts": mac_info["layer_counts"],
    }

    if ckpt_path is not None and Path(ckpt_path).is_file():
        profile["ckpt_file_mb"] = round(Path(ckpt_path).stat().st_size / (1024.0 * 1024.0), 4)
    if onnx_path is not None and Path(onnx_path).is_file():
        profile["onnx_file_mb"] = round(Path(onnx_path).stat().st_size / (1024.0 * 1024.0), 4)

    if measure_latency:
        profile["latency"] = benchmark_inference_latency(
            model,
            input_hw=latency_hw,
            device=device,
            warmup=1,
            runs=max(1, int(latency_runs)),
            use_deployed=True,
        )
    return profile


def build_standard_fleet_models(
    *,
    include_two_stage_base: bool = True,
    ngf: int = 64,
    sr_n_blocks: int = 8,
) -> Dict[str, nn.Module]:
    """Instantiate all 6 CTU_P canonical generator/SR/student architectures for fleet profiling."""
    base_4x = ResnetGenerator(ngf=ngf, n_blocks=9, antialias=True).eval()

    convnext_sr = ConvNeXtLIIFSR25xGenerator(ngf=ngf, n_blocks=sr_n_blocks, scale=2.5, use_base_head=True).eval()
    rrdb_sr = RRDBSR25xGenerator(ngf=ngf, n_blocks=sr_n_blocks, scale=2.5, use_base_head=True).eval()
    resnet_ps_sr = ResnetSR25xGenerator(ngf=ngf, n_blocks=9, antialias=True, scale=2.5, use_base_head=True).eval()

    if include_two_stage_base:
        convnext_sr.attach_frozen_4x_base(copy.deepcopy(base_4x))
        rrdb_sr.attach_frozen_4x_base(copy.deepcopy(base_4x))

    return {
        "ResNetGenerator (4X/10X)": base_4x,
        "ConvNeXt-LIIF-2.5x (Two-Stage)": convnext_sr,
        "RRDB-2.5x (Two-Stage)": rrdb_sr,
        "ResNet-PS-2.5x": resnet_ps_sr,
        "RepAttoHE (Edge)": RepAttoHE().eval(),
        "MicroHEWebGPU (Browser)": MicroHEWebGPU().eval(),
    }


def profile_fleet(
    *,
    models: Optional[Dict[str, nn.Module]] = None,
    ref_hw: Tuple[int, int] = (128, 128),
    device: Optional[Union[str, torch.device]] = None,
    measure_latency: bool = False,
    latency_hw: Tuple[int, int] = (128, 128),
    latency_runs: int = 3,
    include_two_stage_base: bool = True,
) -> List[Dict[str, Any]]:
    """Profile the complete HE-CUT model fleet and return CLAIM-2024 structured records."""
    fleet = (
        build_standard_fleet_models(include_two_stage_base=include_two_stage_base)
        if models is None
        else models
    )
    results: List[Dict[str, Any]] = []
    for name, net in fleet.items():
        results.append(
            profile_model_compute(
                net,
                name=name,
                ref_hw=ref_hw,
                device=device,
                measure_latency=measure_latency,
                latency_hw=latency_hw,
                latency_runs=latency_runs,
            )
        )
    return results


def format_fleet_markdown_table(profiles: Sequence[Dict[str, Any]]) -> str:
    """Format fleet profiles into a publication-ready CLAIM-2024 / Nature BME Markdown table."""
    lines = [
        "| Model Architecture | Scale | Trainable Params | Deployed Params | FP16 Size | GMACs @ 384×384 | TFLOPs @ 4K (3840×2160) | TFLOPs @ 51.84 MP (9600×5400) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in profiles:
        tp_m = f"{p['trainable_params'] / 1e6:.3f}M"
        dp_m = f"{p['deployed_params'] / 1e6:.3f}M"
        fp16_str = (
            f"{p['fp16_weight_kb']:.1f} KB"
            if p["fp16_weight_mb"] < 1.0
            else f"{p['fp16_weight_mb']:.2f} MB"
        )
        lines.append(
            f"| {p['name']} | {p['scale']:.1f}× | {tp_m} | {dp_m} | {fp16_str} "
            f"| {p['gmacs_384x384']:.2f} | {p['tflops_4k_3840x2160']:.3f} | {p['tflops_51_84mp_sr']:.3f} |"
        )
    return "\n".join(lines)


# =============================================================================
# 2. Zero-RCE Safe Weight Export, SHA-256 Manifest Verification & Strict Load
# =============================================================================
def compute_file_sha256(path: Union[str, Path], chunk_bytes: int = _HASH_CHUNK_BYTES) -> Tuple[str, int]:
    """Compute SHA-256 hex digest and exact byte size in streaming ``1 MiB`` chunks."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Weight file not found: {p}")
    h = hashlib.sha256()
    total = 0
    with open(p, "rb") as f:
        while True:
            chunk = f.read(int(chunk_bytes))
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def default_manifest_path(weights_path: Union[str, Path]) -> Path:
    p = Path(weights_path)
    return p.with_name(p.name + ".manifest.json")


def _validate_json_primitives(obj: Any, path: str = "metadata") -> Any:
    """Recursively enforce strictly JSON-primitive metadata (zero Python objects/classes)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in {path}: {obj}")
        return obj
    if isinstance(obj, (list, tuple)):
        return [_validate_json_primitives(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Non-string key in {path}: {type(k).__name__}")
            out[k] = _validate_json_primitives(v, f"{path}.{k}")
        return out
    raise TypeError(f"Unsupported non-primitive metadata type at {path}: {type(obj).__name__}")


def _infer_model_metadata(model: nn.Module) -> Dict[str, Any]:
    if isinstance(model, _BaseEdgeStudent):
        return {
            "arch": model.arch_name,
            "is_fused": bool(model.is_fused),
            "gate_mode": str(getattr(model, "gate_mode", "glu")),
            "act_clamp": float(getattr(model, "act_clamp", 32.0)),
            "bn_eps": float(getattr(model, "bn_eps", 1e-3)),
        }
    if isinstance(model, ResnetGenerator):
        return {
            "arch": "resnet_he_cut",
            "ngf": int(model.ngf),
            "n_blocks": int(model.n_blocks),
            "antialias": bool(model.antialias),
        }
    if isinstance(model, (ResnetSR25xGenerator, RRDBSR25xGenerator, ConvNeXtLIIFSR25xGenerator)):
        meta: Dict[str, Any] = {
            "arch": str(model.sr_arch),
            "ngf": int(model.ngf),
            "n_blocks": int(model.n_blocks),
            "scale": float(model.scale),
            "use_base_head": bool(model.use_base_head),
        }
        if isinstance(model, ResnetSR25xGenerator):
            meta["antialias"] = bool(model.antialias)
        if isinstance(model, RRDBSR25xGenerator):
            meta["growth_ch"] = int(model.growth_ch)
        frozen_base = getattr(model, "frozen_4x_base", None)
        if isinstance(frozen_base, ResnetGenerator):
            meta["has_frozen_4x_base"] = True
            meta["base_ngf"] = int(frozen_base.ngf)
            meta["base_n_blocks"] = int(frozen_base.n_blocks)
            meta["base_antialias"] = bool(frozen_base.antialias)
        else:
            meta["has_frozen_4x_base"] = False
        return meta
    return {"arch": type(model).__name__}


def _extract_raw_state_dict(
    src: Union[nn.Module, Dict[str, Any], str, Path],
    *,
    state_key: Optional[str] = None,
    allow_legacy_pickle_convert: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Extract raw tensor dictionary + inferred primitive metadata for safe export."""
    inferred_meta: Dict[str, Any] = {}
    if isinstance(src, nn.Module):
        inferred_meta = _infer_model_metadata(src)
        return src.state_dict(), inferred_meta

    payload: Any = src
    if isinstance(src, (str, Path)):
        src_p = Path(src)
        if not src_p.is_file():
            raise FileNotFoundError(f"Source checkpoint not found: {src_p}")
        try:
            payload = torch.load(str(src_p), map_location="cpu", weights_only=True)
        except Exception:
            if not allow_legacy_pickle_convert:
                raise
            # Explicit offline migration path ONLY during export_safe_state_dict conversion
            payload = torch.load(str(src_p), map_location="cpu", weights_only=False)

    if not isinstance(payload, dict):
        raise TypeError(f"Expected nn.Module or dict checkpoint, got {type(payload).__name__}")

    # Copy strictly primitive top-level metadata fields if present
    for k in ("arch", "sr_arch", "mag", "is_fused", "gate_mode", "act_clamp", "bn_eps", "it", "scale"):
        if k in payload and isinstance(payload[k], (bool, int, float, str)):
            inferred_meta[k] = payload[k]

    cand_keys = [state_key] if state_key else []
    cand_keys += ["G_ema", "student_ema", "G", "student", "state_dict"]
    for ck in cand_keys:
        if ck and ck in payload and isinstance(payload[ck], dict):
            return payload[ck], inferred_meta
    return payload, inferred_meta


def export_safe_state_dict(
    src_or_model: Union[nn.Module, Dict[str, Any], str, Path],
    dst_path: Union[str, Path],
    *,
    metadata: Optional[Dict[str, Any]] = None,
    manifest_path: Optional[Union[str, Path]] = None,
    state_key: Optional[str] = None,
    fp16: bool = False,
    check_finite: bool = True,
    deploy_fuse_if_supported: bool = False,
    allow_legacy_pickle_convert: bool = True,
) -> Dict[str, Any]:
    """Export pure-tensor Zero-RCE weights loadable strictly via ``torch.load(..., weights_only=True)``.

    Strips all non-tensor Python objects, optimizer/RNG state, and Parameter subclasses, writes
    atomically, computes a streaming SHA-256 digest, and writes a JSON-primitive manifest sidecar.
    """
    src_obj: Any = src_or_model
    if deploy_fuse_if_supported and isinstance(src_obj, nn.Module) and hasattr(src_obj, "deploy_fuse"):
        src_obj = copy.deepcopy(src_obj).cpu().eval()
        src_obj.deploy_fuse()

    raw_sd, inferred_meta = _extract_raw_state_dict(
        src_obj,
        state_key=state_key,
        allow_legacy_pickle_convert=allow_legacy_pickle_convert,
    )

    clean_sd: Dict[str, torch.Tensor] = {}
    num_params = 0
    for k, v in raw_sd.items():
        if not isinstance(k, str):
            raise TypeError(f"Non-string state_dict key: {type(k).__name__}")
        if not isinstance(v, torch.Tensor):
            continue
        # Convert nn.Parameter / subclass -> plain contiguous CPU torch.Tensor
        t = torch.empty_like(v.detach(), device="cpu").copy_(v.detach().cpu()).contiguous()
        if t.is_floating_point():
            if check_finite and not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite values detected in tensor {k!r}")
            if fp16:
                t = t.to(dtype=torch.float16)
        clean_sd[k] = t
        num_params += int(t.numel())

    if not clean_sd:
        raise ValueError("No valid torch.Tensor entries found to export")

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(dst.name + ".tmp")
    torch.save(clean_sd, str(tmp_dst))
    os.replace(tmp_dst, dst)

    # Immediately self-verify strict weights_only=True loadability before publishing manifest
    _ = torch.load(str(dst), map_location="cpu", weights_only=True)

    sha256_hex, size_bytes = compute_file_sha256(dst)
    merged_meta = dict(inferred_meta)
    if metadata:
        merged_meta.update(metadata)
    safe_meta = _validate_json_primitives(merged_meta, "metadata")

    manifest: Dict[str, Any] = {
        "schema": SAFE_WEIGHTS_SCHEMA,
        "filename": dst.name,
        "sha256": sha256_hex,
        "size_bytes": int(size_bytes),
        "dtype": "fp16" if bool(fp16) else "native",
        "num_tensors": len(clean_sd),
        "num_params": int(num_params),
        "metadata": safe_meta,
    }

    mpath = default_manifest_path(dst) if manifest_path is None else Path(manifest_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = mpath.with_name(mpath.name + ".tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_m, mpath)
    return manifest


def verify_safe_weights_manifest(
    weights_path: Union[str, Path],
    manifest_path: Optional[Union[str, Path]] = None,
    *,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify exact file size and constant-time SHA-256 digest before touching ``torch.load``."""
    wp = Path(weights_path)
    if not wp.is_file():
        raise FileNotFoundError(f"Safe weights file not found: {wp}")

    actual_sha, actual_size = compute_file_sha256(wp)

    if expected_sha256 is not None:
        exp = str(expected_sha256).strip().lower()
        if not hmac.compare_digest(actual_sha.lower(), exp):
            raise ValueError(
                f"SHA-256 verification failed for {wp.name}: expected {exp[:16]}..., got {actual_sha[:16]}..."
            )

    mp = default_manifest_path(wp) if manifest_path is None else Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Safe weights manifest not found: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != SAFE_WEIGHTS_SCHEMA:
        raise ValueError(f"Invalid safe weights manifest schema in {mp}")

    exp_size = int(manifest.get("size_bytes", -1))
    if exp_size != actual_size:
        raise ValueError(
            f"Size mismatch for {wp.name}: manifest expects {exp_size} bytes, actual {actual_size} bytes"
        )
    exp_sha = str(manifest.get("sha256", "")).strip().lower()
    if len(exp_sha) != 64 or not hmac.compare_digest(actual_sha.lower(), exp_sha):
        raise ValueError(
            f"SHA-256 mismatch for {wp.name}: manifest expects {exp_sha[:16]}..., actual {actual_sha[:16]}..."
        )
    return manifest


def load_safe_state_dict(
    weights_path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
    manifest_path: Optional[Union[str, Path]] = None,
    require_manifest: bool = True,
    expected_sha256: Optional[str] = None,
    check_finite: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load pure-tensor weights with Zero-RCE guarantee (SHA-256 check + strict ``weights_only=True``).

    NEVER falls back to ``weights_only=False``. Any pickle gadget or non-tensor payload is
    deterministically rejected before execution.
    """
    wp = Path(weights_path)
    manifest: Dict[str, Any] = {}
    if require_manifest or manifest_path is not None:
        manifest = verify_safe_weights_manifest(wp, manifest_path=manifest_path, expected_sha256=expected_sha256)
    elif expected_sha256 is not None:
        actual_sha, _ = compute_file_sha256(wp)
        if not hmac.compare_digest(actual_sha.lower(), str(expected_sha256).strip().lower()):
            raise ValueError(f"SHA-256 mismatch for {wp.name}")

    dev = torch.device(device)
    # STRICT ZERO-RCE: weights_only=True ONLY — never fallback to weights_only=False!
    loaded = torch.load(str(wp), map_location=dev, weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected pure tensor dict in {wp.name}, got {type(loaded).__name__}")

    clean: Dict[str, torch.Tensor] = {}
    for k, v in loaded.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise TypeError(
                f"Rejected non-tensor entry {k!r} ({type(v).__name__}) in safe weights {wp.name}"
            )
        if check_finite and v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Non-finite values in safe weights tensor {k!r}")
        clean[k] = v

    if manifest and int(manifest.get("num_tensors", len(clean))) != len(clean):
        raise ValueError(
            f"Tensor count mismatch in {wp.name}: manifest={manifest.get('num_tensors')}, loaded={len(clean)}"
        )
    return clean, manifest


def load_safe_model(
    weights_path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
    manifest_path: Optional[Union[str, Path]] = None,
    expected_sha256: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Instantiate & strictly load any CTU_P generator/SR/student from Zero-RCE safe weights + manifest."""
    sd, manifest = load_safe_state_dict(
        weights_path,
        device=device,
        manifest_path=manifest_path,
        require_manifest=True,
        expected_sha256=expected_sha256,
    )
    meta = manifest.get("metadata") or {}
    arch = str(meta.get("arch", "")).strip().lower()
    dev = torch.device(device)

    if arch in ("repatto_he", "micro_webgpu"):
        net: nn.Module = build_student(
            arch,
            gate_mode=str(meta.get("gate_mode", "glu")),
            act_clamp=float(meta.get("act_clamp", 32.0)),
            bn_eps=float(meta.get("bn_eps", 1e-3)),
        )
        if bool(meta.get("is_fused", False)):
            net.deploy_fuse()
    elif arch in ("resnet_he_cut", "resnetgenerator"):
        net = ResnetGenerator(
            ngf=int(meta.get("ngf", 64)),
            n_blocks=int(meta.get("n_blocks", 9)),
            antialias=bool(meta.get("antialias", True)),
        )
    elif arch in ("resnet_ps", "rrdb_25x", "convnext_liif_25x"):
        sr_net = build_sr_generator(
            arch,
            ngf=int(meta.get("ngf", 64)),
            n_blocks=int(meta.get("n_blocks", 8 if arch != "resnet_ps" else 9)),
            antialias=bool(meta.get("antialias", True)),
            scale=float(meta.get("scale", 2.5)),
            use_base_head=bool(meta.get("use_base_head", True)),
            growth_ch=(int(meta["growth_ch"]) if "growth_ch" in meta else None),
        )
        if bool(meta.get("has_frozen_4x_base", False)) and hasattr(sr_net, "attach_frozen_4x_base"):
            base = ResnetGenerator(
                ngf=int(meta.get("base_ngf", 64)),
                n_blocks=int(meta.get("base_n_blocks", 9)),
                antialias=bool(meta.get("base_antialias", True)),
            )
            sr_net.attach_frozen_4x_base(base)
        net = sr_net
    else:
        raise ValueError(f"Unsupported arch in safe manifest metadata: {arch!r}")

    net = net.to(dev)
    # Match model floating-point dtype if weights were exported as FP16
    if manifest.get("dtype") == "fp16":
        net = net.half()
    net.load_state_dict(sd, strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, manifest


# =============================================================================
# 3. CLI Entrypoint (Fleet CLAIM-2024 Profiling & Safe-Weight Conversion)
# =============================================================================
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HE-CUT CLAIM-2024 Compute Profiler & Zero-RCE Safe Weight Converter")
    ap.add_argument("--ref-hw", type=int, default=128, help="Square reference input size for analytic MAC hooks")
    ap.add_argument("--measure-latency", type=int, default=0, help="Benchmark latency (1=yes, 0=skip)")
    ap.add_argument("--latency-hw", type=int, default=128)
    ap.add_argument("--latency-runs", type=int, default=3)
    ap.add_argument("--out-json", default="", help="Optional output JSON path for fleet profile")
    ap.add_argument("--out-md", default="", help="Optional output Markdown table path")
    ap.add_argument("--convert-ckpt", default="", help="Optional legacy checkpoint path to export as Zero-RCE safe weights")
    ap.add_argument("--safe-out", default="", help="Destination safe weights path when --convert-ckpt is set")
    ap.add_argument("--fp16", type=int, default=0, help="Export safe weights in FP16 (1/0)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    if a.convert_ckpt:
        if not a.safe_out:
            raise ValueError("--safe-out is required when --convert-ckpt is set")
        manifest = export_safe_state_dict(a.convert_ckpt, a.safe_out, fp16=bool(a.fp16))
        print(json.dumps(manifest, indent=2), flush=True)
        return

    profiles = profile_fleet(
        ref_hw=(int(a.ref_hw), int(a.ref_hw)),
        measure_latency=bool(a.measure_latency),
        latency_hw=(int(a.latency_hw), int(a.latency_hw)),
        latency_runs=int(a.latency_runs),
    )
    md = format_fleet_markdown_table(profiles)
    print(md, flush=True)
    if a.out_json:
        p = Path(a.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    if a.out_md:
        p = Path(a.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

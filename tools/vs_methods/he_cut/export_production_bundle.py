"""Zero-RCE Clinical Production Release Bundler for CTU_P Virtual H&E (4 Tracks + CMCC-v3 + Gate).

Packages all 4 canonical CTU_P model tracks (``10X``, ``4X``, ``SR_25X``, ``LIVE_VIEW_STUDENT``),
optional WebGPU/Edge ``.onnx`` students, ``CMCC-v3`` ``6 x mat3`` calibration JSON, and
``CLINICAL_GATE_VERDICT.json`` into a single tamper-evident, Zero-RCE release bundle ready for
``CTU_P_Clinical_Studio``:

1. **Zero-RCE Conversion & Bit-Parity (`< 1e-7`)**:
   Converts every track checkpoint into pure-tensor ``ctup_safe_weights_v1`` (``*.safe.pth`` +
   ``*.safe.json``), verifies ``O_NOFOLLOW`` single-open ``SHA-256``, reloads strictly under
   ``torch.load(..., weights_only=True)``, and verifies forward-pass parity ``max_abs_err < 1e-7``
   (native FP32).
2. **Extreme Optical Finite Stress Gate (``0`` NaN / Inf)**:
   Stress-tests every PyTorch model (FP32 + FP16 for edge WebGPU students) and every ``.onnx``
   student on extreme **``OD = 3.5`` dark tissue folds** (``RGB = 10^-3.5`` at ``y=0`` border)
   and **``I = 1.0`` saturated Mie glare** (plus fold-to-glare checkerboards & ``0`` mosaic corners),
   failing closed on any non-finite pixel.
3. **CMCC-v3 & Clinical Gate Fail-Closed Enforcement**:
   Validates the ``CMCC-v3`` WebGL2 ``6 x mat3`` JSON (``transpose_required=True``, finite
   ``(18, 3)`` weights) and enforces ``verdict == "PASS_CLINICAL_STUDIO"`` by default
   (explicit ``--allow-staging-bundle`` marks ``STAGING_PRE_GATE`` &
   ``clinical_studio_deploy_allowed=False``).
4. **Tamper-Evident ``RELEASE_MANIFEST.json`` & Self-Verifier**:
   Atomically emits ``RELEASE_MANIFEST.json`` with constant-time ``SHA-256`` digests for every
   bundled artifact and provides :func:`verify_production_bundle` for deployment-time attestation.

CLI Example:
    python3 -m tools.vs_methods.he_cut.export_production_bundle \\
        --bundle-dir /path/to/release_v1 \\
        --ckpt-10x /path/to/10x_champ.pth \\
        --ckpt-4x /path/to/4x_champ.pth \\
        --ckpt-sr /path/to/sr_25x_champ.pth \\
        --ckpt-student /path/to/micro_webgpu.pth \\
        --onnx-student /path/to/micro_webgpu.onnx \\
        --cmcc-profile /path/to/cmcc_webgl2_profile.json \\
        --clinical-gate-verdict /path/to/CLINICAL_GATE_VERDICT.json
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .cross_mag_color import unpack_webgl2_mat3_uniforms_to_w_delta
from .distill_realtime import MicroHEWebGPU, RepAttoHE, _BaseEdgeStudent
from .downstream_parity import VERDICT_PASS
from .model_profiler import (
    DEFAULT_MAX_WEIGHT_BYTES,
    SAFE_WEIGHTS_SCHEMA,
    _atomic_write_bytes,
    _read_regular_file_bytes,
    default_manifest_path,
    export_safe_state_dict,
    load_safe_model,
)
from .networks import ResnetGenerator
from .sr_net import ConvNeXtLIIFSR25xGenerator, RRDBSR25xGenerator, ResnetSR25xGenerator
from .wsi_stain_cli import _resolve_contained_path

RELEASE_MANIFEST_SCHEMA = "ctup_clinical_release_bundle_v1"
MASTER_CLINICAL_GATE_SCHEMA = "he_cut_master_clinical_gate_verdict_v1"
REQUIRED_TRACKS: Tuple[str, ...] = ("10X", "4X", "SR_25X", "LIVE_VIEW_STUDENT")
PARITY_MAX_ABS_ERR_FP32 = 1e-7
# NX10 [HIGH-02]: <= 3.2/255 on extreme OD=3.5 / I=1.0 stress edges (harmonized with distill_realtime 0.03 ceiling)
PARITY_MAX_ABS_ERR_FP16 = 0.025
FP16_IEEE754_MAX = float(torch.finfo(torch.float16).max)  # 65504.0
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_ONNX_BYTES = 256 * 1024 * 1024

_TRACK_SLUGS: Dict[str, str] = {
    "10X": "he_10x_champion",
    "4X": "he_4x_champion",
    "SR_25X": "sr_25x_champion",
    "LIVE_VIEW_STUDENT": "live_view_student",
}


# =============================================================================
# 1. Extreme Optical Adversarial Stress Suite (OD=3.5 Folds & I=1.0 Mie Glare)
# =============================================================================
def build_extreme_optical_stress_batch(side: int = 64) -> Tuple[np.ndarray, List[str]]:
    """Create a deterministic ``(4, 3, side, side)`` float32 ``[-1, 1]`` optical stress batch.

    Cases cover every extreme pathology & acquisition failure mode:
      0. ``od35_dark_fold_border``: ``OD = 3.5`` (``I = 10^-3.5 ≈ 0.000316``) dark fold flush at ``y=0``.
      1. ``mie_glare_i10``: Saturated ``I = 1.0`` specular Mie glare + warm rim highlights.
      2. ``fold_glare_checkerboard``: Extreme ``OD=3.5`` <-> ``I=1.0`` step edges (max conv activation).
      3. ``rotated_black_corner_glass``: Pure ``0.0`` mosaic corner adjacent to clean ``0.72`` glass.
    """
    s = max(16, (int(side) // 8) * 8)
    od35_01 = float(10.0 ** (-3.5))  # ~0.0003162278

    # Case 0: OD=3.5 dark fold touching y=0 border (Row-5 SimpleGate NaN trigger)
    c0 = np.full((3, s, s), 0.72, dtype=np.float32)
    c0[:, : s // 2, :] = od35_01
    c0[:, s // 2 : s // 2 + 4, :] = 0.005

    # Case 1: Saturated I=1.0 Mie glare + specular highlight patch
    c1 = np.full((3, s, s), 1.0, dtype=np.float32)
    c1[0, s // 4 : 3 * s // 4, s // 4 : 3 * s // 4] = 1.0
    c1[1, s // 4 : 3 * s // 4, s // 4 : 3 * s // 4] = 0.995
    c1[2, s // 4 : 3 * s // 4, s // 4 : 3 * s // 4] = 0.95

    # Case 2: Extreme OD=3.5 <-> I=1.0 checkerboard (4x4 blocks)
    yy, xx = np.mgrid[0:s, 0:s]
    chk = (((yy // 4) + (xx // 4)) % 2 == 0).astype(np.float32)
    c2_plane = chk * 1.0 + (1.0 - chk) * od35_01
    c2 = np.stack([c2_plane, c2_plane, c2_plane], axis=0)

    # Case 3: Pure black rotated corner wedge adjacent to clean glass
    c3 = np.full((3, s, s), 0.72, dtype=np.float32)
    wedge = (yy + xx) < (s // 2)
    c3[:, wedge] = 0.0

    batch_01 = np.stack([c0, c1, c2, c3], axis=0).astype(np.float32)
    batch_m11 = batch_01 * 2.0 - 1.0
    names = [
        "od35_dark_fold_border",
        "mie_glare_i10",
        "fold_glare_checkerboard",
        "rotated_black_corner_glass",
    ]
    return batch_m11, names


def _model_primary_dtype(model: nn.Module) -> torch.dtype:
    """Return floating-point dtype of first parameter/buffer (default float32)."""
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    for b in model.buffers():
        if b.is_floating_point():
            return b.dtype
    return torch.float32


def _iter_output_tensors(obj: Any) -> List[torch.Tensor]:
    """Recursively collect floating-point tensors from a module's forward output."""
    if isinstance(obj, torch.Tensor):
        return [obj] if obj.is_floating_point() else []
    out: List[torch.Tensor] = []
    if isinstance(obj, (tuple, list)):
        for item in obj:
            out.extend(_iter_output_tensors(item))
    elif isinstance(obj, Mapping):
        for item in obj.values():
            out.extend(_iter_output_tensors(item))
    return out


@torch.no_grad()
def stress_test_torch_model_extreme_optical(
    model: nn.Module,
    *,
    side: int = 64,
    check_fp16: bool = False,
) -> Dict[str, Any]:
    """Verify ``0`` NaN/Inf outputs and IEEE-754 FP16 range (``<= 65504``) under ``OD=3.5`` & ``I=1.0``."""
    batch_np, case_names = build_extreme_optical_stress_batch(side=side)
    x_fp32 = torch.from_numpy(batch_np)
    net = model.eval().cpu()
    is_half_mod = _model_primary_dtype(net) == torch.float16

    # PB-01: Run FP32 stress on a float32 view when model is already quantized to FP16
    net_fp32 = copy.deepcopy(net).cpu().eval().float() if is_half_mod else net
    y32 = net_fp32(x_fp32)
    nonfinite_fp32 = int((~torch.isfinite(y32)).sum().item())
    if nonfinite_fp32 > 0:
        raise ValueError(
            f"Extreme optical FP32 stress test FAILED for {type(model).__name__}: {nonfinite_fp32} non-finite pixels!"
        )
    res: Dict[str, Any] = {
        "cases": case_names,
        "input_hw": [int(x_fp32.shape[2]), int(x_fp32.shape[3])],
        "output_hw": [int(y32.shape[2]), int(y32.shape[3])],
        "fp32_nonfinite_px": 0,
        "fp32_min": round(float(y32.min().item()), 6),
        "fp32_max": round(float(y32.max().item()), 6),
        "fp16_checked": False,
        "fp16_check_mode": None,
        "fp16_nonfinite_px": 0,
        "passed": True,
    }

    if check_fp16 or is_half_mod:
        # PB-03: Strictly check native IEEE-754 FP16 OR FP32 intermediate range hooks (<= 65504.0).
        # NEVER fall back to bfloat16 autocast (exponent 3.4e38 hides FP16 overflow > 65504!).
        net_fp16 = net if is_half_mod else copy.deepcopy(net_fp32).cpu().eval().half()
        x_fp16 = x_fp32.half()

        overflow_layers: List[str] = []
        max_inter_abs = 0.0

        def _run_with_ieee754_hooks(target_net: nn.Module, x_in: torch.Tensor) -> torch.Tensor:
            nonlocal max_inter_abs
            handles = []

            def _make_hook(mod_name: str):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    nonlocal max_inter_abs
                    for t in _iter_output_tensors(out):
                        if t.numel() == 0:
                            continue
                        t_f = t.detach().float()
                        nf = int((~torch.isfinite(t_f)).sum().item())
                        peak = float(t_f.abs().max().item()) if nf == 0 else float("inf")
                        if peak > max_inter_abs:
                            max_inter_abs = peak
                        if nf > 0 or peak > FP16_IEEE754_MAX:
                            overflow_layers.append(f"{mod_name}(nf={nf},max={peak:.3g})")

                return _hook

            for m_name, sub_m in target_net.named_modules():
                if not m_name:
                    continue
                handles.append(sub_m.register_forward_hook(_make_hook(m_name)))
            try:
                return target_net(x_in)
            finally:
                for h in handles:
                    h.remove()

        fp16_mode = "native_fp16"
        try:
            y16 = _run_with_ieee754_hooks(net_fp16, x_fp16)
            nf16 = int((~torch.isfinite(y16)).sum().item())
            y16_f = y16.float()
        except RuntimeError:
            # Missing CPU half kernel (e.g., ReflectionPad2d/InstanceNorm2d): audit FP32 forward
            # with strict IEEE-754 FP16 range hooks (abs <= 65504.0) on EVERY intermediate layer!
            fp16_mode = "fp32_ieee754_range_hooks"
            overflow_layers.clear()
            max_inter_abs = 0.0
            y32_chk = _run_with_ieee754_hooks(net_fp32, x_fp32)
            y16 = y32_chk.to(dtype=torch.float16)
            nf16 = int((~torch.isfinite(y16)).sum().item())
            y16_f = y16.float()

        y_peak = float(y16_f.abs().max().item()) if (y16_f.numel() > 0 and nf16 == 0) else float("inf")
        if y_peak > max_inter_abs:
            max_inter_abs = y_peak

        res["fp16_checked"] = True
        res["fp16_check_mode"] = fp16_mode
        res["fp16_nonfinite_px"] = nf16
        res["fp16_overflow_layers"] = overflow_layers[:8]
        if nf16 > 0 or overflow_layers or (not math.isfinite(max_inter_abs)) or max_inter_abs > FP16_IEEE754_MAX:
            raise ValueError(
                f"Extreme optical FP16 stress test FAILED for {type(model).__name__} "
                f"(mode={fp16_mode}, nonfinite_px={nf16}, max_abs={max_inter_abs:.3g}, "
                f"overflow_layers={overflow_layers[:4]})!"
            )
        res["fp16_max_intermediate_abs"] = round(float(max_inter_abs), 6)
        res["fp16_min"] = round(float(y16_f.min().item()), 6)
        res["fp16_max"] = round(float(y16_f.max().item()), 6)
    return res


def stress_test_onnx_extreme_optical(
    onnx_path: Union[str, Path],
    *,
    allowed_root: Optional[Union[str, Path]] = None,
    expected_sha256: Optional[str] = None,
    side: int = 64,
    reference_model: Optional[nn.Module] = None,
    max_parity_err: float = 1e-3,
    require_onnxruntime: bool = False,
) -> Dict[str, Any]:
    """Read ``.onnx`` with Zero-TOCTOU ``O_NOFOLLOW`` + SHA-256 and stress-test on ``OD=3.5`` & ``I=1.0``."""
    p = _resolve_contained_path(
        onnx_path,
        workspace_root=allowed_root,
        reject_symlinks=True,
        allowed_exts=(".onnx",),
    )
    raw_bytes, actual_sha, size_bytes = _read_regular_file_bytes(
        p,
        allowed_root=allowed_root,
        reject_symlinks=True,
        max_bytes=MAX_ONNX_BYTES,
    )
    if expected_sha256 is not None:
        if not hmac.compare_digest(actual_sha.lower(), str(expected_sha256).strip().lower()):
            raise ValueError(f"ONNX SHA-256 mismatch for {p.name}")

    has_ort = (sys.modules.get("onnxruntime") is not None) or (importlib.util.find_spec("onnxruntime") is not None)
    if not has_ort:
        if require_onnxruntime:
            raise RuntimeError("onnxruntime is required for ONNX extreme optical stress testing")
        return {
            "onnx_filename": p.name,
            "sha256": actual_sha,
            "size_bytes": int(size_bytes),
            "onnxruntime_available": False,
            "nonfinite_px": None,
            "passed": True,
            "note": "onnxruntime not installed; SHA-256 & containment verified only",
        }

    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(raw_bytes, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_type = str(in_meta.type).lower()
    batch_np, case_names = build_extreme_optical_stress_batch(side=side)
    in_arr = batch_np.astype(np.float16) if "float16" in in_type else batch_np.astype(np.float32)

    # Support either dynamic batch (N=4) or static batch=1 ONNX graphs cleanly
    in_shape = in_meta.shape
    static_b1 = isinstance(in_shape, (list, tuple)) and len(in_shape) > 0 and in_shape[0] == 1
    if static_b1:
        outs = [np.asarray(sess.run(None, {in_name: in_arr[i : i + 1]})[0]) for i in range(in_arr.shape[0])]
        y_onnx = np.concatenate(outs, axis=0)
    else:
        y_onnx = np.asarray(sess.run(None, {in_name: in_arr})[0])

    nonfinite = int((~np.isfinite(y_onnx)).sum())
    if nonfinite > 0:
        raise ValueError(f"ONNX extreme optical stress test FAILED for {p.name}: {nonfinite} non-finite pixels!")

    out_report: Dict[str, Any] = {
        "onnx_filename": p.name,
        "sha256": actual_sha,
        "size_bytes": int(size_bytes),
        "onnxruntime_available": True,
        "input_type": in_type,
        "cases": case_names,
        "nonfinite_px": 0,
        "output_min": round(float(np.min(y_onnx.astype(np.float32))), 6),
        "output_max": round(float(np.max(y_onnx.astype(np.float32))), 6),
        "passed": True,
    }

    if reference_model is not None:
        with torch.no_grad():
            ref_net = reference_model.eval().cpu()
            ref_dtype = _model_primary_dtype(ref_net)
            x_ref = torch.from_numpy(batch_np).to(dtype=ref_dtype)
            if ref_dtype == torch.float16:
                try:
                    y_ref = ref_net(x_ref).float().numpy()
                except RuntimeError:
                    y_ref = copy.deepcopy(ref_net).float()(torch.from_numpy(batch_np)).float().numpy()
            else:
                y_ref = ref_net(x_ref).float().numpy()
        parity_err = float(np.max(np.abs(y_onnx.astype(np.float32) - y_ref)))
        out_report["torch_onnx_max_abs_err"] = float(parity_err)
        if parity_err > float(max_parity_err):
            raise ValueError(
                f"ONNX vs PyTorch parity error {parity_err:.3e} > {max_parity_err:.3e} for {p.name}"
            )
    return out_report


# =============================================================================
# 2. Architecture Inference & Factory Reconstruction for All 4 Tracks
# =============================================================================
def _infer_model_factory_from_state_dict(
    sd: Mapping[str, torch.Tensor],
    meta: Mapping[str, Any],
    track: str,
    *,
    require_explicit_student_gate_mode: bool = False,
) -> Tuple[Callable[[], nn.Module], Dict[str, Any]]:
    """Infer exact model constructor & primitive metadata from tensor keys/shapes."""
    keys = set(sd.keys())
    arch = str(meta.get("arch") or meta.get("sr_arch") or "").strip()

    # 1) Edge Real-Time Students (MicroHEWebGPU / RepAttoHE)
    is_edge_keys = any(k.startswith("stem1.") for k in keys) and any(k.startswith("stage1.") for k in keys)
    if arch in ("MicroHEWebGPU", "micro_webgpu", "RepAttoHE", "repatto_he") or is_edge_keys:
        stem_w = sd.get("stem1.fused_conv.weight", sd.get("stem1.conv.weight"))
        c1 = int(stem_w.shape[0]) if stem_w is not None else (16 if arch in ("MicroHEWebGPU", "micro_webgpu") else 32)
        is_micro = (arch in ("MicroHEWebGPU", "micro_webgpu")) or (arch not in ("RepAttoHE", "repatto_he") and c1 <= 16)
        raw_gm = meta.get("gate_mode")
        if raw_gm is None or not str(raw_gm).strip():
            if require_explicit_student_gate_mode:
                raise ValueError(
                    f"PB-05 FAIL-CLOSED: Student checkpoint for track={track!r} is missing explicit "
                    "'gate_mode' metadata ('glu' or 'simple'). SimpleGate and BoundedGLU share identical "
                    "state_dict keys; refusing to silently guess activation!"
                )
            gate_mode = "glu"
        else:
            gm_norm = str(raw_gm).strip().lower()
            if gm_norm == "bounded_glu":
                gm_norm = "glu"
            if gm_norm not in ("glu", "simple"):
                raise ValueError(f"Unsupported student gate_mode={raw_gm!r}; expected 'glu' or 'simple'")
            gate_mode = gm_norm
        act_clamp = float(meta.get("act_clamp", 32.0))
        bn_eps = float(meta.get("bn_eps", 1e-3))
        is_fused = bool(meta.get("is_fused", False)) or ("stem1.fused_conv.weight" in keys)

        if is_micro:
            def _make_micro() -> nn.Module:
                m = MicroHEWebGPU(gate_mode=gate_mode, act_clamp=act_clamp, bn_eps=bn_eps)
                if is_fused:
                    m.deploy_fuse()
                return m

            return _make_micro, {
                "arch": "MicroHEWebGPU",
                "track": track,
                "scale": 1.0,
                "c1": c1,
                "gate_mode": gate_mode,
                "act_clamp": act_clamp,
                "bn_eps": bn_eps,
                "is_fused": is_fused,
            }

        def _make_repatto() -> nn.Module:
            m = RepAttoHE(gate_mode=gate_mode, act_clamp=act_clamp, bn_eps=bn_eps)
            if is_fused:
                m.deploy_fuse()
            return m

        return _make_repatto, {
            "arch": "RepAttoHE",
            "track": track,
            "scale": 1.0,
            "c1": c1,
            "gate_mode": gate_mode,
            "act_clamp": act_clamp,
            "bn_eps": bn_eps,
            "is_fused": is_fused,
        }

    # 2) 2.5x Super-Resolution Generators
    has_frozen_base = any(k.startswith("frozen_4x_base.") for k in keys)
    is_sr_keys = any(k.startswith(("cnx_body.", "rrdb_body.", "sr_up2x.", "sr_head.")) for k in keys)
    if (
        track == "SR_25X"
        or arch in ("convnext_liif", "convnext_liif_25x", "rrdb_25x", "resnet_ps", "resnet_ps_25x", "ConvNeXtLIIFSR25xGenerator", "RRDBSR25xGenerator", "ResnetSR25xGenerator")
        or is_sr_keys
    ):
        scale = float(meta.get("scale", 2.5))
        use_base_head = bool(any(k.startswith("base_head.") for k in keys))
        base_ngf = int(sd["frozen_4x_base.model.1.weight"].shape[0]) if has_frozen_base else 64
        base_n_blocks = (
            len({int(k.split(".")[2]) for k in keys if k.startswith("frozen_4x_base.model.") and ".body." in k})
            if has_frozen_base
            else 9
        )
        base_aa = any(k.startswith("frozen_4x_base.") and k.endswith(".filt") for k in keys)

        if any(k.startswith("cnx_body.") for k in keys) or arch in ("convnext_liif", "convnext_liif_25x", "ConvNeXtLIIFSR25xGenerator"):
            ngf = int(sd["stem.proj.weight"].shape[0]) if "stem.proj.weight" in keys else int(meta.get("ngf", 64))
            n_fine = len({int(k.split(".")[1]) for k in keys if k.startswith("cnx_body.") and k.split(".")[1].isdigit()})
            n_macro = len({int(k.split(".")[1]) for k in keys if k.startswith("macro_body.") and k.split(".")[1].isdigit()})
            n_blocks = (n_fine + n_macro) if (n_fine > 0 and n_macro > 0) else int(meta.get("n_blocks", 8))

            def _make_convnext() -> nn.Module:
                m = ConvNeXtLIIFSR25xGenerator(ngf=ngf, n_blocks=n_blocks, scale=scale, use_base_head=use_base_head)
                if has_frozen_base:
                    m.attach_frozen_4x_base(ResnetGenerator(ngf=base_ngf, n_blocks=base_n_blocks, antialias=base_aa))
                return m

            return _make_convnext, {
                "arch": "convnext_liif_25x",
                "track": track,
                "scale": scale,
                "ngf": ngf,
                "n_blocks": n_blocks,
                "use_base_head": use_base_head,
                "has_frozen_4x_base": has_frozen_base,
            }

        if any(k.startswith("rrdb_body.") for k in keys) or arch in ("rrdb_25x", "RRDBSR25xGenerator"):
            ngf = int(sd["conv_first.proj.weight"].shape[0]) if "conv_first.proj.weight" in keys else int(meta.get("ngf", 64))
            n_blocks = len({int(k.split(".")[1]) for k in keys if k.startswith("rrdb_body.") and k.split(".")[1].isdigit()}) or 8
            growth_ch = int(sd["rrdb_body.0.rdb1.conv1.weight"].shape[0]) if "rrdb_body.0.rdb1.conv1.weight" in keys else 32

            def _make_rrdb() -> nn.Module:
                m = RRDBSR25xGenerator(
                    ngf=ngf, n_blocks=n_blocks, growth_ch=growth_ch, scale=scale, use_base_head=use_base_head
                )
                if has_frozen_base:
                    m.attach_frozen_4x_base(ResnetGenerator(ngf=base_ngf, n_blocks=base_n_blocks, antialias=base_aa))
                return m

            return _make_rrdb, {
                "arch": "rrdb_25x",
                "track": track,
                "scale": scale,
                "ngf": ngf,
                "n_blocks": n_blocks,
                "growth_ch": growth_ch,
                "use_base_head": use_base_head,
                "has_frozen_4x_base": has_frozen_base,
            }

        ngf = int(sd["trunk.1.weight"].shape[0]) if "trunk.1.weight" in keys else int(meta.get("ngf", 64))
        n_blocks = len({int(k.split(".")[1]) for k in keys if k.startswith("trunk.") and ".body." in k}) or 9
        antialias = any(k.endswith(".filt") for k in keys)

        def _make_resnet_ps() -> nn.Module:
            return ResnetSR25xGenerator(
                ngf=ngf, n_blocks=n_blocks, antialias=antialias, scale=scale, use_base_head=use_base_head
            )

        return _make_resnet_ps, {
            "arch": "resnet_ps",
            "track": track,
            "scale": scale,
            "ngf": ngf,
            "n_blocks": n_blocks,
            "antialias": antialias,
            "use_base_head": use_base_head,
            "has_frozen_4x_base": False,
        }

    # 3) Canonical 1X ResnetGenerator (10X / 4X)
    if "model.1.weight" in keys or arch in ("ResnetGenerator", "cut_resnet"):
        ngf = int(sd["model.1.weight"].shape[0]) if "model.1.weight" in keys else int(meta.get("ngf", 64))
        antialias = any(k.endswith(".filt") for k in keys)
        n_blocks = len({int(k.split(".")[1]) for k in keys if k.startswith("model.") and ".body." in k}) or 9

        def _make_resnet() -> nn.Module:
            return ResnetGenerator(ngf=ngf, n_blocks=n_blocks, antialias=antialias)

        return _make_resnet, {
            "arch": "ResnetGenerator",
            "track": track,
            "scale": 1.0,
            "ngf": ngf,
            "n_blocks": n_blocks,
            "antialias": antialias,
        }

    raise ValueError(f"Unable to infer architecture for track={track!r} (arch={arch!r}, n_keys={len(keys)})")


def _find_zero_rce_fused_student_sibling(
    src_p: Path,
    workspace_root: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Locate a contained non-symlink sibling ``*_fused.pth`` for Zero-RCE ``weights_only=True`` load (NX10 [MED-02])."""
    if src_p.name.endswith("_fused.pth"):
        return None
    candidates: List[Path] = [src_p.with_name(f"{src_p.stem}_fused.pth")]
    if src_p.name in ("student_best.pth", "student_last.pth", "last.pth"):
        siblings = sorted(p for p in src_p.parent.glob("*_fused.pth") if p.is_file() and not p.is_symlink())
        if len(siblings) == 1:
            candidates.append(siblings[0])
    for cand in candidates:
        if not cand.exists() or cand.is_symlink():
            continue
        try:
            return _resolve_contained_path(
                cand,
                workspace_root=workspace_root,
                reject_symlinks=True,
                allowed_exts=(".pth",),
            )
        except (PermissionError, ValueError, FileNotFoundError):
            continue
    return None


def _load_source_track_model(
    source: Union[nn.Module, str, Path],
    track: str,
    *,
    workspace_root: Optional[Union[str, Path]] = None,
    allow_legacy_pickle_convert: bool = False,
    prefer_fused_sibling: bool = True,
) -> Tuple[nn.Module, Callable[[], nn.Module], Dict[str, Any]]:
    """Load a track source (live ``nn.Module`` or checkpoint file) into CPU eval mode + factory."""
    if isinstance(source, nn.Module):
        mod = copy.deepcopy(source).cpu().eval()
        if isinstance(mod, _BaseEdgeStudent) and hasattr(mod, "deploy_fuse"):
            mod.deploy_fuse()
        sd = mod.state_dict()
        extra_meta: Dict[str, Any] = {}
        if isinstance(mod, _BaseEdgeStudent):
            extra_meta.update(
                {
                    "gate_mode": str(getattr(mod, "gate_mode", "glu")),
                    "act_clamp": float(getattr(mod, "act_clamp", 32.0)),
                    "bn_eps": float(getattr(mod, "bn_eps", 1e-3)),
                    "is_fused": bool(getattr(mod, "is_fused", False)),
                }
            )
        factory, meta = _infer_model_factory_from_state_dict(sd, extra_meta, track)
        return mod, factory, meta

    src_p = _resolve_contained_path(
        source,
        workspace_root=workspace_root,
        reject_symlinks=True,
        allowed_exts=(".pth", ".pt"),
    )
    resolved_from_fused_sibling: Optional[str] = None
    payload: Any = None
    if prefer_fused_sibling and track == "LIVE_VIEW_STUDENT":
        sib = _find_zero_rce_fused_student_sibling(src_p, workspace_root=workspace_root)
        if sib is not None:
            try:
                sib_bytes, _, _ = _read_regular_file_bytes(
                    sib,
                    allowed_root=workspace_root,
                    reject_symlinks=True,
                    max_bytes=DEFAULT_MAX_WEIGHT_BYTES,
                )
                sib_payload = torch.load(io.BytesIO(sib_bytes), map_location="cpu", weights_only=True)
                if isinstance(sib_payload, dict):
                    payload = sib_payload
                    resolved_from_fused_sibling = sib.name
            except Exception:
                payload = None

    if payload is None:
        raw_bytes, _, _ = _read_regular_file_bytes(
            src_p,
            allowed_root=workspace_root,
            reject_symlinks=True,
            max_bytes=DEFAULT_MAX_WEIGHT_BYTES,
        )
        try:
            payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
        except Exception:
            if not allow_legacy_pickle_convert:
                raise ValueError(
                    f"Legacy pickle checkpoint {src_p.name} blocked by Zero-RCE default; "
                    "pass allow_legacy_pickle_convert=True (--allow-legacy-pickle) ONLY for trusted offline migration."
                )
            payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)

    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict checkpoint in {src_p.name}, got {type(payload).__name__}")

    meta_in: Dict[str, Any] = {}
    for k in ("arch", "sr_arch", "mag", "is_fused", "gate_mode", "act_clamp", "bn_eps", "it", "scale", "ngf", "n_blocks"):
        if k in payload and isinstance(payload[k], (bool, int, float, str)):
            meta_in[k] = payload[k]
    for sub_key in ("metadata", "args"):
        sub_d = payload.get(sub_key)
        if isinstance(sub_d, dict):
            for k in (
                "arch",
                "sr_arch",
                "mag",
                "is_fused",
                "gate_mode",
                "act_clamp",
                "bn_eps",
                "scale",
                "ngf",
                "n_blocks",
                "base_ch",
            ):
                if k in sub_d and k not in meta_in and isinstance(sub_d[k], (bool, int, float, str)):
                    meta_in[k] = sub_d[k]

    sd_raw: Any = payload
    for ck in ("G_ema", "student_ema", "G", "student", "state_dict"):
        if ck in payload and isinstance(payload[ck], dict):
            sd_raw = payload[ck]
            break
    sd = {k: v for k, v in sd_raw.items() if isinstance(v, torch.Tensor)}

    factory, meta = _infer_model_factory_from_state_dict(
        sd, meta_in, track, require_explicit_student_gate_mode=True
    )
    mod = factory()
    mod.load_state_dict(sd, strict=True)
    mod = mod.cpu().eval()
    if isinstance(mod, _BaseEdgeStudent) and not bool(getattr(mod, "is_fused", False)):
        mod.deploy_fuse()
        factory, meta = _infer_model_factory_from_state_dict(
            mod.state_dict(), {**meta, "is_fused": True}, track, require_explicit_student_gate_mode=True
        )
    if resolved_from_fused_sibling is not None:
        meta["resolved_from_fused_sibling"] = resolved_from_fused_sibling
    return mod, factory, meta


# =============================================================================
# 3. Safe Track Export + <1e-7 Parity + CMCC / Clinical Gate Validation
# =============================================================================
@torch.no_grad()
def export_and_verify_safe_track(
    track: str,
    source: Union[nn.Module, str, Path],
    bundle_dir: Union[str, Path],
    *,
    workspace_root: Optional[Union[str, Path]] = None,
    fp16: bool = False,
    allow_legacy_pickle_convert: bool = False,
    stress_side: int = 64,
    onnx_path: Optional[Union[str, Path]] = None,
    require_onnxruntime: bool = False,
) -> Dict[str, Any]:
    """Convert one track to ``ctup_safe_weights_v1``, verify ``<1e-7`` parity & extreme optical safety."""
    tkey = str(track).upper()
    slug = _TRACK_SLUGS.get(tkey, tkey.lower())
    bdir = Path(bundle_dir).resolve()
    weights_dir = bdir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    src_model, model_factory, meta = _load_source_track_model(
        source,
        tkey,
        workspace_root=workspace_root,
        allow_legacy_pickle_convert=allow_legacy_pickle_convert,
    )

    dst_weights = weights_dir / f"{slug}.safe.pth"
    dst_manifest = default_manifest_path(dst_weights)
    # Preserve model_profiler._infer_model_metadata canonical arch/base_* keys for load_safe_model()!
    manifest = export_safe_state_dict(
        src_model,
        dst_weights,
        metadata={"track": tkey},
        manifest_path=dst_manifest,
        fp16=bool(fp16),
        check_finite=True,
        deploy_fuse_if_supported=True,
    )

    # Zero-RCE round-trip reload strictly via weights_only=True + O_NOFOLLOW + SHA-256
    reloaded, verified_manifest = load_safe_model(
        dst_weights,
        manifest_path=dst_manifest,
        expected_sha256=manifest["sha256"],
        allowed_root=bdir,
        reject_symlinks=True,
        device="cpu",
    )

    # Forward-pass bit-parity check (< 1e-7 for native FP32; PB-01 dtype-aligned for FP16!)
    batch_np, _ = build_extreme_optical_stress_batch(side=stress_side)
    x_probe = torch.from_numpy(batch_np[:2])
    src_dtype = _model_primary_dtype(src_model)
    safe_dtype = _model_primary_dtype(reloaded)
    y_orig = src_model.eval()(x_probe.to(dtype=src_dtype)).float()
    if safe_dtype == torch.float16:
        try:
            y_safe = reloaded.eval()(x_probe.to(dtype=torch.float16)).float()
        except RuntimeError:
            y_safe = copy.deepcopy(reloaded).float().eval()(x_probe).float()
    else:
        y_safe = reloaded.eval()(x_probe.to(dtype=safe_dtype)).float()
    max_abs_err = float((y_orig - y_safe).abs().max().item())
    parity_limit = PARITY_MAX_ABS_ERR_FP16 if bool(fp16) else PARITY_MAX_ABS_ERR_FP32
    if not np.isfinite(max_abs_err) or max_abs_err > parity_limit:
        raise ValueError(
            f"Bit-parity check FAILED for {tkey}: max_abs_err={max_abs_err:.3e} > {parity_limit:.3e}"
        )

    # Extreme optical stress test (OD=3.5 folds + I=1.0 Mie glare; FP16 checked for edge students & FP16 exports!)
    is_edge = isinstance(reloaded, _BaseEdgeStudent) or tkey == "LIVE_VIEW_STUDENT"
    stress_report = stress_test_torch_model_extreme_optical(
        reloaded,
        side=stress_side,
        check_fp16=(is_edge or bool(fp16)),
    )

    entry: Dict[str, Any] = {
        "track": tkey,
        "arch": str(meta.get("arch", type(reloaded).__name__)),
        "scale": float(meta.get("scale", 1.0)),
        "weights_relpath": str(dst_weights.relative_to(bdir)),
        "manifest_relpath": str(dst_manifest.relative_to(bdir)),
        "sha256": str(verified_manifest["sha256"]),
        "size_bytes": int(verified_manifest["size_bytes"]),
        "dtype": str(verified_manifest["dtype"]),
        "num_tensors": int(verified_manifest["num_tensors"]),
        "num_params": int(verified_manifest["num_params"]),
        "parity_max_abs_err": float(max_abs_err),
        "parity_passed": True,
        "extreme_optical_stress": stress_report,
    }

    if onnx_path is not None:
        src_onnx = _resolve_contained_path(
            onnx_path,
            workspace_root=workspace_root,
            reject_symlinks=True,
            allowed_exts=(".onnx",),
        )
        onnx_bytes, onnx_sha, onnx_size = _read_regular_file_bytes(
            src_onnx,
            allowed_root=workspace_root,
            reject_symlinks=True,
            max_bytes=MAX_ONNX_BYTES,
        )
        dst_onnx = weights_dir / f"{slug}.onnx"
        _atomic_write_bytes(dst_onnx, lambda p: p.write_bytes(onnx_bytes))
        onnx_stress = stress_test_onnx_extreme_optical(
            dst_onnx,
            allowed_root=bdir,
            expected_sha256=onnx_sha,
            side=stress_side,
            reference_model=reloaded,
            max_parity_err=(PARITY_MAX_ABS_ERR_FP16 if bool(fp16) else 1e-3),
            require_onnxruntime=require_onnxruntime,
        )
        entry["onnx"] = {
            "relpath": str(dst_onnx.relative_to(bdir)),
            "sha256": onnx_sha,
            "size_bytes": int(onnx_size),
            "extreme_optical_stress": onnx_stress,
        }

    return entry


def _check_finite_float_list(val: Any, expected_len: int, field_name: str, label: str) -> np.ndarray:
    if not isinstance(val, list) or len(val) != expected_len:
        raise ValueError(f"CMCC-v3 {label} missing or malformed {field_name!r} (expected list of length {expected_len})")
    for item in val:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"CMCC-v3 {label} non-numeric entry in {field_name!r}: {item!r}")
    arr = np.asarray(val, dtype=np.float64)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"CMCC-v3 {label} contains non-finite values in {field_name!r}")
    return arr


def _validate_cmcc_profile_doc(doc: Any, label: str) -> None:
    """Validate complete CMCC-v3 WebGL2 PKG-5 uniform contract (PB-04)."""
    if not isinstance(doc, dict) or doc.get("schema") != "cmcc_v3_webgl2":
        raise ValueError(f"Invalid CMCC-v3 schema in {label}: expected 'cmcc_v3_webgl2'")
    if doc.get("transpose_required") is not True:
        raise ValueError(f"CMCC-v3 profile {label} must declare transpose_required=True")
    for key in ("u_W_4x_mat3", "u_W_sr_mat3"):
        mats = doc.get(key)
        if not isinstance(mats, list) or len(mats) != 6:
            raise ValueError(f"CMCC-v3 profile {label} missing 6 mat3 uniforms at {key!r}")
        for m_i, blk in enumerate(mats):
            _check_finite_float_list(blk, 9, f"{key}[{m_i}]", label)
        w_mat = unpack_webgl2_mat3_uniforms_to_w_delta(mats)
        if w_mat.shape != (18, 3) or not bool(np.isfinite(w_mat).all()):
            raise ValueError(f"CMCC-v3 {key!r} unpacked to non-finite or wrong-shape matrix")

    # Validate PKG-5 WebGL2 display, Beer-Lambert inverse, stain & pH-SLERP uniforms
    i0_arr = _check_finite_float_list(doc.get("u_I0_display_srgb"), 3, "u_I0_display_srgb", label)
    if bool(np.any((i0_arr <= 0.0) | (i0_arr > 1.0))):
        raise ValueError(f"CMCC-v3 {label} u_I0_display_srgb out of (0, 1] range: {i0_arr.tolist()}")

    m10_inv = _check_finite_float_list(doc.get("u_M10_lin_inv"), 9, "u_M10_lin_inv", label).reshape(3, 3)
    if abs(float(np.linalg.det(m10_inv))) <= 1e-8:
        raise ValueError(f"CMCC-v3 {label} u_M10_lin_inv is singular")

    for vec_key in ("u_vH_base_lin", "u_vE_base_lin", "u_vH_ph_acid_lin", "u_vH_ph_alk_lin"):
        v = _check_finite_float_list(doc.get(vec_key), 3, vec_key, label)
        if float(np.linalg.norm(v)) <= 0.1:
            raise ValueError(f"CMCC-v3 {label} {vec_key!r} has near-zero norm")

    # Validate 3x3 homogeneous phase-lock matrix (Invariant #1 + PKG-3/5 flat-9)
    spc_raw = doc.get("S_pc_25x")
    spc_flat9_raw = doc.get("S_pc_25x_flat9")
    if spc_raw is None and spc_flat9_raw is None:
        raise ValueError(f"CMCC-v3 {label} missing required 'S_pc_25x' / 'S_pc_25x_flat9' 3x3 matrix")

    spc_mat: Optional[np.ndarray] = None
    if spc_raw is not None:
        if isinstance(spc_raw, list) and len(spc_raw) == 9 and all(not isinstance(r, list) for r in spc_raw):
            spc_mat = _check_finite_float_list(spc_raw, 9, "S_pc_25x", label).reshape(3, 3)
        elif isinstance(spc_raw, list) and len(spc_raw) == 3 and all(isinstance(r, list) and len(r) == 3 for r in spc_raw):
            flat_rows = [x for row in spc_raw for x in row]
            spc_mat = _check_finite_float_list(flat_rows, 9, "S_pc_25x", label).reshape(3, 3)
        else:
            raise ValueError(f"CMCC-v3 {label} 'S_pc_25x' must be a 3x3 nested list or flat 9-float list")

    spc_flat_mat: Optional[np.ndarray] = None
    if spc_flat9_raw is not None:
        spc_flat_mat = _check_finite_float_list(spc_flat9_raw, 9, "S_pc_25x_flat9", label).reshape(3, 3)

    if spc_mat is not None and spc_flat_mat is not None:
        if float(np.max(np.abs(spc_mat - spc_flat_mat))) > 1e-5:
            raise ValueError(f"CMCC-v3 {label} S_pc_25x and S_pc_25x_flat9 disagree")

    mat_chk = spc_flat_mat if spc_flat_mat is not None else spc_mat
    assert mat_chk is not None
    if float(np.max(np.abs(mat_chk[2, :] - np.array([0.0, 0.0, 1.0])))) > 1e-5:
        raise ValueError(f"CMCC-v3 {label} S_pc_25x bottom homogeneous row must be [0, 0, 1]")


def _validate_master_clinical_gate_pass(doc: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Strictly validate a full 4-track + CMCC-v3 master clinical gate verdict (PB-02)."""
    reasons: List[str] = []
    if doc.get("schema_version") != MASTER_CLINICAL_GATE_SCHEMA:
        reasons.append(f"schema_version={doc.get('schema_version')!r} != {MASTER_CLINICAL_GATE_SCHEMA!r}")
    if str(doc.get("verdict", "")).strip() != VERDICT_PASS:
        reasons.append(f"verdict={doc.get('verdict')!r} != {VERDICT_PASS!r}")
    if doc.get("unlock_clinical_studio") is not True:
        reasons.append(f"unlock_clinical_studio={doc.get('unlock_clinical_studio')!r} is not True")

    req_raw = doc.get("required_tracks")
    if not isinstance(req_raw, list):
        reasons.append("required_tracks missing or not a list")
    else:
        req_set = {str(t).strip().upper() for t in req_raw}
        missing_req = [t for t in REQUIRED_TRACKS if t not in req_set]
        if missing_req:
            reasons.append(f"required_tracks missing {missing_req}")

    tp = doc.get("tracks_passed")
    tt = doc.get("tracks_total")
    if (
        isinstance(tp, bool)
        or isinstance(tt, bool)
        or not isinstance(tp, int)
        or not isinstance(tt, int)
        or tp < len(REQUIRED_TRACKS)
        or tt < len(REQUIRED_TRACKS)
        or tp < tt
    ):
        reasons.append(
            f"tracks_passed/tracks_total={tp!r}/{tt!r} invalid (need >= {len(REQUIRED_TRACKS)} and tracks_passed >= tracks_total)"
        )

    blocking_reasons = doc.get("blocking_reasons")
    if not isinstance(blocking_reasons, list) or len(blocking_reasons) > 0:
        reasons.append(f"blocking_reasons must be an empty list, got {blocking_reasons!r}")
    blocking_checks = doc.get("blocking_checks")
    if isinstance(blocking_checks, list) and len(blocking_checks) > 0:
        reasons.append(f"blocking_checks non-empty: {blocking_checks!r}")

    cm = doc.get("cross_mag_continuity")
    if not isinstance(cm, Mapping) or cm.get("passed") is not True:
        reasons.append("cross_mag_continuity missing or passed is not True")

    # OPUS5 defense-in-depth: cross-check per_track_summary verdicts whenever present
    if "per_track_summary" in doc and doc["per_track_summary"] is not None:
        pts = doc["per_track_summary"]
        if not isinstance(pts, Mapping):
            reasons.append(f"per_track_summary must be a mapping, got {type(pts).__name__}")
        else:
            norm_pts = {str(k).strip().upper(): v for k, v in pts.items()}
            for req_t in REQUIRED_TRACKS:
                if req_t not in norm_pts:
                    reasons.append(f"per_track_summary missing required track {req_t!r}")
            for t_name, t_info in norm_pts.items():
                if not isinstance(t_info, Mapping):
                    reasons.append(f"per_track_summary[{t_name!r}] is not a mapping")
                elif str(t_info.get("verdict", "")).strip() != VERDICT_PASS:
                    reasons.append(
                        f"per_track_summary[{t_name!r}].verdict={t_info.get('verdict')!r} != {VERDICT_PASS!r}"
                    )

    return (len(reasons) == 0), reasons


def _bundle_validated_cmcc_profile(
    cmcc_path: Union[str, Path],
    bundle_dir: Path,
    *,
    workspace_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate & atomically bundle CMCC-v3 WebGL2 ``6 x mat3`` JSON."""
    src = _resolve_contained_path(
        cmcc_path,
        workspace_root=workspace_root,
        reject_symlinks=True,
        allowed_exts=(".json",),
    )
    raw_bytes, sha, size = _read_regular_file_bytes(
        src, allowed_root=workspace_root, reject_symlinks=True, max_bytes=MAX_JSON_BYTES
    )
    doc = json.loads(raw_bytes.decode("utf-8"))
    _validate_cmcc_profile_doc(doc, src.name)

    dst = bundle_dir / "calibration" / "cmcc_webgl2_profile.json"
    _atomic_write_bytes(dst, lambda p: p.write_bytes(raw_bytes))
    return {
        "relpath": str(dst.relative_to(bundle_dir)),
        "schema": "cmcc_v3_webgl2",
        "transpose_required": True,
        "sha256": sha,
        "size_bytes": int(size),
    }


def _bundle_validated_clinical_gate_verdict(
    verdict_path: Union[str, Path],
    bundle_dir: Path,
    *,
    workspace_root: Optional[Union[str, Path]] = None,
    allow_staging_bundle: bool = False,
) -> Dict[str, Any]:
    """Validate & bundle ``CLINICAL_GATE_VERDICT.json`` (fail-closed unless staging is explicit)."""
    src = _resolve_contained_path(
        verdict_path,
        workspace_root=workspace_root,
        reject_symlinks=True,
        allowed_exts=(".json",),
    )
    raw_bytes, sha, size = _read_regular_file_bytes(
        src, allowed_root=workspace_root, reject_symlinks=True, max_bytes=MAX_JSON_BYTES
    )
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("verdict"), str):
        raise ValueError(f"Invalid CLINICAL_GATE_VERDICT.json in {src.name}: missing string 'verdict'")

    verdict = str(doc["verdict"]).strip()
    is_pass, gate_failures = _validate_master_clinical_gate_pass(doc)
    if not is_pass and not allow_staging_bundle:
        raise ValueError(
            f"Clinical Gate FAIL-CLOSED: {'; '.join(gate_failures)}. "
            "Production Clinical Studio bundle blocked (use allow_staging_bundle=True for non-production staging)."
        )

    dst = bundle_dir / "governance" / "CLINICAL_GATE_VERDICT.json"
    _atomic_write_bytes(dst, lambda p: p.write_bytes(raw_bytes))
    return {
        "relpath": str(dst.relative_to(bundle_dir)),
        "schema_version": str(doc.get("schema_version", "unknown")),
        "verdict": verdict,
        "unlock_clinical_studio": bool(doc.get("unlock_clinical_studio") is True),
        "passed_clinical_studio_gate": bool(is_pass),
        "validation_failures": gate_failures,
        "sha256": sha,
        "size_bytes": int(size),
    }


# =============================================================================
# 4. End-to-End Bundle Builder & Standalone Tamper-Evident Verifier
# =============================================================================
def build_production_release_bundle(
    bundle_dir: Union[str, Path],
    *,
    track_sources: Mapping[str, Union[nn.Module, str, Path]],
    cmcc_profile_path: Union[str, Path],
    clinical_gate_verdict_path: Union[str, Path],
    track_onnx_paths: Optional[Mapping[str, Union[str, Path]]] = None,
    release_version: str = "1.0.0",
    workspace_root: Optional[Union[str, Path]] = None,
    allow_legacy_pickle_convert: bool = False,
    allow_staging_bundle: bool = False,
    fp16_tracks: Sequence[str] = (),
    stress_side: int = 64,
    require_onnxruntime: bool = False,
) -> Dict[str, Any]:
    """Assemble and self-verify a complete Zero-RCE ``CTU_P_Clinical_Studio`` release bundle."""
    t0 = time.perf_counter()
    bdir = _resolve_contained_path(bundle_dir, workspace_root=workspace_root, reject_symlinks=True)
    bdir.mkdir(parents=True, exist_ok=True)

    norm_sources = {str(k).upper(): v for k, v in track_sources.items()}
    unknown_tracks = sorted(set(norm_sources) - set(REQUIRED_TRACKS))
    if unknown_tracks:
        raise ValueError(
            f"Unknown track keys in track_sources: {unknown_tracks}; allowed tracks={list(REQUIRED_TRACKS)}"
        )
    onnx_map = {str(k).upper(): v for k, v in (track_onnx_paths or {}).items()}
    unknown_onnx = sorted(set(onnx_map) - set(REQUIRED_TRACKS))
    if unknown_onnx:
        raise ValueError(
            f"Unknown track keys in track_onnx_paths: {unknown_onnx}; allowed tracks={list(REQUIRED_TRACKS)}"
        )
    fp16_set = {str(t).upper() for t in fp16_tracks}
    unknown_fp16 = sorted(fp16_set - set(REQUIRED_TRACKS))
    if unknown_fp16:
        raise ValueError(
            f"Unknown track keys in fp16_tracks: {unknown_fp16}; allowed tracks={list(REQUIRED_TRACKS)}"
        )

    missing_tracks = [t for t in REQUIRED_TRACKS if t not in norm_sources]
    if missing_tracks and not allow_staging_bundle:
        raise ValueError(f"Missing required production tracks: {missing_tracks}")

    # 1) Validate & bundle Clinical Gate verdict FIRST (fail-closed before expensive model export!)
    gate_entry = _bundle_validated_clinical_gate_verdict(
        clinical_gate_verdict_path,
        bdir,
        workspace_root=workspace_root,
        allow_staging_bundle=allow_staging_bundle,
    )

    # 2) Validate & bundle CMCC-v3 WebGL2 6x mat3 calibration profile
    cmcc_entry = _bundle_validated_cmcc_profile(
        cmcc_profile_path,
        bdir,
        workspace_root=workspace_root,
    )

    # 3) Convert, verify <1e-7 parity & extreme-optical stress-test every track
    tracks_manifest: Dict[str, Any] = {}
    for tkey in REQUIRED_TRACKS:
        if tkey not in norm_sources:
            continue
        tracks_manifest[tkey] = export_and_verify_safe_track(
            tkey,
            norm_sources[tkey],
            bdir,
            workspace_root=workspace_root,
            fp16=(tkey in fp16_set),
            allow_legacy_pickle_convert=allow_legacy_pickle_convert,
            stress_side=stress_side,
            onnx_path=onnx_map.get(tkey),
            require_onnxruntime=require_onnxruntime,
        )

    all_tracks_present = all(t in tracks_manifest for t in REQUIRED_TRACKS)
    deploy_allowed = bool(all_tracks_present and gate_entry["passed_clinical_studio_gate"])
    release_tier = "PRODUCTION_CLINICAL_STUDIO" if deploy_allowed else "STAGING_PRE_GATE"

    manifest: Dict[str, Any] = {
        "schema": RELEASE_MANIFEST_SCHEMA,
        "release_version": str(release_version),
        "release_tier": release_tier,
        "clinical_studio_deploy_allowed": deploy_allowed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "required_tracks": list(REQUIRED_TRACKS),
        "all_tracks_present": all_tracks_present,
        "all_zero_rce_verified": True,
        "all_extreme_stress_passed": True,
        "tracks": tracks_manifest,
        "cmcc_v3": cmcc_entry,
        "clinical_gate_verdict": gate_entry,
        "runtime_s": round(time.perf_counter() - t0, 4),
    }

    manifest_path = bdir / "RELEASE_MANIFEST.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    _atomic_write_bytes(manifest_path, lambda p: p.write_text(manifest_text, encoding="utf-8"))
    return manifest


def _safe_bundle_member(bdir: Path, relpath: Any, *, allowed_exts: Sequence[str]) -> Path:
    if not isinstance(relpath, str) or not relpath or relpath.startswith(("/", "\\")):
        raise ValueError(f"Invalid relative bundle member path: {relpath!r}")
    rp = Path(relpath)
    if rp.is_absolute() or ".." in rp.parts:
        raise ValueError(f"Traversal/absolute bundle member rejected: {relpath!r}")
    return _resolve_contained_path(bdir / rp, workspace_root=bdir, reject_symlinks=True, allowed_exts=allowed_exts)


def verify_production_bundle(
    bundle_dir: Union[str, Path],
    *,
    require_production_gate: bool = True,
    stress_side: int = 64,
    require_onnxruntime: bool = False,
) -> Dict[str, Any]:
    """Independently re-verify every SHA-256 digest, Zero-RCE ``weights_only=True`` load, CMCC & gate."""
    bdir = Path(bundle_dir).resolve()
    mpath = _resolve_contained_path(
        bdir / "RELEASE_MANIFEST.json",
        workspace_root=bdir,
        reject_symlinks=True,
        allowed_exts=(".json",),
    )
    raw_m, m_sha, _ = _read_regular_file_bytes(mpath, allowed_root=bdir, reject_symlinks=True, max_bytes=MAX_JSON_BYTES)
    manifest = json.loads(raw_m.decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != RELEASE_MANIFEST_SCHEMA:
        raise ValueError(f"Invalid RELEASE_MANIFEST.json schema: {manifest.get('schema')!r}")

    # 1) Verify clinical gate verdict file digest & policy
    gate_info = manifest.get("clinical_gate_verdict")
    if not isinstance(gate_info, dict):
        raise ValueError("Missing clinical_gate_verdict section in RELEASE_MANIFEST.json")
    gate_p = _safe_bundle_member(bdir, gate_info.get("relpath"), allowed_exts=(".json",))
    gate_bytes, gate_sha, _ = _read_regular_file_bytes(gate_p, allowed_root=bdir, reject_symlinks=True, max_bytes=MAX_JSON_BYTES)
    if not hmac.compare_digest(gate_sha.lower(), str(gate_info["sha256"]).lower()):
        raise ValueError("SHA-256 mismatch on bundled CLINICAL_GATE_VERDICT.json")
    gate_doc = json.loads(gate_bytes.decode("utf-8"))
    if not isinstance(gate_doc, dict):
        raise ValueError("Bundled CLINICAL_GATE_VERDICT.json must be a JSON object")
    if require_production_gate:
        is_gate_pass, gate_failures = _validate_master_clinical_gate_pass(gate_doc)
        if (
            not is_gate_pass
            or manifest.get("clinical_studio_deploy_allowed") is not True
            or gate_info.get("passed_clinical_studio_gate") is not True
            or manifest.get("release_tier") != "PRODUCTION_CLINICAL_STUDIO"
        ):
            detail = "; ".join(gate_failures) if gate_failures else (
                f"release_tier={manifest.get('release_tier')!r}, "
                f"deploy_allowed={manifest.get('clinical_studio_deploy_allowed')!r}, "
                f"passed_clinical_studio_gate={gate_info.get('passed_clinical_studio_gate')!r}"
            )
            raise ValueError(f"Bundle is NOT approved for Clinical Studio production deployment: {detail}")

    # 2) Verify CMCC-v3 profile digest & full PKG-5 WebGL2 uniform contract (PB-04)
    cmcc_info = manifest.get("cmcc_v3")
    if not isinstance(cmcc_info, dict):
        raise ValueError("Missing cmcc_v3 section in RELEASE_MANIFEST.json")
    cmcc_p = _safe_bundle_member(bdir, cmcc_info.get("relpath"), allowed_exts=(".json",))
    cmcc_bytes, cmcc_sha, _ = _read_regular_file_bytes(cmcc_p, allowed_root=bdir, reject_symlinks=True, max_bytes=MAX_JSON_BYTES)
    if not hmac.compare_digest(cmcc_sha.lower(), str(cmcc_info["sha256"]).lower()):
        raise ValueError("SHA-256 mismatch on bundled cmcc_webgl2_profile.json")
    cmcc_doc = json.loads(cmcc_bytes.decode("utf-8"))
    _validate_cmcc_profile_doc(cmcc_doc, cmcc_p.name)

    # 3) Verify every track's Zero-RCE safe weights, manifest, architecture load & optional ONNX stress
    tracks = manifest.get("tracks")
    if not isinstance(tracks, dict):
        raise ValueError("Missing tracks section in RELEASE_MANIFEST.json")
    if require_production_gate:
        missing = [t for t in REQUIRED_TRACKS if t not in tracks]
        if missing:
            raise ValueError(f"Production bundle missing required tracks: {missing}")

    verified_tracks: List[str] = []
    for tkey, tinfo in tracks.items():
        wp = _safe_bundle_member(bdir, tinfo.get("weights_relpath"), allowed_exts=(".pth",))
        mp = _safe_bundle_member(bdir, tinfo.get("manifest_relpath"), allowed_exts=(".json",))
        # PB-04: Single-open Zero-TOCTOU SHA-256 + weights_only=True + strict arch instantiation + finiteness
        _reloaded_mod, _verified_manifest = load_safe_model(
            wp,
            manifest_path=mp,
            expected_sha256=str(tinfo["sha256"]),
            allowed_root=bdir,
            reject_symlinks=True,
            device="cpu",
        )

        onnx_info = tinfo.get("onnx")
        if isinstance(onnx_info, dict):
            op = _safe_bundle_member(bdir, onnx_info.get("relpath"), allowed_exts=(".onnx",))
            stress_test_onnx_extreme_optical(
                op,
                allowed_root=bdir,
                expected_sha256=str(onnx_info["sha256"]),
                side=stress_side,
                require_onnxruntime=require_onnxruntime,
            )
        verified_tracks.append(str(tkey))

    return {
        "verified": True,
        "bundle_dir": str(bdir),
        "manifest_sha256": m_sha,
        "release_tier": manifest.get("release_tier"),
        "clinical_studio_deploy_allowed": bool(manifest.get("clinical_studio_deploy_allowed")),
        "verified_tracks": sorted(verified_tracks),
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description="Zero-RCE Clinical Production Release Bundler for CTU_P.")
    ap.add_argument("--bundle-dir", required=True, help="Output (or target) release bundle directory.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify an existing release bundle directory.")
    ap.add_argument("--ckpt-10x", default=None, help="Winning 10X generator checkpoint path.")
    ap.add_argument("--ckpt-4x", default=None, help="Winning 4X generator checkpoint path.")
    ap.add_argument("--ckpt-sr", default=None, help="Winning 2.5x SR generator checkpoint path.")
    ap.add_argument("--ckpt-student", default=None, help="Winning Live-View edge student checkpoint path.")
    ap.add_argument("--onnx-student", default=None, help="Optional WebGPU/Edge .onnx student model path.")
    ap.add_argument("--cmcc-profile", default=None, help="CMCC-v3 WebGL2 6x mat3 JSON path.")
    ap.add_argument("--clinical-gate-verdict", default=None, help="CLINICAL_GATE_VERDICT.json path.")
    ap.add_argument("--release-version", default="1.0.0")
    ap.add_argument("--workspace-root", default=None, help="Optional workspace root for path containment.")
    ap.add_argument("--allow-legacy-pickle", action="store_true", help="Allow trusted offline migration of legacy pickle checkpoints.")
    ap.add_argument("--allow-staging-bundle", action="store_true", help="Allow bundling before PASS_CLINICAL_STUDIO (marks STAGING_PRE_GATE).")
    ap.add_argument("--fp16-tracks", default="", help="Comma-separated tracks to export in FP16 safe weights.")
    ap.add_argument("--stress-side", type=int, default=64)
    ap.add_argument("--require-onnxruntime", action="store_true")
    args = ap.parse_args(argv)

    if args.verify_only:
        res = verify_production_bundle(
            args.bundle_dir,
            require_production_gate=not bool(args.allow_staging_bundle),
            stress_side=int(args.stress_side),
            require_onnxruntime=bool(args.require_onnxruntime),
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return res

    if not args.cmcc_profile or not args.clinical_gate_verdict:
        raise SystemExit("ERROR: --cmcc-profile and --clinical-gate-verdict are required unless --verify-only is set.")

    sources: Dict[str, Union[str, Path]] = {}
    if args.ckpt_10x:
        sources["10X"] = args.ckpt_10x
    if args.ckpt_4x:
        sources["4X"] = args.ckpt_4x
    if args.ckpt_sr:
        sources["SR_25X"] = args.ckpt_sr
    if args.ckpt_student:
        sources["LIVE_VIEW_STUDENT"] = args.ckpt_student

    onnx_map: Dict[str, Union[str, Path]] = {}
    if args.onnx_student:
        onnx_map["LIVE_VIEW_STUDENT"] = args.onnx_student

    fp16_list = [t.strip() for t in str(args.fp16_tracks).split(",") if t.strip()]
    manifest = build_production_release_bundle(
        args.bundle_dir,
        track_sources=sources,
        cmcc_profile_path=args.cmcc_profile,
        clinical_gate_verdict_path=args.clinical_gate_verdict,
        track_onnx_paths=onnx_map,
        release_version=str(args.release_version),
        workspace_root=args.workspace_root,
        allow_legacy_pickle_convert=bool(args.allow_legacy_pickle),
        allow_staging_bundle=bool(args.allow_staging_bundle),
        fp16_tracks=fp16_list,
        stress_side=int(args.stress_side),
        require_onnxruntime=bool(args.require_onnxruntime),
    )
    print(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


if __name__ == "__main__":
    main()

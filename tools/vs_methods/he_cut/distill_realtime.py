"""Real-Time Edge & WebGPU Distillation for HE-CUT (EDGE-01 / EDGE-02 / EDGE-03).

Compresses a frozen ``HE-CUT ResnetGenerator`` teacher (11.38M params) into ultra-light
sub-megabyte real-time students using 0.00-px paired online distillation on native ``THÔ``
memmap banks or raw slides:

1. **``RepAttoHE`` (~0.61M deployed params, ~1.2 MB FP16 ONNX)**:
   - Anti-aliased stride-2 stem with **ZERO 1:1 raw skip connection** (eliminates dry-slide
     Mie–Fresnel grit leakage per ``LAW-03``).
   - Multi-branch RepVGG depthwise + NAFNet ``SimpleGate`` trunk at 1/4 & 1/8 scale.
   - Two-stage ICNR-initialized ``PixelShuffle(2)`` (``DepthToSpace``) decoder.
   - **ZERO ``ReflectionPad2d`` nodes**; algebraic ``.deploy_fuse()`` folds all multi-branch
     convs, ``BatchNorm2d``, and residual scales into single standard zero-padded ``Conv2d``
     layers with bit-exact equivalence (``max_diff < 1e-4``).
2. **``MicroHEWebGPU`` (~0.16M deployed params, ~320 KB FP16 ONNX)**:
   - Strictly WebGPU Tier-1 WGSL operators (``Conv``, ``Mul``, ``Add``, ``Sigmoid``,
     ``DepthToSpace``, ``Clip`` — zero ``ReflectPad``, zero WASM CPU fallback).
3. **Distillation Objective**:
   - Frozen Teacher + **Diagnostic-Safe Guard v2** dust/scratch/bubble lock
     (``apply_isolated_micro_dust_lock`` from ``infer.py``) so students internalize clean
     dust rejection at 0 ms inference overhead.
   - **2D Haar Wavelet HF Loss** (2-level orthonormal Haar DWT on ``LH, HL, HH``) + **L1**
     + optional 1/4-scale intermediate feature distillation.
   - **$3\\times 3$ Sub-Pixel & Exposure Temporal Equivariance Loss (EDGE-03)**:
     Enforces stability under planar $3\\times 3$ stage motion (``±6.5 px``, ``±0.4 deg``),
     MKTV8 auto-exposure breathing (``±9%``), and CMOS sensor noise at 0.00 ms extra cost.
   - Automatic ``.pth`` (raw + deployed fused) and safe ``.onnx`` export (graceful fallback
     when ``onnx`` is unavailable).

Usage:
    python3 -m tools.vs_methods.he_cut.distill_realtime \\
        --arch repatto_he --mag 10X \\
        --teacher-ckpt /path/to/morph_polish_kaiko_10x_v3_5k/g_ema_best.pth \\
        --bank-dir /content/he_cut_bank/10X \\
        --run-dir /content/he_cut_runs/repatto_he_10x_v1 --iters 6000
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import importlib.util
import inspect
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import (
    VALID_IMAGE_EXTS,
    compute_adaptive_tissue_glass_masks,
    load_native_rgb_01,
)

from .infer import (
    apply_isolated_micro_dust_lock,
    load_generator,
    resolve_dust_lock_area,
)
from .patch_bank import _npy_shape, normalize_pixel_pitch
from .sota_plugins import HaarDWT2D, lr_cosine_with_floor, tissue_masked_laplacian_var
from .train import (
    _atomic_copy,
    _atomic_torch_save,
    _freeze_bn_stats,
    _make_grad_scaler,
    _to_u8,
    ema_update,
)


# =============================================================================
# 1. Re-parameterizable, Zero-ReflectPad, WebGPU-Clean Building Blocks
# =============================================================================
def icnr_init_(weight: torch.Tensor, scale: int = 2) -> None:
    """ICNR initialization (Aitken et al., 2017) for checkerboard-free PixelShuffle."""
    out_ch, in_ch, kh, kw = weight.shape
    s2 = int(scale) * int(scale)
    if out_ch % s2 != 0:
        nn.init.kaiming_normal_(weight, nonlinearity="linear")
        return
    sub = torch.empty(out_ch // s2, in_ch, kh, kw, dtype=weight.dtype, device=weight.device)
    nn.init.kaiming_normal_(sub, nonlinearity="linear")
    sub = sub.repeat_interleave(s2, dim=0)
    with torch.no_grad():
        weight.copy_(sub)


def _fuse_conv_bn_fp64(
    conv_w: torch.Tensor,
    bn: nn.BatchNorm2d,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Algebraically fold ``Conv2d(bias=False) + BatchNorm2d`` in float64 for bit-exactness."""
    w = conv_w.detach().double()
    gamma = bn.weight.detach().double()
    beta = bn.bias.detach().double()
    mean = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    scale = gamma / torch.sqrt(var + float(bn.eps))
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = beta - mean * scale
    return w_fused, b_fused


class WebGPUSiLU(nn.Module):
    """FP16-safe explicit ``x * sigmoid(clamp(x, -10, 10))`` using only Tier-1 WebGPU WGSL ops.

    Clamping the sigmoid argument to ``[-10, 10]`` guarantees ``exp(±10) = 22,026 << 65,504`` so
    even ``--fast-math`` FP16 WGSL/Metal/Vulkan drivers never overflow ``exp(-x)`` inside ``Sigmoid``.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x.clamp(-10.0, 10.0))


class SimpleGate(nn.Module):
    """Legacy NAFNet channel-split multiplicative gate (retained only for loading pre-GLU checkpoints)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = x.chunk(2, dim=1)
        return u * v


class BoundedGLU(nn.Module):
    """FP16-safe Tier-1 WebGPU Gated Linear Unit: ``u * sigmoid(clamp(v, -10, 10))``.

    Strictly $O(x)$ linear in amplitude (``|u * sigmoid(v)| <= |u|``), eliminating the stacked
    degree-$2^9$ quadratic blowup of unbounded ``SimpleGate (u * v)`` on dark border folds and
    guaranteeing ``exp(±10) = 22,026 << 65,504`` in FP16 WebGPU ONNX.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = x.chunk(2, dim=1)
        return u * torch.sigmoid(v.clamp(-10.0, 10.0))


class RepConvBN(nn.Module):
    """Standard zero-padded ``Conv2d + BatchNorm2d`` (+ optional 1x1 branch) fusable into 1 Conv2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        add_1x1: bool = False,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.groups = int(groups)
        self.bn_eps = float(bn_eps)
        self.fused = False

        self.conv = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(self.out_ch, eps=self.bn_eps)
        self.has_1x1 = bool(add_1x1 and self.kernel_size > 1 and self.stride == 1 and self.groups == 1)
        if self.has_1x1:
            self.conv1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn1 = nn.BatchNorm2d(self.out_ch, eps=self.bn_eps)
        else:
            self.conv1 = None
            self.bn1 = None
        self.fused_conv: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.fused_conv is not None:
            return self.fused_conv(x)
        out = self.bn(self.conv(x))
        if self.has_1x1 and self.conv1 is not None and self.bn1 is not None:
            out = out + self.bn1(self.conv1(x))
        return out

    @torch.no_grad()
    def deploy_fuse(self) -> "RepConvBN":
        if self.fused:
            return self
        dev = self.conv.weight.device
        dtype = self.conv.weight.dtype
        w_sum, b_sum = _fuse_conv_bn_fp64(self.conv.weight, self.bn)
        if self.has_1x1 and self.conv1 is not None and self.bn1 is not None:
            w1, b1 = _fuse_conv_bn_fp64(self.conv1.weight, self.bn1)
            pad = self.kernel_size // 2
            w_sum = w_sum + F.pad(w1, (pad, pad, pad, pad))
            b_sum = b_sum + b1
        fc = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
            bias=True,
        ).to(device=dev, dtype=dtype)
        fc.weight.copy_(w_sum.to(device=dev, dtype=dtype))
        fc.bias.copy_(b_sum.to(device=dev, dtype=dtype))
        self.fused_conv = fc
        self.conv = None  # type: ignore[assignment]
        self.bn = None  # type: ignore[assignment]
        self.conv1 = None
        self.bn1 = None
        self.fused = True
        return self


class RepDWConv(nn.Module):
    """Multi-branch RepVGG depthwise conv (``k×k + 3×3 + 1×1 + identity``) -> single DW ``Conv2d``."""

    def __init__(self, channels: int, kernel_size: int = 7, bn_eps: float = 1e-3) -> None:
        super().__init__()
        k = int(kernel_size)
        if k < 3 or k % 2 == 0:
            raise ValueError(f"kernel_size must be odd >= 3, got {k}")
        self.channels = int(channels)
        self.kernel_size = k
        self.bn_eps = float(bn_eps)
        self.fused = False

        self.dw_main = nn.Conv2d(self.channels, self.channels, k, padding=k // 2, groups=self.channels, bias=False)
        self.bn_main = nn.BatchNorm2d(self.channels, eps=self.bn_eps)
        self.has_3x3 = k > 3
        if self.has_3x3:
            self.dw_3 = nn.Conv2d(self.channels, self.channels, 3, padding=1, groups=self.channels, bias=False)
            self.bn_3 = nn.BatchNorm2d(self.channels, eps=self.bn_eps)
        else:
            self.dw_3 = None
            self.bn_3 = None
        self.dw_1 = nn.Conv2d(self.channels, self.channels, 1, padding=0, groups=self.channels, bias=False)
        self.bn_1 = nn.BatchNorm2d(self.channels, eps=self.bn_eps)
        self.bn_id = nn.BatchNorm2d(self.channels, eps=self.bn_eps)
        self.fused_conv: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.fused_conv is not None:
            return self.fused_conv(x)
        out = self.bn_main(self.dw_main(x)) + self.bn_1(self.dw_1(x)) + self.bn_id(x)
        if self.has_3x3 and self.dw_3 is not None and self.bn_3 is not None:
            out = out + self.bn_3(self.dw_3(x))
        return out

    @torch.no_grad()
    def deploy_fuse(self) -> "RepDWConv":
        if self.fused:
            return self
        dev = self.dw_main.weight.device
        dtype = self.dw_main.weight.dtype
        k = self.kernel_size
        c = self.channels
        w_sum, b_sum = _fuse_conv_bn_fp64(self.dw_main.weight, self.bn_main)

        if self.has_3x3 and self.dw_3 is not None and self.bn_3 is not None:
            w3, b3 = _fuse_conv_bn_fp64(self.dw_3.weight, self.bn_3)
            p3 = (k - 3) // 2
            w_sum = w_sum + F.pad(w3, (p3, p3, p3, p3))
            b_sum = b_sum + b3

        w1, b1 = _fuse_conv_bn_fp64(self.dw_1.weight, self.bn_1)
        p1 = k // 2
        w_sum = w_sum + F.pad(w1, (p1, p1, p1, p1))
        b_sum = b_sum + b1

        id_kernel = torch.zeros((c, 1, k, k), device=dev, dtype=torch.float64)
        id_kernel[:, 0, k // 2, k // 2] = 1.0
        w_id, b_id = _fuse_conv_bn_fp64(id_kernel, self.bn_id)
        w_sum = w_sum + w_id
        b_sum = b_sum + b_id

        fc = nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=True).to(device=dev, dtype=dtype)
        fc.weight.copy_(w_sum.to(device=dev, dtype=dtype))
        fc.bias.copy_(b_sum.to(device=dev, dtype=dtype))
        self.fused_conv = fc
        self.dw_main = None  # type: ignore[assignment]
        self.bn_main = None  # type: ignore[assignment]
        self.dw_3 = None
        self.bn_3 = None
        self.dw_1 = None  # type: ignore[assignment]
        self.bn_1 = None  # type: ignore[assignment]
        self.bn_id = None  # type: ignore[assignment]
        self.fused = True
        return self


class RepAttoBlock(nn.Module):
    """RepDepthwise + FP16-safe BoundedGLU residual block (absorbs ``beta`` on ``deploy_fuse``)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        expand: int = 2,
        *,
        gate_mode: str = "glu",
        act_clamp: float = 32.0,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        c = int(channels)
        mid = max(c, int(round(c * float(expand))))
        self.gate_mode = str(gate_mode).strip().lower()
        self.act_clamp = float(act_clamp)
        self.dw = RepDWConv(c, kernel_size=kernel_size, bn_eps=bn_eps)
        self.pw1 = RepConvBN(c, mid * 2, kernel_size=1, bn_eps=bn_eps)
        self.gate: nn.Module = SimpleGate() if self.gate_mode == "simple" else BoundedGLU()
        self.pw2 = RepConvBN(mid, c, kernel_size=1, bn_eps=bn_eps)
        self.beta: Optional[nn.Parameter] = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        if self.act_clamp > 0.0:
            h = h.clamp(-self.act_clamp, self.act_clamp)
        h = self.pw1(h)
        if self.act_clamp > 0.0:
            h = h.clamp(-self.act_clamp, self.act_clamp)
        h = self.pw2(self.gate(h))
        if self.beta is not None:
            h = h * self.beta
        out = x + h
        if self.act_clamp > 0.0:
            out = out.clamp(-self.act_clamp, self.act_clamp)
        return out

    @torch.no_grad()
    def deploy_fuse(self) -> "RepAttoBlock":
        self.dw.deploy_fuse()
        self.pw1.deploy_fuse()
        self.pw2.deploy_fuse()
        if self.beta is not None and self.pw2.fused_conv is not None:
            b_scale = self.beta.detach().double().view(-1)
            w2 = self.pw2.fused_conv.weight.detach().double() * b_scale.view(-1, 1, 1, 1)
            bias2 = self.pw2.fused_conv.bias.detach().double() * b_scale
            self.pw2.fused_conv.weight.copy_(w2.to(dtype=self.pw2.fused_conv.weight.dtype))
            self.pw2.fused_conv.bias.copy_(bias2.to(dtype=self.pw2.fused_conv.bias.dtype))
            self.beta = None
        return self


# =============================================================================
# 2. Student Architectures: RepAttoHE (~0.61M) & MicroHEWebGPU (~0.16M)
# =============================================================================
class _BaseEdgeStudent(nn.Module):
    """Shared zero-ReflectPad, zero-1:1-skip, PixelShuffle(2) virtual staining student."""

    arch_name: str = "base"

    def __init__(
        self,
        c1: int,
        c2: int,
        c3: int,
        *,
        n_blocks_s1: int,
        n_blocks_s2: int,
        expand_s1: int,
        expand_s2: int,
        dw_kernel: int,
        gate_mode: str = "glu",
        act_clamp: float = 32.0,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.c3 = int(c3)
        self.gate_mode = str(gate_mode).strip().lower()
        self.act_clamp = float(act_clamp)
        self.bn_eps = float(bn_eps)
        self.is_fused = False

        # Anti-aliased stride-2 stem (NO 1:1 skip -> suppresses dry-slide Mie grit per LAW-03)
        self.stem1 = RepConvBN(3, self.c1, kernel_size=3, stride=2, padding=1, bn_eps=self.bn_eps)
        self.act1 = WebGPUSiLU()
        self.stem2 = RepConvBN(self.c1, self.c2, kernel_size=3, stride=2, padding=1, bn_eps=self.bn_eps)
        self.act2 = WebGPUSiLU()

        # 1/4 scale trunk
        self.stage1 = nn.Sequential(
            *[
                RepAttoBlock(
                    self.c2,
                    kernel_size=dw_kernel,
                    expand=expand_s1,
                    gate_mode=self.gate_mode,
                    act_clamp=self.act_clamp,
                    bn_eps=self.bn_eps,
                )
                for _ in range(int(n_blocks_s1))
            ]
        )

        # 1/4 -> 1/8 downsample + trunk
        self.down2 = RepConvBN(self.c2, self.c3, kernel_size=3, stride=2, padding=1, bn_eps=self.bn_eps)
        self.act3 = WebGPUSiLU()
        self.stage2 = nn.Sequential(
            *[
                RepAttoBlock(
                    self.c3,
                    kernel_size=dw_kernel,
                    expand=expand_s2,
                    gate_mode=self.gate_mode,
                    act_clamp=self.act_clamp,
                    bn_eps=self.bn_eps,
                )
                for _ in range(int(n_blocks_s2))
            ]
        )

        # 1/8 -> 1/4 PixelShuffle(2) + 1/4 skip merge + refine
        self.up1_conv = RepConvBN(self.c3, self.c2 * 4, kernel_size=1, stride=1, padding=0, bn_eps=self.bn_eps)
        self.ps1 = nn.PixelShuffle(2)
        self.merge1 = RepConvBN(self.c2 * 2, self.c2, kernel_size=1, stride=1, padding=0, bn_eps=self.bn_eps)
        self.act4 = WebGPUSiLU()
        self.refine1 = RepAttoBlock(
            self.c2,
            kernel_size=dw_kernel,
            expand=1,
            gate_mode=self.gate_mode,
            act_clamp=self.act_clamp,
            bn_eps=self.bn_eps,
        )

        # 1/4 -> 1/2 PixelShuffle(2)
        self.up2_conv = RepConvBN(self.c2, self.c1 * 4, kernel_size=3, stride=1, padding=1, bn_eps=self.bn_eps)
        self.ps2 = nn.PixelShuffle(2)
        self.act5 = WebGPUSiLU()

        # 1/2 -> 1:1 ICNR-initialized PixelShuffle(2) RGB head
        self.out_conv = nn.Conv2d(self.c1, 3 * 4, kernel_size=3, stride=1, padding=1, bias=True)
        self.ps_out = nn.PixelShuffle(2)
        icnr_init_(self.out_conv.weight, scale=2)
        nn.init.zeros_(self.out_conv.bias)

    def _bound(self, t: torch.Tensor) -> torch.Tensor:
        if self.act_clamp > 0.0:
            return t.clamp(-self.act_clamp, self.act_clamp)
        return t

    def forward_with_feat(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run student returning ``(rgb_m11, feat_1_4)`` with trace-safe dynamic mod-8 constant padding.

        Avoids Python ``int()`` casts and ``if ph or pw:`` branches so TorchScript / ONNX dynamic
        exports traced on mod-8 inputs (e.g. ``1080x1920``) execute identically on arbitrary
        non-mod-8 frames (e.g. ``540x960``, ``768x1366``) with zero ``ReflectPad`` nodes.
        All intermediate tensors are bounded via Tier-1 ``Clip`` (``[-act_clamp, +act_clamp]``) and
        ``raw_out`` is bounded to ``[-5, 5]`` (``tanh(5)=0.99991``, ``exp(±10)=22026 << 65504``) so
        FP16 WebGPU ONNX never overflows on dark tissue folds or glare edges.
        """
        h_in = x.shape[-2]
        w_in = x.shape[-1]
        ph = (8 - (h_in % 8)) % 8
        pw = (8 - (w_in % 8)) % 8
        inp = F.pad(x, [0, pw, 0, ph], mode="constant", value=0.0)

        s1 = self._bound(self.act1(self._bound(self.stem1(inp))))
        s2 = self._bound(self.act2(self._bound(self.stem2(s1))))
        f4 = self.stage1(s2)
        f8 = self.stage2(self._bound(self.act3(self._bound(self.down2(f4)))))

        u4 = self._bound(self.ps1(self.up1_conv(f8)))
        u4 = self.refine1(self._bound(self.act4(self._bound(self.merge1(torch.cat([u4, f4], dim=1))))))
        u2 = self._bound(self.act5(self._bound(self.ps2(self.up2_conv(u4)))))
        # FP32 output activation under autocast/bf16 (CASE-035 safe); native FP16/FP32 otherwise
        # with clamp(-5, 5) -> 2*raw_out in [-10, 10] -> exp(±10)=22026 << 65504 in WebGPU FP16!
        raw_out = self.ps_out(self.out_conv(u2))
        if torch.is_autocast_enabled() or raw_out.dtype == torch.bfloat16:
            raw_out = raw_out.float()
        raw_out = raw_out.clamp(-5.0, 5.0)
        rgb_m11 = (2.0 * torch.sigmoid(2.0 * raw_out) - 1.0).clamp(-1.0, 1.0)
        rgb_m11 = rgb_m11[:, :, :h_in, :w_in]
        return rgb_m11, u4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_feat(x)
        return out

    @torch.no_grad()
    def deploy_fuse(self) -> "_BaseEdgeStudent":
        """Algebraically fuse all multi-branch convs, BatchNorms & residual scales in-place."""
        self.eval()
        self.stem1.deploy_fuse()
        self.stem2.deploy_fuse()
        for blk in self.stage1:
            if isinstance(blk, RepAttoBlock):
                blk.deploy_fuse()
        self.down2.deploy_fuse()
        for blk in self.stage2:
            if isinstance(blk, RepAttoBlock):
                blk.deploy_fuse()
        self.up1_conv.deploy_fuse()
        self.merge1.deploy_fuse()
        self.refine1.deploy_fuse()
        self.up2_conv.deploy_fuse()
        self.is_fused = True
        return self

    def count_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


class RepAttoHE(_BaseEdgeStudent):
    """RepAtto-HE real-time student (~0.61M deployed params, PixelShuffle(2), 0 ReflectPad, 0 1:1 skip)."""

    arch_name = "repatto_he"

    def __init__(
        self,
        *,
        gate_mode: str = "glu",
        act_clamp: float = 32.0,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__(
            c1=32,
            c2=64,
            c3=128,
            n_blocks_s1=2,
            n_blocks_s2=6,
            expand_s1=2,
            expand_s2=1,
            dw_kernel=7,
            gate_mode=gate_mode,
            act_clamp=act_clamp,
            bn_eps=bn_eps,
        )


class MicroHEWebGPU(_BaseEdgeStudent):
    """Micro-HE-WebGPU browser student (~0.16M deployed params, ~320 KB FP16 ONNX, 100% WebGPU Tier-1)."""

    arch_name = "micro_webgpu"

    def __init__(
        self,
        *,
        gate_mode: str = "glu",
        act_clamp: float = 32.0,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__(
            c1=16,
            c2=32,
            c3=64,
            n_blocks_s1=1,
            n_blocks_s2=4,
            expand_s1=1,
            expand_s2=2,
            dw_kernel=5,
            gate_mode=gate_mode,
            act_clamp=act_clamp,
            bn_eps=bn_eps,
        )


def build_student(
    arch: str,
    *,
    gate_mode: str = "glu",
    act_clamp: float = 32.0,
    bn_eps: float = 1e-3,
) -> _BaseEdgeStudent:
    key = str(arch or "repatto_he").strip().lower()
    if key in ("repatto_he", "repatto", "repatto-he"):
        return RepAttoHE(gate_mode=gate_mode, act_clamp=act_clamp, bn_eps=bn_eps)
    if key in ("micro_webgpu", "micro", "micro-he-webgpu", "webgpu"):
        return MicroHEWebGPU(gate_mode=gate_mode, act_clamp=act_clamp, bn_eps=bn_eps)
    raise ValueError(f"Unsupported student arch={arch!r}; expected 'repatto_he' or 'micro_webgpu'")


def load_student(
    ckpt_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> _BaseEdgeStudent:
    """Load a raw or ``.deploy_fuse()`` student checkpoint in ``eval()`` mode."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    arch = str(payload.get("arch", "repatto_he"))
    is_fused = bool(payload.get("is_fused", False))
    # Backward compatibility: pre-fix checkpoints without gate_mode used legacy SimpleGate & act_clamp=0
    gate_mode = str(payload.get("gate_mode", "simple"))
    act_clamp = float(payload.get("act_clamp", 0.0 if "gate_mode" not in payload else 32.0))
    bn_eps = float(payload.get("bn_eps", 1e-5 if "gate_mode" not in payload else 1e-3))
    sd = payload.get("student_ema") or payload.get("student") or payload
    net = build_student(arch, gate_mode=gate_mode, act_clamp=act_clamp, bn_eps=bn_eps).to(dev)
    if is_fused:
        net.deploy_fuse()
    net.load_state_dict(sd, strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


# =============================================================================
# 3. Distillation Losses: 2D Haar Wavelet HF + 3x3 Temporal Equivariance (EDGE-03)
# =============================================================================
class HaarWaveletHFLoss(nn.Module):
    """2-Level orthonormal 2D Haar Wavelet HF (LH, HL, HH) + light LL distillation loss."""

    def __init__(self, hf_weight: float = 3.0, ll_weight: float = 0.25) -> None:
        super().__init__()
        self.dwt = HaarDWT2D(channels=3)
        self.hf_weight = float(hf_weight)
        self.ll_weight = float(ll_weight)

    def forward(self, pred_m11: torch.Tensor, target_m11: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        p = pred_m11.float()
        t = target_m11.detach().float()
        ll1_p, hf1_p = self.dwt(p)
        ll1_t, hf1_t = self.dwt(t)
        ll2_p, hf2_p = self.dwt(ll1_p)
        ll2_t, hf2_t = self.dwt(ll1_t)
        loss_hf = 0.5 * (F.l1_loss(hf1_p, hf1_t) + F.l1_loss(hf2_p, hf2_t))
        loss_ll = F.l1_loss(ll2_p, ll2_t)
        total = self.hf_weight * loss_hf + self.ll_weight * loss_ll
        return total, {
            "haar_hf": float(loss_hf.detach().item()),
            "haar_ll": float(loss_ll.detach().item()),
        }


def _compute_he_tissue_glass_masks_detached(y_he_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute detached H&E-aware ``(m_glass, m_tissue)`` in ``[0, 1]`` from ``[-1, 1]`` H&E."""
    with torch.no_grad():
        x = ((y_he_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
        _, m_tis_adp = compute_adaptive_tissue_glass_masks(x)
        rb_excess = torch.maximum(x[:, 0:1], x[:, 2:3]) - x[:, 1:2]
        chroma_raw = (rb_excess > 0.042).float()
        eroded = 1.0 - F.max_pool2d(1.0 - chroma_raw, kernel_size=3, stride=1, padding=1)
        opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
        m_he_chroma = F.avg_pool2d(opened, kernel_size=5, stride=1, padding=2, count_include_pad=False).clamp(0.0, 1.0)
        m_tis = torch.maximum(m_tis_adp.clamp(0.0, 1.0), m_he_chroma).clamp(0.0, 1.0)
        m_glass = (1.0 - m_tis).clamp(0.0, 1.0)
        return m_glass, m_tis


def _erode_binary_mask_2d(mask_b1hw: torch.Tensor, erode_px: int = 2) -> torch.Tensor:
    """Erode a binary ``(B, 1, H, W)`` mask by ``erode_px`` and clear outer border pixels."""
    m = (mask_b1hw.detach().float() >= 0.5).float()
    ep = max(0, int(erode_px))
    if ep > 0 and min(int(m.shape[-2]), int(m.shape[-1])) > (2 * ep + 2):
        k = 2 * ep + 1
        m = 1.0 - F.max_pool2d(1.0 - m, kernel_size=k, stride=1, padding=ep)
    b_pad = max(1, ep)
    if int(m.shape[-2]) > 2 * b_pad and int(m.shape[-1]) > 2 * b_pad:
        m = m.clone()
        m[:, :, :b_pad, :] = 0.0
        m[:, :, -b_pad:, :] = 0.0
        m[:, :, :, :b_pad] = 0.0
        m[:, :, :, -b_pad:] = 0.0
    return m.clamp(0.0, 1.0)


def _estimate_i0_per_image_detached(
    target_01: torch.Tensor,
    m_glass: torch.Tensor,
    *,
    mag: str = "10X",
) -> torch.Tensor:
    """Estimate detached per-image brightfield glass white point ``I0`` in ``(B, 3, 1, 1)``."""
    b = int(target_01.shape[0])
    default_i0 = 0.62 if str(mag).strip().upper().startswith("4X") else 0.72
    i0 = torch.full((b, 3, 1, 1), default_i0, device=target_01.device, dtype=torch.float32)
    with torch.no_grad():
        mg_bin = (m_glass.detach().float() >= 0.65)
        for bi in range(b):
            sel = mg_bin[bi, 0]
            if int(sel.sum().item()) >= 64:
                pix = target_01[bi, :, sel]  # (3, N)
                med = pix.median(dim=1).values.clamp(0.50, 0.98)
                i0[bi, :, 0, 0] = med
    return i0


class BeerLambertODGradHaarLoss(nn.Module):
    """Tissue-masked Smooth-Shifted Beer-Lambert OD Scharr Gradient + Haar HF Detail Loss.

    Cures pure-L1 student chromatin over-smoothing (``GATE-CAL-04``) by matching isotropic
    3x3 Scharr gradients (vector + magnitude) and 2-level Haar ``LH/HL/HH`` detail strictly
    in Smooth-Shifted Beer-Lambert Optical Density space inside eroded tissue masks, leaving
    **exact 0.0 gradient** on open brightfield glass (zero glass noise/speckle).
    """

    def __init__(self, *, mag: str = "10X", eps_od: float = 0.03, erode_px: int = 2) -> None:
        super().__init__()
        self.mag = str(mag).strip().upper()
        self.eps_od = float(eps_od)
        self.erode_px = max(0, int(erode_px))
        self.dwt = HaarDWT2D(channels=3)
        kx = torch.tensor(
            [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
            dtype=torch.float32,
        ) / 32.0
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def _smooth_od(self, rgb_01: torch.Tensor, i0: torch.Tensor) -> torch.Tensor:
        eps = self.eps_od
        num = rgb_01.clamp(0.0, 1.0) + eps
        den = (i0 + eps).clamp_min(eps + 0.1)
        return -torch.log10((num / den).clamp_min(1e-4))

    def _scharr_xy(self, od: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pad = F.pad(od, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(pad, self.kx, groups=3)
        gy = F.conv2d(pad, self.ky, groups=3)
        return gx, gy

    def forward(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=pred_m11.device.type, enabled=False):
            return self._forward_fp32(
                pred_m11.float(),
                target_m11.detach().float(),
                m_tissue=m_tissue,
                m_glass=m_glass,
            )

    def _forward_fp32(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p01 = (pred_m11.clamp(-1.0, 1.0) + 1.0) * 0.5
        t01 = (target_m11.clamp(-1.0, 1.0) + 1.0) * 0.5

        if m_tissue is None or m_glass is None:
            mg_auto, mt_auto = _compute_he_tissue_glass_masks_detached(target_m11)
            m_tis_in = mt_auto if m_tissue is None else m_tissue.detach().float()
            m_glass_in = mg_auto if m_glass is None else m_glass.detach().float()
        else:
            m_tis_in = m_tissue.detach().float()
            m_glass_in = m_glass.detach().float()

        m_core = _erode_binary_mask_2d(m_tis_in, erode_px=self.erode_px)
        tis_px = float(m_core.sum().item())
        if tis_px < 16.0:
            zero = 0.0 * pred_m11.float().sum()
            return zero, {"od_grad_scharr": 0.0, "od_grad_haar": 0.0}

        i0 = _estimate_i0_per_image_detached(t01, m_glass_in, mag=self.mag)
        od_p = self._smooth_od(p01, i0)
        od_t = self._smooth_od(t01, i0).detach()

        # 1) Isotropic Scharr vector + magnitude matching strictly inside eroded tissue
        gxp, gyp = self._scharr_xy(od_p)
        gxt, gyt = self._scharr_xy(od_t)
        denom3 = (m_core.sum() * 3.0).clamp_min(1.0)
        l_vec = (((gxp - gxt).abs() + (gyp - gyt).abs()) * m_core).sum() / denom3
        mag_p = torch.sqrt(gxp * gxp + gyp * gyp + 1e-6)
        mag_t = torch.sqrt(gxt * gxt + gyt * gyt + 1e-6)
        l_mag = ((mag_p - mag_t).abs() * m_core).sum() / denom3
        l_scharr = l_vec + 0.5 * l_mag

        # 2) Tissue-masked 2-level Haar LH/HL/HH detail matching in Beer-Lambert OD
        # Mask strictly where >=75% of the Haar cell lies inside eroded tissue -> 0.0 glass grad!
        ll1_p, hf1_p = self.dwt(od_p)
        ll1_t, hf1_t = self.dwt(od_t)
        h1, w1 = int(hf1_p.shape[-2]), int(hf1_p.shape[-1])
        m1 = (F.avg_pool2d(m_core[:, :, : h1 * 2, : w1 * 2], kernel_size=2, stride=2) >= 0.75).float()
        m1_cnt = float(m1.sum().item())
        if m1_cnt >= 4.0:
            l_hf1 = ((hf1_p - hf1_t).abs() * m1).sum() / (m1.sum() * float(hf1_p.shape[1])).clamp_min(1.0)
        else:
            l_hf1 = torch.zeros((), device=pred_m11.device, dtype=torch.float32)

        l_hf2 = torch.zeros((), device=pred_m11.device, dtype=torch.float32)
        if min(h1, w1) >= 4:
            _, hf2_p = self.dwt(ll1_p)
            _, hf2_t = self.dwt(ll1_t)
            h2, w2 = int(hf2_p.shape[-2]), int(hf2_p.shape[-1])
            m2 = (F.avg_pool2d(m1[:, :, : h2 * 2, : w2 * 2], kernel_size=2, stride=2) >= 0.75).float()
            if float(m2.sum().item()) >= 4.0:
                l_hf2 = ((hf2_p - hf2_t).abs() * m2).sum() / (m2.sum() * float(hf2_p.shape[1])).clamp_min(1.0)
        l_haar = 0.5 * (l_hf1 + l_hf2)

        total = l_scharr + 0.5 * l_haar
        return total, {
            "od_grad_scharr": float(l_scharr.detach().item()),
            "od_grad_haar": float(l_haar.detach().item()),
        }


def _make_gaussian_1d_kernel(sigma: float) -> torch.Tensor:
    s = max(0.25, float(sigma))
    rad = max(1, int(math.ceil(2.5 * s)))
    coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / s) ** 2)
    return k / k.sum().clamp_min(1e-8)


class BeerLambertHematoxylinProminenceLoss(nn.Module):
    """Macenko Beer-Lambert Hematoxylin DoG prominence, chromatin rim, q92(C_H) & H/E ratio loss.

    Targets the exact ``downstream_parity.py`` nuclear-Hematoxylin morphometry contract while
    enforcing **exact 0.0 gradient** on open brightfield glass (pre-masking ``C_H/C_E`` by the
    detached tissue mask before every spatial convolution):

    - ``paired_mode=True`` (Live-View Student distillation, 0.00 px aligned): pixelwise multi-scale
      DoG prominence ``(C_H - Gaussian(C_H, sigma))`` weighted on nuclear peaks (``prom > prom_thr``),
      isotropic Scharr chromatin rim contrast, per-image ``q92(C_H)`` / ``q92(prom)`` tail anchor,
      and physiological ``C_H / (C_E + 0.05)`` balance.
    - ``paired_mode=False`` (Stage-2 SR 2.5x, shift-tolerant across 1-2 px elastic cross-capture
      warps): shift-invariant ``q92(C_H)`` / ``q92(prom)`` / mean positive prominence / chromatin
      rim gradient distribution matching, physiological ``H/E`` ratio, plus coarse ``32x32``
      local nuclear-prominence correlation directly lifting ``nuclear_density_corr_32``.
    """

    _MACENKO_VH_VE: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
        "10X": ((0.6545, 0.6515, 0.3837), (0.2141, 0.9750, 0.0588)),
        "4X": ((0.6872, 0.6128, 0.3902), (0.1515, 0.9877, 0.0376)),
    }

    def __init__(
        self,
        *,
        mag: str = "10X",
        eps_od: float = 0.03,
        erode_px: int = 2,
        paired_mode: bool = True,
    ) -> None:
        super().__init__()
        self.mag = "4X" if str(mag).strip().upper().startswith("4X") else "10X"
        self.eps_od = float(eps_od)
        self.erode_px = max(0, int(erode_px))
        self.paired_mode = bool(paired_mode)
        self.prom_thr = 0.025 if self.mag == "4X" else 0.030
        self.sigmas: Tuple[float, ...] = (0.85, 1.75) if self.mag == "4X" else (1.5, 3.0)

        vh_raw, ve_raw = self._MACENKO_VH_VE[self.mag]
        vh = np.asarray(vh_raw, dtype=np.float64)
        vh = vh / np.linalg.norm(vh)
        ve = np.asarray(ve_raw, dtype=np.float64)
        ve = ve / np.linalg.norm(ve)
        m_mat = np.stack([vh, ve], axis=1)  # (3, 2)
        m_pinv = np.linalg.pinv(m_mat).astype(np.float32)  # (2, 3)
        self.register_buffer("m_pinv", torch.from_numpy(m_pinv))

        kx = torch.tensor(
            [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
            dtype=torch.float32,
        ) / 32.0
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

        for idx, s in enumerate(self.sigmas):
            k1d = _make_gaussian_1d_kernel(s)
            self.register_buffer(f"g1d_h_{idx}", k1d.view(1, 1, 1, -1))
            self.register_buffer(f"g1d_v_{idx}", k1d.view(1, 1, -1, 1))

    def _unmix_ch_ce(self, rgb_01: torch.Tensor, i0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        eps = self.eps_od
        num = rgb_01.clamp(0.0, 1.0) + eps
        den = (i0 + eps).clamp_min(eps + 0.1)
        # No upper clamp at 1.0 so bright pink stroma (R > I0_R) keeps live gradients back toward Hematoxylin
        od = -torch.log10((num / den).clamp_min(1e-4))  # (B, 3, H, W)
        pinv = self.m_pinv.to(device=od.device, dtype=torch.float32)
        c_h_lin = pinv[0, 0] * od[:, 0:1] + pinv[0, 1] * od[:, 1:2] + pinv[0, 2] * od[:, 2:3]
        c_e_lin = pinv[1, 0] * od[:, 0:1] + pinv[1, 1] * od[:, 1:2] + pinv[1, 2] * od[:, 2:3]
        # Leaky-positive projection prevents dead-ReLU zero-gradient traps on pink-washed student nuclei
        c_h = F.leaky_relu(c_h_lin, negative_slope=0.10)
        c_e = F.softplus(c_e_lin, beta=12.0)
        return c_h, c_e

    def _gauss_blur(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        kh = getattr(self, f"g1d_h_{idx}").to(device=x.device, dtype=x.dtype)
        kv = getattr(self, f"g1d_v_{idx}").to(device=x.device, dtype=x.dtype)
        rad = int(kh.shape[-1]) // 2
        h = F.pad(x, (rad, rad, 0, 0), mode="replicate")
        h = F.conv2d(h, kh)
        h = F.pad(h, (0, 0, rad, rad), mode="replicate")
        return F.conv2d(h, kv)

    def _scharr_mag(self, x: torch.Tensor) -> torch.Tensor:
        pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(pad, self.kx.to(device=x.device, dtype=x.dtype))
        gy = F.conv2d(pad, self.ky.to(device=x.device, dtype=x.dtype))
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=pred_m11.device.type, enabled=False):
            return self._forward_fp32(
                pred_m11.float(),
                target_m11.detach().float(),
                m_tissue=m_tissue,
                m_glass=m_glass,
            )

    def _forward_fp32(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p01 = (pred_m11.clamp(-1.0, 1.0) + 1.0) * 0.5
        t01 = (target_m11.clamp(-1.0, 1.0) + 1.0) * 0.5

        if m_tissue is None or m_glass is None:
            mg_auto, mt_auto = _compute_he_tissue_glass_masks_detached(target_m11)
            m_tis_in = mt_auto if m_tissue is None else m_tissue.detach().float()
            m_glass_in = mg_auto if m_glass is None else m_glass.detach().float()
        else:
            m_tis_in = m_tissue.detach().float()
            m_glass_in = m_glass.detach().float()

        m_tis_bin = (m_tis_in >= 0.5).float()
        m_core = _erode_binary_mask_2d(m_tis_bin, erode_px=self.erode_px)
        tis_px = float(m_core.sum().item())
        if tis_px < 64.0:
            zero = 0.0 * pred_m11.float().sum()
            return zero, {
                "ch_prom_dog": 0.0,
                "ch_prom_rim": 0.0,
                "ch_prom_q92": 0.0,
                "ch_prom_he": 0.0,
                "ch_prom_corr32": 0.0,
            }

        i0 = _estimate_i0_per_image_detached(t01, m_glass_in, mag=self.mag)
        c_h_p_raw, c_e_p_raw = self._unmix_ch_ce(p01, i0)
        c_h_t_raw, c_e_t_raw = self._unmix_ch_ce(t01, i0)

        # Pre-mask BEFORE any Gaussian/Scharr conv -> mathematically exact 0.0 glass gradient!
        c_h_p = c_h_p_raw * m_tis_bin
        c_e_p = c_e_p_raw * m_tis_bin
        c_h_t = (c_h_t_raw * m_tis_bin).detach()
        c_e_t = (c_e_t_raw * m_tis_bin).detach()

        prom_p_list: List[torch.Tensor] = []
        prom_t_list: List[torch.Tensor] = []
        for idx in range(len(self.sigmas)):
            prom_p_list.append(c_h_p - self._gauss_blur(c_h_p, idx))
            prom_t_list.append((c_h_t - self._gauss_blur(c_h_t, idx)).detach())

        prom_max_p = torch.stack(prom_p_list, dim=0).amax(dim=0)
        prom_max_t = torch.stack(prom_t_list, dim=0).amax(dim=0).detach()
        grad_ch_p = self._scharr_mag(c_h_p)
        grad_ch_t = self._scharr_mag(c_h_t).detach()
        grad_he_p = self._scharr_mag(c_h_p - c_e_p)
        grad_he_t = self._scharr_mag(c_h_t - c_e_t).detach()

        # Per-image q92(C_H), q92(prom) & physiological H/E ratio C_H / (C_E + 0.05)
        q92_terms: List[torch.Tensor] = []
        he_terms: List[torch.Tensor] = []
        dist_prom_terms: List[torch.Tensor] = []
        dist_rim_terms: List[torch.Tensor] = []
        for bi in range(int(pred_m11.shape[0])):
            sel = m_core[bi, 0] > 0.5
            cnt = int(sel.sum().item())
            if cnt < 64:
                continue
            ch_p_b = c_h_p[bi, 0, sel].float()
            ch_t_b = c_h_t[bi, 0, sel].float()
            ce_p_b = c_e_p[bi, 0, sel].float()
            ce_t_b = c_e_t[bi, 0, sel].float()
            pm_p_b = F.relu(prom_max_p[bi, 0, sel].float())
            pm_t_b = F.relu(prom_max_t[bi, 0, sel].float())

            q92_ch_p = torch.quantile(ch_p_b, 0.92)
            q92_ch_t = torch.quantile(ch_t_b, 0.92)
            q92_pm_p = torch.quantile(pm_p_b, 0.92)
            q92_pm_t = torch.quantile(pm_t_b, 0.92)
            q92_terms.append(torch.abs(q92_ch_p - q92_ch_t) + torch.abs(q92_pm_p - q92_pm_t))

            he_p = F.softplus(ch_p_b, beta=12.0).mean() / (ce_p_b.mean() + 0.05)
            he_t = F.softplus(ch_t_b, beta=12.0).mean() / (ce_t_b.mean() + 0.05)
            he_terms.append(torch.abs(he_p - he_t))

            if not self.paired_mode:
                dist_prom_terms.append(torch.abs(pm_p_b.mean() - pm_t_b.mean()))
                g_p_b = grad_ch_p[bi, 0, sel].float()
                g_t_b = grad_ch_t[bi, 0, sel].float()
                dist_rim_terms.append(
                    torch.abs(g_p_b.mean() - g_t_b.mean())
                    + 0.5 * torch.abs(torch.quantile(g_p_b, 0.90) - torch.quantile(g_t_b, 0.90))
                )

        if not q92_terms:
            zero = 0.0 * pred_m11.float().sum()
            return zero, {
                "ch_prom_dog": 0.0,
                "ch_prom_rim": 0.0,
                "ch_prom_q92": 0.0,
                "ch_prom_he": 0.0,
                "ch_prom_corr32": 0.0,
            }

        l_q92 = torch.stack(q92_terms).mean()
        l_he = torch.stack(he_terms).mean()
        l_corr32 = torch.zeros((), device=pred_m11.device, dtype=torch.float32)

        if self.paired_mode:
            dog_terms: List[torch.Tensor] = []
            pos_terms: List[torch.Tensor] = []
            for pp, pt in zip(prom_p_list, prom_t_list):
                w_nuc = (1.0 + 3.0 * (pt > self.prom_thr).float()) * m_core
                denom = w_nuc.sum().clamp_min(1.0)
                dog_terms.append(((pp - pt).abs() * w_nuc).sum() / denom)
                pos_terms.append(((F.relu(pp) - F.relu(pt)).abs() * w_nuc).sum() / denom)
            l_dog = torch.stack(dog_terms).mean() + 0.7 * torch.stack(pos_terms).mean()

            w_rim = (1.0 + 3.0 * (grad_ch_t > 0.04).float()) * m_core
            l_rim_ch = ((grad_ch_p - grad_ch_t).abs() * w_rim).sum() / w_rim.sum().clamp_min(1.0)
            w_gland = (1.0 + 3.0 * (grad_he_t > 0.05).float()) * m_core
            l_rim_he = ((grad_he_p - grad_he_t).abs() * w_gland).sum() / w_gland.sum().clamp_min(1.0)
            l_rim = l_rim_ch + 0.65 * l_rim_he
            total = 0.75 * l_dog + 0.85 * l_rim + 0.60 * l_q92 + 0.50 * l_he
        else:
            l_dog = torch.stack(dist_prom_terms).mean()
            l_rim = torch.stack(dist_rim_terms).mean()
            # Coarse 32x32 local nuclear prominence correlation (directly lifts nuclear_density_corr_32)
            h_img, w_img = int(prom_max_p.shape[-2]), int(prom_max_p.shape[-1])
            cell = 32 if min(h_img, w_img) >= 96 else max(8, min(h_img, w_img) // 3)
            p_cell = F.avg_pool2d(F.relu(prom_max_p) * m_core, kernel_size=cell, stride=cell)
            t_cell = F.avg_pool2d(F.relu(prom_max_t) * m_core, kernel_size=cell, stride=cell)
            m_cell = F.avg_pool2d(m_core, kernel_size=cell, stride=cell)
            corr_terms: List[torch.Tensor] = []
            for bi in range(int(pred_m11.shape[0])):
                sel_c = m_cell[bi, 0] >= 0.25
                if int(sel_c.sum().item()) >= 4:
                    vp = p_cell[bi, 0, sel_c]
                    vt = t_cell[bi, 0, sel_c]
                    vt_c = vt - vt.mean()
                    if float(vt_c.std(unbiased=False).item()) > 1e-4:
                        vp_c = vp - vp.mean()
                        denom = torch.sqrt((vp_c * vp_c).sum().clamp_min(1e-8) * (vt_c * vt_c).sum().clamp_min(1e-8))
                        corr = ((vp_c * vt_c).sum() / denom).clamp(-1.0, 1.0)
                        corr_terms.append(1.0 - corr)
            if corr_terms:
                l_corr32 = torch.stack(corr_terms).mean()
            total = 0.80 * l_q92 + 0.60 * l_dog + 0.60 * l_rim + 0.80 * l_he + 0.35 * l_corr32

        return total, {
            "ch_prom_dog": float(l_dog.detach().item()),
            "ch_prom_rim": float(l_rim.detach().item()),
            "ch_prom_q92": float(l_q92.detach().item()),
            "ch_prom_he": float(l_he.detach().item()),
            "ch_prom_corr32": float(l_corr32.detach().item()),
        }


class SoftNuclearDominanceDiceLoss(nn.Module):
    """Differentiable ±1 px tolerant soft nuclear Dice + Hematoxylin-dominance fraction loss.

    Targets ``downstream_parity.py`` ``paired_nuclear_dice_tol2`` and ``h_dominant_frac`` directly
    during student distillation with **0 extra inference/ONNX ops** and **exact 0.0 glass gradient**:

    - Unmixes Smooth-Shifted Beer-Lambert Optical Density into Macenko ``(C_H, C_E)`` with
      leaky-positive projection (no dead-ReLU trap on pink-washed nuclei).
    - Builds teacher-quantile-anchored differentiable nuclear masks mirroring
      ``extract_nuclear_morphometry`` (``C_H > max(abs_ch_thr, 0.90*q70_teacher)``, local
      Gaussian prominence, and ``C_H > 0.78*C_E`` dominance).
    - Combines exact Milletari soft Dice + ``3x3 max_pool2d`` ±1 px tolerant soft Dice (both
      exact ``0.0`` when ``pred == target``) with ``|mean(sigmoid(14*d_pred)) - mean(sigmoid(14*d_tea))|``
      where ``d = C_H - C_E``.
    - Executes strictly in FP32 with ``torch.amp.autocast(..., enabled=False)`` for BF16 safety.
    """

    _MACENKO_VH_VE: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
        "10X": ((0.6545, 0.6515, 0.3837), (0.2141, 0.9750, 0.0588)),
        "4X": ((0.6872, 0.6128, 0.3902), (0.1515, 0.9877, 0.0376)),
    }

    def __init__(
        self,
        *,
        mag: str = "10X",
        eps_od: float = 0.03,
        erode_px: int = 2,
    ) -> None:
        super().__init__()
        self.mag = "4X" if str(mag).strip().upper().startswith("4X") else "10X"
        self.eps_od = float(eps_od)
        self.erode_px = max(0, int(erode_px))
        self.abs_ch_thr = 0.14 if self.mag == "4X" else 0.15
        self.prom_thr = 0.025 if self.mag == "4X" else 0.030
        sigma = 1.15 if self.mag == "4X" else 2.00

        vh_raw, ve_raw = self._MACENKO_VH_VE[self.mag]
        vh = np.asarray(vh_raw, dtype=np.float64)
        vh = vh / np.linalg.norm(vh)
        ve = np.asarray(ve_raw, dtype=np.float64)
        ve = ve / np.linalg.norm(ve)
        m_pinv = np.linalg.pinv(np.stack([vh, ve], axis=1)).astype(np.float32)  # (2, 3)
        self.register_buffer("m_pinv", torch.from_numpy(m_pinv))

        k1d = _make_gaussian_1d_kernel(sigma)
        self.register_buffer("g1d_h", k1d.view(1, 1, 1, -1))
        self.register_buffer("g1d_v", k1d.view(1, 1, -1, 1))

    def _unmix_ch_ce(self, rgb_01: torch.Tensor, i0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        eps = self.eps_od
        num = rgb_01.clamp(0.0, 1.0) + eps
        den = (i0 + eps).clamp_min(eps + 0.1)
        od = -torch.log10((num / den).clamp_min(1e-4))
        pinv = self.m_pinv.to(device=od.device, dtype=torch.float32)
        c_h_lin = pinv[0, 0] * od[:, 0:1] + pinv[0, 1] * od[:, 1:2] + pinv[0, 2] * od[:, 2:3]
        c_e_lin = pinv[1, 0] * od[:, 0:1] + pinv[1, 1] * od[:, 1:2] + pinv[1, 2] * od[:, 2:3]
        c_h = F.leaky_relu(c_h_lin, negative_slope=0.10)
        c_e = F.softplus(c_e_lin, beta=12.0)
        return c_h, c_e

    def _gauss_blur(self, x: torch.Tensor) -> torch.Tensor:
        kh = self.g1d_h.to(device=x.device, dtype=x.dtype)
        kv = self.g1d_v.to(device=x.device, dtype=x.dtype)
        rad = int(kh.shape[-1]) // 2
        h = F.pad(x, (rad, rad, 0, 0), mode="replicate")
        h = F.conv2d(h, kh)
        h = F.pad(h, (0, 0, rad, rad), mode="replicate")
        return F.conv2d(h, kv)

    def forward(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=pred_m11.device.type, enabled=False):
            return self._forward_fp32(
                pred_m11.float(),
                target_m11.detach().float(),
                m_tissue=m_tissue,
                m_glass=m_glass,
            )

    def _forward_fp32(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        *,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p01 = (pred_m11.clamp(-1.0, 1.0) + 1.0) * 0.5
        t01 = (target_m11.clamp(-1.0, 1.0) + 1.0) * 0.5

        if m_tissue is None or m_glass is None:
            mg_auto, mt_auto = _compute_he_tissue_glass_masks_detached(target_m11)
            m_tis_in = mt_auto if m_tissue is None else m_tissue.detach().float()
            m_glass_in = mg_auto if m_glass is None else m_glass.detach().float()
        else:
            m_tis_in = m_tissue.detach().float()
            m_glass_in = m_glass.detach().float()

        m_tis_bin = (m_tis_in >= 0.5).float()
        m_core = _erode_binary_mask_2d(m_tis_bin, erode_px=self.erode_px)
        if float(m_core.sum().item()) < 64.0:
            zero = 0.0 * pred_m11.float().sum()
            return zero, {
                "nuc_dice_soft": 1.0,
                "nuc_dice_loss": 0.0,
                "nuc_hdom_l1": 0.0,
                "nuc_hdom_pred": 0.0,
                "nuc_hdom_tea": 0.0,
            }

        i0 = _estimate_i0_per_image_detached(t01, m_glass_in, mag=self.mag)
        c_h_p_raw, c_e_p_raw = self._unmix_ch_ce(p01, i0)
        c_h_t_raw, c_e_t_raw = self._unmix_ch_ce(t01, i0)

        # Pre-mask BEFORE spatial Gaussian/max_pool2d -> mathematically exact 0.0 glass gradient!
        c_h_p = c_h_p_raw * m_tis_bin
        c_e_p = c_e_p_raw * m_tis_bin
        c_h_t = (c_h_t_raw * m_tis_bin).detach()
        c_e_t = (c_e_t_raw * m_tis_bin).detach()

        prom_p = c_h_p - self._gauss_blur(c_h_p)
        prom_t = (c_h_t - self._gauss_blur(c_h_t)).detach()
        d_p = c_h_p - c_e_p
        d_t = (c_h_t - c_e_t).detach()
        d78_p = c_h_p - 0.78 * c_e_p
        d78_t = (c_h_t - 0.78 * c_e_t).detach()

        dice_losses: List[torch.Tensor] = []
        dice_vals: List[float] = []
        hdom_losses: List[torch.Tensor] = []
        hdom_p_vals: List[float] = []
        hdom_t_vals: List[float] = []
        eps = 1e-4

        for bi in range(int(pred_m11.shape[0])):
            mb = m_core[bi : bi + 1]
            sel = mb[0, 0] > 0.5
            if int(sel.sum().item()) < 64:
                continue

            # Teacher-anchored Hematoxylin quantile floor matching extract_nuclear_morphometry
            q70_t = torch.quantile(c_h_t[bi, 0, sel].float(), 0.70)
            thr_ch = torch.clamp(q70_t * 0.90, min=self.abs_ch_thr).detach()

            g_ch_p = torch.sigmoid(16.0 * (c_h_p[bi : bi + 1] - thr_ch))
            g_ch_t = torch.sigmoid(16.0 * (c_h_t[bi : bi + 1] - thr_ch)).detach()

            dom_p = torch.maximum(d78_p[bi : bi + 1], (prom_p[bi : bi + 1] - 2.2 * self.prom_thr) * 2.0)
            dom_t = torch.maximum(d78_t[bi : bi + 1], (prom_t[bi : bi + 1] - 2.2 * self.prom_thr) * 2.0).detach()
            g_dom_p = torch.sigmoid(14.0 * dom_p)
            g_dom_t = torch.sigmoid(14.0 * dom_t).detach()

            g_pm_p = torch.sigmoid(24.0 * (prom_p[bi : bi + 1] - self.prom_thr))
            g_pm_t = torch.sigmoid(24.0 * (prom_t[bi : bi + 1] - self.prom_thr)).detach()

            mp = (g_ch_p * g_dom_p * g_pm_p) * mb
            mt = (g_ch_t * g_dom_t * g_pm_t) * mb

            denom_sq = (mp * mp).sum() + (mt * mt).sum() + eps
            exact_dice = (2.0 * (mp * mt).sum() + eps) / denom_sq

            mp_dil = F.max_pool2d(mp, kernel_size=3, stride=1, padding=1)
            mt_dil = F.max_pool2d(mt, kernel_size=3, stride=1, padding=1)
            inter_pt = (mp * torch.minimum(mp, mt_dil)).sum()
            inter_tp = (mt * torch.minimum(mt, mp_dil)).sum()
            tol_dice = (inter_pt + inter_tp + eps) / denom_sq

            comb_dice = 0.5 * exact_dice + 0.5 * tol_dice
            dice_losses.append(1.0 - comb_dice)
            dice_vals.append(float(tol_dice.detach().item()))

            # Soft Hematoxylin dominance fraction balance: mean(sigmoid(14 * (C_H - C_E)))
            hdom_p = torch.sigmoid(14.0 * d_p[bi, 0, sel]).mean()
            hdom_t = torch.sigmoid(14.0 * d_t[bi, 0, sel]).mean().detach()
            hdom_losses.append(torch.abs(hdom_p - hdom_t))
            hdom_p_vals.append(float(hdom_p.detach().item()))
            hdom_t_vals.append(float(hdom_t.item()))

        if not dice_losses:
            zero = 0.0 * pred_m11.float().sum()
            return zero, {
                "nuc_dice_soft": 1.0,
                "nuc_dice_loss": 0.0,
                "nuc_hdom_l1": 0.0,
                "nuc_hdom_pred": 0.0,
                "nuc_hdom_tea": 0.0,
            }

        l_dice = torch.stack(dice_losses).mean()
        l_hdom = torch.stack(hdom_losses).mean()
        total = 0.75 * l_dice + 1.0 * l_hdom
        return total, {
            "nuc_dice_soft": float(np.mean(dice_vals)),
            "nuc_dice_loss": float(l_dice.detach().item()),
            "nuc_hdom_l1": float(l_hdom.detach().item()),
            "nuc_hdom_pred": float(np.mean(hdom_p_vals)),
            "nuc_hdom_tea": float(np.mean(hdom_t_vals)),
        }


def tissue_log_lapvar_loss(
    pred_m11: torch.Tensor,
    target_m11: torch.Tensor,
    *,
    m_tissue: Optional[torch.Tensor] = None,
    mag: str = "10X",
    eps: float = 1.0,
    min_target_var: float = 4.0,
    erode_px: int = 2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """1:1 native-resolution tissue log-Laplacian-variance loss (AGENTS.md Invariant #2).

    Computes ``|log(Var_tissue(∇² pred) + eps) - log(Var_tissue(∇² target) + eps)|`` on
    native 1:1 Rec.601 ``[0..255]`` luminance strictly inside eroded tissue masks:
    - Exact **0.0 gradient** on open brightfield glass (never injects glass noise).
    - **100% shift-invariant** across non-rigid cross-capture cover-glass warps (``GATE-CAL-02``).
    - Cures pure-L1 student & SR chromatin blur without sharpening overshoot.
    """
    _ = mag  # reserved for future mag-specific calibration
    p01 = (pred_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    t01 = (target_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5

    if m_tissue is None:
        _, m_tis_in = _compute_he_tissue_glass_masks_detached(target_m11)
    else:
        m_tis_in = m_tissue.detach().float()
    m_core = _erode_binary_mask_2d(m_tis_in, erode_px=erode_px)

    lum_p = (0.299 * p01[:, 0:1] + 0.587 * p01[:, 1:2] + 0.114 * p01[:, 2:3]) * 255.0
    lum_t = (0.299 * t01[:, 0:1] + 0.587 * t01[:, 1:2] + 0.114 * t01[:, 2:3]) * 255.0
    lap_p = _laplacian_3x3(lum_p)
    lap_t = _laplacian_3x3(lum_t).detach()

    losses: List[torch.Tensor] = []
    ratios: List[float] = []
    v_preds: List[float] = []
    v_tgts: List[float] = []
    eps_f = max(1e-3, float(eps))

    for bi in range(int(pred_m11.shape[0])):
        mb = m_core[bi : bi + 1]
        cnt = float(mb.sum().item())
        if cnt < 64.0:
            continue
        lt = lap_t[bi : bi + 1]
        mu_t = (lt * mb).sum() / cnt
        var_t = (((lt - mu_t) ** 2) * mb).sum() / cnt
        var_t_val = float(var_t.item())
        if var_t_val < float(min_target_var):
            continue

        lp = lap_p[bi : bi + 1]
        mu_p = (lp * mb).sum() / cnt
        var_p = (((lp - mu_p) ** 2) * mb).sum() / cnt
        losses.append(torch.abs(torch.log(var_p.clamp_min(0.0) + eps_f) - math.log(var_t_val + eps_f)))
        vp_val = float(var_p.detach().item())
        v_preds.append(vp_val)
        v_tgts.append(var_t_val)
        ratios.append(vp_val / max(var_t_val, 1e-6))

    if not losses:
        zero = 0.0 * pred_m11.float().sum()
        return zero, {"tissue_lap_ratio": 1.0, "tissue_lap_pred": 0.0, "tissue_lap_target": 0.0}

    loss = torch.stack(losses).mean()
    return loss, {
        "tissue_lap_ratio": round(float(np.mean(ratios)), 4),
        "tissue_lap_pred": round(float(np.mean(v_preds)), 3),
        "tissue_lap_target": round(float(np.mean(v_tgts)), 3),
    }


def sample_random_3x3_homography(
    batch: int,
    height: int,
    width: int,
    *,
    max_shift_px: float = 6.5,
    max_rot_deg: float = 0.4,
    max_persp: float = 1e-5,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Sample planar $3\\times 3$ homogeneous matrices ``H_src_to_dst`` (AGENTS.md Invariant #1)."""
    b = int(batch)
    cx = 0.5 * float(width - 1)
    cy = 0.5 * float(height - 1)
    mats = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1, 1)
    angles = (torch.rand(b, device=device) * 2.0 - 1.0) * math.radians(float(max_rot_deg))
    tx = (torch.rand(b, device=device) * 2.0 - 1.0) * float(max_shift_px)
    ty = (torch.rand(b, device=device) * 2.0 - 1.0) * float(max_shift_px)
    p1 = (torch.rand(b, device=device) * 2.0 - 1.0) * float(max_persp)
    p2 = (torch.rand(b, device=device) * 2.0 - 1.0) * float(max_persp)

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    mats[:, 0, 0] = cos_a
    mats[:, 0, 1] = -sin_a
    mats[:, 0, 2] = (1.0 - cos_a) * cx + sin_a * cy + tx
    mats[:, 1, 0] = sin_a
    mats[:, 1, 1] = cos_a
    mats[:, 1, 2] = -sin_a * cx + (1.0 - cos_a) * cy + ty
    mats[:, 2, 0] = p1
    mats[:, 2, 1] = p2
    mats[:, 2, 2] = 1.0
    return mats


def warp_tensor_3x3(
    x: torch.Tensor,
    H_3x3: torch.Tensor,
    *,
    padding_mode: str = "border",
    mode: str = "bilinear",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable $3\\times 3$ perspective warp returning ``(warped, valid_mask_1ch)``."""
    b, _, h, w = x.shape
    dev = x.device
    H_inv = torch.linalg.inv(H_3x3.to(device=dev, dtype=torch.float32))

    ys = torch.arange(h, device=dev, dtype=torch.float32)
    xs = torch.arange(w, device=dev, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    hom = torch.stack([grid_x, grid_y, ones], dim=-1).view(1, h * w, 3).expand(b, -1, -1)

    src = torch.bmm(hom, H_inv.transpose(1, 2))
    denom = src[..., 2:3].clamp_min(1e-6)
    sx = src[..., 0] / denom[..., 0]
    sy = src[..., 1] / denom[..., 0]

    # Exact pixel-center box coordinates matching align_corners=False
    gx = (2.0 * (sx + 0.5) / float(w)) - 1.0
    gy = (2.0 * (sy + 0.5) / float(h)) - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(b, h, w, 2)

    warped = F.grid_sample(
        x.float(),
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )
    in_bounds = ((sx >= 1.5) & (sx <= float(w) - 2.5) & (sy >= 1.5) & (sy <= float(h) - 2.5)).float()
    valid = in_bounds.view(b, 1, h, w)
    # Erode valid interior by 2 px so border interpolation never leaks into equivariance loss
    valid = 1.0 - F.max_pool2d(1.0 - valid, kernel_size=5, stride=1, padding=2)
    return warped, valid.clamp(0.0, 1.0)


def _laplacian_3x3(x: torch.Tensor) -> torch.Tensor:
    c = int(x.shape[1])
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    return F.conv2d(F.pad(x.float(), (1, 1, 1, 1), mode="replicate"), k, groups=c)


def temporal_equivariance_3x3_loss(
    student: nn.Module,
    x_tho_m11: torch.Tensor,
    pred_curr_m11: torch.Tensor,
    *,
    max_shift_px: float = 6.5,
    max_rot_deg: float = 0.4,
    max_log_gain: float = 0.09,
    noise_std: float = 0.012,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """EDGE-03 Zero-Cost $3\\times 3$ Sub-Pixel & Exposure Breathing Equivariance Loss.

    Synthesizes realistic MKTV8 next-frame perturbations (planar 3x3 sub-pixel stage
    motion + ±9% auto-exposure breathing + CMOS noise) and enforces intensity + Laplacian
    equivariance on the student with 0.00 ms extra inference cost.
    """
    b, _, h, w = x_tho_m11.shape
    dev = x_tho_m11.device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

    with torch.no_grad():
        H = sample_random_3x3_homography(
            b, h, w, max_shift_px=max_shift_px, max_rot_deg=max_rot_deg, device=dev
        )
        x01 = (x_tho_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
        log_g = (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * float(max_log_gain)
        x_photo = (x01 * torch.exp(log_g)).clamp(0.0, 1.0)
        x_warp01, valid = warp_tensor_3x3(x_photo, H, padding_mode="border", mode="bicubic")
        x_warp01 = x_warp01.clamp(0.0, 1.0)
        if float(noise_std) > 0.0:
            sig = torch.rand((b, 1, 1, 1), device=dev) * float(noise_std)
            x_warp01 = (x_warp01 + torch.randn_like(x_warp01) * sig).clamp(0.0, 1.0)
        x_next_m11 = x_warp01 * 2.0 - 1.0

    # Freeze BN running stats on synthetic warped/noisy next-frame so BN tracks pure native THÔ
    with _freeze_bn_stats(student), torch.amp.autocast(
        device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled
    ):
        pred_next_m11 = student(x_next_m11)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        pred_curr_warped, _ = warp_tensor_3x3(
            pred_curr_m11.detach().float(), H, padding_mode="border", mode="bicubic"
        )
        pred_curr_warped = pred_curr_warped.clamp(-1.0, 1.0)
        denom = (valid.sum() * float(pred_next_m11.shape[1])).clamp_min(1.0)
        l_pix = ((pred_next_m11.float() - pred_curr_warped).abs() * valid).sum() / denom
        # Mid-frequency chromatin band Laplacian (2x box pool) where bicubic preserves >90% MTF
        # eliminating the 66.5% high-frequency bilinear blur bias (HIGH-W2-06 & OPUS-MED-06).
        pred_next_mid = F.avg_pool2d(pred_next_m11.float(), kernel_size=2, stride=2)
        pred_curr_mid = F.avg_pool2d(pred_curr_warped, kernel_size=2, stride=2)
        valid_mid = (F.avg_pool2d(valid, kernel_size=2, stride=2) >= 0.99).float()
        denom_mid = (valid_mid.sum() * float(pred_next_m11.shape[1])).clamp_min(1.0)
        l_lap = ((_laplacian_3x3(pred_next_mid) - _laplacian_3x3(pred_curr_mid)).abs() * valid_mid).sum() / denom_mid
        return l_pix + 0.5 * l_lap


# =============================================================================
# 4. THÔ Distillation Dataset (Memmap Bank or Raw Slide Directory)
# =============================================================================
class ThoDistillDataset(torch.utils.data.Dataset):
    """Samples native ``THÔ`` patches from a memmap bank (``{split}_tho.npy``) or slide dir."""

    def __init__(
        self,
        *,
        bank_dir: Optional[str] = None,
        slides_dir: Optional[str] = None,
        split: str = "train",
        crop: int = 256,
        length: Optional[int] = None,
        augment: bool = True,
        seed: int = 2026,
        offset: int = 0,
        tho_gain_range: Tuple[float, float] = (0.85, 1.20),
        tho_offset_range: float = 0.025,
    ) -> None:
        self.bank_dir = Path(bank_dir) if bank_dir else None
        self.slides_dir = Path(slides_dir) if slides_dir else None
        self.split = str(split)
        self.crop = (int(crop) // 8) * 8
        if self.crop < 32:
            raise ValueError(f"crop must be >= 32 (divisible by 8), got {crop}")
        self.augment = bool(augment)
        self.seed = int(seed)
        self.offset = int(offset)
        self.tho_gain_range = (float(tho_gain_range[0]), float(tho_gain_range[1]))
        self.tho_offset_range = float(tho_offset_range)

        self._mm: Optional[np.ndarray] = None
        self._pid: Optional[int] = None
        self._slides: List[Path] = []
        self._slide_cache: Dict[int, np.ndarray] = {}

        if self.bank_dir is not None:
            npy_path = self.bank_dir / f"{self.split}_tho.npy"
            if not npy_path.is_file():
                raise FileNotFoundError(f"THÔ memmap bank not found: {npy_path}")
            shape = _npy_shape(npy_path)
            self.n_items = int(shape[0])
            if self.n_items == 0:
                raise ValueError(f"Empty THÔ bank: {npy_path}")
            if min(shape[1], shape[2]) < self.crop:
                raise ValueError(f"crop={self.crop} exceeds bank patch size {shape[1:3]}")
        elif self.slides_dir is not None:
            self._slides = sorted(
                p for p in self.slides_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
            )
            self.n_items = len(self._slides)
            if self.n_items == 0:
                raise ValueError(f"No valid slide images found in {self.slides_dir}")
        else:
            raise ValueError("Provide either bank_dir or slides_dir")

        self.length = int(length) if length is not None else self.n_items

    def _open(self) -> None:
        if self.bank_dir is None:
            return
        pid = os.getpid()
        if self._mm is None or self._pid != pid:
            self._mm = np.load(str(self.bank_dir / f"{self.split}_tho.npy"), mmap_mode="r")
            self._pid = pid

    def _get_source_image(self, idx: int) -> np.ndarray:
        if self.bank_dir is not None:
            self._open()
            assert self._mm is not None
            return self._mm[idx]
        if idx not in self._slide_cache:
            if len(self._slide_cache) >= 8:
                self._slide_cache.pop(next(iter(self._slide_cache)))
            rgb01, _ = normalize_pixel_pitch(load_native_rgb_01(self._slides[idx]))
            self._slide_cache[idx] = np.clip(rgb01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return self._slide_cache[idx]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> torch.Tensor:
        eff_idx = int(idx) + self.offset
        mix = ((self.seed * 1000003) ^ (eff_idx * 2654435761)) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(mix)
        src_idx = int(rng.integers(0, self.n_items)) if self.augment else (int(idx) % self.n_items)
        img = self._get_source_image(src_idx)
        h, w = int(img.shape[0]), int(img.shape[1])
        if h < self.crop or w < self.crop:
            pad_h = max(0, self.crop - h)
            pad_w = max(0, self.crop - w)
            img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            h, w = int(img.shape[0]), int(img.shape[1])
        if self.augment:
            y0 = int(rng.integers(0, h - self.crop + 1)) if h > self.crop else 0
            x0 = int(rng.integers(0, w - self.crop + 1)) if w > self.crop else 0
        else:
            y0 = (h - self.crop) // 2
            x0 = (w - self.crop) // 2
        patch = np.array(img[y0 : y0 + self.crop, x0 : x0 + self.crop], dtype=np.uint8, copy=True)
        t_01 = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
        if self.augment:
            k = int(rng.integers(0, 4))
            if k:
                t_01 = torch.rot90(t_01, k, (1, 2))
            if rng.random() < 0.5:
                t_01 = torch.flip(t_01, (2,))
            gain = float(rng.uniform(self.tho_gain_range[0], self.tho_gain_range[1]))
            offs = rng.uniform(-self.tho_offset_range, self.tho_offset_range, size=(3, 1, 1)).astype(np.float32)
            t_01 = (t_01 * gain + torch.from_numpy(offs)).clamp(0.0, 1.0)
        return t_01 * 2.0 - 1.0


# =============================================================================
# 5. FP16 WebGPU Stability Audit & Safe ONNX Export
# =============================================================================
@torch.no_grad()
def verify_fp16_stability(
    student: _BaseEdgeStudent,
    *,
    max_act_limit: float = 1024.0,
    max_diff_limit: float = 0.03,
) -> Dict[str, Any]:
    """Stress-test a fused student copy in pure FP16 (simulating Chrome WebGPU f16 WGSL).

    Runs 3 worst-case pathology stress inputs — dark tissue fold touching top border ``y=0``,
    bright Mie glare + alternating ``[-1, +1]`` checkerboard edges, and a non-mod-8 frame
    ``(68, 72)`` — checking every intermediate layer activation and fused conv weight against
    FP16 overflow (``<< 65504``), NaN/Inf, and FP16-vs-FP32 drift.
    """
    fused_32 = copy.deepcopy(student).cpu().eval().deploy_fuse()
    fused_16 = copy.deepcopy(fused_32).half()

    max_abs_weight = 0.0
    for p in fused_32.parameters():
        if p.numel() > 0:
            max_abs_weight = max(max_abs_weight, float(p.detach().abs().max().item()))

    # Stress 1: dark tissue fold (-0.95) abutting y=0 zero-pad border against bright glass (+0.80)
    x_fold = torch.full((1, 3, 96, 96), 0.80, dtype=torch.float32)
    x_fold[:, :, :32, 24:72] = -0.95
    # Stress 2: Mie glare (+1.0) + high-contrast [-1, +1] checkerboard edges
    yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
    cb = (((yy // 2 + xx // 2) % 2).float() * 2.0 - 1.0).view(1, 1, 96, 96).expand(1, 3, 96, 96).clone()
    cb[:, :, 16:48, 16:48] = 1.0
    cb[:, :, 48:80, 48:80] = -1.0
    # Stress 3: non-mod-8 frame with dark top-left border & bright bottom-right glare
    x_odd = torch.full((1, 3, 68, 72), -0.92, dtype=torch.float32)
    x_odd[:, :, 34:, 36:] = 0.98

    max_abs_act = 0.0
    n_nonfinite = 0
    max_diff = 0.0
    hooks: List[Any] = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        nonlocal max_abs_act, n_nonfinite
        tensors = out if isinstance(out, (tuple, list)) else (out,)
        for t in tensors:
            if not isinstance(t, torch.Tensor):
                continue
            if not bool(torch.isfinite(t).all().item()):
                n_nonfinite += 1
            elif t.numel() > 0:
                val = float(t.detach().float().abs().max().item())
                if val > max_abs_act:
                    max_abs_act = val

    for mod in fused_16.modules():
        if mod is not fused_16:
            hooks.append(mod.register_forward_hook(_hook))

    try:
        for x32 in (x_fold, cb, x_odd):
            y32 = fused_32(x32)
            y16 = fused_16(x32.half())
            if not bool(torch.isfinite(y32).all().item()) or not bool(torch.isfinite(y16).all().item()):
                n_nonfinite += 1
            else:
                diff = float((y32.float() - y16.float()).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
    finally:
        for h in hooks:
            h.remove()

    fp16_safe = bool(
        n_nonfinite == 0
        and max_abs_act < float(max_act_limit)
        and max_abs_weight < 512.0
        and max_diff <= float(max_diff_limit)
    )
    return {
        "fp16_safe": fp16_safe,
        "fp16_max_abs_act": round(max_abs_act, 4),
        "fp16_max_abs_weight": round(max_abs_weight, 4),
        "fp16_vs_fp32_max_diff": round(max_diff, 6),
        "fp16_nonfinite_tensors": int(n_nonfinite),
    }


def export_student_onnx(
    student: _BaseEdgeStudent,
    onnx_path: Path,
    *,
    input_hw: Tuple[int, int] = (1080, 1920),
    opset: int = 17,
    dynamic_axes: bool = True,
) -> Dict[str, Any]:
    """Fuse a copy of ``student``, audit FP16 WebGPU stability, and export ONNX (safe fallback if onnx absent)."""
    status: Dict[str, Any] = {
        "onnx_exported": False,
        "onnx_path": str(onnx_path),
        "arch": student.arch_name,
        "gate_mode": getattr(student, "gate_mode", "glu"),
        "act_clamp": float(getattr(student, "act_clamp", 32.0)),
        "opset": int(opset),
    }
    try:
        status.update(verify_fp16_stability(student))
    except Exception as exc:
        status["fp16_safe"] = False
        status["fp16_audit_error"] = str(exc)
    if importlib.util.find_spec("onnx") is None:
        status["reason"] = "onnx package not installed; saved fused .pth instead"
        return status

    fused = copy.deepcopy(student).cpu().eval().deploy_fuse()
    h, w = int(input_hw[0]), int(input_hw[1])
    dummy = torch.randn(1, 3, h, w, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = onnx_path.with_name(onnx_path.name + ".tmp")

    export_kwargs: Dict[str, Any] = {
        "opset_version": int(opset),
        "input_names": ["tho_rgb_m11"],
        "output_names": ["he_rgb_m11"],
        "do_constant_folding": True,
    }
    if dynamic_axes:
        export_kwargs["dynamic_axes"] = {
            "tho_rgb_m11": {0: "batch", 2: "height", 3: "width"},
            "he_rgb_m11": {0: "batch", 2: "height", 3: "width"},
        }
    # Prefer legacy TorchScript exporter when PyTorch 2.x exposes dynamo=False (no onnxscript req)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    try:
        with torch.no_grad():
            torch.onnx.export(fused, (dummy,), str(tmp_path), **export_kwargs)
        os.replace(tmp_path, onnx_path)
        size_kb = round(onnx_path.stat().st_size / 1024.0, 2)
        status.update(
            {
                "onnx_exported": True,
                "fp32_size_kb": size_kb,
                "params": fused.count_parameters(),
                "estimated_fp16_kb": round(fused.count_parameters() * 2.0 / 1024.0, 2),
            }
        )
        # Verify zero ReflectPad nodes via onnx graph inspection
        try:
            import onnx  # type: ignore[import-not-found]

            model_proto = onnx.load(str(onnx_path))
            reflect_nodes = [
                n.name
                for n in model_proto.graph.node
                if n.op_type == "Pad"
                and any(
                    a.name == "mode" and a.s.decode("utf-8", errors="ignore") == "reflect"
                    for a in n.attribute
                )
            ]
            status["reflect_pad_nodes"] = len(reflect_nodes)
            status["op_types"] = sorted({n.op_type for n in model_proto.graph.node})
        except Exception:
            pass
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        status["reason"] = f"onnx export failed gracefully: {exc}"
    return status


def _glass_matched_dust_lock(
    in_01: np.ndarray,
    out_01: np.ndarray,
    *,
    max_dust_area: int,
    enable_scratch: bool = True,
    enable_bubble: bool = True,
) -> np.ndarray:
    """Apply Guard v2 dust/scratch/bubble lock after Beer-Lambert glass exposure/chroma alignment.

    Neutralizes ``ThoDistillDataset`` photometric ``gain/offs`` jitter (and dark vignette corners)
    onto the Teacher's local H&E glass background before running ``apply_isolated_micro_dust_lock``:
    eliminates the bright/purple halo patch artifact (``max_err=36/255``) AND prevents chroma
    blindness when source glass tint exceeds ``0.08`` (OPUS-HIGH-03).
    """
    lum_in = 0.299 * in_01[..., 0] + 0.587 * in_01[..., 1] + 0.114 * in_01[..., 2]
    lum_out = 0.299 * out_01[..., 0] + 0.587 * out_01[..., 1] + 0.114 * out_01[..., 2]
    chroma_out = out_01.max(axis=-1) - out_01.min(axis=-1)

    q70 = float(np.percentile(lum_in, 70))
    glass_cand = (lum_in >= q70) & (lum_out >= 0.45) & (chroma_out < 0.08)
    if int(glass_cand.sum()) < 64:
        glass_cand = lum_in >= float(np.percentile(lum_in, 80))

    bg_in = np.median(in_01[glass_cand], axis=0).astype(np.float32)
    bg_out = np.median(out_01[glass_cand], axis=0).astype(np.float32)
    # Keep neutral target glass ratio if out_01 glass estimate looks chromatically stained
    if float(bg_out.max() - bg_out.min()) > 0.07:
        bg_l = float(0.299 * bg_out[0] + 0.587 * bg_out[1] + 0.114 * bg_out[2])
        bg_out = np.full(3, max(0.50, min(0.95, bg_l)), dtype=np.float32)

    scale_rgb = np.clip(bg_out / np.maximum(bg_in, 0.20), 0.55, 1.85).astype(np.float32)
    in_matched = np.clip(in_01 * scale_rgb[None, None, :], 0.0, 1.0).astype(np.float32)
    return apply_isolated_micro_dust_lock(
        in_matched,
        out_01,
        max_dust_area=max_dust_area,
        enable_scratch=enable_scratch,
        enable_bubble=enable_bubble,
    )


# =============================================================================
# 6. Online Distillation Trainer
# =============================================================================
class RealtimeDistillTrainer:
    """0.00-px paired online distiller: Frozen Teacher (+ Guard v2) -> RepAttoHE / MicroHEWebGPU."""

    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        if self.dev.type == "cuda":
            torch.cuda.manual_seed_all(a.seed)

        self.teacher = load_generator(a.teacher_ckpt, device=self.dev)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self._teacher_feat_layer = self.teacher._res_start + min(4, self.teacher.n_blocks)
        teacher_ch = int(self.teacher.ngf) * 4

        self.student = build_student(
            a.arch,
            gate_mode=str(getattr(a, "gate_mode", "glu")),
            act_clamp=float(getattr(a, "act_clamp", 32.0)),
            bn_eps=float(getattr(a, "bn_eps", 1e-3)),
        ).to(self.dev)
        self.student_ema = copy.deepcopy(self.student).eval()
        for p in self.student_ema.parameters():
            p.requires_grad_(False)

        # Optional 1/4-scale intermediate feature projector (train-only; 0 inference cost!)
        self.lambda_feat = float(getattr(a, "lambda_feat", 0.5))
        self.feat_proj: Optional[nn.Conv2d] = None
        if self.lambda_feat > 0.0:
            self.feat_proj = nn.Conv2d(self.student.c2, teacher_ch, kernel_size=1).to(self.dev)

        # Optional warm-start from pre-trained unfused student checkpoint (--resume-student, GATE-CAL-04)
        self._warm_started = False
        resume_stu = str(getattr(a, "resume_student", "") or "").strip()
        if resume_stu:
            self._warm_start_from_student_ckpt(Path(resume_stu))

        params: List[nn.Parameter] = list(self.student.parameters())
        if self.feat_proj is not None:
            params.extend(self.feat_proj.parameters())
        self.opt = torch.optim.AdamW(params, lr=float(a.lr), betas=(0.9, 0.99), weight_decay=1e-4)

        self.haar_loss = HaarWaveletHFLoss(
            hf_weight=float(getattr(a, "lambda_haar_hf", 3.0)),
            ll_weight=float(getattr(a, "lambda_haar_ll", 0.25)),
        ).to(self.dev)
        self.od_grad_loss = BeerLambertODGradHaarLoss(mag=a.mag).to(self.dev)
        self.ch_prom_loss = BeerLambertHematoxylinProminenceLoss(mag=a.mag, paired_mode=True).to(self.dev)
        self.nuc_dice_loss = SoftNuclearDominanceDiceLoss(mag=a.mag).to(self.dev)
        self.w_od_grad = max(0.0, float(getattr(a, "w_od_grad", 0.50)))
        self.w_log_lapvar = max(0.0, float(getattr(a, "w_log_lapvar", 0.25)))
        self.w_ch_prom = max(0.0, float(getattr(a, "w_ch_prom", 0.45)))
        self.w_nuc_dice = max(0.0, float(getattr(a, "w_nuc_dice", 0.0)))
        self.lambda_l1 = float(getattr(a, "lambda_l1", 1.0))
        self.lambda_temp = float(getattr(a, "lambda_temp", 0.5))
        self.dust_lock_area = resolve_dust_lock_area(
            getattr(a, "dust_lock", None), mag=a.mag, ckpt_path=a.teacher_ckpt
        )

        self.amp = self.dev.type == "cuda" and bool(a.amp)
        self.amp_dtype = torch.bfloat16 if (self.amp and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = self.amp and self.amp_dtype == torch.float16
        self.scaler = _make_grad_scaler(enabled=use_scaler)

        self.it = 0
        self.best_val = float("inf")
        self.run = Path(a.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / "panels").mkdir(exist_ok=True)
        self.drive = Path(a.drive_dir) if getattr(a, "drive_dir", "") else None
        self._dust_pool = ThreadPoolExecutor(max_workers=min(8, max(1, os.cpu_count() or 2)))

    def _warm_start_from_student_ckpt(self, ckpt_path: Path) -> None:
        """Warm-start ``student`` & ``student_ema`` from an unfused student checkpoint (it=0, fresh opt)."""
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"--resume-student checkpoint not found: {ckpt_path}")
        payload = torch.load(str(ckpt_path), map_location=self.dev, weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported --resume-student checkpoint format at {ckpt_path}")
        if bool(payload.get("is_fused", False)):
            raise ValueError(
                f"Cannot warm-start training from deploy_fuse() checkpoint {ckpt_path}; "
                "pass an unfused student_best.pth or student_last.pth instead."
            )
        ckpt_arch = str(payload.get("arch", self.student.arch_name)).strip().lower()
        if ckpt_arch != self.student.arch_name:
            raise RuntimeError(
                f"--resume-student arch mismatch: checkpoint has arch={ckpt_arch!r}, "
                f"trainer configured with arch={self.student.arch_name!r}"
            )
        ckpt_gate = str(payload.get("gate_mode", "simple")).strip().lower()
        if ckpt_gate != self.student.gate_mode:
            raise RuntimeError(
                f"--resume-student gate_mode mismatch: checkpoint has gate_mode={ckpt_gate!r}, "
                f"trainer configured with gate_mode={self.student.gate_mode!r}"
            )
        sd_init = payload.get("student_ema") or payload.get("student")
        if not isinstance(sd_init, dict):
            raise ValueError(f"Checkpoint {ckpt_path} missing 'student_ema'/'student' state_dict")
        self.student.load_state_dict(sd_init, strict=True)
        self.student_ema.load_state_dict(sd_init, strict=True)
        if self.feat_proj is not None and isinstance(payload.get("feat_proj"), dict):
            try:
                self.feat_proj.load_state_dict(payload["feat_proj"], strict=True)
            except Exception:
                pass
        self._warm_started = True
        print(
            f"[distill] warm-started {self.student.arch_name} (gate={self.student.gate_mode}) "
            f"from {ckpt_path} (source it={payload.get('it', '?')})",
            flush=True,
        )

    def lr_at(self, it: int) -> float:
        return lr_cosine_with_floor(
            it,
            self.a.iters,
            self.a.lr,
            decay_start=0.10,
            min_lr_ratio=float(getattr(self.a, "min_lr_ratio", 0.05)),
        )

    @torch.no_grad()
    def _teacher_targets(self, x_tho: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate 0.00-px paired Teacher target (with Guard v2 dust-lock) & 1/4-scale feature."""
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)
        with ac:
            y_tea, feats = self.teacher.forward_with_feats(x_tho, [self._teacher_feat_layer])
        y_tea_f = y_tea.float().clamp(-1.0, 1.0)
        feat_tea = feats[0].detach().float()

        if self.dust_lock_area > 0:
            x_np = ((x_tho.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 2, 3, 1).cpu().numpy()
            y_np = ((y_tea_f + 1.0) * 0.5).permute(0, 2, 3, 1).cpu().numpy()

            def _lock_one(pair: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
                in_01, out_01 = pair
                return _glass_matched_dust_lock(
                    in_01,
                    out_01,
                    max_dust_area=self.dust_lock_area,
                    enable_scratch=True,
                    enable_bubble=True,
                )

            locked = list(self._dust_pool.map(_lock_one, [(x_np[i], y_np[i]) for i in range(x_np.shape[0])]))
            locked_arr = np.stack(locked, axis=0).astype(np.float32)
            y_tea_f = torch.from_numpy(locked_arr).permute(0, 3, 1, 2).to(self.dev) * 2.0 - 1.0

        return y_tea_f, feat_tea

    def step(self, x_tho: torch.Tensor) -> Dict[str, float]:
        lr = self.lr_at(self.it)
        for pg in self.opt.param_groups:
            pg["lr"] = lr

        self.student.train()
        if self.feat_proj is not None:
            self.feat_proj.train()

        y_tea, feat_tea = self._teacher_targets(x_tho)
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        with ac:
            y_stu, feat_stu = self.student.forward_with_feat(x_tho)
            loss_l1 = F.l1_loss(y_stu.float(), y_tea.float())
            loss_haar, haar_logs = self.haar_loss(y_stu, y_tea)

            m_glass_t: Optional[torch.Tensor] = None
            m_tis_t: Optional[torch.Tensor] = None
            if (
                self.w_od_grad > 0.0
                or self.w_log_lapvar > 0.0
                or self.w_ch_prom > 0.0
                or self.w_nuc_dice > 0.0
            ):
                m_glass_t, m_tis_t = _compute_he_tissue_glass_masks_detached(y_tea)

            loss_od_grad = torch.zeros((), device=self.dev, dtype=torch.float32)
            od_grad_logs: Dict[str, float] = {"od_grad_scharr": 0.0, "od_grad_haar": 0.0}
            if self.w_od_grad > 0.0:
                loss_od_grad, od_grad_logs = self.od_grad_loss(
                    y_stu, y_tea, m_tissue=m_tis_t, m_glass=m_glass_t
                )

            loss_log_lap = torch.zeros((), device=self.dev, dtype=torch.float32)
            lap_logs: Dict[str, float] = {"tissue_lap_ratio": 1.0}
            if self.w_log_lapvar > 0.0:
                loss_log_lap, lap_logs = tissue_log_lapvar_loss(
                    y_stu, y_tea, m_tissue=m_tis_t, mag=self.a.mag
                )

            loss_ch_prom = torch.zeros((), device=self.dev, dtype=torch.float32)
            ch_prom_logs: Dict[str, float] = {
                "ch_prom_dog": 0.0,
                "ch_prom_rim": 0.0,
                "ch_prom_q92": 0.0,
                "ch_prom_he": 0.0,
                "ch_prom_corr32": 0.0,
            }
            if self.w_ch_prom > 0.0:
                loss_ch_prom, ch_prom_logs = self.ch_prom_loss(
                    y_stu, y_tea, m_tissue=m_tis_t, m_glass=m_glass_t
                )

            loss_nuc_dice = torch.zeros((), device=self.dev, dtype=torch.float32)
            nuc_dice_logs: Dict[str, float] = {
                "nuc_dice_soft": 1.0,
                "nuc_dice_loss": 0.0,
                "nuc_hdom_l1": 0.0,
                "nuc_hdom_pred": 0.0,
                "nuc_hdom_tea": 0.0,
            }
            if self.w_nuc_dice > 0.0:
                loss_nuc_dice, nuc_dice_logs = self.nuc_dice_loss(
                    y_stu, y_tea, m_tissue=m_tis_t, m_glass=m_glass_t
                )

            loss_feat = torch.zeros((), device=self.dev, dtype=torch.float32)
            if self.feat_proj is not None and self.lambda_feat > 0.0:
                proj_stu = self.feat_proj(feat_stu.float())
                if proj_stu.shape[-2:] != feat_tea.shape[-2:]:
                    proj_stu = F.interpolate(
                        proj_stu, size=feat_tea.shape[-2:], mode="bilinear", align_corners=False
                    )
                loss_feat = F.l1_loss(
                    F.normalize(proj_stu, dim=1, eps=1e-6),
                    F.normalize(feat_tea, dim=1, eps=1e-6),
                )

            loss_temp = torch.zeros((), device=self.dev, dtype=torch.float32)
            if self.lambda_temp > 0.0:
                loss_temp = temporal_equivariance_3x3_loss(
                    self.student,
                    x_tho,
                    y_stu,
                    max_shift_px=float(getattr(self.a, "temp_shift_px", 6.5)),
                    max_rot_deg=float(getattr(self.a, "temp_rot_deg", 0.4)),
                    max_log_gain=float(getattr(self.a, "temp_log_gain", 0.09)),
                    noise_std=float(getattr(self.a, "temp_noise_std", 0.012)),
                    amp_enabled=self.amp,
                    amp_dtype=self.amp_dtype,
                )

            loss = (
                self.lambda_l1 * loss_l1
                + loss_haar
                + self.w_od_grad * loss_od_grad
                + self.w_log_lapvar * loss_log_lap
                + self.w_ch_prom * loss_ch_prom
                + self.w_nuc_dice * loss_nuc_dice
                + self.lambda_feat * loss_feat
                + self.lambda_temp * loss_temp
            )

        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        clip_params = list(self.student.parameters())
        if self.feat_proj is not None:
            clip_params.extend(self.feat_proj.parameters())
        torch.nn.utils.clip_grad_norm_(clip_params, max_norm=5.0)
        self.scaler.step(self.opt)
        self.scaler.update()

        ema_step = None if self._warm_started else self.it
        ema_update(
            self.student_ema,
            self.student,
            float(getattr(self.a, "ema", 0.995)),
            step=ema_step,
            warm_started=self._warm_started,
        )

        vals: Dict[str, float] = {
            "loss": float(loss.detach().item()),
            "l1": float(loss_l1.detach().item()),
            "od_grad": float(loss_od_grad.detach().item()),
            "log_lapvar": float(loss_log_lap.detach().item()),
            "ch_prom": float(loss_ch_prom.detach().item()),
            "nuc_dice": float(loss_nuc_dice.detach().item()),
            "tissue_lap_ratio": float(lap_logs.get("tissue_lap_ratio", 1.0)),
            "feat": float(loss_feat.detach().item()),
            "temp": float(loss_temp.detach().item()),
            "lr": lr,
        }
        vals.update(haar_logs)
        vals.update(od_grad_logs)
        vals.update(ch_prom_logs)
        vals.update(nuc_dice_logs)
        self.it += 1
        if not all(math.isfinite(v) for v in vals.values()):
            raise FloatingPointError(f"non-finite distill loss at iter {self.it}: {vals}")
        return vals

    @torch.no_grad()
    def evaluate_and_panel(self, val_ds: Optional[ThoDistillDataset], max_samples: int = 32) -> Optional[Dict[str, float]]:
        if val_ds is None or len(val_ds) == 0:
            return None
        self.student_ema.eval()
        n = min(int(max_samples), len(val_ds))
        l1_vals: List[float] = []
        hf_vals: List[float] = []
        tis_lap_s: List[float] = []
        tis_lap_t: List[float] = []
        nuc_dice_vals: List[float] = []
        nuc_hdom_p_vals: List[float] = []
        nuc_hdom_t_vals: List[float] = []
        rows: List[np.ndarray] = []
        nonfinite_px = 0

        for i in range(n):
            x = val_ds[i].unsqueeze(0).to(self.dev)
            y_tea, _ = self._teacher_targets(x)
            y_stu_raw = self.student_ema(x).float()
            nonfinite_px += int((~torch.isfinite(y_stu_raw)).sum().item())
            y_stu = torch.nan_to_num(y_stu_raw, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            l1_vals.append(float(F.l1_loss(y_stu, y_tea).item()))
            _, hlog = self.haar_loss(y_stu, y_tea)
            hf_vals.append(float(hlog["haar_hf"]))
            m_glass, m_tis = _compute_he_tissue_glass_masks_detached(y_tea)
            if self.w_nuc_dice > 0.0:
                _, nd_log = self.nuc_dice_loss(y_stu, y_tea, m_tissue=m_tis, m_glass=m_glass)
                if nd_log["nuc_hdom_tea"] > 0.0 or nd_log["nuc_dice_loss"] > 0.0:
                    nuc_dice_vals.append(float(nd_log["nuc_dice_soft"]))
                    nuc_hdom_p_vals.append(float(nd_log["nuc_hdom_pred"]))
                    nuc_hdom_t_vals.append(float(nd_log["nuc_hdom_tea"]))
            m_tis_np = m_tis[0, 0].cpu().numpy() >= 0.5
            tea_u8 = _to_u8(y_tea[0])
            stu_u8 = _to_u8(y_stu[0])
            if int(m_tis_np.sum()) >= 64:
                lt_v = float(tissue_masked_laplacian_var(tea_u8, m_tis_np, erode_px=2))
                if lt_v >= 4.0:
                    tis_lap_t.append(lt_v)
                    tis_lap_s.append(float(tissue_masked_laplacian_var(stu_u8, m_tis_np, erode_px=2)))
            if len(rows) < 6:
                rows.append(np.concatenate([_to_u8(x[0]), tea_u8, stu_u8], axis=1))

        if rows:
            panel_path = self.run / "panels" / f"iter_{self.it:06d}.png"
            Image.fromarray(np.concatenate(rows, axis=0)).save(panel_path)
            if self.drive:
                try:
                    _atomic_copy(panel_path, self.drive / "panels" / panel_path.name)
                except OSError:
                    pass

        val_l1 = float(np.mean(l1_vals))
        val_hf = float(np.mean(hf_vals))
        val_tis_lap_ratio = (
            float(np.median(tis_lap_s)) / max(float(np.median(tis_lap_t)), 1e-6)
            if tis_lap_s and tis_lap_t
            else 1.0
        )
        sharp_pen = (
            0.08 * abs(math.log(max(val_tis_lap_ratio, 0.05)))
            if (self.w_log_lapvar > 0.0 and tis_lap_s)
            else 0.0
        )
        val_nuc_dice_soft = float(np.mean(nuc_dice_vals)) if nuc_dice_vals else 1.0
        nuc_pen = 0.08 * max(0.0, 1.0 - val_nuc_dice_soft) if (self.w_nuc_dice > 0.0 and nuc_dice_vals) else 0.0
        score = val_l1 + 3.0 * val_hf + sharp_pen + nuc_pen
        res = {
            "it": self.it,
            "val_l1": val_l1,
            "val_haar_hf": val_hf,
            "val_tissue_lap_ratio": round(val_tis_lap_ratio, 4),
            "val_score": score,
            "val_nonfinite_px": nonfinite_px,
        }
        if self.w_nuc_dice > 0.0:
            res["val_nuc_dice_soft"] = round(val_nuc_dice_soft, 4)
            res["val_nuc_hdom_pred"] = round(float(np.mean(nuc_hdom_p_vals)) if nuc_hdom_p_vals else 0.0, 4)
            res["val_nuc_hdom_tea"] = round(float(np.mean(nuc_hdom_t_vals)) if nuc_hdom_t_vals else 0.0, 4)
        with open(self.run / "eval.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        if score < self.best_val:
            self.best_val = score
            self.save(is_best=True)
        return res

    def save(self, *, is_best: bool = False, export_final: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "it": self.it,
            "arch": self.student.arch_name,
            "gate_mode": self.student.gate_mode,
            "act_clamp": self.student.act_clamp,
            "bn_eps": self.student.bn_eps,
            "mag": self.a.mag,
            "is_fused": False,
            "warm_started": bool(self._warm_started),
            "best_val": self.best_val,
            "student": self.student.state_dict(),
            "student_ema": self.student_ema.state_dict(),
            "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "args": vars(self.a),
        }
        if self.dev.type == "cuda":
            payload["rng_cuda"] = torch.cuda.get_rng_state_all()
        if self.feat_proj is not None:
            payload["feat_proj"] = self.feat_proj.state_dict()
        _atomic_torch_save(payload, self.run / "student_last.pth")
        if is_best:
            _atomic_torch_save(payload, self.run / "student_best.pth")

        export_info: Dict[str, Any] = {}
        if export_final:
            src_net = self.student_ema
            if (self.run / "student_best.pth").is_file():
                try:
                    src_net = load_student(self.run / "student_best.pth", device="cpu")
                except Exception:
                    src_net = self.student_ema
            fused = copy.deepcopy(src_net).cpu().eval().deploy_fuse()
            fused_payload = {
                "it": self.it,
                "arch": fused.arch_name,
                "gate_mode": fused.gate_mode,
                "act_clamp": fused.act_clamp,
                "bn_eps": fused.bn_eps,
                "mag": self.a.mag,
                "is_fused": True,
                "params": fused.count_parameters(),
                "student_ema": fused.state_dict(),
                "args": vars(self.a),
            }
            fused_pth = self.run / f"{fused.arch_name}_{self.a.mag.lower()}_fused.pth"
            _atomic_torch_save(fused_payload, fused_pth)
            onnx_path = self.run / f"{fused.arch_name}_{self.a.mag.lower()}.onnx"
            export_info = export_student_onnx(
                fused,
                onnx_path,
                input_hw=(int(getattr(self.a, "onnx_h", 1080)), int(getattr(self.a, "onnx_w", 1920))),
                opset=int(getattr(self.a, "onnx_opset", 17)),
            )
            export_info["fused_pth"] = str(fused_pth)
            export_info["params"] = fused.count_parameters()
            (self.run / "export_status.json").write_text(json.dumps(export_info, indent=2), encoding="utf-8")

        if self.drive:
            try:
                for f in (
                    "student_last.pth",
                    "student_best.pth",
                    "log.jsonl",
                    "eval.jsonl",
                    "export_status.json",
                    f"{self.student.arch_name}_{self.a.mag.lower()}_fused.pth",
                    f"{self.student.arch_name}_{self.a.mag.lower()}.onnx",
                ):
                    if (self.run / f).exists():
                        _atomic_copy(self.run / f, self.drive / f)
            except OSError as exc:
                print(f"[distill] drive sync failed: {exc}", flush=True)
        return export_info

    def try_resume(self) -> None:
        candidates: List[Path] = []
        if self.drive:
            candidates.append(self.drive / "student_last.pth")
        candidates.append(self.run / "student_last.pth")
        best_st: Optional[dict] = None
        best_it = -1
        for src in candidates:
            if not src.is_file():
                continue
            try:
                st = torch.load(src, map_location=self.dev, weights_only=False)
                iv = int(st.get("it", -1))
                if iv > best_it:
                    best_it = iv
                    best_st = st
            except Exception:
                continue
        if best_st is None:
            return
        ckpt_gate = str(best_st.get("gate_mode", "simple"))
        if ckpt_gate != self.student.gate_mode:
            raise RuntimeError(
                f"Cannot resume checkpoint with gate_mode={ckpt_gate!r} into student gate_mode="
                f"{self.student.gate_mode!r}; start a fresh --run-dir for FP16-safe BoundedGLU or "
                f"pass --gate-mode {ckpt_gate} explicitly."
            )
        self.student.load_state_dict(best_st["student"])
        self.student_ema.load_state_dict(best_st["student_ema"])
        self.opt.load_state_dict(best_st["opt"])
        if self.feat_proj is not None and "feat_proj" in best_st:
            self.feat_proj.load_state_dict(best_st["feat_proj"])
        if "scaler" in best_st:
            try:
                self.scaler.load_state_dict(best_st["scaler"])
            except Exception:
                pass
        if "rng_torch" in best_st:
            try:
                rng_t = best_st["rng_torch"]
                if isinstance(rng_t, torch.Tensor):
                    torch.set_rng_state(rng_t.cpu())
            except Exception:
                pass
        if self.dev.type == "cuda" and "rng_cuda" in best_st:
            try:
                torch.cuda.set_rng_state_all([t.cpu() for t in best_st["rng_cuda"]])
            except Exception:
                pass
        if "rng_numpy" in best_st:
            try:
                np.random.set_state(best_st["rng_numpy"])
            except Exception:
                pass
        if "rng_python" in best_st:
            try:
                random.setstate(best_st["rng_python"])
            except Exception:
                pass
        self.it = best_it
        self.best_val = float(best_st.get("best_val", float("inf")))
        if "warm_started" in best_st:
            self._warm_started = bool(best_st["warm_started"])
        print(f"[distill] resumed at iter {self.it} (best_val={self.best_val:.4f})", flush=True)

    def fit(self) -> Dict[str, Any]:
        a = self.a
        try:
            self.try_resume()
            if self.it >= a.iters:
                return self.save(export_final=True)

            remaining = a.iters - self.it
            train_ds = ThoDistillDataset(
                bank_dir=(a.bank_dir or None),
                slides_dir=(a.slides_dir or None),
                split="train",
                crop=a.crop,
                length=max(a.batch, remaining * a.batch),
                augment=True,
                seed=a.seed,
                offset=self.it * a.batch,
            )
            val_ds: Optional[ThoDistillDataset] = None
            if a.bank_dir and (Path(a.bank_dir) / "val_tho.npy").is_file():
                val_ds = ThoDistillDataset(
                    bank_dir=a.bank_dir,
                    split="val",
                    crop=a.crop,
                    augment=False,
                    seed=a.seed,
                )
            elif a.slides_dir:
                val_ds = ThoDistillDataset(
                    slides_dir=a.slides_dir,
                    split="val",
                    crop=a.crop,
                    augment=False,
                    seed=a.seed,
                )

            loader = torch.utils.data.DataLoader(
                train_ds,
                batch_size=a.batch,
                num_workers=a.workers,
                pin_memory=(self.dev.type == "cuda"),
                drop_last=True,
                persistent_workers=a.workers > 0,
            )

            t0, last = time.time(), self.it
            with open(self.run / "log.jsonl", "a", encoding="utf-8") as log:
                for x_tho in loader:
                    if self.it >= a.iters:
                        break
                    vals = self.step(x_tho.to(self.dev, non_blocking=True))
                    is_final = self.it == a.iters
                    if a.log_every > 0 and (self.it % a.log_every == 0 or is_final):
                        dt = (time.time() - t0) / max(1, self.it - last)
                        vals.update(
                            {
                                "it": self.it,
                                "s_per_it": round(dt, 4),
                                "eta_h": round(dt * (a.iters - self.it) / 3600.0, 2),
                            }
                        )
                        log.write(json.dumps(vals) + "\n")
                        log.flush()
                        print(json.dumps(vals), flush=True)
                        t0, last = time.time(), self.it
                    if a.eval_every > 0 and (self.it % a.eval_every == 0 or is_final):
                        r = self.evaluate_and_panel(val_ds)
                        if r:
                            print(f"[distill-eval] {json.dumps(r)}", flush=True)
                    if a.ckpt_every > 0 and (self.it % a.ckpt_every == 0 or is_final):
                        self.save(export_final=is_final)

            export_info = self.save(export_final=True)
            print(f"[distill-done] iter={self.it} export={json.dumps(export_info)}", flush=True)
            return export_info
        finally:
            self._dust_pool.shutdown(wait=False)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Real-time Wavelet + 3x3 Temporal Distillation (RepAttoHE / MicroHEWebGPU)")
    ap.add_argument("--arch", choices=["repatto_he", "micro_webgpu"], default="repatto_he")
    ap.add_argument(
        "--gate-mode",
        choices=["glu", "simple"],
        default="glu",
        help="Block gate: 'glu' (FP16-safe BoundedGLU u*sigmoid(v), recommended) or legacy 'simple' (u*v)",
    )
    ap.add_argument(
        "--act-clamp",
        type=float,
        default=32.0,
        help="Tier-1 WebGPU Clip bound on intermediate activations (<=0 disables; 32.0 guarantees FP16 << 65504)",
    )
    ap.add_argument("--bn-eps", type=float, default=1e-3, help="BatchNorm2d eps capping fused FP16 conv weights")
    ap.add_argument("--mag", required=True, choices=["4X", "10X"])
    ap.add_argument("--teacher-ckpt", required=True, help="Frozen HE-CUT ResnetGenerator checkpoint (g_ema_best.pth)")
    ap.add_argument(
        "--resume-student",
        default="",
        help="Optional unfused pre-trained student checkpoint (student_best.pth/student_last.pth) for warm-start sharpness polish",
    )
    ap.add_argument("--bank-dir", default="", help="Patch bank dir containing {train,val}_tho.npy")
    ap.add_argument("--slides-dir", default="", help="Alternative raw THÔ slides directory")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--drive-dir", default="")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=384, help="Training crop size (divisible by 8)")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--lambda-l1", type=float, default=1.0)
    ap.add_argument("--lambda-haar-hf", type=float, default=3.0)
    ap.add_argument("--lambda-haar-ll", type=float, default=0.25)
    ap.add_argument(
        "--w-od-grad",
        type=float,
        default=0.50,
        help="Tissue-masked Beer-Lambert Smooth-Shifted-OD Scharr gradient + Haar HF detail weight (0.0 glass grad)",
    )
    ap.add_argument(
        "--w-log-lapvar",
        type=float,
        default=0.25,
        help="1:1 tissue log-Laplacian-variance sharpness matching weight (cures L1 chromatin over-smoothing)",
    )
    ap.add_argument(
        "--w-ch-prom",
        type=float,
        default=0.45,
        help="Wave-5.4 Beer-Lambert Macenko C_H nuclear DoG prominence, chromatin rim, q92(C_H) & H/E loss weight (0.0 glass grad)",
    )
    ap.add_argument(
        "--w-nuc-dice",
        type=float,
        default=0.0,
        help="Wave-5.6 SoftNuclearDominanceDiceLoss weight lifting paired_nuclear_dice_tol2 & h_dominant_frac (0.0 glass grad, 0 ONNX inference ops)",
    )
    ap.add_argument("--lambda-feat", type=float, default=0.5)
    ap.add_argument("--lambda-temp", type=float, default=0.5)
    ap.add_argument("--temp-shift-px", type=float, default=6.5)
    ap.add_argument("--temp-rot-deg", type=float, default=0.4)
    ap.add_argument("--temp-log-gain", type=float, default=0.09)
    ap.add_argument("--temp-noise-std", type=float, default=0.012)
    ap.add_argument("--dust-lock", type=int, default=-1, help="Guard v2 dust max area (-1=auto 400/900, 0=off)")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--panel-every", type=int, default=1000, help="Alias for panel cadence (synced with eval_every)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--milestone-every", type=int, default=2000, help="Accepted for colab_launch.sh compatibility")
    ap.add_argument("--onnx-h", type=int, default=1080)
    ap.add_argument("--onnx-w", type=int, default=1920)
    ap.add_argument("--onnx-opset", type=int, default=17)
    return ap


def main() -> None:
    RealtimeDistillTrainer(build_argparser().parse_args()).fit()


if __name__ == "__main__":
    main()

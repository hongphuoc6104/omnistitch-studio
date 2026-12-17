"""Cross-magnification 2.5x Optical Super-Resolution Virtual Stainers (4X THÔ -> 10X H&E).

Provides three competing, strictly translation-equivariant (0-seam at 51.84 MP) SR architectures
selectable via ``--sr-arch`` (``build_sr_generator``):

1. ``resnet_ps`` (:class:`ResnetSR25xGenerator`):
   - Warm-startable 100% from the locked 4X ``ResnetGenerator`` champion (``BlurPool`` encoder +
     ResNet-9 body + checkerboard-free 1x ``UpBlock`` decoder + 4X RGB ``base_head``) +
     ICNR-initialized ``PixelShuffle(2)`` + ``Upsample25xResidualHead``.
2. ``rrdb_25x`` (:class:`RRDBSR25xGenerator`):
   - BatchNorm-free Residual-in-Residual Dense Blocks (ESRGAN / Real-ESRGAN, eliminating BN
     ringing around 10X nuclear membranes) + shift-equivariant ``LocalChannelAttention``
     (RCAN-style local context, zero global-pool tile drift) + LIIF-style continuous
     coordinate-guided ``LIIFCoord25xHead`` purpose-built for fractional 2.5x scaling.
3. ``convnext_liif_25x`` (:class:`ConvNeXtLIIFSR25xGenerator`):
   - Large-kernel 7x7 depthwise ConvNeXt-SR blocks with channel-wise ``LayerNorm2d`` (strictly
     per-pixel, zero cross-tile stats) + macro 1/2x context fusion for 400x400 gland/rosette
     receptive fields + ``LIIFCoord25xHead`` continuous 2.5x upsampler.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import BlurPool, ResBlock, ResnetGenerator, UpBlock, init_weights

DEFAULT_SR_SCALE = 2.5
SUPPORTED_SR_ARCHS: Tuple[str, ...] = ("resnet_ps", "rrdb_25x", "convnext_liif_25x")


def _icnr_init_(conv_weight: torch.Tensor, scale: int = 2, init_fn=nn.init.kaiming_normal_) -> None:
    """ICNR initialization for sub-pixel convolution (eliminates PixelShuffle checkerboard)."""
    out_ch, in_ch, kh, kw = conv_weight.shape
    sub_ch = out_ch // (scale * scale)
    if sub_ch * scale * scale != out_ch:
        init_fn(conv_weight)
        return
    sub_kernel = torch.empty((sub_ch, in_ch, kh, kw), device=conv_weight.device, dtype=conv_weight.dtype)
    init_fn(sub_kernel)
    sub_kernel = sub_kernel.repeat_interleave(scale * scale, dim=0)
    with torch.no_grad():
        conv_weight.copy_(sub_kernel)


class LayerNorm2d(nn.Module):
    """Per-pixel channel-only LayerNorm (strictly shift-invariant for 51.84 MP tiled inference)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) * torch.rsqrt(var + self.eps)
        return x_norm * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    """NAFNet activation-free quadratic feature gate: ``SimpleGate([U, V]) = U * V``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = x.chunk(2, dim=1)
        return u * v


class FrequencyGatedDeGritStem(nn.Module):
    """Mie-Fresnel dry-scatter suppressor using binomial low/high split + NAFNet SimpleGate.

    Separates smooth passband morphology (crypt rosettes, basal nuclear bands) from
    high-frequency dry refractive grit (Delta-n ~ 0.53), letting high frequencies pass
    only when quadratically gated by local 5x5 structural context. Zero BN/IN/GlobalPool.
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 64, hf_scale_init: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="reflect")
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("binom", k2d.view(1, 1, 3, 3).repeat(out_ch, 1, 1, 1))
        self.out_ch = int(out_ch)

        self.norm = LayerNorm2d(out_ch * 2)
        self.pw_in = nn.Conv2d(out_ch * 2, out_ch * 2, kernel_size=1)
        self.dw_ctx = nn.Conv2d(
            out_ch * 2, out_ch * 2, kernel_size=5, padding=2, padding_mode="reflect", groups=out_ch * 2
        )
        self.gate = SimpleGate()
        self.pw_out = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        self.hf_gamma = nn.Parameter(torch.full((1, out_ch, 1, 1), float(hf_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.proj(x)
        filt = self.binom.to(dtype=f0.dtype, device=f0.device)
        f_low = F.conv2d(F.pad(f0, (1, 1, 1, 1), mode="reflect"), filt, groups=self.out_ch)
        f_high = f0 - f_low
        g = self.norm(torch.cat([f_low, f_high], dim=1))
        g = self.dw_ctx(self.pw_in(g))
        g = self.pw_out(self.gate(g))
        return f_low + self.hf_gamma * g


class LocalChannelAttention(nn.Module):
    """Translation-equivariant RCAN/SE channel attention using local reflected pooling.

    Replaces global ``AdaptiveAvgPool2d(1)`` (which would leak tile-boundary statistics across
    overlapping 512x512 tiles) with fixed-radius reflected local pooling so 51.84 MP tiled
    inference remains 100% seam-free.
    """

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 15) -> None:
        super().__init__()
        mid = max(8, int(channels) // max(1, int(reduction)))
        self.pad = int(kernel_size) // 2
        self.kernel_size = int(kernel_size)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        p = min(self.pad, max(0, min(h, w) - 1))
        k = 2 * p + 1
        ctx = F.avg_pool2d(F.pad(x, (p, p, p, p), mode="reflect"), kernel_size=k, stride=1)
        return x * self.fc(ctx)


class PixelShuffle2xBlock(nn.Module):
    """ICNR-initialized 2x sub-pixel upsampling block with residual feature polish."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.expand = nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.shuffle = nn.PixelShuffle(2)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.polish = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        init_weights(self)
        _icnr_init_(self.expand.weight, scale=2)
        if self.expand.bias is not None:
            nn.init.zeros_(self.expand.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm(self.shuffle(self.expand(x))))
        return F.relu(h + self.polish(h), inplace=True)


class Upsample25xResidualHead(nn.Module):
    """Project 2x features to exact ``(out_h, out_w)`` and predict RGB high-frequency residual."""

    def __init__(self, in_ch: int, hidden_ch: Optional[int] = None) -> None:
        super().__init__()
        hc = int(hidden_ch) if hidden_ch is not None else max(32, in_ch // 2)
        self.refine = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, hc, kernel_size=3, bias=False),
            nn.BatchNorm2d(hc),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(hc, hc, kernel_size=3, bias=False),
            nn.BatchNorm2d(hc),
            nn.ReLU(inplace=True),
        )
        self.out_pad = nn.ReflectionPad2d(1)
        self.out_conv = nn.Conv2d(hc, 3, kernel_size=3, bias=True)
        init_weights(self)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, feat_2x: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        if (feat_2x.shape[-2], feat_2x.shape[-1]) != out_size:
            h = F.interpolate(feat_2x, size=out_size, mode="bicubic", align_corners=False, antialias=True)
        else:
            h = feat_2x
        return self.out_conv(self.out_pad(self.refine(h)))


class LIIFCoord25xHead(nn.Module):
    """3x3-Unfolded + 2x2 Quadrant-Differential Continuous 2.5x LIIF/ISTE Decoder (0-BN, 0-Seam).

    Applies explicit ``F.unfold(3x3)`` directional neighbor differences at 1x resolution,
    then evaluates C^0-continuous 2x2 bilinear + directional derivatives ``(z_bi, gx, gy)``
    fused with periodic Fourier phase + cell decoding ``(2/sy, 2/sx)``. Strictly periodic
    for even input tile starts at ``scale=2.5`` (``2 * 2.5 = 5``), guaranteeing 0 seams.
    """

    def __init__(self, in_ch: int, hidden_ch: Optional[int] = None) -> None:
        super().__init__()
        hc = int(hidden_ch) if hidden_ch is not None else max(32, in_ch)
        self.in_ch = int(in_ch)
        # Explicit 3x3 F.unfold directional difference bottleneck at 1x resolution
        self.unfold_fuse = nn.Sequential(
            nn.Conv2d(in_ch * 9, in_ch * 2, kernel_size=1),
            SimpleGate(),
            nn.Conv2d(in_ch, in_ch, kernel_size=1),
        )
        # Input: [z_bi (C), gx (C), gy (C), D4-symmetric periodic_cell_coords (12)] -> 3*C + 12
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch * 3 + 12, hc * 2, kernel_size=1),
            SimpleGate(),
            nn.Conv2d(hc, hc, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hc, hc, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out_conv = nn.Conv2d(hc, 3, kernel_size=3, padding=1, padding_mode="reflect")
        init_weights(self)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def _unfold_3x3(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        padded = F.pad(feat, (1, 1, 1, 1), mode="reflect")
        patches = F.unfold(padded, kernel_size=3, padding=0).view(b, c * 9, h, w)
        center_rep = feat.repeat(1, 9, 1, 1)
        rel = patches - center_rep
        rel[:, 4 * c : 5 * c] = feat
        return feat + self.unfold_fuse(rel)

    @staticmethod
    def _quadrant_2x2_and_coords(
        z: torch.Tensor, out_size: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h_in, w_in = z.shape
        h_out, w_out = int(out_size[0]), int(out_size[1])
        dev, dtype = z.device, z.dtype

        sy = float(h_out) / float(max(1, h_in))
        sx = float(w_out) / float(max(1, w_in))
        cy = (torch.arange(h_out, device=dev, dtype=torch.float32) + 0.5) / sy - 0.5
        cx = (torch.arange(w_out, device=dev, dtype=torch.float32) + 0.5) / sx - 0.5

        y0 = torch.floor(cy).long()
        x0 = torch.floor(cx).long()
        ty = (cy - y0.float()).clamp(0.0, 1.0)
        tx = (cx - x0.float()).clamp(0.0, 1.0)

        y0c = y0.clamp(0, h_in - 1)
        y1c = (y0 + 1).clamp(0, h_in - 1)
        x0c = x0.clamp(0, w_in - 1)
        x1c = (x0 + 1).clamp(0, w_in - 1)

        z00 = z[:, :, y0c, :][:, :, :, x0c]
        z01 = z[:, :, y0c, :][:, :, :, x1c]
        z10 = z[:, :, y1c, :][:, :, :, x0c]
        z11 = z[:, :, y1c, :][:, :, :, x1c]

        wy = ty.to(dtype).view(1, 1, h_out, 1)
        wx = tx.to(dtype).view(1, 1, 1, w_out)
        z_bi = (1.0 - wy) * ((1.0 - wx) * z00 + wx * z01) + wy * ((1.0 - wx) * z10 + wx * z11)
        gx = (1.0 - wy) * (z01 - z00) + wy * (z11 - z10)
        gy = (1.0 - wx) * (z10 - z00) + wx * (z11 - z01)

        dy = (ty * 2.0 - 1.0)[:, None].expand(h_out, w_out)
        dx = (tx * 2.0 - 1.0)[None, :].expand(h_out, w_out)
        cell_y = torch.full((h_out, w_out), 2.0 / max(sy, 1e-4), device=dev, dtype=torch.float32)
        cell_x = torch.full((h_out, w_out), 2.0 / max(sx, 1e-4), device=dev, dtype=torch.float32)

        c_map = torch.stack(
            [
                dy,
                dx,
                torch.sin(math.pi * dy),
                torch.cos(math.pi * dy),
                torch.sin(math.pi * dx),
                torch.cos(math.pi * dx),
                torch.sin(2.0 * math.pi * dy),
                torch.cos(2.0 * math.pi * dy),
                torch.sin(2.0 * math.pi * dx),
                torch.cos(2.0 * math.pi * dx),
                cell_y,
                cell_x,
            ],
            dim=0,
        ).unsqueeze(0).expand(b, -1, -1, -1).to(dtype=dtype)
        return z_bi, gx, gy, c_map

    def forward(self, feat_1x: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        z = self._unfold_3x3(feat_1x)
        z_bi, gx, gy, c_map = self._quadrant_2x2_and_coords(z, out_size)
        return self.out_conv(self.mlp(torch.cat([z_bi, gx, gy, c_map], dim=1)))


# ----------------------------------------------------------------------------- Arch 1: resnet_ps
class ResnetSR25xGenerator(nn.Module):
    """ResNet-9 + ``PixelShuffle(2)`` + ``Upsample25xResidualHead`` for ``4X THÔ -> 10X H&E``.

    Maps ``(B, 3, H, W)`` in ``[-1, 1]`` to ``(B, 3, round(scale*H), round(scale*W))`` in ``[-1, 1]``
    (e.g. ``160x160 -> 400x400``, ``512x512 -> 1280x1280``, ``3840x2160 -> 9600x5400``).
    100% warm-startable from a pretrained 4X ``ResnetGenerator`` champion.
    """

    sr_arch = "resnet_ps"

    def __init__(
        self,
        ngf: int = 64,
        n_blocks: int = 9,
        antialias: bool = True,
        scale: float = DEFAULT_SR_SCALE,
        use_base_head: bool = True,
    ) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError(f"scale must be > 0, got {scale}")
        self.ngf = int(ngf)
        self.n_blocks = int(n_blocks)
        self.antialias = bool(antialias)
        self.scale = float(scale)
        self.use_base_head = bool(use_base_head)

        trunk_layers: List[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, self.ngf, 7, bias=False),
            nn.BatchNorm2d(self.ngf),
            nn.ReLU(True),
        ]
        if self.antialias:
            trunk_layers += [
                BlurPool(self.ngf, stride=2),
                nn.Conv2d(self.ngf, self.ngf * 2, 3, stride=1, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 2),
                nn.ReLU(True),
            ]
        else:
            trunk_layers += [
                nn.Conv2d(self.ngf, self.ngf * 2, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 2),
                nn.ReLU(True),
            ]
        if self.antialias:
            trunk_layers += [
                BlurPool(self.ngf * 2, stride=2),
                nn.Conv2d(self.ngf * 2, self.ngf * 4, 3, stride=1, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 4),
                nn.ReLU(True),
            ]
        else:
            trunk_layers += [
                nn.Conv2d(self.ngf * 2, self.ngf * 4, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 4),
                nn.ReLU(True),
            ]
        trunk_layers += [ResBlock(self.ngf * 4) for _ in range(self.n_blocks)]
        trunk_layers += [
            UpBlock(self.ngf * 4, self.ngf * 2),
            UpBlock(self.ngf * 2, self.ngf),
        ]
        self.trunk = nn.Sequential(*trunk_layers)
        self._trunk_len = len(trunk_layers)

        if self.use_base_head:
            self.base_head: Optional[nn.Sequential] = nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(self.ngf, 3, 7),
                nn.Tanh(),
            )
        else:
            self.base_head = None

        init_weights(self.trunk)
        if self.base_head is not None:
            init_weights(self.base_head)

        self.sr_up2x = PixelShuffle2xBlock(self.ngf, self.ngf)
        self.sr_head = Upsample25xResidualHead(self.ngf, hidden_ch=max(32, self.ngf // 2))

    def target_hw(self, h: int, w: int) -> Tuple[int, int]:
        return (int(round(float(h) * self.scale)), int(round(float(w) * self.scale)))

    def forward_with_base(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run generator and return ``(out_sr_25x, base_4x_or_None)`` in ``[-1, 1]``."""
        h, w = int(x.shape[-2]), int(x.shape[-1])
        out_size = self.target_hw(h, w)

        feat_1x = self.trunk(x)
        base_4x: Optional[torch.Tensor] = None
        if self.base_head is not None:
            base_4x = self.base_head(feat_1x)
            guide_src = base_4x
        else:
            guide_src = x

        guide_25x = F.interpolate(
            guide_src, size=out_size, mode="bicubic", align_corners=False, antialias=True
        ).clamp(-1.0, 1.0)
        feat_2x = self.sr_up2x(feat_1x)
        delta_25x = self.sr_head(feat_2x, out_size=out_size)
        out_25x = (guide_25x + delta_25x).clamp(-1.0, 1.0)
        return out_25x, base_4x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_25x, _ = self.forward_with_base(x)
        return out_25x

    def param_groups(
        self,
        base_lr: float,
        trunk_lr_mult: float = 0.25,
    ) -> List[Dict[str, Any]]:
        trunk_params = list(self.trunk.parameters())
        if self.base_head is not None:
            trunk_params += list(self.base_head.parameters())
        sr_params = list(self.sr_up2x.parameters()) + list(self.sr_head.parameters())
        return [
            {
                "params": trunk_params,
                "lr": float(base_lr) * float(trunk_lr_mult),
                "group_name": "sr_trunk",
                "lr_mult": float(trunk_lr_mult),
            },
            {
                "params": sr_params,
                "lr": float(base_lr),
                "group_name": "sr_head",
                "lr_mult": 1.0,
            },
        ]

    def set_trunk_frozen(self, frozen: bool) -> None:
        flag = not bool(frozen)
        for mod in (self.trunk, self.base_head):
            if mod is None:
                continue
            for p in mod.parameters():
                p.requires_grad_(flag)
                if frozen:
                    p.grad = None
            if frozen:
                mod.eval()
            else:
                mod.train(self.training)

    def load_from_resnet_generator(
        self,
        source: Union[ResnetGenerator, Dict[str, torch.Tensor], str, Path],
        state_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Warm-start ``trunk`` (+ ``base_head``) from a pretrained 4X ``ResnetGenerator``."""
        src_sd, src_key_used = _extract_source_state_dict(source, state_key=state_key)
        dst_sd = self.state_dict()
        loaded = 0
        skipped_shape = 0
        skipped_unmapped = 0
        skipped_nonfinite = 0
        trunk_len = self._trunk_len

        with torch.no_grad():
            for k, v in src_sd.items():
                if not isinstance(v, torch.Tensor):
                    continue
                target_k: Optional[str] = None
                if k in dst_sd:
                    target_k = k
                elif k.startswith("model."):
                    rest = k[len("model.") :]
                    dot = rest.find(".")
                    if dot > 0 and rest[:dot].isdigit():
                        idx = int(rest[:dot])
                        tail = rest[dot + 1 :]
                        if idx < trunk_len:
                            cand = f"trunk.{idx}.{tail}"
                            if cand in dst_sd:
                                target_k = cand
                        elif self.base_head is not None:
                            b_idx = idx - trunk_len
                            cand = f"base_head.{b_idx}.{tail}"
                            if cand in dst_sd:
                                target_k = cand

                if target_k is None:
                    skipped_unmapped += 1
                    continue
                dst_t = dst_sd[target_k]
                if tuple(v.shape) != tuple(dst_t.shape):
                    skipped_shape += 1
                    continue
                if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                    skipped_nonfinite += 1
                    continue
                dst_t.copy_(v.to(device=dst_t.device, dtype=dst_t.dtype))
                loaded += 1

        return {
            "source_key": src_key_used,
            "loaded": loaded,
            "skipped_shape": skipped_shape,
            "skipped_unmapped": skipped_unmapped,
            "skipped_nonfinite": skipped_nonfinite,
            "total_dst_keys": len(dst_sd),
        }


# ----------------------------------------------------------------------------- Arch 2: rrdb_25x
class _DenseBlock5(nn.Module):
    """5-layer dense block without BatchNorm (ESRGAN / Real-ESRGAN core unit)."""

    def __init__(self, nf: int, gc: int = 32, res_scale: float = 0.2) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.conv1 = nn.Conv2d(nf, gc, 3, padding=1, padding_mode="reflect")
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, padding=1, padding_mode="reflect")
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, padding=1, padding_mode="reflect")
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, padding=1, padding_mode="reflect")
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, padding=1, padding_mode="reflect")
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x + x5 * self.res_scale


class RRDBBlock(nn.Module):
    """Residual-in-Residual Dense Block (3x DenseBlock5) + LocalChannelAttention (zero BN)."""

    def __init__(self, nf: int, gc: int = 32, res_scale: float = 0.2) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.rdb1 = _DenseBlock5(nf, gc, res_scale=res_scale)
        self.rdb2 = _DenseBlock5(nf, gc, res_scale=res_scale)
        self.rdb3 = _DenseBlock5(nf, gc, res_scale=res_scale)
        self.ca = LocalChannelAttention(nf, reduction=8, kernel_size=15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        out = self.ca(out)
        return x + out * self.res_scale


class RRDBSR25xGenerator(nn.Module):
    """BN-free RRDB + LocalChannelAttention + LIIF Continuous 2.5x Generator (``rrdb_25x``).

    Eliminates BatchNorm ringing around nuclear membranes and handles fractional 2.5x
    scaling natively via :class:`LIIFCoord25xHead`. Completely translation-equivariant
    for 51.84 MP zero-seam tiled inference.
    """

    sr_arch = "rrdb_25x"

    def __init__(
        self,
        ngf: int = 64,
        n_blocks: int = 8,
        scale: float = DEFAULT_SR_SCALE,
        use_base_head: bool = True,
        growth_ch: Optional[int] = None,
    ) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError(f"scale must be > 0, got {scale}")
        self.ngf = int(ngf)
        self.n_blocks = int(n_blocks)
        self.scale = float(scale)
        self.use_base_head = bool(use_base_head)
        gc = int(growth_ch) if growth_ch is not None else max(16, self.ngf // 2)
        self.growth_ch = gc

        self.conv_first = FrequencyGatedDeGritStem(3, self.ngf)
        self.rrdb_body = nn.Sequential(*[RRDBBlock(self.ngf, gc=gc, res_scale=0.2) for _ in range(self.n_blocks)])
        self.body_conv = nn.Conv2d(self.ngf, self.ngf, kernel_size=3, padding=1, padding_mode="reflect")

        if self.use_base_head:
            self.base_head: Optional[nn.Sequential] = nn.Sequential(
                nn.Conv2d(self.ngf, self.ngf, kernel_size=3, padding=1, padding_mode="reflect"),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(self.ngf, 3, kernel_size=3, padding=1, padding_mode="reflect"),
                nn.Tanh(),
            )
        else:
            self.base_head = None

        self.sr_head = LIIFCoord25xHead(self.ngf, hidden_ch=max(32, self.ngf))
        self.frozen_4x_base: Optional[ResnetGenerator] = None
        init_weights(self.conv_first, gain=0.05)
        init_weights(self.rrdb_body, gain=0.05)
        init_weights(self.body_conv, gain=0.05)
        if self.base_head is not None:
            init_weights(self.base_head, gain=0.05)

    def train(self, mode: bool = True) -> "RRDBSR25xGenerator":
        super().train(mode)
        if self.frozen_4x_base is not None:
            self.frozen_4x_base.eval()
        return self

    def target_hw(self, h: int, w: int) -> Tuple[int, int]:
        return (int(round(float(h) * self.scale)), int(round(float(w) * self.scale)))

    def forward_with_base(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        out_size = self.target_hw(h, w)

        f0 = self.conv_first(x)
        feat_1x = f0 + self.body_conv(self.rrdb_body(f0))
        if self.frozen_4x_base is not None:
            with torch.no_grad():
                base_4x: Optional[torch.Tensor] = self.frozen_4x_base(x).detach()
        elif self.base_head is not None:
            base_4x = self.base_head(feat_1x)
        else:
            base_4x = None
        guide_src = base_4x if base_4x is not None else x

        guide_25x = F.interpolate(
            guide_src, size=out_size, mode="bicubic", align_corners=False, antialias=True
        ).clamp(-1.0, 1.0)
        delta_25x = self.sr_head(feat_1x, out_size=out_size)
        return (guide_25x + delta_25x).clamp(-1.0, 1.0), base_4x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_25x, _ = self.forward_with_base(x)
        return out_25x

    def param_groups(self, base_lr: float, trunk_lr_mult: float = 1.0) -> List[Dict[str, Any]]:
        trunk_params = (
            list(self.conv_first.parameters())
            + list(self.rrdb_body.parameters())
            + list(self.body_conv.parameters())
        )
        if self.base_head is not None and self.frozen_4x_base is None:
            trunk_params += list(self.base_head.parameters())
        sr_params = list(self.sr_head.parameters())
        return [
            {
                "params": trunk_params,
                "lr": float(base_lr) * float(trunk_lr_mult),
                "group_name": "sr_trunk",
                "lr_mult": float(trunk_lr_mult),
            },
            {
                "params": sr_params,
                "lr": float(base_lr),
                "group_name": "sr_head",
                "lr_mult": 1.0,
            },
        ]

    def set_trunk_frozen(self, frozen: bool) -> None:
        return

    def attach_frozen_4x_base(self, base_gen: ResnetGenerator) -> None:
        """Attach a strictly frozen 4X champion as deterministic coarse H&E guide prior."""
        p = next(self.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
        base_gen = base_gen.to(dev).eval()
        for param in base_gen.parameters():
            param.requires_grad_(False)
        self.frozen_4x_base = base_gen

    def load_from_resnet_generator(
        self,
        source: Union[ResnetGenerator, Dict[str, torch.Tensor], str, Path],
        state_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach frozen 4X ``ResnetGenerator`` prior so step 0 starts at 4X champion H&E."""
        return _attach_frozen_4x_from_source(self, source, state_key=state_key)


# ----------------------------------------------------------------------------- Arch 3: convnext_liif_25x
class ConvNeXtSRBlock(nn.Module):
    """7x7 depthwise ConvNeXt-SR block with per-pixel LayerNorm2d & LocalChannelAttention."""

    def __init__(self, dim: int, mlp_ratio: float = 3.0, layer_scale_init: float = 0.1) -> None:
        super().__init__()
        hid = max(dim, int(round(dim * float(mlp_ratio))))
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, padding_mode="reflect", groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, hid, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hid, dim, kernel_size=1)
        self.ca = LocalChannelAttention(dim, reduction=8, kernel_size=15)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        h = self.ca(h)
        return x + self.gamma * h


class ConvNeXtLIIFSR25xGenerator(nn.Module):
    """Wide-receptive-field ConvNeXt-SR + Macro Context Fusion + LIIF 2.5x Generator.

    Combines 7x7 depthwise ConvNeXt-SR blocks (large gland/rosette context without BatchNorm
    or global-tile pooling) with a 1/2x anti-aliased macro branch and :class:`LIIFCoord25xHead`
    for fractional 2.5x scaling and 0-seam 51.84 MP tiled inference.
    """

    sr_arch = "convnext_liif_25x"

    def __init__(
        self,
        ngf: int = 64,
        n_blocks: int = 8,
        scale: float = DEFAULT_SR_SCALE,
        use_base_head: bool = True,
    ) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError(f"scale must be > 0, got {scale}")
        self.ngf = int(ngf)
        self.n_blocks = int(n_blocks)
        self.scale = float(scale)
        self.use_base_head = bool(use_base_head)

        n_macro = max(2, self.n_blocks // 2)
        n_fine = max(2, self.n_blocks - n_macro)

        self.stem = FrequencyGatedDeGritStem(3, self.ngf)
        # Fine 1x branch
        self.cnx_body = nn.Sequential(*[ConvNeXtSRBlock(self.ngf) for _ in range(n_fine)])
        # Macro 1/2x context branch for full intestinal gland/rosette geometry
        self.macro_down = nn.Sequential(
            BlurPool(self.ngf, stride=2),
            nn.Conv2d(self.ngf, self.ngf * 2, kernel_size=3, padding=1, padding_mode="reflect"),
            LayerNorm2d(self.ngf * 2),
            nn.GELU(),
        )
        self.macro_body = nn.Sequential(*[ConvNeXtSRBlock(self.ngf * 2) for _ in range(n_macro)])
        self.macro_proj = nn.Conv2d(self.ngf * 2, self.ngf, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(self.ngf * 2, self.ngf, kernel_size=3, padding=1, padding_mode="reflect"),
            LayerNorm2d(self.ngf),
            nn.GELU(),
        )

        if self.use_base_head:
            self.base_head: Optional[nn.Sequential] = nn.Sequential(
                nn.Conv2d(self.ngf, self.ngf, kernel_size=3, padding=1, padding_mode="reflect"),
                nn.GELU(),
                nn.Conv2d(self.ngf, 3, kernel_size=3, padding=1, padding_mode="reflect"),
                nn.Tanh(),
            )
        else:
            self.base_head = None

        self.sr_head = LIIFCoord25xHead(self.ngf, hidden_ch=max(32, self.ngf))
        self.frozen_4x_base: Optional[ResnetGenerator] = None

    def train(self, mode: bool = True) -> "ConvNeXtLIIFSR25xGenerator":
        super().train(mode)
        if self.frozen_4x_base is not None:
            self.frozen_4x_base.eval()
        return self

    def target_hw(self, h: int, w: int) -> Tuple[int, int]:
        return (int(round(float(h) * self.scale)), int(round(float(w) * self.scale)))

    def forward_with_base(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        out_size = self.target_hw(h, w)

        f0 = self.stem(x)
        f_fine = self.cnx_body(f0)
        f_mac = self.macro_proj(self.macro_body(self.macro_down(f0)))
        f_mac_up = F.interpolate(f_mac, size=(h, w), mode="bilinear", align_corners=False)
        feat_1x = f0 + self.fuse(torch.cat([f_fine, f_mac_up], dim=1))

        if self.frozen_4x_base is not None:
            with torch.no_grad():
                base_4x: Optional[torch.Tensor] = self.frozen_4x_base(x).detach()
        elif self.base_head is not None:
            base_4x = self.base_head(feat_1x)
        else:
            base_4x = None
        guide_src = base_4x if base_4x is not None else x
        guide_25x = F.interpolate(
            guide_src, size=out_size, mode="bicubic", align_corners=False, antialias=True
        ).clamp(-1.0, 1.0)
        delta_25x = self.sr_head(feat_1x, out_size=out_size)
        return (guide_25x + delta_25x).clamp(-1.0, 1.0), base_4x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_25x, _ = self.forward_with_base(x)
        return out_25x

    def param_groups(self, base_lr: float, trunk_lr_mult: float = 1.0) -> List[Dict[str, Any]]:
        trunk_params = (
            list(self.stem.parameters())
            + list(self.cnx_body.parameters())
            + list(self.macro_down.parameters())
            + list(self.macro_body.parameters())
            + list(self.macro_proj.parameters())
            + list(self.fuse.parameters())
        )
        if self.base_head is not None and self.frozen_4x_base is None:
            trunk_params += list(self.base_head.parameters())
        sr_params = list(self.sr_head.parameters())
        return [
            {
                "params": trunk_params,
                "lr": float(base_lr) * float(trunk_lr_mult),
                "group_name": "sr_trunk",
                "lr_mult": float(trunk_lr_mult),
            },
            {
                "params": sr_params,
                "lr": float(base_lr),
                "group_name": "sr_head",
                "lr_mult": 1.0,
            },
        ]

    def set_trunk_frozen(self, frozen: bool) -> None:
        return

    def attach_frozen_4x_base(self, base_gen: ResnetGenerator) -> None:
        """Attach a strictly frozen 4X champion as deterministic coarse H&E guide prior."""
        p = next(self.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
        base_gen = base_gen.to(dev).eval()
        for param in base_gen.parameters():
            param.requires_grad_(False)
        self.frozen_4x_base = base_gen

    def load_from_resnet_generator(
        self,
        source: Union[ResnetGenerator, Dict[str, torch.Tensor], str, Path],
        state_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach frozen 4X ``ResnetGenerator`` prior so step 0 starts at 4X champion H&E."""
        return _attach_frozen_4x_from_source(self, source, state_key=state_key)


# ----------------------------------------------------------------------------- helpers & factory
def _build_resnet_from_sd(sd: Dict[str, torch.Tensor]) -> ResnetGenerator:
    """Reconstruct a ``ResnetGenerator`` from its ``model.*`` state_dict."""
    ngf = int(sd["model.1.weight"].shape[0])
    inferred_blocks = sum(1 for k in sd if k.endswith(".body.1.weight"))
    n_blocks = inferred_blocks if inferred_blocks > 0 else 9
    antialias = any(k.endswith(".filt") for k in sd)
    gen = ResnetGenerator(ngf=ngf, n_blocks=n_blocks, antialias=antialias)
    gen.load_state_dict(sd, strict=True)
    return gen


def _attach_frozen_4x_from_source(
    sr_gen: Union[RRDBSR25xGenerator, ConvNeXtLIIFSR25xGenerator],
    source: Union[ResnetGenerator, Dict[str, torch.Tensor], str, Path],
    state_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Attach a frozen 4X ``ResnetGenerator`` prior onto a BN-free SR challenger."""
    if isinstance(source, ResnetGenerator):
        import copy

        base = copy.deepcopy(source)
        src_key_used = "module"
        loaded = len(base.state_dict())
    else:
        src_sd, src_key_used = _extract_source_state_dict(source, state_key=state_key)
        if "model.1.weight" in src_sd:
            base = _build_resnet_from_sd(src_sd)
            loaded = len(src_sd)
        else:
            dst_sd = sr_gen.state_dict()
            loaded = 0
            with torch.no_grad():
                for k, v in src_sd.items():
                    if k in dst_sd and isinstance(v, torch.Tensor) and tuple(v.shape) == tuple(dst_sd[k].shape):
                        if not v.is_floating_point() or bool(torch.isfinite(v).all().item()):
                            dst_sd[k].copy_(v.to(device=dst_sd[k].device, dtype=dst_sd[k].dtype))
                            loaded += 1
            return {
                "source_key": src_key_used,
                "mode": "direct_partial",
                "loaded": loaded,
                "skipped_shape": 0,
                "skipped_unmapped": max(0, len(src_sd) - loaded),
                "skipped_nonfinite": 0,
                "total_dst_keys": len(dst_sd),
            }
    sr_gen.attach_frozen_4x_base(base)
    return {
        "source_key": src_key_used,
        "mode": "frozen_4x_base_prior",
        "loaded": loaded,
        "skipped_shape": 0,
        "skipped_unmapped": 0,
        "skipped_nonfinite": 0,
        "total_dst_keys": len(sr_gen.state_dict()),
    }
def _extract_source_state_dict(
    source: Union[nn.Module, Dict[str, torch.Tensor], str, Path],
    state_key: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], str]:
    src_key_used = "direct"
    if isinstance(source, nn.Module):
        return source.state_dict(), "module"
    if isinstance(source, (str, Path)):
        payload = torch.load(str(source), map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Unrecognized checkpoint object at {source}")
        source = payload
    if isinstance(source, dict):
        if state_key and state_key in source and isinstance(source[state_key], dict):
            return source[state_key], state_key
        if "G_ema" in source and isinstance(source["G_ema"], dict):
            return source["G_ema"], "G_ema"
        if "G" in source and isinstance(source["G"], dict):
            return source["G"], "G"
        return source, "state_dict"
    raise TypeError(f"Unsupported source type {type(source).__name__}")


def build_sr_generator(
    sr_arch: str = "resnet_ps",
    *,
    ngf: int = 64,
    n_blocks: int = 9,
    antialias: bool = True,
    scale: float = DEFAULT_SR_SCALE,
    use_base_head: bool = True,
    growth_ch: Optional[int] = None,
) -> Union[ResnetSR25xGenerator, RRDBSR25xGenerator, ConvNeXtLIIFSR25xGenerator]:
    """Factory for ``--sr-arch {resnet_ps, rrdb_25x, convnext_liif_25x}``."""
    arch = str(sr_arch or "resnet_ps").strip().lower()
    if arch == "resnet_ps":
        return ResnetSR25xGenerator(
            ngf=ngf,
            n_blocks=n_blocks,
            antialias=antialias,
            scale=scale,
            use_base_head=use_base_head,
        )
    if arch == "rrdb_25x":
        return RRDBSR25xGenerator(
            ngf=ngf,
            n_blocks=n_blocks,
            scale=scale,
            use_base_head=use_base_head,
            growth_ch=growth_ch,
        )
    if arch == "convnext_liif_25x":
        return ConvNeXtLIIFSR25xGenerator(
            ngf=ngf,
            n_blocks=n_blocks,
            scale=scale,
            use_base_head=use_base_head,
        )
    raise ValueError(f"Unsupported sr_arch={sr_arch!r}; expected one of {SUPPORTED_SR_ARCHS}")


def warm_start_sr_from_4x_ckpt(
    sr_gen: Union[ResnetSR25xGenerator, RRDBSR25xGenerator, ConvNeXtLIIFSR25xGenerator],
    ckpt_path: Union[str, Path],
    state_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience wrapper to warm-start an SR generator from a 4X checkpoint."""
    return sr_gen.load_from_resnet_generator(ckpt_path, state_key=state_key)

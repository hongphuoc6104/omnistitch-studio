"""Networks for HE-CUT: long-train contrastive unpaired translation THÔ -> H&E.

Design choices (see docs_nckh/research/he_cut/PLAN.md and RECIPE_NOTES.md):
- Plain RGB output (tanh), NO Beer-Lambert / stain-vector / glass-lock priors, so the
  generator is free to reproduce the lab's real H&E look (gray vignetted glass, colors).
- Anti-aliased encoder downsampling via BlurPool ([1, 2, 1] low-pass kernel, Zhang ICML 2019
  / CUT default) so 2-4 px 4X nuclei do not alias on stride-2 downsampling.
- Anti-checkerboard decoder: bilinear upsample + reflection-pad 3x3 conv (no
  ConvTranspose2d), which removed the 4x4 grid artifact seen in ``cut_short``.
- BatchNorm (running stats) instead of InstanceNorm: inference is translation-equivariant
  and tile-size independent, so full-FOV tiled inference has no per-tile color jumps.
- 2-scale spectral-norm PatchGAN discriminator (full + 1/2 avgpool) for macro context.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(ch: int) -> nn.Module:
    return nn.BatchNorm2d(ch)


def init_weights(module: nn.Module, gain: float = 0.02) -> None:
    """Standard CUT/GAN Gaussian weight init (handles spectral-normed layers)."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = getattr(m, "weight_orig", None)
            if w is None:
                w = m.weight
            if w is not None:
                nn.init.normal_(w, 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                nn.init.normal_(m.weight, 1.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class BlurPool(nn.Module):
    """Anti-aliased [1, 2, 1] 2D low-pass filter + strided subsampling (CUT default)."""

    def __init__(self, channels: int, stride: int = 2) -> None:
        super().__init__()
        self.channels = int(channels)
        self.stride = int(stride)
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("filt", k2d[None, None].repeat(self.channels, 1, 1, 1))
        self.pad = nn.ReflectionPad2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(self.pad(x), self.filt.to(dtype=x.dtype), stride=self.stride, groups=self.channels)


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False), _norm(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False), _norm(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class UpBlock(nn.Module):
    """Bilinear x2 upsample + reflection-padded 3x3 conv (checkerboard-free)."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(cin, cout, 3, bias=False),
            _norm(cout),
            nn.ReLU(True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))


class ResnetGenerator(nn.Module):
    """ResNet-9 generator (CUT topology) with BlurPool encoder & checkerboard-free decoder.

    ``encode(x, layers)`` returns intermediate pre-layer features used by PatchNCE.
    Default ``nce_layers`` drop raw-RGB tap 0 (to avoid copying 1-4 px dry-slide Mie grit)
    and tap post-ReLU outputs of conv1, down1, down2 + 2 ResBlocks with equal weights.
    Input/Output in ``[-1, 1]``; spatial dims must be divisible by 4.
    """

    def __init__(self, ngf: int = 64, n_blocks: int = 9, antialias: bool = True) -> None:
        super().__init__()
        self.ngf = int(ngf)
        self.n_blocks = int(n_blocks)
        self.antialias = bool(antialias)

        layers: List[nn.Module] = [
            nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7, bias=False), _norm(ngf), nn.ReLU(True),
        ]
        tap_conv1 = len(layers)  # post-ReLU conv1 (H x W, ngf)

        if self.antialias:
            layers += [
                BlurPool(ngf, stride=2),
                nn.Conv2d(ngf, ngf * 2, 3, stride=1, padding=1, padding_mode="reflect", bias=False),
                _norm(ngf * 2),
                nn.ReLU(True),
            ]
        else:
            layers += [
                nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
                _norm(ngf * 2),
                nn.ReLU(True),
            ]
        tap_down1 = len(layers)  # post-ReLU down1 (H/2 x W/2, 2*ngf)

        if self.antialias:
            layers += [
                BlurPool(ngf * 2, stride=2),
                nn.Conv2d(ngf * 2, ngf * 4, 3, stride=1, padding=1, padding_mode="reflect", bias=False),
                _norm(ngf * 4),
                nn.ReLU(True),
            ]
        else:
            layers += [
                nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
                _norm(ngf * 4),
                nn.ReLU(True),
            ]
        tap_down2 = len(layers)  # post-ReLU down2 (H/4 x W/4, 4*ngf)
        res_start = tap_down2

        layers += [ResBlock(ngf * 4) for _ in range(n_blocks)]
        layers += [
            UpBlock(ngf * 4, ngf * 2),
            UpBlock(ngf * 2, ngf),
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, 3, 7),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

        self._tap_conv1 = tap_conv1
        self._tap_down1 = tap_down1
        self._tap_down2 = tap_down2
        self._res_start = res_start
        self.nce_layers: Tuple[int, ...] = ()
        self.configure_nce_layers("all")
        init_weights(self)

    def configure_nce_layers(self, mode: str = "all") -> Tuple[int, ...]:
        """Select PatchNCE feature taps without mutating ``self.model`` layer indices.

        - ``"all"`` (default): 5 taps ``(conv1, down1, down2, res4, res8)``.
        - ``"deep"`` / ``"deep_pool2"``: drop shallow stride-1/2 taps and keep strictly
          stride-4 semantic bottleneck taps ``(down2, res2, res5, res8)``.
        """
        m = str(mode or "all").strip().lower()
        if m == "all":
            raw_taps = [
                self._tap_conv1,
                self._tap_down1,
                self._tap_down2,
                self._res_start + min(4, self.n_blocks),
                self._res_start + min(8, self.n_blocks),
            ]
        elif m in ("deep", "deep_pool2"):
            raw_taps = [
                self._tap_down2,
                self._res_start + min(2, self.n_blocks),
                self._res_start + min(5, self.n_blocks),
                self._res_start + min(8, self.n_blocks),
            ]
        else:
            raise ValueError(f"Unsupported nce_mode={mode!r}; expected 'all', 'deep', or 'deep_pool2'")
        seen = set()
        taps: List[int] = []
        for idx in raw_taps:
            if idx not in seen:
                seen.add(idx)
                taps.append(idx)
        self.nce_layers = tuple(taps)
        return self.nce_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward_with_feats(
        self,
        x: torch.Tensor,
        layers: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run full generator once while capturing pre-layer NCE features."""
        req = tuple(self.nce_layers if layers is None else layers)
        want = set(req)
        captured: Dict[int, torch.Tensor] = {}
        h = x
        for i, layer in enumerate(self.model):
            if i in want:
                captured[i] = h
            h = layer(h)
        return h, [captured[i] for i in req]

    def encode(
        self,
        x: torch.Tensor,
        layers: Optional[Sequence[int]] = None,
    ) -> List[torch.Tensor]:
        """Extract intermediate pre-layer features up to ``max(layers)``."""
        req = tuple(self.nce_layers if layers is None else layers)
        if not req:
            return []
        want = set(req)
        last = max(req)
        if last >= len(self.model) or min(req) < 0:
            raise ValueError(f"Invalid layer indices {req} for model of length {len(self.model)}")
        captured: Dict[int, torch.Tensor] = {}
        h = x
        for i, layer in enumerate(self.model):
            if i in want:
                captured[i] = h
            if i == last:
                break
            h = layer(h)
        return [captured[i] for i in req]


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN with spectral norm (stable LSGAN training, no norm layers)."""

    def __init__(self, ndf: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        seq: List[nn.Module] = [sn(nn.Conv2d(3, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** n, 8)
            stride = 2 if n < n_layers else 1
            seq += [sn(nn.Conv2d(ndf * prev, ndf * mult, 4, stride, 1)), nn.LeakyReLU(0.2, True)]
        seq += [sn(nn.Conv2d(ndf * mult, 1, 4, 1, 1))]
        self.model = nn.Sequential(*seq)
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MultiScalePatchDiscriminator(nn.Module):
    """Multi-scale spectral-norm PatchGAN (default 2 scales: full + 1/2 avgpool)."""

    def __init__(self, ndf: int = 64, n_layers: int = 3, num_scales: int = 2) -> None:
        super().__init__()
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}")
        self.num_scales = int(num_scales)
        self.scales = nn.ModuleList(PatchDiscriminator(ndf=ndf, n_layers=n_layers) for _ in range(self.num_scales))
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        cur = x
        for i, disc in enumerate(self.scales):
            if i > 0:
                cur = self.downsample(cur)
            outs.append(disc(cur))
        return outs


class PatchSampleMLP(nn.Module):
    """CUT PatchSampleF: sample spatial locations per feature map + 2-layer MLP + L2 norm."""

    def __init__(self, in_channels: Sequence[int], nc: int = 256) -> None:
        super().__init__()
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(c, nc), nn.ReLU(True), nn.Linear(nc, nc)) for c in in_channels
        )
        init_weights(self)

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        num_patches: int = 256,
        patch_ids: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        if len(feats) != len(self.mlps):
            raise ValueError(f"Expected {len(self.mlps)} feature maps, got {len(feats)}")
        out, ids_out = [], []
        for k, f in enumerate(feats):
            b, c, h, w = f.shape
            flat = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
            if patch_ids is not None:
                pid = patch_ids[k]
            else:
                pid = torch.randperm(h * w, device=f.device)[: min(num_patches, h * w)]
            x = self.mlps[k](flat[:, pid, :].reshape(-1, c))
            # Cast to float32 before L2 normalization so eps never underflows in fp16
            out.append(F.normalize(x.float(), dim=1, eps=1e-6))
            ids_out.append(pid)
        return out, ids_out


def feature_channels(gen: ResnetGenerator) -> List[int]:
    """Return channel widths at ``gen.nce_layers`` without mutating BN stats or device."""
    p = next(gen.parameters(), None)
    dev = p.device if p is not None else torch.device("cpu")
    dtype = p.dtype if p is not None else torch.float32
    with torch.no_grad():
        was = gen.training
        gen.eval()
        feats = gen.encode(torch.zeros(1, 3, 64, 64, device=dev, dtype=dtype), gen.nce_layers)
        gen.train(was)
    return [int(f.shape[1]) for f in feats]

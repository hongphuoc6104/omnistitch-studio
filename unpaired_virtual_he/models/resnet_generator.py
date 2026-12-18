"""13-stage ResNet-9 generator, PatchSampleMLP, and multi-scale / Haar-wavelet critics.

Corresponds to Section 3.2 and Table 2 of:
"Virtual H&E Staining of Gastrointestinal Biopsies via Unpaired Deep Image Generation".

Key architectural invariants:
- Anti-aliased encoder downsampling via fixed [1, 2, 1] BlurPool filters.
- Checkerboard-free decoder using bilinear x2 upsampling + reflection-padded 3x3 conv.
- BatchNorm2d (running statistics frozen at eval) rather than InstanceNorm2d, ensuring
  translation-equivariant tiled inference without per-tile tint jumps.
- Exact 13-stage sequential topology (11,383,427 trainable parameters at ngf=64, n_blocks=9):
    enc   : model.0..11   (  378,944 params,  3.33%)
    res_0 : model.12      (1,180,672 params, 10.37%)
    ...
    res_8 : model.20      (1,180,672 params, 10.37%)
    up1   : model.21      (  295,168 params,  2.59%)
    up2   : model.22      (   73,856 params,  0.65%)
    head  : model.23..25  (    9,411 params,  0.08%)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_13_ORDER: Tuple[str, ...] = (
    "enc",
    "res_0",
    "res_1",
    "res_2",
    "res_3",
    "res_4",
    "res_5",
    "res_6",
    "res_7",
    "res_8",
    "up1",
    "up2",
    "head",
)

STAGE_INDEX_RANGES: Dict[str, Tuple[int, int]] = {
    "enc": (0, 11),
    "res_0": (12, 12),
    "res_1": (13, 13),
    "res_2": (14, 14),
    "res_3": (15, 15),
    "res_4": (16, 16),
    "res_5": (17, 17),
    "res_6": (18, 18),
    "res_7": (19, 19),
    "res_8": (20, 20),
    "up1": (21, 21),
    "up2": (22, 22),
    "head": (23, 25),
}


def classify_stage_13(param_key: str) -> str:
    """Map a ResnetGenerator state_dict key to one of the 13 canonical stages (Table 2)."""
    parts = str(param_key).split(".")
    if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
        idx = int(parts[1])
        for stage, (lo, hi) in STAGE_INDEX_RANGES.items():
            if lo <= idx <= hi:
                return stage
    return "head"


def count_trainable_params(module: nn.Module) -> int:
    """Return total parameter count across all learnable tensors in ``module``."""
    return sum(int(p.numel()) for p in module.parameters())


def _norm(ch: int) -> nn.Module:
    return nn.BatchNorm2d(ch)


def init_weights(module: nn.Module, gain: float = 0.02) -> None:
    """Gaussian weight initialization compatible with spectral-normalized layers."""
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


@torch.no_grad()
def ensure_spectral_norm_initialized(module: nn.Module, n_iters: int = 2) -> int:
    """Run power iterations on spectral-normalized layers so eval() is immediately calibrated."""
    count = 0
    for mod in module.modules():
        if hasattr(mod, "weight_orig") and hasattr(mod, "weight_u") and hasattr(mod, "weight_v"):
            w_orig = mod.weight_orig
            u = mod.weight_u
            v = mod.weight_v
            w_mat = w_orig.detach().float().reshape(w_orig.shape[0], -1)
            u_f = u.detach().float()
            v_f = v.detach().float()
            for _ in range(max(1, int(n_iters))):
                v_f = F.normalize(torch.mv(w_mat.t(), u_f), dim=0, eps=1e-12)
                u_f = F.normalize(torch.mv(w_mat, v_f), dim=0, eps=1e-12)
            u.copy_(u_f.to(dtype=u.dtype))
            v.copy_(v_f.to(dtype=v.dtype))
            count += 1
    return count


class BlurPool(nn.Module):
    """Anti-aliased [1, 2, 1] 2D low-pass filter followed by strided downsampling."""

    def __init__(self, channels: int, stride: int = 2) -> None:
        super().__init__()
        self.channels = int(channels)
        self.stride = int(stride)
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("filt", k2d[None, None].repeat(self.channels, 1, 1, 1))
        self.pad = nn.ReflectionPad2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            self.pad(x),
            self.filt.to(device=x.device, dtype=x.dtype),
            stride=self.stride,
            groups=self.channels,
        )


class ResBlock(nn.Module):
    """Residual bottleneck block with reflection padding and BatchNorm2d."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3, bias=False),
            _norm(ch),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3, bias=False),
            _norm(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class UpBlock(nn.Module):
    """Bilinear x2 upsampling + reflection-padded 3x3 convolution (checkerboard-free)."""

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
    """13-stage ResNet-9 unpaired virtual staining generator (11,383,427 parameters).

    Inputs and outputs lie in ``[-1, 1]`` RGB; spatial dimensions must be multiples of 4.
    Supports PatchNCE feature extraction at either all 5 layers or the 4 deep stride-4
    semantic bottleneck taps ``l in {12, 14, 17, 20}`` (Eq. 2).
    """

    def __init__(self, ngf: int = 64, n_blocks: int = 9, antialias: bool = True) -> None:
        super().__init__()
        self.ngf = int(ngf)
        self.n_blocks = int(n_blocks)
        self.antialias = bool(antialias)

        layers: List[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, ngf, 7, bias=False),
            _norm(ngf),
            nn.ReLU(True),
        ]
        tap_conv1 = len(layers)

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
        tap_down1 = len(layers)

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
        tap_down2 = len(layers)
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
        self.configure_nce_layers("deep_pool2")
        init_weights(self)

    def configure_nce_layers(self, mode: str = "deep_pool2") -> Tuple[int, ...]:
        """Configure PatchNCE feature taps without altering ``self.model`` indexing.

        - ``"deep"`` / ``"deep_pool2"`` (Eq. 2 default): 4 stride-4 taps ``(12, 14, 17, 20)``.
        - ``"all"``: 5 multi-scale taps ``(conv1, down1, down2, res4, res8)``.
        """
        m = str(mode or "deep_pool2").strip().lower()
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
        pool2: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run full generator pass while capturing pre-layer PatchNCE features."""
        req = tuple(self.nce_layers if layers is None else layers)
        want = set(req)
        captured: Dict[int, torch.Tensor] = {}
        h = x
        for i, layer in enumerate(self.model):
            if i in want:
                captured[i] = F.avg_pool2d(h, 2, 2) if (pool2 and min(h.shape[-2:]) >= 4) else h
            h = layer(h)
        return h, [captured[i] for i in req]

    def encode(
        self,
        x: torch.Tensor,
        layers: Optional[Sequence[int]] = None,
        pool2: bool = False,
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
                captured[i] = F.avg_pool2d(h, 2, 2) if (pool2 and min(h.shape[-2:]) >= 4) else h
            if i == last:
                break
            h = layer(h)
        return [captured[i] for i in req]


class PatchDiscriminator(nn.Module):
    """70x70 spectral-normalized PatchGAN discriminator."""

    def __init__(self, ndf: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        seq: List[nn.Module] = [sn(nn.Conv2d(3, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2**n, 8)
            stride = 2 if n < n_layers else 1
            seq += [sn(nn.Conv2d(ndf * prev, ndf * mult, 4, stride, 1)), nn.LeakyReLU(0.2, True)]
        seq += [sn(nn.Conv2d(ndf * mult, 1, 4, 1, 1))]
        self.model = nn.Sequential(*seq)
        init_weights(self)
        ensure_spectral_norm_initialized(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MultiScalePatchDiscriminator(nn.Module):
    """Multi-scale spectral-normalized PatchGAN (full resolution + 1/2 avg-pooled scale)."""

    def __init__(self, ndf: int = 64, n_layers: int = 3, num_scales: int = 2) -> None:
        super().__init__()
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}")
        self.num_scales = int(num_scales)
        self.scales = nn.ModuleList(
            PatchDiscriminator(ndf=ndf, n_layers=n_layers) for _ in range(self.num_scales)
        )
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
    """Contrastive PatchSampleF projection head: spatial sampling + 2-layer MLP + L2 norm."""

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
        out: List[torch.Tensor] = []
        ids_out: List[torch.Tensor] = []
        for k, f in enumerate(feats):
            b, c, h, w = f.shape
            flat = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
            if patch_ids is not None:
                pid = patch_ids[k]
            else:
                pid = torch.randperm(h * w, device=f.device)[: min(num_patches, h * w)]
            proj = self.mlps[k](flat[:, pid, :].reshape(-1, c))
            out.append(F.normalize(proj.float(), dim=1, eps=1e-6))
            ids_out.append(pid)
        return out, ids_out


class HaarDWT2D(nn.Module):
    """Fixed orthonormal 2D Haar wavelet transform returning ``(LL, [LH, HL, HH])``."""

    def __init__(self, channels: int = 3) -> None:
        super().__init__()
        self.channels = int(channels)
        k = (
            torch.tensor(
                [
                    [[1.0, 1.0], [1.0, 1.0]],
                    [[-1.0, -1.0], [1.0, 1.0]],
                    [[-1.0, 1.0], [-1.0, 1.0]],
                    [[1.0, -1.0], [-1.0, 1.0]],
                ],
                dtype=torch.float32,
            )
            * 0.5
        )
        self.register_buffer("weight", k.unsqueeze(1).repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
        out = F.conv2d(x, self.weight.to(device=x.device, dtype=x.dtype), stride=2, groups=c)
        out = out.view(b, c, 4, out.shape[-2], out.shape[-1])
        return out[:, :, 0], out[:, :, 1:].reshape(b, c * 3, out.shape[-2], out.shape[-1])


class HaarWaveletHFDiscriminator(nn.Module):
    """Two-level phase-jittered Haar high-frequency critic (4x dual-stream branch, Eq. 3)."""

    def __init__(self, in_ch: int = 3, ndf: int = 48, phase_jitter: bool = True) -> None:
        super().__init__()
        self.dwt = HaarDWT2D(in_ch)
        self.phase_jitter = bool(phase_jitter)
        self.num_scales = 2
        sn = nn.utils.spectral_norm
        hf_ch = in_ch * 3

        def _branch() -> nn.Sequential:
            return nn.Sequential(
                sn(nn.Conv2d(hf_ch, ndf, 4, 2, 1)),
                nn.LeakyReLU(0.2, True),
                sn(nn.Conv2d(ndf, ndf * 2, 4, 2, 1)),
                nn.LeakyReLU(0.2, True),
                sn(nn.Conv2d(ndf * 2, ndf * 4, 4, 1, 1)),
                nn.LeakyReLU(0.2, True),
                sn(nn.Conv2d(ndf * 4, 1, 4, 1, 1)),
            )

        self.head_l1 = _branch()
        self.head_l2 = _branch()
        init_weights(self)
        ensure_spectral_norm_initialized(self)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        inp = x
        if self.phase_jitter and (self.training or (torch.is_grad_enabled() and x.requires_grad)):
            dy = int(torch.randint(0, 2, (1,)).item())
            dx = int(torch.randint(0, 2, (1,)).item())
            if dy or dx:
                h, w = inp.shape[-2], inp.shape[-1]
                inp = F.pad(inp, (dx, 1 - dx, dy, 1 - dy), mode="reflect")[..., :h, :w]
        ll1, hf1 = self.dwt(inp)
        _, hf2 = self.dwt(ll1)
        return [self.head_l1(hf1).float(), self.head_l2(hf2).float()]


def feature_channels(gen: ResnetGenerator) -> List[int]:
    """Infer channel widths at ``gen.nce_layers`` without mutating BatchNorm statistics."""
    p = next(gen.parameters(), None)
    dev = p.device if p is not None else torch.device("cpu")
    dtype = p.dtype if p is not None else torch.float32
    with torch.no_grad():
        was = gen.training
        gen.eval()
        feats = gen.encode(torch.zeros(1, 3, 64, 64, device=dev, dtype=dtype), gen.nce_layers)
        gen.train(was)
    return [int(f.shape[1]) for f in feats]

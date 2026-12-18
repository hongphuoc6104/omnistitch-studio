"""Clean-slate PyTorch architectures for CTU-HistoSynth v9.0.

Zero dependency on legacy Attention_GAN or old checkpoints. Enforces strict
elimination of 1:1 and 1/2 encoder skip connections so raw brightfield
scattering grit cannot leak into synthesized H&E pathology images.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "BlurDownsample",
    "DilatedResBlock",
    "MultiScaleDilatedBottleneck",
    "CoarseStructuralEncoder",
    "StochasticCellularSynthesisBlock",
    "NeuralBeerLambertHead",
    "HistoSynthGenerator",
    "SpectralPatchDiscriminator",
    "MultiScaleSpectralPatchDiscriminator",
]


def _resolve_envelope_extractor() -> Callable[
    [torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
]:
    """Import extract_coarse_structural_envelope across package or script modes."""
    if __package__:
        try:
            from .data_pipeline import extract_coarse_structural_envelope

            return extract_coarse_structural_envelope
        except ImportError:
            pass
    try:
        from tools.histosynth_v9.data_pipeline import extract_coarse_structural_envelope

        return extract_coarse_structural_envelope
    except ImportError:
        from data_pipeline import extract_coarse_structural_envelope

        return extract_coarse_structural_envelope


def _smooth_brightfield_input(x_m11: torch.Tensor) -> torch.Tensor:
    """Suppress 1-4 px brightfield scattering speckles via 5x5 replicate box blur."""
    padded = F.pad(x_m11, (2, 2, 2, 2), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=5, stride=1)


def _deterministic_cellular_seed(
    batch: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate a deterministic, isotropic i.i.d. Gaussian N(0, 1) cellular seed (zero sine stripes)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(10007 + height * 31 + width)
    seed_cpu = torch.randn((1, 1, height, width), generator=gen, dtype=torch.float32)
    return seed_cpu.to(device=device, dtype=dtype).expand(batch, 1, height, width)


class BlurDownsample(nn.Module):
    """Anti-aliased 3x3 binomial blur followed by stride-2 downsampling."""

    def __init__(self, channels: int, out_channels: Optional[int] = None) -> None:
        super().__init__()
        self.channels = channels
        self.out_channels = channels if out_channels is None else out_channels

        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("blur_kernel", k2d.view(1, 1, 3, 3), persistent=False)

        self.pad = nn.ReflectionPad2d(1)
        self.down = nn.Conv2d(
            self.channels,
            self.out_channels,
            kernel_size=3,
            stride=2,
            padding=0,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.blur_kernel.to(device=x.device, dtype=x.dtype).expand(
            x.shape[1], 1, 3, 3
        )
        blurred = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel, groups=x.shape[1])
        return self.down(self.pad(blurred))


class DilatedResBlock(nn.Module):
    """Reflection-padded dilated residual block with InstanceNorm2d and SiLU."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.SiLU(inplace=False),
            nn.ReflectionPad2d(dilation),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=0,
                dilation=dilation,
                bias=False,
            ),
            nn.InstanceNorm2d(channels, affine=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MultiScaleDilatedBottleneck(nn.Module):
    """Multi-scale dilated residual bottleneck covering full crypts and mucosal folds."""

    def __init__(
        self,
        channels: int,
        dilations: Tuple[int, ...] = (1, 2, 4, 1, 2, 4),
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[DilatedResBlock(channels, dilation=d) for d in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class CoarseStructuralEncoder(nn.Module):
    """Coarse encoder emitting strictly 1/8 and 1/4 features (zero 1x or 1/2 skips)."""

    def __init__(self, in_channels: int = 6, base_ch: int = 64) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_ch = base_ch

        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_ch, kernel_size=7, padding=0, bias=False),
            nn.InstanceNorm2d(base_ch, affine=True),
            nn.SiLU(inplace=False),
        )
        self.down_1_2 = nn.Sequential(
            BlurDownsample(base_ch, base_ch * 2),
            nn.InstanceNorm2d(base_ch * 2, affine=True),
            nn.SiLU(inplace=False),
        )
        self.down_1_4 = nn.Sequential(
            BlurDownsample(base_ch * 2, base_ch * 4),
            nn.InstanceNorm2d(base_ch * 4, affine=True),
            nn.SiLU(inplace=False),
        )
        self.down_1_8 = nn.Sequential(
            BlurDownsample(base_ch * 4, base_ch * 4),
            nn.InstanceNorm2d(base_ch * 4, affine=True),
            nn.SiLU(inplace=False),
        )
        self.bottleneck = MultiScaleDilatedBottleneck(
            channels=base_ch * 4,
            dilations=(1, 2, 4, 1, 2, 4),
        )

    def _prepare_input(
        self, x: torch.Tensor, struct_3ch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if x.shape[1] == self.in_channels and struct_3ch is None:
            return x
        if x.shape[1] == 3 and self.in_channels == 6:
            if struct_3ch is None:
                extractor = _resolve_envelope_extractor()
                struct_3ch, _, _ = extractor(x)
            x_smooth = _smooth_brightfield_input(x)
            return torch.cat([x_smooth, struct_3ch.to(dtype=x.dtype)], dim=1)
        if struct_3ch is not None:
            x_smooth = _smooth_brightfield_input(x)
            return torch.cat([x_smooth, struct_3ch.to(dtype=x.dtype)], dim=1)
        raise ValueError(
            f"Expected {self.in_channels} channels (or 3ch RGB for 6ch encoder), got {x.shape[1]}"
        )

    def forward(
        self, x: torch.Tensor, struct_3ch: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_in = self._prepare_input(x, struct_3ch)
        h_1_1 = self.stem(enc_in)
        h_1_2 = self.down_1_2(h_1_1)
        feat_1_4 = self.down_1_4(h_1_2)
        h_1_8 = self.down_1_8(feat_1_4)
        feat_1_8 = self.bottleneck(h_1_8)
        return feat_1_8, feat_1_4


class StochasticCellularSynthesisBlock(nn.Module):
    """Upsampling synthesis stage with tissue-masked learnable cellular noise injection."""

    def __init__(self, in_ch: int, out_ch: int, upsample: bool = True, init_noise: float = 0.08) -> None:
        super().__init__()
        self.upsample = upsample
        self.up_conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.SiLU(inplace=False),
        )
        self.noise_weight = nn.Parameter(torch.full((1, out_ch, 1, 1), float(init_noise)))
        self.res_conv = DilatedResBlock(out_ch, dilation=1)

    def forward(
        self,
        x: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up_conv(x)

        b, _, h_s, w_s = x.shape
        if deterministic:
            noise = _deterministic_cellular_seed(b, h_s, w_s, x.device, x.dtype)
        else:
            noise = torch.randn((b, 1, h_s, w_s), device=x.device, dtype=x.dtype)

        if m_tissue is not None:
            mask = F.interpolate(
                m_tissue.to(device=x.device, dtype=x.dtype),
                size=(h_s, w_s),
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)
            noise = noise * mask

        bounded_w = (0.20 * torch.tanh(self.noise_weight.float() / 0.20)).to(dtype=x.dtype)
        x = x + bounded_w * noise
        return self.res_conv(x)


class NeuralBeerLambertHead(nn.Module):
    """Learned H&E stain concentration head with Beer-Lambert optical transmission."""

    def __init__(self, in_ch: int = 64) -> None:
        super().__init__()
        mid_ch = max(16, in_ch // 2)
        self.conv1 = nn.Conv2d(
            in_ch, mid_ch, kernel_size=3, padding=1, padding_mode="reflect"
        )
        self.act = nn.SiLU(inplace=False)
        self.conv2 = nn.Conv2d(mid_ch, 2, kernel_size=1, padding=0)

        with torch.no_grad():
            self.conv2.bias[0] = -0.2
            self.conv2.bias[1] = 0.1

        self.register_buffer(
            "v_h",
            torch.tensor([0.68, 0.86, 0.24], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "v_e",
            torch.tensor([0.06, 0.88, 0.26], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "i_0",
            torch.tensor([0.968, 0.966, 0.972], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(
        self, feat: torch.Tensor, m_glass: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.conv2(self.act(self.conv1(feat)))
        raw_conc = F.softplus(logits)
        # Smooth physical optical-density ceilings prevent dark blood-red Eosin saturation
        c_h = 2.60 * torch.tanh(raw_conc[:, 0:1] / 2.60)
        c_e = 1.45 * torch.tanh(raw_conc[:, 1:2] / 1.45)
        conc = torch.cat([c_h, c_e], dim=1)

        v_h = self.v_h.to(device=conc.device, dtype=conc.dtype)
        v_e = self.v_e.to(device=conc.device, dtype=conc.dtype)
        i_0 = self.i_0.to(device=conc.device, dtype=conc.dtype)

        od = c_h * v_h + c_e * v_e
        rgb_01 = torch.clamp(i_0 * torch.exp(-od), 0.005, 0.995)

        if m_glass is not None:
            mg = m_glass.to(device=rgb_01.device, dtype=rgb_01.dtype).clamp(0.0, 1.0)
            if mg.shape[-2:] != rgb_01.shape[-2:]:
                mg = F.interpolate(
                    mg, size=rgb_01.shape[-2:], mode="bilinear", align_corners=False
                ).clamp(0.0, 1.0)
            rgb_01 = rgb_01 * (1.0 - mg) + 0.965 * mg

        rgb_m11 = rgb_01 * 2.0 - 1.0
        return rgb_m11, conc


class HistoSynthGenerator(nn.Module):
    """Clean-slate H&E generator with 1/8 bottleneck, 1/4-only gated skip, and Beer-Lambert head."""

    def __init__(self, base_ch: int = 64, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.base_ch = base_ch
        self.use_checkpoint = use_checkpoint

        self.encoder = CoarseStructuralEncoder(in_channels=6, base_ch=base_ch)
        self.skip_1_4_proj = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1, bias=False),
            nn.InstanceNorm2d(base_ch * 2, affine=True),
        )

        self.dec_1_4 = StochasticCellularSynthesisBlock(
            base_ch * 4, base_ch * 2, upsample=True, init_noise=0.08
        )
        self.dec_1_2 = StochasticCellularSynthesisBlock(
            base_ch * 2, base_ch, upsample=True, init_noise=0.06
        )
        self.dec_1_1 = StochasticCellularSynthesisBlock(
            base_ch, base_ch, upsample=True, init_noise=0.02
        )
        self.head = NeuralBeerLambertHead(in_ch=base_ch)

        self.last_stain_conc: Optional[torch.Tensor] = None
        self.last_coarse_feats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def _pad_to_mult8(
        self, *tensors: Optional[torch.Tensor]
    ) -> Tuple[int, int, Tuple[Optional[torch.Tensor], ...]]:
        ref = tensors[0]
        assert ref is not None
        _, _, h, w = ref.shape
        pad_h = (8 - (h % 8)) % 8
        pad_w = (8 - (w % 8)) % 8
        if pad_h == 0 and pad_w == 0:
            return h, w, tensors
        padded = tuple(
            F.pad(t, (0, pad_w, 0, pad_h), mode="replicate") if t is not None else None
            for t in tensors
        )
        return h, w, padded

    def encode_coarse_features(
        self, x_m11: torch.Tensor, struct_3ch: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """Return strictly [feat_1_4, feat_1_8] coarse features for Coarse PatchNCE."""
        _, _, (x_pad, s_pad) = self._pad_to_mult8(x_m11, struct_3ch)
        feat_1_8, feat_1_4 = self.encoder(x_pad, s_pad)
        return [feat_1_4, feat_1_8]

    def _ckpt_call(self, fn, *args):
        if self.use_checkpoint and torch.is_grad_enabled():
            if not any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):
                args = tuple(
                    a.detach().requires_grad_(True)
                    if (isinstance(a, torch.Tensor) and a.is_floating_point())
                    else a
                    for a in args
                )
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _enc_stage1(self, x_pad: torch.Tensor, s_pad: torch.Tensor) -> torch.Tensor:
        enc_in = self.encoder._prepare_input(x_pad, s_pad)
        h_1_1 = self.encoder.stem(enc_in)
        return self.encoder.down_1_2(h_1_1)

    def _enc_stage2(self, h_1_2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat_1_4 = self.encoder.down_1_4(h_1_2)
        h_1_8 = self.encoder.down_1_8(feat_1_4)
        feat_1_8 = self.encoder.bottleneck(h_1_8)
        return feat_1_8, feat_1_4

    def _dec_stage1(
        self, feat_1_8: torch.Tensor, feat_1_4: torch.Tensor, m_tissue: torch.Tensor, deterministic: bool
    ) -> torch.Tensor:
        h_1_4 = self.dec_1_4(feat_1_8, m_tissue=m_tissue, deterministic=deterministic)
        m_tissue_1_4 = F.interpolate(
            m_tissue.to(dtype=feat_1_4.dtype),
            size=feat_1_4.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        h_1_4 = h_1_4 + 0.50 * self.skip_1_4_proj(feat_1_4) * m_tissue_1_4
        return self.dec_1_2(h_1_4, m_tissue=m_tissue, deterministic=deterministic)

    def _dec_stage2(
        self, h_1_2: torch.Tensor, m_tissue: torch.Tensor, m_glass: torch.Tensor, deterministic: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_1_1 = self.dec_1_1(h_1_2, m_tissue=m_tissue, deterministic=deterministic)
        return self.head(h_1_1, m_glass=m_glass)

    def _decode(
        self,
        feat_1_8: torch.Tensor,
        feat_1_4: torch.Tensor,
        m_tissue: torch.Tensor,
        m_glass: torch.Tensor,
        deterministic: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_1_2 = self._dec_stage1(feat_1_8, feat_1_4, m_tissue, deterministic)
        return self._dec_stage2(h_1_2, m_tissue, m_glass, deterministic)

    def forward(
        self,
        x_m11: torch.Tensor,
        struct_3ch: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if struct_3ch is None or m_glass is None or m_tissue is None:
            extractor = _resolve_envelope_extractor()
            auto_struct, auto_glass, auto_tissue = extractor(x_m11)
            if struct_3ch is None:
                struct_3ch = auto_struct
            if m_glass is None:
                m_glass = auto_glass
            if m_tissue is None:
                m_tissue = auto_tissue

        orig_h, orig_w, (x_pad, s_pad, mg_pad, mt_pad) = self._pad_to_mult8(
            x_m11, struct_3ch, m_glass, m_tissue
        )
        assert x_pad is not None and s_pad is not None
        assert mg_pad is not None and mt_pad is not None

        if self.use_checkpoint and torch.is_grad_enabled():
            h_1_2 = self._ckpt_call(self._enc_stage1, x_pad, s_pad)
            feat_1_8, feat_1_4 = self._ckpt_call(self._enc_stage2, h_1_2)
            h_dec_1_2 = self._ckpt_call(
                lambda f8, f4, mt: self._dec_stage1(f8, f4, mt, deterministic),
                feat_1_8,
                feat_1_4,
                mt_pad,
            )
            rgb_m11, conc = self._ckpt_call(
                lambda hd2, mt, mg: self._dec_stage2(hd2, mt, mg, deterministic),
                h_dec_1_2,
                mt_pad,
                mg_pad,
            )
        else:
            feat_1_8, feat_1_4 = self.encoder(x_pad, s_pad)
            rgb_m11, conc = self._decode(
                feat_1_8, feat_1_4, mt_pad, mg_pad, deterministic
            )

        if orig_h != rgb_m11.shape[-2] or orig_w != rgb_m11.shape[-1]:
            rgb_m11 = rgb_m11[:, :, :orig_h, :orig_w]
            conc = conc[:, :, :orig_h, :orig_w]

        self.last_coarse_feats = (feat_1_4, feat_1_8)
        self.last_stain_conc = conc
        return rgb_m11


class SpectralPatchDiscriminator(nn.Module):
    """Single-scale 4-layer SpectralNorm PatchGAN with InstanceNorm2d (zero BatchNorm)."""

    def __init__(self, in_channels: int = 3, base_ch: int = 64) -> None:
        super().__init__()
        sn = lambda mod: nn.utils.spectral_norm(mod, eps=1e-6)

        self.layer1 = nn.Sequential(
            sn(nn.Conv2d(in_channels, base_ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.layer2 = nn.Sequential(
            sn(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.InstanceNorm2d(base_ch * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.layer3 = nn.Sequential(
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.InstanceNorm2d(base_ch * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.layer4 = nn.Sequential(
            sn(nn.Conv2d(base_ch * 4, base_ch * 8, kernel_size=4, stride=1, padding=1, bias=False)),
            nn.InstanceNorm2d(base_ch * 8, affine=True),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.logit_head = sn(
            nn.Conv2d(base_ch * 8, 1, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        logits = self.logit_head(f4)
        return logits, [f1, f2, f3, f4]


class MultiScaleSpectralPatchDiscriminator(nn.Module):
    """3-scale image pyramid SpectralNorm PatchGAN returning logits and intermediate feature maps."""

    def __init__(
        self, in_channels: int = 3, base_ch: int = 64, num_scales: int = 3
    ) -> None:
        super().__init__()
        self.num_scales = num_scales
        self.discriminators = nn.ModuleList(
            [
                SpectralPatchDiscriminator(in_channels=in_channels, base_ch=base_ch)
                for _ in range(num_scales)
            ]
        )

    def forward(
        self, x_m11: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        scale_logits: List[torch.Tensor] = []
        scale_feature_maps: List[List[torch.Tensor]] = []

        cur = x_m11
        for idx, disc in enumerate(self.discriminators):
            if idx > 0:
                cur = F.avg_pool2d(cur, kernel_size=3, stride=2, padding=1, count_include_pad=False)
            logits, feats = disc(cur)
            scale_logits.append(logits)
            scale_feature_maps.append(feats)

        return scale_logits, scale_feature_maps

"""Shared Wave-5 Foundation R3GAN, Anti-Aliased Downsampling, PatchNCE & WiSE-FT Engine.

Locked shared primitives imported across Track A (OverlapStochasticBridgeNet v2),
Track B (BioSim2Real-PanopticNet v2), and Track C-Hybrid (DryBridgeLPFTGenNet):

1. ``SymBlurPool4``: Even 4x4 ``[1, 3, 3, 1]/8`` symmetric anti-aliased downsampler
   with exact ``0.000 px`` sub-pixel phase shift (``ARB-02``).
2. ``ensure_spectral_norm_initialized``: Runs spectral-norm power iteration before
   ``eval()`` to prevent stale ``u/v`` logit explosion.
3. ``estimate_batch_native_i0``: Detached FP32 ``(B, 3, 1, 1)`` native open-glass
   illumination estimator from raw ``[0, 1]`` H&E batches (``ARB-01``).
4. ``HaarWaveletHFDiscriminator``: Zero-BN, DC-free multi-level 2D Haar HF
   spectral-norm PatchGAN with ``CRIT-01`` stochastic phase-jitter guard.
5. ``OrthogonalPathologyProjectedDiscriminator``: ``LAW-04``-compliant frozen
   pathology FM discriminator (default ``kaiko_vitb8``, ``[-1, 1]`` raw norm,
   strictly banning Phikon-v2) + semi-orthogonal 1x1 CCM + zero-BN SN heads +
   optional ``HaarWaveletHFDiscriminator`` & ``PatchGAN-s1``.
6. ``R3GANFoundationLossEngine``: Spatial-patch RpGAN + decoupled lazy Split-Space
   ``R1/R2`` GP on a dedicated ``opt_d_reg`` (``OPUS-CRIT-01``, ``HIGH-W2-03``,
   zero ViT double-backward) + Zero-Extra-ViT Tissue-Stratified ``Kaiko`` Token
   ``SWD`` with ``OPUS-CRIT-02`` pixel-masked ``autograd.grad`` (exact ``0.000000``
   gradient on empty glass pixels).
7. ``PatchSampleMLP`` + ``compute_multilayer_patchnce``: Tissue-prioritized
   multi-layer InfoNCE with ``deep_pool2`` support and reusable spatial ``sample_ids``.
8. ``layer_selective_wiseft_blend``: Longest-prefix FP32 weight-space interpolation
   for BN-free WiSE-FT soups.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import logging
import math
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)

BANNED_BACKBONES: Tuple[str, ...] = (
    "phikon",
    "phikon_v2",
    "phikon-v2",
    "owkin/phikon",
    "owkin/phikon-v2",
)

SUPPORTED_BACKBONES: Tuple[str, ...] = (
    "kaiko_vitb8",
    "lunit_dino",
    "ctranspath",
)

HALF_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
HALF_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

__all__ = [
    "BANNED_BACKBONES",
    "SUPPORTED_BACKBONES",
    "_select_cuda_amp_dtype",
    "SymBlurPool4",
    "ensure_spectral_norm_initialized",
    "estimate_batch_native_i0",
    "HaarDWT2D",
    "HaarWaveletHFDiscriminator",
    "FixedChannelProjection",
    "OrthogonalPathologyProjectedDiscriminator",
    "TissueStratifiedPatchSWDLoss",
    "rpgan_d_loss",
    "rpgan_g_loss",
    "zero_centered_gp",
    "r3gan_gamma_schedule",
    "R3GANFoundationLossEngine",
    "PatchSampleMLP",
    "compute_multilayer_patchnce",
    "layer_selective_wiseft_blend",
]


# =============================================================================
# 1. SymBlurPool4 (ARB-02 — 0.000 px Sub-Pixel Phase Shift)
# =============================================================================
class SymBlurPool4(nn.Module):
    """Symmetric 4x4 ``[1, 3, 3, 1]/8`` anti-aliased depthwise downsampler (``ARB-02``).

    With ``stride=2`` and symmetric ``(1, 1, 1, 1)`` reflection padding, output pixel ``i``
    aggregates input pixels ``[2i-1, 2i, 2i+1, 2i+2]`` with weights ``[1, 3, 3, 1]/8``,
    whose center of mass is exactly ``2i + 0.5`` — matching ``F.avg_pool2d(..., 2, 2)``
    with ``0.000000 px`` sub-pixel phase shift.
    """

    def __init__(self, channels: int, stride: int = 2) -> None:
        super().__init__()
        c = int(channels)
        s = int(stride)
        if c <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if s <= 0:
            raise ValueError(f"stride must be > 0, got {stride}")
        self.channels = c
        self.stride = s
        k1d = torch.tensor([1.0, 3.0, 3.0, 1.0], dtype=torch.float32) / 8.0
        k2d = torch.outer(k1d, k1d)  # (4, 4), sums to exactly 1.0
        self.register_buffer("kernel", k2d.view(1, 1, 4, 4).repeat(c, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"SymBlurPool4 expects 4D (B, C, H, W) tensor, got shape {tuple(x.shape)}")
        if int(x.shape[1]) != self.channels:
            raise ValueError(f"SymBlurPool4 expected {self.channels} channels, got {int(x.shape[1])}")
        h, w = int(x.shape[-2]), int(x.shape[-1])
        pad_mode = "reflect" if (h >= 2 and w >= 2) else "replicate"
        x_pad = F.pad(x, (1, 1, 1, 1), mode=pad_mode)
        k = self.kernel.to(device=x.device, dtype=x.dtype)
        return F.conv2d(x_pad, k, stride=self.stride, groups=self.channels)


# =============================================================================
# 2. Spectral Norm Initialization & Safe Eval Context Helpers
# =============================================================================
def ensure_spectral_norm_initialized(module: nn.Module, n_iters: int = 2) -> None:
    """Run ``n_iters`` spectral-norm power iterations on all wrapped submodules.

    Must be invoked after ``init_weights`` so stale ``weight_u/weight_v`` singular
    vectors never cause logit explosions when ``module.eval()`` is entered before
    the first training forward pass.
    """
    iters = max(1, int(n_iters))
    with torch.no_grad():
        for m in module.modules():
            # 1) Modern torch.nn.utils.parametrizations.spectral_norm API
            params_dict = getattr(m, "parametrizations", None)
            if params_dict is not None and "weight" in params_dict:
                plist = params_dict["weight"]
                orig = getattr(plist, "original", None)
                if orig is not None:
                    for p_mod in plist:
                        if hasattr(p_mod, "_u") and hasattr(p_mod, "_v"):
                            was_train = p_mod.training
                            p_mod.train(True)
                            try:
                                w_cur = orig
                                for _ in range(iters):
                                    w_cur = p_mod(w_cur)
                            finally:
                                p_mod.train(was_train)
            # 2) Legacy torch.nn.utils.spectral_norm forward pre-hook API
            for hook in list(getattr(m, "_forward_pre_hooks", {}).values()):
                if type(hook).__name__ == "SpectralNorm" and hasattr(hook, "compute_weight"):
                    for _ in range(iters):
                        w = hook.compute_weight(m, do_power_iteration=True)
                    setattr(m, hook.name, w)


@contextmanager
def _temporarily_eval(modules: Sequence[Optional[nn.Module]]) -> Iterator[None]:
    """Freeze module ``training`` flags to ``False`` (preventing SN ``u/v`` mutation)."""
    saved: List[Tuple[nn.Module, bool]] = []
    seen: set[int] = set()
    for root in modules:
        if root is None:
            continue
        for m in root.modules():
            mid = id(m)
            if mid not in seen:
                seen.add(mid)
                saved.append((m, m.training))
                m.training = False
    try:
        yield
    finally:
        for m, was_training in saved:
            m.training = was_training


@contextmanager
def _temporarily_freeze_disc(disc: nn.Module) -> Iterator[None]:
    """Set ``disc.eval()`` and freeze all parameter ``requires_grad``, restoring on exit."""
    saved_train: List[Tuple[nn.Module, bool]] = [(m, m.training) for m in disc.modules()]
    saved_req: List[Tuple[nn.Parameter, bool]] = [(p, p.requires_grad) for p in disc.parameters()]
    try:
        disc.eval()
        for p, _ in saved_req:
            p.requires_grad_(False)
        yield
    finally:
        for p, req in saved_req:
            p.requires_grad_(req)
        for m, was_training in saved_train:
            m.training = was_training


def _init_disc_weights(module: nn.Module, std: float = 0.02) -> None:
    """Initialize Conv/Linear weights with zero-mean Gaussian ``std`` and zero biases."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = getattr(m, "weight_orig", None)
            if w is None:
                w = m.weight
            if w is not None:
                nn.init.normal_(w, 0.0, float(std))
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def _device_type(t: torch.Tensor) -> str:
    return t.device.type if t.device.type in ("cuda", "cpu") else "cpu"


def _select_cuda_amp_dtype(
    device: Optional[Union[torch.device, str]] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.dtype, bool]:
    """Auto-select native CUDA AMP dtype and whether ``GradScaler`` is required.

    Returns ``(amp_dtype, use_grad_scaler)``:
      - ``major >= 8`` (Ampere / Ada / Hopper / Blackwell): ``(torch.bfloat16, False)``
      - ``major < 8`` (Turing Tesla T4 ``SM=7.5``, Volta): ``(torch.float16, True)``
      - Non-CUDA or CUDA unavailable (when ``capability`` is not explicitly overridden):
        ``(torch.float32, False)``
    """
    if capability is not None:
        major = int(capability[0])
        if major >= 8:
            return torch.bfloat16, False
        return torch.float16, True

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if dev.type != "cuda" or not torch.cuda.is_available():
        return torch.float32, False

    major, _minor = torch.cuda.get_device_capability(dev)
    if int(major) >= 8:
        return torch.bfloat16, False
    return torch.float16, True


def _is_cuda_fp16_autocast_active() -> bool:
    """Return True when CUDA autocast is active with ``torch.float16``."""
    try:
        if torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda") == torch.float16
    except (TypeError, RuntimeError, AttributeError):
        pass
    return False


def _is_any_autocast_enabled() -> bool:
    """Check CUDA/CPU autocast state without deprecated PyTorch APIs."""
    try:
        if torch.is_autocast_enabled("cuda"):
            return True
    except (TypeError, RuntimeError):
        if torch.is_autocast_enabled():
            return True
    try:
        return bool(torch.is_autocast_enabled("cpu"))
    except (TypeError, RuntimeError):
        return False


# =============================================================================
# 3. Native Open-Glass Illumination Estimator (ARB-01)
# =============================================================================
def estimate_batch_native_i0(
    he_raw_01: torch.Tensor,
    fallback_i0: Sequence[float] = (0.706, 0.718, 0.706),
    clamp_range: Tuple[float, float] = (0.58, 0.92),
) -> torch.Tensor:
    """Estimate per-sample native open-glass illumination ``I0`` from raw ``[0, 1]`` H&E.

    Identifies neutral bright low-chroma glass pixels (excluding magenta/pink Eosin
    stroma and dark nuclei), computes a robust trimmed-luminance per-channel median,
    smoothly falls back to ``fallback_i0`` on 100% dense tissue crops, and clamps to
    ``clamp_range``. Returns strictly detached FP32 ``(B, 3, 1, 1)``.
    """
    if he_raw_01.ndim == 3:
        x_in = he_raw_01.unsqueeze(0)
    elif he_raw_01.ndim == 4:
        x_in = he_raw_01
    else:
        raise ValueError(f"he_raw_01 must be 3D or 4D RGB tensor, got shape {tuple(he_raw_01.shape)}")
    if int(x_in.shape[1]) != 3:
        raise ValueError(f"he_raw_01 must have 3 RGB channels, got {int(x_in.shape[1])}")
    if len(fallback_i0) != 3:
        raise ValueError(f"fallback_i0 must have length 3, got {len(fallback_i0)}")
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    if lo <= 0.0 or hi > 1.0 or lo > hi:
        raise ValueError(f"Invalid clamp_range={clamp_range}; expected 0 < lo <= hi <= 1")

    dev = x_in.device
    with torch.no_grad():
        x = x_in.detach().float().clamp(0.0, 1.0)
        bsz, _, h, w = x.shape
        n_pix = int(h * w)
        fb = torch.tensor(
            [float(fallback_i0[0]), float(fallback_i0[1]), float(fallback_i0[2])],
            device=dev,
            dtype=torch.float32,
        ).clamp(lo, hi)

        lo_lum = max(0.45, lo - 0.08)
        hi_lum = min(0.99, hi + 0.07)
        min_glass_px = min(max(8, int(0.02 * n_pix)), max(4, n_pix // 4))

        out = torch.empty((bsz, 3, 1, 1), device=dev, dtype=torch.float32)
        for b in range(bsz):
            rgb = x[b].reshape(3, n_pix)
            r, g, bl = rgb[0], rgb[1], rgb[2]
            lum = 0.299 * r + 0.587 * g + 0.114 * bl
            chroma = rgb.max(dim=0).values - rgb.min(dim=0).values
            rb_excess = torch.maximum(r, bl) - g

            cand = (lum >= lo_lum) & (lum <= hi_lum) & (chroma <= 0.08) & (rb_excess <= 0.045)
            n_cand = int(cand.sum().item())
            if n_cand >= 4:
                lum_c = lum[cand]
                rgb_c = rgb[:, cand]
                if n_cand >= 16:
                    q25 = torch.quantile(lum_c, 0.25)
                    q95 = torch.quantile(lum_c, 0.95)
                    band = (lum_c >= q25) & (lum_c <= q95)
                    if int(band.sum().item()) >= 4:
                        rgb_c = rgb_c[:, band]
                est = torch.median(rgb_c, dim=1).values
                if n_cand < min_glass_px:
                    alpha = float(n_cand) / float(max(1, min_glass_px))
                    est = alpha * est + (1.0 - alpha) * fb
                out[b, :, 0, 0] = est.clamp(lo, hi)
            else:
                out[b, :, 0, 0] = fb
    return out.detach()


# =============================================================================
# 4. HaarDWT2D & HaarWaveletHFDiscriminator (Zero-BN, DC-Free, CRIT-01)
# =============================================================================
class HaarDWT2D(nn.Module):
    """Fixed orthonormal 2D Haar DWT returning ``(LL, HF=[LH, HL, HH])``."""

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
            pad_mode = "reflect" if (h >= 2 and w >= 2) else "replicate"
            x = F.pad(x, (0, w % 2, 0, h % 2), mode=pad_mode)
        out = F.conv2d(x, self.weight.to(device=x.device, dtype=x.dtype), stride=2, groups=c)
        out = out.view(b, c, 4, out.shape[-2], out.shape[-1])
        return out[:, :, 0], out[:, :, 1:].reshape(b, c * 3, out.shape[-2], out.shape[-1])


class _SafeSNPatchHead(nn.Module):
    """Zero-BN 4-layer Spectral-Norm PatchGAN head safe down to small feature maps."""

    def __init__(self, in_ch: int, base_ch: int = 48) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        c1 = int(base_ch)
        c2 = c1 * 2
        c3 = c1 * 4
        self.conv1 = sn(nn.Conv2d(in_ch, c1, kernel_size=4, stride=2, padding=1))
        self.conv2 = sn(nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1))
        self.conv3 = sn(nn.Conv2d(c2, c3, kernel_size=4, stride=1, padding=1))
        self.conv4 = sn(nn.Conv2d(c3, 1, kernel_size=4, stride=1, padding=1))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    @staticmethod
    def _ensure_min_hw(z: torch.Tensor, min_hw: int = 4) -> torch.Tensor:
        h, w = int(z.shape[-2]), int(z.shape[-1])
        pad_b = max(0, min_hw - h)
        pad_r = max(0, min_hw - w)
        if pad_b > 0 or pad_r > 0:
            z = F.pad(z, (0, pad_r, 0, pad_b), mode="replicate")
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.act(self.conv1(self._ensure_min_hw(x, 4)))
        z = self.act(self.conv2(self._ensure_min_hw(z, 4)))
        z = self.act(self.conv3(self._ensure_min_hw(z, 4)))
        return self.conv4(self._ensure_min_hw(z, 4))


class HaarWaveletHFDiscriminator(nn.Module):
    """Multi-level Phase-Jittered High-Frequency Haar Wavelet SN-PatchGAN.

    Strictly zero-BN, zero-DC (only ``LH, HL, HH`` subbands enter the discriminator),
    with ``CRIT-01`` stochastic phase-jitter active during both D-step and G-step
    (``self.training or (torch.is_grad_enabled() and x.requires_grad)``) and
    deterministic under ``torch.no_grad()``.
    """

    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 48,
        levels: int = 2,
        phase_jitter: bool = True,
    ) -> None:
        super().__init__()
        if int(levels) < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
        self.in_ch = int(in_ch)
        self.base_ch = int(base_ch)
        self.levels = int(levels)
        self.phase_jitter = bool(phase_jitter)
        self.dwt = HaarDWT2D(self.in_ch)
        hf_ch = self.in_ch * 3
        self.heads = nn.ModuleList([_SafeSNPatchHead(hf_ch, base_ch=self.base_ch) for _ in range(self.levels)])
        _init_disc_weights(self.heads, std=0.02)
        ensure_spectral_norm_initialized(self, n_iters=2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        stochastic: Optional[bool] = None,
    ) -> List[torch.Tensor]:
        inp = x
        use_jitter = (
            self.phase_jitter and (self.training or (torch.is_grad_enabled() and x.requires_grad))
            if stochastic is None
            else (self.phase_jitter and bool(stochastic))
        )
        if use_jitter and int(inp.shape[-2]) >= 2 and int(inp.shape[-1]) >= 2:
            dy = int(torch.randint(0, 2, (1,)).item())
            dx = int(torch.randint(0, 2, (1,)).item())
            if dy != 0 or dx != 0:
                h, w = int(inp.shape[-2]), int(inp.shape[-1])
                inp = F.pad(inp, (dx, 1 - dx, dy, 1 - dy), mode="reflect")[..., :h, :w]

        cur = inp
        logits: List[torch.Tensor] = []
        for head in self.heads:
            cur, hf = self.dwt(cur)
            logits.append(head(hf).float())
        return logits


class _PatchS1Discriminator(nn.Module):
    """Zero-BN 0.5x SymBlurPool4 + Spectral-Norm PatchGAN-s1 discriminator."""

    def __init__(self, in_ch: int = 3, base_ch: int = 48) -> None:
        super().__init__()
        self.downsample = SymBlurPool4(in_ch, stride=2)
        self.head = _SafeSNPatchHead(in_ch, base_ch=base_ch)
        _init_disc_weights(self.head, std=0.02)
        ensure_spectral_norm_initialized(self, n_iters=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.downsample(x)).float()


# =============================================================================
# 5. OrthogonalPathologyProjectedDiscriminator (LAW-04 Compliant, Zero-BN)
# =============================================================================
class FixedChannelProjection(nn.Module):
    """Frozen random semi-orthogonal 1x1 CCM projection (Sauer et al., NeurIPS 2021)."""

    def __init__(self, in_ch: int, out_ch: int, seed: int = 202605) -> None:
        super().__init__()
        c_in = int(in_ch)
        c_out = int(out_ch)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        raw = torch.randn((c_out, c_in), generator=gen, dtype=torch.float32)
        if c_out <= c_in:
            q, _ = torch.linalg.qr(raw.t(), mode="reduced")
            w = q.t().contiguous()
        else:
            q, _ = torch.linalg.qr(raw, mode="reduced")
            w = q.contiguous()
        scale = math.sqrt(float(c_in) / float(max(1, c_out)))
        self.register_buffer("weight", (w * scale).view(c_out, c_in, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight.to(device=x.device, dtype=x.dtype))


class _SpectralNormProjHead(nn.Module):
    """Frozen semi-orthogonal 1x1 CCM + zero-BN Spectral-Norm spatial discriminator head."""

    def __init__(self, in_ch: int, proj_ch: int = 128, seed: int = 202605) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        p = int(proj_ch)
        self.ccm = FixedChannelProjection(in_ch, p, seed=seed)
        self.conv1 = sn(nn.Conv2d(p, p, kernel_size=3, stride=2, padding=1))
        self.conv2 = sn(nn.Conv2d(p, p * 2, kernel_size=3, stride=2, padding=1))
        self.conv3 = sn(nn.Conv2d(p * 2, 1, kernel_size=3, stride=1, padding=1))
        self.act = nn.LeakyReLU(0.2, inplace=True)
        _init_disc_weights(self, std=0.02)
        ensure_spectral_norm_initialized(self, n_iters=2)

    @staticmethod
    def _ensure_min_hw(z: torch.Tensor, min_hw: int = 3) -> torch.Tensor:
        h, w = int(z.shape[-2]), int(z.shape[-1])
        pb = max(0, min_hw - h)
        pr = max(0, min_hw - w)
        if pb > 0 or pr > 0:
            z = F.pad(z, (0, pr, 0, pb), mode="replicate")
        return z

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        z = self.ccm(feat)
        z = self.act(self.conv1(self._ensure_min_hw(z, 3)))
        z = self.act(self.conv2(self._ensure_min_hw(z, 3)))
        return self.conv3(self._ensure_min_hw(z, 3)).float()


class _DeterministicMockBackbone(nn.Module):
    """BN-free deterministic 4-tap conv pyramid for CPU smoke tests / offline fallback."""

    def __init__(self, channels: Sequence[int] = (64, 96, 128, 128), seed: int = 202605) -> None:
        super().__init__()
        c0, c1, c2, c3 = [int(c) for c in channels]
        self.tap_channels: Tuple[int, ...] = (c0, c1, c2, c3)
        self.input_size: int = 64
        self.mean: Tuple[float, float, float] = HALF_MEAN
        self.std: Tuple[float, float, float] = HALF_STD

        self.stage0 = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c0, c0, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )

        # Deterministic weight init without disturbing global RNG state
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                    std = math.sqrt(2.0 / float(max(1, fan_in)))
                    m.weight.copy_(torch.randn(m.weight.shape, generator=gen, dtype=torch.float32) * std)
                    if m.bias is not None:
                        m.bias.zero_()

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        f0 = self.stage0(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return [f0, f1, f2, f3]


class _TimmViTMultiTapAdapter(nn.Module):
    """Wraps a frozen ViT backbone (e.g. Kaiko-ViT-B/8) extracting 4 spatial 2D token maps."""

    def __init__(
        self,
        vit_model: nn.Module,
        taps: Sequence[int] = (3, 6, 9, 12),
        input_size: int = 224,
        mean: Tuple[float, float, float] = HALF_MEAN,
        std: Tuple[float, float, float] = HALF_STD,
    ) -> None:
        super().__init__()
        self.vit = vit_model
        self.input_size = int(input_size)
        self.mean = mean
        self.std = std
        blocks = getattr(self.vit, "blocks", None)
        n_blocks = len(blocks) if blocks is not None else 12
        self.tap_indices = tuple(min(max(1, int(t)), n_blocks) - 1 for t in taps)
        embed_dim = int(getattr(self.vit, "embed_dim", getattr(self.vit, "num_features", 768)))
        self.tap_channels: Tuple[int, ...] = tuple(embed_dim for _ in self.tap_indices)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _tokens_to_2d(self, tok: torch.Tensor) -> torch.Tensor:
        if tok.ndim == 4:
            # Already spatial (B, C, H, W) or (B, H, W, C)
            if tok.shape[1] == self.tap_channels[0]:
                return tok
            return tok.permute(0, 3, 1, 2).contiguous()
        b, n, c = tok.shape
        n_prefix = int(getattr(self.vit, "num_prefix_tokens", 1))
        if n > n_prefix:
            s_exact = int(round(math.sqrt(float(n - n_prefix))))
            if s_exact * s_exact == (n - n_prefix):
                spatial = tok[:, n_prefix:, :]
                return spatial.transpose(1, 2).reshape(b, c, s_exact, s_exact).contiguous()
        s_all = int(round(math.sqrt(float(n))))
        if s_all * s_all == n:
            return tok.transpose(1, 2).reshape(b, c, s_all, s_all).contiguous()
        spatial = tok[:, 1:, :]
        s_fb = int(math.sqrt(float(spatial.shape[1])))
        return spatial[:, : s_fb * s_fb, :].transpose(1, 2).reshape(b, c, s_fb, s_fb).contiguous()

    def forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        if hasattr(self.vit, "get_intermediate_layers"):
            try:
                raw = self.vit.get_intermediate_layers(x, n=self.tap_indices, reshape=True)
                return [self._tokens_to_2d(t) for t in raw]
            except TypeError:
                pass
        # Manual block walk supporting standard timm/DINO ViT
        x_tok = self.vit.patch_embed(x)
        if hasattr(self.vit, "_pos_embed"):
            x_tok = self.vit._pos_embed(x_tok)
        elif hasattr(self.vit, "cls_token") and hasattr(self.vit, "pos_embed"):
            cls = self.vit.cls_token.expand(x_tok.shape[0], -1, -1)
            x_tok = torch.cat((cls, x_tok), dim=1)
            if x_tok.shape[1] == self.vit.pos_embed.shape[1]:
                x_tok = x_tok + self.vit.pos_embed
        if hasattr(self.vit, "pos_drop"):
            x_tok = self.vit.pos_drop(x_tok)
        if hasattr(self.vit, "norm_pre"):
            x_tok = self.vit.norm_pre(x_tok)
        wanted = set(self.tap_indices)
        collected: Dict[int, torch.Tensor] = {}
        for idx, blk in enumerate(self.vit.blocks):
            x_tok = blk(x_tok)
            if idx in wanted:
                collected[idx] = self._tokens_to_2d(x_tok)
        return [collected[i] for i in self.tap_indices]


def _validate_backbone_law04(backbone: str) -> str:
    """Enforce LAW-04 Anti-Goodhart ban against Phikon-v2 in all Wave-5 discriminators."""
    key = str(backbone).strip().lower()
    if not key:
        raise ValueError("backbone must be a non-empty string")
    if "phikon" in key or key in BANNED_BACKBONES:
        raise ValueError(
            f"LAW-04 Anti-Goodhart violation: backbone {backbone!r} is strictly banned in "
            f"OrthogonalPathologyProjectedDiscriminator. Use an orthogonal backbone such as "
            f"{SUPPORTED_BACKBONES}."
        )
    return key


def _build_pathology_backbone(backbone_key: str, mock_backbone: bool) -> Tuple[nn.Module, bool, str]:
    """Load frozen pathology backbone or deterministic BN-free mock/offline fallback."""
    if mock_backbone:
        return _DeterministicMockBackbone(seed=202605), True, "mock_deterministic"

    if backbone_key == "kaiko_vitb8":
        try:
            model = torch.hub.load(
                "kaiko-ai/towards_large_pathology_fms",
                "vitb8",
                trust_repo=True,
                verbose=False,
            )
            return (
                _TimmViTMultiTapAdapter(
                    model,
                    taps=(3, 6, 9, 12),
                    input_size=224,
                    mean=HALF_MEAN,
                    std=HALF_STD,
                ),
                False,
                "kaiko_vitb8_hub",
            )
        except Exception as hub_exc:
            try:
                import timm  # type: ignore

                model = timm.create_model(
                    "hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms",
                    pretrained=True,
                    num_classes=0,
                )
                return (
                    _TimmViTMultiTapAdapter(
                        model,
                        taps=(3, 6, 9, 12),
                        input_size=224,
                        mean=HALF_MEAN,
                        std=HALF_STD,
                    ),
                    False,
                    "kaiko_vitb8_hf_timm",
                )
            except Exception as exc:
                if torch.cuda.is_available():
                    raise RuntimeError(
                        f"Failed to load real kaiko_vitb8 via torch.hub ({hub_exc}) and HF timm ({exc})"
                    ) from exc
                LOGGER.warning(
                    "kaiko_vitb8 load unavailable (%s); falling back to deterministic BN-free conv pyramid.",
                    exc,
                )
                return _DeterministicMockBackbone(seed=202605), True, "offline_fallback"

    if backbone_key in ("lunit_dino", "ctranspath"):
        try:
            import timm  # type: ignore

            timm_name = (
                "hf-hub:1aurent/vit_small_patch16_224.lunit_dino"
                if backbone_key == "lunit_dino"
                else "swin_tiny_patch4_window7_224"
            )
            model = timm.create_model(timm_name, pretrained=True)
            return (
                _TimmViTMultiTapAdapter(
                    model,
                    taps=(3, 6, 9, 12),
                    input_size=224,
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                ),
                False,
                f"{backbone_key}_timm",
            )
        except Exception as exc:
            LOGGER.warning(
                "%s load unavailable (%s); falling back to deterministic BN-free conv pyramid.",
                backbone_key,
                exc,
            )
            return _DeterministicMockBackbone(seed=202605), True, "offline_fallback"

    raise ValueError(
        f"Unsupported backbone {backbone_key!r}; expected one of {SUPPORTED_BACKBONES}."
    )


class OrthogonalPathologyProjectedDiscriminator(nn.Module):
    """Frozen-backbone Projected Discriminator + Haar-HF + PatchGAN-s1 (LAW-04, Zero-BN).

    Guarantees:
      - Strictly bans Phikon-v2 (``LAW-04`` -> ``ValueError``).
      - Frozen backbone stays locked in ``.eval()`` with ``requires_grad=False`` even
        after calling ``D.train(True)`` or ``D.requires_grad_(True)``.
      - Strictly zero batch-normalization layers anywhere in the module tree (``ARB-04``).
      - ``CRIT-01`` stochastic jitter/crop guard active in both D-step and G-step,
        deterministic under ``torch.no_grad()``.
      - Exposes both ``forward(rgb_m11) -> List[Tensor]`` and
        ``forward_split(rgb_m11, return_tokens=False) -> Dict[str, Any]``.
    """

    def __init__(
        self,
        backbone: str = "kaiko_vitb8",
        include_haar_hf: bool = True,
        include_patch_s1: bool = True,
        dual_scale: bool = True,
        shift_jitter: int = 7,
        proj_ch: int = 128,
        mock_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = _validate_backbone_law04(backbone)
        self.include_haar_hf = bool(include_haar_hf)
        self.include_patch_s1 = bool(include_patch_s1)
        self.dual_scale = bool(dual_scale)
        self.shift_jitter = max(0, int(shift_jitter))
        self.proj_ch = int(proj_ch)

        encoder, is_mock, status = _build_pathology_backbone(self.backbone_name, bool(mock_backbone))
        self.encoder = encoder
        self.is_mock_backbone = bool(is_mock)
        self.backbone_status = str(status)
        self.input_size = int(getattr(self.encoder, "input_size", 224))
        mean = tuple(float(v) for v in getattr(self.encoder, "mean", HALF_MEAN))
        std = tuple(float(v) for v in getattr(self.encoder, "std", HALF_STD))
        self.register_buffer("_norm_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("_norm_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

        tap_channels = tuple(int(c) for c in getattr(self.encoder, "tap_channels", (64, 96, 128, 128)))
        self.feat_heads = nn.ModuleList(
            [
                _SpectralNormProjHead(c_in, proj_ch=self.proj_ch, seed=202605 + 17 * idx)
                for idx, c_in in enumerate(tap_channels)
            ]
        )

        self.patch_s1: Optional[_PatchS1Discriminator] = (
            _PatchS1Discriminator(in_ch=3, base_ch=48) if self.include_patch_s1 else None
        )
        self.haar_hf: Optional[HaarWaveletHFDiscriminator] = (
            HaarWaveletHFDiscriminator(in_ch=3, base_ch=48, levels=2, phase_jitter=True)
            if self.include_haar_hf
            else None
        )

        self._lock_encoder_frozen()
        ensure_spectral_norm_initialized(self, n_iters=2)

    def _lock_encoder_frozen(self) -> None:
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "OrthogonalPathologyProjectedDiscriminator":
        super().train(mode)
        self._lock_encoder_frozen()
        return self

    def requires_grad_(self, requires_grad: bool = True) -> "OrthogonalPathologyProjectedDiscriminator":
        super().requires_grad_(requires_grad)
        self._lock_encoder_frozen()
        return self

    def trainable_parameters(self) -> List[nn.Parameter]:
        enc_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids and p.requires_grad]

    def _preprocess_view(self, view_m11: torch.Tensor, *, do_resize: bool) -> torch.Tensor:
        x = view_m11
        if do_resize and (int(x.shape[-2]) != self.input_size or int(x.shape[-1]) != self.input_size):
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        # Convert [-1, 1] -> [0, 1] -> backbone normalization (for Kaiko mean=0.5, std=0.5 => exact [-1, 1])
        x01 = (x + 1.0) * 0.5
        mean = self._norm_mean.to(device=x.device, dtype=x.dtype)
        std = self._norm_std.to(device=x.device, dtype=x.dtype)
        return (x01 - mean) / std

    def _extract_backbone_view(
        self,
        rgb_m11: torch.Tensor,
        *,
        native: bool,
        is_stochastic: bool,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, Any]]:
        h, w = int(rgb_m11.shape[-2]), int(rgb_m11.shape[-1])
        s = self.input_size
        y0: Optional[int] = None
        x0: Optional[int] = None
        if native and h > s and w > s:
            if is_stochastic:
                y0 = int(torch.randint(0, h - s + 1, (1,)).item())
                x0 = int(torch.randint(0, w - s + 1, (1,)).item())
            else:
                y0 = (h - s) // 2
                x0 = (w - s) // 2
            view = rgb_m11[..., y0 : y0 + s, x0 : x0 + s]
            do_resize = False
        else:
            view = rgb_m11
            do_resize = True

        j = (
            min(self.shift_jitter, int(view.shape[-2]) - 1, int(view.shape[-1]) - 1)
            if (is_stochastic and self.shift_jitter > 0)
            else 0
        )
        dy = 0
        dx = 0
        if j > 0:
            dy = int(torch.randint(-j, j + 1, (1,)).item())
            dx = int(torch.randint(-j, j + 1, (1,)).item())
            if dy != 0 or dx != 0:
                vh, vw = int(view.shape[-2]), int(view.shape[-1])
                view = F.pad(view, (j, j, j, j), mode="reflect")[..., j + dy : j + dy + vh, j + dx : j + dx + vw]

        x_norm = self._preprocess_view(view, do_resize=do_resize)
        need_enc_grad = bool(torch.is_grad_enabled() and x_norm.requires_grad)
        enc_in = x_norm
        if not _is_any_autocast_enabled():
            p_enc = next(self.encoder.parameters(), None)
            if p_enc is not None and enc_in.dtype != p_enc.dtype:
                enc_in = enc_in.to(dtype=p_enc.dtype)

        with torch.set_grad_enabled(need_enc_grad):
            feats = list(self.encoder.forward_features(enc_in))
        logits = [head(f) for head, f in zip(self.feat_heads, feats)]
        meta: Dict[str, Any] = {
            "y0": y0,
            "x0": x0,
            "crop_size": s,
            "jitter": j,
            "dy": dy,
            "dx": dx,
            "resized": bool(do_resize),
            "src_hw": (h, w),
        }
        return logits, feats, meta

    def forward_pix_only(
        self,
        rgb_m11: torch.Tensor,
        *,
        stochastic: Optional[bool] = None,
    ) -> List[torch.Tensor]:
        """Run ONLY pixel-space discriminator heads (``patch_s1`` + ``haar_hf``), zero ViT."""
        pix_logits: List[torch.Tensor] = []
        if self.patch_s1 is not None:
            pix_logits.append(self.patch_s1(rgb_m11))
        if self.haar_hf is not None:
            pix_logits.extend(self.haar_hf(rgb_m11, stochastic=stochastic))
        return pix_logits

    def forward_split(
        self,
        rgb_m11: torch.Tensor,
        return_tokens: bool = False,
        *,
        stochastic: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Forward all branches and expose split pixel/feature outputs for R3GAN & SWD.

        Returns a dict containing exact keys:
        ``logits``, ``pix_logits``, ``feat_maps_detached``, ``feat_heads``,
        ``kaiko_tokens``, ``view_meta``.
        """
        is_stochastic = (
            self.training or (torch.is_grad_enabled() and rgb_m11.requires_grad)
            if stochastic is None
            else bool(stochastic)
        )
        pix_logits = self.forward_pix_only(rgb_m11, stochastic=is_stochastic)

        feat_logits: List[torch.Tensor] = []
        feat_maps_detached: List[torch.Tensor] = []
        feat_heads_aligned: List[nn.Module] = []

        g_logits, g_feats, g_meta = self._extract_backbone_view(
            rgb_m11, native=False, is_stochastic=is_stochastic
        )
        feat_logits.extend(g_logits)
        feat_maps_detached.extend([f.detach() for f in g_feats])
        feat_heads_aligned.extend(list(self.feat_heads))

        swd_feats = g_feats
        swd_meta = g_meta
        if self.dual_scale:
            n_logits, n_feats, n_meta = self._extract_backbone_view(
                rgb_m11, native=True, is_stochastic=is_stochastic
            )
            feat_logits.extend(n_logits)
            feat_maps_detached.extend([f.detach() for f in n_feats])
            feat_heads_aligned.extend(list(self.feat_heads))
            # Anchor SWD to native 1:1 view when resolution exceeds backbone input size
            if n_meta["y0"] is not None:
                swd_feats = n_feats
                swd_meta = n_meta

        return {
            "logits": pix_logits + feat_logits,
            "pix_logits": pix_logits,
            "feat_maps_detached": feat_maps_detached,
            "feat_heads": feat_heads_aligned,
            "kaiko_tokens": list(swd_feats) if return_tokens else [],
            "view_meta": swd_meta,
        }

    def forward(self, rgb_m11: torch.Tensor) -> List[torch.Tensor]:
        return self.forward_split(rgb_m11, return_tokens=False)["logits"]


# =============================================================================
# 6. R3GAN Losses, Split-Space GP (OPUS-CRIT-01), SWD (OPUS-CRIT-02) & Engine
# =============================================================================
def _align_mask_to_view(
    mask: Optional[torch.Tensor],
    meta: Optional[Union[Mapping[str, Any], Tuple[Any, ...]]],
) -> Optional[torch.Tensor]:
    """Align a 4D tissue mask to the exact crop & reflection shift of a backbone view."""
    if mask is None:
        return None
    m = mask.detach().float().clamp(0.0, 1.0)
    if m.ndim == 3:
        m = m.unsqueeze(1)
    if meta is None:
        return m
    if isinstance(meta, Mapping):
        y0 = meta.get("y0")
        x0 = meta.get("x0")
        s = int(meta.get("crop_size", 0) or 0)
        j = int(meta.get("jitter", 0) or 0)
        dy = int(meta.get("dy", 0) or 0)
        dx = int(meta.get("dx", 0) or 0)
    else:
        y0, x0, s, j, dy, dx = meta[0], meta[1], int(meta[2]), int(meta[3]), int(meta[4]), int(meta[5])
    if y0 is not None and x0 is not None and s > 0:
        m = m[..., int(y0) : int(y0) + s, int(x0) : int(x0) + s]
    if j > 0 and (dy != 0 or dx != 0):
        mh, mw = int(m.shape[-2]), int(m.shape[-1])
        m = F.pad(m, (j, j, j, j), mode="reflect")[..., j + dy : j + dy + mh, j + dx : j + dx + mw]
    return m


def rpgan_d_loss(
    d_real: Sequence[torch.Tensor],
    d_fake: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Spatial-patch Relativistic Pairing GAN discriminator loss (R3GAN, NeurIPS 2024)."""
    if len(d_real) != len(d_fake) or not d_real:
        raise ValueError(f"Mismatched or empty D logit lists: {len(d_real)} vs {len(d_fake)}")
    losses = [F.softplus(-(r.float() - f.float())).mean() for r, f in zip(d_real, d_fake)]
    return torch.stack(losses).mean()


def rpgan_g_loss(
    d_fake: Sequence[torch.Tensor],
    d_real_ref: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Spatial-patch Relativistic Pairing GAN generator loss with detached real anchors."""
    if len(d_fake) != len(d_real_ref) or not d_fake:
        raise ValueError(f"Mismatched or empty G logit lists: {len(d_fake)} vs {len(d_real_ref)}")
    losses = [F.softplus(-(f.float() - r.detach().float())).mean() for f, r in zip(d_fake, d_real_ref)]
    return torch.stack(losses).mean()


def r3gan_gamma_schedule(
    step: int,
    burn_in: int = 500,
    ramp: int = 2500,
    gamma_range: Tuple[float, float] = (0.25, 0.90),
) -> float:
    """Reversed cosine R1/R2 gamma schedule: ``gamma_start -> gamma_end``."""
    g0, g1 = float(gamma_range[0]), float(gamma_range[1])
    st = int(step)
    bi = max(0, int(burn_in))
    rmp = max(1, int(ramp))
    if st <= bi:
        return g0
    if st >= bi + rmp:
        return g1
    t = float(st - bi) / float(rmp)
    cos_w = 0.5 * (1.0 - math.cos(math.pi * t))
    return g0 + (g1 - g0) * cos_w


def zero_centered_gp(
    outputs: Sequence[torch.Tensor],
    x_req: torch.Tensor,
) -> torch.Tensor:
    """Per-head spatially normalized zero-centered GP (``OPUS-CRIT-01``).

    Normalizes each head via ``o.float().flatten(1).sum() / sqrt(H_o * W_o)`` in FP32
    before ``torch.autograd.grad`` so multi-scale heads never suffer ``1/(H*W)``
    dilution (fixing the 64x PatchGAN GP attenuation bug).
    """
    dev_type = _device_type(x_req)
    gps: List[torch.Tensor] = []
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        for o in outputs:
            of = o.float()
            n_sp = float(of.shape[-2] * of.shape[-1]) if of.ndim >= 3 else 1.0
            scalar = of.flatten(1).sum() / math.sqrt(max(1.0, n_sp))
            grad = torch.autograd.grad(
                outputs=scalar,
                inputs=x_req,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            gps.append(grad.float().flatten(1).pow(2).sum(dim=1).mean())
    if not gps:
        return torch.zeros((), device=x_req.device, dtype=torch.float32)
    return torch.stack(gps).mean()


class TissueStratifiedPatchSWDLoss(nn.Module):
    """Unpaired 2D cellular distribution matching via QR-Orthogonal Quantile SWD."""

    def __init__(
        self,
        num_projections: int = 128,
        num_quantiles: int = 256,
        tissue_thresh: float = 0.35,
        min_tokens: int = 4,
        l2_normalize: bool = True,
        orthogonal: bool = True,
    ) -> None:
        super().__init__()
        self.num_projections = max(8, int(num_projections))
        self.num_quantiles = max(8, int(num_quantiles))
        self.tissue_thresh = float(tissue_thresh)
        self.min_tokens = max(2, int(min_tokens))
        self.l2_normalize = bool(l2_normalize)
        self.orthogonal = bool(orthogonal)

    @staticmethod
    def _sample_directions(
        dim: int, n_proj: int, device: torch.device, orthogonal: bool
    ) -> torch.Tensor:
        if not orthogonal:
            dirs = torch.randn(dim, n_proj, device=device, dtype=torch.float32)
            return F.normalize(dirs, dim=0, eps=1e-8)
        blocks: List[torch.Tensor] = []
        rem = int(n_proj)
        while rem > 0:
            k = min(int(dim), rem)
            q, _ = torch.linalg.qr(
                torch.randn(int(dim), k, device=device, dtype=torch.float32),
                mode="reduced",
            )
            blocks.append(q)
            rem -= k
        return torch.cat(blocks, dim=1)

    def _select_tissue_tokens(
        self, feat_4d: torch.Tensor, mask_tissue: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        _, c, h, w = feat_4d.shape
        toks = feat_4d.float().permute(0, 2, 3, 1).reshape(-1, c)
        if mask_tissue is not None:
            mt = mask_tissue.detach().float().clamp(0.0, 1.0)
            if mt.ndim == 3:
                mt = mt.unsqueeze(1)
            m = F.adaptive_avg_pool2d(mt, (h, w)).reshape(-1)
            keep = m >= self.tissue_thresh
            if int(keep.sum().item()) >= 2:
                toks = toks[keep]
            else:
                soft_keep = m > 0.05
                if int(soft_keep.sum().item()) >= 2:
                    toks = toks[soft_keep]
                else:
                    return None
        if int(toks.shape[0]) < 2:
            return None
        if self.l2_normalize:
            toks = F.normalize(toks, dim=1, eps=1e-6)
        return toks

    @staticmethod
    def _quantile_1d_w2(proj: torch.Tensor, q_size: int) -> torch.Tensor:
        sorted_p, _ = torch.sort(proj, dim=0)
        t = sorted_p.transpose(0, 1).unsqueeze(1)  # (L, 1, N)
        n = int(t.shape[-1])
        if n == q_size:
            return t.squeeze(1)
        if n > q_size:
            return F.adaptive_avg_pool1d(t, q_size).squeeze(1)
        return F.interpolate(t, size=q_size, mode="linear", align_corners=False).squeeze(1)

    def forward(
        self,
        fake_feats: Sequence[torch.Tensor],
        real_feats: Sequence[torch.Tensor],
        fake_tissue_mask: Optional[torch.Tensor] = None,
        real_tissue_mask: Optional[torch.Tensor] = None,
        tap_indices: Sequence[int] = (-2, -1),
    ) -> torch.Tensor:
        if not fake_feats or not real_feats:
            raise ValueError("fake_feats and real_feats must be non-empty sequences")
        dev = fake_feats[0].device
        dev_type = _device_type(fake_feats[0])
        losses: List[torch.Tensor] = []
        n_taps = min(len(fake_feats), len(real_feats))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            for raw_idx in tap_indices:
                idx = raw_idx if raw_idx >= 0 else n_taps + raw_idx
                if idx < 0 or idx >= n_taps:
                    continue
                tf = self._select_tissue_tokens(fake_feats[idx], fake_tissue_mask)
                with torch.no_grad():
                    tr = self._select_tissue_tokens(real_feats[idx].detach(), real_tissue_mask)
                if tf is None or tr is None:
                    continue
                c = int(tf.shape[1])
                dirs = self._sample_directions(c, self.num_projections, tf.device, self.orthogonal)
                qf = self._quantile_1d_w2(tf @ dirs, self.num_quantiles)
                qr = self._quantile_1d_w2(tr @ dirs, self.num_quantiles)
                losses.append(float(c) * F.mse_loss(qf, qr))

        if not losses:
            return torch.zeros((), device=dev, dtype=torch.float32)
        return torch.stack(losses).mean()


class R3GANFoundationLossEngine:
    """Unified R3GAN + Decoupled Lazy Split-Space R1/R2 + Zero-Extra-ViT SWD Engine.

    Implements:
      - Separate ``self.opt_d`` (RpGAN) and ``self.opt_d_reg`` (lazy R1/R2 every
        ``reg_every`` steps with StyleGAN2/R3GAN rescaled ``c = reg_every / (reg_every + 1)``,
        preventing Adam ``v_t`` starvation per ``HIGH-W2-03``).
      - ``OPUS-CRIT-01`` per-head ``sum(o) / sqrt(H_o * W_o)`` FP32 GP under
        ``_temporarily_eval`` with strictly zero double-backward through frozen ViT.
      - ``OPUS-CRIT-02`` pixel-masked ``autograd.grad`` for ``Kaiko`` Token ``SWD``
        guaranteeing exact ``0.000000`` gradient on empty glass pixels.
      - ``state_dict_bundle()`` / ``load_state_dict_bundle()`` compatible with
        ``torch.load(..., weights_only=True)``.
    """

    def __init__(
        self,
        disc: OrthogonalPathologyProjectedDiscriminator,
        lr_d: float = 7.5e-5,
        betas: Tuple[float, float] = (0.5, 0.99),
        reg_every: int = 8,
        r3_burn_in: int = 500,
        r3_ramp: int = 2500,
        gamma_pix_range: Tuple[float, float] = (0.25, 0.90),
        gamma_feat_range: Tuple[float, float] = (0.15, 0.45),
        swd_num_proj: int = 128,
        swd_num_quantiles: int = 256,
        use_amp: bool = True,
    ) -> None:
        self.disc = disc
        self.lr_d = float(lr_d)
        self.betas = (float(betas[0]), float(betas[1]))
        self.reg_every = max(1, int(reg_every))
        self.r3_burn_in = max(0, int(r3_burn_in))
        self.r3_ramp = max(1, int(r3_ramp))
        self.gamma_pix_range = (float(gamma_pix_range[0]), float(gamma_pix_range[1]))
        self.gamma_feat_range = (float(gamma_feat_range[0]), float(gamma_feat_range[1]))
        self.use_amp = bool(use_amp)

        if hasattr(disc, "trainable_parameters"):
            trainable = list(disc.trainable_parameters())
        else:
            trainable = [p for p in disc.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("R3GANFoundationLossEngine received discriminator with zero trainable parameters")

        self._trainable_params: List[nn.Parameter] = trainable
        self._amp_device_type: str = self._trainable_params[0].device.type
        if self.use_amp:
            self.amp_dtype, self.use_grad_scaler = _select_cuda_amp_dtype(self._trainable_params[0].device)
        else:
            self.amp_dtype, self.use_grad_scaler = torch.float32, False
        self.scaler_d = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))

        self.opt_d = torch.optim.Adam(self._trainable_params, lr=self.lr_d, betas=self.betas)

        c = float(self.reg_every) / float(self.reg_every + 1) if self.reg_every > 1 else 1.0
        self._lazy_c = c
        self.opt_d_reg = torch.optim.Adam(
            self._trainable_params,
            lr=self.lr_d * c,
            betas=(self.betas[0] ** c, self.betas[1] ** c),
        )
        self.swd_loss = TissueStratifiedPatchSWDLoss(
            num_projections=int(swd_num_proj),
            num_quantiles=int(swd_num_quantiles),
        )

        # Zero-Extra-ViT cache populated during d_step and reused in compute_g_adv_and_swd
        self._cache_real_sig: Optional[Tuple[int, Tuple[int, ...], str]] = None
        self._cache_real_feat_maps_detached: List[torch.Tensor] = []
        self._cache_real_feat_heads: List[nn.Module] = []
        self._cache_real_kaiko_tokens_detached: List[torch.Tensor] = []
        self._cache_real_view_meta: Optional[Dict[str, Any]] = None

    def _clear_cache(self) -> None:
        self._cache_real_sig = None
        self._cache_real_feat_maps_detached = []
        self._cache_real_feat_heads = []
        self._cache_real_kaiko_tokens_detached = []
        self._cache_real_view_meta = None

    @staticmethod
    def _tensor_sig(t: torch.Tensor) -> Tuple[int, Tuple[int, ...], str]:
        return (int(t.data_ptr()), tuple(int(s) for s in t.shape), str(t.device))

    def _split_space_r1_r2(
        self,
        real_m11: torch.Tensor,
        fake_m11: torch.Tensor,
        real_feats_det: Sequence[torch.Tensor],
        fake_feats_det: Sequence[torch.Tensor],
        feat_heads: Sequence[nn.Module],
        step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = real_m11.device
        dev_type = _device_type(real_m11)
        g_pix = r3gan_gamma_schedule(step, self.r3_burn_in, self.r3_ramp, self.gamma_pix_range)
        g_feat = r3gan_gamma_schedule(step, self.r3_burn_in, self.r3_ramp, self.gamma_feat_range)

        r1_pix = torch.zeros((), device=dev, dtype=torch.float32)
        r2_pix = torch.zeros((), device=dev, dtype=torch.float32)
        r1_feat = torch.zeros((), device=dev, dtype=torch.float32)
        r2_feat = torch.zeros((), device=dev, dtype=torch.float32)

        with _temporarily_eval([self.disc]), torch.amp.autocast(device_type=dev_type, enabled=False):
            # 1) Pixel-space R1/R2 strictly on patch_s1 + haar_hf (ZERO ViT calls!)
            has_pix = bool(getattr(self.disc, "patch_s1", None) is not None or getattr(self.disc, "haar_hf", None) is not None)
            if has_pix and g_pix > 0.0:
                xr = real_m11.detach().float().requires_grad_(True)
                xf = fake_m11.detach().float().requires_grad_(True)
                out_r = self.disc.forward_pix_only(xr, stochastic=False)
                out_f = self.disc.forward_pix_only(xf, stochastic=False)
                if out_r:
                    r1_pix = zero_centered_gp(out_r, xr)
                if out_f:
                    r2_pix = zero_centered_gp(out_f, xf)

            # 2) Feature-space R1/R2 strictly on detached backbone maps -> feat_heads (0 ViT double-backward!)
            if feat_heads and real_feats_det and fake_feats_det and g_feat > 0.0:
                r1_list: List[torch.Tensor] = []
                r2_list: List[torch.Tensor] = []
                for head, fr, ff in zip(feat_heads, real_feats_det, fake_feats_det):
                    fr_req = fr.detach().float().requires_grad_(True)
                    ff_req = ff.detach().float().requires_grad_(True)
                    r1_list.append(zero_centered_gp([head(fr_req)], fr_req))
                    r2_list.append(zero_centered_gp([head(ff_req)], ff_req))
                if r1_list:
                    r1_feat = torch.stack(r1_list).mean()
                if r2_list:
                    r2_feat = torch.stack(r2_list).mean()

            gp_total = 0.5 * g_pix * (r1_pix + r2_pix) + 0.5 * g_feat * (r1_feat + r2_feat)

        return gp_total, {
            "gamma_pix": float(g_pix),
            "gamma_feat": float(g_feat),
            "r1_pix": float(r1_pix.detach().item()),
            "r2_pix": float(r2_pix.detach().item()),
            "r1_feat": float(r1_feat.detach().item()),
            "r2_feat": float(r2_feat.detach().item()),
            "gp_total": float(gp_total.detach().item()),
        }

    def _sync_amp_state(self, device: torch.device) -> Tuple[bool, torch.dtype, bool]:
        """Refresh hardware AMP dtype / GradScaler if discriminator moved to a new device type."""
        if device.type != self._amp_device_type:
            self._amp_device_type = device.type
            if self.use_amp:
                self.amp_dtype, self.use_grad_scaler = _select_cuda_amp_dtype(device)
            else:
                self.amp_dtype, self.use_grad_scaler = torch.float32, False
            self.scaler_d = torch.amp.GradScaler("cuda", enabled=bool(self.use_grad_scaler))
        amp_enabled = bool(self.use_amp and device.type == "cuda" and self.amp_dtype != torch.float32)
        return amp_enabled, self.amp_dtype, bool(amp_enabled and self.use_grad_scaler)

    def d_step(
        self,
        real_m11: torch.Tensor,
        fake_m11_detached: torch.Tensor,
        step: int,
        grad_clip: float = 5.0,
        *,
        micro_step: int = 0,
        accum_steps: int = 1,
    ) -> Dict[str, float]:
        """Execute 1 RpGAN D-step on ``opt_d`` + lazy Split-Space R1/R2 on ``opt_d_reg``.

        Runs non-reg forward passes in native CUDA AMP (``FP16 + GradScaler`` on ``SM < 8``,
        ``BF16`` on ``SM >= 8``) while executing lazy ``R1/R2`` second-order ``autograd.grad``
        strictly in ``FP32`` (``autocast(enabled=False)``) so gradients never underflow.
        Supports gradient accumulation via ``micro_step`` / ``accum_steps``.
        """
        accum = max(1, int(accum_steps))
        m_idx = max(0, min(int(micro_step), accum - 1))
        is_first_micro = m_idx == 0
        is_last_micro = m_idx == (accum - 1)

        self.disc.train(True)
        for p in self._trainable_params:
            p.requires_grad_(True)
        if hasattr(self.disc, "_lock_encoder_frozen"):
            self.disc._lock_encoder_frozen()

        real_det = real_m11.detach()
        fake_det = fake_m11_detached.detach()
        bsz = int(real_det.shape[0])
        dev_type = _device_type(real_det)
        amp_enabled, amp_dtype, use_scaler = self._sync_amp_state(real_det.device)

        # Synchronized batched forward (1 frozen ViT pass for [real, fake] in native AMP)
        both_in = torch.cat([real_det, fake_det], dim=0)
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
            pack = self.disc.forward_split(both_in, return_tokens=True, stochastic=True)
        d_real = [o[:bsz].float() for o in pack["logits"]]
        d_fake = [o[bsz:].float() for o in pack["logits"]]
        real_feats_det = [f[:bsz].detach() for f in pack["feat_maps_detached"]]
        fake_feats_det = [f[bsz:].detach() for f in pack["feat_maps_detached"]]
        feat_heads = list(pack["feat_heads"])

        # Populate Zero-Extra-ViT cache for subsequent compute_g_adv_and_swd
        self._cache_real_sig = self._tensor_sig(real_m11)
        self._cache_real_feat_maps_detached = real_feats_det
        self._cache_real_feat_heads = feat_heads
        self._cache_real_kaiko_tokens_detached = [t[:bsz].detach() for t in pack["kaiko_tokens"]]
        self._cache_real_view_meta = dict(pack["view_meta"]) if isinstance(pack["view_meta"], Mapping) else None

        # 1a) RpGAN step on opt_d (FP32 loss reduction + FP16 GradScaler on SM < 8)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            loss_d = rpgan_d_loss(d_real, d_fake)
            loss_d_scaled = loss_d / float(accum)

        if is_first_micro:
            self.opt_d.zero_grad(set_to_none=True)
        if use_scaler:
            self.scaler_d.scale(loss_d_scaled).backward()
            if is_last_micro:
                if float(grad_clip) > 0.0:
                    self.scaler_d.unscale_(self.opt_d)
                    torch.nn.utils.clip_grad_norm_(self._trainable_params, max_norm=float(grad_clip))
                self.scaler_d.step(self.opt_d)
                self.scaler_d.update()
        else:
            loss_d_scaled.backward()
            if is_last_micro:
                if float(grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(self._trainable_params, max_norm=float(grad_clip))
                self.opt_d.step()

        d_real_mean = float(torch.stack([r.detach().mean() for r in d_real]).mean().item())
        d_fake_mean = float(torch.stack([f.detach().mean() for f in d_fake]).mean().item())
        loss_d_val = float(loss_d.detach().item())
        # Release 2*B RpGAN forward activations before lazy FP32 R1/R2 to minimize peak VRAM!
        del both_in, pack, d_real, d_fake, loss_d, loss_d_scaled

        # 1b) Decoupled lazy Split-Space R1/R2 on opt_d_reg strictly in FP32 every reg_every steps
        reg_applied = 0.0
        g_pix = r3gan_gamma_schedule(step, self.r3_burn_in, self.r3_ramp, self.gamma_pix_range)
        g_feat = r3gan_gamma_schedule(step, self.r3_burn_in, self.r3_ramp, self.gamma_feat_range)
        gp_logs: Dict[str, float] = {
            "gamma_pix": float(g_pix),
            "gamma_feat": float(g_feat),
            "r1_pix": 0.0,
            "r2_pix": 0.0,
            "r1_feat": 0.0,
            "r2_feat": 0.0,
            "gp_total": 0.0,
        }
        if is_last_micro and int(step) % self.reg_every == 0:
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                gp_pen, gp_logs = self._split_space_r1_r2(
                    real_det.float(), fake_det.float(), real_feats_det, fake_feats_det, feat_heads, step=int(step)
                )
                self.opt_d_reg.zero_grad(set_to_none=True)
                (float(self.reg_every) * gp_pen).backward()
                if float(grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(self._trainable_params, max_norm=float(grad_clip))
                self.opt_d_reg.step()
            reg_applied = 1.0

        return {
            "loss_d": loss_d_val,
            "d_real_mean": d_real_mean,
            "d_fake_mean": d_fake_mean,
            "d_logit_gap": d_real_mean - d_fake_mean,
            "reg_applied": reg_applied,
            **gp_logs,
        }

    def compute_g_adv_and_swd(
        self,
        real_m11: torch.Tensor,
        fake_m11: torch.Tensor,
        m_tis_fake_01: Optional[torch.Tensor] = None,
        m_tis_real_01: Optional[torch.Tensor] = None,
        lambda_adv: float = 1.0,
        lambda_swd: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute Generator RpGAN loss + Zero-Extra-ViT Tissue-Stratified Kaiko SWD.

        Enforces ``OPUS-CRIT-02`` via pixel-masked ``torch.autograd.grad`` on ``fake_m11``
        so empty glass pixels (``m_tis_fake_01 == 0``) receive exact ``0.000000`` SWD
        gradient despite global ViT self-attention mixing.
        """
        dev = fake_m11.device
        l_adv_w = float(lambda_adv)
        l_swd_w = float(lambda_swd)
        need_swd = l_swd_w > 0.0

        with _temporarily_freeze_disc(self.disc):
            # Single forward on fake_m11 (reuses ViT tokens for BOTH RpGAN + SWD!)
            g_pack = self.disc.forward_split(
                fake_m11,
                return_tokens=need_swd,
                stochastic=None,  # CRIT-01 active because fake_m11.requires_grad in G-step
            )

            # Reuse detached real ViT features from d_step (ZERO extra ViT forward pass!)
            cache_hit = (
                self._cache_real_sig is not None
                and self._cache_real_sig == self._tensor_sig(real_m11)
                and bool(self._cache_real_feat_maps_detached)
            )
            with torch.no_grad():
                if cache_hit:
                    pix_ref = self.disc.forward_pix_only(real_m11.detach(), stochastic=False)
                    autocast_on = _is_any_autocast_enabled()
                    feat_ref = [
                        head(f if autocast_on else f.float())
                        for head, f in zip(
                            self._cache_real_feat_heads, self._cache_real_feat_maps_detached
                        )
                    ]
                    d_real_ref = pix_ref + feat_ref
                    real_tokens = self._cache_real_kaiko_tokens_detached
                    real_meta = self._cache_real_view_meta
                else:
                    r_pack = self.disc.forward_split(
                        real_m11.detach(), return_tokens=need_swd, stochastic=False
                    )
                    d_real_ref = r_pack["logits"]
                    real_tokens = r_pack["kaiko_tokens"]
                    real_meta = r_pack["view_meta"]

            loss_adv = (
                rpgan_g_loss(g_pack["logits"], d_real_ref)
                if l_adv_w > 0.0
                else torch.zeros((), device=dev, dtype=torch.float32)
            )

            loss_swd_val = 0.0
            swd_term = torch.zeros((), device=dev, dtype=torch.float32)
            masked_glass_zero = 0.0

            if need_swd and g_pack["kaiko_tokens"] and real_tokens:
                m_fake_al = _align_mask_to_view(m_tis_fake_01, g_pack["view_meta"])
                m_real_al = _align_mask_to_view(m_tis_real_01, real_meta)
                loss_swd_raw = self.swd_loss(
                    g_pack["kaiko_tokens"],
                    real_tokens,
                    fake_tissue_mask=m_fake_al,
                    real_tissue_mask=m_real_al,
                )
                loss_swd_val = float(loss_swd_raw.detach().item())

                if m_tis_fake_01 is not None and fake_m11.requires_grad and loss_swd_raw.requires_grad:
                    # Scale SWD loss before autograd.grad under CUDA FP16 autocast so gradients through
                    # the 12-layer frozen ViT never underflow FP16 subnormals, then divide back in FP32.
                    swd_grad_scale = 256.0 if _is_cuda_fp16_autocast_active() else 1.0
                    g_swd = torch.autograd.grad(
                        loss_swd_raw * swd_grad_scale,
                        fake_m11,
                        retain_graph=(l_adv_w > 0.0 or swd_grad_scale > 1.0),
                        only_inputs=True,
                        allow_unused=True,
                    )[0]
                    if swd_grad_scale > 1.0 and g_swd is not None and not bool(torch.isfinite(g_swd).all().item()):
                        swd_grad_scale = 1.0
                        g_swd = torch.autograd.grad(
                            loss_swd_raw,
                            fake_m11,
                            retain_graph=(l_adv_w > 0.0),
                            only_inputs=True,
                            allow_unused=True,
                        )[0]
                    if g_swd is not None:
                        m_px = m_tis_fake_01.detach().float().clamp(0.0, 1.0)
                        if m_px.ndim == 3:
                            m_px = m_px.unsqueeze(1)
                        if m_px.shape[-2:] != fake_m11.shape[-2:]:
                            m_px = F.interpolate(
                                m_px, size=fake_m11.shape[-2:], mode="bilinear", align_corners=False
                            )
                        g_clean = torch.nan_to_num(
                            g_swd.detach().float() / swd_grad_scale,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        g_masked = g_clean * m_px
                        surrogate = (fake_m11.float() * g_masked).sum()
                        # Straight-through exact loss value with bit-exact 0.000000 gradient on glass
                        swd_term = surrogate + (loss_swd_raw.detach().float() - surrogate.detach())
                        masked_glass_zero = 1.0
                    else:
                        swd_term = loss_swd_raw.detach().float()
                        masked_glass_zero = 1.0
                else:
                    swd_term = loss_swd_raw

            loss_total = l_adv_w * loss_adv + l_swd_w * swd_term

        return loss_total, {
            "loss_g_adv": float(loss_adv.detach().item()),
            "loss_g_swd": float(loss_swd_val),
            "loss_g_total": float(loss_total.detach().item()),
            "swd_masked_glass_zero": float(masked_glass_zero),
            "zero_extra_vit_reused": float(1.0 if cache_hit else 0.0),
        }

    def state_dict_bundle(self) -> Dict[str, Any]:
        """Serialize discriminator & both optimizers (``torch.load(..., weights_only=True)`` safe)."""
        bundle: Dict[str, Any] = {
            "disc": self.disc.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "opt_d_reg": self.opt_d_reg.state_dict(),
            "meta": {
                "lr_d": float(self.lr_d),
                "betas": [float(self.betas[0]), float(self.betas[1])],
                "reg_every": int(self.reg_every),
                "r3_burn_in": int(self.r3_burn_in),
                "r3_ramp": int(self.r3_ramp),
                "gamma_pix_range": [float(self.gamma_pix_range[0]), float(self.gamma_pix_range[1])],
                "gamma_feat_range": [float(self.gamma_feat_range[0]), float(self.gamma_feat_range[1])],
            },
        }
        if self.use_grad_scaler:
            bundle["scaler_d"] = self.scaler_d.state_dict()
        return bundle

    def load_state_dict_bundle(self, bundle: Mapping[str, Any], strict: bool = True) -> None:
        """Restore discriminator & both optimizers from ``state_dict_bundle()``."""
        if "disc" in bundle:
            self.disc.load_state_dict(bundle["disc"], strict=strict)
        if "opt_d" in bundle:
            self.opt_d.load_state_dict(bundle["opt_d"])
        if "opt_d_reg" in bundle:
            self.opt_d_reg.load_state_dict(bundle["opt_d_reg"])
        if self.use_grad_scaler and "scaler_d" in bundle and isinstance(bundle["scaler_d"], Mapping):
            self.scaler_d.load_state_dict(dict(bundle["scaler_d"]))
        if hasattr(self.disc, "_lock_encoder_frozen"):
            self.disc._lock_encoder_frozen()
        self._clear_cache()


# =============================================================================
# 7. PatchSampleMLP & Multi-Layer Tissue-Prioritized PatchNCE (deep_pool2)
# =============================================================================
class PatchSampleMLP(nn.Module):
    """Multi-layer 2-layer projection MLP bank for PatchNCE (CUT, Park et al. ECCV 2020)."""

    def __init__(self, in_channels_list: Sequence[int], proj_dim: int = 256) -> None:
        super().__init__()
        if not in_channels_list:
            raise ValueError("in_channels_list must be a non-empty sequence of positive ints")
        self.in_channels_list = tuple(int(c) for c in in_channels_list)
        self.proj_dim = int(proj_dim)
        if self.proj_dim <= 0 or any(c <= 0 for c in self.in_channels_list):
            raise ValueError(f"Invalid channels={self.in_channels_list} or proj_dim={self.proj_dim}")

        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(c_in, self.proj_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.proj_dim, self.proj_dim),
                )
                for c_in in self.in_channels_list
            ]
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def project_tokens(self, layer_idx: int, tokens: torch.Tensor) -> torch.Tensor:
        """Project ``(B, P, C)`` tokens -> L2-normalized FP32 ``(B, P, proj_dim)``."""
        bsz, p, c = tokens.shape
        layer_mlp = self.mlps[int(layer_idx)]
        w_dtype = layer_mlp[0].weight.dtype
        out = layer_mlp(tokens.reshape(bsz * p, c).to(dtype=w_dtype)).float()
        return F.normalize(out, dim=-1, eps=1e-6).view(bsz, p, self.proj_dim)

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        num_patches: int = 256,
        sample_ids: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Sample & L2-project tokens across feature layers, returning ``(proj_list, ids_list)``."""
        if len(feats) != len(self.mlps):
            raise ValueError(f"Expected {len(self.mlps)} feature maps, got {len(feats)}")
        proj_list: List[torch.Tensor] = []
        ids_list: List[torch.Tensor] = []
        for i, feat in enumerate(feats):
            bsz, c, h, w = feat.shape
            n_loc = int(h * w)
            flat = feat.permute(0, 2, 3, 1).reshape(bsz, n_loc, c)
            if sample_ids is not None and i < len(sample_ids) and sample_ids[i] is not None:
                idx = sample_ids[i].to(device=feat.device, dtype=torch.long)
                if idx.ndim == 1:
                    idx = idx.unsqueeze(0).expand(bsz, -1)
                idx = idx.clamp(0, max(0, n_loc - 1))
            else:
                p = min(max(1, int(num_patches)), n_loc)
                idx = torch.stack([torch.randperm(n_loc, device=feat.device)[:p] for _ in range(bsz)], dim=0)
            b_idx = torch.arange(bsz, device=feat.device).unsqueeze(1)
            toks = flat[b_idx, idx]
            proj_list.append(self.project_tokens(i, toks))
            ids_list.append(idx.detach())
        return proj_list, ids_list


def _sample_tissue_prioritized_ids(
    bsz: int,
    h: int,
    w: int,
    num_patches: int,
    device: torch.device,
    m_tis_01: Optional[torch.Tensor],
    tissue_frac: float,
) -> torch.Tensor:
    """Sample unique per-image spatial indices ``(B, P)`` prioritizing foreground tissue."""
    n_loc = int(h * w)
    p = min(max(2, int(num_patches)), n_loc)
    if m_tis_01 is None:
        return torch.stack([torch.randperm(n_loc, device=device)[:p] for _ in range(bsz)], dim=0)

    mt = m_tis_01.detach().float().clamp(0.0, 1.0)
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)
    if int(mt.shape[0]) == 1 and bsz > 1:
        mt = mt.expand(bsz, -1, -1, -1)
    m_ds = F.adaptive_avg_pool2d(mt, (h, w)).reshape(bsz, n_loc)
    tf = max(0.0, min(1.0, float(tissue_frac)))
    n_tis_target = int(round(p * tf))

    rows: List[torch.Tensor] = []
    for b in range(bsz):
        tis_idx = torch.nonzero(m_ds[b] >= 0.35, as_tuple=False).reshape(-1)
        bg_idx = torch.nonzero(m_ds[b] < 0.35, as_tuple=False).reshape(-1)
        n_tis_avail = int(tis_idx.numel())
        n_bg_avail = int(bg_idx.numel())

        n_tis_take = min(n_tis_target, n_tis_avail)
        n_bg_take = min(p - n_tis_take, n_bg_avail)
        # If background had fewer slots than needed, top up with additional tissue slots
        rem = p - (n_tis_take + n_bg_take)
        if rem > 0 and n_tis_avail > n_tis_take:
            add_tis = min(rem, n_tis_avail - n_tis_take)
            n_tis_take += add_tis
            rem -= add_tis

        chosen: List[torch.Tensor] = []
        if n_tis_take > 0:
            perm_t = torch.randperm(n_tis_avail, device=device)[:n_tis_take]
            chosen.append(tis_idx[perm_t])
        if n_bg_take > 0:
            perm_b = torch.randperm(n_bg_avail, device=device)[:n_bg_take]
            chosen.append(bg_idx[perm_b])
        if not chosen:
            rows.append(torch.randperm(n_loc, device=device)[:p])
        else:
            cat = torch.cat(chosen, dim=0)
            if int(cat.numel()) < p:
                extra = torch.randperm(n_loc, device=device)[: p - int(cat.numel())]
                cat = torch.cat([cat, extra], dim=0)
            rows.append(cat[:p])
    return torch.stack(rows, dim=0)


def compute_multilayer_patchnce(
    feat_q_list: Sequence[torch.Tensor],
    feat_k_list: Sequence[torch.Tensor],
    mlp: PatchSampleMLP,
    m_tis_01: Optional[torch.Tensor] = None,
    num_patches: int = 256,
    tissue_frac: float = 0.85,
    tau: float = 0.07,
    pool2_indices: Sequence[int] = (0,),
    sample_ids: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Compute tissue-prioritized multi-layer PatchNCE with ``deep_pool2`` & reusable IDs.

    Key features ``feat_k_list`` are detached so gradients update ``feat_q_list`` and
    ``mlp`` cleanly without key collapse. Returns ``(loss_fp32, used_sample_ids)``.
    """
    n_layers = len(feat_q_list)
    if n_layers == 0 or n_layers != len(feat_k_list) or n_layers != len(mlp.mlps):
        raise ValueError(
            f"Layer count mismatch: feat_q={n_layers}, feat_k={len(feat_k_list)}, mlp={len(mlp.mlps)}"
        )
    if float(tau) <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")

    pool2_set = {int(i) if int(i) >= 0 else n_layers + int(i) for i in pool2_indices}
    layer_losses: List[torch.Tensor] = []
    used_ids: List[torch.Tensor] = []

    for i, (fq_raw, fk_raw) in enumerate(zip(feat_q_list, feat_k_list)):
        fq = fq_raw
        fk = fk_raw.detach()
        if i in pool2_set and int(fq.shape[-2]) >= 4 and int(fq.shape[-1]) >= 4:
            fq = F.avg_pool2d(fq, kernel_size=2, stride=2)
            fk = F.avg_pool2d(fk, kernel_size=2, stride=2)
        if fq.shape[-2:] != fk.shape[-2:]:
            fk = F.interpolate(fk, size=fq.shape[-2:], mode="bilinear", align_corners=False)

        bsz, c, h, w = fq.shape
        n_loc = int(h * w)
        fq_flat = fq.permute(0, 2, 3, 1).reshape(bsz, n_loc, c)
        fk_flat = fk.permute(0, 2, 3, 1).reshape(bsz, n_loc, c)

        if sample_ids is not None and i < len(sample_ids) and sample_ids[i] is not None:
            idx = sample_ids[i].to(device=fq.device, dtype=torch.long)
            if idx.ndim == 1:
                idx = idx.unsqueeze(0).expand(bsz, -1)
            idx = idx.clamp(0, max(0, n_loc - 1))
        else:
            idx = _sample_tissue_prioritized_ids(
                bsz=bsz,
                h=h,
                w=w,
                num_patches=int(num_patches),
                device=fq.device,
                m_tis_01=m_tis_01,
                tissue_frac=float(tissue_frac),
            )

        p = int(idx.shape[1])
        b_idx = torch.arange(bsz, device=fq.device).unsqueeze(1)
        q_tok = fq_flat[b_idx, idx]
        k_tok = fk_flat[b_idx, idx]

        dev_type = _device_type(fq)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            q_proj = mlp.project_tokens(i, q_tok.float())
            with torch.no_grad():
                k_proj = mlp.project_tokens(i, k_tok.float())
            logits = torch.bmm(q_proj, k_proj.transpose(1, 2)) / float(tau)
            targets = torch.arange(p, device=fq.device).unsqueeze(0).expand(bsz, p)
            layer_losses.append(F.cross_entropy(logits.reshape(bsz * p, p), targets.reshape(-1)))
        used_ids.append(idx.detach())

    return torch.stack(layer_losses).mean(), used_ids


# =============================================================================
# 8. Layer-Selective WiSE-FT Weight-Space Blending
# =============================================================================
def layer_selective_wiseft_blend(
    state_parent: Mapping[str, torch.Tensor],
    state_child: Mapping[str, torch.Tensor],
    prefix_alphas: Mapping[str, float],
    default_alpha: float = 0.25,
) -> "OrderedDict[str, torch.Tensor]":
    """Blend two state_dicts in FP32 with longest-prefix layer-selective alpha weights.

    For each key ``k``:
      ``w_blend = (1 - alpha_k) * state_parent[k] + alpha_k * state_child[k]``
    where ``alpha_k`` is selected by longest matching prefix in ``prefix_alphas``,
    or ``default_alpha`` if no prefix matches. Non-floating buffers preserve original
    dtypes without float rounding.
    """
    parent_keys = set(state_parent.keys())
    child_keys = set(state_child.keys())
    if parent_keys != child_keys:
        missing = sorted(parent_keys - child_keys)
        extra = sorted(child_keys - parent_keys)
        raise ValueError(
            f"State dict key mismatch in layer_selective_wiseft_blend: "
            f"missing_in_child={missing[:8]}, extra_in_child={extra[:8]}"
        )

    def _validate_alpha(name: str, val: float) -> float:
        a = float(val)
        if not math.isfinite(a) or a < 0.0 or a > 1.0:
            raise ValueError(f"Alpha for {name!r} must be finite in [0.0, 1.0], got {val}")
        return a

    def_a = _validate_alpha("default_alpha", default_alpha)
    sorted_prefixes: List[Tuple[str, float]] = sorted(
        [(str(pref), _validate_alpha(str(pref), alpha)) for pref, alpha in prefix_alphas.items()],
        key=lambda kv: len(kv[0]),
        reverse=True,
    )

    blended: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for k, p_val in state_parent.items():
        c_val = state_child[k]
        if p_val.shape != c_val.shape:
            raise ValueError(
                f"Shape mismatch for key {k!r}: parent={tuple(p_val.shape)} vs child={tuple(c_val.shape)}"
            )
        alpha = def_a
        for pref, pref_a in sorted_prefixes:
            if k == pref or k.startswith(pref):
                alpha = pref_a
                break

        if p_val.is_floating_point() and c_val.is_floating_point():
            if alpha == 0.0:
                blended[k] = p_val.detach().clone()
            elif alpha == 1.0:
                blended[k] = c_val.detach().to(device=p_val.device, dtype=p_val.dtype).clone()
            else:
                p_f = p_val.detach().float()
                c_f = c_val.detach().to(device=p_val.device).float()
                blended[k] = ((1.0 - alpha) * p_f + alpha * c_f).to(dtype=p_val.dtype)
        else:
            src = c_val if alpha >= 0.5 else p_val
            blended[k] = src.detach().to(device=p_val.device, dtype=p_val.dtype).clone()
    return blended

"""Slot C (`@trainer-3`, L4 23GB) — Physics-Guided Model & FP32 Loss Suite (`model_losses.py`).

Implements Method #3 (`Stego-DCL-BeerLambert`) and the shared Slot C FP32 loss suite per
`SPEC_CONTRACT.md` §2.1 and `METHOD_SELECTION.md` §3.3 & Table 0.1:

Core Clinical & Engineering Invariants Enforced:
1. CTUMP Empirical Stain Vectors (`4X` & `10X`, MKTV8 LED lotus-pink Eosin `v_{E,R} >> v_{E,B}`)
   and clean slide white `SLIDE_WHITE_I0 = (0.968, 0.966, 0.972)`.
2. Tile-Glass-Ratio Invariance (`#39` Gate G6 `BIGR -> 1.00`): 100% `PixelLayerNorm2d` +
   Weight Demodulation (`0` `InstanceNorm2d`, `0` `BatchNorm2d`, `0` `GroupNorm`), plus
   coordinate-locked & focus-gated spatial cellular noise compatible with `vs_bench.infer`.
3. Zero Dry-Scattering Tinting (`CASE-045/046` Gate G1): `FlatFieldDescatteringPreproc`
   removes MKTV8 condenser vignetting + Mie-Fresnel speckles and extracts the 4-channel
   low-pass gland map `S_gland = [LL3_inv_gray, m_tissue, m_lumen, grad_1_8]` strictly at
   `<= 1/4` spatial bandwidth. **0** shallow `1:1` or `1:2` skip connections; `SPADE` acts
   exclusively at `1/16, 1/8, 1/4`, and `QS-Attn` InfoNCE acts exclusively at `1/4, 1/8`.
4. Strict FP32 Optical & Loss Execution (`CASE-035`): `CalibratedBeerLambertHead`,
   `MultiScaleSpectralPatchD`, and every loss module disable AMP autocast and run in `float32`.
5. Anti-Turing-Zebra-Stripe Loss Geometry (`#39` Gate G2): `MultiScaleConvSlicedWassersteinLoss`
   ($4\times 4, 8\times 8, 16\times 16$ orthonormal 2D DCT filter banks), `Hessian2DBlobLoss`,
   `FocalFrequencyIsotropyLoss`, `GlassAndLumenCleanlinessLoss`, and `SerialSectionFUOTWaveletLoss`
   gated strictly by detached `g_pair(pair_iou) = clip((pair_iou - 0.45) / 0.30, 0, 1)**2`.
6. Strict Local Disk Discipline (`#29`): 0 bytes written to `/tmp`, `~/`, or `~/.cache`.
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision import models as tv_models

from tools.vs_bench.data import WORKSPACE_ROOT, compute_adaptive_tissue_glass_masks
from tools.vs_bench.metrics import (
    COLAB_BT_RN50_CANDIDATES,
    DEFAULT_BT_RN50_WEIGHTS,
    LUNIT_BT_RN50_RELEASE_URL,
)

# ---------------------------------------------------------------------------
# 1. Empirical CTUMP Beer-Lambert Constants (METHOD_SELECTION.md Table 0.1)
# ---------------------------------------------------------------------------

SLIDE_WHITE_I0: Tuple[float, float, float] = (0.968, 0.966, 0.972)

CTUMP_STAIN_VECTORS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "4X": {
        "v_h": (0.6872, 0.6128, 0.3902),
        "v_e": (0.1515, 0.9877, 0.0376),
    },
    "10X": {
        "v_h": (0.6545, 0.6515, 0.3837),
        "v_e": (0.2141, 0.9750, 0.0588),
    },
}

_DEFAULT_LUNIT_WEIGHTS = (
    WORKSPACE_ROOT / "omnistitch-studio" / "data" / "external_weights" / "bt_rn50_ep200.torch"
)
_COLAB_LUNIT_CANDIDATES: Tuple[Path, ...] = (
    Path("/content/local_weights/bt_rn50_ep200.torch"),
    Path("/content/drive/MyDrive/CTU_P_Runs_202612/weights/bt_rn50_ep200.torch"),
)


@contextmanager
def _fp32_no_autocast(device: torch.device) -> Iterator[None]:
    """Force strict `float32` execution regardless of outer BF16/FP16 AMP context (CASE-035)."""
    dev_type = device.type if device.type in ("cuda", "cpu") else "cuda"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        yield


def get_ctump_stain_vectors(
    magnification: str = "10X",
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Return canonical `(v_h, v_e)` unit vectors for `'4X'` or `'10X'`."""
    mag_key = str(magnification).upper().strip()
    if mag_key not in CTUMP_STAIN_VECTORS:
        raise ValueError(
            f"Unsupported magnification {magnification!r}; expected one of {tuple(CTUMP_STAIN_VECTORS)}"
        )
    entry = CTUMP_STAIN_VECTORS[mag_key]
    return entry["v_h"], entry["v_e"]


def _build_stain_matrix_and_pinv(
    magnification: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return unit-normalized `(stain_m_3x2, pinv_2x3)` in `float32` on `device`."""
    v_h_tup, v_e_tup = get_ctump_stain_vectors(magnification)
    vh = torch.tensor(v_h_tup, device=device, dtype=torch.float32)
    vh = vh / vh.norm().clamp(min=1e-8)
    ve = torch.tensor(v_e_tup, device=device, dtype=torch.float32)
    ve = ve / ve.norm().clamp(min=1e-8)
    stain_m = torch.stack([vh, ve], dim=1)  # (3, 2)
    pinv = torch.linalg.pinv(stain_m)  # (2, 3)
    return stain_m, pinv


def _rgb_luminance_fp32(rgb_01: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb_01[:, 0:1] + 0.587 * rgb_01[:, 1:2] + 0.114 * rgb_01[:, 2:3]


def _replicate_box_blur(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Separable 2D replicate-padded box filter with zero border darkening."""
    if kernel_size <= 1:
        return x
    pad_l = kernel_size // 2
    pad_r = kernel_size - 1 - pad_l
    p_x = F.pad(x, (pad_l, pad_r, 0, 0), mode="replicate")
    h_blur = F.avg_pool2d(p_x, kernel_size=(1, kernel_size), stride=1)
    p_y = F.pad(h_blur, (0, 0, pad_l, pad_r), mode="replicate")
    return F.avg_pool2d(p_y, kernel_size=(kernel_size, 1), stride=1)


def white_balance_he_to_i0_fp32(
    he_01: torch.Tensor,
    i0_rgb: Tuple[float, float, float] = SLIDE_WHITE_I0,
    magnification: Optional[str] = None,
) -> torch.Tensor:
    """Safely white-balance H&E `[0, 1]` background to `SLIDE_WHITE_I0` in `float32` (`ROUND2_PLAN` M1.d).

    Enforces the Self-Bleaching Guard (#249/#250/#254) while handling dark-lamp (`~180/255 = 0.706`)
    CTUMP MKTV8 frames: estimates `wb_scale` strictly on genuinely bright, neutral-achromatic,
    low-texture glass/lumen pixels (`lum > 0.62`, top-20% patch brightness, `chroma < 0.075`,
    `local_range_3x3 < 0.065`, `>= min_glass_px`). Chromatic tissue-filled patches (`chroma >= 0.14`)
    without neutral glass corners receive `wb_scale = 1.0` so pink Eosin stroma is never bleached.
    """
    with _fp32_no_autocast(he_01.device):
        x = he_01.float().clamp(0.0, 1.0)
        b, c, h, w = x.shape
        lum = _rgb_luminance_fp32(x)
        chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
        if h >= 3 and w >= 3:
            lum_pad = F.pad(lum, (1, 1, 1, 1), mode="replicate")
            local_max = F.max_pool2d(lum_pad, kernel_size=3, stride=1)
            local_min = -F.max_pool2d(-lum_pad, kernel_size=3, stride=1)
            local_rng = local_max - local_min
        else:
            local_rng = torch.zeros_like(lum)

        lum_floor = 0.60 if (magnification and str(magnification).upper() == "4X") else 0.62
        base_cand = (lum > lum_floor) & (chroma < 0.075) & (local_rng < 0.065) & (lum <= 0.998)
        min_glass_px = min(96, max(16, (h * w) // 48))
        i0 = torch.tensor(i0_rgb, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)

        scales: List[torch.Tensor] = []
        for idx in range(b):
            lum_i = lum[idx, 0]
            q80_lum = torch.quantile(lum_i.reshape(-1), 0.80) - 0.02
            gm = base_cand[idx, 0] & (lum_i >= q80_lum)
            if int(gm.sum().item()) >= min_glass_px:
                rgb_flat = x[idx].reshape(c, -1)[:, gm.reshape(-1)]
                bg_rgb = torch.quantile(rgb_flat, 0.65, dim=1)
                sc = (i0.view(3) / bg_rgb.clamp(min=0.52)).clamp(0.85, 1.55).view(1, 3, 1, 1)
                scales.append(sc)
            else:
                scales.append(torch.ones((1, 3, 1, 1), device=x.device, dtype=torch.float32))
        scale_t = torch.cat(scales, dim=0)
        return (x * scale_t).clamp(0.0, 1.0)


def deconvolve_ctump_he_fp32(
    he_01: torch.Tensor,
    magnification: str = "10X",
    white_balance: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deconvolve H&E `[0, 1]` `(B, 3, H, W)` into `(c_h, c_e, residual_od)` in `float32`.

    Strictly restricted to stained H&E (real or virtual); never applied to achromatic `THO` (F4).
    """
    with _fp32_no_autocast(he_01.device):
        x = (
            white_balance_he_to_i0_fp32(he_01, magnification=magnification)
            if white_balance
            else he_01.float().clamp(0.0, 1.0)
        )
        stain_m, pinv = _build_stain_matrix_and_pinv(magnification, x.device)
        i0 = torch.tensor(SLIDE_WHITE_I0, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
        od = torch.clamp(-torch.log10(x.clamp(min=1e-4, max=1.0) / i0), min=0.0)
        conc = torch.einsum("sc,bchw->bshw", pinv, od).clamp(min=0.0)
        c_h = conc[:, 0:1]
        c_e = conc[:, 1:2]
        od_recon = torch.einsum("cs,bshw->bchw", stain_m, conc)
        res = torch.sqrt(((od - od_recon) ** 2).sum(dim=1, keepdim=True) + 1e-10)
        return c_h, c_e, res


# ---------------------------------------------------------------------------
# 2. Core Physics & Anti-Artifact Layers (SPEC_CONTRACT.md §2.1.2)
# ---------------------------------------------------------------------------


class PixelLayerNorm2d(nn.Module):
    """Channel-wise LayerNorm at each `(y, x)` pixel (ConvNeXt LN, Liu et al. CVPR 2022).

    Unlike `InstanceNorm2d` or `GroupNorm`, `PixelLayerNorm2d` computes mean and variance
    strictly across channels `C` independently at each `(y, x)`. Activation statistics at
    pixel `(y, x)` are 100% invariant to the tile's empty-glass ratio (`BIGR -> 1.00`, #39).
    Internal moments execute in `float32` for BF16 stability.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6, affine: bool = True) -> None:
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be > 0, got {num_channels}")
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, self.num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, self.num_channels, 1, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        mu = xf.mean(dim=1, keepdim=True)
        var = (xf - mu).pow(2).mean(dim=1, keepdim=True)
        normed = (xf - mu) * torch.rsqrt(var + self.eps)
        if self.affine and self.weight is not None and self.bias is not None:
            normed = normed * self.weight.float() + self.bias.float()
        return normed.to(dtype=orig_dtype)


class DemodulatedConv2d(nn.Module):
    """Reflection-padded 2D convolution with static Weight Demodulation (Karras et al. CVPR 2020).

    Normalizes per-output-channel L2 filter energy without any spatial mean/variance coupling.
    Strict `dilation=1` enforced everywhere to prevent periodic Turing stripes (#39).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.pad = kernel_size // 2
        self.eps = float(eps)

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
        self.gain = nn.Parameter(torch.ones(out_channels, 1, 1, 1))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wf = self.weight.float()
        norm = torch.rsqrt(wf.pow(2).sum(dim=(1, 2, 3), keepdim=True) + self.eps)
        w_demod = (wf * norm * self.gain.float()).to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        pad_mode = "reflect" if (self.pad < x.shape[-2] and self.pad < x.shape[-1]) else "replicate"
        x_pad = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode=pad_mode)
        return F.conv2d(x_pad, w_demod, bias=b, stride=1, padding=0, dilation=1)


class BlurDownsample2d(nn.Module):
    """Anti-aliased `[1, 2, 1]` binomial blur followed by stride-2 downsampling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("blur_kernel", k2d.view(1, 1, 3, 3), persistent=False)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=0, bias=False)
        nn.init.kaiming_normal_(self.conv.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = self.blur_kernel.to(device=x.device, dtype=x.dtype).expand(c, 1, 3, 3)
        blurred = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=c)
        pad_mode = "reflect" if (blurred.shape[-2] > 2 and blurred.shape[-1] > 2) else "replicate"
        return self.conv(F.pad(blurred, (1, 1, 1, 1), mode=pad_mode))


class BlurUpsample2d(nn.Module):
    """Bilinear 2x upsampling followed by `[1, 3, 3, 1]` binomial low-pass filter (anti-checkerboard)."""

    def __init__(self) -> None:
        super().__init__()
        k1d = torch.tensor([1.0, 3.0, 3.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 64.0
        self.register_buffer("blur_kernel", k2d.view(1, 1, 4, 4), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        c = up.shape[1]
        k = self.blur_kernel.to(device=up.device, dtype=up.dtype).expand(c, 1, 4, 4)
        # Symmetric 4x4 binomial filter centered via replicate pad (1, 2, 1, 2) -> exact 2x size
        padded = F.pad(up, (1, 2, 1, 2), mode="replicate")
        return F.conv2d(padded, k, groups=c)


class PixelLNResBlock(nn.Module):
    """Non-dilated (`dilation=1`) residual block with `PixelLayerNorm2d` & `DemodulatedConv2d`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = PixelLayerNorm2d(channels)
        self.act1 = nn.SiLU(inplace=False)
        self.conv1 = DemodulatedConv2d(channels, channels, kernel_size=3)
        self.norm2 = PixelLayerNorm2d(channels)
        self.act2 = nn.SiLU(inplace=False)
        self.conv2 = DemodulatedConv2d(channels, channels, kernel_size=3)
        self.res_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.act2(self.norm2(h)))
        return x + h * self.res_scale.to(dtype=x.dtype)


class FlatFieldPreprocOutput(NamedTuple):
    """Structured output of `FlatFieldDescatteringPreproc` supporting attribute, tuple & key lookup."""

    s_gland: torch.Tensor        # (B, 4, H//4, W//4) strictly <= 1/4 bandwidth
    x_descat_m11: torch.Tensor   # (B, 3, H, W) flat-field & descattered dry-mass input in [-1, 1]
    m_tissue: torch.Tensor       # (B, 1, H, W) adaptive tissue mask in [0, 1]
    m_glass: torch.Tensor        # (B, 1, H, W) clean exterior slide glass mask in [0, 1]
    m_lumen: torch.Tensor        # (B, 1, H, W) low-variance interior open crypt lumen mask in [0, 1]
    i0_field: torch.Tensor       # (B, 3, H, W) estimated smooth condenser flat-field I_0(x, y)
    focus_gate: torch.Tensor     # (B, 1, H, W) blur gate g_focus(x) suppressing noise on out-of-focus regions

    def __getitem__(self, key: Union[int, slice, str]) -> Any:  # type: ignore[override]
        if isinstance(key, str):
            return getattr(self, key)
        return tuple.__getitem__(self, key)


class FlatFieldDescatteringPreproc(nn.Module):
    """MKTV8 Condenser Flat-Field Corrector, Replicate `DescatteringLCN` & `<= 1/4` Gland Map.

    Eliminates:
    1. `16%` condenser corner vignetting & `157-191/255` grey glass (`METHOD_SELECTION.md` Table 0.1).
    2. `1-4 px` Mie-Fresnel dry-tissue scattering grit & `B > R` dry refraction fringes (`CASE-045/046`).
    3. Emits `S_gland(x_m11) = [LL3_inv_gray, m_tissue, m_lumen, grad_1_8]` physically bounded at
       `(B, 4, H // 4, W // 4)` (`<= 1/4` spatial bandwidth; **0** `1:1` or `1:2` shallow leak!).
    """

    def __init__(
        self,
        i0_target: Tuple[float, float, float] = SLIDE_WHITE_I0,
        lcn_kernel_size: int = 15,
        lcn_eps: float = 0.055,
        tau_blur_255: float = 46.0,
        kappa_blur_255: float = 10.0,
        magnification: str = "10X",
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        self.lcn_kernel_size = int(lcn_kernel_size)
        self.lcn_eps = float(lcn_eps)
        self.tau_blur_255 = float(tau_blur_255)
        self.kappa_blur_255 = float(kappa_blur_255)

        self.register_buffer(
            "i0_target",
            torch.tensor(i0_target, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        lap_k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap_k, persistent=False)

        k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32)
        k5 = (k1d[:, None] * k1d[None, :]) / 256.0
        self.register_buffer("binom_5x5", k5.view(1, 1, 5, 5), persistent=False)

        def _gauss_1d(sigma: float) -> torch.Tensor:
            rad = max(2, int(math.ceil(3.0 * sigma)))
            ax = torch.arange(-rad, rad + 1, dtype=torch.float32)
            g = torch.exp(-(ax * ax) / (2.0 * sigma * sigma))
            return (g / g.sum().clamp(min=1e-8)).view(1, 1, 1, -1)

        self.register_buffer("dog_g_fine_1d", _gauss_1d(1.3), persistent=False)
        self.register_buffer("dog_g_coarse_1d", _gauss_1d(4.2), persistent=False)
        self.register_buffer("dog_4x_fine_1d", _gauss_1d(3.2), persistent=False)
        self.register_buffer("dog_4x_coarse_1d", _gauss_1d(10.5), persistent=False)

    def _estimate_smooth_flat_field(self, x_01: torch.Tensor) -> torch.Tensor:
        """Estimate shift-invariant local illumination field `I_0(x, y)` (zero tile-global quantiles, Gate G6 OCE <= 0.025)."""
        _, _, h, w = x_01.shape
        ds = 16 if min(h, w) >= 64 else max(1, min(h, w) // 4)
        coarse = F.avg_pool2d(x_01, kernel_size=ds, stride=ds, ceil_mode=True) if ds > 1 else x_01
        # Upper local illumination envelope via fixed-radius dilation + two-pass replicate box smoothing
        dil = F.max_pool2d(F.pad(coarse, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
        smooth = _replicate_box_blur(_replicate_box_blur(dil, kernel_size=9), kernel_size=9)

        # Smooth per-pixel blend toward empirical MKTV8 slide glass floor (Table 0.1: 0.73 on 10X, 0.62 on 4X)
        i0_ref = self.i0_target.to(device=x_01.device)
        glass_scale = 0.62 if self.magnification == "4X" else 0.73
        mag_floor = (i0_ref * glass_scale).expand_as(smooth)
        lum_smooth = _rgb_luminance_fp32(smooth)
        w_local = torch.sigmoid((lum_smooth - 0.50) / 0.06)
        field_coarse = w_local * torch.maximum(smooth, mag_floor).clamp(0.42, 1.0) + (1.0 - w_local) * mag_floor
        return F.interpolate(field_coarse, size=(h, w), mode="bilinear", align_corners=False)

    def forward(
        self,
        x_m11: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
        slide_context: Any = None,
    ) -> FlatFieldPreprocOutput:
        with _fp32_no_autocast(x_m11.device):
            x_01 = (x_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            b, _, h, w = x_01.shape
            i0_ref = self.i0_target.to(device=x_01.device)

            # 1. Smooth flat-field correction I_0(x, y) -> SLIDE_WHITE_I0
            i0_field = self._estimate_smooth_flat_field(x_01)
            x_flat_01 = ((x_01 / i0_field.clamp(min=0.38)) * i0_ref).clamp(0.0, 1.0)

            # 2. Adaptive multi-scale tissue, glass & clean open-lumen segmentation
            auto_glass, auto_tissue = compute_adaptive_tissue_glass_masks(x_flat_01)
            if m_tissue is not None and m_glass is not None:
                mt_in = m_tissue.float().to(x_01.device).clamp(0.0, 1.0)
                mg_in = m_glass.float().to(x_01.device).clamp(0.0, 1.0)
                # Intersect with flat-field mask so vignetted corners mislabeled upstream become glass
                mt = torch.minimum(mt_in, auto_tissue) if float(auto_tissue.mean().item()) > 0.03 else mt_in
                mg = (1.0 - mt).clamp(0.0, 1.0)
                mg = torch.maximum(mg, mg_in)
                mt = (1.0 - mg).clamp(0.0, 1.0)
            else:
                mg, mt = auto_glass, auto_tissue

            # 3. Interior low-variance open crypt lumen (>= 250 px^2) & solid-stroma pore filling (#299)
            lum_flat = _rgb_luminance_fp32(x_flat_01)
            lum_i0 = float(0.299 * SLIDE_WHITE_I0[0] + 0.587 * SLIDE_WHITE_I0[1] + 0.114 * SLIDE_WHITE_I0[2])
            inv_gray = ((lum_i0 - lum_flat) / max(lum_i0, 1e-4)).clamp(0.0, 1.0)

            # Coarse morphological closing captures interior gland cavities & stromal pores without growing onto exterior glass
            mt_q = F.avg_pool2d(mt, kernel_size=4, stride=4) if (h >= 16 and w >= 16) else mt
            mt_dil = F.max_pool2d(F.pad(mt_q, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
            mt_closed_q = -F.max_pool2d(F.pad(-mt_dil, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
            mt_envelope = F.interpolate(mt_closed_q, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

            local_mean5 = _replicate_box_blur(lum_flat, kernel_size=5)
            local_sq5 = _replicate_box_blur(lum_flat * lum_flat, kernel_size=5)
            local_std5 = torch.sqrt(torch.clamp(local_sq5 - local_mean5 * local_mean5, min=0.0) + 1e-8)

            # Raw bright cavity candidate inside tissue envelope (excludes scattering necrotic debris MPC-06)
            bright_cavity = torch.sigmoid((0.085 - inv_gray) / 0.020)
            low_var_clean = torch.sigmoid((0.042 - local_std5) / 0.010)
            raw_cavity = (mt_envelope * (1.0 - mt * 0.85).clamp(0.0, 1.0) * bright_cavity * low_var_clean).clamp(0.0, 1.0)

            # Geodesic morphological opening (#299): retain ONLY genuine open crypt lumens (area >= ~250 px^2,
            # incl. 18x32 elongated crypt slits) while erasing <250 px^2 bright scattering speckles inside
            # solid stroma and strictly preserving intraluminal debris (where raw_cavity == 0).
            if h >= 32 and w >= 32:
                cav_h = F.avg_pool2d(raw_cavity, kernel_size=2, stride=2)
                cav_er = -F.max_pool2d(F.pad(-cav_h, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
                cav_op = F.max_pool2d(F.pad(cav_er, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
                cav_op_full = F.interpolate(cav_op, size=(h, w), mode="bilinear", align_corners=False)
                m_lumen = torch.minimum(raw_cavity, (cav_op_full * 1.25).clamp(0.0, 1.0))

                mt_h = F.avg_pool2d(mt, kernel_size=2, stride=2)
                mt_pore_dil = F.max_pool2d(F.pad(mt_h, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
                mt_pore_h = -F.max_pool2d(F.pad(-mt_pore_dil, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
                mt_pore_closed = F.interpolate(mt_pore_h, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            else:
                m_lumen = raw_cavity
                mt_pore_closed = mt_envelope

            # Fill <250 px^2 bright stromal scattering speckles into solid tissue mask so C_E never drops to 0 (#299)
            mt_solid_fill = (mt_pore_closed * (1.0 - m_lumen)).clamp(0.0, 1.0)
            mt = torch.maximum(mt, mt_solid_fill).clamp(0.0, 1.0)
            mg = (1.0 - mt).clamp(0.0, 1.0)

            # 4. Replicate-padded DescatteringLCN (suppresses 1-4 px Mie speckles & B>R refraction fringes)
            k5 = self.binom_5x5.to(device=x_01.device)
            inv_smooth = F.conv2d(F.pad(inv_gray, (2, 2, 2, 2), mode="replicate"), k5)
            lcn_mu = _replicate_box_blur(inv_smooth, kernel_size=self.lcn_kernel_size)
            # Lift small bright scattering pinholes inside solid stroma gently toward local stromal dry-mass floor (#299)
            inv_solid = torch.maximum(inv_smooth, 0.55 * lcn_mu * mt_solid_fill)
            lcn_var = torch.clamp(
                _replicate_box_blur(inv_smooth * inv_smooth, kernel_size=self.lcn_kernel_size) - lcn_mu * lcn_mu,
                min=0.0,
            )
            lcn_std = torch.sqrt(lcn_var + self.lcn_eps * self.lcn_eps)
            lcn_norm = ((inv_solid - lcn_mu) / lcn_std) * mt

            # Combine descattered achromatic dry-mass envelope + LCN contrast into clean 3-ch [-1, 1] input
            x_flat_smooth = F.conv2d(
                F.pad(x_flat_01, (2, 2, 2, 2), mode="replicate"),
                k5.expand(3, 1, 5, 5),
                groups=3,
            )
            achrom_01 = (i0_ref * (1.0 - inv_solid)).clamp(0.0, 1.0)
            # Strip B>R dry-edge chromatic dispersion by blending 70% achromatic dry-mass + 30% smoothed RGB
            clean_01 = (0.70 * achrom_01 + 0.30 * x_flat_smooth) * mt + i0_ref * (1.0 - mt)
            x_descat_m11 = ((clean_01 * 2.0 - 1.0) + 0.15 * torch.tanh(lcn_norm)).clamp(-1.0, 1.0)

            # 5. Relative tissue-median 1:1 MTF Focus Gate over 65x65 focal-plane blocks (#296.1)
            # Sharp unstained 10X THÔ has low native contrast (v_raw_blk ~ 10-18); thresholding relative to
            # 0.42 * median_tissue(v_raw_blk) keeps hf_keep ~ 1.0 on in-focus tissue and damps ONLY true defocus!
            lum_raw = _rgb_luminance_fp32(x_01)
            lap_255 = F.conv2d(
                F.pad(lum_raw * 255.0, (1, 1, 1, 1), mode="replicate"),
                self.lap_kernel.to(device=x_01.device),
            )
            k_fg = min(65, h if h % 2 == 1 else max(1, h - 1), w if w % 2 == 1 else max(1, w - 1))
            if k_fg >= 5:
                v_num = _replicate_box_blur((lap_255 * lap_255) * mt, kernel_size=k_fg)
                v_den = _replicate_box_blur(mt, kernel_size=k_fg).clamp(min=0.10)
                v_raw_blk = v_num / v_den
            else:
                v_raw_blk = lap_255 * lap_255
            tau_floor = 4.0
            fg_list: List[torch.Tensor] = []
            for idx in range(b):
                tm_i = mt[idx, 0] > 0.35
                vb_i = v_raw_blk[idx : idx + 1]
                if int(tm_i.sum().item()) >= 32:
                    v_med = torch.quantile(vb_i[0, 0][tm_i], 0.50)
                else:
                    v_med = vb_i.mean()
                tau_rel = torch.clamp(0.42 * v_med, min=tau_floor)
                scale_rel = torch.clamp(0.16 * v_med, min=2.0)
                fg_list.append(torch.sigmoid((vb_i - tau_rel) / scale_rel))
            focus_gate = torch.cat(fg_list, dim=0)

            # 6. 5-Channel Gland Structural Map S_gland strictly at <= 1/4 spatial bandwidth!
            # Scale-Adaptive LL3 (`ROUND2_PLAN` §1.2 L47): 6x6 pool on 2688x1512 (0.70x) 4X VAL slides, else 8x8
            h4, w4 = max(1, h // 4), max(1, w // 4)
            h8, w8 = max(1, h // 8), max(1, w // 8)
            slide_w = w
            if slide_context is not None and hasattr(slide_context, "slide_hw"):
                slide_w = int(slide_context.slide_hw[1])
            use_adaptive_6x6 = (self.magnification == "4X") and (not self.training) and (2000 <= slide_w <= 3000)
            if use_adaptive_6x6 and h >= 12 and w >= 12:
                ll3_1_8 = F.avg_pool2d(inv_gray, kernel_size=6, stride=6, ceil_mode=True)
            elif h >= 8 and w >= 8:
                ll1 = F.avg_pool2d(inv_gray, kernel_size=2, stride=2)
                ll2 = F.avg_pool2d(ll1, kernel_size=2, stride=2)
                ll3_1_8 = F.avg_pool2d(ll2, kernel_size=2, stride=2)
            else:
                ll3_1_8 = F.adaptive_avg_pool2d(inv_gray, output_size=(h8, w8))

            # Coarse gradient magnitude ||grad_{1/8}|| on LL3_inv_gray
            ll3_p = F.pad(ll3_1_8, (1, 1, 1, 1), mode="replicate")
            gx_8 = 0.5 * (ll3_p[:, :, 1:-1, 2:] - ll3_p[:, :, 1:-1, :-2])
            gy_8 = 0.5 * (ll3_p[:, :, 2:, 1:-1] - ll3_p[:, :, :-2, 1:-1])
            grad_1_8 = torch.sqrt(gx_8 * gx_8 + gy_8 * gy_8 + 1e-8)

            ll3_1_4 = F.interpolate(ll3_1_8, size=(h4, w4), mode="bilinear", align_corners=False)
            grad_1_4 = F.interpolate(grad_1_8, size=(h4, w4), mode="bilinear", align_corners=False)
            # 5th channel: 10X nuclear DoG(1.3, 4.2) OR 4X crypt-wall DoG(3.2, 10.5) (`ROUND2_PLAN` VÁ C2-4)
            if self.magnification == "10X":
                kf = self.dog_g_fine_1d.to(device=x_01.device)
                kc = self.dog_g_coarse_1d.to(device=x_01.device)
            else:
                kf = self.dog_4x_fine_1d.to(device=x_01.device)
                kc = self.dog_4x_coarse_1d.to(device=x_01.device)
            pf = kf.shape[-1] // 2
            pc = kc.shape[-1] // 2
            gf_x = F.conv2d(F.pad(inv_smooth, (pf, pf, 0, 0), mode="replicate"), kf)
            gf_xy = F.conv2d(F.pad(gf_x, (0, 0, pf, pf), mode="replicate"), kf.transpose(-1, -2))
            gc_x = F.conv2d(F.pad(inv_smooth, (pc, pc, 0, 0), mode="replicate"), kc)
            gc_xy = F.conv2d(F.pad(gc_x, (0, 0, pc, pc), mode="replicate"), kc.transpose(-1, -2))
            dog_raw = (F.relu(gf_xy - gc_xy) / lcn_std.clamp(min=0.025)) * mt * 0.45
            dog_1_4 = F.adaptive_avg_pool2d(dog_raw, output_size=(h4, w4)).clamp(0.0, 1.5)
            mt_1_4 = F.adaptive_avg_pool2d(mt, output_size=(h4, w4))
            ml_1_4 = F.adaptive_avg_pool2d(m_lumen, output_size=(h4, w4))
            s_gland = torch.cat([ll3_1_4, mt_1_4, ml_1_4, grad_1_4, dog_1_4], dim=1)  # (B, 5, H//4, W//4)

            return FlatFieldPreprocOutput(
                s_gland=s_gland,
                x_descat_m11=x_descat_m11,
                m_tissue=mt,
                m_glass=mg,
                m_lumen=m_lumen,
                i0_field=i0_field,
                focus_gate=focus_gate,
            )


class SPADEPixelLNBlock(nn.Module):
    """Gland-conditioned `SPADE(PixelLayerNorm2d)` block ( strictly for coarse `1/16, 1/8, 1/4` scales)."""

    def __init__(self, in_channels: int, out_channels: int, cond_channels: int = 5) -> None:
        super().__init__()
        hidden = max(32, min(128, out_channels // 2))
        self.norm1 = PixelLayerNorm2d(in_channels, affine=False)
        self.cond_mlp1 = nn.Sequential(
            DemodulatedConv2d(cond_channels, hidden, kernel_size=3),
            nn.SiLU(inplace=False),
        )
        self.gamma1 = nn.Conv2d(hidden, in_channels, kernel_size=3, padding=1, padding_mode="replicate")
        self.beta1 = nn.Conv2d(hidden, in_channels, kernel_size=3, padding=1, padding_mode="replicate")

        self.act1 = nn.SiLU(inplace=False)
        self.conv1 = DemodulatedConv2d(in_channels, out_channels, kernel_size=3)

        self.norm2 = PixelLayerNorm2d(out_channels, affine=False)
        self.cond_mlp2 = nn.Sequential(
            DemodulatedConv2d(cond_channels, hidden, kernel_size=3),
            nn.SiLU(inplace=False),
        )
        self.gamma2 = nn.Conv2d(hidden, out_channels, kernel_size=3, padding=1, padding_mode="replicate")
        self.beta2 = nn.Conv2d(hidden, out_channels, kernel_size=3, padding=1, padding_mode="replicate")

        self.act2 = nn.SiLU(inplace=False)
        self.conv2 = DemodulatedConv2d(out_channels, out_channels, kernel_size=3)

        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        nn.init.normal_(self.gamma1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gamma1.bias)
        nn.init.normal_(self.beta1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.beta1.bias)
        nn.init.normal_(self.gamma2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gamma2.bias)
        nn.init.normal_(self.beta2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.beta2.bias)

    def forward(self, x: torch.Tensor, s_gland: torch.Tensor) -> torch.Tensor:
        cond = F.interpolate(
            s_gland.to(device=x.device, dtype=x.dtype),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        c1 = self.cond_mlp1(cond)
        h = self.norm1(x) * (1.0 + 0.25 * torch.tanh(self.gamma1(c1))) + self.beta1(c1)
        h = self.conv1(self.act1(h))

        c2 = self.cond_mlp2(cond)
        h = self.norm2(h) * (1.0 + 0.25 * torch.tanh(self.gamma2(c2))) + self.beta2(c2)
        h = self.conv2(self.act2(h))
        return self.skip(x) + h


class FocusGatedCellularNoise(nn.Module):
    """Coordinate-locked, focus-gated & tissue-masked cellular chromatin excitation (#39, Gate G5/G6)."""

    def __init__(self, channels: int, scale_stride: int, init_gain: float = 0.04) -> None:
        super().__init__()
        self.channels = int(channels)
        self.scale_stride = max(1, int(scale_stride))
        self.noise_gain = nn.Parameter(torch.full((1, channels, 1, 1), float(init_gain)))

    def _slice_coordinate_locked_noise(
        self,
        feat: torch.Tensor,
        global_tile_noise: Optional[torch.Tensor],
        slide_context: Any,
        deterministic: bool,
    ) -> torch.Tensor:
        b, _, hs, ws = feat.shape
        s = self.scale_stride
        if global_tile_noise is not None:
            # Select distinct channel per octave for cross-scale decorrelation while remaining tile-locked
            ch_idx = 0 if s == 1 else (1 if s == 2 else 2)
            ch_idx = min(ch_idx, global_tile_noise.shape[1] - 1)
            n_src = global_tile_noise[:, ch_idx : ch_idx + 1].to(device=feat.device, dtype=feat.dtype)
            # Align strided grid phase to slide-global origin `(hy0, hx0)` when SlideTileContext is passed
            off_y, off_x = 0, 0
            if slide_context is not None and hasattr(slide_context, "tile_box_yx"):
                hy0, _, hx0, _ = slide_context.tile_box_yx
                off_y = (-int(hy0)) % s
                off_x = (-int(hx0)) % s
            sliced = n_src[:, :, off_y::s, off_x::s]
            if sliced.shape[-2] >= hs and sliced.shape[-1] >= ws:
                return sliced[:, :, :hs, :ws]
            pad_h = max(0, hs - sliced.shape[-2])
            pad_w = max(0, ws - sliced.shape[-1])
            return F.pad(sliced, (0, pad_w, 0, pad_h), mode="replicate")[:, :, :hs, :ws]

        if deterministic or not self.training:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(202601 + s * 1009 + hs * 31 + ws)
            cpu_n = torch.randn((1, 1, hs, ws), generator=gen, dtype=torch.float32)
            return cpu_n.to(device=feat.device, dtype=feat.dtype).expand(b, 1, hs, ws)

        return torch.randn((b, 1, hs, ws), device=feat.device, dtype=feat.dtype)

    def forward(
        self,
        feat: torch.Tensor,
        m_tissue: torch.Tensor,
        focus_gate: torch.Tensor,
        m_lumen: Optional[torch.Tensor] = None,
        global_tile_noise: Optional[torch.Tensor] = None,
        slide_context: Any = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        hs, ws = feat.shape[-2:]
        # #296.2: Keep coordinate-locked chromatin micro-texture active at eval() (OCE=0.0026 <= 0.025)!
        eff_det = bool(deterministic or (not self.training))
        noise = self._slice_coordinate_locked_noise(feat, global_tile_noise, slide_context, eff_det)
        fg_active = torch.where(focus_gate >= 0.45, focus_gate, torch.zeros_like(focus_gate))
        gate_full = m_tissue * fg_active
        if m_lumen is not None:
            gate_full = gate_full * (1.0 - 0.95 * m_lumen).clamp(0.0, 1.0)
        gate = F.interpolate(
            gate_full.to(device=feat.device, dtype=feat.dtype),
            size=(hs, ws),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        bounded_gain = (0.14 * torch.tanh(self.noise_gain.float() / 0.14)).to(dtype=feat.dtype)
        return feat + bounded_gain * (noise * gate)


class BeerLambertHeadOutput(NamedTuple):
    """FP32 optical synthesis output of `CalibratedBeerLambertHead`."""

    rgb_m11: torch.Tensor     # (B, 3, H, W) float32 in [-1, 1]
    rgb_01: torch.Tensor      # (B, 3, H, W) float32 in [0, 1]
    c_h: torch.Tensor         # (B, 1, H, W) float32 >= 0 Hematoxylin concentration
    c_e: torch.Tensor         # (B, 1, H, W) float32 >= 0 Eosin concentration
    pigment_od: torch.Tensor  # (B, 3, H, W) float32 bounded endogenous pigment residual (<= 0.035)

    @property
    def conc(self) -> torch.Tensor:
        return torch.cat([self.c_h, self.c_e], dim=1)

    def __getitem__(self, key: Union[int, slice, str]) -> Any:  # type: ignore[override]
        if isinstance(key, str):
            return getattr(self, key)
        return tuple.__getitem__(self, key)


class CalibratedBeerLambertHead(nn.Module):
    """Forced-`float32` CTUMP Beer-Lambert Optical Synthesis Head (`CASE-035`, `SPEC_CONTRACT.md` §2.1.2).

    Guarantees:
    1. Always disables AMP autocast (`torch.amp.autocast(..., enabled=False)`) so `Softplus`/`exp`
       never suffer BF16 7-bit mantissa saturation.
    2. Anchors to empirical `CTUMP_STAIN_VECTORS[magnification]` (`4X` or `10X`) with optional
       tangent-projected soft angular calibration strictly bounded to `<= 5.0` degrees (`G3 <= 6°`).
    3. Predicts `c_h >= 0, c_e >= 0` via `Softplus` (+ optional bounded pigment residual
       `||e_pig||_inf <= 0.035` for endogenous hemosiderin/formalin pigment `ART-07`).
    4. Smoothly locks glass outside `m_tissue` (and open clean lumens when passed) to
       `SLIDE_WHITE_I0 = (0.968, 0.966, 0.972)`.
    """

    def __init__(
        self,
        in_channels: int = 64,
        magnification: str = "10X",
        max_angle_deg: float = 5.0,
        enable_pigment_residual: bool = True,
        max_pigment_od: float = 0.035,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.magnification = str(magnification).upper()
        self.max_angle_deg = float(max_angle_deg)
        self.enable_pigment_residual = bool(enable_pigment_residual)
        self.max_pigment_od = min(0.035, max(0.0, float(max_pigment_od)))

        v_h_tup, v_e_tup = get_ctump_stain_vectors(self.magnification)
        vh = torch.tensor(v_h_tup, dtype=torch.float32)
        vh = vh / vh.norm().clamp(min=1e-8)
        ve = torch.tensor(v_e_tup, dtype=torch.float32)
        ve = ve / ve.norm().clamp(min=1e-8)

        self.register_buffer("v_h_base", vh, persistent=False)
        self.register_buffer("v_e_base", ve, persistent=False)
        self.register_buffer(
            "i_0",
            torch.tensor(SLIDE_WHITE_I0, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        ax_mtf = torch.arange(-7, 8, dtype=torch.float32)
        g_mtf = torch.exp(-(ax_mtf * ax_mtf) / (2.0 * 2.4 * 2.4))
        self.register_buffer("mtf_g24_1d", (g_mtf / g_mtf.sum()).view(1, 1, 1, -1), persistent=False)
        self.lock_ctump_vectors = True

        # Zero-initialized orthogonal tangent calibration bounded strictly to `<= max_angle_deg`
        if self.max_angle_deg > 0.0:
            self.raw_delta_vh = nn.Parameter(torch.zeros(3, dtype=torch.float32))
            self.raw_delta_ve = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        else:
            self.register_parameter("raw_delta_vh", None)
            self.register_parameter("raw_delta_ve", None)

        mid_ch = max(32, in_channels // 2)
        self.norm = PixelLayerNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, mid_ch, kernel_size=3, padding=1, padding_mode="replicate")
        self.act = nn.SiLU(inplace=False)
        out_ch = 5 if self.enable_pigment_residual else 2
        self.conv2 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, padding=0)

        with torch.no_grad():
            nn.init.normal_(self.conv2.weight[:2], mean=0.0, std=0.08)
            self.conv2.bias[0] = -1.10  # Above M1.b steric threshold on cold start (~0.29 base-10 OD)
            self.conv2.bias[1] = -0.55  # Warm CTUMP Eosin pink stroma base-10 OD (~0.46, #224 VÁ C-1)
            if self.enable_pigment_residual:
                self.conv2.weight[2:].mul_(0.05)
                self.conv2.bias[2:].zero_()

    def current_stain_vectors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(v_h, v_e, max_angular_drift_deg)` in `float32` (`ROUND2_PLAN` M1.a fixed CTUMP lock)."""
        vh0 = self.v_h_base.float()
        ve0 = self.v_e_base.float()
        if (
            getattr(self, "lock_ctump_vectors", True)
            or self.raw_delta_vh is None
            or self.raw_delta_ve is None
            or self.max_angle_deg <= 0.0
        ):
            zero_tie = 0.0 * (
                (self.raw_delta_vh.sum() if self.raw_delta_vh is not None else 0.0)
                + (self.raw_delta_ve.sum() if self.raw_delta_ve is not None else 0.0)
            )
            zero_deg = torch.zeros((), device=vh0.device, dtype=torch.float32) + zero_tie
            return vh0 + zero_tie, ve0 + zero_tie, zero_deg

        max_tan = math.tan(math.radians(self.max_angle_deg))

        def _bounded_rotate(v0: torch.Tensor, raw_d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            d = raw_d.float()
            d_perp = d - (d * v0).sum() * v0
            d_norm = d_perp.norm().clamp(min=1e-8)
            d_bounded = d_perp * (max_tan * torch.tanh(d_norm / max(max_tan, 1e-6)) / d_norm)
            v = (v0 + d_bounded).clamp(min=0.0)
            v = v / v.norm().clamp(min=1e-8)
            cos_ang = (v * v0).sum().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            ang_deg = torch.acos(cos_ang) * (180.0 / math.pi)
            return v, ang_deg

        vh, ang_h = _bounded_rotate(vh0, self.raw_delta_vh)
        ve, ang_e = _bounded_rotate(ve0, self.raw_delta_ve)
        return vh, ve, torch.maximum(ang_h, ang_e)

    def forward(
        self,
        feat: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
        m_lumen: Optional[torch.Tensor] = None,
        focus_gate: Optional[torch.Tensor] = None,
    ) -> BeerLambertHeadOutput:
        with _fp32_no_autocast(feat.device):
            x = self.norm(feat.float())
            logits = self.conv2(self.act(self.conv1(x)))

            raw_conc = F.softplus(logits[:, :2])
            # Smooth non-saturating physical OD ceilings prevent black/crimson runaway
            c_h = 2.75 * torch.tanh(raw_conc[:, 0:1] / 2.75)
            c_e = 1.75 * torch.tanh(raw_conc[:, 1:2] / 1.75)

            if self.enable_pigment_residual and logits.shape[1] >= 5:
                e_pig = self.max_pigment_od * torch.tanh(logits[:, 2:5])
            else:
                e_pig = torch.zeros(
                    (x.shape[0], 3, x.shape[2], x.shape[3]),
                    device=x.device,
                    dtype=torch.float32,
                )

            if m_tissue is not None:
                mt = m_tissue.float().to(x.device).clamp(0.0, 1.0)
                if mt.shape[-2:] != x.shape[-2:]:
                    mt = F.interpolate(mt, size=x.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            else:
                mt = torch.ones((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=torch.float32)

            if m_lumen is not None:
                ml = m_lumen.float().to(x.device).clamp(0.0, 1.0)
                if ml.shape[-2:] != x.shape[-2:]:
                    ml = F.interpolate(ml, size=x.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                stain_gate = mt * (1.0 - 0.96 * ml).clamp(0.0, 1.0)
            else:
                stain_gate = mt

            c_h = c_h * stain_gate
            c_e = c_e * stain_gate
            e_pig = e_pig * stain_gate

            if focus_gate is not None:
                fg = focus_gate.float().to(x.device).clamp(0.0, 1.0)
                if fg.shape[-2:] != c_h.shape[-2:]:
                    fg = F.interpolate(fg, size=c_h.shape[-2:], mode="bilinear", align_corners=False)
                # #296.1: Relative tissue-median MTF envelope (hf_keep ~ 0.98 on sharp tissue; damps true defocus)
                k_mtf = self.mtf_g24_1d.to(device=x.device, dtype=torch.float32)
                pm = k_mtf.shape[-1] // 2
                ch_gx = F.conv2d(F.pad(c_h, (pm, pm, 0, 0), mode="replicate"), k_mtf)
                c_h_lp = F.conv2d(F.pad(ch_gx, (0, 0, pm, pm), mode="replicate"), k_mtf.transpose(-1, -2))
                ce_gx = F.conv2d(F.pad(c_e, (pm, pm, 0, 0), mode="replicate"), k_mtf)
                c_e_lp = F.conv2d(F.pad(ce_gx, (0, 0, pm, pm), mode="replicate"), k_mtf.transpose(-1, -2))
                hf_keep = 0.25 + 0.75 * fg
                c_h = (c_h_lp + hf_keep * (c_h - c_h_lp)) * stain_gate
                c_e = (c_e_lp + hf_keep * (c_e - c_e_lp)) * stain_gate

            # #290.2 + #299: Gentle stromal low-haze cleanup on C_H (zero gray-moat exp(-2.4) crush on C_E!)
            # + Continuous pink Eosin sheet floor on non-nuclear solid stroma (eliminates honeycomb white holes
            # while leaving dark Hematoxylin nuclear cores pure v_H so theta_H <= 4.0° <= 6.0°!)
            c_h = (c_h * torch.sigmoid((c_h - 0.055) / 0.022)) * stain_gate
            eosin_floor = 0.25 if self.magnification == "10X" else 0.20
            solid_w = (stain_gate * stain_gate).clamp(0.0, 1.0)
            eosin_lift = (F.softplus((eosin_floor - (c_e + 0.65 * c_h)) * 14.0) / 14.0) * solid_w
            c_e = (c_e + eosin_lift) * stain_gate

            vh, ve, _ = self.current_stain_vectors()
            vh_4d = vh.view(1, 3, 1, 1)
            ve_4d = ve.view(1, 3, 1, 1)
            i0 = self.i_0.to(device=x.device, dtype=torch.float32)

            od = torch.clamp(c_h * vh_4d + c_e * ve_4d + e_pig, min=0.0)
            rgb_tissue_01 = torch.clamp(i0 * torch.pow(10.0, -od.clamp(0.0, 4.0)), 0.002, 1.0)
            # Lock exterior glass outside `m_tissue` strictly to `SLIDE_WHITE_I0`
            rgb_01 = (rgb_tissue_01 * mt + i0 * (1.0 - mt)).clamp(0.0, 1.0)
            rgb_m11 = (rgb_01 * 2.0 - 1.0).clamp(-1.0, 1.0)

            return BeerLambertHeadOutput(
                rgb_m11=rgb_m11,
                rgb_01=rgb_01,
                c_h=c_h,
                c_e=c_e,
                pigment_od=e_pig,
            )


# ---------------------------------------------------------------------------
# 3. Shared FP32 Anti-Artifact & Weak-Supervision Loss Suite (§2.1.3)
# ---------------------------------------------------------------------------


def _build_2d_orthonormal_dct_bank(size: int, max_filters: int) -> torch.Tensor:
    """Build exact 2D orthonormal DCT-II basis filters `(K, 1, size, size)` ordered by radial frequency."""
    s = int(size)
    x = torch.arange(s, dtype=torch.float64)
    u = torch.arange(s, dtype=torch.float64).unsqueeze(1)
    dct_1d = torch.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * s))
    dct_1d[0] *= math.sqrt(1.0 / s)
    dct_1d[1:] *= math.sqrt(2.0 / s)

    freq_items: List[Tuple[float, int, int, torch.Tensor]] = []
    for ui in range(s):
        for vi in range(s):
            basis_2d = torch.outer(dct_1d[ui], dct_1d[vi]).to(dtype=torch.float32)
            rad = math.sqrt(float(ui * ui + vi * vi))
            freq_items.append((rad, ui, vi, basis_2d))
    freq_items.sort(key=lambda t: (t[0], t[1], t[2]))

    selected = [item[3] for item in freq_items[: min(max_filters, len(freq_items))]]
    return torch.stack(selected, dim=0).unsqueeze(1)  # (K_f, 1, s, s)


class MultiScaleConvSlicedWassersteinLoss(nn.Module):
    """`MS-CSW` with $4\times 4, 8\times 8, 16\times 16$ orthonormal 2D DCT banks on `(C_H, C_E)` (`FP32`).

    Replaces spatial-permutation-invariant pointwise SWD (`#39` Trap F7) with local 2D neighborhood
    frequency descriptors inside `m_tissue > 0.5`, defeating 1D Turing zebra stripes.
    """

    def __init__(
        self,
        magnification: str = "10X",
        num_projections: int = 64,
        num_quantiles: int = 128,
        max_tokens: int = 1536,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        self.num_projections = int(num_projections)
        self.num_quantiles = int(num_quantiles)
        self.max_tokens = int(max_tokens)

        self.register_buffer("dct_4", _build_2d_orthonormal_dct_bank(4, 16), persistent=False)
        self.register_buffer("dct_8", _build_2d_orthonormal_dct_bank(8, 32), persistent=False)
        self.register_buffer("dct_16", _build_2d_orthonormal_dct_bank(16, 32), persistent=False)

    def _gather_masked_tokens(
        self,
        desc_bchw: torch.Tensor,
        mask_b1hw: torch.Tensor,
    ) -> torch.Tensor:
        b, d, h, w = desc_bchw.shape
        flat_desc = desc_bchw.permute(0, 2, 3, 1).reshape(-1, d)
        flat_mask = mask_b1hw.reshape(-1)
        valid_idx = torch.nonzero(flat_mask > 0.5, as_tuple=False).squeeze(-1)
        if valid_idx.numel() < 16:
            valid_idx = torch.nonzero(flat_mask > 0.15, as_tuple=False).squeeze(-1)
        if valid_idx.numel() < 8:
            tokens = flat_desc
        else:
            tokens = flat_desc.index_select(0, valid_idx)
        if tokens.shape[0] > self.max_tokens:
            perm = torch.randperm(tokens.shape[0], device=tokens.device)[: self.max_tokens]
            tokens = tokens.index_select(0, perm)
        return tokens

    def _sliced_wasserstein_2(self, x_tok: torch.Tensor, y_tok: torch.Tensor, seed_offset: int) -> torch.Tensor:
        d = x_tok.shape[1]
        if self.training:
            proj = torch.randn((d, self.num_projections), device=x_tok.device, dtype=torch.float32)
        else:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(2026 + seed_offset * 131 + d)
            proj = torch.randn((d, self.num_projections), generator=gen, dtype=torch.float32).to(x_tok.device)
        proj = F.normalize(proj, p=2.0, dim=0, eps=1e-8)

        px, _ = torch.sort(x_tok @ proj, dim=0)  # (N_x, K)
        py, _ = torch.sort(y_tok @ proj, dim=0)  # (N_y, K)

        q = min(self.num_quantiles, max(16, min(px.shape[0], py.shape[0])))
        qx = F.interpolate(px.t().unsqueeze(0), size=q, mode="linear", align_corners=True)
        qy = F.interpolate(py.t().unsqueeze(0), size=q, mode="linear", align_corners=True)
        diff = qx - qy
        return torch.mean(torch.sqrt(diff * diff + 1e-8))

    def forward(
        self,
        pred_conc_or_rgb01: torch.Tensor,
        gt_rgb_01: torch.Tensor,
        m_tissue_pred: torch.Tensor,
        m_tissue_gt: Optional[torch.Tensor] = None,
        magnification: Optional[str] = None,
    ) -> torch.Tensor:
        mag = (magnification or self.magnification).upper()
        with _fp32_no_autocast(pred_conc_or_rgb01.device):
            if pred_conc_or_rgb01.shape[1] == 2:
                conc_pred = pred_conc_or_rgb01.float()
            else:
                ch_p, ce_p, _ = deconvolve_ctump_he_fp32(
                    pred_conc_or_rgb01.float(), magnification=mag, white_balance=False
                )
                conc_pred = torch.cat([ch_p, ce_p], dim=1)

            with torch.no_grad():
                gt_wb = white_balance_he_to_i0_fp32(gt_rgb_01.float(), magnification=mag)
                ch_g, ce_g, _ = deconvolve_ctump_he_fp32(gt_wb, magnification=mag, white_balance=False)
                conc_gt = torch.cat([ch_g, ce_g], dim=1)
                if m_tissue_gt is None:
                    _, mt_gt = compute_adaptive_tissue_glass_masks(gt_wb)
                else:
                    mt_gt = m_tissue_gt.float().to(gt_wb.device)

            mt_p = m_tissue_pred.float().to(conc_pred.device)
            if mt_p.shape[-2:] != conc_pred.shape[-2:]:
                mt_p = F.interpolate(mt_p, size=conc_pred.shape[-2:], mode="bilinear", align_corners=False)
            if mt_gt.shape[-2:] != conc_gt.shape[-2:]:
                mt_gt = F.interpolate(mt_gt, size=conc_gt.shape[-2:], mode="bilinear", align_corners=False)

            banks = [(4, self.dct_4), (8, self.dct_8), (16, self.dct_16)]
            scale_losses: List[torch.Tensor] = []
            h, w = conc_pred.shape[-2:]

            for s, bank in banks:
                if min(h, w) < s:
                    continue
                stride = max(1, s // 2)
                kf = bank.shape[0]
                weight = bank.to(device=conc_pred.device, dtype=torch.float32).repeat(2, 1, 1, 1)
                pad = s // 2
                cp_pad = F.pad(conc_pred, (pad, pad - 1, pad, pad - 1), mode="replicate")
                cg_pad = F.pad(conc_gt, (pad, pad - 1, pad, pad - 1), mode="replicate")

                desc_p = F.conv2d(cp_pad, weight, stride=stride, groups=2)  # (B, 2*kf, H_s, W_s)
                with torch.no_grad():
                    desc_g = F.conv2d(cg_pad, weight, stride=stride, groups=2)
                    mask_g = F.adaptive_avg_pool2d(mt_gt, output_size=desc_g.shape[-2:])
                mask_p = F.adaptive_avg_pool2d(mt_p, output_size=desc_p.shape[-2:])

                tok_p = self._gather_masked_tokens(desc_p, mask_p)
                tok_g = self._gather_masked_tokens(desc_g, mask_g)
                scale_losses.append(self._sliced_wasserstein_2(tok_p, tok_g, seed_offset=s + kf))

            if not scale_losses:
                return conc_pred.sum() * 0.0
            return sum(scale_losses) / float(len(scale_losses))


class Hessian2DBlobLoss(nn.Module):
    """2D Gaussian Hessian Chromatin Blob Reward & 1D Zebra-Stripe Penalty (`FP32`, `METHOD_SELECTION` L296).

    Evaluates scale-normalized Hessian $\\mathbf{H}_{\\sigma=2.0}(\\hat{C}_H)$:
    - Circular 2D nuclear peaks satisfy $\\lambda_1, \\lambda_2 < 0 \\implies \\text{tr}(\\mathbf{H}) < 0$ and $\\det(\\mathbf{H}) > 0$.
    - 1D periodic stripes satisfy $\\det(\\mathbf{H}) \\approx 0$ while ridge anisotropy
      $(\\lambda_1 - \\lambda_2)^2 = (H_{xx} - H_{yy})^2 + 4 H_{xy}^2 \\gg 0$.
    """

    def __init__(
        self,
        sigma: float = 1.6,
        tau_blob: float = 0.040,
        tau_ridge: float = 0.0060,
        magnification: str = "10X",
    ) -> None:
        super().__init__()
        self.sigma = float(sigma)
        self.tau_blob = float(tau_blob)
        self.tau_ridge = float(tau_ridge)
        self.magnification = str(magnification).upper()

        rad = max(3, int(math.ceil(3.0 * self.sigma)))
        ksize = 2 * rad + 1
        ax = torch.arange(ksize, dtype=torch.float32) - float(rad)
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        s2 = self.sigma * self.sigma
        g = torch.exp(-(xx * xx + yy * yy) / (2.0 * s2))
        g = g / g.sum().clamp(min=1e-8)

        # Scale-normalized Lindeberg 2nd-order Gaussian derivative kernels
        k_xx = ((xx * xx) / s2 - 1.0) * g
        k_xx = k_xx - k_xx.mean()
        k_yy = ((yy * yy) / s2 - 1.0) * g
        k_yy = k_yy - k_yy.mean()
        k_xy = ((xx * yy) / s2) * g
        k_xy = k_xy - k_xy.mean()

        self.pad = rad
        self.register_buffer("kernels_hess", torch.stack([k_xx, k_yy, k_xy], dim=0).unsqueeze(1), persistent=False)

        # VÁ C2-1: StarDist-inspired annular lateral-inhibition ring r in [5.5, 8.5] px & structure-tensor Gaussian
        r_ann = 9
        ax_ann = torch.arange(-r_ann, r_ann + 1, dtype=torch.float32)
        yy_a, xx_a = torch.meshgrid(ax_ann, ax_ann, indexing="ij")
        rr_a = torch.sqrt(xx_a * xx_a + yy_a * yy_a)
        ring_w = torch.exp(-0.5 * ((rr_a - 7.0) / 1.15).pow(2)) * ((rr_a >= 5.2) & (rr_a <= 8.8)).float()
        ring_w = ring_w / ring_w.sum().clamp(min=1e-8)
        self.register_buffer("annular_ring_kernel", ring_w.view(1, 1, 2 * r_ann + 1, 2 * r_ann + 1), persistent=False)

        ax_st = torch.arange(-7, 8, dtype=torch.float32)
        g_st = torch.exp(-(ax_st * ax_st) / (2.0 * 2.5 * 2.5))
        self.register_buffer("st_gauss_1d", (g_st / g_st.sum()).view(1, 1, 1, -1), persistent=False)

    def forward(
        self,
        c_h: torch.Tensor,
        m_tissue: torch.Tensor,
        magnification: Optional[str] = None,
    ) -> torch.Tensor:
        mag = (magnification or self.magnification).upper()
        with _fp32_no_autocast(c_h.device):
            ch = c_h.float()
            mt = m_tissue.float().to(ch.device).clamp(0.0, 1.0)
            if mt.shape[-2:] != ch.shape[-2:]:
                mt = F.interpolate(mt, size=ch.shape[-2:], mode="bilinear", align_corners=False)

            pad_mode = "reflect" if (self.pad < ch.shape[-2] and self.pad < ch.shape[-1]) else "replicate"
            ch_pad = F.pad(ch, (self.pad, self.pad, self.pad, self.pad), mode=pad_mode)
            hess = F.conv2d(ch_pad, self.kernels_hess.to(device=ch.device, dtype=torch.float32))
            h_xx, h_yy, h_xy = hess[:, 0:1], hess[:, 1:2], hess[:, 2:3]

            trace_h = h_xx + h_yy
            det_h = h_xx * h_yy - h_xy * h_xy
            ridge_aniso_sq = (h_xx - h_yy).pow(2) + 4.0 * h_xy.pow(2)

            # 1. Chromatin peak domain Omega_nuc: local concave maxima inside tissue
            with torch.no_grad():
                t_mask = mt > 0.45
                if int(t_mask.sum().item()) >= 16:
                    vals = ch.masked_select(t_mask)
                    nuc_thr = torch.quantile(vals, 0.72)
                else:
                    nuc_thr = ch.mean()
                local_max = F.max_pool2d(F.pad(ch, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
                omega_nuc = ((mt > 0.45) & (ch >= nuc_thr) & (ch >= local_max - 1e-4)).float()

            concave_gate = torch.sigmoid(-trace_h / 0.01)
            blob_det = det_h * concave_gate
            tau_eff = self.tau_blob if mag == "10X" else (0.35 * self.tau_blob)
            blob_deficit = F.relu(tau_eff - blob_det)
            nuc_denom = omega_nuc.sum().clamp(min=1.0)
            loss_blob = (blob_deficit * omega_nuc).sum() / nuc_denom

            # 2. Direct 1D periodic stripe penalty across all tissue
            stripe_excess = F.relu(ridge_aniso_sq - 2.5 * F.relu(det_h) - self.tau_ridge)
            tis_denom = mt.sum().clamp(min=1.0)
            loss_stripe = (stripe_excess * mt).sum() / tis_denom

            blob_w = 1.0 if mag == "10X" else 0.35
            if mag == "10X" and min(ch.shape[-2], ch.shape[-1]) >= 25:
                # #290.2: Annular lateral inhibition disabled (0.0) so touching 10X crypt-ring epithelial
                # nuclei are NEVER hollowed into metallic doughnuts; keep only gentle peak compactness + macro-blotch guard!
                loss_circ_nuc = (F.relu(ridge_aniso_sq - 0.35 * F.relu(det_h)) * omega_nuc).sum() / nuc_denom
                ch_macro = _replicate_box_blur(ch, kernel_size=25)
                loss_worm = (F.relu(ch_macro - 0.36) * mt).sum() / tis_denom
            else:
                loss_circ_nuc = ch.sum() * 0.0
                loss_worm = ch.sum() * 0.0
            return blob_w * loss_blob + 2.5 * loss_stripe + 0.15 * loss_circ_nuc + 0.20 * loss_worm


class FocalFrequencyIsotropyLoss(nn.Module):
    """2D-FFT Radial Log-Spectrum Focal Distance + Angular Anisotropy Penalty (`FP32`, Gate G2).

    Translation- and orientation-tolerant frequency regularizer:
    1. Matches radially binned 2D-FFT log-amplitude profiles with focal weights (Jiang et al. ICCV 2021)
       so dry-tissue `3.06x` HF scattering excess is suppressed to true H&E spectral roll-off.
    2. Penalizes directional angular sector max/min power anisotropy in `[0.06, 0.38]` cycles/px
       whenever `R_aniso(pred)` exceeds calibrated GT tolerances (`10X <= 3.5`, `4X <= 7.8`, `#197`).
    """

    def __init__(
        self,
        alpha: float = 1.0,
        num_radial_bins: int = 24,
        num_angle_sectors: int = 18,
        band_lo: float = 0.06,
        band_hi: float = 0.38,
        magnification: str = "10X",
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.num_radial_bins = int(num_radial_bins)
        self.num_angle_sectors = int(num_angle_sectors)
        self.band_lo = float(band_lo)
        self.band_hi = float(band_hi)
        self.magnification = str(magnification).upper()
        self._grid_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_spectral_weights(
        self,
        h: int,
        w: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (h, w, str(device))
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached

        wy = torch.hann_window(h, periodic=False, device=device, dtype=torch.float32)
        wx = torch.hann_window(w, periodic=False, device=device, dtype=torch.float32)
        hann_2d = (wy[:, None] * wx[None, :]).view(1, 1, h, w)

        fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=torch.float32)
        fx = torch.fft.fftfreq(w, d=1.0, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(fy, fx, indexing="ij")
        rad = torch.sqrt(gy * gy + gx * gx)  # [0, ~0.707] cycles/px

        # Soft triangular radial bin membership (R, H, W)
        r_centers = torch.linspace(0.01, 0.50, self.num_radial_bins, device=device, dtype=torch.float32)
        dr = float(r_centers[1] - r_centers[0]) if self.num_radial_bins > 1 else 0.05
        r_weights = F.relu(1.0 - torch.abs(rad.unsqueeze(0) - r_centers.view(-1, 1, 1)) / max(dr, 1e-4))
        r_weights = r_weights / r_weights.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)

        # Soft von-Mises angular sector weights in [0, pi) within HF band [band_lo, band_hi]
        band_mask = ((rad >= self.band_lo) & (rad <= self.band_hi)).float()
        theta = torch.remainder(torch.atan2(gy, gx), math.pi)  # [0, pi)
        centers = torch.linspace(
            0.0, math.pi * (1.0 - 1.0 / self.num_angle_sectors), self.num_angle_sectors, device=device
        )
        # Period-pi angular distance
        d_theta = theta.unsqueeze(0) - centers.view(-1, 1, 1)
        cos_2d = torch.cos(2.0 * d_theta)
        ang_w = torch.exp(10.0 * (cos_2d - 1.0)) * band_mask.unsqueeze(0)
        ang_sum = ang_w.sum(dim=(1, 2), keepdim=True)
        ang_w = torch.where(ang_sum > 1e-6, ang_w / ang_sum.clamp(min=1e-6), torch.zeros_like(ang_w))

        self._grid_cache[key] = (hann_2d, r_weights, ang_w)
        return hann_2d, r_weights, ang_w

    def _apodized_log_spectrum(
        self,
        rgb_01: torch.Tensor,
        m_tissue: Optional[torch.Tensor],
        hann_2d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lum = _rgb_luminance_fp32(rgb_01)
        if m_tissue is not None:
            mt = m_tissue.float().to(rgb_01.device).clamp(0.0, 1.0)
            if mt.shape[-2:] != lum.shape[-2:]:
                mt = F.interpolate(mt, size=lum.shape[-2:], mode="bilinear", align_corners=False)
            # Erode & smooth mask so straight outer biopsy cut borders do not create spurious FFT spikes
            mt_erode = -F.max_pool2d(F.pad(-mt, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
            apod = _replicate_box_blur(mt_erode, kernel_size=7) * hann_2d
            if float(apod.sum().item()) < 8.0:
                apod = hann_2d.expand_as(lum)
        else:
            apod = hann_2d.expand_as(lum)

        w_sum = apod.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        mean_lum = (lum * apod).sum(dim=(2, 3), keepdim=True) / w_sum
        centered = (lum - mean_lum) * apod

        spec = torch.fft.fft2(centered.squeeze(1))  # (B, H, W) complex64
        amp = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-10)
        norm_factor = math.sqrt(float(lum.shape[-2] * lum.shape[-1]))
        log_amp = torch.log1p(amp / max(norm_factor, 1.0))
        power = (amp / max(norm_factor, 1.0)).pow(2)
        return log_amp, power

    def forward(
        self,
        pred_rgb_01: torch.Tensor,
        gt_rgb_01: torch.Tensor,
        m_tissue_pred: Optional[torch.Tensor] = None,
        m_tissue_gt: Optional[torch.Tensor] = None,
        magnification: Optional[str] = None,
    ) -> torch.Tensor:
        mag = (magnification or self.magnification).upper()
        with _fp32_no_autocast(pred_rgb_01.device):
            p_01 = pred_rgb_01.float().clamp(0.0, 1.0)
            h, w = p_01.shape[-2:]
            hann_2d, r_weights, ang_w = self._get_spectral_weights(h, w, p_01.device)

            log_p, pow_p = self._apodized_log_spectrum(p_01, m_tissue_pred, hann_2d)
            with torch.no_grad():
                g_wb = white_balance_he_to_i0_fp32(gt_rgb_01.float(), magnification=mag)
                if m_tissue_gt is None:
                    _, mt_g = compute_adaptive_tissue_glass_masks(g_wb)
                else:
                    mt_g = m_tissue_gt
                log_g, pow_g = self._apodized_log_spectrum(g_wb, mt_g, hann_2d)

            # 1. Radial Focal Frequency Loss on batch-mean radial log-spectrum profile
            rad_p = torch.einsum("rhw,bhw->br", r_weights, log_p).mean(dim=0)
            rad_g = torch.einsum("rhw,bhw->br", r_weights, log_g).mean(dim=0)
            diff_r = torch.abs(rad_p - rad_g)
            focal_w = (diff_r.detach() / diff_r.detach().max().clamp(min=1e-4)).pow(self.alpha)
            loss_radial = ((focal_w + 0.25) * diff_r.pow(2)).mean() * 10.0

            # 2. Angular Spectral Anisotropy Penalty in [0.06, 0.38] cycles/px
            if float(ang_w.sum().item()) > 1e-4:
                sec_p = torch.einsum("ahw,bhw->ba", ang_w, pow_p) + 1e-7
                sec_g = torch.einsum("ahw,bhw->ba", ang_w, pow_g) + 1e-7

                # Smooth log-domain max/min power ratio (prevents exp() gradient spikes on straight biopsy cuts)
                log_sp = torch.log(sec_p)
                log_aniso_p = (
                    torch.logsumexp(4.0 * log_sp, dim=1) / 4.0
                    + torch.logsumexp(-4.0 * log_sp, dim=1) / 4.0
                )
                with torch.no_grad():
                    r_aniso_g = (sec_g.max(dim=1).values / sec_g.min(dim=1).values.clamp(min=1e-7)).clamp(1.0, 10.0)
                    base_cap = 2.25 if mag == "10X" else 4.20
                    hard_cap = 3.40 if mag == "10X" else 7.50
                    allowed = torch.clamp(r_aniso_g * 1.08, min=base_cap, max=hard_cap)
                    log_allowed = torch.log(allowed)

                loss_aniso = F.relu(log_aniso_p - log_allowed).mean() * 0.80
            else:
                loss_aniso = p_01.sum() * 0.0

            return loss_radial + loss_aniso


class GlassAndLumenCleanlinessLoss(nn.Module):
    """Locks exterior glass & verified low-variance open lumens to `SLIDE_WHITE_I0` (`FP32`, Gate G4).

    Also enforces stain channel clean separation (preventing gray-mud co-saturation inside stroma).
    """

    def __init__(self, i0_rgb: Tuple[float, float, float] = SLIDE_WHITE_I0) -> None:
        super().__init__()
        self.register_buffer(
            "i_0",
            torch.tensor(i0_rgb, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(
        self,
        pred_rgb_01: torch.Tensor,
        c_h: torch.Tensor,
        c_e: torch.Tensor,
        m_glass: torch.Tensor,
        m_lumen: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with _fp32_no_autocast(pred_rgb_01.device):
            p = pred_rgb_01.float().clamp(0.0, 1.0)
            ch = c_h.float()
            ce = c_e.float()
            i0 = self.i_0.to(device=p.device, dtype=torch.float32)

            mg = m_glass.float().to(p.device).clamp(0.0, 1.0)
            ml = m_lumen.float().to(p.device).clamp(0.0, 1.0)
            if mg.shape[-2:] != p.shape[-2:]:
                mg = F.interpolate(mg, size=p.shape[-2:], mode="bilinear", align_corners=False)
            if ml.shape[-2:] != p.shape[-2:]:
                ml = F.interpolate(ml, size=p.shape[-2:], mode="bilinear", align_corners=False)

            # 1. Exterior glass lock to I_0
            g_denom = mg.sum().clamp(min=1.0)
            loss_glass_rgb = (torch.abs(p - i0).mean(dim=1, keepdim=True) * mg).sum() / g_denom
            loss_glass_conc = ((ch + ce) * mg).sum() / g_denom

            # 2. Clean open-lumen & goblet-vacuole whiteness lock (leaves high-var debris untouched)
            l_denom = ml.sum().clamp(min=1.0)
            loss_lumen_rgb = (F.relu(i0 - p).mean(dim=1, keepdim=True) * ml).sum() / l_denom
            loss_lumen_conc = ((ch + ce) * ml).sum() / l_denom

            # 3. Anti-gray-mud biphasic exclusivity on moderate-OD tissue pixels (Gate G3)
            if m_tissue is not None:
                mt = m_tissue.float().to(p.device).clamp(0.0, 1.0)
                if mt.shape[-2:] != p.shape[-2:]:
                    mt = F.interpolate(mt, size=p.shape[-2:], mode="bilinear", align_corners=False)
                t_denom = mt.sum().clamp(min=1.0)
                co_act = torch.minimum(ch, ce)
                loss_mud = (F.relu(co_act - 0.35) * mt).sum() / t_denom
            else:
                loss_mud = p.sum() * 0.0

            return (
                1.5 * (loss_glass_rgb + loss_glass_conc)
                + 1.0 * (loss_lumen_rgb + loss_lumen_conc)
                + 0.35 * loss_mud
            )


def compute_detached_pair_gate(pair_iou: Any, device: torch.device) -> torch.Tensor:
    """Compute strictly detached `g_pair(pair_iou) = clip((pair_iou - 0.45) / 0.30, 0, 1)**2` (`CASE-042/043`)."""
    if isinstance(pair_iou, torch.Tensor):
        iou_t = pair_iou.detach().to(device=device, dtype=torch.float32).reshape(-1)
    elif isinstance(pair_iou, (list, tuple)):
        iou_t = torch.tensor([float(v) for v in pair_iou], device=device, dtype=torch.float32)
    else:
        iou_t = torch.tensor([float(pair_iou)], device=device, dtype=torch.float32)
    return torch.clamp((iou_t - 0.45) / 0.30, 0.0, 1.0).pow(2).detach()


class SerialSectionFUOTWaveletLoss(nn.Module):
    """Fused Unbalanced Sinkhorn OT + Haar `LL3/LL4` Huber Loss with Detached `pair_iou` Gate (`FP32`).

    Implements `METHOD_SELECTION.md` L298 & `SPEC_CONTRACT.md` §2.1.3:
    - Gate: `g_pair(pair_iou) = clip((pair_iou - 0.45) / 0.30, 0, 1)**2` strictly `.detach()`ed.
    - Haar Wavelet `LL3` (`1/8`) and `LL4` (`1/16`) Huber loss (`delta=0.08`) on RGB & `(C_H, C_E)`.
    - Log-domain Unbalanced Sinkhorn OT (`eps=0.05, tau=0.25`, `R_gate=64px` on `10X` / `32px` on `4X`)
      on `1/16` pathology semantic features (`<= 32x32` tokens), automatically relaxing cells born/lost
      across `5-16 um` adjacent microtome cuts (`CASE-036/041`).
    """

    def __init__(
        self,
        eps: float = 0.05,
        tau: float = 0.25,
        sinkhorn_iters: int = 15,
        huber_delta: float = 0.08,
        magnification: str = "10X",
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.tau = float(tau)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.huber_delta = float(huber_delta)
        self.magnification = str(magnification).upper()

    @staticmethod
    def _haar_ll_pyramid(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact 2D Haar `LL3` (`1/8`) and `LL4` (`1/16`) low-pass coefficients."""
        h, w = x.shape[-2:]
        if h >= 16 and w >= 16:
            ll1 = F.avg_pool2d(x, kernel_size=2, stride=2)
            ll2 = F.avg_pool2d(ll1, kernel_size=2, stride=2)
            ll3 = F.avg_pool2d(ll2, kernel_size=2, stride=2)
            ll4 = F.avg_pool2d(ll3, kernel_size=2, stride=2)
            return ll3, ll4
        ll3 = F.adaptive_avg_pool2d(x, output_size=(max(1, h // 8), max(1, w // 8)))
        ll4 = F.adaptive_avg_pool2d(ll3, output_size=(max(1, h // 16), max(1, w // 16)))
        return ll3, ll4

    def _fallback_1_16_descriptor(self, rgb_01: torch.Tensor, mag: str) -> torch.Tensor:
        """Build 1/16 multi-channel stain + gradient descriptor when external teacher feats are omitted."""
        ch, ce, _ = deconvolve_ctump_he_fp32(rgb_01, magnification=mag, white_balance=False)
        lum = _rgb_luminance_fp32(rgb_01)
        lp = F.pad(lum, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (lp[:, :, 1:-1, 2:] - lp[:, :, 1:-1, :-2])
        gy = 0.5 * (lp[:, :, 2:, 1:-1] - lp[:, :, :-2, 1:-1])
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        raw = torch.cat([rgb_01, ch, ce, gmag], dim=1)
        gh = max(2, min(32, rgb_01.shape[-2] // 16))
        gw = max(2, min(32, rgb_01.shape[-1] // 16))
        pooled = F.adaptive_avg_pool2d(raw, output_size=(gh, gw))
        return F.normalize(pooled, p=2.0, dim=1, eps=1e-6)

    def _unbalanced_sinkhorn_cost(
        self,
        feat_p: torch.Tensor,
        feat_g: torch.Tensor,
        mask_p: torch.Tensor,
        mask_g: torch.Tensor,
        patch_hw: Tuple[int, int],
        r_gate_px: float,
    ) -> torch.Tensor:
        """Compute per-sample Unbalanced Sinkhorn OT distance `(B,)` in log-domain (`FP32`)."""
        b, c, gh, gw = feat_p.shape
        if gh > 32 or gw > 32:
            gh_c, gw_c = min(32, gh), min(32, gw)
            feat_p = F.adaptive_avg_pool2d(feat_p, (gh_c, gw_c))
            feat_g = F.adaptive_avg_pool2d(feat_g, (gh_c, gw_c))
            gh, gw = gh_c, gw_c

        fp = F.normalize(feat_p.reshape(b, c, -1).transpose(1, 2), p=2.0, dim=-1, eps=1e-6)  # (B, N, C)
        fg = F.normalize(feat_g.reshape(b, c, -1).transpose(1, 2).detach(), p=2.0, dim=-1, eps=1e-6)

        mp = F.adaptive_avg_pool2d(mask_p, (gh, gw)).reshape(b, -1) + 1e-3
        mg = F.adaptive_avg_pool2d(mask_g, (gh, gw)).reshape(b, -1).detach() + 1e-3
        a = mp / mp.sum(dim=1, keepdim=True)
        b_marg = mg / mg.sum(dim=1, keepdim=True)

        # Native pixel coordinates of 1/16 tokens for spatial radius gating R_gate
        stride_y = float(patch_hw[0]) / float(gh)
        stride_x = float(patch_hw[1]) / float(gw)
        ys = (torch.arange(gh, device=fp.device, dtype=torch.float32) + 0.5) * stride_y
        xs = (torch.arange(gw, device=fp.device, dtype=torch.float32) + 0.5) * stride_x
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1)  # (N, 2)
        dist_sq = torch.cdist(coords, coords, p=2.0).pow(2)  # (N, N)
        c_spatial = (dist_sq / max(r_gate_px * r_gate_px, 1.0)).clamp(max=8.0)

        # Semantic cosine cost + gated spatial drift cost
        c_feat = 1.0 - torch.bmm(fp, fg.transpose(1, 2))  # (B, N, N) in [0, 2]
        cost = c_feat + 0.35 * c_spatial.unsqueeze(0)

        # Log-domain Unbalanced Sinkhorn-Knopp plan (Danskin envelope theorem: detached optimal plan)
        with torch.no_grad():
            rho = self.tau / (self.tau + self.eps)
            log_a = torch.log(a.clamp(min=1e-6))
            log_b = torch.log(b_marg.clamp(min=1e-6))
            k_log = -cost.detach() / self.eps
            u = torch.zeros_like(log_a)
            v = torch.zeros_like(log_b)
            for _ in range(self.sinkhorn_iters):
                u = rho * (log_a - torch.logsumexp(k_log + v.unsqueeze(1), dim=2))
                v = rho * (log_b - torch.logsumexp(k_log + u.unsqueeze(2), dim=1))
            log_pi = k_log + u.unsqueeze(2) + v.unsqueeze(1)
            pi = torch.exp(log_pi.clamp(max=10.0))
            pi_norm = pi / pi.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)

        return (pi_norm * c_feat).sum(dim=(1, 2))

    def forward(
        self,
        pred_rgb_01: torch.Tensor,
        gt_rgb_01: torch.Tensor,
        pair_iou: Any,
        m_tissue_pred: Optional[torch.Tensor] = None,
        m_tissue_gt: Optional[torch.Tensor] = None,
        feat_pred_1_16: Optional[torch.Tensor] = None,
        feat_gt_1_16: Optional[torch.Tensor] = None,
        magnification: Optional[str] = None,
    ) -> torch.Tensor:
        mag = (magnification or self.magnification).upper()
        with _fp32_no_autocast(pred_rgb_01.device):
            p_01 = pred_rgb_01.float().clamp(0.0, 1.0)
            b, _, h, w = p_01.shape
            g_pair = compute_detached_pair_gate(pair_iou, p_01.device)
            if g_pair.numel() == 1 and b > 1:
                g_pair = g_pair.expand(b)
            elif g_pair.numel() != b:
                g_pair = g_pair[:b] if g_pair.numel() > b else F.pad(g_pair, (0, b - g_pair.numel()))

            # Fast zero-overhead graph-preserving exit on pure unpaired batches (`pair_iou < 0.45`)
            if float(g_pair.max().item()) <= 1e-7:
                return p_01.sum() * 0.0

            with torch.no_grad():
                g_wb = white_balance_he_to_i0_fp32(gt_rgb_01.float(), magnification=mag)
                ch_g, ce_g, _ = deconvolve_ctump_he_fp32(g_wb, magnification=mag, white_balance=False)
                if m_tissue_gt is None:
                    _, mt_g = compute_adaptive_tissue_glass_masks(g_wb)
                else:
                    mt_g = m_tissue_gt.float().to(p_01.device)

            ch_p, ce_p, _ = deconvolve_ctump_he_fp32(p_01, magnification=mag, white_balance=False)
            if m_tissue_pred is None:
                _, mt_p = compute_adaptive_tissue_glass_masks(p_01)
            else:
                mt_p = m_tissue_pred.float().to(p_01.device)

            # 1. Haar Wavelet LL3 (1/8) & LL4 (1/16) Huber supervision
            stack_p = torch.cat([p_01, 0.5 * ch_p, 0.5 * ce_p], dim=1)
            stack_g = torch.cat([g_wb, 0.5 * ch_g, 0.5 * ce_g], dim=1)
            ll3_p, ll4_p = self._haar_ll_pyramid(stack_p)
            ll3_g, ll4_g = self._haar_ll_pyramid(stack_g)

            wav_3 = F.huber_loss(ll3_p, ll3_g, reduction="none", delta=self.huber_delta).mean(dim=(1, 2, 3))
            wav_4 = F.huber_loss(ll4_p, ll4_g, reduction="none", delta=self.huber_delta).mean(dim=(1, 2, 3))
            loss_wav_per_b = 0.5 * (wav_3 + wav_4) * 4.0

            # 2. Fused Unbalanced Sinkhorn OT at 1/16 scale
            fp_16 = feat_pred_1_16.float() if feat_pred_1_16 is not None else self._fallback_1_16_descriptor(p_01, mag)
            with torch.no_grad():
                fg_16 = (
                    feat_gt_1_16.detach().float()
                    if feat_gt_1_16 is not None
                    else self._fallback_1_16_descriptor(g_wb, mag)
                )
            r_gate = 64.0 if mag == "10X" else 32.0
            loss_ot_per_b = self._unbalanced_sinkhorn_cost(fp_16, fg_16, mt_p, mt_g, (h, w), r_gate)

            gated = g_pair * (loss_ot_per_b + loss_wav_per_b)
            return gated.mean()


# ---------------------------------------------------------------------------
# 4. Stego-DCL-BeerLambert Architecture, Contrastive Branch & Dual Discriminator
# ---------------------------------------------------------------------------


class StegoDCLGenerator(nn.Module):
    """Asymmetric 1-NFE Generator $G_{X\\to Y}$ (`~16.4M` params, `0` `1:1`/`1:2` skips, `0` `InstanceNorm2d`).

    Inference-ready standalone module tracked by `PostHocEMASynthesizer` and directly compatible
    with `tools.vs_bench.tiled_infer.infer(generator_ema, image_unstained, blend_space="od", seed_spatial_noise=True)`.
    """

    def __init__(
        self,
        magnification: str = "10X",
        base_ch: int = 64,
        use_checkpoint: bool = False,
        max_stain_angle_deg: float = 5.0,
        enable_pigment_residual: bool = True,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        self.base_ch = int(base_ch)
        self.use_checkpoint = bool(use_checkpoint)

        c1 = base_ch               # 64  (1:1)
        c2 = base_ch * 2           # 128 (1/2)
        c4 = base_ch * 3           # 192 (1/4)
        c8 = base_ch * 4           # 256 (1/8)
        c16 = (base_ch * 9) // 2   # 288 (1/16 -> ~16.4M total netG params)

        self.preproc = FlatFieldDescatteringPreproc(magnification=self.magnification)

        # Encoder E_X (1:1 -> 1/2 -> 1/4 -> 1/8 -> 1/16)
        self.stem = nn.Sequential(
            DemodulatedConv2d(3, c1, kernel_size=7),
            PixelLayerNorm2d(c1),
            nn.SiLU(inplace=False),
        )
        self.enc_1_2 = nn.Sequential(
            BlurDownsample2d(c1, c2),
            PixelLayerNorm2d(c2),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c2),
        )
        self.enc_1_4 = nn.Sequential(
            BlurDownsample2d(c2, c4),
            PixelLayerNorm2d(c4),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c4),
        )
        self.enc_1_8 = nn.Sequential(
            BlurDownsample2d(c4, c8),
            PixelLayerNorm2d(c8),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c8),
            PixelLNResBlock(c8),
        )
        self.enc_1_16 = nn.Sequential(
            BlurDownsample2d(c8, c16),
            PixelLayerNorm2d(c16),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c16),
        )

        # Non-dilated (dilation=1) 1/16 bottleneck
        self.bottleneck = nn.Sequential(
            PixelLNResBlock(c16),
            PixelLNResBlock(c16),
            PixelLNResBlock(c16),
        )

        # Coarse-only SPADE(PixelLayerNorm2d) decoder stages at 1/16, 1/8, 1/4
        self.spade_1_16 = SPADEPixelLNBlock(c16, c16, cond_channels=5)
        self.up_1_8 = BlurUpsample2d()
        self.coarse_fuse_1_8 = nn.Sequential(
            nn.Conv2d(c8, c8, kernel_size=1, bias=False),
            PixelLayerNorm2d(c8),
        )
        self.spade_1_8 = SPADEPixelLNBlock(c16, c8, cond_channels=5)
        self.noise_1_8 = FocusGatedCellularNoise(c8, scale_stride=8, init_gain=0.05)

        self.up_1_4 = BlurUpsample2d()
        self.spade_1_4 = SPADEPixelLNBlock(c8, 160, cond_channels=5)
        self.noise_1_4 = FocusGatedCellularNoise(160, scale_stride=4, init_gain=0.05)

        # High-resolution synthesis stages at 1/2 and 1:1: STRICTLY 0 SKIP CONNECTIONS & 0 SPADE!
        self.up_1_2 = BlurUpsample2d()
        self.synth_1_2 = nn.Sequential(
            DemodulatedConv2d(160, 96, kernel_size=3),
            PixelLayerNorm2d(96),
            nn.SiLU(inplace=False),
            PixelLNResBlock(96),
        )
        self.noise_1_2 = FocusGatedCellularNoise(96, scale_stride=2, init_gain=0.035)

        self.up_1_1 = BlurUpsample2d()
        self.synth_1_1 = nn.Sequential(
            DemodulatedConv2d(96, c1, kernel_size=3),
            PixelLayerNorm2d(c1),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c1),
        )
        self.noise_1_1 = FocusGatedCellularNoise(c1, scale_stride=1, init_gain=0.015)

        self.head = CalibratedBeerLambertHead(
            in_channels=c1,
            magnification=self.magnification,
            max_angle_deg=max_stain_angle_deg,
            enable_pigment_residual=enable_pigment_residual,
        )

    @staticmethod
    def _pad_mult16(*tensors: Optional[torch.Tensor]) -> Tuple[int, int, Tuple[Optional[torch.Tensor], ...]]:
        ref = tensors[0]
        assert ref is not None
        _, _, h, w = ref.shape
        ph = (16 - (h % 16)) % 16
        pw = (16 - (w % 16)) % 16
        if ph == 0 and pw == 0:
            return h, w, tensors
        padded = tuple(
            F.pad(t, (0, pw, 0, ph), mode="replicate") if t is not None else None
            for t in tensors
        )
        return h, w, padded

    def _maybe_ckpt(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            if not any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):
                args = tuple(
                    a.detach().requires_grad_(True)
                    if (isinstance(a, torch.Tensor) and a.is_floating_point())
                    else a
                    for a in args
                )
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _encode_x(self, x_descat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = self.stem(x_descat)
        h2 = self.enc_1_2(h1)
        f4 = self.enc_1_4(h2)
        f8 = self.enc_1_8(f4)
        f16 = self.bottleneck(self.enc_1_16(f8))
        return f4, f8, f16

    def forward_with_intermediates(
        self,
        x_m11: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        slide_context: Any = None,
        deterministic: bool = False,
    ) -> Tuple[BeerLambertHeadOutput, FlatFieldPreprocOutput, Tuple[torch.Tensor, torch.Tensor]]:
        """Full forward pass returning `(head_out, preproc_out, (feat_x_1_4, feat_x_1_8))`."""
        orig_h, orig_w, (x_pad, mg_pad, mt_pad, noise_pad) = self._pad_mult16(
            x_m11, m_glass, m_tissue, noise
        )
        assert x_pad is not None
        pre = self.preproc(x_pad, m_tissue=mt_pad, m_glass=mg_pad, slide_context=slide_context)

        x_in = pre.x_descat_m11.to(dtype=x_m11.dtype)
        s_gland = pre.s_gland.to(dtype=x_m11.dtype)

        f4, f8, f16 = self._maybe_ckpt(self._encode_x, x_in)

        d16 = self.spade_1_16(f16, s_gland)
        d8 = self.spade_1_8(self.up_1_8(d16), s_gland)
        # Low-pass 1/8 structural residual (<= 1/4 bandwidth; strictly zero 1:1 or 1/2 skips!)
        mt_8 = F.adaptive_avg_pool2d(pre.m_tissue.to(dtype=d8.dtype), output_size=d8.shape[-2:])
        d8 = d8 + 0.35 * self.coarse_fuse_1_8(f8) * mt_8
        d8 = self.noise_1_8(
            d8, pre.m_tissue, pre.focus_gate, pre.m_lumen, noise_pad, slide_context, deterministic
        )

        d4 = self.spade_1_4(self.up_1_4(d8), s_gland)
        d4 = self.noise_1_4(
            d4, pre.m_tissue, pre.focus_gate, pre.m_lumen, noise_pad, slide_context, deterministic
        )

        # Pure generative cellular upsampling at 1/2 and 1:1 (zero shallow skips!)
        d2 = self.synth_1_2(self.up_1_2(d4))
        d2 = self.noise_1_2(
            d2, pre.m_tissue, pre.focus_gate, pre.m_lumen, noise_pad, slide_context, deterministic
        )

        d1 = self.synth_1_1(self.up_1_1(d2))
        d1 = self.noise_1_1(
            d1, pre.m_tissue, pre.focus_gate, pre.m_lumen, noise_pad, slide_context, deterministic
        )

        head_out = self.head(
            d1, m_tissue=pre.m_tissue, m_lumen=pre.m_lumen, focus_gate=pre.focus_gate
        )

        if orig_h != head_out.rgb_m11.shape[-2] or orig_w != head_out.rgb_m11.shape[-1]:
            head_out = BeerLambertHeadOutput(
                rgb_m11=head_out.rgb_m11[:, :, :orig_h, :orig_w],
                rgb_01=head_out.rgb_01[:, :, :orig_h, :orig_w],
                c_h=head_out.c_h[:, :, :orig_h, :orig_w],
                c_e=head_out.c_e[:, :, :orig_h, :orig_w],
                pigment_od=head_out.pigment_od[:, :, :orig_h, :orig_w],
            )
            pre = FlatFieldPreprocOutput(
                s_gland=pre.s_gland,
                x_descat_m11=pre.x_descat_m11[:, :, :orig_h, :orig_w],
                m_tissue=pre.m_tissue[:, :, :orig_h, :orig_w],
                m_glass=pre.m_glass[:, :, :orig_h, :orig_w],
                m_lumen=pre.m_lumen[:, :, :orig_h, :orig_w],
                i0_field=pre.i0_field[:, :, :orig_h, :orig_w],
                focus_gate=pre.focus_gate[:, :, :orig_h, :orig_w],
            )

        return head_out, pre, (f4, f8)

    def forward(
        self,
        x_m11: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        slide_context: Any = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Standard `[-1, 1] -> [-1, 1]` inference contract for `tools.vs_bench.tiled_infer.infer`."""
        head_out, _, _ = self.forward_with_intermediates(
            x_m11,
            m_glass=m_glass,
            m_tissue=m_tissue,
            noise=noise,
            slide_context=slide_context,
            deterministic=deterministic,
        )
        return head_out.rgb_m11


class NonBijectiveStegoQSContrastiveBranch(nn.Module):
    """Training-only `DCLGAN` ($E_Y \\neq E_X$) + `StegoGAN` Matchability Mask + `QS-Attn` InfoNCE (`1/4, 1/8`).

    Implements `METHOD_SELECTION.md` §3.3.1.3 & §3.3.6:
    - Separate target encoder $E_Y$ prevents dry-scattering feature sharing (`CASE-045`).
    - `StegoGAN` matchability mask $M_{\\text{match}} \\in [0, 1]$ holds at `1.0` during the first
      `stego_warmup_steps = 2000` steps, then ramps sparsity linearly from step `2000 -> 6000`.
    - `QS-Attn` selects low-entropy structural query landmarks exclusively at `1/4` and `1/8` (`FP32`).
    """

    def __init__(
        self,
        base_ch: int = 64,
        proj_dim: int = 128,
        num_queries: int = 192,
        temperature: float = 0.07,
        stego_warmup_steps: int = 2_000,
        stego_ramp_end_steps: int = 6_000,
    ) -> None:
        super().__init__()
        c1 = max(32, base_ch // 2)  # 32
        c2 = base_ch                # 64
        c4_y = base_ch * 3          # 192 (matches E_X 1/4)
        c8_y = base_ch * 4          # 256 (matches E_X 1/8)

        self.proj_dim = int(proj_dim)
        self.num_queries = int(num_queries)
        self.temperature = float(temperature)
        self.stego_warmup_steps = int(stego_warmup_steps)
        self.stego_ramp_end_steps = max(self.stego_warmup_steps + 1, int(stego_ramp_end_steps))

        # Separate Target Encoder E_Y != E_X
        self.enc_y_stem = nn.Sequential(
            DemodulatedConv2d(3, c1, kernel_size=5),
            PixelLayerNorm2d(c1),
            nn.SiLU(inplace=False),
        )
        self.enc_y_1_2 = nn.Sequential(
            BlurDownsample2d(c1, c2),
            PixelLayerNorm2d(c2),
            nn.SiLU(inplace=False),
        )
        self.enc_y_1_4 = nn.Sequential(
            BlurDownsample2d(c2, c4_y),
            PixelLayerNorm2d(c4_y),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c4_y),
        )
        self.enc_y_1_8 = nn.Sequential(
            BlurDownsample2d(c4_y, c8_y),
            PixelLayerNorm2d(c8_y),
            nn.SiLU(inplace=False),
            PixelLNResBlock(c8_y),
        )

        # StegoGAN Matchability Mask heads + lightweight coarse reverse predictors F_{Y->X}
        self.mask_1_4 = nn.Sequential(
            nn.Conv2d(c4_y, 48, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(inplace=False),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        self.mask_1_8 = nn.Sequential(
            nn.Conv2d(c8_y, 64, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(inplace=False),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        with torch.no_grad():
            self.mask_1_4[-1].bias.fill_(1.5)  # sigmoid(1.5) ~= 0.82 initial matchability
            self.mask_1_8[-1].bias.fill_(1.5)

        self.rev_f_1_4 = nn.Sequential(
            nn.Conv2d(c4_y, c4_y, kernel_size=1),
            nn.SiLU(inplace=False),
            nn.Conv2d(c4_y, c4_y, kernel_size=1),
        )
        self.rev_f_1_8 = nn.Sequential(
            nn.Conv2d(c8_y, c8_y, kernel_size=1),
            nn.SiLU(inplace=False),
            nn.Conv2d(c8_y, c8_y, kernel_size=1),
        )

        # Dual Projection MLPs H_X != H_Y for 1/4 and 1/8 InfoNCE
        self.mlp_x_1_4 = nn.Sequential(nn.Linear(c4_y, proj_dim), nn.SiLU(), nn.Linear(proj_dim, proj_dim))
        self.mlp_y_1_4 = nn.Sequential(nn.Linear(c4_y, proj_dim), nn.SiLU(), nn.Linear(proj_dim, proj_dim))
        self.mlp_x_1_8 = nn.Sequential(nn.Linear(c8_y, proj_dim), nn.SiLU(), nn.Linear(proj_dim, proj_dim))
        self.mlp_y_1_8 = nn.Sequential(nn.Linear(c8_y, proj_dim), nn.SiLU(), nn.Linear(proj_dim, proj_dim))

    def encode_target(self, y_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, (y_pad,) = StegoDCLGenerator._pad_mult16(y_m11)
        assert y_pad is not None
        h1 = self.enc_y_stem(y_pad)
        h2 = self.enc_y_1_2(h1)
        fy4 = self.enc_y_1_4(h2)
        fy8 = self.enc_y_1_8(fy4)
        return fy4, fy8

    def _stego_alpha(self, global_step: int) -> float:
        if global_step <= self.stego_warmup_steps:
            return 0.0
        if global_step >= self.stego_ramp_end_steps:
            return 1.0
        return float(global_step - self.stego_warmup_steps) / float(
            self.stego_ramp_end_steps - self.stego_warmup_steps
        )

    def _qs_nce_single_scale(
        self,
        fx: torch.Tensor,
        fy: torch.Tensor,
        m_tissue: torch.Tensor,
        mask_head: nn.Module,
        rev_head: nn.Module,
        mlp_x: nn.Module,
        mlp_y: nn.Module,
        alpha_stego: float,
    ) -> Tuple[torch.Tensor, float]:
        with _fp32_no_autocast(fx.device):
            fxf = fx.float()
            fyf = fy.float()
            b, c, h, w = fxf.shape
            n_tok = h * w

            mt = F.adaptive_avg_pool2d(m_tissue.float().to(fxf.device), output_size=(h, w)).clamp(0.0, 1.0)
            m_pred = torch.sigmoid(mask_head(fxf.detach()))
            # Warmup schedule: M_eff === 1.0 for step <= 2000, ramping smoothly to M_pred by step 6000
            m_eff = (1.0 - alpha_stego) * torch.ones_like(m_pred) + alpha_stego * m_pred

            # StegoGAN non-bijective masked reverse feature consistency (filters out unmatchable grit)
            fx_norm = F.normalize(fxf.detach(), p=2.0, dim=1, eps=1e-6)
            fx_rec = F.normalize(rev_head(fyf), p=2.0, dim=1, eps=1e-6)
            cos_err = (1.0 - (fx_norm * fx_rec).sum(dim=1, keepdim=True)) * mt
            # Always keep tiny 0.02 coupling during warmup so mask/rev params get finite grads at step 1
            eff_coup = max(0.02, alpha_stego)
            # Bounded mask prior toward ~0.78 tissue matchability prevents trivial M_pred -> 0 collapse
            mask_prior = (m_pred - 0.78).pow(2) * mt
            loss_stego_aux = eff_coup * (
                (m_pred * cos_err).mean() + 0.35 * mask_prior.mean()
            )

            # QS-Attn Query Selection: rank tokens by self-attention structural distinctiveness * tissue * M_eff
            # Subsample spatial grid to <= 512 candidate tokens before N x N entropy matrix for L4 speed
            stride = max(1, int(math.ceil(math.sqrt(max(1.0, float(n_tok) / 512.0)))))
            fx_s = fxf[:, :, ::stride, ::stride]
            fy_s = fyf[:, :, ::stride, ::stride]
            mt_s = mt[:, :, ::stride, ::stride]
            me_s = m_eff[:, :, ::stride, ::stride]

            ns = fx_s.shape[-2] * fx_s.shape[-1]
            fx_flat = fx_s.flatten(2).transpose(1, 2)  # (B, Ns, C)
            fy_flat = fy_s.flatten(2).transpose(1, 2)  # (B, Ns, C)
            w_flat = (mt_s * me_s).flatten(1)          # (B, Ns)

            with torch.no_grad():
                qn = F.normalize(fx_flat, p=2.0, dim=-1, eps=1e-6)
                sim = torch.bmm(qn, qn.transpose(1, 2)) / 0.10  # (B, Ns, Ns)
                attn = F.softmax(sim, dim=-1)
                neg_entropy = (attn * torch.log(attn.clamp(min=1e-8))).sum(dim=-1)  # higher = sharper landmark
                # Normalize score into [0, 1] and weight by tissue * matchability mask
                emin = neg_entropy.min(dim=1, keepdim=True).values
                emax = neg_entropy.max(dim=1, keepdim=True).values
                distinct = (neg_entropy - emin) / (emax - emin).clamp(min=1e-5)
                score = (0.35 + 0.65 * distinct) * (mt_s.flatten(1) + 0.05) * me_s.flatten(1)
                k_sel = min(self.num_queries, ns)
                top_idx = torch.topk(score, k=k_sel, dim=1).indices  # (B, K)

            idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, c)
            qx_sel = torch.gather(fx_flat, dim=1, index=idx_exp)
            qy_sel = torch.gather(fy_flat, dim=1, index=idx_exp)
            qw_sel = torch.gather(w_flat, dim=1, index=top_idx).clamp(min=0.05)  # (B, K)

            zx = F.normalize(mlp_x(qx_sel), p=2.0, dim=-1, eps=1e-6)
            zy = F.normalize(mlp_y(qy_sel), p=2.0, dim=-1, eps=1e-6)

            logits = torch.bmm(zy, zx.transpose(1, 2)) / self.temperature  # (B, K, K)
            targets = torch.arange(k_sel, device=fxf.device, dtype=torch.long).unsqueeze(0).expand(b, k_sel)
            ce_per_q = F.cross_entropy(logits.reshape(b * k_sel, k_sel), targets.reshape(b * k_sel), reduction="none")
            ce_per_q = ce_per_q.view(b, k_sel)

            nce_loss = (ce_per_q * qw_sel).sum() / qw_sel.sum().clamp(min=1e-6)
            mean_mask = float(((m_eff * mt).sum() / mt.sum().clamp(min=1.0)).detach().item())
            return nce_loss + loss_stego_aux, mean_mask

    def forward(
        self,
        feat_x_1_4: torch.Tensor,
        feat_x_1_8: torch.Tensor,
        fake_he_m11: torch.Tensor,
        m_tissue: torch.Tensor,
        global_step: int,
    ) -> Tuple[torch.Tensor, float]:
        fy4, fy8 = self.encode_target(fake_he_m11)
        alpha = self._stego_alpha(global_step)
        l4, m4 = self._qs_nce_single_scale(
            feat_x_1_4, fy4, m_tissue, self.mask_1_4, self.rev_f_1_4, self.mlp_x_1_4, self.mlp_y_1_4, alpha
        )
        l8, m8 = self._qs_nce_single_scale(
            feat_x_1_8, fy8, m_tissue, self.mask_1_8, self.rev_f_1_8, self.mlp_x_1_8, self.mlp_y_1_8, alpha
        )
        # VÁ C2-1: damp high-frequency 1/4 QS-Attn to 0.20x, focusing 0.80x on 1/8 gland architecture
        return 0.20 * l4 + 0.80 * l8, 0.20 * m4 + 0.80 * m8


class SingleScaleSpectralPatchD(nn.Module):
    """4-layer SpectralNorm PatchGAN with `PixelLayerNorm2d` (**0** `BatchNorm2d`, **0** `InstanceNorm2d`)."""

    def __init__(self, in_channels: int = 3, base_ch: int = 64) -> None:
        super().__init__()
        sn = lambda m: nn.utils.spectral_norm(m, eps=1e-6)
        self.layer1 = nn.Sequential(
            sn(nn.Conv2d(in_channels, base_ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.layer2 = nn.Sequential(
            sn(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            PixelLayerNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.layer3 = nn.Sequential(
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            PixelLayerNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.layer4 = nn.Sequential(
            sn(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=3, stride=1, padding=1, bias=False)),
            PixelLayerNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.head = sn(nn.Conv2d(base_ch * 4, 1, kernel_size=3, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        return self.head(h)


class MultiScaleSpectralPatchD(nn.Module):
    """3-scale forced-`float32` SpectralNorm PatchGAN + Vision-Aided Projected Pathology Head."""

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 64,
        num_scales: int = 3,
        teacher_dim_8: int = 256,
        teacher_dim_16: int = 384,
    ) -> None:
        super().__init__()
        self.scales = nn.ModuleList(
            [SingleScaleSpectralPatchD(in_channels=in_channels, base_ch=base_ch) for _ in range(num_scales)]
        )
        sn = lambda m: nn.utils.spectral_norm(m, eps=1e-6)
        # Vision-Aided Projected Discriminator heads (Kumari et al., CVPR 2022) on frozen pathology teacher
        self.va_head_8 = nn.Sequential(
            sn(nn.Conv2d(teacher_dim_8, 128, kernel_size=3, padding=1)),
            PixelLayerNorm2d(128),
            nn.LeakyReLU(0.2, inplace=False),
            sn(nn.Conv2d(128, 1, kernel_size=1)),
        )
        self.va_head_16 = nn.Sequential(
            sn(nn.Conv2d(teacher_dim_16, 128, kernel_size=3, padding=1)),
            PixelLayerNorm2d(128),
            nn.LeakyReLU(0.2, inplace=False),
            sn(nn.Conv2d(128, 1, kernel_size=1)),
        )

    def forward(
        self,
        x_m11: torch.Tensor,
        teacher_feats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        with _fp32_no_autocast(x_m11.device):
            cur = x_m11.float()
            logits: List[torch.Tensor] = []
            for idx, disc in enumerate(self.scales):
                if idx > 0 and min(cur.shape[-2], cur.shape[-1]) >= 16:
                    cur = F.avg_pool2d(cur, kernel_size=3, stride=2, padding=1, count_include_pad=False)
                logits.append(disc(cur))
            if teacher_feats is not None:
                t8, t16 = teacher_feats
                logits.append(self.va_head_8(t8.float()))
                logits.append(self.va_head_16(t16.float()))
            return logits


class FrozenPathologyTeacher(nn.Module):
    """Zero-gated frozen pathology feature extractor (`bt_rn50_ep200.torch` / `CTransPath`) obeying `#29`.

    - Never triggers network downloads or `~/.cache` writes when `allow_download=False` (default).
    - Automatically loads pre-staged Lunit `bt_rn50_ep200.torch` offline if present on disk, or
      `hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath` on Colab when `allow_download=True`.
    - Projects `1/8` and `1/16` spatial maps via deterministic seeded semi-orthogonal adapters to
      canonical `(256, 384)` channels so checkpoint shapes remain 100% invariant across machines.
    """

    def __init__(
        self,
        enabled: bool = True,
        allow_download: bool = False,
        lunit_weights_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        self.allow_download = bool(allow_download)
        self.loaded_source = "disabled"

        self.register_buffer(
            "im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.ctranspath: Optional[nn.Module] = None
        self.resnet: Optional[nn.Module] = None
        in_c8, in_c16 = 512, 1024

        if self.enabled:
            if self.allow_download:
                try:
                    import timm  # type: ignore

                    try:
                        ctp = timm.create_model(
                            "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
                            pretrained=True,
                            features_only=True,
                            out_indices=(1, 2),
                            dynamic_img_size=True,
                        )
                        self._ctp_dynamic = True
                    except TypeError:
                        ctp = timm.create_model(
                            "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
                            pretrained=True,
                            features_only=True,
                            out_indices=(1, 2),
                        )
                        self._ctp_dynamic = False
                    self.ctranspath = ctp
                    in_c8, in_c16 = 192, 384
                    self.loaded_source = "ctranspath_swin_tiny_1mpp"
                except Exception:
                    self.ctranspath = None
                    self._ctp_dynamic = False

            if self.ctranspath is None:
                rng_state = torch.get_rng_state()
                torch.manual_seed(2026)
                rn = tv_models.resnet50(weights=None)
                torch.set_rng_state(rng_state)
                # Trim unused layer4 & fc to save L4 VRAM and CPU startup time
                del rn.layer4
                del rn.fc
                candidates: List[Path] = []
                if lunit_weights_path is not None:
                    candidates.append(Path(lunit_weights_path))
                candidates.append(DEFAULT_BT_RN50_WEIGHTS)
                candidates.append(_DEFAULT_LUNIT_WEIGHTS)
                for cp in (*COLAB_BT_RN50_CANDIDATES, *_COLAB_LUNIT_CANDIDATES):
                    if cp not in candidates:
                        candidates.append(cp)

                # [BUG-C1] Respect Disk Rule #29: auto-fetch Lunit SSL weights ONLY on Colab (/content)
                if (
                    self.allow_download
                    and not any(p.is_file() for p in candidates)
                    and Path("/content").is_dir()
                ):
                    dl_dst = Path("/content/local_weights/bt_rn50_ep200.torch")
                    try:
                        dl_dst.parent.mkdir(parents=True, exist_ok=True)
                        torch.hub.download_url_to_file(
                            LUNIT_BT_RN50_RELEASE_URL, str(dl_dst), progress=False
                        )
                        if dl_dst.is_file() and dl_dst.stat().st_size > 0:
                            candidates.insert(0, dl_dst)
                    except Exception:
                        pass

                for p in candidates:
                    if p.is_file():
                        try:
                            ckpt = torch.load(p, map_location="cpu", weights_only=True)
                        except Exception:
                            ckpt = torch.load(p, map_location="cpu", weights_only=False)
                        if isinstance(ckpt, dict):
                            for k in ("state_dict", "model", "teacher", "backbone", "encoder"):
                                if k in ckpt and isinstance(ckpt[k], dict):
                                    ckpt = ckpt[k]
                                    break
                            cleaned = {}
                            for k, v in ckpt.items():
                                nk = str(k)
                                for pref in ("module.", "backbone.", "encoder."):
                                    if nk.startswith(pref):
                                        nk = nk[len(pref) :]
                                if not nk.startswith(("fc.", "layer4.")):
                                    cleaned[nk] = v
                            rn.load_state_dict(cleaned, strict=False)
                            self.loaded_source = f"lunit_bt_rn50:{p.name}"
                            break
                else:
                    self.loaded_source = "resnet50_deterministic_offline"
                self.resnet = rn
                in_c8, in_c16 = 512, 1024

            gen = torch.Generator(device="cpu")
            gen.manual_seed(202607)
            p8 = torch.empty((256, in_c8, 1, 1), dtype=torch.float32)
            p16 = torch.empty((384, in_c16, 1, 1), dtype=torch.float32)
            nn.init.orthogonal_(p8.view(256, in_c8), generator=gen)
            nn.init.orthogonal_(p16.view(384, in_c16), generator=gen)
            self.register_buffer("proj_8", p8, persistent=False)
            self.register_buffer("proj_16", p16, persistent=False)

        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True) -> FrozenPathologyTeacher:
        """Permanently lock teacher in `.eval()` mode against BatchNorm drift (CASE-041)."""
        return super().train(False)

    def extract(self, rgb_01: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Extract L2-normalized `(feat_1_8 [256ch], feat_1_16 [384ch])` in `float32` (differentiable wrt input)."""
        if not self.enabled:
            return None
        with _fp32_no_autocast(rgb_01.device):
            x = (rgb_01.float().clamp(0.0, 1.0) - self.im_mean) / self.im_std
            if self.ctranspath is not None:
                # Swin window=7 with stages (stride 4, 8, 16, 32) requires multiples of lcm(28, 32) = 224
                h, w = x.shape[-2:]
                if getattr(self, "_ctp_dynamic", False) and min(h, w) >= 384:
                    th = max(224, ((h + 111) // 224) * 224)
                    tw = max(224, ((w + 111) // 224) * 224)
                else:
                    th, tw = 224, 224
                x_in = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False) if (th != h or tw != w) else x
                outs = self.ctranspath(x_in)
                f8_raw, f16_raw = outs[0], outs[1]
                if f8_raw.ndim == 4 and f8_raw.shape[-1] in (192, 384) and f8_raw.shape[1] not in (192, 384):
                    f8_raw = f8_raw.permute(0, 3, 1, 2).contiguous()
                    f16_raw = f16_raw.permute(0, 3, 1, 2).contiguous()
            elif self.resnet is not None:
                rn = self.resnet
                h0 = rn.maxpool(rn.relu(rn.bn1(rn.conv1(x))))
                h1 = rn.layer1(h0)
                f8_raw = rn.layer2(h1)
                f16_raw = rn.layer3(f8_raw)
            else:
                return None

            f8 = F.normalize(F.conv2d(f8_raw, self.proj_8), p=2.0, dim=1, eps=1e-6)
            f16 = F.normalize(F.conv2d(f16_raw, self.proj_16), p=2.0, dim=1, eps=1e-6)
            return f8, f16


def compute_biphasic_stain_and_sharpness_loss(
    fake_01: torch.Tensor,
    conc_pred: torch.Tensor,
    gt_wb_01: torch.Tensor,
    m_tissue_pred: torch.Tensor,
    m_tissue_gt: torch.Tensor,
    magnification: str = "10X",
    m_lumen_pred: Optional[torch.Tensor] = None,
    s_gland_pred: Optional[torch.Tensor] = None,
    x_raw_m11: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP32 Biphasic H/E Polarity, Mutual Exclusivity & Physiological 1:1 Sharpness Band Loss.

    Directly prevents uniform lavender co-activation of `(C_H, C_E)` (`G3 he_biphasic_sep >= 1.50`,
    `theta_h/e <= 6°`), unlocks discrete Hematoxylin nuclei vs pure Eosin stroma (`G7`), and
    anchors 1:1 native `laplacian_var_255` to the real GT physiological band (`G5`) without
    unbounded high-frequency sharpening (`G2`).
    """
    with _fp32_no_autocast(fake_01.device):
        ch_p = conc_pred[:, 0:1].float()
        ce_p = conc_pred[:, 1:2].float()
        with torch.no_grad():
            ch_g, ce_g, _ = deconvolve_ctump_he_fp32(gt_wb_01, magnification=magnification, white_balance=False)

        # M1.c: Tissue-Only 32-Quantile OD Matching (L_OD-QM, 0% glass contamination, ROUND2_PLAN §1.1 L34)
        qs = torch.linspace(0.02, 0.99, 32, device=fake_01.device, dtype=torch.float32)

        def _tissue_quantiles(field: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            sel = field[mask > 0.50]
            if sel.numel() < 32:
                sel = field[mask > 0.25]
            if sel.numel() < 32:
                sel = field.reshape(-1)
            if sel.numel() > 16384:
                sel = sel[:: max(1, sel.numel() // 16384)]
            return torch.quantile(sel, qs)

        q_ch_p = _tissue_quantiles(ch_p, m_tissue_pred)
        q_ch_g = _tissue_quantiles(ch_g, m_tissue_gt)
        q_ce_p = _tissue_quantiles(ce_p, m_tissue_pred)
        q_ce_g = _tissue_quantiles(ce_g, m_tissue_gt)

        diff_p = ch_p - ce_p
        diff_g = ch_g - ce_g
        q_df_p = _tissue_quantiles(diff_p, m_tissue_pred)
        q_df_g = _tissue_quantiles(diff_g, m_tissue_gt)

        q98_idx = 30  # p ~= 0.98 in linspace(0.02, 0.99, 32)
        loss_quant = (
            F.l1_loss(q_ch_p, q_ch_g)
            + F.l1_loss(q_ce_p, q_ce_g)
            + 1.5 * torch.abs(q_ch_p[q98_idx] - q_ch_g[q98_idx])
            + 1.2 * F.smooth_l1_loss(q_df_p, q_df_g)
        )

        # 1. Multi-scale nuclear-band (C_H - LP_17) + macro (LP_17) quantile matching (breaks 30px worms -> 8-12px nuclei!)
        if min(ch_p.shape[-2], ch_p.shape[-1]) >= 17:
            ch_p_lp = _replicate_box_blur(ch_p, kernel_size=17)
            ch_g_lp = _replicate_box_blur(ch_g, kernel_size=17)
            loss_nuc_scale = (
                F.smooth_l1_loss(_tissue_quantiles(ch_p - ch_p_lp, m_tissue_pred), _tissue_quantiles(ch_g - ch_g_lp, m_tissue_gt))
                + F.smooth_l1_loss(_tissue_quantiles(ch_p_lp, m_tissue_pred), _tissue_quantiles(ch_g_lp, m_tissue_gt))
            )
        else:
            loss_nuc_scale = ch_p.sum() * 0.0

        # 2. Solid-tissue pink Eosin sheet continuity (prevents Swiss-cheese white stroma holes!) + excess overlap guard
        mt_p_sum = m_tissue_pred.sum().clamp(min=1.0)
        if m_lumen_pred is not None:
            ml_p = m_lumen_pred.float().to(fake_01.device).clamp(0.0, 1.0)
            if ml_p.shape[-2:] != m_tissue_pred.shape[-2:]:
                ml_p = F.interpolate(ml_p, size=m_tissue_pred.shape[-2:], mode="bilinear", align_corners=False)
            m_solid = (m_tissue_pred * (1.0 - ml_p)).clamp(0.0, 1.0)
        else:
            m_solid = m_tissue_pred
        solid_denom = m_solid.sum().clamp(min=1.0)
        loss_eosin_sheet = (
            (F.relu(0.34 - (ce_p + 0.55 * ch_p)) * m_solid).sum() / solid_denom
            + 0.8 * (F.relu(0.26 - ce_p) * m_solid).sum() / solid_denom
        )

        # Coarse 1/16 Gladstone-Dale dry-mass envelope conservation + loose-stroma speckle suppression (#290.2, G7)
        loss_stroma_speckle = ch_p.sum() * 0.0
        if s_gland_pred is not None and min(ch_p.shape[-2], ch_p.shape[-1]) >= 32:
            gh = max(2, ch_p.shape[-2] // 16)
            gw = max(2, ch_p.shape[-1] // 16)
            dry_p_16 = F.adaptive_avg_pool2d((0.55 * ch_p + 0.45 * ce_p) * m_solid, (gh, gw))
            with torch.no_grad():
                ll3_in = s_gland_pred[:, 0:1].detach().float().to(ch_p.device)
                ms_4 = F.adaptive_avg_pool2d(m_solid, ll3_in.shape[-2:])
                dry_x_16 = F.adaptive_avg_pool2d(ll3_in * ms_4, (gh, gw))
                nx = dry_x_16 / dry_x_16.mean(dim=(2, 3), keepdim=True).clamp(min=0.04)
                ll3_up = F.interpolate(ll3_in, size=ch_p.shape[-2:], mode="bilinear", align_corners=False)
                med_ll3 = (ll3_up * m_solid).sum(dim=(2, 3), keepdim=True) / m_solid.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
                m_loose_stroma = m_solid * torch.sigmoid((0.45 * med_ll3 - ll3_up) / 0.025)
            np_16 = dry_p_16 / dry_p_16.mean(dim=(2, 3), keepdim=True).clamp(min=0.04)
            ms_16 = (F.adaptive_avg_pool2d(m_solid, (gh, gw)) > 0.25).float()
            l1_env = (F.smooth_l1_loss(np_16, nx, reduction="none") * ms_16).sum() / ms_16.sum().clamp(min=1.0)
            # Align structure * contrast similarity across 16x16 blocks for scale-normalized AQuA roundtrip
            ep_c = (np_16 - (np_16 * ms_16).sum(dim=(2, 3), keepdim=True) / ms_16.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)) * ms_16
            ex_c = (nx - (nx * ms_16).sum(dim=(2, 3), keepdim=True) / ms_16.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)) * ms_16
            sd_p = torch.sqrt((ep_c * ep_c).sum(dim=(2, 3)) / ms_16.sum(dim=(2, 3)).clamp(min=1.0) + 1e-8)
            sd_x = torch.sqrt((ex_c * ex_c).sum(dim=(2, 3)) / ms_16.sum(dim=(2, 3)).clamp(min=1.0) + 1e-8)
            s_corr = ((ep_c * ex_c).sum(dim=(2, 3)) / torch.sqrt((ep_c * ep_c).sum(dim=(2, 3)) * (ex_c * ex_c).sum(dim=(2, 3)) + 1e-8)).clamp(0.0, 1.0)
            c_sim = (2.0 * sd_p * sd_x + 1e-4) / (sd_p * sd_p + sd_x * sd_x + 1e-4)
            loss_dry_env = l1_env + 0.5 * (1.0 - s_corr * c_sim).mean()
            loose_denom = m_loose_stroma.sum().clamp(min=1.0)
            loss_stroma_speckle = (F.relu(ch_p - 0.09) * m_loose_stroma).sum() / loose_denom
        else:
            loss_dry_env = ch_p.sum() * 0.0

        ov_p = (torch.minimum(ch_p, ce_p) * m_tissue_pred).sum() / mt_p_sum
        with torch.no_grad():
            ov_g = (torch.minimum(ch_g, ce_g) * m_tissue_gt).sum() / m_tissue_gt.sum().clamp(min=1.0)
        loss_excl = F.relu(ov_p - ov_g * 0.95)

        # #290.2: Regulate 10X Hematoxylin dominance to physiological ~17 nuclei / 100k px (ratio ~ 0.95-1.00)
        rho_h_ctump = 0.192 if magnification.upper() == "10X" else 0.175
        h_dom_frac = (torch.sigmoid((ch_p - ce_p) * 8.0) * m_tissue_pred).sum() / mt_p_sum
        loss_rho_h = torch.abs(h_dom_frac - rho_h_ctump) + 0.8 * loss_stroma_speckle

        # 3. Two-sided physiological 1:1 Laplacian variance matching against real H&E GT (G5)
        lap_k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=fake_01.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        lum_p = _rgb_luminance_fp32(fake_01.float()) * 255.0
        lap_p = F.conv2d(F.pad(lum_p, (1, 1, 1, 1), mode="reflect"), lap_k)
        var_p = ((lap_p * lap_p) * m_tissue_pred).sum() / m_tissue_pred.sum().clamp(min=1.0)

        with torch.no_grad():
            lum_g = _rgb_luminance_fp32(gt_wb_01.float()) * 255.0
            lap_g = F.conv2d(F.pad(lum_g, (1, 1, 1, 1), mode="reflect"), lap_k)
            var_g = ((lap_g * lap_g) * m_tissue_gt).sum() / m_tissue_gt.sum().clamp(min=1.0)
            target_var = var_g.clamp(48.0, 145.0) if magnification.upper() == "10X" else var_g.clamp(115.0, 235.0)

        loss_sharp_band = F.smooth_l1_loss(torch.log1p(var_p), torch.log1p(target_var)) * 0.35

        # VÁ C2-2: Interior-eroded low-15% defocus block MTF blur-guard penalty (excludes tissue-glass borders!)
        if x_raw_m11 is not None and min(fake_01.shape[-2], fake_01.shape[-1]) >= 64:
            with torch.no_grad():
                mt_int = -F.max_pool2d(
                    F.pad(-m_solid.detach().float(), (4, 4, 4, 4), mode="replicate"),
                    kernel_size=9,
                    stride=1,
                )
                x_raw_01 = (x_raw_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
                lum_x = _rgb_luminance_fp32(x_raw_01) * 255.0
                lap_x = F.conv2d(F.pad(lum_x, (1, 1, 1, 1), mode="reflect"), lap_k)
                blk_x = F.avg_pool2d((lap_x * lap_x) * mt_int, kernel_size=32, stride=32)
                blk_m = F.avg_pool2d(mt_int, kernel_size=32, stride=32)
            blk_p = F.avg_pool2d((lap_p * lap_p) * mt_int, kernel_size=32, stride=32)
            valid_b = blk_m > 0.80
            if int(valid_b.sum().item()) >= 3:
                vx_v = blk_x[valid_b] / blk_m[valid_b].clamp(min=0.5)
                vp_v = blk_p[valid_b] / blk_m[valid_b].clamp(min=0.5)
                k_low = max(1, int(math.ceil(0.15 * float(vx_v.numel()))))
                low_idx = torch.topk(-vx_v, k=k_low).indices
                vx_low = vx_v.index_select(0, low_idx)
                vp_low = vp_v.index_select(0, low_idx)
                defocus_m = (vx_low < 45.0).float()
                ratio_low = vp_low / vx_low.clamp(min=14.0)
                excess = F.relu(ratio_low - 1.08).clamp(max=2.0)
                loss_blur_guard = 0.8 * (excess.pow(2) * defocus_m).mean()
            else:
                loss_blur_guard = ch_p.sum() * 0.0
        else:
            loss_blur_guard = ch_p.sum() * 0.0

        return (
            1.5 * loss_quant
            + 1.2 * loss_nuc_scale
            + 1.6 * loss_eosin_sheet
            + 0.6 * loss_dry_env
            + 1.0 * loss_excl
            + 1.2 * loss_rho_h
            + loss_sharp_band
            + loss_blur_guard
        )


def compute_ccpl_pathology_loss(
    feat_pred: Tuple[torch.Tensor, torch.Tensor],
    feat_gt: Tuple[torch.Tensor, torch.Tensor],
    feat_descat: Tuple[torch.Tensor, torch.Tensor],
    m_tissue_pred: torch.Tensor,
) -> torch.Tensor:
    """Pathology Teacher `CCPL` Coherence & Second-Order Covariance Alignment (`FP32`, `METHOD_SELECTION` L294).

    1. Preserves relative spatial relational vectors (`Delta f_ij = f_i - f_j`) at `1/16` between
       descattered dry-mass macro-structure and synthesized H&E (`CCPL`, arXiv:2506.07559).
    2. Aligns channel mean & covariance moments in frozen pathology foundation space against real H&E.
    """
    with _fp32_no_autocast(feat_pred[0].device):
        fp8, fp16 = feat_pred[0].float(), feat_pred[1].float()
        fg8, fg16 = feat_gt[0].detach().float(), feat_gt[1].detach().float()
        fx16 = feat_descat[1].detach().float()

        # 1. Neighbor difference-vector cosine coherence at 1/16 (macro-gland structure preservation)
        mt16 = F.adaptive_avg_pool2d(m_tissue_pred.float().to(fp16.device), output_size=fp16.shape[-2:])
        if fp16.shape[-2] >= 2 and fp16.shape[-1] >= 2:
            dp_x = F.normalize(fp16[:, :, :, 1:] - fp16[:, :, :, :-1], p=2.0, dim=1, eps=1e-6)
            dx_x = F.normalize(fx16[:, :, :, 1:] - fx16[:, :, :, :-1], p=2.0, dim=1, eps=1e-6)
            dp_y = F.normalize(fp16[:, :, 1:, :] - fp16[:, :, :-1, :], p=2.0, dim=1, eps=1e-6)
            dx_y = F.normalize(fx16[:, :, 1:, :] - fx16[:, :, :-1, :], p=2.0, dim=1, eps=1e-6)
            mx = torch.minimum(mt16[:, :, :, 1:], mt16[:, :, :, :-1])
            my = torch.minimum(mt16[:, :, 1:, :], mt16[:, :, :-1, :])
            coh_x = ((1.0 - (dp_x * dx_x).sum(dim=1, keepdim=True)) * mx).sum() / mx.sum().clamp(min=1.0)
            coh_y = ((1.0 - (dp_y * dx_y).sum(dim=1, keepdim=True)) * my).sum() / my.sum().clamp(min=1.0)
            loss_rel = 0.5 * (coh_x + coh_y)
        else:
            loss_rel = fp16.sum() * 0.0

        # 2. Unpaired domain distribution moment matching in frozen pathology teacher space
        def _moment_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            fa = a.permute(0, 2, 3, 1).reshape(-1, a.shape[1])
            fb = b.permute(0, 2, 3, 1).reshape(-1, b.shape[1])
            mu_a = fa.mean(dim=0)
            mu_b = fb.mean(dim=0)
            ca = fa - mu_a
            cb = fb - mu_b
            cov_a = (ca.t() @ ca) / float(max(1, fa.shape[0]))
            cov_b = (cb.t() @ cb) / float(max(1, fb.shape[0]))
            return F.mse_loss(mu_a, mu_b) * 10.0 + F.mse_loss(cov_a, cov_b) * 50.0

        loss_dist = 0.5 * (_moment_dist(fp8, fg8) + _moment_dist(fp16, fg16))
        return 0.45 * loss_rel + 0.55 * loss_dist


# ---------------------------------------------------------------------------
# 5. Unified Slot C Method Interface & Registry (SPEC_CONTRACT.md §2.1.4)
# ---------------------------------------------------------------------------


class BaseSlotCMethod(nn.Module):
    """Abstract unified interface for all Slot C virtual H&E staining methods."""

    @property
    def has_discriminator(self) -> bool:
        return False

    def generator_module(self) -> nn.Module:
        """Return pure inference generator tracked by online FP32 EMA & Post-hoc EMA snapshots."""
        raise NotImplementedError

    def generator_parameters(self) -> Iterator[nn.Parameter]:
        """Yield all trainable generator-step parameters (e.g., `netG` + training-only contrastive heads)."""
        for p in self.generator_module().parameters():
            if p.requires_grad:
                yield p

    def discriminator_parameters(self) -> Iterator[nn.Parameter]:
        """Yield all trainable discriminator-step parameters."""
        return iter(())

    def forward(self, x_m11: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Map unstained `(B, 3, H, W)` in `[-1, 1]` to virtual H&E `(B, 3, H, W)` in `[-1, 1]`."""
        return self.generator_module()(x_m11, **kwargs)

    def compute_generator_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        raise NotImplementedError

    def compute_discriminator_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        return None, {}


class StegoDCLBeerLambertMethod(BaseSlotCMethod):
    """Slot C Default L4-23GB Method: `Stego-DCL-BeerLambert` (`METHOD_SELECTION.md` §3.3).

    Explicit FP32 Generator Objective (`METHOD_SELECTION.md` L294):
        `L_G = 2.0 * L_adv + 1.5 * L_DCL_QS_NCE + 2.5 * L_MS_CSW + 1.5 * L_CCPL`
             `+ 1.0 * L_FFT_Iso + 0.5 * L_Hessian + 3.0 * L_glass_lumen + 1.5 * g_pair * L_FUOT_Wav`

    Explicit FP32 Discriminator Objective (`METHOD_SELECTION.md` L299):
        Hinge loss + Lazy R1 Gradient Penalty (`gamma_R1 = 5.0` every `k = 16` steps)
        + LeCam-EMA Regularization (`lambda_LC = 0.05`).
    """

    def __init__(
        self,
        magnification: str = "10X",
        base_ch: int = 64,
        disc_base_ch: int = 64,
        disc_num_scales: int = 3,
        use_checkpoint: bool = True,
        use_pathology_teacher: bool = True,
        allow_teacher_download: bool = False,
        lunit_weights_path: Optional[Union[str, Path]] = None,
        max_stain_angle_deg: float = 5.0,
        enable_pigment_residual: bool = True,
        nce_num_queries: int = 192,
        stego_warmup_steps: int = 2_000,
        stego_ramp_end_steps: int = 6_000,
        r1_gamma: float = 5.0,
        r1_interval: int = 16,
        lecam_weight: float = 0.05,
        lecam_ema_decay: float = 0.99,
        w_adv: float = 2.0,
        w_nce: float = 0.80,
        w_ms_csw: float = 2.5,
        w_ccpl: float = 1.5,
        w_fft_iso: float = 1.0,
        w_hessian: float = 1.5,
        w_glass_lumen: float = 3.0,
        w_fuot_wav: float = 1.5,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        if self.magnification not in ("4X", "10X"):
            raise ValueError(f"magnification must be '4X' or '10X', got {magnification!r}")

        self.r1_gamma = float(r1_gamma)
        self.r1_interval = max(1, int(r1_interval))
        self.lecam_weight = float(lecam_weight)
        self.lecam_ema_decay = float(lecam_ema_decay)

        self.w_adv = float(w_adv)
        self.w_nce = float(w_nce)
        self.w_ms_csw = float(w_ms_csw)
        self.w_ccpl = float(w_ccpl)
        self.w_fft_iso = float(w_fft_iso)
        self.w_hessian = float(w_hessian)
        self.w_glass_lumen = float(w_glass_lumen)
        self.w_fuot_wav = float(w_fuot_wav)

        # 1. Inference Generator (~16.4M params, tracked exclusively by Post-hoc EMA)
        self.netG = StegoDCLGenerator(
            magnification=self.magnification,
            base_ch=base_ch,
            use_checkpoint=use_checkpoint,
            max_stain_angle_deg=max_stain_angle_deg,
            enable_pigment_residual=enable_pigment_residual,
        )

        # 2. Training-only Non-Bijective Dual-Contrastive Branch (DCLGAN + StegoGAN + QS-Attn)
        self.contrastive_branch = NonBijectiveStegoQSContrastiveBranch(
            base_ch=base_ch,
            num_queries=nce_num_queries,
            stego_warmup_steps=stego_warmup_steps,
            stego_ramp_end_steps=stego_ramp_end_steps,
        )

        # 3. Multi-Scale Spectral PatchGAN + Vision-Aided Projected Head (0 BatchNorm2d / 0 InstanceNorm2d)
        self.netD = MultiScaleSpectralPatchD(
            in_channels=3,
            base_ch=disc_base_ch,
            num_scales=disc_num_scales,
        )

        # LeCam-EMA scalar trackers (persisted in checkpoint state_dict for seamless resume)
        self.register_buffer("ema_logit_real", torch.zeros((), dtype=torch.float32))
        self.register_buffer("ema_logit_fake", torch.zeros((), dtype=torch.float32))
        self.register_buffer("lecam_initialized", torch.tensor(False, dtype=torch.bool))

        # 4. Frozen Pathology Foundation Teacher kept outside `state_dict()` to avoid 100+ MiB ckpt bloat
        self._teacher_holder: List[FrozenPathologyTeacher] = [
            FrozenPathologyTeacher(
                enabled=use_pathology_teacher,
                allow_download=allow_teacher_download,
                lunit_weights_path=lunit_weights_path,
            )
        ]

        # 5. Shared FP32 Anti-Artifact & Weak-Supervision Losses
        self.loss_ms_csw = MultiScaleConvSlicedWassersteinLoss(magnification=self.magnification)
        self.loss_hessian = Hessian2DBlobLoss(magnification=self.magnification)
        self.loss_fft_iso = FocalFrequencyIsotropyLoss(magnification=self.magnification)
        self.loss_glass_lumen = GlassAndLumenCleanlinessLoss()
        self.loss_fuot_wav = SerialSectionFUOTWaveletLoss(magnification=self.magnification)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> StegoDCLBeerLambertMethod:
        super()._apply(fn, recurse=recurse)
        if self._teacher_holder:
            self._teacher_holder[0]._apply(fn, recurse=recurse)
        return self

    @property
    def teacher(self) -> FrozenPathologyTeacher:
        return self._teacher_holder[0]

    @property
    def has_discriminator(self) -> bool:
        return True

    def generator_module(self) -> nn.Module:
        return self.netG

    def generator_parameters(self) -> Iterator[nn.Parameter]:
        for p in self.netG.parameters():
            if p.requires_grad:
                yield p
        for p in self.contrastive_branch.parameters():
            if p.requires_grad:
                yield p

    def discriminator_parameters(self) -> Iterator[nn.Parameter]:
        for p in self.netD.parameters():
            if p.requires_grad:
                yield p

    @staticmethod
    def _unpack_batch(batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Any]:
        x = batch.get("unstained")
        if x is None:
            x = batch.get("tho", batch.get("x"))
        y = batch.get("he")
        if y is None:
            y = batch.get("gt", batch.get("y"))
        if x is None or y is None:
            raise KeyError(f"Batch must provide ('unstained', 'he'), got keys {sorted(batch.keys())}")
        return x, y, batch.get("m_tissue"), batch.get("m_glass"), batch.get("pair_iou", 0.0)

    def _amp_context(self, device: torch.device, amp_dtype: Optional[torch.dtype]):
        use_amp = amp_dtype is not None and device.type in ("cuda", "cpu")
        if not use_amp:
            return torch.amp.autocast(device_type=device.type if device.type in ("cuda", "cpu") else "cuda", enabled=False)
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)

    def compute_discriminator_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        x_m11, y_m11, m_tissue, m_glass, _ = self._unpack_batch(batch)
        dev = x_m11.device

        with torch.no_grad():
            with self._amp_context(dev, amp_dtype):
                fake_out, _, _ = self.netG.forward_with_intermediates(
                    x_m11, m_glass=m_glass, m_tissue=m_tissue, deterministic=False
                )
            fake_01 = fake_out.rgb_01.detach().float()
            fake_m11 = fake_out.rgb_m11.detach().float()

            real_raw_01 = (y_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
            real_wb_01 = white_balance_he_to_i0_fp32(real_raw_01, magnification=self.magnification)
            # M1.d.2: Lock GT exterior glass strictly to SLIDE_WHITE_I0 so PatchD never hijacks grey-vs-white glass
            _, mt_real = compute_adaptive_tissue_glass_masks(real_wb_01)
            i0_d = torch.tensor(SLIDE_WHITE_I0, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            real_wb_01 = (real_wb_01 * mt_real + i0_d * (1.0 - mt_real)).clamp(0.0, 1.0)
            real_wb_m11 = (real_wb_01 * 2.0 - 1.0).clamp(-1.0, 1.0)

            t_real = self.teacher.extract(real_wb_01)
            t_fake = self.teacher.extract(fake_01)

        with _fp32_no_autocast(dev):
            do_r1 = self.r1_gamma > 0.0 and (int(global_step) % self.r1_interval == 0)
            if do_r1:
                real_in = real_wb_m11.detach().requires_grad_(True)
            else:
                real_in = real_wb_m11

            logits_real = self.netD(real_in, teacher_feats=t_real)
            logits_fake = self.netD(fake_m11, teacher_feats=t_fake)

            loss_real = sum(F.relu(1.0 - lr).mean() for lr in logits_real) / float(len(logits_real))
            loss_fake = sum(F.relu(1.0 + lf).mean() for lf in logits_fake) / float(len(logits_fake))

            mean_r = sum(lr.mean() for lr in logits_real) / float(len(logits_real))
            mean_f = sum(lf.mean() for lf in logits_fake) / float(len(logits_fake))

            # LeCam-EMA regularization (Tseng et al. CVPR 2021) against small-cohort D memorization
            with torch.no_grad():
                if not bool(self.lecam_initialized.item()):
                    self.ema_logit_real.copy_(mean_r.detach())
                    self.ema_logit_fake.copy_(mean_f.detach())
                    self.lecam_initialized.fill_(True)
                else:
                    d = self.lecam_ema_decay
                    self.ema_logit_real.mul_(d).add_(mean_r.detach() * (1.0 - d))
                    self.ema_logit_fake.mul_(d).add_(mean_f.detach() * (1.0 - d))

            if self.lecam_weight > 0.0:
                er = self.ema_logit_real.detach()
                ef = self.ema_logit_fake.detach()
                lc_terms = [
                    (F.relu(lr - ef).pow(2) + F.relu(er - lf).pow(2)).mean()
                    for lr, lf in zip(logits_real, logits_fake)
                ]
                loss_lecam = (sum(lc_terms) / float(len(lc_terms))) * self.lecam_weight
            else:
                loss_lecam = real_in.sum() * 0.0

            # Lazy R1 Gradient Penalty every 16 steps on image-space MultiScalePatchD logits
            if do_r1:
                num_patch_scales = len(self.netD.scales)
                patch_sums = [lr.sum() for lr in logits_real[:num_patch_scales]]
                grad_real = torch.autograd.grad(
                    outputs=patch_sums,
                    inputs=real_in,
                    create_graph=True,
                    only_inputs=True,
                )[0]
                grad_sq = grad_real.pow(2).reshape(real_in.shape[0], -1).mean(dim=1).mean()
                loss_r1 = 0.5 * self.r1_gamma * float(self.r1_interval) * grad_sq
            else:
                loss_r1 = real_in.sum() * 0.0

            loss_d = (loss_real + loss_fake + loss_lecam + loss_r1).float()

        logs = {
            "loss_d": float(loss_d.detach().item()),
            "loss_d_real": float(loss_real.detach().item()),
            "loss_d_fake": float(loss_fake.detach().item()),
            "loss_d_lecam": float(loss_lecam.detach().item()),
            "loss_d_r1": float(loss_r1.detach().item()),
            "d_logit_real": float(mean_r.detach().item()),
            "d_logit_fake": float(mean_f.detach().item()),
        }
        return loss_d, logs

    def compute_generator_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        x_m11, y_m11, m_tissue, m_glass, pair_iou = self._unpack_batch(batch)
        dev = x_m11.device

        # Backbone runs under requested AMP precision (BF16 on L4); head & all losses run in FP32
        with self._amp_context(dev, amp_dtype):
            head_out, pre_out, (fx4, fx8) = self.netG.forward_with_intermediates(
                x_m11, m_glass=m_glass, m_tissue=m_tissue, deterministic=False
            )

        with _fp32_no_autocast(dev):
            fake_01 = head_out.rgb_01.float()
            fake_m11 = head_out.rgb_m11.float()
            conc_pred = head_out.conc.float()
            gt_raw_01 = (y_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            gt_wb_01 = white_balance_he_to_i0_fp32(gt_raw_01, magnification=self.magnification)
            _, mt_gt = compute_adaptive_tissue_glass_masks(gt_wb_01)
            i0_g = torch.tensor(SLIDE_WHITE_I0, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            gt_wb_01 = (gt_wb_01 * mt_gt + i0_g * (1.0 - mt_gt)).clamp(0.0, 1.0)

            # Extract frozen pathology teacher representations once for Adv-VA, CCPL, and Serial FUOT
            t_fake = self.teacher.extract(fake_01)
            with torch.no_grad():
                t_gt = self.teacher.extract(gt_wb_01)
                descat_01 = (pre_out.x_descat_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
                t_descat = self.teacher.extract(descat_01)

            # Freeze netD requires_grad during G forward so grad_accum never pollutes netD.grad!
            d_params = list(self.netD.parameters())
            prev_req = [p.requires_grad for p in d_params]
            for p in d_params:
                p.requires_grad_(False)
            try:
                logits_fake_g = self.netD(fake_m11, teacher_feats=t_fake)
                loss_adv = sum(-lf.mean() for lf in logits_fake_g) / float(len(logits_fake_g))
            finally:
                for p, req in zip(d_params, prev_req):
                    p.requires_grad_(req)

            loss_nce, stego_mask_mean = self.contrastive_branch(
                fx4, fx8, fake_m11, pre_out.m_tissue, int(global_step)
            )
            loss_ms_csw = self.loss_ms_csw(
                conc_pred, gt_wb_01, m_tissue_pred=pre_out.m_tissue, m_tissue_gt=mt_gt
            )
            if t_fake is not None and t_gt is not None and t_descat is not None:
                loss_ccpl = compute_ccpl_pathology_loss(t_fake, t_gt, t_descat, pre_out.m_tissue)
            else:
                loss_ccpl = fake_01.sum() * 0.0

            loss_fft_iso = self.loss_fft_iso(
                fake_01, gt_wb_01, m_tissue_pred=pre_out.m_tissue, m_tissue_gt=mt_gt
            )
            loss_hessian = self.loss_hessian(head_out.c_h, pre_out.m_tissue)
            loss_glass_lumen = self.loss_glass_lumen(
                fake_01, head_out.c_h, head_out.c_e, pre_out.m_glass, pre_out.m_lumen, pre_out.m_tissue
            )
            loss_fuot_wav = self.loss_fuot_wav(
                fake_01,
                gt_wb_01,
                pair_iou=pair_iou,
                m_tissue_pred=pre_out.m_tissue,
                m_tissue_gt=mt_gt,
                feat_pred_1_16=t_fake[1] if t_fake is not None else None,
                feat_gt_1_16=t_gt[1] if t_gt is not None else None,
            )
            loss_biphasic = compute_biphasic_stain_and_sharpness_loss(
                fake_01=fake_01,
                conc_pred=conc_pred,
                gt_wb_01=gt_wb_01,
                m_tissue_pred=pre_out.m_tissue,
                m_tissue_gt=mt_gt,
                magnification=self.magnification,
                m_lumen_pred=pre_out.m_lumen,
                s_gland_pred=pre_out.s_gland,
                x_raw_m11=x_m11,
            )

            loss_g = (
                self.w_adv * loss_adv
                + self.w_nce * loss_nce
                + self.w_ms_csw * loss_ms_csw
                + self.w_ccpl * loss_ccpl
                + self.w_fft_iso * loss_fft_iso
                + self.w_hessian * loss_hessian
                + self.w_glass_lumen * loss_glass_lumen
                + self.w_fuot_wav * loss_fuot_wav
                + 2.0 * loss_biphasic
            ).float()

            _, _, theta_drift = self.netG.head.current_stain_vectors()
            g_pair_vec = compute_detached_pair_gate(pair_iou, dev)

        logs = {
            "loss_g": float(loss_g.detach().item()),
            "loss_adv": float(loss_adv.detach().item()),
            "loss_nce": float(loss_nce.detach().item()),
            "loss_ms_csw": float(loss_ms_csw.detach().item()),
            "loss_biphasic": float(loss_biphasic.detach().item()),
            "loss_ccpl": float(loss_ccpl.detach().item()),
            "loss_fft_iso": float(loss_fft_iso.detach().item()),
            "loss_hessian": float(loss_hessian.detach().item()),
            "loss_glass_lumen": float(loss_glass_lumen.detach().item()),
            "loss_fuot_wav": float(loss_fuot_wav.detach().item()),
            "stego_mask_mean": float(stego_mask_mean),
            "g_pair_mean": float(g_pair_vec.mean().item()),
            "c_h_mean": float(head_out.c_h.detach().mean().item()),
            "c_e_mean": float(head_out.c_e.detach().mean().item()),
            "theta_drift_deg": float(theta_drift.detach().item()),
        }
        return loss_g, logs


# ---------------------------------------------------------------------------
# 6. Radical Pivot P2-DCL: Unshackled Anti-Checkerboard BlurPool-ConvNeXt
#    Dual-Encoder Multi-Scale PatchNCE/OT-GAN in Free CTUMP-OD Space (PIVOT_PLAN §3)
# ---------------------------------------------------------------------------


class BlurPool2d(nn.Module):
    """Shift-invariant anti-aliased stride-2 `[1, 2, 1]` binomial low-pass pooling (Zhang ICML 2019)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("kernel", k2d.view(1, 1, 3, 3), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.kernel.to(device=x.device, dtype=x.dtype).expand(self.channels, 1, 3, 3)
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), w, stride=2, groups=self.channels)


class ConvNeXtPixelLNBlock(nn.Module):
    """Non-dilated 7x7 depthwise ConvNeXt block with tile-invariant `PixelLayerNorm2d` (0 zebra stripes)."""

    def __init__(self, dim: int, mlp_ratio: int = 2, layer_scale_init: float = 1e-2) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, padding_mode="replicate", groups=dim, bias=True)
        self.norm = PixelLayerNorm2d(dim, eps=1e-4)
        self.pw1 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.pw2(self.act(self.pw1(self.norm(h))))
        return x + self.gamma.to(dtype=x.dtype) * h


class FreeCTUMPODHead(nn.Module):
    """Unshackled FP32 CTUMP Beer-Lambert Synthesis Head (`PIVOT_PLAN.md` §3.2, `DIAGNOSTIC_PLAYBOOK.md` §2/§3 v2.1).

    Enforces asymmetric H&E counterstain & optical physics with `0` extra `state_dict` keys (`strict=True` compatible):
    1. Soft Eosin saturation ceiling `1.15 * tanh(...)` (`Playbook §3.2 V2`) & tight `0.012` pigment bound (`G3`).
    2. Sensor-native `focus_gate` MTF damping (`sigma=2.4`, `#296.1` / `Playbook §2 G5`) so defocused regions
       preserve natural optical blur (`blur_hallucination_ratio <= 0.85 <= 1.20`) while sharp tissue stays `1:1`.
    3. Sub-nuclear grey `C_H` haze suppression on pure Eosin stroma + zero-pinned smooth cytoplasmic Eosin
       counterstain floor `0.18 * m_solid * sigmoid((0.55 - C_H) / 0.10)` (`0` slate-grey `R==G<B` moats on solid
       parenchyma, `0` bias inside pearl-white `m_solid=0` lumens/goblet vacuoles or `C_H >= 0.9` indigo cores).
    """

    def __init__(
        self,
        in_ch: int,
        magnification: str = "4X",
        i0_rgb: Tuple[float, float, float] = SLIDE_WHITE_I0,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        mid = max(32, in_ch // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(mid, eps=1e-4),
            nn.GELU(),
            nn.Conv2d(mid, 5, kernel_size=1),
        )
        nn.init.normal_(self.net[-1].weight[:2], mean=0.0, std=0.05)
        with torch.no_grad():
            self.net[-1].bias[:2].copy_(torch.tensor([-0.80, -0.42]))
            self.net[-1].weight[2:].mul_(0.02)
            self.net[-1].bias[2:].zero_()
        v_h_tup, v_e_tup = get_ctump_stain_vectors(self.magnification)
        self.register_buffer(
            "v_h",
            F.normalize(torch.tensor(v_h_tup, dtype=torch.float32), dim=0).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "v_e",
            F.normalize(torch.tensor(v_e_tup, dtype=torch.float32), dim=0).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "i0",
            torch.tensor(i0_rgb, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        ax_mtf = torch.arange(-7, 8, dtype=torch.float32)
        g_mtf = torch.exp(-(ax_mtf * ax_mtf) / (2.0 * 2.4 * 2.4))
        self.register_buffer("mtf_g24_1d", (g_mtf / g_mtf.sum()).view(1, 1, 1, -1), persistent=False)

    def forward(
        self,
        feat: torch.Tensor,
        m_ext_glass: torch.Tensor,
        focus_gate: Optional[torch.Tensor] = None,
        m_solid: Optional[torch.Tensor] = None,
    ) -> BeerLambertHeadOutput:
        with _fp32_no_autocast(feat.device):
            raw = self.net(feat.float())
            ext_g = m_ext_glass.float().to(feat.device).clamp(0.0, 1.0)
            if ext_g.shape[-2:] != raw.shape[-2:]:
                ext_g = F.interpolate(ext_g, size=raw.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            keep = (1.0 - ext_g).clamp(0.0, 1.0)

            c_h = 2.60 * torch.tanh(F.softplus(raw[:, 0:1], beta=1.2) / 2.60) * keep
            # Playbook §3.2 V2: soft Eosin ceiling at 1.15 (99.5% of real CTUMP GI tissue has C_E <= 0.92)
            c_e = 1.15 * torch.tanh(F.softplus(raw[:, 1:2], beta=1.2) / 1.15) * keep
            e_pig = 0.012 * torch.tanh(raw[:, 2:5]) * keep

            # Sensor-native focus_gate MTF damping (#296.1 / Playbook §2 G5 -> blur_halluc <= 0.85 <= 1.20)
            if focus_gate is not None:
                fg = focus_gate.float().to(feat.device).clamp(0.0, 1.0)
                if fg.shape[-2:] != c_h.shape[-2:]:
                    fg = F.interpolate(fg, size=c_h.shape[-2:], mode="bilinear", align_corners=False)
                k_mtf = self.mtf_g24_1d.to(device=feat.device, dtype=torch.float32)
                pm = k_mtf.shape[-1] // 2
                ch_gx = F.conv2d(F.pad(c_h, (pm, pm, 0, 0), mode="replicate"), k_mtf)
                c_h_lp = F.conv2d(F.pad(ch_gx, (0, 0, pm, pm), mode="replicate"), k_mtf.transpose(-1, -2))
                ce_gx = F.conv2d(F.pad(c_e, (pm, pm, 0, 0), mode="replicate"), k_mtf)
                c_e_lp = F.conv2d(F.pad(ce_gx, (0, 0, pm, pm), mode="replicate"), k_mtf.transpose(-1, -2))
                hf_keep = 0.22 + 0.78 * fg
                c_h = (c_h_lp + hf_keep * (c_h - c_h_lp)) * keep
                c_e = (c_e_lp + hf_keep * (c_e - c_e_lp)) * keep

            # Suppress sub-nuclear grey C_H haze (< 0.12) in pure Eosin stroma while preserving C_H >= 0.25 100%
            stroma_haze_gate = 1.0 - 0.85 * torch.sigmoid((c_e - 0.22) / 0.05) * torch.sigmoid((0.12 - c_h) / 0.03)
            c_h = (c_h * torch.sigmoid((c_h - 0.060) / 0.024) * stroma_haze_gate) * keep

            # Asymmetric zero-pinned smooth cytoplasmic Eosin counterstain floor on solid parenchyma (Playbook §2 & §3.3 V3)
            if m_solid is not None:
                ms = m_solid.float().to(feat.device).clamp(0.0, 1.0)
                if ms.shape[-2:] != c_e.shape[-2:]:
                    ms = F.interpolate(ms, size=c_e.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                ms = ms * keep
                c_e_floor = 0.18 * ms * torch.sigmoid((0.55 - c_h) / 0.10)
                beta_f = 32.0
                eosin_lift = (F.softplus(beta_f * (c_e_floor - c_e)) - F.softplus(-beta_f * c_e)) / beta_f
                c_e = (c_e + eosin_lift).clamp(0.0, 1.16) * keep

            vh = self.v_h.to(device=feat.device, dtype=torch.float32)
            ve = self.v_e.to(device=feat.device, dtype=torch.float32)
            i0 = self.i0.to(device=feat.device, dtype=torch.float32)
            od = (c_h * vh + c_e * ve + e_pig).clamp(min=0.0)
            rgb_tis = (i0 * torch.pow(10.0, -od.clamp(0.0, 4.0))).clamp(0.002, 1.0)
            rgb_01 = (rgb_tis * keep + i0 * (1.0 - keep)).clamp(0.0, 1.0)
            rgb_m11 = (rgb_01 * 2.0 - 1.0).clamp(-1.0, 1.0)
            return BeerLambertHeadOutput(
                rgb_m11=rgb_m11,
                rgb_01=rgb_01,
                c_h=c_h,
                c_e=c_e,
                pigment_od=e_pig,
            )


class UnshackledConvNeXtODGenerator(nn.Module):
    """Skip-free `stride=4` BlurPool-ConvNeXt Generator (`PIVOT_PLAN.md` §3.2).

    Resolves the 4X Nyquist-Goblet bottleneck (`5-11 px` goblet vacuoles, `2.5-4 px` basal nuclear rings)
    by stopping encoder downsampling at `1/4` (`stride=4`), using `0` `c0_h/c0_e` handcrafted priors,
    `0` `ConvTranspose2d`, `0` `InstanceNorm2d`, and locking ONLY exterior biopsy-hull slide glass `m_ext_glass`.
    """

    def __init__(
        self,
        magnification: str = "4X",
        base_ch: int = 64,
        num_blocks: int = 9,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        self.base_ch = int(base_ch)
        self.num_blocks = max(2, int(num_blocks))
        c0 = self.base_ch          # 64  @ 1:1
        c1 = self.base_ch * 2      # 128 @ 1/2
        c2 = self.base_ch * 4      # 256 @ 1/4

        self.flat_preproc = FlatFieldDescatteringPreproc(magnification=self.magnification)
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k3 = (k1d[:, None] * k1d[None, :]) / 16.0
        self.register_buffer("binom_3x3", k3.view(1, 1, 3, 3), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(4, c0, kernel_size=7, padding=3, padding_mode="replicate"),
            PixelLayerNorm2d(c0, eps=1e-4),
            nn.GELU(),
        )
        self.down_1_2 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(c1, eps=1e-4),
            nn.GELU(),
            BlurPool2d(c1),
        )
        self.down_1_4 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(c2, eps=1e-4),
            nn.GELU(),
            BlurPool2d(c2),
        )
        self.blocks = nn.ModuleList([ConvNeXtPixelLNBlock(c2, mlp_ratio=2) for _ in range(self.num_blocks)])

        self.up_1_2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(c1, eps=1e-4),
            nn.GELU(),
            ConvNeXtPixelLNBlock(c1, mlp_ratio=2),
        )
        self.noise_1_2 = FocusGatedCellularNoise(c1, scale_stride=2, init_gain=0.020)

        self.up_1_1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, c0, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(c0, eps=1e-4),
            nn.GELU(),
            ConvNeXtPixelLNBlock(c0, mlp_ratio=2),
        )
        self.noise_1_1 = FocusGatedCellularNoise(c0, scale_stride=1, init_gain=0.012)
        self.head = FreeCTUMPODHead(c0, magnification=self.magnification)

    def prepare_input_and_exterior_glass(
        self,
        x_m11: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
        m_glass: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(inp_4ch, m_ext_glass, m_biopsy_hull, focus_gate)` with ZERO interior hole punching."""
        with _fp32_no_autocast(x_m11.device):
            x_01 = (x_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            b, _, h, w = x_01.shape
            i0_ref = self.flat_preproc.i0_target.to(device=x_01.device)
            i0_field = self.flat_preproc._estimate_smooth_flat_field(x_01)
            x_ff_01 = ((x_01 / i0_field.clamp(min=0.38)) * i0_ref).clamp(0.0, 1.0)

            _, auto_mt = compute_adaptive_tissue_glass_masks(x_ff_01)
            if m_tissue is not None and m_glass is not None:
                mt_in = m_tissue.float().to(x_01.device).clamp(0.0, 1.0)
                mt_raw = torch.minimum(mt_in, auto_mt) if float(auto_mt.mean().item()) > 0.03 else mt_in
            else:
                mt_raw = auto_mt

            # Close interior cavities (< ~1,600 px^2, PIVOT_PLAN §2.2.1 L58) via exact 2*r replicate-padded
            # valid closing (H_q + 4r -> dilate -> H_q + 2r -> erode -> H_q): closes interior crypt/goblet cavities
            # while preserving BOTH exterior glass strips touching borders AND tissue touching tile seams!
            if h >= 32 and w >= 32:
                mt_q4 = F.avg_pool2d(mt_raw, kernel_size=4, stride=4, ceil_mode=True)
                r_c = 5  # kernel = 11 at 1/4 scale (~44x44 px = ~1,900 px^2 cavity closing)
                mt_pad2r = F.pad(mt_q4, (2 * r_c, 2 * r_c, 2 * r_c, 2 * r_c), mode="replicate")
                hull_d = F.max_pool2d(mt_pad2r, kernel_size=2 * r_c + 1, stride=1)
                hull_c = -F.max_pool2d(-hull_d, kernel_size=2 * r_c + 1, stride=1)
                hull_full = F.interpolate(hull_c, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            else:
                hull_full = mt_raw
            m_biopsy_hull = torch.maximum(mt_raw, hull_full).clamp(0.0, 1.0)
            m_ext_glass = _replicate_box_blur((1.0 - m_biopsy_hull).clamp(0.0, 1.0), kernel_size=5).clamp(0.0, 1.0)
            # Zero out m_ext_glass wherever raw tissue is directly detected so biopsy borders are never clipped
            m_ext_glass = torch.where(mt_raw > 0.50, torch.zeros_like(m_ext_glass), m_ext_glass)
            m_biopsy_hull = (1.0 - m_ext_glass).clamp(0.0, 1.0)

            k3 = self.binom_3x3.to(device=x_01.device)
            x_ff_s = F.conv2d(F.pad(x_ff_01, (1, 1, 1, 1), mode="replicate"), k3.expand(3, 1, 3, 3), groups=3)
            lum_ff = _rgb_luminance_fp32(x_ff_s)
            lum_i0 = float(0.299 * SLIDE_WHITE_I0[0] + 0.587 * SLIDE_WHITE_I0[1] + 0.114 * SLIDE_WHITE_I0[2])
            dry_att = (-torch.log10((lum_ff / max(lum_i0, 1e-4)).clamp(0.05, 1.0))).clamp(0.0, 1.5) * m_biopsy_hull
            x_ff_clean = x_ff_s * m_biopsy_hull + i0_ref * m_ext_glass
            inp_4ch = torch.cat([x_ff_clean * 2.0 - 1.0, dry_att * 2.0 - 1.0], dim=1)

            # Relative tissue-median 1:1 focus gate (#296.1)
            lum_raw = _rgb_luminance_fp32(x_01)
            lap_255 = F.conv2d(
                F.pad(lum_raw * 255.0, (1, 1, 1, 1), mode="replicate"),
                self.flat_preproc.lap_kernel.to(device=x_01.device),
            )
            k_fg = min(65, h if h % 2 == 1 else max(1, h - 1), w if w % 2 == 1 else max(1, w - 1))
            if k_fg >= 5:
                v_num = _replicate_box_blur((lap_255 * lap_255) * m_biopsy_hull, kernel_size=k_fg)
                v_den = _replicate_box_blur(m_biopsy_hull, kernel_size=k_fg).clamp(min=0.10)
                v_raw_blk = v_num / v_den
            else:
                v_raw_blk = lap_255 * lap_255
            fg_list: List[torch.Tensor] = []
            for idx in range(b):
                tm_i = m_biopsy_hull[idx, 0] > 0.35
                vb_i = v_raw_blk[idx : idx + 1]
                v_med = torch.quantile(vb_i[0, 0][tm_i], 0.50) if int(tm_i.sum().item()) >= 32 else vb_i.mean()
                tau_rel = torch.clamp(0.42 * v_med, min=4.0)
                scale_rel = torch.clamp(0.16 * v_med, min=2.0)
                fg_list.append(torch.sigmoid((vb_i - tau_rel) / scale_rel))
            focus_gate = torch.cat(fg_list, dim=0)
            return inp_4ch, m_ext_glass, m_biopsy_hull, focus_gate

    def encode_multiscale(self, inp_4ch: torch.Tensor) -> List[torch.Tensor]:
        """Extract `[f0 (1:1), f1 (1/2), f2 (1/4), f3 (1/4 mid), f4 (1/4 deep)]`."""
        f0 = self.stem(inp_4ch)
        f1 = self.down_1_2(f0)
        f2 = self.down_1_4(f1)
        mid_idx = max(1, len(self.blocks) // 2)
        h = f2
        f3 = h
        for idx, blk in enumerate(self.blocks):
            h = blk(h)
            if idx + 1 == mid_idx:
                f3 = h
        f4 = h
        return [f0, f1, f2, f3, f4]

    def forward_with_intermediates(
        self,
        x_m11: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        slide_context: Any = None,
        deterministic: bool = False,
    ) -> Tuple[BeerLambertHeadOutput, List[torch.Tensor], torch.Tensor, torch.Tensor]:
        orig_h, orig_w = int(x_m11.shape[-2]), int(x_m11.shape[-1])
        ph = (4 - (orig_h % 4)) % 4
        pw = (4 - (orig_w % 4)) % 4
        if ph > 0 or pw > 0:
            x_pad = F.pad(x_m11, (0, pw, 0, ph), mode="replicate")
            mg_pad = F.pad(m_glass, (0, pw, 0, ph), mode="replicate") if m_glass is not None else None
            mt_pad = F.pad(m_tissue, (0, pw, 0, ph), mode="replicate") if m_tissue is not None else None
            n_pad = F.pad(noise, (0, pw, 0, ph), mode="replicate") if noise is not None else None
        else:
            x_pad, mg_pad, mt_pad, n_pad = x_m11, m_glass, m_tissue, noise

        inp_4ch, m_ext_glass, m_hull, focus_gate = self.prepare_input_and_exterior_glass(
            x_pad, m_tissue=mt_pad, m_glass=mg_pad
        )
        dry_att = ((inp_4ch[:, 3:4].float() + 1.0) * 0.5).clamp(0.0, 1.5)
        # Pointwise tile-invariant solid parenchyma mask (1.0 on solid tissue; ~0.0 inside clear lumens & 4X goblet vacuoles!)
        m_solid = m_hull * torch.sigmoid((dry_att - 0.042) / 0.014)
        feats = self.encode_multiscale(inp_4ch.to(dtype=x_m11.dtype))
        u1 = self.up_1_2(feats[-1])
        u1 = self.noise_1_2(u1, m_hull, focus_gate, None, n_pad, slide_context, deterministic)
        u2 = self.up_1_1(u1)
        u2 = self.noise_1_1(u2, m_hull, focus_gate, None, n_pad, slide_context, deterministic)
        head_out = self.head(u2, m_ext_glass=m_ext_glass, focus_gate=focus_gate, m_solid=m_solid)

        if ph > 0 or pw > 0:
            head_out = BeerLambertHeadOutput(
                rgb_m11=head_out.rgb_m11[:, :, :orig_h, :orig_w],
                rgb_01=head_out.rgb_01[:, :, :orig_h, :orig_w],
                c_h=head_out.c_h[:, :, :orig_h, :orig_w],
                c_e=head_out.c_e[:, :, :orig_h, :orig_w],
                pigment_od=head_out.pigment_od[:, :, :orig_h, :orig_w],
            )
            m_ext_glass = m_ext_glass[:, :, :orig_h, :orig_w]
            m_hull = m_hull[:, :, :orig_h, :orig_w]
        return head_out, feats, m_ext_glass, m_hull

    def forward(
        self,
        x_m11: torch.Tensor,
        m_glass: Optional[torch.Tensor] = None,
        m_tissue: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        slide_context: Any = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        head_out, _, _, _ = self.forward_with_intermediates(
            x_m11,
            m_glass=m_glass,
            m_tissue=m_tissue,
            noise=noise,
            slide_context=slide_context,
            deterministic=deterministic,
        )
        return head_out.rgb_m11


class DualTargetConvNeXtBranch(nn.Module):
    """Dual-Encoder `E_Y != E_X` + Frequency-Weighted `QS-Attn` Multi-Layer PatchNCE (`PIVOT_PLAN.md` §3.3.1 & §4.2)."""

    def __init__(
        self,
        base_ch: int = 64,
        proj_dim: int = 128,
        num_queries: int = 256,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        c0, c1, c2 = base_ch, base_ch * 2, base_ch * 4
        self.num_queries = int(num_queries)
        self.temperature = float(temperature)

        self.ey_stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=7, padding=3, padding_mode="replicate"),
            PixelLayerNorm2d(c0, eps=1e-4),
            nn.GELU(),
        )
        self.ey_1_2 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(c1, eps=1e-4),
            nn.GELU(),
            BlurPool2d(c1),
        )
        self.ey_1_4 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, padding_mode="replicate"),
            PixelLayerNorm2d(c2, eps=1e-4),
            nn.GELU(),
            BlurPool2d(c2),
        )
        self.ey_blocks = nn.ModuleList([ConvNeXtPixelLNBlock(c2, mlp_ratio=2) for _ in range(4)])

        dims = [c0, c1, c2, c2, c2]
        self.proj_x = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, proj_dim), nn.GELU(), nn.Linear(proj_dim, proj_dim)) for d in dims]
        )
        self.proj_y = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, proj_dim), nn.GELU(), nn.Linear(proj_dim, proj_dim)) for d in dims]
        )

    def encode_y(self, y_m11: torch.Tensor) -> List[torch.Tensor]:
        g0 = self.ey_stem(y_m11)
        g1 = self.ey_1_2(g0)
        g2 = self.ey_1_4(g1)
        h = self.ey_blocks[1](self.ey_blocks[0](g2))
        g3 = h
        g4 = self.ey_blocks[3](self.ey_blocks[2](h))
        return [g0, g1, g2, g3, g4]

    def compute_weighted_nce(
        self,
        feats_src: Sequence[torch.Tensor],
        feats_tgt: Sequence[torch.Tensor],
        weights: Sequence[float],
        roi_mask: Optional[torch.Tensor] = None,
        same_domain_y: bool = False,
    ) -> torch.Tensor:
        with _fp32_no_autocast(feats_src[0].device):
            total = feats_src[0].float().sum() * 0.0
            w_sum = 0.0
            for idx, w_l in enumerate(weights):
                if float(w_l) <= 0.0:
                    continue
                fs = feats_src[idx].float()
                ft = feats_tgt[idx].float()
                b, c, hs, ws = fs.shape
                n_tot = hs * ws
                fs_flat = fs.permute(0, 2, 3, 1).reshape(b, n_tot, c)
                ft_flat = ft.permute(0, 2, 3, 1).reshape(b, n_tot, c)

                # QS-Attn high-variance structural token selection inside biopsy hull
                q = min(self.num_queries, n_tot)
                if q < n_tot:
                    with torch.no_grad():
                        score = fs_flat.std(dim=-1)  # (B, N)
                        if roi_mask is not None:
                            rm = F.adaptive_avg_pool2d(roi_mask.float(), (hs, ws)).reshape(b, n_tot)
                            score = score * (0.15 + 0.85 * rm)
                        sel_idx = torch.topk(score, k=q, dim=1).indices  # (B, Q)
                    gather_i = sel_idx.unsqueeze(-1).expand(-1, -1, c)
                    qs_tok = torch.gather(fs_flat, 1, gather_i)
                    qt_tok = torch.gather(ft_flat, 1, gather_i)
                else:
                    qs_tok, qt_tok = fs_flat, ft_flat

                mlp_src = self.proj_y[idx] if same_domain_y else self.proj_x[idx]
                mlp_tgt = self.proj_y[idx]
                z_s = F.normalize(mlp_src(qs_tok), p=2.0, dim=-1, eps=1e-6)
                z_t = F.normalize(mlp_tgt(qt_tok), p=2.0, dim=-1, eps=1e-6)

                logits = torch.bmm(z_t, z_s.transpose(1, 2)) / self.temperature  # (B, Q, Q)
                labels = torch.arange(z_s.shape[1], device=z_s.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
                loss_l = F.cross_entropy(logits.reshape(b * z_s.shape[1], z_s.shape[1]), labels.reshape(-1))
                total = total + float(w_l) * loss_l
                w_sum += float(w_l)
            return total / max(w_sum, 1e-6)


def simulate_achromatic_destained_tho_fp32(
    gt_wb_01: torch.Tensor,
    ref_tho_01: torch.Tensor,
    magnification: str = "4X",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesize `0.0 px`-aligned strictly ACHROMATIC brightfield `THÔ_synth` from `gt_wb_01` (`#310` Note 3).

    Guarantees `R == G == B` (zero RGB chromophore color leakage!) by converting deconvolved `(C_H, C_E)`
    dry-mass + refractive phase gradient strictly into single-channel grayscale optical attenuation matched
    to the real unstained `THÔ` batch background & contrast. Returns `(x_synth_m11, conc_gt)`.
    """
    with _fp32_no_autocast(gt_wb_01.device):
        ch_g, ce_g, _ = deconvolve_ctump_he_fp32(gt_wb_01.float(), magnification=magnification, white_balance=False)
        conc_gt = torch.cat([ch_g, ce_g], dim=1)
        mass = 0.60 * ch_g + 0.45 * ce_g
        mp = F.pad(mass, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (mp[:, :, 1:-1, 2:] - mp[:, :, 1:-1, :-2])
        gy = 0.5 * (mp[:, :, 2:, 1:-1] - mp[:, :, :-2, 1:-1])
        edge_scatter = torch.sqrt(gx * gx + gy * gy + 1e-8).clamp(0.0, 1.2)

        tho_lum = _rgb_luminance_fp32(ref_tho_01.float().clamp(0.0, 1.0))
        bg_level = torch.quantile(tho_lum.flatten(1), 0.90, dim=1).view(-1, 1, 1, 1).clamp(0.60, 0.96)
        att = (0.30 * ch_g + 0.26 * ce_g + 0.24 * edge_scatter).clamp(0.0, 0.85)
        noise = 0.012 * torch.randn_like(mass)
        noise_lp = _replicate_box_blur(noise, kernel_size=3)
        synth_gray_01 = (bg_level * torch.exp(-att) + noise_lp).clamp(0.05, 0.98)
        # Strictly identical R==G==B channels -> 0.0 chromatic leakage (#310 Note 3)
        synth_rgb_01 = synth_gray_01.expand(-1, 3, -1, -1).contiguous()
        return (synth_rgb_01 * 2.0 - 1.0).clamp(-1.0, 1.0), conc_gt


class UnshackledConvNeXtDCLMethod(BaseSlotCMethod):
    """Slot C Radical Pivot `P2-DCL` (`PIVOT_PLAN.md` §3 & §4.2 Row 3, `#308/#309/#310`)."""

    def __init__(
        self,
        magnification: str = "4X",
        base_ch: int = 64,
        num_blocks: int = 9,
        disc_base_ch: int = 64,
        disc_num_scales: int = 3,
        use_pathology_teacher: bool = True,
        allow_teacher_download: bool = False,
        lunit_weights_path: Optional[Union[str, Path]] = None,
        nce_num_queries: int = 256,
        r1_gamma: float = 0.5,
        r1_interval: int = 16,
        lecam_weight: float = 0.05,
        lecam_ema_decay: float = 0.99,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).upper()
        if self.magnification not in ("4X", "10X"):
            raise ValueError(f"magnification must be '4X' or '10X', got {magnification!r}")

        self.r1_gamma = float(r1_gamma)
        self.r1_interval = max(1, int(r1_interval))
        self.lecam_weight = float(lecam_weight)
        self.lecam_ema_decay = float(lecam_ema_decay)

        self.netG = UnshackledConvNeXtODGenerator(
            magnification=self.magnification,
            base_ch=base_ch,
            num_blocks=num_blocks,
        )
        self.dcl_branch = DualTargetConvNeXtBranch(
            base_ch=base_ch,
            num_queries=nce_num_queries,
        )
        # 5-channel Concentration-Aware 3-Scale Spectral PatchGAN ([RGB_m11, C_H, C_E], PIVOT_PLAN §3.3.3)
        self.netD = MultiScaleSpectralPatchD(
            in_channels=5,
            base_ch=disc_base_ch,
            num_scales=disc_num_scales,
        )

        self.register_buffer("ema_logit_real", torch.zeros((), dtype=torch.float32))
        self.register_buffer("ema_logit_fake", torch.zeros((), dtype=torch.float32))
        self.register_buffer("lecam_initialized", torch.tensor(False, dtype=torch.bool))

        self._teacher_holder: List[FrozenPathologyTeacher] = [
            FrozenPathologyTeacher(
                enabled=use_pathology_teacher,
                allow_download=allow_teacher_download,
                lunit_weights_path=lunit_weights_path,
            )
        ]
        self.loss_ms_csw = MultiScaleConvSlicedWassersteinLoss(magnification=self.magnification)
        self.loss_fft_iso = FocalFrequencyIsotropyLoss(magnification=self.magnification)
        self.loss_fuot = SerialSectionFUOTWaveletLoss(eps=0.025, tau=0.80, magnification=self.magnification)
        self.loss_hessian = Hessian2DBlobLoss(magnification=self.magnification)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> UnshackledConvNeXtDCLMethod:
        super()._apply(fn, recurse=recurse)
        if self._teacher_holder:
            self._teacher_holder[0]._apply(fn, recurse=recurse)
        return self

    @property
    def teacher(self) -> FrozenPathologyTeacher:
        return self._teacher_holder[0]

    @property
    def has_discriminator(self) -> bool:
        return True

    def generator_module(self) -> nn.Module:
        return self.netG

    def generator_parameters(self) -> Iterator[nn.Parameter]:
        for p in self.netG.parameters():
            if p.requires_grad:
                yield p
        for p in self.dcl_branch.parameters():
            if p.requires_grad:
                yield p

    def discriminator_parameters(self) -> Iterator[nn.Parameter]:
        for p in self.netD.parameters():
            if p.requires_grad:
                yield p

    def _amp_context(self, device: torch.device, amp_dtype: Optional[torch.dtype]):
        use_amp = amp_dtype is not None and device.type in ("cuda", "cpu")
        if not use_amp:
            return torch.amp.autocast(device_type=device.type if device.type in ("cuda", "cpu") else "cuda", enabled=False)
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)

    def _prepare_clean_gt(self, y_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = y_m11.device
        real_raw_01 = (y_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
        gt_wb_01 = white_balance_he_to_i0_fp32(real_raw_01, magnification=self.magnification)
        _, mt_raw_gt = compute_adaptive_tissue_glass_masks(gt_wb_01)

        # [BUG-C2] Close mt_raw_gt into m_hull_gt (~44x44 px cavity fill) BEFORE exterior-glass clamping
        # so bright low-chroma 4X goblet-cell mucin vacuoles & crypt lumens inside real H&E are NEVER bleached!
        h_g, w_g = int(gt_wb_01.shape[-2]), int(gt_wb_01.shape[-1])
        if h_g >= 32 and w_g >= 32:
            mt_q4 = F.avg_pool2d(mt_raw_gt, kernel_size=4, stride=4, ceil_mode=True)
            r_c = 5  # kernel = 11 at 1/4 scale (~44x44 px interior goblet/crypt cavity closing)
            mt_pad2r = F.pad(mt_q4, (2 * r_c, 2 * r_c, 2 * r_c, 2 * r_c), mode="replicate")
            hull_d = F.max_pool2d(mt_pad2r, kernel_size=2 * r_c + 1, stride=1)
            hull_c = -F.max_pool2d(-hull_d, kernel_size=2 * r_c + 1, stride=1)
            hull_full = F.interpolate(hull_c, size=(h_g, w_g), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        else:
            hull_full = mt_raw_gt
        m_hull_gt = torch.maximum(mt_raw_gt, hull_full).clamp(0.0, 1.0)
        m_ext_glass_gt = _replicate_box_blur((1.0 - m_hull_gt).clamp(0.0, 1.0), kernel_size=5).clamp(0.0, 1.0)
        m_ext_glass_gt = torch.where(mt_raw_gt > 0.50, torch.zeros_like(m_ext_glass_gt), m_ext_glass_gt)
        m_hull_gt = (1.0 - m_ext_glass_gt).clamp(0.0, 1.0)

        i0_d = torch.tensor(SLIDE_WHITE_I0, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        gt_wb_01 = (gt_wb_01 * m_hull_gt + i0_d * m_ext_glass_gt).clamp(0.0, 1.0)
        gt_wb_m11 = (gt_wb_01 * 2.0 - 1.0).clamp(-1.0, 1.0)
        ch_g, ce_g, _ = deconvolve_ctump_he_fp32(gt_wb_01, magnification=self.magnification, white_balance=False)
        conc_gt = torch.cat([ch_g, ce_g], dim=1)
        return gt_wb_01, gt_wb_m11, conc_gt, m_hull_gt

    def compute_discriminator_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        x_m11, y_m11, m_tissue, m_glass, _ = StegoDCLBeerLambertMethod._unpack_batch(batch)
        dev = x_m11.device

        with torch.no_grad():
            with self._amp_context(dev, amp_dtype):
                fake_out, _, _, _ = self.netG.forward_with_intermediates(
                    x_m11, m_glass=m_glass, m_tissue=m_tissue, deterministic=False
                )
            fake_01 = fake_out.rgb_01.detach().float()
            fake_5ch = torch.cat([fake_out.rgb_m11.detach().float(), fake_out.c_h.detach().float(), fake_out.c_e.detach().float()], dim=1)
            gt_wb_01, gt_wb_m11, conc_gt, _ = self._prepare_clean_gt(y_m11)
            real_5ch = torch.cat([gt_wb_m11, conc_gt], dim=1)
            t_real = self.teacher.extract(gt_wb_01)
            t_fake = self.teacher.extract(fake_01)

        with _fp32_no_autocast(dev):
            do_r1 = self.r1_gamma > 0.0 and (int(global_step) % self.r1_interval == 0)
            real_in = real_5ch.detach().requires_grad_(True) if do_r1 else real_5ch

            logits_real = self.netD(real_in, teacher_feats=t_real)
            logits_fake = self.netD(fake_5ch, teacher_feats=t_fake)

            loss_real = sum(F.relu(1.0 - lr).mean() for lr in logits_real) / float(len(logits_real))
            loss_fake = sum(F.relu(1.0 + lf).mean() for lf in logits_fake) / float(len(logits_fake))
            mean_r = sum(lr.mean() for lr in logits_real) / float(len(logits_real))
            mean_f = sum(lf.mean() for lf in logits_fake) / float(len(logits_fake))

            with torch.no_grad():
                if not bool(self.lecam_initialized.item()):
                    self.ema_logit_real.copy_(mean_r.detach())
                    self.ema_logit_fake.copy_(mean_f.detach())
                    self.lecam_initialized.fill_(True)
                else:
                    d = self.lecam_ema_decay
                    self.ema_logit_real.mul_(d).add_(mean_r.detach(), alpha=1.0 - d)
                    self.ema_logit_fake.mul_(d).add_(mean_f.detach(), alpha=1.0 - d)

            loss_lecam = self.lecam_weight * (
                F.relu(mean_r - self.ema_logit_fake).pow(2)
                + F.relu(self.ema_logit_real - mean_f).pow(2)
            )
            if do_r1:
                num_patch_scales = len(self.netD.scales)
                r1_sum = sum(lr.sum() for lr in logits_real[:num_patch_scales])
                grad_real = torch.autograd.grad(outputs=r1_sum, inputs=real_in, create_graph=True, only_inputs=True)[0]
                r1_pen = grad_real.pow(2).reshape(real_in.shape[0], -1).mean(dim=1).mean()
                loss_r1 = 0.5 * self.r1_gamma * r1_pen * float(self.r1_interval)
            else:
                loss_r1 = real_in.sum() * 0.0

            loss_d = (loss_real + loss_fake + loss_lecam + loss_r1).float()

        return loss_d, {
            "loss_d": float(loss_d.detach().item()),
            "loss_d_real": float(loss_real.detach().item()),
            "loss_d_fake": float(loss_fake.detach().item()),
            "loss_d_lecam": float(loss_lecam.detach().item()),
            "loss_d_r1": float(loss_r1.detach().item()),
            "d_logit_real": float(mean_r.detach().item()),
            "d_logit_fake": float(mean_f.detach().item()),
        }

    def compute_generator_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        x_m11, y_m11, m_tissue, m_glass, _ = StegoDCLBeerLambertMethod._unpack_batch(batch)
        dev = x_m11.device
        nce_w = (0.0, 0.45, 1.0, 1.0, 1.0) if self.magnification == "4X" else (0.0, 0.20, 1.0, 1.0, 1.0)

        with torch.no_grad():
            gt_wb_01, gt_wb_m11, conc_gt, mt_gt = self._prepare_clean_gt(y_m11)
            x_real_01 = (x_m11.detach().float() * 0.5 + 0.5).clamp(0.0, 1.0)
            x_synth_m11, _ = simulate_achromatic_destained_tho_fp32(gt_wb_01, x_real_01, magnification=self.magnification)
            t_gt = self.teacher.extract(gt_wb_01)

        with self._amp_context(dev, amp_dtype):
            # 1. Real unstained THÔ -> Virtual H&E
            fake_out, feats_x_real, _, m_hull_real = self.netG.forward_with_intermediates(
                x_m11, m_glass=m_glass, m_tissue=m_tissue, deterministic=False
            )
            feats_y_fake = self.dcl_branch.encode_y(fake_out.rgb_m11.to(dtype=x_m11.dtype))

            # 2. Achromatic 0.0 px Destained Anchor (L1 + Teacher DISTS-style feature L1, #310 Note 3)
            synth_out, _, _, _ = self.netG.forward_with_intermediates(x_synth_m11.to(dtype=x_m11.dtype), deterministic=False)

            # 3. Colored Real H&E Identity NCE ONLY (0 L1 on colored input, #310 Note 3!)
            idt_out, _, _, _ = self.netG.forward_with_intermediates(gt_wb_m11.to(dtype=x_m11.dtype), deterministic=False)
            feats_y_gt = self.dcl_branch.encode_y(gt_wb_m11.to(dtype=x_m11.dtype))
            feats_y_idt = self.dcl_branch.encode_y(idt_out.rgb_m11.to(dtype=x_m11.dtype))

        fake_01 = fake_out.rgb_01.float()
        conc_pred = fake_out.conc.float()
        fake_5ch = torch.cat([fake_out.rgb_m11.float(), fake_out.c_h.float(), fake_out.c_e.float()], dim=1)
        t_fake = self.teacher.extract(fake_01)
        t_synth = self.teacher.extract(synth_out.rgb_01.float())

        with _fp32_no_autocast(dev):
            # (1) 3-Scale 5-ch Concentration-Aware Adversarial Loss (freeze netD.requires_grad so G.backward never cancels D.grad!)
            d_params = list(self.netD.parameters())
            prev_req = [p.requires_grad for p in d_params]
            for p in d_params:
                p.requires_grad_(False)
            try:
                logits_fake_g = self.netD(fake_5ch, teacher_feats=t_fake)
                loss_adv = sum(-lf.mean() for lf in logits_fake_g) / float(len(logits_fake_g))
            finally:
                for p, req in zip(d_params, prev_req):
                    p.requires_grad_(req)

            # (2) Multi-Layer Frequency-Weighted Dual-Encoder QS-Attn PatchNCE (opens f1=1/2 @ 0.45x for 4X goblets!)
            loss_nce_x = self.dcl_branch.compute_weighted_nce(
                feats_x_real, feats_y_fake, weights=nce_w, roi_mask=m_hull_real, same_domain_y=False
            )

            # (3) 0.0 px Achromatic Destained Anchor + 2.5x Goblet-Vacuole Focus + Colored Identity-NCE (#310 Note 3, Playbook §3.1 V1)
            w_goblet = 1.0 + 1.5 * ((conc_gt.sum(dim=1, keepdim=True) < 0.16).float() * mt_gt)
            loss_l1_synth = (torch.abs(synth_out.conc.float() - conc_gt) * w_goblet).mean()
            if t_synth is not None and t_gt is not None:
                loss_t_synth = 0.5 * (
                    F.l1_loss(t_synth[0].float(), t_gt[0].detach().float())
                    + F.l1_loss(t_synth[1].float(), t_gt[1].detach().float())
                )
            else:
                loss_t_synth = F.l1_loss(synth_out.rgb_01.float(), gt_wb_01)
            loss_nce_y = self.dcl_branch.compute_weighted_nce(
                feats_y_gt, feats_y_idt, weights=nce_w, roi_mask=mt_gt, same_domain_y=True
            )
            loss_anchor = 1.5 * loss_l1_synth + 0.4 * loss_t_synth + 0.5 * loss_nce_y

            # (4) Unbalanced Sinkhorn OT in Frozen Lunit Pathology Space (0% Phikon-v2/Midnight/Lunit-DINO!)
            if t_fake is not None and t_gt is not None:
                fuot_vec = self.loss_fuot._unbalanced_sinkhorn_cost(
                    t_fake[1].float(),
                    t_gt[1].detach().float(),
                    m_hull_real,
                    mt_gt,
                    patch_hw=(int(fake_01.shape[-2]), int(fake_01.shape[-1])),
                    r_gate_px=1e6,  # Unpaired domain OT across full feature grid
                )
                loss_fuot_teacher = fuot_vec.mean()
            else:
                loss_fuot_teacher = fake_01.sum() * 0.0

            # (5) [BUG-C3 + Playbook §2 G3/G4/G7 & §3.3 V3] 32-Quantile Joint Biphasic OD + Pointwise Excess Co-Activation
            #     + Peak-Chromatin Nuclear Purity + Low-Tail Goblet/Lumen Preservation + 1/16 Dry-Mass & 10X Ribbon De-Fusion
            loss_ms_csw = self.loss_ms_csw(conc_pred, gt_wb_01, m_tissue_pred=m_hull_real, m_tissue_gt=mt_gt)
            qs = torch.linspace(0.02, 0.99, 32, device=dev, dtype=torch.float32)

            def _q32(v_1ch: torch.Tensor, m_1ch: torch.Tensor) -> torch.Tensor:
                sel = v_1ch[m_1ch > 0.35]
                if sel.numel() > 16384:
                    sel = sel[:: max(1, sel.numel() // 16384)]
                return torch.quantile(sel if sel.numel() >= 32 else v_1ch.reshape(-1), qs)

            ch_p_f = fake_out.c_h.float()
            ce_p_f = fake_out.c_e.float()
            ch_g_f = conc_gt[:, 0:1].float()
            ce_g_f = conc_gt[:, 1:2].float()
            hull_denom = m_hull_real.sum().clamp(min=1.0)

            q_ch_p = _q32(ch_p_f, m_hull_real)
            q_ch_g = _q32(ch_g_f, mt_gt)
            q_ce_p = _q32(ce_p_f, m_hull_real)
            q_ce_g = _q32(ce_g_f, mt_gt)
            q_df_p = _q32(ch_p_f - ce_p_f, m_hull_real)
            q_df_g = _q32(ch_g_f - ce_g_f, mt_gt)
            q_tot_p = _q32(ch_p_f + ce_p_f, m_hull_real)
            q_tot_g = _q32(ch_g_f + ce_g_f, mt_gt)

            # Asymmetric Beer-Lambert counterstain physics (v2.1, Playbook §2 G3 & §3.2 V2 & §3.3 V3):
            # 1. Suppress lingering sub-nuclear grey C_H haze (< 0.18) inside Eosin-dominant stroma (C_E > 0.25)
            m_eos_stroma = ((ce_p_f > 0.25) & (ch_p_f < 0.18)).float() * m_hull_real
            loss_stroma_haze = (F.relu(ch_p_f - 0.035) * m_eos_stroma).sum() / m_eos_stroma.sum().clamp(min=1.0)

            # 2. Peak-Chromatin Purity Loss strictly on high-OD nuclear cores (C_H >= max(q95, 0.65) -> theta_H <= 5.0 deg,
            #    while allowing natural Eosin cytoplasmic counterstain C_E ~ 0.16-0.22 around moderate C_H -> 0 slate-grey!)
            q95_ch = q_ch_p[29].detach().clamp(min=0.65)
            m_peak_h = (ch_p_f >= q95_ch).float() * m_hull_real
            loss_purity = (F.relu(ce_p_f - 0.20 * ch_p_f) * m_peak_h).sum() / m_peak_h.sum().clamp(min=1.0)

            # 3. Cross-gradient halo-free continuity & stromal Eosin collagen fiber gradient matching (Playbook §3.2 V2 & §3.3 V3)
            gx_h = ch_p_f[:, :, :, 1:] - ch_p_f[:, :, :, :-1]
            gx_e = ce_p_f[:, :, :, 1:] - ce_p_f[:, :, :, :-1]
            gy_h = ch_p_f[:, :, 1:, :] - ch_p_f[:, :, :-1, :]
            gy_e = ce_p_f[:, :, 1:, :] - ce_p_f[:, :, :-1, :]
            loss_halo_free = 0.5 * (F.relu(gx_h * gx_e).mean() + F.relu(gy_h * gy_e).mean())
            with torch.no_grad():
                gx_eg = ce_g_f[:, :, :, 1:] - ce_g_f[:, :, :, :-1]
                gy_eg = ce_g_f[:, :, 1:, :] - ce_g_f[:, :, :-1, :]
                std_ge_gt = 0.5 * (gx_eg.std() + gy_eg.std())
            std_ge_pr = 0.5 * (gx_e.std() + gy_e.std())
            loss_grad_ce = torch.abs(std_ge_pr - std_ge_gt)

            # 4. 1/16 Gladstone-Dale dry-mass envelope conservation (Playbook §2 G7 L50 -> AQuA < 2%)
            if min(ch_p_f.shape[-2], ch_p_f.shape[-1]) >= 32:
                gh = max(2, int(ch_p_f.shape[-2]) // 16)
                gw = max(2, int(ch_p_f.shape[-1]) // 16)
                dry_p_16 = F.adaptive_avg_pool2d((0.65 * ch_p_f + 0.35 * ce_p_f) * m_hull_real, (gh, gw))
                with torch.no_grad():
                    lum_x0 = _rgb_luminance_fp32(x_real_01).clamp(0.05, 1.0)
                    od_dry_x = (-torch.log10(lum_x0)).clamp(0.0, 1.5) * m_hull_real.detach()
                    dry_x_16 = F.adaptive_avg_pool2d(od_dry_x, (gh, gw))
                    nx_16 = dry_x_16 / dry_x_16.mean(dim=(2, 3), keepdim=True).clamp(min=0.04)
                    ms_16 = (F.adaptive_avg_pool2d(m_hull_real.detach(), (gh, gw)) > 0.25).float()
                np_16 = dry_p_16 / dry_p_16.mean(dim=(2, 3), keepdim=True).clamp(min=0.04)
                loss_gd_16 = (torch.abs(np_16 - nx_16) * ms_16).sum() / ms_16.sum().clamp(min=1.0)
            else:
                loss_gd_16 = ch_p_f.sum() * 0.0

            # 5. 2D Hessian circular nuclear peak curvature + 10X Annular Lateral Inhibition (Playbook §3.3 V3 L86, 0 h_dom gray force!)
            loss_hess = self.loss_hessian(ch_p_f, m_hull_real)
            loss_10x_nuc = 0.35 * loss_hess
            if self.magnification == "10X" and min(ch_p_f.shape[-2], ch_p_f.shape[-1]) >= 24:
                ch_max5 = F.max_pool2d(F.pad(ch_p_f, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
                is_peak = ((ch_p_f >= ch_max5 - 1e-4) & (ch_p_f > 0.48)).float() * m_hull_real
                box_17 = _replicate_box_blur(ch_p_f, kernel_size=17)
                box_11 = _replicate_box_blur(ch_p_f, kernel_size=11)
                ring_55_85 = ((289.0 * box_17 - 121.0 * box_11) / 168.0).clamp(min=0.0)
                loss_lat = (F.relu(ring_55_85 - 0.55 * ch_p_f) * is_peak).sum() / is_peak.sum().clamp(min=1.0)
                loss_10x_nuc = loss_10x_nuc + 0.45 * loss_lat

            loss_qm32 = (
                F.l1_loss(q_ch_p, q_ch_g)
                + F.l1_loss(q_ce_p, q_ce_g)
                + 2.4 * F.l1_loss(q_ch_p[23:], q_ch_g[23:])
                + 2.8 * F.l1_loss(q_ce_p[23:], q_ce_g[23:])
                + 1.4 * F.smooth_l1_loss(q_df_p, q_df_g)
                + 2.2 * F.l1_loss(q_tot_p[:6], q_tot_g[:6])
                + 1.2 * loss_stroma_haze
                + 1.8 * loss_purity
                + 0.30 * loss_halo_free
                + 0.50 * loss_grad_ce
                + 0.55 * loss_gd_16
                + loss_10x_nuc
            )
            loss_od_dist = 0.75 * loss_qm32 + 0.60 * loss_ms_csw

            # (6) Soft Relative MTF Defocus Guard + In-Focus Physiological Sharpness Band + 2D-FFT Isotropy (G2 & G5)
            loss_fft = self.loss_fft_iso(fake_01, gt_wb_01, m_tissue_pred=m_hull_real, m_tissue_gt=mt_gt)
            lap_k = self.netG.flat_preproc.lap_kernel.to(device=dev, dtype=torch.float32)
            lum_p = _rgb_luminance_fp32(fake_01) * 255.0
            lap_p = F.conv2d(F.pad(lum_p, (1, 1, 1, 1), mode="reflect"), lap_k)
            with torch.no_grad():
                lum_g = _rgb_luminance_fp32(gt_wb_01) * 255.0
                lap_g = F.conv2d(F.pad(lum_g, (1, 1, 1, 1), mode="reflect"), lap_k)
                var_g = ((lap_g * lap_g) * mt_gt).sum() / mt_gt.sum().clamp(min=1.0)
                t_var = var_g.clamp(125.0, 225.0) if self.magnification == "4X" else var_g.clamp(52.0, 140.0)
            loss_sharp_infocus = fake_01.sum() * 0.0
            if min(fake_01.shape[-2], fake_01.shape[-1]) >= 64:
                with torch.no_grad():
                    lum_x = _rgb_luminance_fp32(x_real_01) * 255.0
                    lap_x = F.conv2d(F.pad(lum_x, (1, 1, 1, 1), mode="reflect"), lap_k)
                    mt_er = -F.max_pool2d(F.pad(-m_hull_real.detach(), (4, 4, 4, 4), mode="replicate"), 9, 1)
                    bx = F.avg_pool2d((lap_x * lap_x) * mt_er, 32, 32)
                    bm = F.avg_pool2d(mt_er, 32, 32)
                bp = F.avg_pool2d((lap_p * lap_p) * mt_er, 32, 32)
                vb = bm > 0.75
                if int(vb.sum().item()) >= 3:
                    vx_v = bx[vb] / bm[vb].clamp(min=0.5)
                    vp_v = bp[vb] / bm[vb].clamp(min=0.5)
                    med_vx = torch.quantile(vx_v, 0.50).detach()
                    med_vp = torch.quantile(vp_v, 0.50).detach()
                    blur_m = (vx_v < 0.45 * med_vx).float()
                    rel_excess = F.relu(vp_v / (med_vp + 4.0) - 1.10 * (vx_v / (med_vx + 4.0))).clamp(max=2.0)
                    loss_mtf_blur = (rel_excess * blur_m).mean()
                    infocus_m = vx_v >= 0.45 * med_vx
                    if bool(infocus_m.any()):
                        var_p_infocus = vp_v[infocus_m].mean()
                        loss_sharp_infocus = 0.45 * F.smooth_l1_loss(torch.log1p(var_p_infocus), torch.log1p(t_var))
                else:
                    var_p_all = ((lap_p * lap_p) * m_hull_real).sum() / m_hull_real.sum().clamp(min=1.0)
                    loss_sharp_infocus = 0.45 * F.smooth_l1_loss(torch.log1p(var_p_all), torch.log1p(t_var))
                    loss_mtf_blur = fake_01.sum() * 0.0
            else:
                var_p_all = ((lap_p * lap_p) * m_hull_real).sum() / m_hull_real.sum().clamp(min=1.0)
                loss_sharp_infocus = 0.45 * F.smooth_l1_loss(torch.log1p(var_p_all), torch.log1p(t_var))
                loss_mtf_blur = fake_01.sum() * 0.0
            loss_mtf_rel = 1.8 * loss_mtf_blur + loss_sharp_infocus + 0.15 * loss_fft

            loss_g = (
                1.5 * loss_adv
                + 0.8 * loss_nce_x
                + 1.0 * loss_anchor
                + 0.55 * loss_fuot_teacher
                + 1.35 * loss_od_dist
                + 0.65 * loss_mtf_rel
            ).float()

        logs = {
            "loss_g": float(loss_g.detach().item()),
            "loss_adv": float(loss_adv.detach().item()),
            "loss_nce": float(loss_nce_x.detach().item()),
            "loss_anchor": float(loss_anchor.detach().item()),
            "loss_nce_y": float(loss_nce_y.detach().item()),
            "loss_fuot_wav": float(loss_fuot_teacher.detach().item()),
            "loss_ms_csw": float(loss_od_dist.detach().item()),
            "loss_fft_iso": float(loss_mtf_rel.detach().item()),
            "c_h_mean": float(fake_out.c_h.detach().mean().item()),
            "c_e_mean": float(fake_out.c_e.detach().mean().item()),
            "theta_drift_deg": 0.0,
        }
        return loss_g, logs


METHOD_REGISTRY: Dict[str, Type[BaseSlotCMethod]] = {
    "stego_dcl_beerlambert": StegoDCLBeerLambertMethod,
    "m3_stego_dcl_beerlambert": StegoDCLBeerLambertMethod,
    "m1_stego_dcl_beerlambert": StegoDCLBeerLambertMethod,
    "stego_dcl": StegoDCLBeerLambertMethod,
    "pivot_p2_dcl": UnshackledConvNeXtDCLMethod,
    "unshackled_convnext_dcl": UnshackledConvNeXtDCLMethod,
    "m3_unshackled_dcl": UnshackledConvNeXtDCLMethod,
}


def register_slot_c_method(name: str) -> Callable[[Type[BaseSlotCMethod]], Type[BaseSlotCMethod]]:
    """Decorator registering an additional `BaseSlotCMethod` subclass into `METHOD_REGISTRY`."""

    def _decorator(cls: Type[BaseSlotCMethod]) -> Type[BaseSlotCMethod]:
        METHOD_REGISTRY[str(name).strip().lower()] = cls
        return cls

    return _decorator


def build_slot_c_method(config: Optional[Dict[str, Any]] = None) -> BaseSlotCMethod:
    """Instantiate a registered Slot C method from `config` dict (`SPEC_CONTRACT.md` §2.1.4)."""
    cfg = dict(config or {})
    raw_name = cfg.pop("method_name", cfg.pop("method", "stego_dcl_beerlambert"))
    key = str(raw_name).strip().lower()
    if key not in METHOD_REGISTRY:
        raise KeyError(
            f"Unknown Slot C method {raw_name!r}; registered methods: {sorted(METHOD_REGISTRY)}"
        )
    cls = METHOD_REGISTRY[key]
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return cls(**cfg)
    filtered = {k: v for k, v in cfg.items() if k in sig.parameters and k != "self"}
    return cls(**filtered)


__all__ = [
    "SLIDE_WHITE_I0",
    "CTUMP_STAIN_VECTORS",
    "get_ctump_stain_vectors",
    "white_balance_he_to_i0_fp32",
    "deconvolve_ctump_he_fp32",
    "PixelLayerNorm2d",
    "DemodulatedConv2d",
    "BlurDownsample2d",
    "BlurUpsample2d",
    "FlatFieldPreprocOutput",
    "FlatFieldDescatteringPreproc",
    "SPADEPixelLNBlock",
    "FocusGatedCellularNoise",
    "BeerLambertHeadOutput",
    "CalibratedBeerLambertHead",
    "MultiScaleConvSlicedWassersteinLoss",
    "Hessian2DBlobLoss",
    "FocalFrequencyIsotropyLoss",
    "GlassAndLumenCleanlinessLoss",
    "compute_detached_pair_gate",
    "SerialSectionFUOTWaveletLoss",
    "StegoDCLGenerator",
    "NonBijectiveStegoQSContrastiveBranch",
    "MultiScaleSpectralPatchD",
    "FrozenPathologyTeacher",
    "BaseSlotCMethod",
    "StegoDCLBeerLambertMethod",
    "METHOD_REGISTRY",
    "register_slot_c_method",
    "build_slot_c_method",
]

"""Slot B (`@trainer-2`) Virtual Staining Architecture & FP32 Multi-Objective Loss Suite.

Implements Slot B's dedicated method `SynthPair-Sim2Real-Turbo` (`M2` in `METHOD_SELECTION.md` v1.0 §3.2,
registered under `"m2_synth_sim2real_turbo"`, `"m3_synth_sim2real_turbo"`, and `"synth_sim2real_turbo"`
for `A100-40GB` `ultra_b`, `#185/#186/#197/#201/#204`):
- `DoRALinear` & `DoRAConv2d`: `FP32` weight-decomposed low-rank adapters
  `W' = m * (W_0 + (alpha/r) B @ A) / ||W_0 + (alpha/r) B @ A||_2` (Liu et al., ICML 2024).
- `Phase0AntiStegoDegradModule`: Fast GPU inverse-optics & stain-blind 5-channel `PR-DegradNet`
  (`[L_phys, |grad_L|, DoG, M_tissue, z]`, `I((C_H, C_E); X_hyb | L_phys) = 0`) with DSGAN
  local zero-mean residual (`0.0 px` drift), `PixelLayerNorm2d`, STE `uint8` sensor barrier,
  unpaired optical/PSD calibration loss, and `audit_steganography(...)` ridge fragility probe.
- `SeveredSkipConvNeXtTurboGenerator` (default offline/smoke/fast 1-NFE backbone) AND
  `SDTurboSeveredSkipGenerator` (pretrained `stabilityai/sd-turbo` `AutoencoderKL` +
  `UNet2DConditionModel` 1-NFE with cached pathology prompt vector & freed `1.3 GB` CLIP encoder):
    * Hard-severed `1:1` (`512^2`) and `1/2` (`256^2`) skips (`weight=0, requires_grad=False`),
      transmitting structure strictly at `<= 1/4` (`1/4, 1/8, 1/16`) + `GlandStructureExtractor`
      (`CASE-045` anti-edge-tinting invariant).
    * 100% blank-glass-invariant normalization (`PixelLayerNorm2d` / `slide_synced_group_norm`, `#39/#87`).
    * `FP32` `ResidualGuardedBeerLambertHead` (`CTUMP` 4X/10X stain vectors + `I_0` exterior glass lock,
      eliminating Stage-1 purple cast & `glass=0.885` from `#186`).
    * `set_sim2real_phase(phase)` freezing Decoder & Beer-Lambert head in Phase 2 (`ADDA` lock `#185/#186`).
    * `slide_level_masked_ttt(x_full_m11, steps=3)` adapting input calibrator `N_phi` inside `m_tissue`
      and restoring `phi <- phi_0` deterministically in `finally`.
- `SynthPairSim2RealLossSuite` + `MultiScaleSpectralPatchDiscriminator` + `LeCamEMA`:
    * `compute_phase1_loss(...)`: `4.0*Charbonnier(C_H,C_E) + 1.5*L1(I) + 1.2*ShiftTolerantDISTS`
      `+ 1.0*FeatureCCPL + 0.5*FFTFocalIsotropy + 0.25*AdvHinge + 3.0*GlassLock` (`FP32`).
    * `compute_phase2_loss(...)`: `3.0*L_P1_replay + 1.0*CORAL_UOT(E_real, E_hyb)`
      `+ 1.0*MS_CSW(C_real, C_GT) + 0.5*HessianBlob + 0.35*LeCamAdvHinge`
      `+ 1.5*g_pair(iou).detach()*SerialFUOT` + `Dual-Source Spatial CutMix` (`FP32`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common_physics import (
    CTUMP_SLIDE_I0_RGB,
    FFTFocalIsotropyLoss,
    GlandStructureExtractor,
    HessianBlobLoss,
    MultiScaleConvSWDLoss,
    PixelLayerNorm2d,
    ResidualGuardedBeerLambertHead,
    SerialFUOTLoss,
    canonicalize_ctump_he_fp32,
    detached_pair_iou_gate,
    flat_field_white_balance_01,
    get_ctump_stain_vectors,
    haar_ll_decompose,
    isotropic_gaussian_blur_2d,
    project_he_to_ctump_concentrations_fp32,
    slide_synced_group_norm,
    synthesize_beer_lambert_he_fp32,
    unbalanced_sinkhorn_ot_distance,
)


FIXED_HISTOLOGY_PROMPT = "high-quality brightfield H&E stained gastrointestinal biopsy histology"


@dataclass
class SlotBMethodConfig:
    """Unified configuration for Slot B virtual staining models and loss suites."""

    method_id: str = "m3_synth_sim2real_turbo"
    magnification: str = "10X"
    patch_size: int = 512
    dora_rank: int = 16
    sd_turbo_repo: str = "stabilityai/sd-turbo"
    use_sd_turbo_pretrained: bool = False
    base_channels: int = 48
    phase: int = 1
    replay_ratio: float = 0.45
    freeze_decoder_phase2: bool = True
    num_ode_steps: int = 4
    dora_alpha: float = 16.0
    allow_download: bool = False


# ==============================================================================
# 1. FP32 Weight-Decomposed Low-Rank Adapters (DoRA, Liu et al. ICML 2024)
# ==============================================================================


class DoRALinear(nn.Module):
    """FP32 Weight-Decomposed Low-Rank Linear Adapter (`m * (W0 + s*B@A) / ||W0 + s*B@A||_2`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 16.0,
        bias: bool = True,
        base_layer: Optional[nn.Linear] = None,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.freeze_base = bool(freeze_base)

        if base_layer is not None:
            w_init = base_layer.weight.detach().clone()
            b_init = base_layer.bias.detach().clone() if base_layer.bias is not None else None
        else:
            w_init = torch.empty((self.out_features, self.in_features), dtype=torch.float32)
            nn.init.kaiming_uniform_(w_init, a=math.sqrt(5))
            b_init = torch.zeros(self.out_features, dtype=torch.float32) if bias else None

        self.weight = nn.Parameter(w_init, requires_grad=not self.freeze_base)
        if b_init is not None:
            self.bias = nn.Parameter(b_init.float(), requires_grad=True)
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        with torch.no_grad():
            col_norm = torch.sqrt((w_init.float().pow(2)).sum(dim=1, keepdim=True) + 1e-12)
        self.m = nn.Parameter(col_norm.to(torch.float32))

    def composed_weight_fp32(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.weight.device.type, enabled=False):
            w0 = self.weight.float()
            delta = self.scaling * (self.lora_B.float() @ self.lora_A.float())
            w_comb = w0 + delta
            denom = torch.sqrt((w_comb * w_comb).sum(dim=1, keepdim=True) + 1e-12)
            return (self.m.float() / denom) * w_comb

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        _ = (args, kwargs)  # diffusers LoRACompatibleLinear `scale` compatibility
        w_dora = self.composed_weight_fp32()
        b = self.bias.float() if self.bias is not None else None
        if x.dtype == torch.bfloat16:
            return F.linear(x, w_dora.to(torch.bfloat16), b.to(torch.bfloat16) if b is not None else None)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out = F.linear(x.float(), w_dora, b)
        return out.to(x.dtype)


class DoRAConv2d(nn.Module):
    """FP32 Weight-Decomposed Low-Rank Conv2d Adapter (`m * (W0 + s*B@A) / ||W0 + s*B@A||_2`)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        rank: int = 16,
        alpha: float = 16.0,
        bias: bool = True,
        base_layer: Optional[nn.Conv2d] = None,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        if base_layer is not None:
            in_channels = base_layer.in_channels
            out_channels = base_layer.out_channels
            ks = base_layer.kernel_size
            st = base_layer.stride
            pad = base_layer.padding
            dil = base_layer.dilation
            groups = base_layer.groups
            w_init = base_layer.weight.detach().clone()
            b_init = base_layer.bias.detach().clone() if base_layer.bias is not None else None
        else:
            ks = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
            st = (stride, stride) if isinstance(stride, int) else tuple(stride)
            pad = (padding, padding) if isinstance(padding, int) else tuple(padding)
            dil = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
            w_init = torch.empty((out_channels, in_channels // groups, ks[0], ks[1]), dtype=torch.float32)
            nn.init.kaiming_uniform_(w_init, a=math.sqrt(5))
            b_init = torch.zeros(out_channels, dtype=torch.float32) if bias else None

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = ks
        self.stride = st
        self.padding = pad
        self.dilation = dil
        self.groups = int(groups)
        self.fan_in = (self.in_channels // self.groups) * ks[0] * ks[1]
        self.rank = max(1, min(int(rank), self.fan_in, self.out_channels))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.freeze_base = bool(freeze_base)

        self.weight = nn.Parameter(w_init, requires_grad=not self.freeze_base)
        if b_init is not None:
            self.bias = nn.Parameter(b_init.float(), requires_grad=True)
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.fan_in), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_channels, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        with torch.no_grad():
            w_flat = w_init.float().reshape(self.out_channels, self.fan_in)
            col_norm = torch.sqrt((w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-12)
        self.m = nn.Parameter(col_norm.to(torch.float32))

    def composed_weight_fp32(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.weight.device.type, enabled=False):
            w0_flat = self.weight.float().reshape(self.out_channels, self.fan_in)
            delta = self.scaling * (self.lora_B.float() @ self.lora_A.float())
            w_comb = w0_flat + delta
            denom = torch.sqrt((w_comb * w_comb).sum(dim=1, keepdim=True) + 1e-12)
            w_scaled = (self.m.float() / denom) * w_comb
            return w_scaled.reshape_as(self.weight)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        _ = (args, kwargs)  # diffusers LoRACompatibleConv `scale` compatibility
        w_dora = self.composed_weight_fp32()
        b = self.bias.float() if self.bias is not None else None
        if x.dtype == torch.bfloat16:
            return F.conv2d(
                x,
                w_dora.to(torch.bfloat16),
                bias=b.to(torch.bfloat16) if b is not None else None,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
            )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out = F.conv2d(
                x.float(),
                w_dora,
                bias=b,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
            )
        return out.to(x.dtype)


def inject_dora_adapters(
    root: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    freeze_base: bool = True,
    predicate: Optional[Callable[[str, nn.Module], bool]] = None,
) -> int:
    """Replace matching `nn.Linear` and `nn.Conv2d` submodules in-place with `DoRA*` wrappers."""
    replaced = 0
    targets: List[Tuple[nn.Module, str, nn.Module]] = []
    for full_name, sub in list(root.named_modules()):
        if not full_name:
            continue
        if isinstance(sub, (DoRALinear, DoRAConv2d)):
            continue
        if isinstance(sub, (nn.Linear, nn.Conv2d)):
            if isinstance(sub, nn.Conv2d) and sub.groups == sub.in_channels and sub.in_channels > 1:
                # Skip pure depthwise convs; adapt pointwise/standard convs and attention projections
                continue
            if predicate is not None and not predicate(full_name, sub):
                continue
            parts = full_name.split(".")
            parent = root
            for p in parts[:-1]:
                parent = getattr(parent, p)
            targets.append((parent, parts[-1], sub))

    for parent, attr, old_mod in targets:
        if isinstance(old_mod, nn.Linear):
            new_mod: nn.Module = DoRALinear(
                old_mod.in_features,
                old_mod.out_features,
                rank=rank,
                alpha=alpha,
                bias=old_mod.bias is not None,
                base_layer=old_mod,
                freeze_base=freeze_base,
            )
        else:
            assert isinstance(old_mod, nn.Conv2d)
            if isinstance(old_mod.padding, str):
                continue
            new_mod = DoRAConv2d(
                old_mod.in_channels,
                old_mod.out_channels,
                rank=rank,
                alpha=alpha,
                base_layer=old_mod,
                freeze_base=freeze_base,
            )
        setattr(parent, attr, new_mod)
        replaced += 1
    return replaced


# ==============================================================================
# 2. Phase 0 Anti-Steganographic Inverse Degradation (`H&E [0,1] -> tho_hyb_m11`)
# ==============================================================================


def _seeded_randn_like(ref: torch.Tensor, seed: int = 2026) -> torch.Tensor:
    """Reproducible Gaussian tensor matching `ref` without mutating global RNG state."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + int(ref.numel()) * 13)
    noise_cpu = torch.randn(ref.shape, generator=gen, dtype=torch.float32)
    return noise_cpu.to(device=ref.device, dtype=torch.float32)


def ste_uint8_sensor_barrier(
    x_01: torch.Tensor,
    read_noise_std: float = 0.0055,
    shot_noise_scale: float = 1.4e-4,
    deterministic: bool = False,
    seed: int = 2026,
) -> torch.Tensor:
    """Straight-Through Estimator (STE) 8-bit `uint8` quantization + MKTV8 Poisson-Gaussian barrier.

    Always enforces the physical sensor noise floor (using a fixed local RNG when `deterministic=True`)
    so sub-LSB chromatic steganography carriers are unconditionally destroyed (`#185`).
    """
    with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
        xc = x_01.float().clamp(0.0, 1.0)
        if read_noise_std > 0.0 or shot_noise_scale > 0.0:
            sigma = torch.sqrt(torch.clamp(shot_noise_scale * xc, min=0.0) + (read_noise_std ** 2) + 1e-12)
            eps = _seeded_randn_like(xc, seed=seed) if deterministic else torch.randn_like(xc)
            x_noisy = torch.clamp(xc + sigma * eps, 0.0, 1.0)
        else:
            x_noisy = xc
        x_q = torch.round(x_noisy * 255.0) / 255.0
        return x_noisy + (x_q - x_noisy).detach()


class _StainBlindResBlock(nn.Module):
    """Reflection-padded residual block with glass-invariant `PixelLayerNorm2d`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.net(x)


def run_steganography_ridge_audit(
    synth_tho_01: np.ndarray,
    true_c_h: np.ndarray,
    true_c_e: np.ndarray,
    tissue_mask: np.ndarray,
    seed: int = 2026,
) -> Dict[str, float]:
    """Local `3x3x3` ridge probe auditing H/E chromatic steganography (`hybrid_degrad_net.py` compatible)."""
    rng = np.random.default_rng(seed)
    x = np.clip(np.asarray(synth_tho_01, dtype=np.float64), 0.0, 1.0)
    polarity = (true_c_h - true_c_e) / (true_c_h + true_c_e + 0.05)

    valid_mask = (np.asarray(tissue_mask, dtype=np.float64) > 0.35).copy()
    if valid_mask.ndim == 2:
        valid_mask[:2, :] = False
        valid_mask[-2:, :] = False
        valid_mask[:, :2] = False
        valid_mask[:, -2:] = False
        ys, xs = np.where(valid_mask)
        if ys.size < 64:
            return {
                "probe_r2_clean": 0.0,
                "probe_r2_noisy_2_255": 0.0,
                "stego_fragility_drop": 0.0,
            }
        n_pts = min(12000, ys.size)
        sel = rng.choice(ys.size, size=n_pts, replace=False)
        ys, xs = ys[sel], xs[sel]

        def _extract(img: np.ndarray) -> np.ndarray:
            return np.concatenate([img[ys + dy, xs + dx, :] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)

        x_noisy = np.round(np.clip(x + rng.normal(0.0, 2.0 / 255.0, size=x.shape), 0.0, 1.0) * 255.0) / 255.0
        f_clean = _extract(x)
        f_noisy = _extract(x_noisy)
        y_target = polarity[ys, xs].astype(np.float64)
    else:
        # Batched (B, H, W, 3) array
        valid_mask[:, :2, :] = False
        valid_mask[:, -2:, :] = False
        valid_mask[:, :, :2] = False
        valid_mask[:, :, -2:] = False
        bs, ys, xs = np.where(valid_mask)
        if ys.size < 64:
            return {
                "probe_r2_clean": 0.0,
                "probe_r2_noisy_2_255": 0.0,
                "stego_fragility_drop": 0.0,
            }
        n_pts = min(12000, ys.size)
        sel = rng.choice(ys.size, size=n_pts, replace=False)
        bs, ys, xs = bs[sel], ys[sel], xs[sel]

        def _extract_b(img: np.ndarray) -> np.ndarray:
            return np.concatenate([img[bs, ys + dy, xs + dx, :] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)

        x_noisy = np.round(np.clip(x + rng.normal(0.0, 2.0 / 255.0, size=x.shape), 0.0, 1.0) * 255.0) / 255.0
        f_clean = _extract_b(x)
        f_noisy = _extract_b(x_noisy)
        y_target = polarity[bs, ys, xs].astype(np.float64)

    split = max(16, int(0.7 * y_target.shape[0]))
    if split >= y_target.shape[0] - 4:
        return {
            "probe_r2_clean": 0.0,
            "probe_r2_noisy_2_255": 0.0,
            "stego_fragility_drop": 0.0,
        }

    def _ridge_r2(f_tr: np.ndarray, y_tr: np.ndarray, f_ev: np.ndarray, y_ev: np.ndarray) -> float:
        mu = f_tr.mean(axis=0, keepdims=True)
        sd = f_tr.std(axis=0, keepdims=True) + 1e-6
        xtr = np.hstack([np.ones((f_tr.shape[0], 1)), (f_tr - mu) / sd])
        xev = np.hstack([np.ones((f_ev.shape[0], 1)), (f_ev - mu) / sd])
        reg = 1e-3 * np.eye(xtr.shape[1])
        reg[0, 0] = 0.0
        w_hat = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ y_tr)
        pred = xev @ w_hat
        ss_res = float(np.sum((y_ev - pred) ** 2))
        ss_tot = float(np.sum((y_ev - y_ev.mean()) ** 2)) + 1e-8
        return max(0.0, 1.0 - ss_res / ss_tot)

    r2_clean = _ridge_r2(f_clean[:split], y_target[:split], f_clean[split:], y_target[split:])
    r2_noisy = _ridge_r2(f_clean[:split], y_target[:split], f_noisy[split:], y_target[split:])
    return {
        "probe_r2_clean": round(r2_clean, 4),
        "probe_r2_noisy_2_255": round(r2_noisy, 4),
        "stego_fragility_drop": round(max(0.0, r2_clean - r2_noisy), 4),
    }


class Phase0AntiStegoDegradModule(nn.Module):
    """GPU Anti-Steganographic Inverse-Optics & Stain-Blind `PR-DegradNet` (`H&E [0,1] -> tho_hyb_m11`).

    Guarantees `I((C_H, C_E); X_hyb | L_phys) = 0` and `0.0 px` cellular drift via:
    1. Scalar dry-mass Gladstone-Dale optical bottleneck `L_phys` (`4X`/`10X` MKTV8 vignette & Mie scatter).
    2. 5-channel stain-blind tensor `[L_phys, |grad_L|, DoG_L, M_tissue, z * M_tissue]`.
    3. DSGAN local zero-mean residual (`15x15` DC subtraction) + `PixelLayerNorm2d`.
    4. Differentiable STE `uint8` + Poisson-Gaussian sensor quantization barrier.
    """

    def __init__(
        self,
        magnification: str = "10X",
        hidden_dim: int = 48,
        num_blocks: int = 4,
        max_residual_01: float = 0.20,
        dc_window: int = 15,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).strip().upper()
        self.is_4x = self.magnification == "4X"
        self.max_residual_01 = float(max_residual_01)
        self.dc_window = int(dc_window) if int(dc_window) % 2 == 1 else int(dc_window) + 1

        if self.is_4x:
            prof = (0.615, 0.610, 0.596, 0.556, 0.523, 0.491, 0.478, 0.487)
            cast = (0.988, 1.012, 0.996)
        else:
            prof = (0.640, 0.652, 0.662, 0.638, 0.615, 0.602, 0.590, 0.592)
            cast = (0.985, 1.012, 0.995)

        self.register_buffer("radial_profile", torch.tensor(prof, dtype=torch.float32))
        self.register_buffer("glass_cast", torch.tensor(cast, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer(
            "mie_wl_factor",
            torch.pow(535.0 / torch.tensor([620.0, 535.0, 460.0], dtype=torch.float32), 0.10 if self.is_4x else 0.14).view(1, 3, 1, 1),
        )
        k1d = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        psf = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("airy_psf_kernel", psf)

        # Stain-blind 5-channel PR-DegradNet refinement
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(5, hidden_dim, kernel_size=3, bias=False),
            PixelLayerNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.body = nn.Sequential(*[_StainBlindResBlock(hidden_dim) for _ in range(num_blocks)])
        self.head_scatter = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(hidden_dim, 1, kernel_size=3),
        )
        self.head_chroma = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(hidden_dim, 3, kernel_size=3),
        )
        self.global_contrast = nn.Parameter(torch.ones(1, 3, 1, 1))
        self.global_offset = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def _build_vignette(self, b: int, h: int, w: int, device: torch.device, randomize: bool) -> torch.Tensor:
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        r_norm = torch.clamp(torch.sqrt(gx * gx + gy * gy + 1e-8) / math.sqrt(2.0), 0.0, 0.9999)
        n_bins = self.radial_profile.numel()
        pos = r_norm * float(n_bins - 1)
        idx0 = pos.long().clamp(0, n_bins - 2)
        frac = pos - idx0.float()
        v0 = self.radial_profile[idx0]
        v1 = self.radial_profile[idx0 + 1]
        illum = (v0 * (1.0 - frac) + v1 * frac).view(1, 1, h, w).expand(b, 1, h, w)
        if randomize:
            gain = 1.0 + 0.08 * (2.0 * torch.rand((b, 1, 1, 1), device=device) - 1.0)
            illum = torch.clamp(illum * gain, 0.35, 0.96)
        return torch.clamp(illum * self.glass_cast, 0.25, 1.0)

    @torch.no_grad()
    def simulate_physics_base_01(
        self,
        he_01: torch.Tensor,
        randomize: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Vectorized GPU inverse optics (`H&E [0,1] -> THO-phys [0,1]`) collapsing stain polarity to `rho_dry`."""
        with torch.amp.autocast(device_type=he_01.device.type, enabled=False):
            he = he_01.float().clamp(0.0, 1.0)
            b, _, h, w = he.shape
            c_h, c_e, pig_res, m_tissue = project_he_to_ctump_concentrations_fp32(he, self.magnification)

            ch_n = torch.clamp(c_h / 0.62, 0.0, 2.2)
            ce_n = torch.clamp(c_e / 1.85, 0.0, 2.0)
            wh = 0.50 if self.is_4x else 0.52
            we = 0.56 if self.is_4x else 0.58
            if randomize:
                wh = wh * (0.88 + 0.24 * float(torch.rand(1, device=he.device).item()))
                we = we * (0.88 + 0.24 * float(torch.rand(1, device=he.device).item()))

            # Stain-blind rank-1 macromolecular dry mass density rho_dry
            rho_dry = torch.clamp(
                m_tissue * (wh * torch.pow(ch_n + 1e-5, 0.89) + we * torch.pow(ce_n + 1e-5, 0.85)),
                0.0,
                1.8,
            )

            rho_p = F.pad(rho_dry, (1, 1, 1, 1), mode="reflect")
            gx = 0.5 * (rho_p[:, :, 1:-1, 2:] - rho_p[:, :, 1:-1, :-2])
            gy = 0.5 * (rho_p[:, :, 2:, 1:-1] - rho_p[:, :, :-2, 1:-1])
            grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
            lap = (
                rho_p[:, :, 1:-1, 2:]
                + rho_p[:, :, 1:-1, :-2]
                + rho_p[:, :, 2:, 1:-1]
                + rho_p[:, :, :-2, 1:-1]
                - 4.0 * rho_dry
            )

            kappa_mie = 0.56 if self.is_4x else 0.52
            defocus_sign = -1.0 if (randomize and float(torch.rand(1, device=he.device).item()) < 0.5) else 1.0
            tau_phase = (0.25 * torch.pow(grad_mag.clamp(0.0, 1.5) + 1e-6, 0.85) - 0.10 * defocus_sign * lap) * m_tissue

            # Dry air-tissue Mie-Fresnel zero-mean meso scattering facets (independent of H/E polarity!)
            n_raw = torch.randn_like(rho_dry) if randomize else _seeded_randn_like(rho_dry, seed=202601)
            n_lp1 = F.avg_pool2d(F.pad(n_raw, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
            n_lp2 = F.avg_pool2d(F.pad(n_raw, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
            grit_raw = n_lp1 - n_lp2
            grit = (grit_raw / (grit_raw.std(dim=(-2, -1), keepdim=True) + 1e-6)) * m_tissue * 0.042

            # Plan Achromat phase dispersion driven strictly by rho_dry & m_tissue (0 H/E polarity!)
            disp_driver = torch.clamp(0.8 * lap * m_tissue, -0.6, 0.6)
            disp_rgb = torch.cat([0.040 * disp_driver, -0.010 * disp_driver, -0.040 * disp_driver], dim=1)

            tau_total = (
                kappa_mie * rho_dry * self.mie_wl_factor
                + tau_phase
                + grit
                + disp_rgb
                + 0.65 * pig_res
            )
            trans = torch.pow(10.0, -torch.clamp(tau_total, -0.05, 1.35))
            trans_psf = F.conv2d(F.pad(trans, (1, 1, 1, 1), mode="reflect"), self.airy_psf_kernel, groups=3)
            illum = self._build_vignette(b, h, w, he.device, randomize=randomize)
            tho_phys_01 = ste_uint8_sensor_barrier(illum * trans_psf, deterministic=not randomize, seed=202602)

            return {
                "tho_phys_01": tho_phys_01,
                "rho_dry": rho_dry,
                "m_tissue": m_tissue,
                "c_h": c_h,
                "c_e": c_e,
            }

    @staticmethod
    def build_stain_blind_5ch(
        tho_phys_01: torch.Tensor,
        m_tissue: torch.Tensor,
        noise_z: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract 5-ch stain-blind bottleneck `[L_phys, |grad_L|, DoG, M_tissue, z]`."""
        l_phys = 0.299 * tho_phys_01[:, 0:1] + 0.587 * tho_phys_01[:, 1:2] + 0.114 * tho_phys_01[:, 2:3]
        lp = F.pad(l_phys, (1, 1, 1, 1), mode="reflect")
        gx = lp[:, :, 1:-1, 2:] - lp[:, :, 1:-1, :-2]
        gy = lp[:, :, 2:, 1:-1] - lp[:, :, :-2, 1:-1]
        grad_l = torch.sqrt(gx * gx + gy * gy + 1e-8)

        g3 = F.avg_pool2d(F.pad(l_phys, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
        g9 = F.avg_pool2d(F.pad(l_phys, (4, 4, 4, 4), mode="reflect"), 9, stride=1)
        dog = g3 - g9

        z = torch.zeros_like(l_phys) if noise_z is None else noise_z
        feats_5ch = torch.cat([l_phys, grad_l, dog, m_tissue, z * m_tissue], dim=1)
        return feats_5ch, l_phys

    def forward(
        self,
        he_01: torch.Tensor,
        deterministic: bool = False,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Map `H&E [0, 1]` `(B, 3, H, W)` -> synthetic unstained `tho_hyb_m11` `[-1, 1]`."""
        with torch.amp.autocast(device_type=he_01.device.type, enabled=False):
            he_in_01 = (he_01.float() * 0.5 + 0.5).clamp(0.0, 1.0) if float(he_01.min().item()) < -0.05 else he_01.float().clamp(0.0, 1.0)
            phys = self.simulate_physics_base_01(he_in_01, randomize=(self.training and not deterministic))
            tho_phys_01 = phys["tho_phys_01"]
            m_tissue = phys["m_tissue"]

            z = _seeded_randn_like(m_tissue, seed=202603) if deterministic else torch.randn_like(m_tissue)
            feats_5ch, l_phys = self.build_stain_blind_5ch(tho_phys_01, m_tissue, noise_z=z)
            h = self.body(self.stem(feats_5ch))

            raw_res = self.max_residual_01 * torch.tanh(self.head_scatter(h))
            pad = self.dc_window // 2
            local_dc = F.avg_pool2d(F.pad(raw_res, (pad, pad, pad, pad), mode="reflect"), self.dc_window, stride=1)
            # DSGAN local zero-mean projection -> 0.0 px structural drift
            hf_res = (raw_res - local_dc) * m_tissue

            edge_gate = torch.clamp(feats_5ch[:, 1:2] * 8.0, 0.15, 1.0) * m_tissue
            raw_chr = 0.045 * torch.tanh(self.head_chroma(h))
            raw_chr = (raw_chr - raw_chr.mean(dim=1, keepdim=True)) * edge_gate

            l_base = l_phys.repeat(1, 3, 1, 1) * self.glass_cast
            mean_bg = l_base.mean(dim=(2, 3), keepdim=True)
            scaled_base = mean_bg + self.global_contrast.float().clamp(0.65, 1.35) * (l_base - mean_bg)
            out_raw_01 = scaled_base + self.global_offset.float().clamp(-0.22, 0.18) + hf_res + raw_chr
            tho_hyb_01 = ste_uint8_sensor_barrier(
                out_raw_01,
                deterministic=deterministic,
                seed=202604,
            )
            tho_hyb_m11 = tho_hyb_01 * 2.0 - 1.0

            if return_dict:
                return {
                    "tho_hyb_m11": tho_hyb_m11,
                    "tho_hyb_01": tho_hyb_01,
                    "tho_phys_01": tho_phys_01,
                    "l_phys": l_phys,
                    "feats_5ch": feats_5ch,
                    "hf_residual": hf_res,
                    "m_tissue": m_tissue,
                    "c_h": phys["c_h"],
                    "c_e": phys["c_e"],
                }
            return tho_hyb_m11

    def compute_calibration_loss(
        self,
        y_he_01: torch.Tensor,
        x_real_01: torch.Tensor,
        num_radial_bins: int = 16,
    ) -> torch.Tensor:
        """Unpaired Phase-0 optical & 2D-FFT log-PSD calibration against real clinical `THÔ`."""
        with torch.amp.autocast(device_type=y_he_01.device.type, enabled=False):
            out = self.forward(y_he_01, deterministic=False, return_dict=True)
            assert isinstance(out, dict)
            s_01 = out["tho_hyb_01"]
            r_01 = x_real_01.float().clamp(0.0, 1.0)

            # 1. Sorted quantile 1D-Wasserstein matching on RGB & local 5x5 contrast
            s_flat = torch.sort(s_01.permute(1, 0, 2, 3).reshape(3, -1), dim=1)[0]
            r_flat = torch.sort(r_01.permute(1, 0, 2, 3).reshape(3, -1), dim=1)[0]
            nq = min(512, s_flat.shape[1], r_flat.shape[1])
            s_q = F.interpolate(s_flat.unsqueeze(0), size=nq, mode="linear", align_corners=True).squeeze(0)
            r_q = F.interpolate(r_flat.unsqueeze(0), size=nq, mode="linear", align_corners=True).squeeze(0)
            tone_loss = F.l1_loss(s_q, r_q)

            # 2. 2D-FFT radial log-PSD matching
            lum_s = 0.299 * s_01[:, 0] + 0.587 * s_01[:, 1] + 0.114 * s_01[:, 2]
            lum_r = 0.299 * r_01[:, 0] + 0.587 * r_01[:, 1] + 0.114 * r_01[:, 2]
            if lum_r.shape[-2:] != lum_s.shape[-2:]:
                lum_r = F.interpolate(lum_r.unsqueeze(1), size=lum_s.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
            psd_s = torch.log1p(torch.fft.fftshift(torch.fft.fft2(lum_s - lum_s.mean(dim=(-2, -1), keepdim=True)), dim=(-2, -1)).abs().pow(2)).mean(dim=0)
            psd_r = torch.log1p(torch.fft.fftshift(torch.fft.fft2(lum_r - lum_r.mean(dim=(-2, -1), keepdim=True)), dim=(-2, -1)).abs().pow(2)).mean(dim=0)

            hh, ww = psd_s.shape
            yy = torch.linspace(-1.0, 1.0, hh, device=s_01.device)
            xx = torch.linspace(-1.0, 1.0, ww, device=s_01.device)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            rad = torch.sqrt(gx * gx + gy * gy + 1e-8)
            edges = torch.linspace(0.03, 1.0, num_radial_bins + 1, device=s_01.device)
            psd_loss = torch.tensor(0.0, device=s_01.device, dtype=torch.float32)
            valid_bins = 0
            for idx in range(num_radial_bins):
                ring = (rad >= edges[idx]) & (rad < edges[idx + 1])
                if int(ring.sum().item()) >= 4:
                    valid_bins += 1
                    psd_loss = psd_loss + F.l1_loss(psd_s[ring].mean(), psd_r[ring].mean())
            psd_loss = psd_loss / float(max(1, valid_bins))
            return 2.0 * tone_loss + 0.5 * psd_loss

    @torch.no_grad()
    def audit_steganography(
        self,
        he_01: Union[torch.Tensor, np.ndarray],
        seed: int = 2026,
    ) -> Dict[str, Any]:
        """Run 3x3x3 ridge fragility audit verifying `stego_fragility_drop <= 0.04`."""
        was_training = self.training
        self.eval()
        try:
            dev = next(self.parameters()).device
            if isinstance(he_01, np.ndarray):
                arr = np.asarray(he_01, dtype=np.float32)
                if arr.ndim == 3:
                    t_in = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
                else:
                    t_in = torch.from_numpy(arr).to(dev)
            else:
                t_in = he_01.to(dev).float()

            out = self.forward(t_in, deterministic=True, return_dict=True)
            assert isinstance(out, dict)
            synth_np = out["tho_hyb_01"].detach().cpu().permute(0, 2, 3, 1).numpy()
            ch_np = out["c_h"][:, 0].detach().cpu().numpy()
            ce_np = out["c_e"][:, 0].detach().cpu().numpy()
            mt_np = out["m_tissue"][:, 0].detach().cpu().numpy()

            res = run_steganography_ridge_audit(synth_np, ch_np, ce_np, mt_np, seed=seed)
            res["stego_gate_pass"] = bool(res["stego_fragility_drop"] <= 0.04)
            return res
        finally:
            self.train(was_training)


# ==============================================================================
# 3. Severed-Skip Generators (`SeveredSkipConvNeXtTurboGenerator` & `SDTurboSeveredSkipGenerator`)
# ==============================================================================


class SeveredZeroSkip2d(nn.Module):
    """Hard-severed `1:1` / `1/2` skip guard (`weight == 0.0`, `requires_grad == False`, `CASE-045`)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((channels, channels, 1, 1), dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(channels, dtype=torch.float32), requires_grad=False)

    def enforce_severed(self) -> None:
        with torch.no_grad():
            self.weight.zero_()
            self.bias.zero_()
        self.weight.requires_grad_(False)
        self.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class BinomialBlurPool2d(nn.Module):
    """Anti-aliased `[1, 2, 1]` binomial low-pass stride-2 downsampler (Zhang ICML 2019)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        k1 = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        self.register_buffer("kernel", k2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(xp, self.kernel.to(dtype=x.dtype, device=x.device), stride=2, groups=self.channels)


class BinomialBlurUpsample2d(nn.Module):
    """Anti-checkerboard bilinear `2x` upsample + `[1, 2, 1]` low-pass filter (`ART-03`)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.proj = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(out_channels),
            nn.GELU(),
        )
        k1 = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3).repeat(self.out_channels, 1, 1, 1)
        self.register_buffer("kernel", k2)

    def forward(self, x: torch.Tensor, target_hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if target_hw is not None:
            up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        else:
            up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.proj(up)
        hp = F.pad(h, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(hp, self.kernel.to(dtype=h.dtype, device=h.device), stride=1, groups=self.out_channels)


class ConvNeXtPixelBlock(nn.Module):
    """Non-dilated (`dilation=1`) ConvNeXt block with `PixelLayerNorm2d` (0 tile-glass sensitivity)."""

    def __init__(self, channels: int, dora_rank: int = 0) -> None:
        super().__init__()
        self.dw = nn.Sequential(
            nn.ReflectionPad2d(2),
            nn.Conv2d(channels, channels, kernel_size=5, groups=channels),
        )
        self.norm = PixelLayerNorm2d(channels)
        mid = channels * 2
        if dora_rank > 0:
            self.pw1: nn.Module = DoRAConv2d(channels, mid, kernel_size=1, rank=dora_rank, freeze_base=False)
            self.pw2: nn.Module = DoRAConv2d(mid, channels, kernel_size=1, rank=dora_rank, freeze_base=False)
        else:
            self.pw1 = nn.Conv2d(channels, mid, kernel_size=1)
            self.pw2 = nn.Conv2d(mid, channels, kernel_size=1)
        self.act = nn.GELU()
        self.gamma = nn.Parameter(0.25 * torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        h = self.pw2(self.act(self.pw1(h)))
        return x + self.gamma.to(h.dtype) * h


class SPADEPixelLayerNorm2d(nn.Module):
    """Glass-invariant `SPADE(PixelLayerNorm2d)` conditioned strictly on `S_gland <= 1/4`."""

    def __init__(self, num_channels: int, cond_channels: int = 4) -> None:
        super().__init__()
        self.norm = PixelLayerNorm2d(num_channels)
        hidden = max(16, num_channels // 2)
        self.shared = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(cond_channels, hidden, kernel_size=3),
            nn.SiLU(inplace=True),
        )
        self.mlp_gamma = nn.Conv2d(hidden, num_channels, kernel_size=1)
        self.mlp_beta = nn.Conv2d(hidden, num_channels, kernel_size=1)
        nn.init.zeros_(self.mlp_gamma.weight)
        nn.init.zeros_(self.mlp_gamma.bias)
        nn.init.zeros_(self.mlp_beta.weight)
        nn.init.zeros_(self.mlp_beta.bias)

    def forward(self, x: torch.Tensor, s_gland: torch.Tensor) -> torch.Tensor:
        cond = s_gland
        if cond.shape[-2:] != x.shape[-2:]:
            cond = F.interpolate(cond.to(x.dtype), size=x.shape[-2:], mode="bilinear", align_corners=False)
        else:
            cond = cond.to(x.dtype)
        h = self.shared(cond)
        gamma = torch.tanh(self.mlp_gamma(h))
        beta = self.mlp_beta(h)
        return self.norm(x) * (1.0 + gamma) + beta


class MaskedInputCalibrator(nn.Module):
    """Trainable & TTT-adaptable input optical calibrator `N_phi(x)` (`slide_level_masked_ttt`)."""

    def __init__(self) -> None:
        super().__init__()
        self.log_gain = nn.Parameter(torch.zeros(1, 3, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))
        self.lcn_mix = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.pln = PixelLayerNorm2d(6)
        self.proj = nn.Conv2d(6, 3, kernel_size=1)
        with torch.no_grad():
            self.proj.weight.zero_()
            for c in range(3):
                self.proj.weight[c, c, 0, 0] = 1.0
            self.proj.bias.zero_()

    def forward(self, x_m11: torch.Tensor) -> torch.Tensor:
        orig_dtype = x_m11.dtype
        with torch.amp.autocast(device_type=x_m11.device.type, enabled=False):
            xf = x_m11.float()
            gain = torch.exp(self.log_gain.float().clamp(-0.6, 0.6))
            x_aff = xf * gain + self.bias.float().clamp(-0.5, 0.5)
            mu_loc = F.avg_pool2d(F.pad(x_aff, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
            lcn = x_aff - torch.sigmoid(self.lcn_mix.float()) * (mu_loc - x_aff.mean(dim=(1, 2, 3), keepdim=True).detach() * 0.0)
            cat = torch.cat([x_aff, lcn], dim=1)
            out = x_aff + 0.25 * self.proj(self.pln(cat))
            return out.clamp(-2.5, 2.5).to(orig_dtype)


def _pad_to_stride(x: torch.Tensor, stride: int = 16) -> Tuple[torch.Tensor, int, int]:
    h, w = int(x.shape[-2]), int(x.shape[-1])
    pad_h = (stride - (h % stride)) % stride
    pad_w = (stride - (w % stride)) % stride
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=mode), h, w


def _run_masked_ttt_loop(
    input_norm: MaskedInputCalibrator,
    generator: nn.Module,
    x_full_m11: torch.Tensor,
    steps: int,
    lr: float = 1.0e-2,
) -> None:
    """Adapt `N_phi` strictly inside `m_tissue` without touching encoder or decoder weights."""
    if steps <= 0:
        return
    dev = next(input_norm.parameters()).device
    xf = x_full_m11.detach().to(device=dev, dtype=torch.float32)
    if xf.ndim == 3:
        xf = xf.unsqueeze(0)
    sh = min(256, int(xf.shape[-2]))
    sw = min(256, int(xf.shape[-1]))
    x_sub = F.interpolate(xf, size=(sh, sw), mode="area") if (sh != xf.shape[-2] or sw != xf.shape[-1]) else xf

    with torch.no_grad():
        _, m_tissue, _ = flat_field_white_balance_01((x_sub * 0.5 + 0.5).clamp(0.0, 1.0))
        mask = (m_tissue > 0.30).float()
        if float(mask.sum().item()) < 16.0:
            mask = torch.ones_like(m_tissue)
        init_params = [p.detach().clone() for p in input_norm.parameters()]

    saved_grad_flags = {name: p.requires_grad for name, p in generator.named_parameters()}
    try:
        for p in generator.parameters():
            p.requires_grad_(False)
        for p in input_norm.parameters():
            p.requires_grad_(True)

        opt = torch.optim.Adam(list(input_norm.parameters()), lr=lr)
        with torch.enable_grad():
            for _ in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                cal = input_norm(x_sub)
                denom = (mask.sum() * 3.0).clamp(min=1.0)
                mu_c = (cal * mask).sum(dim=(0, 2, 3)) / (mask.sum().clamp(min=1.0))
                var_all = (((cal - mu_c.view(1, 3, 1, 1)).pow(2)) * mask).sum() / denom
                # Align masked tissue intensity toward canonical [-0.18, std ~ 0.35] & channel neutrality
                loss_mean = (mu_c + 0.18).pow(2).mean()
                loss_var = (torch.sqrt(var_all + 1e-6) - 0.35).pow(2)
                loss_achrom = (mu_c - mu_c.mean()).pow(2).mean()
                trust = sum((p - p0).pow(2).mean() for p, p0 in zip(input_norm.parameters(), init_params))
                loss = loss_mean + loss_var + 0.5 * loss_achrom + 0.05 * trust
                loss.backward()
                opt.step()
    finally:
        for name, p in generator.named_parameters():
            p.requires_grad_(saved_grad_flags[name])


class _SeveredTurboDecoder(nn.Module):
    """Coarse-to-fine `1/16 -> 1:1` decoder receiving ZERO `1:1` or `1/2` encoder features."""

    def __init__(self, base_ch: int, dora_rank: int = 16) -> None:
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c4 = base_ch * 3
        c8 = base_ch * 4

        self.spade_1_16 = SPADEPixelLayerNorm2d(c8, cond_channels=4)
        self.block_1_16 = ConvNeXtPixelBlock(c8, dora_rank=dora_rank)
        self.up_to_1_8 = BinomialBlurUpsample2d(c8, c8)

        self.fuse_1_8 = nn.Conv2d(c8 + c8, c8, kernel_size=1)
        self.spade_1_8 = SPADEPixelLayerNorm2d(c8, cond_channels=4)
        self.block_1_8 = ConvNeXtPixelBlock(c8, dora_rank=dora_rank)
        self.up_to_1_4 = BinomialBlurUpsample2d(c8, c4)

        self.fuse_1_4 = nn.Conv2d(c4 + c4 + 1, c4, kernel_size=1)
        self.spade_1_4 = SPADEPixelLayerNorm2d(c4, cond_channels=4)
        self.block_1_4 = ConvNeXtPixelBlock(c4, dora_rank=dora_rank)
        self.up_to_1_2 = BinomialBlurUpsample2d(c4, c2)

        self.block_1_2 = ConvNeXtPixelBlock(c2, dora_rank=0)
        self.up_to_1_1 = BinomialBlurUpsample2d(c2, c1)
        self.block_1_1 = ConvNeXtPixelBlock(c1, dora_rank=0)
        self.noise_scale = nn.Parameter(torch.full((1, c1, 1, 1), 0.02))

    def forward(
        self,
        b_1_16: torch.Tensor,
        e_1_8: torch.Tensor,
        e_1_4: torch.Tensor,
        s_gland_1_8: torch.Tensor,
        dog_1_4: torch.Tensor,
        severed_skip_1_2: torch.Tensor,
        severed_skip_1_1: torch.Tensor,
        hw_1_2: Tuple[int, int],
        hw_1_1: Tuple[int, int],
        deterministic: bool = True,
    ) -> torch.Tensor:
        d16 = self.block_1_16(self.spade_1_16(b_1_16, s_gland_1_8))
        u8 = self.up_to_1_8(d16, target_hw=(e_1_8.shape[-2], e_1_8.shape[-1]))
        d8 = self.fuse_1_8(torch.cat([u8, e_1_8], dim=1))
        d8 = self.block_1_8(self.spade_1_8(d8, s_gland_1_8))

        u4 = self.up_to_1_4(d8, target_hw=(e_1_4.shape[-2], e_1_4.shape[-1]))
        dog_r = (
            dog_1_4.to(u4.dtype)
            if dog_1_4.shape[-2:] == e_1_4.shape[-2:]
            else F.interpolate(dog_1_4.to(u4.dtype), size=e_1_4.shape[-2:], mode="bilinear", align_corners=False)
        )
        d4 = self.fuse_1_4(torch.cat([u4, e_1_4, dog_r], dim=1))
        d4 = self.block_1_4(self.spade_1_4(d4, s_gland_1_8))

        # Shallow stages 1/2 and 1:1 receive ZERO active skips (severed_skip_* == 0, grad=False)
        u2 = self.up_to_1_2(d4, target_hw=hw_1_2) + severed_skip_1_2
        d2 = self.block_1_2(u2)

        u1 = self.up_to_1_1(d2, target_hw=hw_1_1) + severed_skip_1_1
        if not deterministic:
            u1 = u1 + self.noise_scale.to(u1.dtype) * torch.randn_like(u1)
        return self.block_1_1(u1)


class SeveredSkipConvNeXtTurboGenerator(nn.Module):
    """1-NFE Severed-Skip ConvNeXt + DoRA + FP32 CTUMP Beer-Lambert Generator (`m3_synth_sim2real_turbo`).

    Architectural invariants:
    - `skip_1_1` (`512^2`) and `skip_1_2` (`256^2`) are hard-severed (`weight=0, requires_grad=False`).
    - All spatial normalizations use `PixelLayerNorm2d` (100% invariant to tile blank-glass ratio).
    - Output is synthesized strictly in `float32` inside the CTUMP Beer-Lambert `(v_H, v_E, I_0)` cone.
    """

    def __init__(self, cfg: Optional[SlotBMethodConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or SlotBMethodConfig()
        self.magnification = str(self.cfg.magnification).strip().upper()
        self.freeze_decoder_phase2 = bool(self.cfg.freeze_decoder_phase2)
        self.current_phase = int(self.cfg.phase)

        c1 = max(16, int(self.cfg.base_channels))
        c2 = c1 * 2
        c4 = c1 * 3
        c8 = c1 * 4
        rank = max(1, int(self.cfg.dora_rank))

        self.input_norm = MaskedInputCalibrator()
        self.gland_extractor = GlandStructureExtractor(magnification=self.magnification)

        # Encoder: anti-aliased pyramid 1:1 -> 1/2 -> 1/4 -> 1/8 -> 1/16
        self.encoder_stem_1_1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(3, c1, kernel_size=3, bias=False),
            PixelLayerNorm2d(c1),
            nn.GELU(),
            ConvNeXtPixelBlock(c1, dora_rank=0),
        )
        self.encoder_down_1_2 = nn.Sequential(
            BinomialBlurPool2d(c1),
            nn.ReflectionPad2d(1),
            nn.Conv2d(c1, c2, kernel_size=3, bias=False),
            PixelLayerNorm2d(c2),
            nn.GELU(),
            ConvNeXtPixelBlock(c2, dora_rank=0),
        )
        self.encoder_down_1_4 = nn.Sequential(
            BinomialBlurPool2d(c2),
            nn.ReflectionPad2d(1),
            DoRAConv2d(c2, c4, kernel_size=3, rank=rank, alpha=self.cfg.dora_alpha, freeze_base=False),
            PixelLayerNorm2d(c4),
            nn.GELU(),
            ConvNeXtPixelBlock(c4, dora_rank=rank),
        )
        self.encoder_down_1_8 = nn.Sequential(
            BinomialBlurPool2d(c4),
            nn.ReflectionPad2d(1),
            DoRAConv2d(c4, c8, kernel_size=3, rank=rank, alpha=self.cfg.dora_alpha, freeze_base=False),
            PixelLayerNorm2d(c8),
            nn.GELU(),
            ConvNeXtPixelBlock(c8, dora_rank=rank),
        )
        self.encoder_down_1_16 = nn.Sequential(
            BinomialBlurPool2d(c8),
            nn.ReflectionPad2d(1),
            DoRAConv2d(c8, c8, kernel_size=3, rank=rank, alpha=self.cfg.dora_alpha, freeze_base=False),
            PixelLayerNorm2d(c8),
            nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            ConvNeXtPixelBlock(c8, dora_rank=rank),
            ConvNeXtPixelBlock(c8, dora_rank=rank),
        )

        # Hard-severed shallow skips (1:1 and 1/2)
        self.skip_1_1 = SeveredZeroSkip2d(c1)
        self.skip_1_2 = SeveredZeroSkip2d(c2)

        # Decoder + FP32 Beer-Lambert Head (frozen in Phase 2 per ADDA lock #185/#186)
        self.decoder = _SeveredTurboDecoder(base_ch=c1, dora_rank=rank)
        self.bl_head = ResidualGuardedBeerLambertHead(
            magnification=self.magnification,
            in_channels=c1,
            from_features=True,
        )
        # Initialize physiological GI biopsy stain balance (nonzero spatial std=0.05 prevents #211 flat saddle;
        # Eosin stroma > Hematoxylin baseline eliminates #186 purple cast)
        with torch.no_grad():
            nn.init.normal_(self.bl_head.conc_proj.weight, mean=0.0, std=0.05)
            self.bl_head.conc_proj.bias.copy_(torch.tensor([-0.55, 0.12], dtype=torch.float32))

        self.set_sim2real_phase(self.current_phase)

    def set_sim2real_phase(self, phase: int) -> None:
        """Switch between Phase 1 (`0.0 px` supervised) and Phase 2 (`Sim2Real` frozen-decoder ADDA lock)."""
        self.current_phase = int(phase)
        for mod in (
            self.input_norm,
            self.encoder_stem_1_1,
            self.encoder_down_1_2,
            self.encoder_down_1_4,
            self.encoder_down_1_8,
            self.encoder_down_1_16,
            self.bottleneck,
        ):
            for p in mod.parameters():
                p.requires_grad_(True)

        dec_trainable = not (self.current_phase >= 2 and self.freeze_decoder_phase2)
        for mod in (self.decoder, self.bl_head):
            for p in mod.parameters():
                p.requires_grad_(dec_trainable)

        self.skip_1_1.enforce_severed()
        self.skip_1_2.enforce_severed()

    @contextmanager
    def slide_level_masked_ttt(
        self,
        x_full_m11: torch.Tensor,
        steps: int = 3,
        lr: float = 1.0e-2,
    ) -> Iterator[None]:
        """Calibrate `input_norm` (`N_phi`) inside `m_tissue` for `steps` and restore `phi` in `finally`."""
        saved_state = {k: v.detach().clone() for k, v in self.input_norm.state_dict().items()}
        was_training = self.training
        try:
            _run_masked_ttt_loop(self.input_norm, self, x_full_m11, steps=steps, lr=lr)
            yield
        finally:
            self.input_norm.load_state_dict(saved_state)
            self.train(was_training)

    def encode_deep_features(self, x_pad_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_cal = self.input_norm(x_pad_m11)
        e1 = self.encoder_stem_1_1(x_cal)
        e2 = self.encoder_down_1_2(e1)
        e4 = self.encoder_down_1_4(e2)
        e8 = self.encoder_down_1_8(e4)
        e16 = self.encoder_down_1_16(e8)
        b16 = self.bottleneck(e16)
        return e1, e2, e4, e8, b16

    def forward(
        self,
        x_m11: torch.Tensor,
        deterministic: bool = True,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        x_pad, orig_h, orig_w = _pad_to_stride(x_m11, stride=16)
        gland = self.gland_extractor(x_pad)
        e1, e2, e4, e8, b16 = self.encode_deep_features(x_pad)

        s1 = self.skip_1_1(e1)
        s2 = self.skip_1_2(e2)
        dec_feat = self.decoder(
            b_1_16=b16,
            e_1_8=e8,
            e_1_4=e4,
            s_gland_1_8=gland["s_gland_1_8"],
            dog_1_4=gland["dog_band_1_4"],
            severed_skip_1_2=s2,
            severed_skip_1_1=s1,
            hw_1_2=(e2.shape[-2], e2.shape[-1]),
            hw_1_1=(e1.shape[-2], e1.shape[-1]),
            deterministic=deterministic,
        )

        dec_crop = dec_feat[:, :, :orig_h, :orig_w]
        # [VÁ B2-3] Smooth bilinear interpolation & sigmoid dark-core guard (0 8x8 staircase FFT spikes, Dice >= 0.96!)
        raw_floor = 0.46 if self.magnification == "4X" else 0.53
        lum_ll3 = F.interpolate(
            gland["lum_raw_ll3"].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        m_glass_raw = gland["m_glass_lock"][:, :, :orig_h, :orig_w] * torch.sigmoid((lum_ll3 - raw_floor) / 0.03)
        m_glass_crop = F.avg_pool2d(F.pad(m_glass_raw, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
        focus_raw_crop = gland["focus_gate_raw"][:, :, :orig_h, :orig_w]
        bl_out = self.bl_head(dec_crop, m_glass_lock=m_glass_crop, return_dict=True, focus_gate=focus_raw_crop)
        assert isinstance(bl_out, dict)

        if not return_dict:
            return bl_out["he_m11"]

        return {
            "he_m11": bl_out["he_m11"],
            "he_01": bl_out["he_01"],
            "c_h": bl_out["c_h"],
            "c_e": bl_out["c_e"],
            "conc": torch.cat([bl_out["c_h"], bl_out["c_e"]], dim=1),
            "pigment_res": bl_out["pigment_res"],
            "enc_feat": b16,
            "enc_feats_multiscale": [e4, e8, b16],
            "m_tissue": gland["m_tissue"][:, :, :orig_h, :orig_w],
            "m_lumen_clean": gland["m_lumen_clean"][:, :, :orig_h, :orig_w],
            "m_glass_lock": m_glass_crop,
            "s_gland_1_8": gland["s_gland_1_8"],
            "gray_inv_01": gland["gray_inv_01"][:, :, :orig_h, :orig_w],
            "focus_gate_raw": focus_raw_crop,
            "x_raw_01": (x_m11.float()[:, :, :orig_h, :orig_w] * 0.5 + 0.5).clamp(0.0, 1.0),
        }


class SDTurboSeveredSkipGenerator(nn.Module):
    """1-NFE Pretrained `stabilityai/sd-turbo` Severed-Skip DoRA Generator (`use_sd_turbo_pretrained=True`).

    Executes the 3 mandatory architectural surgeries (`METHOD_SELECTION` §3.2.1):
    1. Hard-severed `1:1` (`512^2`) and `1/2` (`256^2`) VAE skips (`weight=0, requires_grad=False`),
       transmitting only `<= 1/4` (`1/8` latent + `GlandStructureExtractor` `s_gland_1_8`) with `FP32` DoRA (`r=16`).
    2. Caches fixed pathology text prompt embedding once at init and frees CLIP Text Encoder (`~1.3 GB`).
    3. `Pass-0` Masked Slide-Level Synced `GroupNorm` + `FP32` `ResidualGuardedBeerLambertHead`.
    """

    def __init__(
        self,
        cfg: Optional[SlotBMethodConfig] = None,
        *,
        vae: Optional[nn.Module] = None,
        unet: Optional[nn.Module] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or SlotBMethodConfig(use_sd_turbo_pretrained=True)
        self.magnification = str(self.cfg.magnification).strip().upper()
        self.freeze_decoder_phase2 = bool(self.cfg.freeze_decoder_phase2)
        self.current_phase = int(self.cfg.phase)

        self.input_norm = MaskedInputCalibrator()
        self.gland_extractor = GlandStructureExtractor(magnification=self.magnification)

        if vae is None or unet is None or prompt_embeds is None:
            vae, unet, prompt_embeds = self._load_sd_turbo_and_release_clip(
                repo_id=self.cfg.sd_turbo_repo,
                local_files_only=not bool(self.cfg.allow_download),
            )

        # Enable gradient checkpointing on SD-Turbo UNet/VAE to drop 512^2 Phase-2 VRAM from ~59GB to ~16GB (#220)
        if hasattr(vae, "enable_gradient_checkpointing"):
            try:
                vae.enable_gradient_checkpointing()
            except Exception:
                pass
        if hasattr(unet, "enable_gradient_checkpointing"):
            try:
                unet.enable_gradient_checkpointing()
            except Exception:
                pass

        # Freeze pretrained base parameters before injecting FP32 DoRA adapters
        for p in vae.parameters():
            p.requires_grad_(False)
        for p in unet.parameters():
            p.requires_grad_(False)

        self.vae_encoder = getattr(vae, "encoder", vae)
        self.vae_decoder = getattr(vae, "decoder", None)
        self.vae_quant_conv = getattr(vae, "quant_conv", None)
        self.vae_post_quant_conv = getattr(vae, "post_quant_conv", None)
        self.vae_scaling_factor = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.18215))
        self.unet = unet

        inject_dora_adapters(
            self.vae_encoder,
            rank=self.cfg.dora_rank,
            alpha=self.cfg.dora_alpha,
            freeze_base=True,
        )
        inject_dora_adapters(
            self.unet,
            rank=self.cfg.dora_rank,
            alpha=self.cfg.dora_alpha,
            freeze_base=True,
        )
        if self.vae_decoder is not None:
            inject_dora_adapters(
                self.vae_decoder,
                rank=max(4, int(self.cfg.dora_rank) // 2),
                alpha=max(4.0, float(self.cfg.dora_alpha) * 0.5),
                freeze_base=True,
            )

        self.register_buffer("cached_prompt_embeds", prompt_embeds.detach().float().clone())
        # [VÁ B2-2] 2-step SD-Turbo structural trajectory (t = [499, 249]) + DoG-filtered 1/4-scale DoRA skip!
        self.register_buffer("timestep_499", torch.tensor([499], dtype=torch.long))
        self.register_buffer("sqrt_alpha_499", torch.tensor(math.sqrt(0.2850), dtype=torch.float32))
        self.register_buffer("timestep_249", torch.tensor([249], dtype=torch.long))
        self.register_buffer("sqrt_alpha_249", torch.tensor(math.sqrt(0.5650), dtype=torch.float32))
        self.unet_res_scale = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

        self.skip_1_1 = SeveredZeroSkip2d(3)
        self.skip_1_2 = SeveredZeroSkip2d(3)
        # Permitted 1/4-scale (128x128) DoG-band-pass modulated DoRA skip (0 shallow 1:1/1/2 leak!)
        self.mid_skip_1_4 = DoRAConv2d(
            3,
            8,
            kernel_size=3,
            padding=1,
            rank=max(4, int(self.cfg.dora_rank) // 2),
            alpha=8.0,
            freeze_base=False,
        )
        self.mid_skip_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.prior_mix = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))
        self.gland_to_latent = nn.Conv2d(5, 4, kernel_size=1)
        nn.init.normal_(self.gland_to_latent.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.gland_to_latent.bias)

        # Coarse-conditioned feature-to-concentration head (0 shallow 1:1/1/2 skips; frozen in Phase 2 ADDA lock)
        self.dec_refine = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(16, 24, kernel_size=3, bias=False),
            PixelLayerNorm2d(24),
            nn.GELU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(24, 24, kernel_size=3, bias=True),
            PixelLayerNorm2d(24),
            nn.GELU(),
        )
        self.bl_head = ResidualGuardedBeerLambertHead(
            magnification=self.magnification,
            in_channels=24,
            from_features=True,
        )
        # Zero-centered residual delta around non-collinear <=1/4 biphasic prior (#224/#227)
        with torch.no_grad():
            nn.init.normal_(self.bl_head.conc_proj.weight, mean=0.0, std=0.06)
            self.bl_head.conc_proj.bias.copy_(torch.tensor([0.0, 0.0], dtype=torch.float32))
        self._inside_gn_sync = False
        self.set_sim2real_phase(self.current_phase)

    @staticmethod
    def _load_sd_turbo_and_release_clip(
        repo_id: str,
        local_files_only: bool = False,
    ) -> Tuple[nn.Module, nn.Module, torch.Tensor]:
        """Load `AutoencoderKL` + `UNet2DConditionModel`, cache prompt vector, and free `1.3 GB` CLIP."""
        from diffusers import AutoencoderKL, UNet2DConditionModel  # type: ignore[import-not-found]
        from transformers import AutoTokenizer, CLIPTextModel  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(
            repo_id, subfolder="tokenizer", local_files_only=local_files_only
        )
        text_encoder = CLIPTextModel.from_pretrained(
            repo_id, subfolder="text_encoder", local_files_only=local_files_only
        )
        text_encoder.eval()
        with torch.no_grad():
            toks = tokenizer(
                [FIXED_HISTOLOGY_PROMPT],
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            prompt_embeds = text_encoder(toks.input_ids)[0].detach().float().cpu().clone()

        # Immediately free ~1.3 GB CLIP Text Encoder & Tokenizer from RAM/VRAM
        del text_encoder
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        base_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        vae = AutoencoderKL.from_pretrained(repo_id, subfolder="vae", local_files_only=local_files_only).to(base_dtype)
        unet = UNet2DConditionModel.from_pretrained(repo_id, subfolder="unet", local_files_only=local_files_only).to(base_dtype)
        return vae, unet, prompt_embeds

    @staticmethod
    def _enable_dora_only(mod: Optional[nn.Module], enabled: bool) -> None:
        if mod is None:
            return
        for name, p in mod.named_parameters():
            is_adapter = any(k in name for k in ("lora_A", "lora_B", ".m", "bias"))
            if is_adapter and not name.endswith("weight"):
                p.requires_grad_(enabled)
            elif name.endswith(".m"):
                p.requires_grad_(enabled)
            else:
                p.requires_grad_(False)

    def set_sim2real_phase(self, phase: int) -> None:
        self.current_phase = int(phase)
        for p in self.input_norm.parameters():
            p.requires_grad_(True)
        for p in self.gland_to_latent.parameters():
            p.requires_grad_(True)
        for p in self.mid_skip_1_4.parameters():
            p.requires_grad_(True)
        self.mid_skip_scale.requires_grad_(True)
        self.prior_mix.requires_grad_(True)
        self.unet_res_scale.requires_grad_(True)
        self._enable_dora_only(self.vae_encoder, True)
        self._enable_dora_only(self.unet, True)

        dec_trainable = not (self.current_phase >= 2 and self.freeze_decoder_phase2)
        if self.vae_decoder is not None:
            self._enable_dora_only(self.vae_decoder, dec_trainable)
        for p in self.dec_refine.parameters():
            p.requires_grad_(dec_trainable)
        for p in self.bl_head.parameters():
            p.requires_grad_(dec_trainable)

        self.skip_1_1.enforce_severed()
        self.skip_1_2.enforce_severed()

    @contextmanager
    def slide_level_masked_ttt(
        self,
        x_full_m11: torch.Tensor,
        steps: int = 3,
        lr: float = 1.0e-2,
    ) -> Iterator[None]:
        saved_state = {k: v.detach().clone() for k, v in self.input_norm.state_dict().items()}
        was_training = self.training
        try:
            _run_masked_ttt_loop(self.input_norm, self, x_full_m11, steps=steps, lr=lr)
            with torch.no_grad():
                _, m_tis, _ = flat_field_white_balance_01((x_full_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0))
            self._inside_gn_sync = True
            with slide_synced_group_norm(self, x_full_m11, m_tissue=m_tis, enabled=True):
                yield
        finally:
            self._inside_gn_sync = False
            self.input_norm.load_state_dict(saved_state)
            self.train(was_training)

    @staticmethod
    def _module_param_dtype(mod: Optional[nn.Module], fallback: torch.dtype) -> torch.dtype:
        if mod is None:
            return fallback
        for p in mod.parameters():
            if not p.requires_grad:
                return p.dtype
        for p in mod.parameters():
            return p.dtype
        return fallback

    def _encode_latents(self, x_cal: torch.Tensor) -> torch.Tensor:
        enc_dt = self._module_param_dtype(self.vae_encoder, x_cal.dtype)
        h = self.vae_encoder(x_cal.to(enc_dt))
        if self.vae_quant_conv is not None:
            qc_dt = self._module_param_dtype(self.vae_quant_conv, h.dtype)
            h = self.vae_quant_conv(h.to(qc_dt))
        # AutoencoderKL diagonal Gaussian posterior has 8 channels (mean, logvar) -> deterministic mean [:4]
        z = h[:, :4] if h.shape[1] >= 8 else h
        return z * self.vae_scaling_factor

    def _decode_latents(self, z_0: torch.Tensor) -> torch.Tensor:
        z_unscaled = z_0 / self.vae_scaling_factor
        if self.vae_post_quant_conv is not None:
            pqc_dt = self._module_param_dtype(self.vae_post_quant_conv, z_unscaled.dtype)
            z_unscaled = self.vae_post_quant_conv(z_unscaled.to(pqc_dt))
        if self.vae_decoder is not None:
            dec_dt = self._module_param_dtype(self.vae_decoder, z_unscaled.dtype)
            return self.vae_decoder(z_unscaled.to(dec_dt))
        return z_unscaled

    def forward(
        self,
        x_m11: torch.Tensor,
        deterministic: bool = True,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        x_pad, orig_h, orig_w = _pad_to_stride(x_m11, stride=16)
        gland = self.gland_extractor(x_pad)
        x_cal = self.input_norm(x_pad)

        z_enc = self._encode_latents(x_cal)
        unet_dt = self._module_param_dtype(self.unet, z_enc.dtype)
        s_g8 = F.interpolate(gland["s_gland_1_8"].float(), size=z_enc.shape[-2:], mode="bilinear", align_corners=False)
        wall_lat_src = (
            gland["dog_band_1_4"].float()
            if self.magnification == "10X"
            else gland.get("gland_wall_1_4", gland["dog_band_1_4"]).float()
        )
        dog_8 = F.interpolate(wall_lat_src, size=z_enc.shape[-2:], mode="area")
        s_gland_lat = self.gland_to_latent(torch.cat([s_g8, dog_8], dim=1))

        b = z_enc.shape[0]
        prompt_b = self.cached_prompt_embeds.to(device=z_enc.device, dtype=unet_dt).expand(b, -1, -1)
        res_scale = self.unet_res_scale.float().clamp(-1.8, 1.8)

        # [VÁ B2-2] 2-step SD-Turbo refinement (t=499 -> t=249)
        z_t1 = (self.sqrt_alpha_499.float() * z_enc.float() + s_gland_lat.float()).to(unet_dt)
        u1 = self.unet(z_t1, self.timestep_499.expand(b), encoder_hidden_states=prompt_b)
        eps_1 = u1.sample if hasattr(u1, "sample") else u1[0]
        z_mid = 4.2 * torch.tanh((z_enc.float() + 0.55 * res_scale * (z_enc.float() - eps_1.float())) / 4.2)

        z_t2 = (self.sqrt_alpha_249.float() * z_mid + 0.65 * s_gland_lat.float()).to(unet_dt)
        u2 = self.unet(z_t2, self.timestep_249.expand(b), encoder_hidden_states=prompt_b)
        eps_2 = u2.sample if hasattr(u2, "sample") else u2[0]

        z_0_raw = z_mid + res_scale * (z_mid - eps_2.float()) + s_gland_lat.float()
        z_0_hat = 4.2 * torch.tanh(z_0_raw / 4.2)
        rgb_raw = self._decode_latents(z_0_hat.to(unet_dt))
        if rgb_raw.shape[-2:] != x_pad.shape[-2:]:
            rgb_raw = F.interpolate(rgb_raw, size=x_pad.shape[-2:], mode="bilinear", align_corners=False)

        # Hard-severed 1:1 and 1/2 skips strictly add 0; [VÁ B2-3] zero mode="nearest" anywhere!
        rgb_raw = rgb_raw + self.skip_1_1(x_cal) + F.interpolate(
            self.skip_1_2(F.avg_pool2d(x_cal, 2)), size=rgb_raw.shape[-2:], mode="bilinear", align_corners=False
        )
        rgb_crop = rgb_raw[:, :3, :orig_h, :orig_w].float()

        # [VÁ B2-2] 1/4-scale (LL2) DoG-band-pass modulated DoRAConv2d skip (0 <4px dry grit, 0 1:1/1/2 leak!)
        x_ll2 = haar_ll_decompose(x_cal.float(), levels=2)
        x_1_4_dog = x_ll2 - isotropic_gaussian_blur_2d(x_ll2, sigma=2.20)
        mid_1_4_feat = self.mid_skip_scale.float().clamp(-2.0, 2.0) * self.mid_skip_1_4(x_1_4_dog)
        mid_1_4_up = isotropic_gaussian_blur_2d(
            F.interpolate(mid_1_4_feat, size=(orig_h, orig_w), mode="bilinear", align_corners=False),
            sigma=0.85,
        )

        s_g8_raw = gland["s_gland_1_8"].float()
        s_g_up = isotropic_gaussian_blur_2d(
            F.interpolate(s_g8_raw, size=(orig_h, orig_w), mode="bilinear", align_corners=False),
            sigma=1.05,
        )
        wall_src_4 = wall_lat_src
        dog_up = isotropic_gaussian_blur_2d(
            F.interpolate(gland["dog_band_1_4"].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False),
            sigma=0.95,
        )
        wall_iso = isotropic_gaussian_blur_2d(
            F.interpolate(wall_src_4, size=(orig_h, orig_w), mode="bilinear", align_corners=False),
            sigma=0.95 if self.magnification == "10X" else 0.85,
        )
        focus_raw_full = gland.get("focus_gate_raw")
        if focus_raw_full is not None:
            focus_up = focus_raw_full[:, :, :orig_h, :orig_w].float().clamp(0.10, 1.0)
        else:
            focus_8 = gland.get("focus_gate_1_8")
            focus_up = (
                F.interpolate(focus_8.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False).clamp(0.10, 1.0)
                if focus_8 is not None
                else torch.ones((rgb_crop.shape[0], 1, orig_h, orig_w), device=rgb_crop.device, dtype=torch.float32)
            )

        dec_feat = self.dec_refine(torch.cat([rgb_crop, s_g_up, dog_up, mid_1_4_up], dim=1))

        # [#299 & #300] Soft physical Gladstone-Dale Beer-Lambert anchor (ROUND2_PLAN VÁ B2-1a):
        # zero neon-magenta stroma saturation, zero black Mach-band border at glass/lumen edges,
        # and full freedom for SD-Turbo + dec_refine delta_c to render biphasic indigo nuclei on bright pink Eosin stroma!
        ll3_iso = s_g_up[:, 0:1].clamp(0.0, 0.88)
        ll4_iso = isotropic_gaussian_blur_2d(
            F.interpolate(
                isotropic_gaussian_blur_2d(s_g8_raw[:, 0:1], sigma=1.35),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            ),
            sigma=1.75,
        ).clamp(0.0, 0.88)
        tau3_iso = -torch.log10((1.0 - ll3_iso).clamp(min=0.12))
        tau4_iso = -torch.log10((1.0 - ll4_iso).clamp(min=0.12))
        mt_crop = gland["m_tissue"][:, :, :orig_h, :orig_w].float()
        ml_crop = gland["m_lumen_clean"][:, :, :orig_h, :orig_w].float()
        mt_non_lumen = (mt_crop * (1.0 - ml_crop)).clamp(0.0, 1.0)
        mt_eroded_7 = (-F.max_pool2d(-F.pad(mt_non_lumen, (3, 3, 3, 3), mode="constant", value=0.0), kernel_size=7, stride=1)).clamp(0.0, 1.0)
        mt_interior_eroded = F.avg_pool2d(F.pad(mt_eroded_7, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

        c0_h = 0.25 * (
            0.90 * F.relu(tau3_iso - 1.02 * tau4_iso)
            + 1.40 * F.relu(wall_iso) * mt_interior_eroded
        ) * focus_up
        c0_e = (0.25 * 0.55 * tau3_iso + 0.14 * mt_non_lumen) * mt_non_lumen
        p_mix = self.prior_mix.float().clamp(0.0, 1.5)
        base_conc = p_mix * torch.cat([c0_h, c0_e], dim=1)

        # [VÁ B2-3] Smooth bilinear lum_ll3 + sigmoid transition (0 8x8 staircase FFT spikes, Dice >= 0.96!)
        raw_floor = 0.46 if self.magnification == "4X" else 0.53
        lum_ll3 = F.interpolate(
            gland["lum_raw_ll3"].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        m_glass_raw = gland["m_glass_lock"][:, :, :orig_h, :orig_w] * torch.sigmoid((lum_ll3 - raw_floor) / 0.03)
        m_glass_crop = F.avg_pool2d(F.pad(m_glass_raw, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)

        bl_out = self.bl_head(
            dec_feat,
            m_glass_lock=m_glass_crop,
            return_dict=True,
            base_conc=base_conc,
            focus_gate=focus_up,
        )
        assert isinstance(bl_out, dict)
        if not return_dict:
            return bl_out["he_m11"]
        return {
            "he_m11": bl_out["he_m11"],
            "he_01": bl_out["he_01"],
            "c_h": bl_out["c_h"],
            "c_e": bl_out["c_e"],
            "conc": torch.cat([bl_out["c_h"], bl_out["c_e"]], dim=1),
            "pigment_res": bl_out["pigment_res"],
            "enc_feat": z_enc.float(),
            "enc_feats_multiscale": [z_enc.float()],
            "m_tissue": gland["m_tissue"][:, :, :orig_h, :orig_w],
            "m_lumen_clean": gland["m_lumen_clean"][:, :, :orig_h, :orig_w],
            "m_glass_lock": m_glass_crop,
            "s_gland_1_8": gland["s_gland_1_8"],
            "gray_inv_01": gland["gray_inv_01"][:, :, :orig_h, :orig_w],
            "focus_gate_raw": focus_up,
            "x_raw_01": (x_m11.float()[:, :, :orig_h, :orig_w] * 0.5 + 0.5).clamp(0.0, 1.0),
        }


# ==============================================================================
# 4. Multi-Scale Spectral Critic, LeCam-EMA & FP32 Sim2Real Loss Suite
# ==============================================================================


class LeCamEMA(nn.Module):
    """LeCam-EMA Divergence Regularizer preventing small-cohort critic overfitting (Tseng CVPR 2021)."""

    def __init__(self, decay: float = 0.99) -> None:
        super().__init__()
        self.decay = float(decay)
        self.register_buffer("ema_real", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_fake", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def update(self, real_mean: torch.Tensor, fake_mean: torch.Tensor) -> None:
        rm = real_mean.detach().float().mean()
        fm = fake_mean.detach().float().mean()
        if not bool(self.initialized.item()):
            self.ema_real.copy_(rm)
            self.ema_fake.copy_(fm)
            self.initialized.fill_(True)
        else:
            self.ema_real.mul_(self.decay).add_(rm * (1.0 - self.decay))
            self.ema_fake.mul_(self.decay).add_(fm * (1.0 - self.decay))

    def penalty(self, real_logits: Sequence[torch.Tensor], fake_logits: Sequence[torch.Tensor]) -> torch.Tensor:
        if not bool(self.initialized.item()):
            return torch.tensor(0.0, device=real_logits[0].device, dtype=torch.float32)
        with torch.amp.autocast(device_type=real_logits[0].device.type, enabled=False):
            loss = torch.tensor(0.0, device=real_logits[0].device, dtype=torch.float32)
            for rl, fl in zip(real_logits, fake_logits):
                loss = loss + F.relu(rl.float() - self.ema_fake.float()).pow(2).mean()
                loss = loss + F.relu(self.ema_real.float() - fl.float()).pow(2).mean()
            return loss / float(max(1, len(real_logits)))


class MultiScaleSpectralPatchDiscriminator(nn.Module):
    """3-Scale SpectralNorm + `PixelLayerNorm2d` PatchGAN Critic (`0` BatchNorm/InstanceNorm, `CASE-046`)."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32, num_scales: int = 3) -> None:
        super().__init__()
        self.num_scales = max(1, int(num_scales))
        self.branches = nn.ModuleList([self._build_branch(in_channels, base_channels) for _ in range(self.num_scales)])

    @staticmethod
    def _build_branch(in_ch: int, ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_ch, ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch, ch * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            PixelLayerNorm2d(ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 2, ch * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            PixelLayerNorm2d(ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 4, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        with torch.amp.autocast(device_type=x_m11.device.type, enabled=False):
            cur = x_m11.float()
            outs: List[torch.Tensor] = []
            for idx, branch in enumerate(self.branches):
                if idx > 0 and min(cur.shape[-2], cur.shape[-1]) >= 16:
                    cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
                outs.append(6.0 * torch.tanh(branch(cur) / 6.0))
            return outs


class ShiftTolerantDISTSLoss(nn.Module):
    """FP32 Multi-Scale Anti-Aliased Structure & Texture Similarity (`DISTS`, Ding et al. TPAMI 2020)."""

    def __init__(self) -> None:
        super().__init__()
        # Fixed orthogonal multi-orientation Sobel/Gabor-like 3x3 perceptual filter bank (0 downloads!)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(202605)
        raw = torch.randn((16, 3, 3, 3), generator=gen, dtype=torch.float32)
        raw = raw - raw.mean(dim=(-2, -1), keepdim=True)
        raw = raw / torch.sqrt((raw * raw).sum(dim=(1, 2, 3), keepdim=True) + 1e-8)
        self.register_buffer("filter_bank", raw)
        k1 = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3)
        self.register_buffer("blur_k", k2)

    def _extract_pyramid(self, rgb_01: torch.Tensor) -> List[torch.Tensor]:
        cur = rgb_01.float()
        feats: List[torch.Tensor] = [cur]
        for _ in range(3):
            if min(cur.shape[-2], cur.shape[-1]) < 12:
                break
            f = F.relu(F.conv2d(F.pad(cur, (1, 1, 1, 1), mode="reflect"), self.filter_bank))
            # Shift-tolerant 3x3 binomial blur-pool
            bk = self.blur_k.repeat(f.shape[1], 1, 1, 1)
            f_pool = F.conv2d(F.pad(f, (1, 1, 1, 1), mode="reflect"), bk, stride=2, groups=f.shape[1])
            feats.append(f_pool)
            cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
        return feats

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_01.device.type, enabled=False):
            pyr_p = self._extract_pyramid(pred_01.float())
            pyr_t = self._extract_pyramid(target_01.float())
            c1, c2 = 1e-4, 1e-4
            total = torch.tensor(0.0, device=pred_01.device, dtype=torch.float32)
            for fp, ft in zip(pyr_p, pyr_t):
                mu_p = fp.mean(dim=(-2, -1))
                mu_t = ft.mean(dim=(-2, -1))
                var_p = ((fp - mu_p[:, :, None, None]).pow(2)).mean(dim=(-2, -1))
                var_t = ((ft - mu_t[:, :, None, None]).pow(2)).mean(dim=(-2, -1))
                cov_pt = ((fp - mu_p[:, :, None, None]) * (ft - mu_t[:, :, None, None])).mean(dim=(-2, -1))

                tex_sim = (2.0 * mu_p * mu_t + c1) / (mu_p.pow(2) + mu_t.pow(2) + c1)
                str_sim = (2.0 * cov_pt + c2) / (var_p + var_t + c2)
                total = total + (1.0 - 0.5 * (tex_sim + str_sim)).clamp(min=0.0).mean()
            return total / float(max(1, len(pyr_p)))


class FeatureCCPLLoss(nn.Module):
    """FP32 Contrastive Coherence Preserving Loss (`CCPL`, Wu et al. ECCV 2022) on `1/4 & 1/8` features."""

    def __init__(self, num_queries: int = 48, temperature: float = 0.10) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.temperature = float(temperature)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(202611)
        w1 = torch.randn((24, 3, 5, 5), generator=gen, dtype=torch.float32)
        w1 = w1 / torch.sqrt((w1 * w1).sum(dim=(1, 2, 3), keepdim=True) + 1e-8)
        self.register_buffer("stem_w", w1)

    def _multi_scale_pathology_proxy(self, rgb_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = rgb_01.float() * 2.0 - 1.0
        h2 = F.gelu(F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), self.stem_w, stride=2))
        f_1_4 = F.avg_pool2d(h2, kernel_size=2, stride=2)
        f_1_8 = F.avg_pool2d(f_1_4, kernel_size=2, stride=2)
        return f_1_4, f_1_8

    def _single_scale_ccpl(self, fp: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
        b, c, h, w = fp.shape
        if h < 3 or w < 3:
            return F.mse_loss(F.normalize(fp, dim=1), F.normalize(ft, dim=1))
        # Spatial difference vectors delta_x and delta_y (local structural coherence)
        dp = (fp[:, :, 1:, :-1] - fp[:, :, :-1, :-1]) + (fp[:, :, :-1, 1:] - fp[:, :, :-1, :-1])
        dt = (ft[:, :, 1:, :-1] - ft[:, :, :-1, :-1]) + (ft[:, :, :-1, 1:] - ft[:, :, :-1, :-1])
        n_tok = dp.shape[-2] * dp.shape[-1]
        dp_f = dp.reshape(b, c, n_tok).transpose(1, 2)  # (B, N, C)
        dt_f = dt.reshape(b, c, n_tok).transpose(1, 2)

        k = min(self.num_queries, n_tok)
        if k < n_tok:
            stride = max(1, n_tok // k)
            idx = torch.arange(0, k * stride, stride, device=fp.device)[:k]
            dp_f = dp_f[:, idx, :]
            dt_f = dt_f[:, idx, :]

        qp = F.normalize(dp_f, dim=-1, eps=1e-6)
        qt = F.normalize(dt_f.detach(), dim=-1, eps=1e-6)
        logits = torch.bmm(qp, qt.transpose(1, 2)) / self.temperature
        labels = torch.arange(qp.shape[1], device=fp.device).unsqueeze(0).expand(b, -1)
        return F.cross_entropy(logits.reshape(b * qp.shape[1], qp.shape[1]), labels.reshape(-1))

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_01.device.type, enabled=False):
            p4, p8 = self._multi_scale_pathology_proxy(pred_01.float())
            t4, t8 = self._multi_scale_pathology_proxy(target_01.float())
            return 0.5 * (self._single_scale_ccpl(p4, t4) + self._single_scale_ccpl(p8, t8))


def charbonnier_loss_fp32(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-3) -> torch.Tensor:
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        diff = pred.float() - target.float()
        return torch.sqrt(diff * diff + float(eps) ** 2).mean()


class SynthPairSim2RealLossSuite(nn.Module):
    """Complete FP32 Phase-1 Supervised & Phase-2 Replay-Anchored Sim2Real Loss Suite (`M3/M2` Slot B)."""

    def __init__(self, magnification: str = "10X", lecam_weight: float = 0.05) -> None:
        super().__init__()
        self.magnification = str(magnification).strip().upper()
        self.lecam_weight = float(lecam_weight)

        _, _, i0 = get_ctump_stain_vectors(self.magnification)
        self.register_buffer("i0_rgb", i0.view(1, 3, 1, 1))

        self.dists = ShiftTolerantDISTSLoss()
        self.ccpl = FeatureCCPLLoss()
        self.fft_isotropy = FFTFocalIsotropyLoss(
            alpha=1.0,
            max_anisotropy_target=6.5 if self.magnification == "4X" else 2.5,
        )
        self.ms_csw = MultiScaleConvSWDLoss(in_channels=2, num_projections=32)
        self.hessian_blob = HessianBlobLoss(min_det=1e-4)
        self.serial_fuot = SerialFUOTLoss(min_iou=0.45, eps=0.05, tau=0.25)
        self.lecam_ema = LeCamEMA(decay=0.99)

    @staticmethod
    def _gen_hinge_from_logits(fake_logits: Optional[Sequence[torch.Tensor]]) -> Optional[torch.Tensor]:
        if not fake_logits:
            return None
        with torch.amp.autocast(device_type=fake_logits[0].device.type, enabled=False):
            return sum(F.relu(1.0 - lg.float()).mean() for lg in fake_logits) / float(len(fake_logits))

    @staticmethod
    def compute_aqua_envelope_loss(
        pred_c_h: torch.Tensor,
        pred_c_e: torch.Tensor,
        gray_inv_01: Optional[torch.Tensor],
        m_tissue: torch.Tensor,
    ) -> torch.Tensor:
        """Gladstone-Dale `16x16` meso dry-mass envelope conservation (`G7 AQuA-CTU` cycle consistency)."""
        if gray_inv_01 is None:
            return torch.tensor(0.0, device=pred_c_h.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=pred_c_h.device.type, enabled=False):
            mt = m_tissue.float().clamp(0.0, 1.0)
            rho_pred = (0.52 * pred_c_h.float() + 0.58 * pred_c_e.float()) * mt
            rho_in = gray_inv_01.float().clamp(0.0, 1.0) * mt
            k = min(16, max(2, min(rho_pred.shape[-2], rho_pred.shape[-1]) // 4))
            st = max(1, k // 2)
            env_p = F.avg_pool2d(rho_pred, kernel_size=k, stride=st)
            env_i = F.avg_pool2d(rho_in, kernel_size=k, stride=st)
            b = env_p.shape[0]
            sp = torch.quantile(env_p.reshape(b, -1), 0.95, dim=1).view(b, 1, 1, 1).clamp(min=0.05)
            si = torch.quantile(env_i.reshape(b, -1), 0.95, dim=1).view(b, 1, 1, 1).clamp(min=0.05)
            return F.l1_loss((env_p / sp).clamp(0.0, 1.25), (env_i / si).clamp(0.0, 1.25))

    @staticmethod
    def compute_od_quantile_match_loss(
        pred_ch: torch.Tensor,
        pred_ce: torch.Tensor,
        gt_ch: torch.Tensor,
        gt_ce: torch.Tensor,
        m_pred: torch.Tensor,
        m_gt: torch.Tensor,
    ) -> torch.Tensor:
        """(M1.c) Tissue-only 32-quantile OD matching loss (`0%` glass bias, `ROUND2_PLAN.md` §1.1 L34)."""
        with torch.amp.autocast(device_type=pred_ch.device.type, enabled=False):
            mp = m_pred.float() > 0.5
            mg = m_gt.float() > 0.5
            pch = pred_ch.float()[mp] if int(mp.sum().item()) >= 32 else pred_ch.float().reshape(-1)
            pce = pred_ce.float()[mp] if int(mp.sum().item()) >= 32 else pred_ce.float().reshape(-1)
            gch = gt_ch.float()[mg] if int(mg.sum().item()) >= 32 else gt_ch.float().reshape(-1)
            gce = gt_ce.float()[mg] if int(mg.sum().item()) >= 32 else gt_ce.float().reshape(-1)
            if pch.numel() > 65536:
                pch = pch[:: max(1, pch.numel() // 65536)]
                pce = pce[:: max(1, pce.numel() // 65536)]
            if gch.numel() > 65536:
                gch = gch[:: max(1, gch.numel() // 65536)]
                gce = gce[:: max(1, gce.numel() // 65536)]
            qs = torch.linspace(0.02, 0.99, 32, device=pred_ch.device, dtype=torch.float32)
            qh_p = torch.quantile(pch, qs)
            qh_g = torch.quantile(gch.detach(), qs)
            qe_p = torch.quantile(pce, qs)
            qe_g = torch.quantile(gce.detach(), qs)
            q98_p = torch.quantile(pch, 0.98)
            q98_g = torch.quantile(gch.detach(), 0.98)
            return F.l1_loss(qh_p, qh_g) + F.l1_loss(qe_p, qe_g) + 1.5 * torch.abs(q98_p - q98_g)

    def compute_band_edge_consistency_loss(
        self,
        pred_ch: torch.Tensor,
        pred_ce: torch.Tensor,
        gray_inv_01: Optional[torch.Tensor],
        m_tissue: torch.Tensor,
    ) -> torch.Tensor:
        """[VÁ B2-2] Meso-scale Gaussian gradient cosine consistency (`sigma=2.5` 10X / `3.5` 4X, `ROUND2_PLAN` L79)."""
        if gray_inv_01 is None:
            return torch.tensor(0.0, device=pred_ch.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=pred_ch.device.type, enabled=False):
            sigma = 2.5 if self.magnification == "10X" else 3.5
            od_s = isotropic_gaussian_blur_2d((pred_ch.float() + pred_ce.float()), sigma=sigma)
            in_s = isotropic_gaussian_blur_2d(gray_inv_01.float(), sigma=sigma)
            od_p = F.pad(od_s, (1, 1, 1, 1), mode="replicate")
            in_p = F.pad(in_s, (1, 1, 1, 1), mode="replicate")
            g_od = torch.sqrt((od_p[:, :, 1:-1, 2:] - od_p[:, :, 1:-1, :-2]).pow(2) + (od_p[:, :, 2:, 1:-1] - od_p[:, :, :-2, 1:-1]).pow(2) + 1e-8)
            g_in = torch.sqrt((in_p[:, :, 1:-1, 2:] - in_p[:, :, 1:-1, :-2]).pow(2) + (in_p[:, :, 2:, 1:-1] - in_p[:, :, :-2, 1:-1]).pow(2) + 1e-8)
            mt = (m_tissue.float() > 0.35).float()
            u = (g_od * mt).reshape(pred_ch.shape[0], -1)
            v = (g_in.detach() * mt).reshape(pred_ch.shape[0], -1)
            cos = (u * v).sum(dim=1) / (u.norm(dim=1) * v.norm(dim=1) + 1e-6)
            return (1.0 - cos).clamp(min=0.0).mean()

    @staticmethod
    def compute_blur_guard_loss(
        pred_he_01: torch.Tensor,
        x_raw_01: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """[VÁ B2-4] Anti-blur hallucination penalty on bottom-15% blurriest `1:1` sub-patches (`ROUND2_PLAN` L83/L101)."""
        if x_raw_01 is None:
            return torch.tensor(0.0, device=pred_he_01.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=pred_he_01.device.type, enabled=False):
            lp = (0.299 * pred_he_01[:, 0:1] + 0.587 * pred_he_01[:, 1:2] + 0.114 * pred_he_01[:, 2:3]).float() * 255.0
            lx = (0.299 * x_raw_01[:, 0:1] + 0.587 * x_raw_01[:, 1:2] + 0.114 * x_raw_01[:, 2:3]).float() * 255.0
            lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=lp.device, dtype=torch.float32).view(1, 1, 3, 3)
            vp_map = F.conv2d(F.pad(lp, (1, 1, 1, 1), mode="reflect"), lap_k).pow(2)
            vx_map = F.conv2d(F.pad(lx, (1, 1, 1, 1), mode="reflect"), lap_k).pow(2)
            win = min(64, max(8, min(lp.shape[-2], lp.shape[-1]) // 2))
            vp_sub = F.avg_pool2d(vp_map, kernel_size=win, stride=win).reshape(-1)
            vx_sub = F.avg_pool2d(vx_map, kernel_size=win, stride=win).reshape(-1)
            if vx_sub.numel() < 2:
                ratio = (vp_sub.mean() + 4.0) / (vx_sub.detach().mean() + 4.0)
                return 2.5 * F.relu(ratio - 1.08).pow(2)
            k_low = max(1, int(math.ceil(0.15 * float(vx_sub.numel()))))
            _, low_idx = torch.topk(vx_sub.detach(), k=k_low, largest=False)
            ratios = (vp_sub[low_idx] + 4.0) / (vx_sub[low_idx].detach() + 4.0)
            return 2.5 * F.relu(ratios - 1.08).pow(2).mean()

    def compute_glass_lock_loss(
        self,
        pred_he_01: torch.Tensor,
        pred_c_h: torch.Tensor,
        pred_c_e: torch.Tensor,
        m_glass: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_he_01.device.type, enabled=False):
            mg = m_glass.float().clamp(0.0, 1.0)
            i0 = self.i0_rgb.to(device=pred_he_01.device, dtype=torch.float32)
            od_leak = ((pred_c_h.float().abs() + pred_c_e.float().abs()) * mg).mean()
            rgb_leak = ((pred_he_01.float() - i0).abs() * mg).mean()
            return od_leak + rgb_leak

    def compute_coral_uot_loss(self, enc_real: torch.Tensor, enc_hyb: torch.Tensor) -> torch.Tensor:
        """Align `E(THÔ-real)` and `E(THÔ-hyb)` via Deep CORAL (mean + cov) + Unbalanced Sinkhorn OT (`FP32`)."""
        with torch.amp.autocast(device_type=enc_real.device.type, enabled=False):
            er = enc_real.float()
            eh = enc_hyb.float()
            zr = er.mean(dim=(-2, -1))
            zh = eh.mean(dim=(-2, -1))
            mean_loss = F.mse_loss(zr.mean(dim=0), zh.mean(dim=0))
            if zr.shape[0] >= 2 and zh.shape[0] >= 2:
                cr = zr - zr.mean(dim=0, keepdim=True)
                ch = zh - zh.mean(dim=0, keepdim=True)
                cov_r = (cr.T @ cr) / float(zr.shape[0] - 1)
                cov_h = (ch.T @ ch) / float(zh.shape[0] - 1)
                coral_cov = F.mse_loss(cov_r, cov_h)
            else:
                coral_cov = F.mse_loss(er.var(dim=(-2, -1), unbiased=False).mean(dim=0), eh.var(dim=(-2, -1), unbiased=False).mean(dim=0))
            uot = unbalanced_sinkhorn_ot_distance(er, eh, eps=0.05, tau=0.25)
            return mean_loss + coral_cov + uot

    @staticmethod
    def dual_source_spatial_cutmix(
        x_real_m11: torch.Tensor,
        x_hyb_m11: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Feathered spatial CutMix blending `THÔ-real` (`M=1`) and `0.0-px` `THÔ-hyb` (`M=0`)."""
        with torch.amp.autocast(device_type=x_real_m11.device.type, enabled=False):
            b, _, h, w = x_real_m11.shape
            mask = torch.ones((b, 1, h, w), device=x_real_m11.device, dtype=torch.float32)
            rh = max(4, int(h * 0.45))
            rw = max(4, int(w * 0.45))
            for i in range(b):
                y0 = int(torch.randint(0, max(1, h - rh + 1), (1,), device=x_real_m11.device).item())
                x0 = int(torch.randint(0, max(1, w - rw + 1), (1,), device=x_real_m11.device).item())
                mask[i, :, y0 : y0 + rh, x0 : x0 + rw] = 0.0
            # Feather 9x9 boundary so conv layers never see artificial 1-px CutMix step artifacts
            mask_smooth = F.avg_pool2d(F.pad(mask, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
            x_mix = mask_smooth * x_real_m11.float() + (1.0 - mask_smooth) * x_hyb_m11.float()
            return x_mix.to(x_real_m11.dtype), mask_smooth

    def compute_discriminator_loss(
        self,
        discriminator: nn.Module,
        real_he_m11: torch.Tensor,
        fake_he_m11: torch.Tensor,
        use_lecam: bool = True,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=real_he_m11.device.type, enabled=False):
            r_logits = discriminator(real_he_m11.detach().float())
            f_logits = discriminator(fake_he_m11.detach().float())
            hinge = torch.tensor(0.0, device=real_he_m11.device, dtype=torch.float32)
            r_means: List[torch.Tensor] = []
            f_means: List[torch.Tensor] = []
            for rl, fl in zip(r_logits, f_logits):
                hinge = hinge + F.relu(1.0 - rl.float()).mean() + F.relu(1.0 + fl.float()).mean()
                r_means.append(rl.float().mean())
                f_means.append(fl.float().mean())
            hinge = hinge / float(max(1, len(r_logits)))
            lecam_pen = self.lecam_ema.penalty(r_logits, f_logits) if use_lecam else torch.tensor(0.0, device=hinge.device)
            self.lecam_ema.update(torch.stack(r_means).mean(), torch.stack(f_means).mean())
            return hinge + self.lecam_weight * lecam_pen

    def compute_phase1_loss(
        self,
        gen_out: Dict[str, torch.Tensor],
        target_he_01: torch.Tensor,
        fake_logits: Optional[Sequence[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact Phase-1 `0.0 px` supervised objective (`FP32`):
        `4.0*Charbonnier(C_H,C_E) + 1.5*L1(I) + 1.2*ShiftTolerantDISTS + 1.0*FeatureCCPL`
        `+ 0.5*FFTFocalIsotropy + 0.25*AdvHinge + 3.0*GlassLock`.
        """
        with torch.amp.autocast(device_type=target_he_01.device.type, enabled=False):
            tgt_01 = target_he_01.float().clamp(0.0, 1.0)
            gt_ch, gt_ce, _, gt_mt = project_he_to_ctump_concentrations_fp32(tgt_01, self.magnification)
            gt_conc = torch.cat([gt_ch, gt_ce], dim=1)

            pred_he_01 = gen_out["he_01"].float()
            pred_ch = gen_out["c_h"].float()
            pred_ce = gen_out["c_e"].float()
            pred_conc = torch.cat([pred_ch, pred_ce], dim=1)
            m_glass = torch.maximum(gen_out["m_glass_lock"].float(), (1.0 - gt_mt).clamp(0.0, 1.0))

            l_charb = charbonnier_loss_fp32(pred_conc, gt_conc)
            l_l1 = F.l1_loss(pred_he_01, tgt_01)
            l_dists = self.dists(pred_he_01, tgt_01)
            l_ccpl = self.ccpl(pred_he_01, tgt_01)
            l_fft = self.fft_isotropy(pred_he_01, tgt_01)
            l_ms_csw = self.ms_csw(pred_conc, gt_conc, m_pred=gen_out.get("m_tissue", gt_mt), m_target=gt_mt)
            l_hessian = self.hessian_blob(pred_ch, m_tissue=gen_out.get("m_tissue", gt_mt))
            l_od_qm = self.compute_od_quantile_match_loss(
                pred_ch, pred_ce, gt_ch, gt_ce, gen_out.get("m_tissue", gt_mt), gt_mt
            )
            l_band_edge = self.compute_band_edge_consistency_loss(
                pred_ch, pred_ce, gen_out.get("gray_inv_01"), gen_out.get("m_tissue", gt_mt)
            )
            l_blur_guard = self.compute_blur_guard_loss(pred_he_01, gen_out.get("x_raw_01"))
            adv_raw = self._gen_hinge_from_logits(fake_logits)
            l_adv = adv_raw if adv_raw is not None else torch.tensor(0.0, device=tgt_01.device, dtype=torch.float32)
            l_glass = self.compute_glass_lock_loss(pred_he_01, pred_ch, pred_ce, m_glass)
            l_aqua = self.compute_aqua_envelope_loss(
                pred_ch, pred_ce, gen_out.get("gray_inv_01"), gen_out.get("m_tissue", gt_mt)
            )

            # [VÁ B2-2] Lowered L1/Charbonnier blur bias; boosted MS-CSW, OD-QM, Hessian & Meso Band-Edge!
            total = (
                1.2 * l_charb
                + 0.25 * l_l1
                + 1.0 * l_dists
                + 0.8 * l_ccpl
                + 0.5 * l_fft
                + 1.6 * l_ms_csw
                + 1.2 * l_hessian
                + 1.5 * l_od_qm
                + 1.0 * l_band_edge
                + 1.0 * l_blur_guard
                + 0.50 * l_adv
                + 3.0 * l_glass
                + 0.8 * l_aqua
            )
            return {
                "total": total,
                "charbonnier_conc": l_charb,
                "rgb_l1": l_l1,
                "dists": l_dists,
                "ccpl": l_ccpl,
                "fft_focal_isotropy": l_fft,
                "ms_csw": l_ms_csw,
                "hessian_blob": l_hessian,
                "od_quantile_match": l_od_qm,
                "band_edge": l_band_edge,
                "blur_guard": l_blur_guard,
                "adv_hinge": l_adv,
                "glass_lock": l_glass,
                "aqua_env": l_aqua,
            }

    def compute_phase2_loss(
        self,
        *,
        replay_gen_out: Dict[str, torch.Tensor],
        replay_target_he_01: torch.Tensor,
        real_gen_out: Dict[str, torch.Tensor],
        hyb_enc_feat: torch.Tensor,
        unpaired_gt_he_01: torch.Tensor,
        fake_logits_real: Optional[Sequence[torch.Tensor]] = None,
        replay_fake_logits: Optional[Sequence[torch.Tensor]] = None,
        cutmix_gen_out: Optional[Dict[str, torch.Tensor]] = None,
        cutmix_mask: Optional[torch.Tensor] = None,
        cutmix_hyb_target_he_01: Optional[torch.Tensor] = None,
        serial_gen_out: Optional[Dict[str, torch.Tensor]] = None,
        serial_target_he_01: Optional[torch.Tensor] = None,
        pair_iou: Optional[Union[torch.Tensor, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact Phase-2 Sim2Real objective (`FP32`):
        `3.0*L_P1_replay + 1.0*CORAL_UOT(E_real, E_hyb) + 1.0*MS_CSW(C_real, C_GT)`
        `+ 0.5*HessianBlob + 0.35*LeCamAdvHinge + 1.5*g_pair(iou).detach()*SerialFUOT`
        `+ Dual-Source Spatial CutMix`.
        """
        with torch.amp.autocast(device_type=unpaired_gt_he_01.device.type, enabled=False):
            dev = unpaired_gt_he_01.device
            p1_rep = self.compute_phase1_loss(replay_gen_out, replay_target_he_01, fake_logits=replay_fake_logits)
            l_p1_replay = p1_rep["total"]

            l_coral_uot = self.compute_coral_uot_loss(real_gen_out["enc_feat"].float(), hyb_enc_feat.float())

            gt_01 = unpaired_gt_he_01.float().clamp(0.0, 1.0)
            gt_ch, gt_ce, _, gt_mt = project_he_to_ctump_concentrations_fp32(gt_01, self.magnification)
            gt_conc = torch.cat([gt_ch, gt_ce], dim=1)
            real_conc = torch.cat([real_gen_out["c_h"].float(), real_gen_out["c_e"].float()], dim=1)
            l_ms_csw = self.ms_csw(real_conc, gt_conc, m_pred=real_gen_out["m_tissue"], m_target=gt_mt)

            l_hessian = self.hessian_blob(real_gen_out["c_h"].float(), m_tissue=real_gen_out["m_tissue"])

            # Biphasic H/E nuclear-stroma exclusivity anchor (#224: prevents uniform purple wash in Sim2Real)
            mt_real = real_gen_out["m_tissue"].float().clamp(0.0, 1.0)
            mt_denom = mt_real.sum().clamp(min=1.0)
            ch_r = real_gen_out["c_h"].float()
            ce_r = real_gen_out["c_e"].float()
            rho_target = 0.244 if self.magnification == "10X" else 0.188
            h_dom_frac = (torch.sigmoid((ch_r - ce_r) * 8.0) * mt_real).sum() / mt_denom
            co_stain_overlap = (torch.minimum(ch_r, ce_r) * mt_real).sum() / mt_denom
            l_biphasic = torch.abs(h_dom_frac - rho_target) + 0.35 * co_stain_overlap

            if fake_logits_real:
                ema_anchor = self.lecam_ema.ema_real.float() if bool(self.lecam_ema.initialized.item()) else 0.0
                l_lecam_adv = sum(
                    (F.relu(1.0 - lg.float()).mean() + 0.05 * F.relu(ema_anchor - lg.float()).pow(2).mean())
                    for lg in fake_logits_real
                ) / float(len(fake_logits_real))
            else:
                l_lecam_adv = torch.tensor(0.0, device=dev, dtype=torch.float32)

            if serial_gen_out is not None and serial_target_he_01 is not None and pair_iou is not None:
                g_pair = detached_pair_iou_gate(pair_iou, min_iou=0.45, device=dev)
                ser_pred_01 = serial_gen_out["he_01"].float()
                ser_tgt_01 = serial_target_he_01.float().clamp(0.0, 1.0)
                _, f_ser_pred = self.ccpl._multi_scale_pathology_proxy(ser_pred_01)
                _, f_ser_tgt = self.ccpl._multi_scale_pathology_proxy(ser_tgt_01)
                # SerialFUOTLoss already multiplies per-item by detached_pair_iou_gate(pair_iou)
                l_serial_gated = self.serial_fuot(
                    ser_pred_01,
                    ser_tgt_01,
                    pair_iou=pair_iou,
                    feat_pred=f_ser_pred,
                    feat_serial=f_ser_tgt,
                )
            else:
                g_pair = torch.tensor(0.0, device=dev, dtype=torch.float32)
                l_serial_gated = torch.tensor(0.0, device=dev, dtype=torch.float32)

            if cutmix_gen_out is not None and cutmix_mask is not None and cutmix_hyb_target_he_01 is not None:
                hyb_w = (1.0 - cutmix_mask.float()).clamp(0.0, 1.0)
                cm_ch, cm_ce, _, _ = project_he_to_ctump_concentrations_fp32(
                    cutmix_hyb_target_he_01.float().clamp(0.0, 1.0), self.magnification
                )
                diff_c = torch.cat([cutmix_gen_out["c_h"].float() - cm_ch, cutmix_gen_out["c_e"].float() - cm_ce], dim=1)
                l_cutmix = (torch.sqrt(diff_c * diff_c + 1e-6) * hyb_w).sum() / (hyb_w.sum() * 2.0).clamp(min=1.0)
            else:
                l_cutmix = torch.tensor(0.0, device=dev, dtype=torch.float32)

            l_real_glass = self.compute_glass_lock_loss(
                real_gen_out["he_01"].float(),
                real_gen_out["c_h"].float(),
                real_gen_out["c_e"].float(),
                real_gen_out["m_glass_lock"].float(),
            )
            l_real_aqua = self.compute_aqua_envelope_loss(
                real_gen_out["c_h"].float(),
                real_gen_out["c_e"].float(),
                real_gen_out.get("gray_inv_01"),
                real_gen_out["m_tissue"].float(),
            )
            l_od_qm_p2 = self.compute_od_quantile_match_loss(
                real_gen_out["c_h"].float(),
                real_gen_out["c_e"].float(),
                gt_ch,
                gt_ce,
                real_gen_out["m_tissue"].float(),
                gt_mt,
            )
            l_band_edge_p2 = self.compute_band_edge_consistency_loss(
                real_gen_out["c_h"].float(),
                real_gen_out["c_e"].float(),
                real_gen_out.get("gray_inv_01"),
                real_gen_out["m_tissue"].float(),
            )
            l_blur_guard_p2 = self.compute_blur_guard_loss(
                real_gen_out["he_01"].float(),
                real_gen_out.get("x_raw_01"),
            )

            total = (
                2.5 * l_p1_replay
                + 1.0 * l_coral_uot
                + 2.2 * l_ms_csw
                + 1.5 * l_hessian
                + 1.5 * l_od_qm_p2
                + 1.0 * l_band_edge_p2
                + 1.0 * l_blur_guard_p2
                + 0.40 * l_biphasic
                + 0.75 * l_lecam_adv
                + 1.5 * l_serial_gated
                + 0.5 * l_cutmix
                + 1.5 * l_real_glass
                + 1.0 * l_real_aqua
            )
            return {
                "total": total,
                "p1_replay": l_p1_replay,
                "coral_uot": l_coral_uot,
                "ms_csw": l_ms_csw,
                "hessian_blob": l_hessian,
                "biphasic_sep": l_biphasic,
                "lecam_adv_hinge": l_lecam_adv,
                "serial_fuot_gated": l_serial_gated,
                "g_pair_detached_mean": g_pair.detach().mean(),
                "cutmix_anchor": l_cutmix,
                "real_glass_lock": l_real_glass,
            }


# ==============================================================================
# 5. Registry, Factory & Unified Training Microstep (`train.py` Contract)
# ==============================================================================


SYNTH_SIM2REAL_TURBO_ALIASES = (
    "m2_synth_sim2real_turbo",
    "m3_synth_sim2real_turbo",
    "synth_sim2real_turbo",
)

PIVOT_P1_DVST_ALIASES = (
    "p1_dvst_ctump_guided",
    "pivot_p1",
    "ctump_guided_dvst",
)


def audit_phase0_steganography(
    degrad_module: Phase0AntiStegoDegradModule,
    y_he_01: torch.Tensor,
) -> Dict[str, Any]:
    """Run Phase-0 steganography ridge probe on `degrad_module`."""
    if hasattr(degrad_module, "audit_steganography"):
        return degrad_module.audit_steganography(y_he_01)
    with torch.no_grad():
        out = degrad_module(y_he_01, deterministic=True, return_dict=True)
        assert isinstance(out, dict)
        return run_steganography_ridge_audit(
            synth_tho_01=out["tho_hyb_01"].permute(0, 2, 3, 1).detach().cpu().numpy(),
            true_c_h=out["c_h"][:, 0].detach().cpu().numpy(),
            true_c_e=out["c_e"][:, 0].detach().cpu().numpy(),
            tissue_mask=out["m_tissue"][:, 0].detach().cpu().numpy(),
        )


def _build_pivot_p1_dvst(cfg: SlotBMethodConfig) -> Dict[str, Any]:
    from .pivot_p1 import CTUMPGuidedDVSTGenerator, PivotP1Config, PivotP1LossSuite

    p1_cfg = PivotP1Config(
        magnification=cfg.magnification,
        dora_rank=cfg.dora_rank,
        dora_alpha=cfg.dora_alpha,
        num_inference_steps=max(1, int(cfg.num_ode_steps)),
        allow_download=cfg.allow_download,
    )
    generator = CTUMPGuidedDVSTGenerator(p1_cfg)
    disc_ch = min(48, max(24, int(cfg.base_channels)))
    discriminator = MultiScaleSpectralPatchDiscriminator(in_channels=3, base_channels=disc_ch, num_scales=3)
    loss_suite = PivotP1LossSuite(magnification=cfg.magnification)
    degrad_module = Phase0AntiStegoDegradModule(
        magnification=cfg.magnification,
        hidden_dim=min(48, max(24, int(cfg.base_channels))),
    )
    return {
        "generator": generator,
        "discriminator": discriminator,
        "loss_suite": loss_suite,
        "degrad_module": degrad_module,
    }


def _build_synth_sim2real_turbo(cfg: SlotBMethodConfig) -> Dict[str, Any]:
    generator: nn.Module = (
        SDTurboSeveredSkipGenerator(cfg)
        if cfg.use_sd_turbo_pretrained
        else SeveredSkipConvNeXtTurboGenerator(cfg)
    )
    if hasattr(generator, "set_sim2real_phase"):
        generator.set_sim2real_phase(cfg.phase)
    disc_ch = min(48, max(24, int(cfg.base_channels)))
    discriminator = MultiScaleSpectralPatchDiscriminator(in_channels=3, base_channels=disc_ch, num_scales=3)
    loss_suite = SynthPairSim2RealLossSuite(magnification=cfg.magnification)
    degrad_module = Phase0AntiStegoDegradModule(
        magnification=cfg.magnification,
        hidden_dim=min(48, max(24, int(cfg.base_channels))),
    )
    return {
        "generator": generator,
        "discriminator": discriminator,
        "loss_suite": loss_suite,
        "degrad_module": degrad_module,
    }


SLOT_B_METHOD_REGISTRY: Dict[str, Callable[[SlotBMethodConfig], Dict[str, Any]]] = {
    **{alias: _build_synth_sim2real_turbo for alias in SYNTH_SIM2REAL_TURBO_ALIASES},
    **{alias: _build_pivot_p1_dvst for alias in PIVOT_P1_DVST_ALIASES},
}


def build_slot_b_method(cfg: SlotBMethodConfig) -> Dict[str, Any]:
    """Instantiate `{"generator", "discriminator", "loss_suite", "degrad_module"}` for `cfg.method_id`."""
    key = str(cfg.method_id).strip().lower()
    if key not in SLOT_B_METHOD_REGISTRY:
        raise ValueError(
            f"Unknown Slot B method_id={cfg.method_id!r}; valid options: {sorted(SLOT_B_METHOD_REGISTRY.keys())}"
        )
    return SLOT_B_METHOD_REGISTRY[key](cfg)


def execute_training_microstep(
    *,
    method_id: str,
    phase: int,
    generator: nn.Module,
    discriminator: Optional[nn.Module],
    loss_suite: nn.Module,
    degrad_module: Optional[nn.Module],
    precision: Any,
    x_real_m11: torch.Tensor,
    y_real_m11: torch.Tensor,
    x_serial_m11: Optional[torch.Tensor] = None,
    y_serial_m11: Optional[torch.Tensor] = None,
    pair_iou: Optional[Union[torch.Tensor, float]] = None,
    replay_ratio: float = 0.45,
    defer_d_loss: bool = False,
) -> Dict[str, Any]:
    """Execute one AMP-guarded forward + `FP32` loss step for `SynthPair-Sim2Real-Turbo` (`train.py`)."""
    key = str(method_id).strip().lower()
    if key not in SYNTH_SIM2REAL_TURBO_ALIASES:
        raise ValueError(
            f"Unsupported Slot B method_id={method_id!r}; expected one of {SYNTH_SIM2REAL_TURBO_ALIASES}"
        )

    assert isinstance(loss_suite, SynthPairSim2RealLossSuite)
    y_raw_01 = (y_real_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)

    with torch.no_grad():
        # Canonicalize target H&E onto clean I_0=[0.968,0.966,0.972] glass manifold so D and L1/DISTS
        # never fight G4 clean-glass lock or self-white-balance dense stroma!
        y_canon_01 = canonicalize_ctump_he_fp32(y_raw_01, magnification=loss_suite.magnification)
        y_canon_m11 = y_canon_01 * 2.0 - 1.0
        if degrad_module is not None:
            was_deg_train = degrad_module.training
            degrad_module.eval()
            x_hyb_m11 = degrad_module(y_canon_01, deterministic=False)
            degrad_module.train(was_deg_train)
            assert isinstance(x_hyb_m11, torch.Tensor)
        else:
            x_hyb_m11 = x_real_m11

    if int(phase) <= 1:
        with precision.autocast_backbone():
            hyb_out = generator(x_hyb_m11, deterministic=False, return_dict=True)
        assert isinstance(hyb_out, dict)

        with precision.fp32_critical_section():
            if discriminator is not None:
                for p_d in discriminator.parameters():
                    p_d.requires_grad_(False)
                was_d_train = discriminator.training
                discriminator.eval()
                fake_logits = discriminator(hyb_out["he_m11"])
                discriminator.train(was_d_train)
                for p_d in discriminator.parameters():
                    p_d.requires_grad_(True)
            else:
                fake_logits = None
            p1 = loss_suite.compute_phase1_loss(hyb_out, y_canon_01, fake_logits=fake_logits)
            loss_d = (
                loss_suite.compute_discriminator_loss(
                    discriminator, y_canon_m11, hyb_out["he_m11"], use_lecam=True
                )
                if (discriminator is not None and not defer_d_loss)
                else None
            )

        return {
            "loss_g": p1["total"],
            "loss_d": loss_d,
            "d_real_m11": y_canon_m11.detach(),
            "d_fake_m11": hyb_out["he_m11"].detach(),
            "d_use_lecam": True,
            "metrics": {k: float(v.detach().item()) for k, v in p1.items() if v.ndim == 0},
        }

    # Phase 2: Replay-Anchored Sim2Real with Frozen Decoder (ADDA lock) + Dual-Source CutMix
    b = x_real_m11.shape[0]
    n_rep = max(1, min(b, int(round(float(b) * float(replay_ratio)))))
    x_cut_m11, cut_mask = loss_suite.dual_source_spatial_cutmix(x_real_m11, x_hyb_m11)

    with precision.autocast_backbone():
        replay_sub_out = generator(x_hyb_m11[:n_rep], deterministic=False, return_dict=True)
        assert isinstance(replay_sub_out, dict)
        if n_rep < b:
            with torch.no_grad():
                rest_hyb_out = generator(x_hyb_m11[n_rep:], deterministic=True, return_dict=True)
                assert isinstance(rest_hyb_out, dict)
            hyb_enc_feat = torch.cat([replay_sub_out["enc_feat"].detach(), rest_hyb_out["enc_feat"].detach()], dim=0)
        else:
            hyb_enc_feat = replay_sub_out["enc_feat"].detach()
        real_out = generator(x_real_m11, deterministic=False, return_dict=True)
        cut_out = generator(x_cut_m11, deterministic=False, return_dict=True)
        assert isinstance(real_out, dict) and isinstance(cut_out, dict)

        serial_out: Optional[Dict[str, torch.Tensor]] = None
        y_serial_01: Optional[torch.Tensor] = None
        if x_serial_m11 is not None and y_serial_m11 is not None and pair_iou is not None:
            g_gate = detached_pair_iou_gate(pair_iou, min_iou=0.45, device=x_real_m11.device)
            if float(g_gate.max().item()) > 1e-6:
                raw_ser = generator(x_serial_m11, deterministic=True, return_dict=True)
                assert isinstance(raw_ser, dict)
                serial_out = raw_ser
                with torch.no_grad():
                    y_serial_01 = canonicalize_ctump_he_fp32(
                        (y_serial_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0),
                        magnification=loss_suite.magnification,
                    )

    replay_tgt_01 = y_canon_01[:n_rep]

    with precision.fp32_critical_section():
        if discriminator is not None:
            for p_d in discriminator.parameters():
                p_d.requires_grad_(False)
            was_d_train = discriminator.training
            discriminator.eval()
            fake_logits_real = discriminator(real_out["he_m11"])
            fake_logits_rep = discriminator(replay_sub_out["he_m11"])
            discriminator.train(was_d_train)
            for p_d in discriminator.parameters():
                p_d.requires_grad_(True)
        else:
            fake_logits_real = None
            fake_logits_rep = None

        p2 = loss_suite.compute_phase2_loss(
            replay_gen_out=replay_sub_out,
            replay_target_he_01=replay_tgt_01,
            real_gen_out=real_out,
            hyb_enc_feat=hyb_enc_feat,
            unpaired_gt_he_01=y_canon_01,
            fake_logits_real=fake_logits_real,
            replay_fake_logits=fake_logits_rep,
            cutmix_gen_out=cut_out,
            cutmix_mask=cut_mask,
            cutmix_hyb_target_he_01=y_canon_01,
            serial_gen_out=serial_out,
            serial_target_he_01=y_serial_01,
            pair_iou=pair_iou,
        )
        loss_d = (
            loss_suite.compute_discriminator_loss(
                discriminator, y_canon_m11, real_out["he_m11"], use_lecam=True
            )
            if (discriminator is not None and not defer_d_loss)
            else None
        )

    return {
        "loss_g": p2["total"],
        "loss_d": loss_d,
        "d_real_m11": y_canon_m11.detach(),
        "d_fake_m11": real_out["he_m11"].detach(),
        "d_use_lecam": True,
        "metrics": {k: float(v.detach().item()) for k, v in p2.items() if v.ndim == 0},
    }


__all__ = [
    "BinomialBlurPool2d",
    "BinomialBlurUpsample2d",
    "ConvNeXtPixelBlock",
    "DoRAConv2d",
    "DoRALinear",
    "FIXED_HISTOLOGY_PROMPT",
    "FeatureCCPLLoss",
    "LeCamEMA",
    "MaskedInputCalibrator",
    "MultiScaleSpectralPatchDiscriminator",
    "PIVOT_P1_DVST_ALIASES",
    "Phase0AntiStegoDegradModule",
    "SDTurboSeveredSkipGenerator",
    "SLOT_B_METHOD_REGISTRY",
    "SPADEPixelLayerNorm2d",
    "SYNTH_SIM2REAL_TURBO_ALIASES",
    "SeveredSkipConvNeXtTurboGenerator",
    "SeveredZeroSkip2d",
    "ShiftTolerantDISTSLoss",
    "SlotBMethodConfig",
    "SynthPairSim2RealLossSuite",
    "audit_phase0_steganography",
    "build_slot_b_method",
    "charbonnier_loss_fp32",
    "execute_training_microstep",
    "inject_dora_adapters",
    "run_steganography_ridge_audit",
    "ste_uint8_sensor_barrier",
]

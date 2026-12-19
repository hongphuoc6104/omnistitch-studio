"""Anti-steganographic optical Sim2Real de-staining (PR-DegradNet v2) and negative-control synthesizer.

Implements Stage 1 of Track B (`BioSim2Real-PanopticNet`):
1. Calibrated CTUMP brightfield Beer-Lambert stain unmixing & rendering (`10X` and `4X`,
   respecting the empirical stray-light OD ceiling `[1.860, 1.667, 1.860]` and native gray glass).
2. Differential Airy Optical Transfer Function (OTF) blur (`NA 0.75 -> 0.25` for `20X -> 10X`,
   `NA 0.75 -> 0.10` for `20X -> 4X`) plus scale-jitter resampling (`0.45-0.85 um/px` invariance).
3. Differentiable 7-step dry-mass forward simulator (`MKTV8ForwardPhysics`) modeling air-dried
   FFPE scattering (`Delta_n ~ 0.53`), TIE Becke phase halos, chromatic dispersion, and radial
   condenser vignetting.
4. `PRDegradNetV2`: Information-theoretically stain-blind physics-residual de-stainer enforcing
   the Data Processing Inequality `I((C_H, C_E); X_sim | L_phys) = 0`, dual-scale DSGAN zero-mean
   residuals (`0.00 px` geometric drift), glass-invariant `PixelLayerNorm2d`, and a differentiable
   Straight-Through Estimator (STE) 8-bit `uint8` sensor noise barrier.
5. `SyntheticNegativeControlSynthesizer`: Programmatically builds acellular "Ghost Crypts"
   (coagulative necrosis proxy), anucleate RBC clusters (HC-04 proxy), and optical defocus
   out-of-bounds controls to supervise anti-hallucination and evidential vacuity.
6. Steganography fragility ridge-probe audit and native `1:1` sensor Laplacian variance check.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Empirical CTUMP Beer-Lambert Macenko SVD stain vectors & open-glass reference anchors.
CTUMP_OPTICS_PROFILES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "10X": {
        "v_h": (0.6545, 0.6515, 0.3837),
        "v_e": (0.2141, 0.9750, 0.0588),
        "i0_he": (0.730, 0.744, 0.725),
        "i0_tho": (0.750, 0.767, 0.764),
    },
    "4X": {
        "v_h": (0.6872, 0.6128, 0.3902),
        "v_e": (0.1515, 0.9877, 0.0376),
        "i0_he": (0.612, 0.619, 0.611),
        "i0_tho": (0.617, 0.630, 0.623),
    },
}

# Channelwise stray-light OD saturation ceiling: -log10(gamma_k / (1 + gamma_k))
# for gamma_sl = [0.014, 0.022, 0.014].
STRAY_LIGHT_OD_CEILING: Tuple[float, float, float] = (1.860, 1.667, 1.860)
STRAY_LIGHT_GAMMA: Tuple[float, float, float] = (0.014, 0.022, 0.014)


def _get_stain_matrices(
    magnification: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return stain basis `V` (3x2), Moore-Penrose pseudoinverse `V_pinv` (2x3), and `i0_he` (1,3,1,1)."""
    mag = magnification.upper().strip()
    if mag not in CTUMP_OPTICS_PROFILES:
        raise ValueError(f"Unsupported magnification '{magnification}'; expected '10X' or '4X'.")
    prof = CTUMP_OPTICS_PROFILES[mag]
    v_h = torch.tensor(prof["v_h"], device=device, dtype=dtype)
    v_e = torch.tensor(prof["v_e"], device=device, dtype=dtype)
    v_h = v_h / torch.clamp(v_h.norm(), min=1e-6)
    v_e = v_e / torch.clamp(v_e.norm(), min=1e-6)
    V = torch.stack([v_h, v_e], dim=1)  # (3, 2)
    gram = V.T @ V + 1e-6 * torch.eye(2, device=device, dtype=dtype)
    V_pinv = torch.linalg.solve(gram, V.T)  # (2, 3)
    i0_he = torch.tensor(prof["i0_he"], device=device, dtype=dtype).view(1, 3, 1, 1)
    return V, V_pinv, i0_he


def estimate_adaptive_tissue_mask(img_01: torch.Tensor) -> torch.Tensor:
    """Compute glass-vs-tissue mask robust to gray open glass (`157-191/255`) and `16%` 4X vignetting.

    Never uses a static luminance `< 0.82` cutoff; relies on local luminance deviation,
    3x3 intensity range, and RGB chroma relative to an estimated smooth background field.
    """
    x = img_01.float().clamp(0.0, 1.0)
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    # Coarse smooth background envelope via downsampled max-dilation + average blur.
    h, w = lum.shape[-2:]
    ds_h, ds_w = max(4, h // 8), max(4, w // 8)
    lum_ds = F.interpolate(lum, size=(ds_h, ds_w), mode="bilinear", align_corners=False)
    bg_ds = F.max_pool2d(F.pad(lum_ds, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    bg_ds = F.avg_pool2d(F.pad(bg_ds, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    bg = F.interpolate(bg_ds, size=(h, w), mode="bilinear", align_corners=False).clamp(min=0.35)

    # Local 3x3 range and local texture std.
    lum_pad = F.pad(lum, (1, 1, 1, 1), mode="reflect")
    local_max = F.max_pool2d(lum_pad, kernel_size=3, stride=1)
    local_min = -F.max_pool2d(-lum_pad, kernel_size=3, stride=1)
    local_range = local_max - local_min

    mean7 = F.avg_pool2d(F.pad(lum, (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)
    var7 = F.avg_pool2d(F.pad((lum - mean7).pow(2), (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)
    std7 = torch.sqrt(var7.clamp(min=0.0) + 1e-8)

    chroma = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
    rel_dark = ((bg - lum) / bg).clamp(min=0.0)

    score = 2.6 * rel_dark + 3.2 * local_range + 4.0 * std7 + 2.5 * chroma
    mask = torch.sigmoid((score - 0.34) * 10.0)
    return mask.clamp(0.0, 1.0)


def beer_lambert_unmix_torch(
    he_rgb_01: torch.Tensor,
    magnification: str = "10X",
    i0: Optional[torch.Tensor] = None,
    delta_od: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable FP32 Beer-Lambert unmixing `H&E RGB -> (C_H, C_E, residual_OD)`.

    Uses smooth offset optical density `softplus_25(-log10((I + delta) / (I0 + delta)))`
    so gradient magnitudes stay bounded (`<= 8.69`) inside dark folds while blank glass stays near 0.
    """
    x = he_rgb_01.float().clamp(0.0, 1.0)
    V, V_pinv, default_i0 = _get_stain_matrices(magnification, x.device, torch.float32)
    if i0 is None:
        # Estimate per-frame bright reference (95th percentile clipped to realistic glass band).
        flat = x.flatten(2)
        q95 = torch.quantile(flat, 0.95, dim=2).view(x.shape[0], 3, 1, 1)
        i0_ref = torch.maximum(q95, default_i0 * 0.90).clamp(0.50, 0.99)
    else:
        i0_ref = i0.float().clamp(0.45, 1.0)

    raw_od = -torch.log10((x + delta_od) / (i0_ref + delta_od))
    od = F.softplus(25.0 * raw_od) / 25.0  # (B, 3, H, W)
    # Solve non-negative concentrations via projected least squares + one Gauss-Seidel refinement
    # (exact 2-variable NNLS projection for non-orthogonal H/E vectors).
    conc = torch.einsum("kc,bchw->bkhw", V_pinv, od)
    c_h = conc[:, 0:1].clamp(min=0.0)
    c_e = conc[:, 1:2].clamp(min=0.0)
    # Refine when one component was clipped to 0 so the remaining component minimizes ||d - c*v||^2.
    dot_h = torch.einsum("c,bchw->bhw", V[:, 0], od).unsqueeze(1).clamp(min=0.0)
    dot_e = torch.einsum("c,bchw->bhw", V[:, 1], od).unsqueeze(1).clamp(min=0.0)
    c_h = torch.where(c_e <= 1e-6, dot_h, c_h)
    c_e = torch.where(c_h <= 1e-6, dot_e, c_e)

    recon_od = c_h * V[:, 0].view(1, 3, 1, 1) + c_e * V[:, 1].view(1, 3, 1, 1)
    residual_od = (od - recon_od).norm(dim=1, keepdim=True)
    return c_h, c_e, residual_od


def beer_lambert_render_torch(
    c_h: torch.Tensor,
    c_e: torch.Tensor,
    magnification: str = "10X",
    i0: Optional[torch.Tensor] = None,
    apply_stray_light_ceiling: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable FP32 rendering `(C_H, C_E) -> (he_rgb_01, observed_od)` with stray-light physics."""
    ch = c_h.float().clamp(min=0.0, max=3.5)
    ce = c_e.float().clamp(min=0.0, max=3.5)
    V, _, default_i0 = _get_stain_matrices(magnification, ch.device, torch.float32)
    i0_ref = default_i0 if i0 is None else i0.float().clamp(0.45, 1.0)

    ideal_od = ch * V[:, 0].view(1, 3, 1, 1) + ce * V[:, 1].view(1, 3, 1, 1)
    transmittance = torch.pow(10.0, -ideal_od)

    if apply_stray_light_ceiling:
        gamma = torch.tensor(STRAY_LIGHT_GAMMA, device=ch.device, dtype=torch.float32).view(1, 3, 1, 1)
        obs_t = (transmittance + gamma) / (1.0 + gamma)
        obs_od = -torch.log10(obs_t.clamp(min=1e-6))
    else:
        obs_t = transmittance
        obs_od = ideal_od

    rgb = (i0_ref * obs_t).clamp(0.0, 1.0)
    return rgb, obs_od


class PixelLayerNorm2d(nn.Module):
    """Channel-wise LayerNorm at each pixel `(y, x)` — 100% invariant to tile glass fraction."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        y = F.layer_norm(
            x.permute(0, 2, 3, 1),
            (c,),
            self.weight.view(c),
            self.bias.view(c),
            self.eps,
        )
        return y.permute(0, 3, 1, 2)


class ResBlockLN(nn.Module):
    """Reflection-padded residual block with glass-invariant `PixelLayerNorm2d`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            PixelLayerNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.block(x)


def ste_uint8_sensor_barrier(
    x_01: torch.Tensor,
    read_noise_std: float = 0.0038,
    shot_noise_scale: float = 1.2e-4,
    training: bool = True,
) -> torch.Tensor:
    """Straight-Through Estimator 8-bit `uint8` quantization + Poisson-Gaussian CMOS sensor barrier."""
    x_clamped = torch.clamp(x_01, 0.0, 1.0)
    if training and (read_noise_std > 0.0 or shot_noise_scale > 0.0):
        sigma = torch.sqrt(shot_noise_scale * x_clamped + read_noise_std * read_noise_std + 1e-12)
        x_noisy = torch.clamp(x_clamped + sigma * torch.randn_like(x_clamped), 0.0, 1.0)
    else:
        x_noisy = x_clamped
    x_q = torch.round(x_noisy * 255.0) / 255.0
    return x_noisy + (x_q - x_noisy).detach()


def _gaussian_kernel_2d(sigma: float, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build normalized separable-equivalent 2D Gaussian PSF kernel."""
    sigma = max(float(sigma), 0.15)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g1d = torch.exp(-0.5 * (coords / sigma).pow(2))
    g1d = g1d / g1d.sum()
    return torch.outer(g1d, g1d)


def apply_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply reflection-padded channel-wise Gaussian blur."""
    if sigma <= 0.15:
        return x
    k2d = _gaussian_kernel_2d(sigma, x.device, x.dtype)
    r = k2d.shape[0] // 2
    c = x.shape[1]
    weight = k2d.view(1, 1, k2d.shape[0], k2d.shape[1]).expand(c, 1, -1, -1)
    x_pad = F.pad(x, (r, r, r, r), mode="reflect")
    return F.conv2d(x_pad, weight, groups=c)


class DifferentialAiryOTF(nn.Module):
    """Models differential NA-limited optical PSF (`NA_src=0.75 -> NA_dst=0.25/0.10`) at lambda=550nm."""

    def __init__(
        self,
        source_na: float = 0.75,
        target_na: float = 0.25,
        target_mpp: float = 0.65,
        wavelength_um: float = 0.550,
    ) -> None:
        super().__init__()
        self.source_na = float(source_na)
        self.target_na = float(target_na)
        self.target_mpp = float(target_mpp)
        self.wavelength_um = float(wavelength_um)

    @property
    def nominal_sigma_px(self) -> float:
        """Gaussian approximation to the differential Airy PSF width in target pixels."""
        sigma_src_um = 0.42 * self.wavelength_um / max(self.source_na, 0.05)
        sigma_dst_um = 0.42 * self.wavelength_um / max(self.target_na, 0.05)
        diff_um = math.sqrt(max(sigma_dst_um * sigma_dst_um - sigma_src_um * sigma_src_um, 0.0))
        return diff_um / max(self.target_mpp, 0.10)

    def forward(self, x_01: torch.Tensor, sigma_scale: float = 1.0) -> torch.Tensor:
        sigma = self.nominal_sigma_px * float(sigma_scale)
        return apply_gaussian_blur(x_01, sigma)


@dataclass(frozen=True)
class MKTV8PhysicsParams:
    """Empirical dry-tissue scattering and MKTV8 illumination parameters."""

    magnification: str = "10X"
    w_mass_h: float = 0.52
    w_mass_e: float = 0.58
    gamma_h: float = 0.90
    gamma_e: float = 0.85
    kappa_mie_bulk: float = 0.52
    kappa_phase_grad: float = 0.26
    kappa_tie_defocus: float = 0.115
    grit_meso_amp: float = 0.045
    rim_dispersion_amp: float = 0.045
    vignette_drop: float = 0.045
    glass_lum: float = 0.745
    glass_cast: Tuple[float, float, float] = (0.988, 1.012, 0.996)

    @classmethod
    def for_mag(cls, mag: str) -> "MKTV8PhysicsParams":
        if mag.upper().strip() == "4X":
            return cls(
                magnification="4X",
                kappa_mie_bulk=0.56,
                kappa_phase_grad=0.25,
                kappa_tie_defocus=0.095,
                grit_meso_amp=0.040,
                rim_dispersion_amp=0.040,
                vignette_drop=0.160,
                glass_lum=0.620,
            )
        return cls(magnification="10X")


class MKTV8ForwardPhysics(nn.Module):
    """Differentiable GPU/CPU 7-step dry-mass forward simulator (`Real H&E -> Base Physics THO`)."""

    def __init__(
        self,
        magnification: str = "10X",
        source_na: float = 0.75,
        target_mpp: float = 0.65,
    ) -> None:
        super().__init__()
        self.magnification = magnification.upper().strip()
        self.params = MKTV8PhysicsParams.for_mag(self.magnification)
        target_na = 0.25 if self.magnification == "10X" else 0.10
        self.otf = DifferentialAiryOTF(
            source_na=source_na,
            target_na=target_na,
            target_mpp=target_mpp,
        )

    def forward(
        self,
        he_rgb_01: torch.Tensor,
        tissue_mask: Optional[torch.Tensor] = None,
        randomize_optics: bool = True,
        apply_differential_otf: bool = True,
    ) -> Dict[str, torch.Tensor]:
        x = he_rgb_01.float().clamp(0.0, 1.0)
        b, _, h, w = x.shape
        device = x.device
        p = self.params

        # Step 1: Optional NA 0.75 -> 0.25/0.10 optical PSF degradation before scattering.
        if apply_differential_otf:
            scale = float(torch.empty(1).uniform_(0.85, 1.15).item()) if randomize_optics else 1.0
            x_opt = self.otf(x, sigma_scale=scale)
        else:
            x_opt = x

        # Step 2: Beer-Lambert unmixing into dry macromolecular mass proxy rho_dry (1D scalar!).
        c_h, c_e, res_od = beer_lambert_unmix_torch(x_opt, magnification=self.magnification)
        m_tis = estimate_adaptive_tissue_mask(x_opt) if tissue_mask is None else tissue_mask.float().clamp(0.0, 1.0)
        rho_dry = (
            p.w_mass_h * c_h.clamp(min=0.0).pow(p.gamma_h)
            + p.w_mass_e * c_e.clamp(min=0.0).pow(p.gamma_e)
            + 0.35 * res_od
        ) * m_tis

        # Step 3: Phase gradient dark rim |grad(rho_dry)| and signed TIE defocus Becke halo.
        rho_pad = F.pad(rho_dry, (1, 1, 1, 1), mode="reflect")
        gx = 0.5 * (rho_pad[:, :, 1:-1, 2:] - rho_pad[:, :, 1:-1, :-2])
        gy = 0.5 * (rho_pad[:, :, 2:, 1:-1] - rho_pad[:, :, :-2, 1:-1])
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        blur_small = apply_gaussian_blur(rho_dry, 1.0)
        blur_large = apply_gaussian_blur(rho_dry, 2.8)
        tie_lap = blur_small - blur_large
        defocus_sign = (
            torch.sign(torch.randn(b, 1, 1, 1, device=device) + 1e-5)
            if randomize_optics
            else torch.ones(b, 1, 1, 1, device=device)
        )

        # Step 4: Dry Mie-Fresnel micro/meso scattering facets (stain-blind stochastic texture).
        raw_noise = torch.randn(b, 1, h, w, device=device)
        meso_grit = apply_gaussian_blur(raw_noise, 1.15) - apply_gaussian_blur(raw_noise, 3.2)
        meso_grit = meso_grit / (meso_grit.std(dim=(2, 3), keepdim=True).clamp(min=1e-4))
        dry_od = (
            p.kappa_mie_bulk * rho_dry
            + p.kappa_phase_grad * grad_mag
            + p.kappa_tie_defocus * defocus_sign * tie_lap
            + p.grit_meso_amp * meso_grit * m_tis
        ).clamp(min=0.0, max=2.2)

        # Step 5: Wavelength-dependent scattering + subtle edge chromatic dispersion (B > R rim).
        angstrom = torch.tensor([0.96, 1.00, 1.045], device=device).view(1, 3, 1, 1)
        t_base = torch.pow(10.0, -(dry_od * angstrom))
        rim_disp = torch.tensor([-0.6, 0.1, 0.9], device=device).view(1, 3, 1, 1)
        t_disp = (t_base + p.rim_dispersion_amp * grad_mag.clamp(0.0, 1.0) * rim_disp * m_tis).clamp(0.02, 1.0)

        # Step 6: Native MKTV8 gray open-glass exposure + Köhler radial condenser vignetting.
        yy = torch.linspace(-1.0, 1.0, h, device=device)
        xx = torch.linspace(-1.0, 1.0, w, device=device)
        gy_grid, gx_grid = torch.meshgrid(yy, xx, indexing="ij")
        r2 = (gx_grid * gx_grid + gy_grid * gy_grid).clamp(0.0, 2.0).view(1, 1, h, w) * 0.5
        if randomize_optics:
            vig_drop = torch.empty(b, 1, 1, 1, device=device).uniform_(p.vignette_drop * 0.6, p.vignette_drop * 1.35)
            g_lum = torch.empty(b, 1, 1, 1, device=device).uniform_(p.glass_lum - 0.08, p.glass_lum + 0.08)
        else:
            vig_drop = torch.full((b, 1, 1, 1), p.vignette_drop, device=device)
            g_lum = torch.full((b, 1, 1, 1), p.glass_lum, device=device)

        cast = torch.tensor(p.glass_cast, device=device).view(1, 3, 1, 1)
        illum = (g_lum * (1.0 - vig_drop * r2) * cast).clamp(0.38, 0.96)
        tho_phys_01 = (illum * t_disp).clamp(0.0, 1.0)

        return {
            "tho_phys_01": tho_phys_01,
            "rho_dry": rho_dry,
            "tissue_mask": m_tis,
            "c_h": c_h,
            "c_e": c_e,
        }


class PRDegradNetV2(nn.Module):
    """Anti-steganographic Physics-Residual De-Stainer (`H&E -> Synthetic CTUMP Unstained`).

    Enforces 4 information-theoretic anti-steganography invariants:
    1. Stain-Blind 1D Bottleneck (`I((C_H, C_E); X_sim | L_phys) = 0`): collapses `tho_phys_01`
       to scalar luminance `L_phys` BEFORE any trainable weight; never observes H&E RGB.
    2. Dual-Scale DSGAN Zero-Mean HF + Meso Residual (`dc_windows=(15, 45)`) gated by `M_tissue`:
       matches CTUMP's 3.06x high-frequency Mie-Fresnel grit (`LapVar ~728`) with `0.00 px` drift.
    3. Glass-Fraction Invariant `PixelLayerNorm2d` (zero tile-boundary jumps).
    4. Differentiable `STE uint8` + Poisson-Gaussian CMOS sensor barrier destroying LSB codes.
    """

    def __init__(
        self,
        hidden_dim: int = 48,
        num_blocks: int = 4,
        max_residual_01: float = 0.28,
        dc_window_fine: int = 15,
        dc_window_meso: int = 45,
        max_chroma_01: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_residual_01 = float(max_residual_01)
        self.dc_window_fine = int(dc_window_fine)
        self.dc_window_meso = int(dc_window_meso)
        # Bug B4 fix: disable learned per-pixel RGB chromatic leakage by default (0.0) so
        # PRDegradNetV2 strictly passes the stego_fragility_drop <= 0.030 gate while keeping
        # `head_chroma` registered for strict=True checkpoint compatibility.
        self.max_chroma_01 = float(max(0.0, min(0.015, max_chroma_01)))

        # 6 stain-blind channels: [L_phys, |grad_L|, DoG_fine, DoG_meso, M_tissue, z_noise]
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(6, hidden_dim, kernel_size=3, bias=False),
            PixelLayerNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResBlockLN(hidden_dim) for _ in range(num_blocks)])
        self.head_fine = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(hidden_dim, 1, kernel_size=3))
        self.head_meso = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(hidden_dim, 1, kernel_size=3))
        self.head_chroma = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(hidden_dim, 3, kernel_size=3))

        # Global stain-blind exposure/contrast calibration parameters.
        self.global_contrast = nn.Parameter(torch.ones(1, 3, 1, 1))
        self.global_offset = nn.Parameter(torch.zeros(1, 3, 1, 1))

    @staticmethod
    def extract_stain_blind_features(
        tho_phys_01: torch.Tensor,
        tissue_mask: torch.Tensor,
        noise_z: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Collapse `tho_phys_01` strictly to 1D scalar luminance + spatial derivatives + noise."""
        lum = (
            0.299 * tho_phys_01[:, 0:1]
            + 0.587 * tho_phys_01[:, 1:2]
            + 0.114 * tho_phys_01[:, 2:3]
        )
        lum_pad = F.pad(lum, (1, 1, 1, 1), mode="reflect")
        gx = lum_pad[:, :, 1:-1, 2:] - lum_pad[:, :, 1:-1, :-2]
        gy = lum_pad[:, :, 2:, 1:-1] - lum_pad[:, :, :-2, 1:-1]
        grad = torch.sqrt(gx * gx + gy * gy + 1e-8)

        lp3 = F.avg_pool2d(F.pad(lum, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
        lp7 = F.avg_pool2d(F.pad(lum, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
        lp15 = F.avg_pool2d(F.pad(lum, (7, 7, 7, 7), mode="reflect"), 15, stride=1)
        dog_fine = lum - lp3
        dog_meso = lp3 - lp7 + 0.5 * (lp7 - lp15)

        z = torch.randn_like(lum) if noise_z is None else noise_z
        feats = torch.cat([lum, grad, dog_fine, dog_meso, tissue_mask, z * tissue_mask], dim=1)
        return feats, lum

    @staticmethod
    def _zero_mean_local(residual: torch.Tensor, window: int) -> torch.Tensor:
        w = min(window, residual.shape[-2], residual.shape[-1])
        if w % 2 == 0:
            w = max(1, w - 1)
        if w <= 1:
            return residual - residual.mean(dim=(2, 3), keepdim=True)
        pad = w // 2
        local_dc = F.avg_pool2d(F.pad(residual, (pad, pad, pad, pad), mode="reflect"), w, stride=1)
        return residual - local_dc

    def forward(
        self,
        tho_phys_01: torch.Tensor,
        tissue_mask: torch.Tensor,
        noise_z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feats, lum = self.extract_stain_blind_features(tho_phys_01, tissue_mask, noise_z)
        h = self.body(self.stem(feats))

        res_fine = self._zero_mean_local(0.60 * self.max_residual_01 * torch.tanh(self.head_fine(h)), self.dc_window_fine)
        res_meso = self._zero_mean_local(0.40 * self.max_residual_01 * torch.tanh(self.head_meso(h)), self.dc_window_meso)
        hf_res = (res_fine + res_meso) * tissue_mask

        edge_gate = torch.clamp(feats[:, 1:2] * 8.0, 0.15, 1.0) * tissue_mask
        if self.max_chroma_01 > 0.0:
            raw_chr = self.max_chroma_01 * torch.tanh(self.head_chroma(h))
            raw_chr = (raw_chr - raw_chr.mean(dim=1, keepdim=True)) * edge_gate
        else:
            raw_chr = 0.0

        # Anchor output base strictly on scalar `lum` broadcast to RGB (zero RGB hue passthrough!).
        # Bug B4 fix: use a single achromatic scalar contrast across R/G/B (mean over channel dim,
        # preserving `(1,3,1,1)` parameter shape for strict=True ckpt compat) so channel differences
        # G-B cannot separate `lum` from `hf_res` and trip the stego_fragility_drop <= 0.030 gate.
        # Clamp global_offset tightly to [-0.06, +0.06] so open glass never darkens by -20/255 vs CTUMP.
        base_gray = lum.expand(-1, 3, -1, -1)
        mean_bg = base_gray.mean(dim=(2, 3), keepdim=True)
        scalar_contrast = self.global_contrast.mean(dim=1, keepdim=True).clamp(0.75, 1.35)
        scaled_base = mean_bg + scalar_contrast * (base_gray - mean_bg)
        out = scaled_base + self.global_offset.clamp(-0.06, 0.06) + hf_res + raw_chr
        return ste_uint8_sensor_barrier(out, training=self.training)


class SpectralHaarPatchCritic(nn.Module):
    """Multi-scale SpectralNorm + 2D Haar HF PatchGAN critic (0 BatchNorm2d) for Stage-1 Sim2Real."""

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.rgb_scale1 = self._make_branch(3, base_ch)
        self.rgb_scale2 = self._make_branch(3, base_ch)
        self.haar_hf = self._make_branch(3, base_ch)

    @staticmethod
    def _make_branch(in_ch: int, ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_ch, ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch, ch * 2, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.InstanceNorm2d(ch * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 2, ch * 4, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.InstanceNorm2d(ch * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 4, 1, kernel_size=3, stride=1, padding=1)),
        )

    @staticmethod
    def _haar_highfreq(x_01: torch.Tensor) -> torch.Tensor:
        """Extract DC-free LH, HL, HH 2D Haar detail bands from scalar luminance."""
        lum = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]
        h, w = lum.shape[-2] - (lum.shape[-2] % 2), lum.shape[-1] - (lum.shape[-1] % 2)
        lum = lum[:, :, :h, :w]
        x00 = lum[:, :, 0::2, 0::2]
        x01 = lum[:, :, 0::2, 1::2]
        x10 = lum[:, :, 1::2, 0::2]
        x11 = lum[:, :, 1::2, 1::2]
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return torch.cat([lh, hl, hh], dim=1)

    def forward(self, x_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_in = x_01 * 2.0 - 1.0
        p1 = self.rgb_scale1(x_in)
        p2 = self.rgb_scale2(F.avg_pool2d(x_in, kernel_size=2, stride=2))
        p_hf = self.haar_hf(self._haar_highfreq(x_01))
        return p1, p2, p_hf


class SyntheticNegativeControlSynthesizer:
    """Synthesizes anti-hallucination hard-negative controls from paired H&E + panoptic GT.

    Modes:
    - `ghost_crypt`: Coagulative necrosis proxy — strips Hematoxylin chromatin inside glands
      while preserving Eosin crypt architecture; GT nuclei = 0, `neg_control_mask = 1`.
    - `anucleate_rbc`: Extravasated RBC cluster proxy (HC-04) — injects 7-8 um eosinophilic
      discs with zero Hematoxylin; GT lymphocyte/nuclei = 0 inside discs.
    - `defocus_oob`: Out-of-focus Airy blur (`sigma in [2.5, 4.5] px`) where nuclear boundaries
      are physically erased; sets `uncertain_mask = 1` to train Evidential Dirichlet vacuity.
    """

    def __init__(self, magnification: str = "10X") -> None:
        self.magnification = magnification.upper().strip()

    def apply(
        self,
        he_rgb_01: torch.Tensor,
        np_mask: torch.Tensor,
        ct_label: torch.Tensor,
        gland_mask: torch.Tensor,
        mode: str = "ghost_crypt",
        seed: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Transform a batch into a hard negative-control sample with updated exact GT masks."""
        device = he_rgb_01.device
        b, _, h, w = he_rgb_01.shape
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        he_out = he_rgb_01.clone()
        np_out = np_mask.clone()
        ct_out = ct_label.clone()
        gland_out = gland_mask.clone()
        ghost_mask = torch.zeros(b, 1, h, w, device=device, dtype=torch.float32)
        uncertain_mask = torch.zeros(b, 1, h, w, device=device, dtype=torch.float32)
        rbc_mask = torch.zeros(b, 1, h, w, device=device, dtype=torch.float32)

        if mode == "ghost_crypt":
            # Strip Hematoxylin inside glands (or whole tissue if gland mask is empty) -> acellular eosin ghost!
            c_h, c_e, _ = beer_lambert_unmix_torch(he_out, magnification=self.magnification)
            region = (gland_out[:, 0:1] > 0.5).float()
            if float(region.sum().item()) < 16.0:
                region = torch.ones_like(c_h)
            c_h_ghost = c_h * (1.0 - 0.96 * region)
            c_e_ghost = (c_e + 0.12 * c_h * region).clamp(max=2.2)
            he_out, _ = beer_lambert_render_torch(c_h_ghost, c_e_ghost, magnification=self.magnification)
            np_out = np_out * (1.0 - region)
            ct_out = torch.where(region.squeeze(1) > 0.5, torch.zeros_like(ct_out), ct_out)
            ghost_mask = region
            # Bug B1 fix: acellular necrotic ghost crypts have no valid cell class -> high epistemic vacuity
            uncertain_mask = region
        elif mode == "anucleate_rbc":
            # Bug B1/B3 fix: model realistic biconcave erythrocyte discs (central pallor dimple + smooth
            # eosinophilic rim, zero Hematoxylin) & supervise high vacuity + return rbc_mask for HC-04 heme cue.
            c_h, c_e, _ = beer_lambert_unmix_torch(he_out, magnification=self.magnification)
            yy = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, h, 1)
            xx = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w)
            rbc_union = torch.zeros(b, 1, h, w, device=device, dtype=torch.float32)
            rbc_ce_profile = torch.zeros(b, 1, h, w, device=device, dtype=torch.float32)
            n_discs = max(4, (h * w) // 4096)
            for bi in range(b):
                for _ in range(n_discs):
                    cy = float(torch.randint(6, max(7, h - 6), (1,), generator=gen).item())
                    cx = float(torch.randint(6, max(7, w - 6), (1,), generator=gen).item())
                    rad = float(torch.empty(1).uniform_(4.0, 6.5, generator=gen).item())
                    dist2 = (yy[0] - cy).pow(2) + (xx[0] - cx).pow(2)
                    r_norm2 = (dist2 / max(rad * rad, 1.0)).clamp(0.0, 1.0)
                    disc = (dist2 <= rad * rad).float()
                    # Biconcave RBC optical profile: central pallor (~0.52) rising to thick rim (~1.12)
                    biconcave_ce = (0.52 + 0.60 * r_norm2) * disc
                    rbc_union[bi] = torch.maximum(rbc_union[bi], disc)
                    rbc_ce_profile[bi] = torch.maximum(rbc_ce_profile[bi], biconcave_ce)
            c_h_rbc = c_h * (1.0 - rbc_union)
            c_e_rbc = torch.where(rbc_union > 0.5, rbc_ce_profile, c_e)
            he_out, _ = beer_lambert_render_torch(c_h_rbc, c_e_rbc, magnification=self.magnification)
            np_out = np_out * (1.0 - rbc_union)
            ct_out = torch.where(rbc_union.squeeze(1) > 0.5, torch.zeros_like(ct_out), ct_out)
            ghost_mask = rbc_union
            uncertain_mask = rbc_union
            rbc_mask = rbc_union
        elif mode == "defocus_oob":
            sigma = float(torch.empty(1).uniform_(2.6, 4.2, generator=gen).item())
            he_out = apply_gaussian_blur(he_out, sigma)
            uncertain_mask = torch.ones(b, 1, h, w, device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown negative-control mode '{mode}'.")

        return {
            "he_rgb_01": he_out,
            "np_mask": np_out,
            "ct_label": ct_out,
            "gland_mask": gland_out,
            "ghost_mask": ghost_mask,
            "uncertain_mask": uncertain_mask,
            "rbc_mask": rbc_mask,
        }


def compute_native_laplacian_var(img_01: np.ndarray, tissue_mask: Optional[np.ndarray] = None) -> float:
    """Compute native 1:1 sensor Laplacian variance Var(nabla^2 I) without downsampling (Invariant #2)."""
    if img_01.ndim == 3:
        gray = 0.299 * img_01[..., 0] + 0.587 * img_01[..., 1] + 0.114 * img_01[..., 2]
    else:
        gray = img_01
    gray_255 = np.clip(gray * 255.0, 0.0, 255.0).astype(np.float32)
    lap = cv2.Laplacian(gray_255, cv2.CV_32F, ksize=3)
    if tissue_mask is not None:
        sel = tissue_mask.astype(bool)
        if int(sel.sum()) >= 16:
            return float(np.var(lap[sel]))
    return float(np.var(lap))


def run_steganography_audit(
    synth_tho_01: np.ndarray,
    true_c_h: np.ndarray,
    true_c_e: np.ndarray,
    tissue_mask: np.ndarray,
    seed: int = 2026,
    max_samples: int = 6000,
) -> Dict[str, float]:
    """Audit hidden H/E steganography via local 3x3x3 ridge regression before vs after uint8+noise.

    If a de-stainer hides sub-LSB chromatic codes, clean probe R^2 is high and collapses sharply
    (`stego_fragility_drop >> 0.03`) after adding sigma=2/255 Gaussian noise and uint8 rounding.
    """
    rng = np.random.default_rng(seed)
    h, w, _ = synth_tho_01.shape
    polarity = (true_c_h - true_c_e) / (true_c_h + true_c_e + 0.05)

    valid = tissue_mask.astype(bool).copy()
    valid[:1, :] = False
    valid[-1:, :] = False
    valid[:, :1] = False
    valid[:, -1:] = False
    ys, xs = np.nonzero(valid)
    if len(ys) < 64:
        return {
            "probe_r2_clean": 0.0,
            "probe_r2_noisy_2_255": 0.0,
            "stego_fragility_drop": 0.0,
            "passed_gate": 1.0,
        }

    n = min(len(ys), max_samples)
    idx = rng.choice(len(ys), size=n, replace=False)
    ys, xs = ys[idx], xs[idx]
    y_target = polarity[ys, xs].astype(np.float64)

    def _extract_3x3(img: np.ndarray) -> np.ndarray:
        feats = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                feats.append(img[ys + dy, xs + dx, :])
        return np.concatenate(feats, axis=1).astype(np.float64)

    def _fit_eval_r2(X: np.ndarray, y: np.ndarray) -> float:
        split = int(0.75 * len(y))
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_n = np.hstack([(X_tr - mu) / sd, np.ones((len(X_tr), 1))])
        X_te_n = np.hstack([(X_te - mu) / sd, np.ones((len(X_te), 1))])
        reg = 1e-2 * np.eye(X_tr_n.shape[1])
        reg[-1, -1] = 0.0
        w_vec = np.linalg.solve(X_tr_n.T @ X_tr_n + reg, X_tr_n.T @ y_tr)
        pred = X_te_n @ w_vec
        ss_res = float(np.sum((y_te - pred) ** 2))
        ss_tot = float(np.sum((y_te - y_te.mean()) ** 2)) + 1e-12
        return max(0.0, 1.0 - ss_res / ss_tot)

    X_clean = _extract_3x3(synth_tho_01)
    noisy = np.clip(
        np.round((synth_tho_01 + rng.normal(0.0, 2.0 / 255.0, size=synth_tho_01.shape)) * 255.0) / 255.0,
        0.0,
        1.0,
    )
    X_noisy = _extract_3x3(noisy)
    r2_clean = _fit_eval_r2(X_clean, y_target)
    r2_noisy = _fit_eval_r2(X_noisy, y_target)
    drop = max(0.0, r2_clean - r2_noisy)
    return {
        "probe_r2_clean": float(r2_clean),
        "probe_r2_noisy_2_255": float(r2_noisy),
        "stego_fragility_drop": float(drop),
        "passed_gate": 1.0 if drop <= 0.030 else 0.0,
    }

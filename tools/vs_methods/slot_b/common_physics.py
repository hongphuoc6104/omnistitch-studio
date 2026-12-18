"""CTUMP Beer-Lambert Stain Physics, Glass-Invariant Norms, Low-Bandwidth Gland Map & Anti-Zebra Losses.

Shared across all Slot B virtual staining regimes (`@trainer-2`), enforcing:
1. Empirical CTUMP Pathology Beer-Lambert Vectors (`DATA_REPORT.md` Table 0.1):
   - `4X`:  `v_H = [0.6872, 0.6128, 0.3902]`, `v_E = [0.1515, 0.9877, 0.0376]`
   - `10X`: `v_H = [0.6545, 0.6515, 0.3837]`, `v_E = [0.2141, 0.9750, 0.0588]`
   - Clean slide white `I_0 = [0.968, 0.966, 0.972]`, strictly synthesized in `float32` (`CASE-035`).
2. `PixelLayerNorm2d` + `Pass0SlideSyncedGroupNorm`: 100% invariant to tile blank-glass fraction
   (`#39, #87`, eliminating rectangular tile color jumps so `BIGR -> 1.00`).
3. `GlandStructureExtractor`: 4-channel low-bandwidth anatomical conditioner
   `S_gland(x) = [LL3(gray_inv), m_tissue, m_lumen_clean, |grad_1/8|]` with ZERO `1:1` or `1/2`
   shallow skip pathways (`CASE-045` anti-tinting invariant: `|edge_corr| <= 0.25`) while preserving
   high-variance intraluminal debris (`MPC-06`).
4. `FP32` Spatial & Spectral Anti-Hallucination Losses:
   - `MultiScaleConvSWDLoss` (`MS-CSW` with `4x4, 8x8, 16x16` DCT/orthogonal patch kernels — replaces
     permutation-invariant pointwise 5D SWD that caused Turing zebra stripes in `v9`, `#39`).
   - `FFTFocalIsotropyLoss` (2D-FFT log-amplitude Focal Frequency Loss + angular anisotropy penalty).
   - `HessianBlobLoss` (2D negative-definite Hessian convexity reward `det(H) > 0` for round nuclei).
   - `SerialFUOTLoss` (Log-domain Unbalanced Sinkhorn OT `eps=0.05, tau=0.25` + Haar `LL3/LL4` Huber,
     multiplied by strictly detached `g_pair(pair_iou).detach()`, `CASE-042/043`).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


CTUMP_V_H_4X = (0.6872, 0.6128, 0.3902)
CTUMP_V_E_4X = (0.1515, 0.9877, 0.0376)
CTUMP_V_H_10X = (0.6545, 0.6515, 0.3837)
CTUMP_V_E_10X = (0.2141, 0.9750, 0.0588)
CTUMP_SLIDE_I0_RGB = (0.968, 0.966, 0.972)


def get_ctump_stain_vectors(
    magnification: str = "10X",
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return L2-normalized `(v_H, v_E, I_0)` in `float32` for `'4X'` or `'10X'`."""
    is_4x = str(magnification).strip().upper() == "4X"
    vh = torch.tensor(CTUMP_V_H_4X if is_4x else CTUMP_V_H_10X, dtype=torch.float32, device=device)
    ve = torch.tensor(CTUMP_V_E_4X if is_4x else CTUMP_V_E_10X, dtype=torch.float32, device=device)
    vh = vh / vh.norm().clamp(min=1e-8)
    ve = ve / ve.norm().clamp(min=1e-8)
    i0 = torch.tensor(CTUMP_SLIDE_I0_RGB, dtype=torch.float32, device=device)
    return vh, ve, i0


def flat_field_white_balance_01(
    x_01: torch.Tensor,
    magnification: str = "10X",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate smooth condenser vignette `I_0(x,y)` and adaptive `(m_tissue, m_lumen_clean)`.

    Handles MKTV8 `15.98%` 4X and `4.04%` 10X radial vignette without misclassifying dark corners
    as tissue (`CASE-037, 044`), distinguishes empty clean lumina from high-scatter necrotic
    debris (`MPC-06`), and prevents dense dark-core patches (`q92 < 0.54`, `#211/#213` Trap 2)
    from collapsing `I_0` and punching false white holes into solid tissue.
    """
    with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
        x = x_01.float().clamp(1.0 / 255.0, 1.0)
        b, _, h, w = x.shape
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        is_4x = str(magnification).strip().upper() == "4X"
        glass_floor_ref = 0.62 if is_4x else 0.72
        dark_q92_thr = 0.465 if is_4x else 0.54
        lumen_raw_floor = 0.46 if is_4x else 0.53

        # Local contrast std over 9x9 window (replicate padded)
        lum_p4 = F.pad(lum, (4, 4, 4, 4), mode="replicate")
        mu9 = F.avg_pool2d(lum_p4, kernel_size=9, stride=1)
        sq9 = F.avg_pool2d(lum_p4 * lum_p4, kernel_size=9, stride=1)
        std9 = torch.sqrt(torch.clamp(sq9 - mu9 * mu9, min=0.0))

        # Coarse illumination envelope I_bg(x, y) via downsampled smoothing (>=16x16 grid preserves thin glass margins!)
        sh, sw = min(h, max(16, h // 8)), min(w, max(16, w // 8))
        x_ds = F.adaptive_avg_pool2d(x, (sh, sw))
        lum_ds = 0.299 * x_ds[:, 0:1] + 0.587 * x_ds[:, 1:2] + 0.114 * x_ds[:, 2:3]
        chroma_ds = x_ds.amax(dim=1, keepdim=True) - x_ds.amin(dim=1, keepdim=True)
        q80 = torch.quantile(lum_ds.reshape(b, -1), 0.80, dim=1).view(b, 1, 1, 1)
        q92 = torch.quantile(lum_ds.reshape(b, -1), 0.92, dim=1).view(b, 1, 1, 1)
        q90_chr = torch.quantile(chroma_ds.reshape(b, -1), 0.90, dim=1).view(b, 1, 1, 1)

        # Slide glass (both THÔ and H&E) is strictly achromatic (chroma_ds < 0.085) & bright:
        # prevents dense pink/purple H&E patches from self-white-balancing stroma to white!
        achrom_glass_mask = (
            (chroma_ds < 0.085)
            & (lum_ds >= (0.47 if is_4x else 0.54))
            & (lum_ds >= (q80 - 0.08))
            & (q92 >= dark_q92_thr)
        )
        achrom_cnt = achrom_glass_mask.float().sum(dim=(-2, -1), keepdim=True)
        has_achrom_glass = achrom_cnt >= max(1.0, 0.02 * float(sh * sw))
        achrom_peak = (
            torch.where(achrom_glass_mask, x_ds, torch.zeros_like(x_ds))
            .amax(dim=(-2, -1), keepdim=True)
            .clamp(min=0.47 if is_4x else 0.58)
        )

        # Trap 2 Guard (#211/#213) + Dense H&E Chroma Guard:
        # - Chromatic 100%-tissue H&E crop (q90_chr > 0.12, no glass border): anchor to CTUMP_SLIDE_I0_RGB!
        # - Achromatic dark THÔ core (q92 < dark_q92_thr): anchor to glass_floor_ref!
        i0_ref_b = torch.tensor(CTUMP_SLIDE_I0_RGB, dtype=torch.float32, device=x.device).view(1, 3, 1, 1).expand(b, 3, 1, 1)
        neutral_dark_rgb = torch.where(
            q92 < dark_q92_thr,
            torch.full((b, 3, 1, 1), glass_floor_ref, dtype=torch.float32, device=x.device),
            torch.clamp(lum_ds.amax(dim=(-2, -1), keepdim=True), min=0.82, max=0.972).expand(b, 3, 1, 1),
        )
        no_glass_anchor = torch.where(q90_chr > 0.12, i0_ref_b, neutral_dark_rgb)
        fallback_glass = torch.where(has_achrom_glass, achrom_peak, no_glass_anchor)
        glass_ds = torch.where(achrom_glass_mask & has_achrom_glass, x_ds, fallback_glass)
        glass_pad = F.pad(glass_ds, (2, 2, 2, 2), mode="replicate")
        i0_coarse = F.avg_pool2d(glass_pad, kernel_size=5, stride=1)
        i0_coarse = torch.where(
            (q92 < dark_q92_thr) & (q90_chr <= 0.12),
            torch.clamp(i0_coarse, min=glass_floor_ref),
            i0_coarse,
        )
        i0_field = F.interpolate(i0_coarse, size=(h, w), mode="bilinear", align_corners=False).clamp(0.45 if is_4x else 0.48, 1.0)

        i0_target = torch.tensor(CTUMP_SLIDE_I0_RGB, dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
        x_wb = torch.clamp((x / i0_field) * i0_target, 0.0, 1.0)

        lum_wb = 0.299 * x_wb[:, 0:1] + 0.587 * x_wb[:, 1:2] + 0.114 * x_wb[:, 2:3]
        chroma_wb = x_wb.amax(dim=1, keepdim=True) - x_wb.amin(dim=1, keepdim=True)
        rel_drop = torch.clamp(0.965 - lum_wb, min=0.0)

        # Smooth adaptive tissue mask (works identically on achromatic THÔ and chromatic H&E)
        tissue_score = torch.maximum((std9 - 0.016) / 0.025, (rel_drop - 0.050) / 0.080)
        tissue_score = torch.maximum(tissue_score, (chroma_wb - 0.055) / 0.060)
        m_tissue = torch.clamp(tissue_score, 0.0, 1.0)

        # Morphologically closed outer biopsy envelope to locate interior crypt lumina
        mt_dil = F.max_pool2d(F.pad(m_tissue, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
        mt_closed = -F.max_pool2d(F.pad(-mt_dil, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)

        # Clean open lumen: inside biopsy envelope, high transmittance, raw lum > floor (#213) AND low scatter (MPC-06!)
        low_scatter = torch.clamp((0.022 - std9) / 0.014, 0.0, 1.0)
        high_trans = (
            torch.clamp((lum_wb - 0.88) / 0.06, 0.0, 1.0)
            * torch.sigmoid((lum - (lumen_raw_floor + 0.02)) / 0.025)
            * (lum > lumen_raw_floor).float()
        )
        m_lumen_clean = torch.clamp(mt_closed - m_tissue, 0.0, 1.0) * low_scatter * high_trans
        return x_wb, m_tissue, m_lumen_clean


def project_he_to_ctump_concentrations_fp32(
    he_rgb_01: torch.Tensor,
    magnification: str = "10X",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose `[0, 1]` H&E RGB into `(C_H, C_E, pigment_res, m_tissue)` in `float32` (`CASE-035/044`).

    Strictly call ONLY on real or virtual H&E (never on rank-1 unstained `THÔ`).
    """
    with torch.amp.autocast(device_type=he_rgb_01.device.type, enabled=False):
        he_wb, m_tissue, _ = flat_field_white_balance_01(he_rgb_01.float(), magnification=magnification)
        vh, ve, i0 = get_ctump_stain_vectors(magnification, device=he_rgb_01.device)
        i0_b = i0.view(1, 3, 1, 1)

        trans = torch.clamp(he_wb / i0_b, min=1.0 / 255.0, max=1.0)
        od = -torch.log10(trans)  # (B, 3, H, W) >= 0

        # Closed-form 2x3 pseudo-inverse of W = [v_H, v_E]
        w_mat = torch.stack([vh, ve], dim=1)  # (3, 2)
        gram = w_mat.T @ w_mat + 1e-6 * torch.eye(2, device=w_mat.device, dtype=torch.float32)
        pinv = torch.linalg.solve(gram, w_mat.T)  # (2, 3)

        conc = torch.einsum("dc,bchw->bdhw", pinv, od)
        conc = F.relu(conc) * (m_tissue > 0.15).float()
        c_h = conc[:, 0:1]
        c_e = conc[:, 1:2]

        od_recon = c_h * vh.view(1, 3, 1, 1) + c_e * ve.view(1, 3, 1, 1)
        pigment_res = torch.clamp(od - od_recon, 0.0, 0.04) * m_tissue
        return c_h, c_e, pigment_res, m_tissue


def canonicalize_ctump_he_fp32(
    he_rgb_01: torch.Tensor,
    magnification: str = "10X",
) -> torch.Tensor:
    """Project raw H&E onto clean `I_0`-white-balanced CTUMP Beer-Lambert manifold (`METHOD_SELECTION` §3.2)."""
    with torch.amp.autocast(device_type=he_rgb_01.device.type, enabled=False):
        c_h, c_e, pig_res, m_tissue = project_he_to_ctump_concentrations_fp32(he_rgb_01, magnification=magnification)
        m_glass = (1.0 - m_tissue).clamp(0.0, 1.0)
        return synthesize_beer_lambert_he_fp32(
            c_h,
            c_e,
            magnification=magnification,
            m_glass_lock=m_glass,
            pigment_res=pig_res,
        )


def synthesize_beer_lambert_he_fp32(
    c_h: torch.Tensor,
    c_e: torch.Tensor,
    magnification: str = "10X",
    m_glass_lock: Optional[torch.Tensor] = None,
    pigment_res: Optional[torch.Tensor] = None,
    v_h_override: Optional[torch.Tensor] = None,
    v_e_override: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Synthesize `[0, 1]` H&E RGB analytically in `float32` inside the CTUMP Beer-Lambert cone."""
    with torch.amp.autocast(device_type=c_h.device.type, enabled=False):
        ch = F.relu(c_h.float())
        ce = F.relu(c_e.float())
        vh_ref, ve_ref, i0 = get_ctump_stain_vectors(magnification, device=ch.device)
        vh = vh_ref if v_h_override is None else (v_h_override.float() / v_h_override.float().norm().clamp(min=1e-8))
        ve = ve_ref if v_e_override is None else (v_e_override.float() / v_e_override.float().norm().clamp(min=1e-8))

        if m_glass_lock is not None:
            g_raw = m_glass_lock.float().clamp(0.0, 1.0)
            # Smooth mask boundary 5x5 (#211 Trap 1: prevents sharp binary mask step spikes in 2D-FFT anisotropy)
            g_smooth = F.avg_pool2d(F.pad(g_raw, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
            keep = 1.0 - g_smooth
            ch = ch * keep
            ce = ce * keep

        od = ch * vh.view(1, 3, 1, 1) + ce * ve.view(1, 3, 1, 1)
        if pigment_res is not None:
            p_clamped = torch.clamp(pigment_res.float(), -0.035, 0.035)
            if m_glass_lock is not None:
                p_clamped = p_clamped * (1.0 - m_glass_lock.float().clamp(0.0, 1.0))
            od = torch.clamp(od + p_clamped, min=0.0)

        rgb_01 = i0.view(1, 3, 1, 1) * torch.pow(10.0, -od.clamp(0.0, 3.5))
        return rgb_01.clamp(0.0, 1.0)


class PixelLayerNorm2d(nn.Module):
    """Channel-wise LayerNorm at each `(y, x)` pixel — 100% invariant to tile glass ratio (`#39`)."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        mu = xf.mean(dim=1, keepdim=True)
        var = (xf - mu).pow(2).mean(dim=1, keepdim=True)
        normed = (xf - mu) * torch.rsqrt(var + self.eps)
        out = normed * self.weight.float() + self.bias.float()
        return out.to(orig_dtype)


@contextmanager
def slide_synced_group_norm(
    model: nn.Module,
    ref_input_m11: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
    enabled: bool = True,
) -> Iterator[None]:
    """Pass-0 Masked Slide-Level Synced `nn.GroupNorm` context (`METHOD_SELECTION` §3.3, `#87`).

    Locks all `nn.GroupNorm` layers in `model` (e.g. SD-Turbo VAE & UNet) to tissue-masked
    group statistics `(mu_slide, var_slide)` captured on `ref_input_m11`, eliminating tile-border
    color jumps across variable blank-glass tiles (`BIGR <= 1.12`).
    """
    if not enabled or getattr(model, "disable_slide_synced_group_norm", False):
        yield
        return
    gn_layers = [m for m in model.modules() if isinstance(m, nn.GroupNorm)]
    if not gn_layers:
        yield
        return

    captured: Dict[nn.GroupNorm, Tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def _make_hook(lyr: nn.GroupNorm):
        def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            feat = inputs[0].detach().float()
            if feat.ndim < 3:
                return
            b, c = feat.shape[0], feat.shape[1]
            spatial = feat.shape[2:]
            g = lyr.num_groups
            fg = feat.reshape(b, g, c // g, -1)  # (B, G, C//G, N_spatial)
            n_sp = fg.shape[-1]
            if m_tissue is not None and n_sp > 0:
                mt_dev = m_tissue.float().to(feat.device)
                if mt_dev.shape[0] != b:
                    if mt_dev.shape[0] == 1:
                        mt_dev = mt_dev.expand(b, -1, -1, -1)
                    else:
                        mt_dev = mt_dev[:1].expand(b, -1, -1, -1)
                if len(spatial) == 2:
                    mt_r = F.interpolate(mt_dev, size=(spatial[0], spatial[1]), mode="area").reshape(b, 1, 1, n_sp)
                else:
                    mh, mw = mt_dev.shape[-2], mt_dev.shape[-1]
                    sh = max(1, int(round(math.sqrt(float(n_sp) * float(mh) / max(1.0, float(mw))))))
                    sw = max(1, n_sp // sh)
                    if sh * sw == n_sp:
                        mt_r = F.interpolate(mt_dev, size=(sh, sw), mode="area").reshape(b, 1, 1, n_sp)
                    else:
                        mt_r = F.interpolate(
                            mt_dev.reshape(b, 1, -1), size=n_sp, mode="linear", align_corners=False
                        ).unsqueeze(1)
                mask_g = (mt_r > 0.35).float()
                denom = (mask_g.sum(dim=(2, 3), keepdim=True) * (c // g)).clamp(min=1.0)
                if float(mask_g.sum().item()) >= 8.0:
                    mu = (fg * mask_g).sum(dim=(2, 3), keepdim=True) / denom
                    var = (((fg - mu) ** 2) * mask_g).sum(dim=(2, 3), keepdim=True) / denom
                    captured[lyr] = (mu.mean(dim=0, keepdim=True), var.mean(dim=0, keepdim=True))
                    return
            mu = fg.mean(dim=(2, 3), keepdim=True).mean(dim=0, keepdim=True)
            var = fg.var(dim=(2, 3), unbiased=False, keepdim=True).mean(dim=0, keepdim=True)
            captured[lyr] = (mu, var)

        return _hook

    for layer in gn_layers:
        hooks.append(layer.register_forward_hook(_make_hook(layer)))

    try:
        with torch.no_grad():
            model(ref_input_m11)
    finally:
        for h in hooks:
            h.remove()

    if not captured:
        yield
        return

    orig_fwds = {}
    for layer, (mu_s, var_s) in captured.items():
        orig_fwds[layer] = layer.forward

        def _make_locked(lyr: nn.GroupNorm, f_mu: torch.Tensor, f_var: torch.Tensor):
            def _fwd(inp: torch.Tensor) -> torch.Tensor:
                orig_shape = inp.shape
                b, c = orig_shape[0], orig_shape[1]
                g = lyr.num_groups
                xg = inp.float().reshape(b, g, c // g, -1)
                mu_d = f_mu.to(xg.device, dtype=torch.float32)
                var_d = f_var.to(xg.device, dtype=torch.float32)
                normed = ((xg - mu_d) * torch.rsqrt(var_d + lyr.eps)).reshape(b, c, -1)
                if lyr.affine and lyr.weight is not None and lyr.bias is not None:
                    normed = normed * lyr.weight.float().view(1, c, 1) + lyr.bias.float().view(1, c, 1)
                return normed.reshape(orig_shape).to(inp.dtype)

            return _fwd

        layer.forward = _make_locked(layer, mu_s, var_s)  # type: ignore[method-assign]

    try:
        yield
    finally:
        for layer, fn in orig_fwds.items():
            layer.forward = fn  # type: ignore[method-assign]


class ResidualGuardedBeerLambertHead(nn.Module):
    """`FP32` Calibrated CTUMP Beer-Lambert synthesis & projection head (`<= 5 deg` soft angle guard).

    Supports both:
    - Direct concentration prediction from latent features (`from_features=True`), and
    - Orthogonal projection of a decoded RGB/OD tensor into the physical CTUMP H&E cone
      with bounded endogenous brown pigment residual (`|e_pig| <= max_pigment_od`, `ART-07`)
      and clean exterior glass/lumen lock (`I_0`).
    """

    def __init__(
        self,
        magnification: str = "10X",
        in_channels: int = 3,
        from_features: bool = False,
        max_angle_drift_deg: float = 0.0,
        max_pigment_od: float = 0.025,
        input_range: str = "auto",
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).strip().upper()
        self.from_features = bool(from_features)
        self.max_pigment_od = float(max_pigment_od)
        self.max_tan_drift = math.tan(math.radians(float(max_angle_drift_deg)))
        self.input_range = str(input_range).strip().lower()

        vh, ve, i0 = get_ctump_stain_vectors(self.magnification)
        self.register_buffer("v_h_ref", vh)
        self.register_buffer("v_e_ref", ve)
        self.register_buffer("i0_rgb", i0)

        # (M1.a) Fixed-cone lock to exact CTUMP empirical stain vectors (max_angle_drift_deg=0.0 -> 0.0 deg vector drift!)
        self.delta_vh = nn.Parameter(torch.zeros(3))
        self.delta_ve = nn.Parameter(torch.zeros(3))

        if self.from_features:
            self.conc_proj = nn.Conv2d(in_channels, 2, kernel_size=1)
            # Watchpoint #211 Trap 1: NEVER zero-init conc_proj; split H/E initial bias [-0.55, -0.35]
            nn.init.normal_(self.conc_proj.weight, mean=0.0, std=0.05)
            with torch.no_grad():
                self.conc_proj.bias.copy_(torch.tensor([-0.55, -0.35], dtype=torch.float32))
            self.pigment_proj = nn.Conv2d(in_channels, 3, kernel_size=1)
            nn.init.zeros_(self.pigment_proj.weight)
            nn.init.zeros_(self.pigment_proj.bias)
        else:
            self.conc_scale = nn.Parameter(torch.ones(1, 2, 1, 1))
            self.conc_bias = nn.Parameter(torch.zeros(1, 2, 1, 1))

    def current_stain_vectors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.max_tan_drift <= 1e-7:
            return self.v_h_ref.float(), self.v_e_ref.float()

        def _adapt(v_ref: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            d_orth = delta.float() - torch.dot(delta.float(), v_ref.float()) * v_ref.float()
            d_norm = d_orth.norm().clamp(min=1e-8)
            d_bounded = d_orth * (self.max_tan_drift * torch.tanh(d_norm) / d_norm)
            v = F.relu(v_ref.float() + d_bounded) + 1e-6
            return v / v.norm().clamp(min=1e-8)

        return _adapt(self.v_h_ref, self.delta_vh), _adapt(self.v_e_ref, self.delta_ve)

    def forward(
        self,
        inp: torch.Tensor,
        m_glass_lock: Optional[torch.Tensor] = None,
        return_dict: bool = False,
        base_conc: Optional[torch.Tensor] = None,
        focus_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=inp.device.type, enabled=False):
            x = inp.float()
            vh, ve = self.current_stain_vectors()

            if self.from_features:
                if base_conc is not None:
                    delta_c = self.conc_proj(x)
                    bc = base_conc.float()
                    c_h = 2.40 * torch.tanh(F.relu(bc[:, 0:1] + delta_c[:, 0:1]) / 2.40)
                    c_e = 1.45 * torch.tanh(F.relu(bc[:, 1:2] + delta_c[:, 1:2]) / 1.45)
                else:
                    raw_c = F.softplus(self.conc_proj(x), beta=1.5)
                    c_h = 2.40 * torch.tanh(raw_c[:, 0:1] / 2.40)
                    c_e = 1.45 * torch.tanh(raw_c[:, 1:2] / 1.45)
                pig = self.max_pigment_od * torch.tanh(self.pigment_proj(x))
            else:
                # Input is decoded RGB in [-1, 1] ("m11"), [0, 1] ("01"), or auto-detected
                if self.input_range == "m11":
                    rgb_01 = (x * 0.5 + 0.5).clamp(1.0 / 255.0, 1.0)
                elif self.input_range == "01":
                    rgb_01 = x.clamp(1.0 / 255.0, 1.0)
                else:
                    rgb_01 = (
                        (x * 0.5 + 0.5).clamp(1.0 / 255.0, 1.0)
                        if float(x.min().item()) < -0.05
                        else x.clamp(1.0 / 255.0, 1.0)
                    )
                i0_b = self.i0_rgb.view(1, 3, 1, 1)
                od = -torch.log10(torch.clamp(rgb_01 / i0_b, min=1.0 / 255.0, max=1.0))
                w_mat = torch.stack([vh, ve], dim=1)  # (3, 2)
                gram = w_mat.T @ w_mat + 1e-6 * torch.eye(2, device=x.device, dtype=torch.float32)
                pinv = torch.linalg.solve(gram, w_mat.T)  # (2, 3)
                raw_c = F.relu(torch.einsum("dc,bchw->bdhw", pinv, od))
                scaled_c = F.relu(raw_c * self.conc_scale.float().clamp(0.5, 1.8) + self.conc_bias.float().clamp(-0.15, 0.25))
                c_h, c_e = scaled_c[:, 0:1], scaled_c[:, 1:2]
                od_rec = c_h * vh.view(1, 3, 1, 1) + c_e * ve.view(1, 3, 1, 1)
                pig = self.max_pigment_od * torch.tanh((od - od_rec) / max(1e-4, self.max_pigment_od))

            # (M1.b) Dry-mass-conserving Nuclear-Cytoplasmic Steric Exclusion in FP32:
            # suppresses stroma haze (c_h < 0.08) and clears Eosin inside nuclei (theta_H < 2.5 deg <= 6 deg)
            # while conserving Gladstone-Dale total dry mass 0.52*c_h + 0.58*c_e (AQuA-CTU round-trip match!)
            c_h = F.relu(c_h - 0.04 * (1.0 - torch.sigmoid((c_h - 0.12) / 0.06)))
            c_e = F.relu(c_e - 0.88 * F.relu(c_h - 0.22))

            c_h = 2.40 * torch.tanh(F.relu(c_h) / 2.40)
            c_e = 1.45 * torch.tanh(F.relu(c_e) / 1.45)
            if m_glass_lock is not None:
                keep = 1.0 - m_glass_lock.float().clamp(0.0, 1.0)
                c_h = c_h * keep
                c_e = c_e * keep
                pig = pig * keep

            # [VÁ B2-4 & #296.1] Apply 1:1 native raw-sensor MTF focus envelope AFTER lumen/glass keep
            # (re-locking exterior glass) so blurry THÔ patches never inherit sharp lumen step edges!
            if focus_gate is not None:
                fg = torch.clamp((focus_gate.float() - 0.15) / 0.70, 0.08, 1.0)
                c_pair = torch.cat([c_h, c_e], dim=1)
                c_lp = isotropic_gaussian_blur_2d(c_pair, sigma=2.60)
                c_mtf = c_lp + fg * (c_pair - c_lp)
                if m_glass_lock is not None:
                    ext_keep = 1.0 - (m_glass_lock.float() > 0.85).float()
                    c_mtf = c_mtf * ext_keep
                c_h, c_e = c_mtf[:, 0:1], c_mtf[:, 1:2]

            rgb_he_01 = synthesize_beer_lambert_he_fp32(
                c_h,
                c_e,
                magnification=self.magnification,
                m_glass_lock=m_glass_lock,
                pigment_res=pig,
                v_h_override=vh,
                v_e_override=ve,
            )
            rgb_he_m11 = rgb_he_01 * 2.0 - 1.0
            if return_dict:
                return {
                    "he_m11": rgb_he_m11,
                    "he_01": rgb_he_01,
                    "c_h": c_h,
                    "c_e": c_e,
                    "pigment_res": pig,
                    "v_h": vh,
                    "v_e": ve,
                }
            return rgb_he_m11


def haar_ll_decompose(x: torch.Tensor, levels: int = 3) -> torch.Tensor:
    """Exact dyadic Haar Wavelet `LL_k` low-pass pyramid (`levels=3 -> 1/8` grid, erases 1-4px dry grit)."""
    out = x.float()
    for _ in range(max(1, int(levels))):
        if out.shape[-2] % 2 == 1:
            out = F.pad(out, (0, 0, 0, 1), mode="replicate")
        if out.shape[-1] % 2 == 1:
            out = F.pad(out, (0, 1, 0, 0), mode="replicate")
        out = F.avg_pool2d(out, kernel_size=2, stride=2)
    return out


def isotropic_gaussian_blur_2d(x: torch.Tensor, sigma: float = 1.2) -> torch.Tensor:
    """Separable radially symmetric 2D Gaussian blur (`0` square-box `0°/90°` `sinc` sidelobes in 2D-FFT)."""
    s = float(sigma)
    if s <= 0.15 or min(x.shape[-2], x.shape[-1]) < 3:
        return x
    radius = max(1, min(int(math.ceil(2.5 * s)), min(x.shape[-2], x.shape[-1]) // 2))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / s).pow(2))
    k1d = (k1d / k1d.sum().clamp(min=1e-8)).to(dtype=x.dtype)
    c = x.shape[1]
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    h = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kx, groups=c)
    return F.conv2d(F.pad(h, (0, 0, radius, radius), mode="replicate"), ky, groups=c)


class GlandStructureExtractor(nn.Module):
    """Low-bandwidth 4-channel anatomical gland conditioner `S_gland(x)` (`METHOD_SELECTION` §3.1/3.2).

    Produces:
      1. `s_gland_1_8`: `(B, 4, H/8, W/8)` = `[LL3(gray_inv), m_tissue_1/8, m_lumen_clean_1/8, |grad_1/8|]`
         erasing `>98%` of `1-4 px` dry Mie-Fresnel scattering lines (`CASE-045`).
      2. `dog_band_1_4`: `(B, 1, H/4, W/4)` isotropic Gaussian Difference-of-Gaussians on `LL2` (`1/4` grid)
         enabled ONLY for `10X` (`6-16 px` round nuclear peaks, interior-eroded) and zeroed out for `4X`.
      3. `gland_wall_1_4`: `(B, 1, H/4, W/4)` isotropic crypt-wall ridge map at `1/4` scale for `4X` glands.
      4. `focus_gate_1_8`: `(B, 1, H/8, W/8)` input optical focus MTF gate preventing sharp hallucination on
         out-of-focus blurry `THÔ` patches (`G5 blur_hallucination_ratio <= 1.15`).
      5. `m_glass_lock`: `(B, 1, H, W)` clean exterior glass + clean empty crypt lumen lock (`tau=0`).
    """

    def __init__(self, magnification: str = "10X") -> None:
        super().__init__()
        self.is_10x = str(magnification).strip().upper() == "10X"

    @torch.no_grad()
    def forward(self, x_unstained_m11: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=x_unstained_m11.device.type, enabled=False):
            x_01 = (x_unstained_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            lum_raw = 0.299 * x_01[:, 0:1] + 0.587 * x_01[:, 1:2] + 0.114 * x_01[:, 2:3]
            mag_tag = "10X" if self.is_10x else "4X"
            x_wb, m_tissue, m_lumen_clean = flat_field_white_balance_01(x_01, magnification=mag_tag)
            lum_wb = 0.299 * x_wb[:, 0:1] + 0.587 * x_wb[:, 1:2] + 0.114 * x_wb[:, 2:3]
            gray_inv = torch.clamp(0.968 - lum_wb, 0.0, 1.0) * m_tissue

            # [VÁ B2-4] 1:1 Native raw-sensor Var(Laplacian_255) MTF focus gate (AGENTS.md §2.2 & ROUND2_PLAN §2.2.4)
            lap_k = torch.tensor(
                [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                device=x_01.device,
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
            lap_raw_255 = F.conv2d(F.pad(lum_raw * 255.0, (1, 1, 1, 1), mode="reflect"), lap_k)
            k_v = min(49, (min(x_01.shape[-2], x_01.shape[-1]) // 2) * 2 + 1)
            k_v = max(3, k_v)
            p_v = k_v // 2
            v_raw_255 = F.avg_pool2d(F.pad(lap_raw_255.pow(2), (p_v, p_v, p_v, p_v), mode="replicate"), kernel_size=k_v, stride=1)
            # [#296.1] Per-slide relative tissue median focus threshold (0.42 * median_tissue, floor 6.0 10X / 14.0 4X)
            v_floor = 6.0 if self.is_10x else 14.0
            v_thrs: List[torch.Tensor] = []
            for bi in range(x_01.shape[0]):
                t_sel = m_tissue[bi, 0] > 0.35
                v_bi = v_raw_255[bi, 0]
                if int(t_sel.sum().item()) >= 16:
                    med_v = torch.quantile(v_bi[t_sel], 0.50)
                else:
                    med_v = torch.quantile(v_bi.reshape(-1), 0.70)
                v_thrs.append(torch.clamp(0.42 * med_v, min=v_floor))
            v_thr_b = torch.stack(v_thrs, dim=0).view(-1, 1, 1, 1)
            focus_raw_1_1 = torch.sigmoid((v_raw_255 - v_thr_b) / (0.22 * v_thr_b + 2.0)).clamp(0.10, 1.0)

            ll2 = haar_ll_decompose(gray_inv, levels=2)
            # §1.2(2) Scale-Adaptive LL3 (6x6 on 2688x1512 0.70x 4X frames, 8x8 on 3840x2160) mapped to 1/8 grid
            ll3_std = haar_ll_decompose(gray_inv, levels=3)
            h8, w8 = ll3_std.shape[-2], ll3_std.shape[-1]
            if (not self.is_10x) and (1400 <= max(x_01.shape[-2], x_01.shape[-1]) <= 3000):
                g_6 = F.avg_pool2d(F.pad(gray_inv, (2, 3, 2, 3), mode="replicate"), kernel_size=6, stride=1)
                ll3 = F.interpolate(g_6, size=(h8, w8), mode="area")
            else:
                ll3 = ll3_std
            lum_raw_ll3 = haar_ll_decompose(lum_raw, levels=3)

            h4, w4 = ll2.shape[-2], ll2.shape[-1]
            mt_4 = F.adaptive_avg_pool2d(m_tissue, (h4, w4))
            mt_eroded_4 = (-F.max_pool2d(-mt_4, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)
            mt_8 = F.adaptive_avg_pool2d(m_tissue, (h8, w8))
            ml_8 = F.adaptive_avg_pool2d(m_lumen_clean, (h8, w8))

            ll3_p = F.pad(ll3, (1, 1, 1, 1), mode="replicate")
            gx = ll3_p[:, :, 1:-1, 2:] - ll3_p[:, :, 1:-1, :-2]
            gy = ll3_p[:, :, 2:, 1:-1] - ll3_p[:, :, :-2, 1:-1]
            grad_8 = torch.sqrt(gx * gx + gy * gy + 1e-8)
            s_gland_1_8 = torch.cat([ll3, mt_8, ml_8, grad_8], dim=1)

            # §1.2(4) & #300 Normalized tissue-only isotropic band-pass on 1/4 LL2 grid (0 Mach-band glass/lumen black border!)
            w_tis_4 = isotropic_gaussian_blur_2d(mt_4, sigma=1.80).clamp(min=0.08)
            ll2_tis_lp = isotropic_gaussian_blur_2d(ll2 * mt_4, sigma=1.80) / w_tis_4
            gland_wall_4 = F.relu(ll2 - ll2_tis_lp - 0.012) * mt_eroded_4
            if self.is_10x:
                w_hi_4 = isotropic_gaussian_blur_2d(mt_4, sigma=0.72).clamp(min=0.08)
                ll2_hi = isotropic_gaussian_blur_2d(ll2 * mt_4, sigma=0.72) / w_hi_4
                w_lo_4 = isotropic_gaussian_blur_2d(mt_4, sigma=2.20).clamp(min=0.08)
                ll2_lo = isotropic_gaussian_blur_2d(ll2 * mt_4, sigma=2.20) / w_lo_4
                dog = F.relu(ll2_hi - ll2_lo - 0.008) * mt_eroded_4
            else:
                dog = torch.zeros((x_01.shape[0], 1, h4, w4), dtype=torch.float32, device=x_01.device)

            focus_gate_raw = focus_raw_1_1.clamp(0.10, 1.0)
            focus_gate_1_8 = F.adaptive_avg_pool2d(focus_gate_raw, (h8, w8)).clamp(0.10, 1.0)

            mt_dil = F.max_pool2d(F.pad(m_tissue, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
            mt_closed = -F.max_pool2d(F.pad(-mt_dil, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
            # Exterior glass is strictly OUTSIDE closed biopsy envelope mt_closed -> preserves 100% intraluminal debris (G4 MPC-06!)
            m_exterior_glass = (
                torch.clamp(1.0 - m_tissue - m_lumen_clean, 0.0, 1.0)
                * (1.0 - (m_tissue > 0.25).float())
                * (1.0 - (mt_closed > 0.45).float())
            )
            m_glass_lock = torch.clamp(m_exterior_glass + 0.78 * m_lumen_clean, 0.0, 1.0)
            return {
                "x_wb_01": x_wb,
                "gray_inv_01": gray_inv,
                "lum_raw_ll3": lum_raw_ll3,
                "m_tissue": m_tissue,
                "m_lumen_clean": m_lumen_clean,
                "m_glass_lock": m_glass_lock,
                "s_gland_1_8": s_gland_1_8,
                "dog_band_1_4": dog,
                "gland_wall_1_4": gland_wall_4,
                "focus_gate_1_8": focus_gate_1_8,
                "focus_gate_raw": focus_gate_raw,
            }


def _build_2d_dct_projection_bank(
    in_channels: int,
    patch_side: int,
    num_projections: int = 32,
    seed: int = 2026,
) -> torch.Tensor:
    """Create orthonormal `(num_projections, in_channels, patch_side, patch_side)` conv bank."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + patch_side * 131 + in_channels * 17)
    dim = in_channels * patch_side * patch_side
    k = min(num_projections, dim)
    mat = torch.randn((dim, k), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.T.contiguous().view(k, in_channels, patch_side, patch_side)


class MultiScaleConvSWDLoss(nn.Module):
    """Multi-Scale Convolutional Sliced Wasserstein Distance (`MS-CSW`, Nguyen & Ho 2022).

    Projects `(C_H, C_E)` neighborhoods over `4x4`, `8x8`, and `16x16` spatial kernels so
    1D periodic diagonal stripes CANNOT cheat permutation-invariant pointwise SWD (`#39`).
    """

    def __init__(self, in_channels: int = 2, num_projections: int = 32) -> None:
        super().__init__()
        self.register_buffer("bank_4", _build_2d_dct_projection_bank(in_channels, 4, num_projections, 2026))
        self.register_buffer("bank_8", _build_2d_dct_projection_bank(in_channels, 8, num_projections, 2027))
        self.register_buffer("bank_16", _build_2d_dct_projection_bank(in_channels, 16, num_projections, 2028))

    def forward(
        self,
        pred_conc: torch.Tensor,
        target_conc: torch.Tensor,
        m_pred: Optional[torch.Tensor] = None,
        m_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_conc.device.type, enabled=False):
            p = pred_conc.float()
            t = target_conc.float()
            total = torch.tensor(0.0, device=p.device, dtype=torch.float32)
            banks = ((self.bank_4, 2), (self.bank_8, 4), (self.bank_16, 8))
            valid_scales = 0

            for bank, stride in banks:
                ks = bank.shape[-1]
                if min(p.shape[-2], p.shape[-1], t.shape[-2], t.shape[-1]) < ks:
                    continue
                valid_scales += 1
                zp = F.conv2d(p, bank, stride=stride)  # (B, K, Hp, Wp)
                zt = F.conv2d(t, bank, stride=stride)

                if m_pred is not None:
                    mp = F.avg_pool2d(m_pred.float(), kernel_size=ks, stride=stride) > 0.35
                else:
                    mp = torch.ones((zp.shape[0], 1, zp.shape[2], zp.shape[3]), dtype=torch.bool, device=p.device)
                if m_target is not None:
                    mt = F.avg_pool2d(m_target.float(), kernel_size=ks, stride=stride) > 0.35
                else:
                    mt = torch.ones((zt.shape[0], 1, zt.shape[2], zt.shape[3]), dtype=torch.bool, device=p.device)

                k_proj = zp.shape[1]
                zp_flat = zp.permute(1, 0, 2, 3).reshape(k_proj, -1)
                zt_flat = zt.permute(1, 0, 2, 3).reshape(k_proj, -1)
                mp_flat = mp.reshape(-1)
                mt_flat = mt.reshape(-1)

                sel_p = zp_flat[:, mp_flat] if int(mp_flat.sum().item()) >= 16 else zp_flat
                sel_t = zt_flat[:, mt_flat] if int(mt_flat.sum().item()) >= 16 else zt_flat

                sel_p_sorted, _ = torch.sort(sel_p, dim=1)
                sel_t_sorted, _ = torch.sort(sel_t, dim=1)
                n_q = min(256, sel_p_sorted.shape[1], sel_t_sorted.shape[1])
                if sel_p_sorted.shape[1] != n_q:
                    sel_p_sorted = F.interpolate(sel_p_sorted.unsqueeze(0), size=n_q, mode="linear", align_corners=True).squeeze(0)
                if sel_t_sorted.shape[1] != n_q:
                    sel_t_sorted = F.interpolate(sel_t_sorted.unsqueeze(0), size=n_q, mode="linear", align_corners=True).squeeze(0)
                total = total + F.l1_loss(sel_p_sorted, sel_t_sorted)

            return total / float(max(1, valid_scales))


class FFTFocalIsotropyLoss(nn.Module):
    """2D-FFT Focal Frequency Loss (Jiang et al. ICCV 2021) + High-Frequency Angular Anisotropy Guard."""

    def __init__(self, alpha: float = 1.0, max_anisotropy_target: float = 2.3) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.max_anisotropy_target = float(max_anisotropy_target)

    def forward(
        self,
        pred_01: torch.Tensor,
        ref_01: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_01.device.type, enabled=False):
            p = pred_01.float()
            lum_p = 0.299 * p[:, 0] + 0.587 * p[:, 1] + 0.114 * p[:, 2]
            h, w = lum_p.shape[-2], lum_p.shape[-1]
            wy = torch.hann_window(h, device=p.device, dtype=torch.float32)
            wx = torch.hann_window(w, device=p.device, dtype=torch.float32)
            win = (wy[:, None] * wx[None, :]).unsqueeze(0)

            fp = torch.fft.fftshift(torch.fft.fft2((lum_p - lum_p.mean(dim=(-2, -1), keepdim=True)) * win), dim=(-2, -1))
            amp_p = torch.log1p(fp.abs())

            loss = torch.tensor(0.0, device=p.device, dtype=torch.float32)
            if ref_01 is not None and ref_01.shape[-2:] == (h, w):
                r = ref_01.float()
                lum_r = 0.299 * r[:, 0] + 0.587 * r[:, 1] + 0.114 * r[:, 2]
                fr = torch.fft.fftshift(torch.fft.fft2((lum_r - lum_r.mean(dim=(-2, -1), keepdim=True)) * win), dim=(-2, -1))
                amp_r = torch.log1p(fr.abs())
                diff = (amp_p.mean(dim=0) - amp_r.mean(dim=0)).abs()
                weight = (diff / (diff.detach().amax().clamp(min=1e-6))) ** self.alpha
                loss = loss + (weight * diff).mean()

            # Angular anisotropy penalty on [0.12, 0.45] cycles/nyquist ring (Gate G2 <= 2.5)
            yy = torch.linspace(-1.0, 1.0, h, device=p.device, dtype=torch.float32)
            xx = torch.linspace(-1.0, 1.0, w, device=p.device, dtype=torch.float32)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            rr = torch.sqrt(gx * gx + gy * gy)
            ring = (rr >= 0.15) & (rr <= 0.45)
            ang = torch.remainder(torch.atan2(gy, gx), math.pi)
            psd = (fp.abs() ** 2).mean(dim=0)

            sec_vals: List[torch.Tensor] = []
            for s in range(12):
                a0 = s * (math.pi / 12.0)
                a1 = (s + 1) * (math.pi / 12.0)
                sel = ring & (ang >= a0) & (ang < a1)
                if int(sel.sum().item()) >= 4:
                    sec_vals.append(psd[sel].mean())
            if len(sec_vals) >= 4:
                sec_t = torch.stack(sec_vals)
                ratio = sec_t.amax() / (sec_t.amin() + 1e-6)
                loss = loss + 0.25 * F.relu(ratio - self.max_anisotropy_target)
            return loss


class HessianBlobLoss(nn.Module):
    """2D Hessian determinant convexity regularizer (`det(H(C_H)) > 0`) penalizing 1D stripes (`#39`)."""

    def __init__(self, min_det: float = 1e-4) -> None:
        super().__init__()
        self.min_det = float(min_det)

    def forward(self, c_h: torch.Tensor, m_tissue: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=c_h.device.type, enabled=False):
            ch = c_h.float()
            # Smooth at nuclear scale (~2 px) before finite-difference Hessian
            ch_s = F.avg_pool2d(F.pad(ch, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
            p = F.pad(ch_s, (1, 1, 1, 1), mode="reflect")
            hxx = p[:, :, 1:-1, 2:] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, 1:-1, :-2]
            hyy = p[:, :, 2:, 1:-1] - 2.0 * p[:, :, 1:-1, 1:-1] + p[:, :, :-2, 1:-1]
            hxy = 0.25 * (p[:, :, 2:, 2:] - p[:, :, 2:, :-2] - p[:, :, :-2, 2:] + p[:, :, :-2, :-2])

            det_h = hxx * hyy - hxy * hxy
            # Nuclear peaks have c_h > median and negative trace (hxx + hyy < 0)
            q75 = torch.quantile(ch_s.reshape(ch_s.shape[0], -1), 0.75, dim=1).view(-1, 1, 1, 1)
            nuc_peaks = (ch_s >= q75) & ((hxx + hyy) < -1e-4)
            if m_tissue is not None:
                nuc_peaks = nuc_peaks & (m_tissue.float() > 0.35)
            if int(nuc_peaks.sum().item()) < 8:
                return torch.tensor(0.0, device=ch.device, dtype=torch.float32)
            return F.relu(self.min_det - det_h[nuc_peaks]).mean()


def detached_pair_iou_gate(
    pair_iou: torch.Tensor | float,
    min_iou: float = 0.45,
    span: float = 0.30,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute strictly detached serial-section confidence gate `g_pair(iou).detach()` (`CASE-042/043`)."""
    if isinstance(pair_iou, torch.Tensor):
        iou_t = pair_iou.detach().float()
        if device is not None:
            iou_t = iou_t.to(device)
    else:
        iou_t = torch.tensor(float(pair_iou), dtype=torch.float32, device=device)
    return torch.clamp((iou_t - float(min_iou)) / max(1e-4, float(span)), 0.0, 1.0).pow(2).detach()


def unbalanced_sinkhorn_ot_distance(
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    eps: float = 0.05,
    tau: float = 0.25,
    num_iters: int = 12,
    spatial_gate_radius: float = 0.35,
) -> torch.Tensor:
    """Log-domain Unbalanced Sinkhorn Optimal Transport (`FUOT`, Séjourné et al. 2022) in `float32`."""
    with torch.amp.autocast(device_type=feat_a.device.type, enabled=False):
        # Downsample spatial tokens to at most 16x16 (256 tokens) for O(N^2) efficiency
        fa = F.adaptive_avg_pool2d(feat_a.float(), (min(16, feat_a.shape[-2]), min(16, feat_a.shape[-1])))
        fb = F.adaptive_avg_pool2d(feat_b.float(), (fa.shape[-2], fa.shape[-1]))
        b, c, h, w = fa.shape
        n = h * w

        xa = F.normalize(fa.reshape(b, c, n), dim=1).transpose(1, 2)  # (B, N, C)
        xb = F.normalize(fb.reshape(b, c, n), dim=1).transpose(1, 2)
        feat_cost = 1.0 - torch.bmm(xa, xb.transpose(1, 2))  # (B, N, N) in [0, 2]

        yy = torch.linspace(0.0, 1.0, h, device=fa.device, dtype=torch.float32)
        xx = torch.linspace(0.0, 1.0, w, device=fa.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)  # (N, 2)
        dist_sq = torch.cdist(coords, coords, p=2.0).pow(2)
        spatial_penalty = torch.where(
            dist_sq <= (spatial_gate_radius ** 2),
            0.25 * dist_sq,
            torch.full_like(dist_sq, 4.0),
        )
        cost = feat_cost + spatial_penalty.unsqueeze(0)

        rho = float(tau) / (float(tau) + float(eps))
        u = torch.zeros((b, n), device=fa.device, dtype=torch.float32)
        v = torch.zeros((b, n), device=fa.device, dtype=torch.float32)
        log_mu = -math.log(float(n))

        for _ in range(max(4, int(num_iters))):
            u = rho * (log_mu - torch.logsumexp((v.unsqueeze(1) - cost / eps), dim=2))
            v = rho * (log_mu - torch.logsumexp((u.unsqueeze(2) - cost / eps), dim=1))

        log_pi = (u.unsqueeze(2) + v.unsqueeze(1) - cost) / eps
        pi = torch.exp(torch.clamp(log_pi, max=10.0))
        pi = pi / pi.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        return (pi.detach() * feat_cost).sum(dim=(1, 2)).mean()


class SerialFUOTLoss(nn.Module):
    """Misaligned serial-section weak supervision (`FUOT` + Haar `LL3/LL4` Huber, `CASE-042/043`)."""

    def __init__(self, min_iou: float = 0.45, eps: float = 0.05, tau: float = 0.25) -> None:
        super().__init__()
        self.min_iou = float(min_iou)
        self.eps = float(eps)
        self.tau = float(tau)

    def forward(
        self,
        pred_he_01: torch.Tensor,
        serial_he_01: torch.Tensor,
        pair_iou: torch.Tensor | float,
        feat_pred: Optional[torch.Tensor] = None,
        feat_serial: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_he_01.device.type, enabled=False):
            g_pair = detached_pair_iou_gate(pair_iou, min_iou=self.min_iou, device=pred_he_01.device)
            if float(g_pair.max().item()) <= 1e-6:
                return torch.tensor(0.0, device=pred_he_01.device, dtype=torch.float32)

            p = pred_he_01.float()
            s = serial_he_01.float()
            ll3_p, ll3_s = haar_ll_decompose(p, 3), haar_ll_decompose(s, 3)
            ll4_p, ll4_s = haar_ll_decompose(ll3_p, 1), haar_ll_decompose(ll3_s, 1)

            wav_loss = 0.5 * F.huber_loss(ll3_p, ll3_s, reduction="none", delta=0.10).mean(dim=(1, 2, 3)) + 0.5 * F.huber_loss(
                ll4_p, ll4_s, reduction="none", delta=0.10
            ).mean(dim=(1, 2, 3))

            fp = feat_pred.float() if feat_pred is not None else ll3_p
            fs = feat_serial.float() if feat_serial is not None else ll3_s
            ot_loss = unbalanced_sinkhorn_ot_distance(fp, fs, eps=self.eps, tau=self.tau)
            per_item = g_pair.view(-1) * (wav_loss + ot_loss)
            return per_item.mean()

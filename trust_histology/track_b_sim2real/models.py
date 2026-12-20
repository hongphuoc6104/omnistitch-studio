"""Closed-Loop Panoptic Cellular/Glandular & Uncertainty-Quantifying Virtual Stainer (`BioSim2Real-PanopticNet`).

Architectural highlights grounded in our 2024-2026 literature & optical audit:
1. Stride-4 `ConvNeXt-V2` Encoder with Global Response Normalization (GRN) + glass-invariant
   `PixelLayerNorm2d` + `[1,2,1]` anti-aliased downsampling (preserving `7-16 px` `10X` nuclei
   without `16x16` ViT patch-token collapse).
2. Stride-8/16 Global Self-Attention Context Bridge + optional `COMB`-inspired neighbor context
   fusion, capturing multi-crypt microenvironment context (`512-1024 px` FOV).
3. Four decoupled decoders eliminating geometry-vs-classification gradient conflict:
   - `decoder_inst` (`HoVer-NeXt`): 5 channels `[np_logit, hv_x, hv_y, seed_logit, boundary_logit]`.
   - `decoder_ct` (Evidential Dirichlet 6-Class Head): outputs evidence `e`, concentration
     `alpha = softplus(e) + 1`, class probabilities `p = alpha / S`, and epistemic vacuity
     `u_cell = K / S` (`K=6`: Epithelial, Lymphocyte, Plasma, Connective, Neutrophil, Eosinophil).
   - `decoder_gland` (`SAGE`-inspired Shape-Adapting Gated Expert Gland Head): 3 channels
     `[gland_interior_logit, gland_lumen_logit, gland_wall_logit]`.
   - `decoder_stain` (Heteroscedastic Beer-Lambert OD H&E Decoder): predicts
     `(mu_CH, mu_CE, log_var_CH, log_var_CE)` rendered via calibrated CTUMP Macenko vectors +
     stray-light OD ceiling into virtual H&E RGB and per-pixel aleatoric stain uncertainty.
4. `CompactHEPanopticTeacher`: H&E-domain task-driven teacher evaluating rendered virtual H&E
   so nuclear and glandular morphometric gradients backpropagate directly into `decoder_stain`.
5. `warp_feature_homography_3x3`: Strict `3x3` homogeneous projective warping (`AGENTS.md`
   Invariant #1 — never truncated `2x3` affine) for CTUMP physical overlap equivariance.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .optics_sim2real import (
    CTUMP_WHITE_BALANCED_I0,
    PixelLayerNorm2d,
    beer_lambert_render_torch,
    compute_local_clean_glass_mask,
    compute_mie_orthogonal_heme_excess,
    harmonize_unstained_input_torch,
)


LIZARD_CLASS_NAMES: Tuple[str, ...] = (
    "epithelial",
    "lymphocyte",
    "plasma",
    "connective",
    "neutrophil",
    "eosinophil",
)
MAJOR_4_CLASS_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
RARE_GRANULOCYTE_INDICES: Tuple[int, ...] = (4, 5)


class BlurDownsample2d(nn.Module):
    """Anti-aliased `[1,2,1]` low-pass filter prior to stride-2 downsampling."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = torch.outer(k, k)
        k2d = k2d / k2d.sum()
        self.register_buffer("kernel", k2d.view(1, 1, 3, 3))
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2, bias=False)
        self.norm = PixelLayerNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        w = self.kernel.expand(c, 1, 3, 3)
        x_blur = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), w, groups=c)
        return self.norm(self.conv(x_blur))


class GRN(nn.Module):
    """Global Response Normalization from ConvNeXt-V2 (enhances inter-channel feature competition)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            xf = x.float()
            gx = torch.linalg.vector_norm(xf, ord=2, dim=(2, 3), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
            out = self.gamma.float() * (xf * nx) + self.beta.float() + xf
        return out.to(dtype=x.dtype)


class ConvNeXtV2Block(nn.Module):
    """ConvNeXt-V2 residual block (`7x7` depthwise + `PixelLayerNorm2d` + GRN + optional dropout)."""

    def __init__(self, dim: int, expansion: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = dim * expansion
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, padding_mode="reflect")
        self.norm = PixelLayerNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GRN(hidden)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.drop(h)
        h = self.pwconv2(h)
        return residual + h


class GlobalContextAttentionBlock(nn.Module):
    """Multi-head self-attention at stride-8/16 resolution + optional neighbor context memory (COMB)."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.mem_gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(
        self,
        x: torch.Tensor,
        neighbor_memory: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        q = self.norm1(tokens)
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        tokens = tokens + attn_out
        if neighbor_memory is not None:
            # Fuse spatially pooled neighbor context (B, 1, C) to suppress tile boundary discontinuities.
            mem = neighbor_memory.expand(-1, tokens.shape[1], -1)
            gate = self.mem_gate(torch.cat([tokens, mem], dim=-1))
            tokens = tokens + gate * (mem - tokens)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).view(b, c, h, w)


class UpFusionBlock(nn.Module):
    """Bilinear 2x upsample + reflection-padded conv fusion (zero transposed-conv checkerboards)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, bias=False),
            PixelLayerNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, bias=False),
            PixelLayerNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(torch.cat([up, skip], dim=1))


class SAGEGlandExpertHead(nn.Module):
    """Shape-Adapting Gated Experts (SAGE) gland & lumen decoder handling multi-scale crypt shapes."""

    def __init__(self, in_ch: int, out_ch: int = 3) -> None:
        super().__init__()
        # Three multi-receptive-field experts: fine wall (d=1), medium crypt (d=2), macro lumen (d=4).
        self.expert1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, dilation=1, padding_mode="reflect", bias=False),
            PixelLayerNorm2d(in_ch),
            nn.GELU(),
        )
        self.expert2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=2, dilation=2, padding_mode="reflect", bias=False),
            PixelLayerNorm2d(in_ch),
            nn.GELU(),
        )
        self.expert3 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=4, dilation=4, padding_mode="reflect", bias=False),
            PixelLayerNorm2d(in_ch),
            nn.GELU(),
        )
        self.router = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_ch // 2, 3, kernel_size=1),
        )
        self.head = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = F.softmax(self.router(x), dim=1)
        e1 = self.expert1(x)
        e2 = self.expert2(x)
        e3 = self.expert3(x)
        fused = gates[:, 0:1] * e1 + gates[:, 1:2] * e2 + gates[:, 2:3] * e3
        return self.head(fused)


class BioSim2RealPanopticNet(nn.Module):
    """Closed-Loop Dual-Task Panoptic & Uncertainty-Quantifying Virtual Stainer (Track B Core).

    Inputs:
        x_tho_01: Unstained brightfield tensor `(B, 3, H, W)` in `[0, 1]`.
        neighbor_memory: Optional COMB neighbor summary token `(B, 1, C_deep)`.
    Outputs dict containing:
        - `inst_np_logit` (B,1,H,W), `inst_hv` (B,2,H,W), `inst_seed_logit` (B,1,H,W), `inst_bnd_logit` (B,1,H,W)
        - `ct_evidence` (B,K,H,W), `ct_alpha` (B,K,H,W), `ct_prob` (B,K,H,W), `ct_vacuity` (B,1,H,W)
        - `gland_logits` (B,3,H,W) = `[interior, lumen, wall]`
        - `stain_mu_ch`, `stain_mu_ce`, `stain_logvar_ch`, `stain_logvar_ce` (B,1,H,W each)
        - `virt_he_01` (B,3,H,W), `virt_od` (B,3,H,W), `stain_aleatoric_std` (B,1,H,W)
        - `context_token` (B,1,C_deep) for COMB sliding-window memory bank
    """

    def __init__(
        self,
        base_ch: int = 32,
        num_cell_classes: int = 6,
        magnification: str = "10X",
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.base_ch = int(base_ch)
        self.num_cell_classes = int(num_cell_classes)
        self.magnification = magnification.upper().strip()

        c1 = base_ch          # Stride 1 (preserves native 1:1 sensor edges, NO raw 1:1 skip to stain!)
        c2 = base_ch * 2      # Stride 2
        c4 = base_ch * 4      # Stride 4 (ConvNeXt-V2 primary nuclear grid: 7-16 px nuclei -> 2-4 cells!)
        c8 = base_ch * 6      # Stride 8 (Global self-attention context bridge)

        # Frequency-de-grit reflection stem (no raw RGB shortcut into OD decoder).
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(2),
            nn.Conv2d(3, c1, kernel_size=5, bias=False),
            PixelLayerNorm2d(c1),
            nn.GELU(),
            ConvNeXtV2Block(c1, expansion=2, dropout=0.0),
        )
        self.down2 = BlurDownsample2d(c1, c2)
        self.stage2 = nn.Sequential(
            ConvNeXtV2Block(c2, expansion=2, dropout=dropout),
            ConvNeXtV2Block(c2, expansion=2, dropout=dropout),
        )
        self.down4 = BlurDownsample2d(c2, c4)
        self.stage4 = nn.Sequential(
            ConvNeXtV2Block(c4, expansion=3, dropout=dropout),
            ConvNeXtV2Block(c4, expansion=3, dropout=dropout),
        )
        self.down8 = BlurDownsample2d(c4, c8)
        self.stage8_conv = ConvNeXtV2Block(c8, expansion=3, dropout=dropout)
        self.global_attn = GlobalContextAttentionBlock(c8, num_heads=4, dropout=dropout)

        # Decoupled Decoder 1: HoVer-NeXt Nuclear Instance Geometry (NP, HV, Seed, Boundary).
        self.inst_up4 = UpFusionBlock(c8, c4, c4, dropout=dropout)
        self.inst_up2 = UpFusionBlock(c4, c2, c2, dropout=dropout)
        self.inst_up1 = UpFusionBlock(c2, c1, c1, dropout=0.0)
        self.inst_head = nn.Conv2d(c1, 5, kernel_size=1)

        # Decoupled Decoder 2: Evidential Dirichlet 6-Class Cell Phenotyping.
        self.ct_up4 = UpFusionBlock(c8, c4, c4, dropout=dropout)
        self.ct_up2 = UpFusionBlock(c4, c2, c2, dropout=dropout)
        self.ct_up1 = UpFusionBlock(c2, c1, c1, dropout=0.0)
        self.ct_head = nn.Conv2d(c1, self.num_cell_classes, kernel_size=1)

        # Decoupled Decoder 3: SAGE Gland & Lumen Topology.
        self.gland_up4 = UpFusionBlock(c8, c4, c4, dropout=dropout)
        self.gland_up2 = UpFusionBlock(c4, c2, c2, dropout=dropout)
        self.gland_up1 = UpFusionBlock(c2, c1, c1, dropout=0.0)
        self.gland_head = SAGEGlandExpertHead(c1, out_ch=3)

        # Decoupled Decoder 4: Heteroscedastic Beer-Lambert OD Virtual H&E Decoder.
        # Notice: Deliberately omits raw 1:1 input skip (prevents dry scatter grit leakage, CASE-045)
        # and fuses only deep semantic + stride-2 filtered features + panoptic cues.
        self.stain_up4 = UpFusionBlock(c8, c4, c4, dropout=dropout)
        self.stain_up2 = UpFusionBlock(c4, c2, c2, dropout=dropout)
        self.stain_refine = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(c2 + 5 + 3, c1, kernel_size=3, bias=False),
            PixelLayerNorm2d(c1),
            nn.GELU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(c1, c1, kernel_size=3, bias=False),
            PixelLayerNorm2d(c1),
            nn.GELU(),
        )
        # Predicts [mu_ch, mu_ce, logvar_ch, logvar_ce].
        self.stain_od_head = nn.Conv2d(c1, 4, kernel_size=1)

    def encode(
        self,
        x_tho_01: torch.Tensor,
        neighbor_memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.stem(x_tho_01)
        f2 = self.stage2(self.down2(f1))
        f4 = self.stage4(self.down4(f2))
        f8 = self.stage8_conv(self.down8(f4))
        # Downsample attention spatial tokens only when H/8*W/8 is huge (>1024 tokens) for O(N) safety.
        h8, w8 = f8.shape[-2:]
        if h8 * w8 > 1024:
            f8_low = F.adaptive_avg_pool2d(f8, (min(h8, 32), min(w8, 32)))
            f8_ctx = self.global_attn(f8_low, neighbor_memory=neighbor_memory)
            f8 = f8 + F.interpolate(f8_ctx, size=(h8, w8), mode="bilinear", align_corners=False)
        else:
            f8 = self.global_attn(f8, neighbor_memory=neighbor_memory)
        ctx_token = f8.mean(dim=(2, 3)).unsqueeze(1)  # (B, 1, C8)
        return f1, f2, f4, f8, ctx_token

    def forward(
        self,
        x_tho_01: torch.Tensor,
        neighbor_memory: Optional[torch.Tensor] = None,
        i0_ref: Optional[torch.Tensor] = None,
        apply_glass_gate: bool = True,
        harmonize_input: bool = True,
        return_feats: bool = False,
    ) -> Dict[str, torch.Tensor]:
        x = x_tho_01.float().clamp(0.0, 1.0)
        h_in, w_in = x.shape[-2:]
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"

        # Wave-4 Sim2Real input canonicalizer strictly in FP32 (0 new parameters -> 100% strict=True ckpt compat):
        # maps achromatic PRDegradNetV2 `x_sim` and warm Mie-scattered real dry `x_tho` onto the
        # same luminance manifold while preserving Mie-orthogonal hemoglobin Q-band cues (`HC-04`).
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if harmonize_input:
                x_enc, m_glass_in, d_heme_perp = harmonize_unstained_input_torch(
                    x, magnification=self.magnification
                )
                t_gate = (((1.0 - m_glass_in) - 0.25) / 0.45).clamp(0.0, 1.0)
                g_tis_in = t_gate * t_gate * (3.0 - 2.0 * t_gate)
            else:
                x_enc = x
                m_glass_in, g_tis_in = compute_local_clean_glass_mask(x)
                d_heme_perp = compute_mie_orthogonal_heme_excess(x, magnification=self.magnification)

        f1, f2, f4, f8, ctx_token = self.encode(x_enc, neighbor_memory=neighbor_memory)

        # 1. HoVer-NeXt Instance Branch
        d_inst = self.inst_up1(self.inst_up2(self.inst_up4(f8, f4), f2), f1)
        inst_raw = self.inst_head(d_inst)
        inst_np_logit = inst_raw[:, 0:1]
        inst_hv = torch.tanh(inst_raw[:, 1:3])
        inst_seed_logit = inst_raw[:, 3:4]
        inst_bnd_logit = inst_raw[:, 4:5]

        # 2. Evidential Dirichlet 6-Class Branch (strictly FP32 for numerical stability)
        d_ct = self.ct_up1(self.ct_up2(self.ct_up4(f8, f4), f2), f1)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            ct_raw = self.ct_head(d_ct.float()).float()
            ct_evidence = F.softplus(ct_raw)
            ct_alpha = ct_evidence + 1.0
            ct_strength = ct_alpha.sum(dim=1, keepdim=True)
            ct_prob = ct_alpha / ct_strength
            ct_vacuity = float(self.num_cell_classes) / ct_strength  # in (0, 1], high = uncertain!

        # 3. SAGE Gland & Lumen Branch
        d_gland = self.gland_up1(self.gland_up2(self.gland_up4(f8, f4), f2), f1)
        gland_logits = self.gland_head(d_gland)

        # 4. Heteroscedastic Beer-Lambert OD Virtual H&E Branch
        d_st = self.stain_up2(self.stain_up4(f8, f4), f2)
        d_st_up = F.interpolate(d_st, size=(h_in, w_in), mode="bilinear", align_corners=False)
        # Condition stain synthesis on detached/coupled panoptic structural geometry cues.
        panoptic_cues = torch.cat(
            [
                torch.sigmoid(inst_np_logit),
                inst_hv,
                torch.sigmoid(inst_seed_logit),
                torch.sigmoid(inst_bnd_logit),
                torch.sigmoid(gland_logits),
            ],
            dim=1,
        )
        st_feat = self.stain_refine(torch.cat([d_st_up, panoptic_cues], dim=1))
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            od_params = self.stain_od_head(st_feat.float()).float()
            mu_ch = F.softplus(od_params[:, 0:1]).clamp(max=2.8)
            mu_ce = F.softplus(od_params[:, 1:2]).clamp(max=2.8)
            logvar_ch = od_params[:, 2:3].clamp(-6.0, 2.0)
            logvar_ce = od_params[:, 3:4].clamp(-6.0, 2.0)
            stain_aleatoric_std = torch.sqrt(0.5 * (torch.exp(logvar_ch) + torch.exp(logvar_ce)) + 1e-8)

            if apply_glass_gate:
                # Wave-4 local BIGR-safe clean-glass gate (0 new params, strict=True ckpt compatible):
                # drives open slide glass to <0.005 OD leak (0.000 on clean glass) while preserving
                # enclosed pale mucin lumina and tile-glass-fraction hue invariance (BIGR).
                glass_gate = g_tis_in.detach()
                mu_ch = mu_ch * glass_gate
                mu_ce = mu_ce * glass_gate
                stain_aleatoric_std = stain_aleatoric_std * (0.02 + 0.98 * glass_gate)

            # Standardize default rendering illumination to white-balanced clinical slide glass I0 ~ (0.969, 0.965, 0.973).
            if i0_ref is None:
                eff_i0 = torch.tensor(
                    CTUMP_WHITE_BALANCED_I0, device=x.device, dtype=torch.float32
                ).view(1, 3, 1, 1)
            else:
                eff_i0 = i0_ref

            virt_he_01, virt_od = beer_lambert_render_torch(
                mu_ch,
                mu_ce,
                magnification=self.magnification,
                i0=eff_i0,
                apply_stray_light_ceiling=True,
            )

        out_dict: Dict[str, torch.Tensor] = {
            "inst_np_logit": inst_np_logit,
            "inst_hv": inst_hv,
            "inst_seed_logit": inst_seed_logit,
            "inst_bnd_logit": inst_bnd_logit,
            "ct_evidence": ct_evidence,
            "ct_alpha": ct_alpha,
            "ct_prob": ct_prob,
            "ct_vacuity": ct_vacuity,
            "gland_logits": gland_logits,
            "stain_mu_ch": mu_ch,
            "stain_mu_ce": mu_ce,
            "stain_logvar_ch": logvar_ch,
            "stain_logvar_ce": logvar_ce,
            "stain_aleatoric_std": stain_aleatoric_std,
            "virt_he_01": virt_he_01,
            "virt_od": virt_od,
            "context_token": ctx_token,
            "glass_mask": m_glass_in.detach(),
            "tissue_gate": g_tis_in.detach(),
            "delta_heme_perp": d_heme_perp.detach(),
        }
        if return_feats:
            # Expose semantic post-stem encoder taps (f2, f4, f8) for Wave-5 deep_pool2 PatchNCE
            # (deliberately omitting raw f1 per LAW-03 / CASE-045; adds ZERO new parameters!).
            out_dict["enc_f1"] = f1
            out_dict["enc_f2"] = f2
            out_dict["enc_f4"] = f4
            out_dict["enc_f8"] = f8
        return out_dict


class CompactHEPanopticTeacher(nn.Module):
    """H&E-domain panoptic teacher providing closed-loop task-driven gradients onto `virt_he_01`."""

    def __init__(self, base_ch: int = 24, num_cell_classes: int = 6) -> None:
        super().__init__()
        c1, c2, c4 = base_ch, base_ch * 2, base_ch * 4
        self.enc1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(3, c1, kernel_size=3, bias=False),
            PixelLayerNorm2d(c1),
            nn.GELU(),
            ConvNeXtV2Block(c1, expansion=2),
        )
        self.down2 = BlurDownsample2d(c1, c2)
        self.enc2 = ConvNeXtV2Block(c2, expansion=2)
        self.down4 = BlurDownsample2d(c2, c4)
        self.enc4 = ConvNeXtV2Block(c4, expansion=2)

        self.up2 = UpFusionBlock(c4, c2, c2)
        self.up1 = UpFusionBlock(c2, c1, c1)
        self.inst_head = nn.Conv2d(c1, 3, kernel_size=1)  # [np_logit, hv_x, hv_y]
        self.ct_head = nn.Conv2d(c1, num_cell_classes, kernel_size=1)
        self.gland_head = nn.Conv2d(c1, 3, kernel_size=1)

    def forward(self, he_rgb_01: torch.Tensor) -> Dict[str, torch.Tensor]:
        f1 = self.enc1(he_rgb_01)
        f2 = self.enc2(self.down2(f1))
        f4 = self.enc4(self.down4(f2))
        d = self.up1(self.up2(f4, f2), f1)
        inst = self.inst_head(d)
        return {
            "inst_np_logit": inst[:, 0:1],
            "inst_hv": torch.tanh(inst[:, 1:3]),
            "ct_logits": self.ct_head(d),
            "gland_logits": self.gland_head(d),
        }


def warp_feature_homography_3x3(
    src: torch.Tensor,
    H_dst_to_src: torch.Tensor,
    out_size: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable full 3x3 homogeneous projective homography warp (AGENTS.md Invariant #1).

    Maps pixel coordinates `(x_dst, y_dst, 1)^T` in destination grid to `(x_src, y_src, w_src)^T`
    via exact `3x3` projective division `x' = u/w, y' = v/w` (NEVER truncates to `2x3` affine!).

    Args:
        src: Tensor `(B, C, H_src, W_src)`.
        H_dst_to_src: Homogeneous 3x3 matrix `(B, 3, 3)` or `(3, 3)` in pixel coordinates.
        out_size: Optional `(H_dst, W_dst)`; defaults to `(H_src, W_src)`.
    Returns:
        warped: `(B, C, H_dst, W_dst)`
        valid_mask: `(B, 1, H_dst, W_dst)` binary float mask of in-bounds projected pixels.
    """
    if H_dst_to_src.ndim == 2:
        H = H_dst_to_src.unsqueeze(0).expand(src.shape[0], -1, -1)
    else:
        H = H_dst_to_src
    if H.shape[-2:] != (3, 3):
        raise ValueError(f"Homography MUST be strict 3x3 homogeneous matrix, got {tuple(H.shape)}.")

    b, _, h_src, w_src = src.shape
    h_dst, w_dst = (h_src, w_src) if out_size is None else out_size
    device = src.device
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        H_f = H.to(device=device, dtype=torch.float32)

        yy = torch.arange(h_dst, device=device, dtype=torch.float32)
        xx = torch.arange(w_dst, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        ones = torch.ones_like(gx)
        coords = torch.stack([gx, gy, ones], dim=-1).view(1, h_dst * w_dst, 3).expand(b, -1, -1)

        proj = torch.bmm(coords, H_f.transpose(1, 2))  # (B, N, 3)
        w_denom = proj[..., 2:3]
        safe_w = torch.where(w_denom.abs() < 1e-6, torch.full_like(w_denom, 1e-6), w_denom)
        x_src = proj[..., 0] / safe_w[..., 0]
        y_src = proj[..., 1] / safe_w[..., 0]

        # Normalize pixel coordinates to grid_sample [-1, 1] (align_corners=True).
        norm_x = 2.0 * x_src / max(float(w_src - 1), 1.0) - 1.0
        norm_y = 2.0 * y_src / max(float(h_src - 1), 1.0) - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1).view(b, h_dst, w_dst, 2)

        valid = (
            (norm_x >= -1.0)
            & (norm_x <= 1.0)
            & (norm_y >= -1.0)
            & (norm_y <= 1.0)
            & (w_denom[..., 0] > 1e-6)
        ).float().view(b, 1, h_dst, w_dst)

        warped = F.grid_sample(src.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return warped.to(dtype=src.dtype), valid

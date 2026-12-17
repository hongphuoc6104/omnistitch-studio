"""SOTA training plugins for HE-CUT v5 (pure PyTorch + NumPy/OpenCV, zero extra deps).

Implements four empirically validated, ``bf16``-safe plugins designed for brightfield
unstained (THÔ) -> lab-realistic H&E virtual staining while strictly respecting all
CTU_P invariants (LAW-01..07, Anti-Goodhart separation from Phikon-v2/Inception,
native gray vignetted glass, 1:1 sensor LapVar, and zero-seam tiled inference):

1. ``R3GANProjLoss`` (and functional primitives ``rpgan_d_loss``, ``rpgan_g_loss``,
   ``zero_centered_gp``, ``split_space_r1_r2_penalty``, ``approx_ar1_ar2_penalty``,
   ``r3gan_gamma_schedule``):
   Spatial-patch Relativistic Pairing GAN loss + Split-Space Lazy R1/R2 gradient
   penalty (pixel-space GP on PatchGAN/Wavelet-D + feature-space GP on detached
   frozen-ViT Kaiko heads -> strictly zero double-backward through ViT!).
2. ``TissueStratifiedPatchSWDLoss`` (alias ``TissueStratifiedTokenSWDLoss``):
   QR-orthogonal quantile Sliced Wasserstein distance on pathology FM patch tokens
   strictly restricted to foreground tissue tokens (0.0 glass gradient leakage).
3. ``BeerLambertChromatinContrastLoss``:
   Unpaired Hematoxylin chromatin sharpness & dynamic-range guard anchored to
   empirical CTU_P Macenko vectors, with detached glass I0 (0.0 glass gradient)
   and physiological H_dom range lock.
4. ``tissue_masked_laplacian_var`` & ``stratified_focus_quantile_gate``:
   1:1 native eroded-tissue Laplacian variance + stratified dense/border pruning
   with per-patient floor protection and continuous soft sampling weights.
5. Optional building blocks ``HaarDWT2D``, ``HaarWaveletHFDiscriminator``,
   ``BoundedBeerLambertResidualHead``, ``lr_cosine_with_floor``, and
   ``ensure_spectral_norm_initialized``.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import math
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DiscOut = Union[torch.Tensor, Sequence[torch.Tensor]]


def _as_list(x: DiscOut) -> List[torch.Tensor]:
    return [x] if isinstance(x, torch.Tensor) else list(x)


@contextmanager
def _temporarily_eval(*modules: Optional[nn.Module]) -> Iterator[None]:
    """Put modules into eval() without losing grad flow to weights (prevents SN inplace mutation).

    ``PatchDiscriminator``, ``SpectralNormHead``, and ``HaarWaveletHFDiscriminator`` have
    no BatchNorm or Dropout — only ``nn.utils.spectral_norm``. Running them in ``eval()``
    during second-order R1/R2 GP computes ``weight_orig / sigma`` differentiably while
    avoiding in-place ``weight_u``/``weight_v`` power-iteration mutations between R1 & R2.
    """
    saved: List[Tuple[nn.Module, bool]] = []
    for mod in modules:
        if mod is not None:
            saved.append((mod, mod.training))
            mod.eval()
    try:
        yield
    finally:
        for mod, was_training in saved:
            mod.train(was_training)


@torch.no_grad()
def ensure_spectral_norm_initialized(module: nn.Module, n_iters: int = 2) -> int:
    """Run power iterations on spectral-normed layers so ``eval()`` never explodes.

    Fixes the ``init_weights``-after-``spectral_norm`` hazard (where ``weight_u``/``weight_v``
    are stale relative to ``weight_orig`` until the first ``train()`` forward pass).
    """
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


def lr_cosine_with_floor(
    it: int,
    total_iters: int,
    base_lr: float,
    decay_start: float = 0.35,
    min_lr_ratio: float = 0.20,
) -> float:
    """Constant plateau then smooth cosine decay down to ``min_lr_ratio * base_lr``."""
    s = float(total_iters) * float(decay_start)
    if it < s or total_iters <= s:
        return float(base_lr)
    prog = min(1.0, max(0.0, (float(it) - s) / max(1.0, float(total_iters) - s)))
    cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
    floor = max(0.0, min(1.0, float(min_lr_ratio)))
    return float(base_lr) * (floor + (1.0 - floor) * cos_mult)


# =============================================================================
# 1. R3GAN-Proj: Spatial-Patch RpGAN + Split-Space Lazy R1/R2 (+ SeedVR2 aR1/aR2)
# =============================================================================
def rpgan_d_loss(d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
    """Spatial-patch Relativistic Pairing D loss (R3GAN, NeurIPS 2024; unbiased at small B)."""
    reals, fakes = _as_list(d_real), _as_list(d_fake)
    if len(reals) != len(fakes) or not reals:
        raise ValueError(f"Mismatched D scale outputs: {len(reals)} vs {len(fakes)}")
    losses: List[torch.Tensor] = []
    for r, f in zip(reals, fakes):
        rf, ff = r.float(), f.float()
        r_bar = rf.mean(dim=tuple(range(1, rf.ndim)), keepdim=True)
        f_bar = ff.mean(dim=tuple(range(1, ff.ndim)), keepdim=True)
        losses.append(0.5 * (F.softplus(f_bar - rf).mean() + F.softplus(ff - r_bar).mean()))
    return torch.stack(losses).mean()


def rpgan_g_loss(d_fake: DiscOut, d_real_ref: DiscOut) -> torch.Tensor:
    """Symmetric spatial-patch Relativistic Pairing G loss against detached real logits."""
    fakes, reals = _as_list(d_fake), _as_list(d_real_ref)
    if len(fakes) != len(reals) or not fakes:
        raise ValueError(f"Mismatched D scale outputs: {len(fakes)} vs {len(reals)}")
    losses: List[torch.Tensor] = []
    for f, r in zip(fakes, reals):
        ff, rf = f.float(), r.detach().float()
        r_bar = rf.mean(dim=tuple(range(1, rf.ndim)), keepdim=True)
        f_bar = ff.mean(dim=tuple(range(1, ff.ndim)), keepdim=True)
        losses.append(0.5 * (F.softplus(r_bar - ff).mean() + F.softplus(rf - f_bar).mean()))
    return torch.stack(losses).mean()


def zero_centered_gp(outputs: DiscOut, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Resolution-invariant 0-GP: ``||grad_x (sum(D) / sqrt(H_o * W_o))||_2^2`` per sample.

    Handles both 1-to-1 independent feature heads (``len(outs) == len(inputs)``, avoiding
    the ``1/K^2`` dilution bug when dividing ``scalar`` by ``K`` before ``autograd.grad``)
    and shared-input multi-scale discriminators (computing per-scale GPs independently to
    prevent ``2x`` under-scaling and ``g0 = -g1`` cross-scale cancellation).
    """
    outs = _as_list(outputs)
    in_list = list(inputs)
    if not outs or not in_list:
        raise ValueError("zero_centered_gp requires non-empty outputs and inputs")
    terms = [
        o.float().flatten(1).sum() / math.sqrt(float(max(1, o.flatten(1).shape[1])))
        for o in outs
    ]
    if len(terms) == len(in_list):
        grads = torch.autograd.grad(
            outputs=sum(terms),
            inputs=in_list,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )
        return torch.stack([g.float().flatten(1).pow(2).sum(dim=1).mean() for g in grads]).mean()

    scale_gps: List[torch.Tensor] = []
    for term in terms:
        grads = torch.autograd.grad(
            outputs=term,
            inputs=in_list,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )
        scale_gps.append(
            torch.stack([g.float().flatten(1).pow(2).sum(dim=1).mean() for g in grads]).mean()
        )
    return torch.stack(scale_gps).mean()


def split_space_r1_r2_penalty(
    patch_disc: Optional[nn.Module],
    proj_heads: Optional[nn.ModuleList],
    real_img: torch.Tensor,
    fake_img: torch.Tensor,
    real_feats: Optional[Sequence[torch.Tensor]] = None,
    fake_feats: Optional[Sequence[torch.Tensor]] = None,
    gamma_pix: float = 1.0,
    gamma_feat: float = 0.5,
    wavelet_disc: Optional[nn.Module] = None,
    gamma_wave: Optional[float] = None,
    real_img_wave: Optional[torch.Tensor] = None,
    patch_fn: Optional[Callable[[torch.Tensor], DiscOut]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Lazy R1/R2 split across pixel PatchGAN/Wavelet-D + detached ViT heads (0 ViT double-bwd).

    Explicitly disables autocast during second-order ``autograd.grad`` and temporarily
    suspends SpectralNorm in-place power iteration (``_temporarily_eval``) so R1 and R2
    never collide on ``weight_u``/``weight_v`` version counters and remain ``bf16``-safe.
    Supports ``real_img_wave`` (for Frequency-Decoupled native-3840 Wavelet-D R1) and
    ``patch_fn`` (e.g. PatchGAN scale-1 only when bypassing RGB scale-0).
    """
    dev = real_img.device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    total = torch.zeros((), device=dev, dtype=torch.float32)
    logs: Dict[str, float] = {
        "r1_pix": 0.0,
        "r2_pix": 0.0,
        "r1_feat": 0.0,
        "r2_feat": 0.0,
    }
    eff_gamma_wave = float(gamma_pix if gamma_wave is None else gamma_wave)
    eff_patch_fn = patch_fn if patch_fn is not None else patch_disc
    eff_real_wave = real_img_wave if real_img_wave is not None else real_img

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        with _temporarily_eval(patch_disc, proj_heads, wavelet_disc):
            if eff_patch_fn is not None and float(gamma_pix) > 0.0:
                xr = real_img.detach().float().requires_grad_(True)
                xf = fake_img.detach().float().requires_grad_(True)
                r1p = zero_centered_gp(eff_patch_fn(xr), [xr])
                r2p = zero_centered_gp(eff_patch_fn(xf), [xf])
                total = total + 0.5 * float(gamma_pix) * (r1p + r2p)
                logs["r1_pix"] = float(r1p.detach().item())
                logs["r2_pix"] = float(r2p.detach().item())

            if wavelet_disc is not None and eff_gamma_wave > 0.0:
                xr_w = eff_real_wave.detach().float().requires_grad_(True)
                xf_w = fake_img.detach().float().requires_grad_(True)
                r1w = zero_centered_gp(wavelet_disc(xr_w), [xr_w])
                r2w = zero_centered_gp(wavelet_disc(xf_w), [xf_w])
                total = total + 0.5 * eff_gamma_wave * (r1w + r2w)
                logs["r1_wave"] = float(r1w.detach().item())
                logs["r2_wave"] = float(r2w.detach().item())

            if (
                proj_heads is not None
                and len(proj_heads) > 0
                and real_feats is not None
                and fake_feats is not None
                and len(real_feats) > 0
                and len(fake_feats) > 0
                and float(gamma_feat) > 0.0
            ):
                fr_in = [f.detach().float().requires_grad_(True) for f in real_feats]
                ff_in = [f.detach().float().requires_grad_(True) for f in fake_feats]
                n_h = len(proj_heads)
                r1f = zero_centered_gp([proj_heads[i % n_h](f) for i, f in enumerate(fr_in)], fr_in)
                r2f = zero_centered_gp([proj_heads[i % n_h](f) for i, f in enumerate(ff_in)], ff_in)
                total = total + 0.5 * float(gamma_feat) * (r1f + r2f)
                logs["r1_feat"] = float(r1f.detach().item())
                logs["r2_feat"] = float(r2f.detach().item())

    return total, logs


def approx_ar1_ar2_penalty(
    disc_fn: Callable[[torch.Tensor], DiscOut],
    real_img: torch.Tensor,
    fake_img: torch.Tensor,
    d_real: DiscOut,
    d_fake: DiscOut,
    gamma: float = 0.25,
    sigma: float = 0.02,
) -> torch.Tensor:
    """SeedVR2 (ICLR 2026) finite-difference aR1/aR2: zero double-backward, FlashAttn-safe."""
    inv_s2 = 1.0 / max(float(sigma) ** 2, 1e-8)

    def _fd(u: torch.Tensor, base_outs: DiscOut) -> torch.Tensor:
        pert = u.detach().float() + float(sigma) * torch.randn_like(u.float())
        pert_outs = _as_list(disc_fn(pert.to(dtype=u.dtype)))
        return torch.stack(
            [
                (p.float() - b.detach().float()).pow(2).mean() * inv_s2
                for p, b in zip(pert_outs, _as_list(base_outs))
            ]
        ).mean()

    return 0.5 * float(gamma) * (_fd(real_img, d_real) + _fd(fake_img, d_fake))


def r3gan_gamma_schedule(
    it: int,
    burn_in: int = 500,
    ramp_iters: int = 2500,
    g_min: float = 0.25,
    g_max: float = 1.0,
) -> float:
    """Small-dataset reversed cosine ramp (Pan et al., 2025): low early, firm late."""
    if int(it) < int(burn_in):
        return float(g_min)
    t = min(1.0, float(int(it) - int(burn_in)) / float(max(1, int(ramp_iters))))
    return float(g_min) + 0.5 * (1.0 - math.cos(math.pi * t)) * (float(g_max) - float(g_min))


class R3GANProjLoss(nn.Module):
    """Unified R3GAN-Proj objective (RpGAN + Split-Space Lazy R1/R2 + reversed cosine gamma).

    Encapsulates D/G relativistic pairing losses, reversed cosine gamma scheduling for
    limited-cohort pathology datasets, and split-space pixel+feature gradient penalties
    that keep frozen foundation ViT encoders 100% free of second-order autograd.
    """

    def __init__(
        self,
        gamma_pix_min: float = 0.25,
        gamma_pix_max: float = 1.0,
        gamma_feat_min: float = 0.15,
        gamma_feat_max: float = 0.50,
        burn_in: int = 500,
        ramp_iters: int = 2500,
        gp_mode: str = "split_exact",
        ar_sigma: float = 0.02,
    ) -> None:
        super().__init__()
        if gp_mode not in ("split_exact", "approx_ar12"):
            raise ValueError(f"gp_mode must be 'split_exact' or 'approx_ar12', got {gp_mode!r}")
        self.gamma_pix_min = float(gamma_pix_min)
        self.gamma_pix_max = float(gamma_pix_max)
        self.gamma_feat_min = float(gamma_feat_min)
        self.gamma_feat_max = float(gamma_feat_max)
        self.burn_in = int(burn_in)
        self.ramp_iters = int(ramp_iters)
        self.gp_mode = str(gp_mode)
        self.ar_sigma = float(ar_sigma)

    def gamma_at(self, it: int) -> Tuple[float, float]:
        gp = r3gan_gamma_schedule(
            it,
            burn_in=self.burn_in,
            ramp_iters=self.ramp_iters,
            g_min=self.gamma_pix_min,
            g_max=self.gamma_pix_max,
        )
        gf = r3gan_gamma_schedule(
            it,
            burn_in=self.burn_in,
            ramp_iters=self.ramp_iters,
            g_min=self.gamma_feat_min,
            g_max=self.gamma_feat_max,
        )
        return gp, gf

    @staticmethod
    def d_loss(d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
        return rpgan_d_loss(d_real, d_fake)

    @staticmethod
    def g_loss(d_fake: DiscOut, d_real_ref: DiscOut) -> torch.Tensor:
        return rpgan_g_loss(d_fake, d_real_ref)

    def r1_r2_penalty(
        self,
        patch_disc: Optional[nn.Module],
        proj_heads: Optional[nn.ModuleList],
        real_img: torch.Tensor,
        fake_img: torch.Tensor,
        *,
        real_feats: Optional[Sequence[torch.Tensor]] = None,
        fake_feats: Optional[Sequence[torch.Tensor]] = None,
        it: Optional[int] = None,
        gamma_pix: Optional[float] = None,
        gamma_feat: Optional[float] = None,
        wavelet_disc: Optional[nn.Module] = None,
        real_img_wave: Optional[torch.Tensor] = None,
        patch_fn: Optional[Callable[[torch.Tensor], DiscOut]] = None,
        disc_fn: Optional[Callable[[torch.Tensor], DiscOut]] = None,
        d_real: Optional[DiscOut] = None,
        d_fake: Optional[DiscOut] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if gamma_pix is None or gamma_feat is None:
            gp_s, gf_s = self.gamma_at(0 if it is None else int(it))
            eff_gp = gp_s if gamma_pix is None else float(gamma_pix)
            eff_gf = gf_s if gamma_feat is None else float(gamma_feat)
        else:
            eff_gp = float(gamma_pix)
            eff_gf = float(gamma_feat)

        if self.gp_mode == "approx_ar12":
            if disc_fn is None or d_real is None or d_fake is None:
                raise ValueError("approx_ar12 mode requires disc_fn, d_real, and d_fake")
            pen = approx_ar1_ar2_penalty(
                disc_fn,
                real_img,
                fake_img,
                d_real,
                d_fake,
                gamma=eff_gp,
                sigma=self.ar_sigma,
            )
            return pen, {
                "ar12": float(pen.detach().item()),
                "gamma_pix": eff_gp,
                "gamma_feat": eff_gf,
            }

        pen, logs = split_space_r1_r2_penalty(
            patch_disc=patch_disc,
            proj_heads=proj_heads,
            real_img=real_img,
            fake_img=fake_img,
            real_feats=real_feats,
            fake_feats=fake_feats,
            gamma_pix=eff_gp,
            gamma_feat=eff_gf,
            wavelet_disc=wavelet_disc,
            real_img_wave=real_img_wave,
            patch_fn=patch_fn,
        )
        logs["gamma_pix"] = eff_gp
        logs["gamma_feat"] = eff_gf
        return pen, logs


# =============================================================================
# 2. Tissue-Stratified Orthogonal Quantile Patch-Token SWD Loss
# =============================================================================
class TissueStratifiedPatchSWDLoss(nn.Module):
    """Unpaired 2D cellular distribution matching via QR-Orthogonal Quantile SWD.

    Reuses frozen pathology FM patch tokens (e.g. Kaiko-ViT-B/8) already extracted
    by ProjectedDiscriminator (0 extra backbone VRAM, 100% Anti-Goodhart LAW-04).
    Strictly masks to foreground tissue tokens so unequal glass/tissue ratios never
    leak gradients onto empty background glass (0.0 glass gradient guaranteed).
    """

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
        self.num_projections = int(num_projections)
        self.num_quantiles = int(num_quantiles)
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
            m = F.adaptive_avg_pool2d(mask_tissue.detach().float().clamp(0.0, 1.0), (h, w))
            flat_m = m.reshape(-1)
            keep = flat_m >= self.tissue_thresh
            n_keep = int(keep.sum().item())
            if n_keep >= self.min_tokens:
                toks = toks[keep]
            elif n_keep >= 2:
                toks = toks[keep]
            else:
                # Never pull pure empty glass (flat_m <= 0.05) into SWD transport
                soft_keep = flat_m > 0.05
                if int(soft_keep.sum().item()) >= 2:
                    toks = toks[soft_keep]
                else:
                    return None
        if toks.shape[0] < 2:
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
            # Bin-averaged adaptive pooling ensures 100% of tissue tokens receive gradient (MED-W2-01)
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
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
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
                # Multiply by C so E[<u, theta>^2] = ||u||^2 / C cancels -> O(1) scale
                losses.append(float(c) * F.mse_loss(qf, qr))

        if not losses:
            return torch.zeros((), device=dev, dtype=torch.float32)
        return torch.stack(losses).mean()


# Backward/paper-compatible alias
TissueStratifiedTokenSWDLoss = TissueStratifiedPatchSWDLoss


# =============================================================================
# 3. Beer-Lambert Chromatin Contrast Loss (NX2 Drop-in #2)
# =============================================================================
class BeerLambertChromatinContrastLoss(nn.Module):
    """Unpaired Beer-Lambert Hematoxylin chromatin sharpness & H_dom guard.

    Anchored to empirical CTU_P Macenko vectors (4X / 10X), detached glass I0
    (strictly 0.0 gradient on glass pixels), 5x5 eroded interior tissue mask, and
    +/-deadzone log-ratio tolerance to prevent oversharpening or purple flooding.
    """

    def __init__(
        self,
        mag: str = "4X",
        ema_decay: float = 0.98,
        deadzone: float = 0.08,
        h_dom_tau: float = 0.05,
        min_tissue_px: int = 128,
    ) -> None:
        super().__init__()
        if str(mag).upper() == "4X":
            v_he = torch.tensor(
                [[0.6872, 0.6128, 0.3902], [0.1515, 0.9877, 0.0376]],
                dtype=torch.float32,
            )
            i0_fb = [0.617, 0.629, 0.623]
            self.h_dom_range = (0.14, 0.28)
        else:
            v_he = torch.tensor(
                [[0.6545, 0.6515, 0.3837], [0.2141, 0.9750, 0.0588]],
                dtype=torch.float32,
            )
            i0_fb = [0.706, 0.718, 0.706]
            self.h_dom_range = (0.18, 0.34)
        v_he = F.normalize(v_he, dim=1)
        self.register_buffer("pinv", torch.linalg.pinv(v_he))  # (3, 2)
        self.register_buffer("v_r", F.normalize(torch.linalg.cross(v_he[0], v_he[1]), dim=0))  # (3,)
        self.register_buffer("i0_fallback", torch.tensor(i0_fb, dtype=torch.float32).view(1, 3, 1, 1))
        lap = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("lap_k", lap.view(1, 1, 3, 3))
        self.ema_decay = float(ema_decay)
        self.deadzone = float(deadzone)
        self.h_dom_tau = float(h_dom_tau)
        self.min_tissue_px = int(min_tissue_px)
        self.register_buffer("ema_lap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_gap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_std_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def _unmix_od(
        self, x_m11: torch.Tensor, m_glass: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x01 = (x_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        with torch.no_grad():
            mg = (m_glass.detach().float() > 0.5).float()
            g_cnt = mg.sum(dim=(2, 3), keepdim=True)
            g_mean = (x01.detach() * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
            fallback = self.i0_fallback.to(device=x01.device, dtype=torch.float32)
            i0 = torch.where(g_cnt > 256.0, g_mean, fallback).clamp(0.50, 0.96)
        # Smooth Shifted Beer-Lambert OD (delta=0.05, softplus beta=25): caps |dOD/dI| <= 4.5x on
        # dark ink/folds (eliminating 686x-6526x grad spikes) and prevents Mie glare I > I0 cross-talk.
        delta = 0.05
        raw_od = -torch.log10((x01 + delta) / (i0 + delta))
        od = F.softplus(raw_od, beta=25.0)
        c_he = torch.einsum("bchw,ck->bkhw", od, self.pinv.to(device=od.device, dtype=torch.float32)).clamp_min(0.0)
        with torch.no_grad():
            off_cone = torch.einsum(
                "bchw,c->bhw", od.detach(), self.v_r.to(device=od.device, dtype=torch.float32)
            ).abs().unsqueeze(1)
            x01_det = x01.detach()
            x_lum = 0.299 * x01_det[:, 0:1] + 0.587 * x01_det[:, 1:2] + 0.114 * x01_det[:, 2:3]
            i0_lum = 0.299 * i0[:, 0:1] + 0.587 * i0[:, 1:2] + 0.114 * i0[:, 2:3]
            # Both H and E strongly absorb Green: G > I0_G + 0.06 or lum > I0_lum + 0.08 is Mie/bubble glare,
            # while bright pink Eosin stroma (high R, absorbed G) stays 100% valid.
            valid_optical = (
                (x01_det.amin(dim=1, keepdim=True) >= 0.05)
                & (x01_det[:, 1:2] <= (i0[:, 1:2] + 0.06))
                & (x_lum <= (i0_lum + 0.08))
                & (off_cone <= 0.22)
            ).float()
        return c_he[:, 0:1], c_he[:, 1:2], valid_optical

    def _stats(
        self,
        c_h: torch.Tensor,
        c_e: torch.Tensor,
        m_tis: torch.Tensor,
        valid_opt: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Binary 5x5 erosion guarantees 3x3 Laplacian stencil never touches glass, ink specks, or glare
        mt_bin = (m_tis.detach().float() > 0.5).float()
        if valid_opt is not None:
            mt_bin = mt_bin * (valid_opt.detach().float() > 0.5).float()
        mt_in = (1.0 - F.max_pool2d(1.0 - mt_bin, 5, stride=1, padding=2)).clamp(0.0, 1.0)
        mask_bool = mt_in > 0.5
        if int(mask_bool.sum().item()) < self.min_tissue_px:
            return None
        lap_h = F.conv2d(
            F.pad(c_h, (1, 1, 1, 1), mode="reflect"),
            self.lap_k.to(device=c_h.device, dtype=torch.float32),
        )
        lap_rms = torch.sqrt((lap_h.pow(2) * mt_in).sum() / mt_in.sum().clamp_min(1.0) + 1e-8)
        ch_vals = c_h[mask_bool]
        ce_vals = c_e[mask_bool]
        if ch_vals.numel() > 8192:
            step = max(1, ch_vals.numel() // 8192)
            ch_sub = ch_vals[::step]
        else:
            ch_sub = ch_vals
        # Smooth sorted tail-band means [0.90..0.98] - [0.45..0.55]: eliminates single-pixel quantile spikes
        ch_sorted, _ = torch.sort(ch_sub)
        n_sub = int(ch_sorted.numel())
        hi_s = int(0.90 * n_sub)
        hi_e = max(hi_s + 1, int(0.98 * n_sub))
        mid_s = int(0.45 * n_sub)
        mid_e = max(mid_s + 1, int(0.55 * n_sub))
        gap_h = (ch_sorted[hi_s:hi_e].mean() - ch_sorted[mid_s:mid_e].mean()).clamp_min(1e-4)
        std_h = ch_vals.std(unbiased=False).clamp_min(1e-4)
        h_dom = torch.sigmoid((ch_vals - ce_vals) / self.h_dom_tau).mean()
        return lap_rms, gap_h, std_h, h_dom

    def update_real_stats(
        self,
        real_b: torch.Tensor,
        m_tis_real: torch.Tensor,
        m_glass_real: torch.Tensor,
        *,
        update_lap: bool = True,
        update_macro: bool = True,
    ) -> bool:
        """Update detached EMA target statistics from real H&E crops (supports FD lap/macro split)."""
        dev = real_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
            r_h, r_e, r_vopt = self._unmix_od(real_b.detach(), m_glass_real)
            r_st = self._stats(r_h, r_e, m_tis_real, valid_opt=r_vopt)
            if r_st is None:
                return False
            rlap, rgap, rstd, _ = r_st
            d = self.ema_decay
            was_init = bool(self.initialized.item())
            if update_lap:
                if not was_init or float(self.ema_lap_h.item()) <= 0.0:
                    self.ema_lap_h.copy_(rlap)
                else:
                    self.ema_lap_h.mul_(d).add_(rlap * (1.0 - d))
            if update_macro:
                if not was_init or float(self.ema_gap_h.item()) <= 0.0:
                    self.ema_gap_h.copy_(rgap)
                    self.ema_std_h.copy_(rstd)
                else:
                    self.ema_gap_h.mul_(d).add_(rgap * (1.0 - d))
                    self.ema_std_h.mul_(d).add_(rstd * (1.0 - d))
            if float(self.ema_lap_h.item()) > 0.0 and float(self.ema_gap_h.item()) > 0.0:
                self.initialized.fill_(True)
            return True

    def forward(
        self,
        fake_b: torch.Tensor,
        real_b: torch.Tensor,
        m_tis_fake: torch.Tensor,
        m_glass_fake: torch.Tensor,
        m_tis_real: torch.Tensor,
        m_glass_real: torch.Tensor,
        *,
        real_b_hf: Optional[torch.Tensor] = None,
        m_tis_hf: Optional[torch.Tensor] = None,
        m_glass_hf: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = fake_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        if real_b_hf is not None and m_tis_hf is not None and m_glass_hf is not None:
            # Frequency-Decoupled split (TRAP-FD-03): macro gap/std from 30/30 real_b, lap from 16/16 native real_b_hf
            self.update_real_stats(real_b, m_tis_real, m_glass_real, update_lap=False, update_macro=True)
            self.update_real_stats(real_b_hf, m_tis_hf, m_glass_hf, update_lap=True, update_macro=False)
        else:
            self.update_real_stats(real_b, m_tis_real, m_glass_real)
        if not bool(self.initialized.item()):
            return torch.zeros((), device=dev, dtype=torch.float32), {}

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            f_h, f_e, f_vopt = self._unmix_od(fake_b, m_glass_fake)
            f_st = self._stats(f_h, f_e, m_tis_fake, valid_opt=f_vopt)
            if f_st is None:
                return torch.zeros((), device=dev, dtype=torch.float32), {}
            flap, fgap, fstd, fhdom = f_st
            dz = self.deadzone
            err_lap = F.relu((torch.log(flap + 1e-5) - torch.log(self.ema_lap_h + 1e-5)).abs() - dz)
            err_gap = F.relu((torch.log(fgap + 1e-5) - torch.log(self.ema_gap_h + 1e-5)).abs() - dz)
            err_std = F.relu((torch.log(fstd + 1e-5) - torch.log(self.ema_std_h + 1e-5)).abs() - dz)
            lo, hi = self.h_dom_range
            err_hdom = F.relu(lo - fhdom) + F.relu(fhdom - hi)
            loss = err_lap + 0.8 * err_gap + 0.5 * err_std + 2.0 * err_hdom
            return loss, {
                "chrom_lap_ratio": float((flap / self.ema_lap_h.clamp_min(1e-5)).detach().item()),
                "chrom_gap_ratio": float((fgap / self.ema_gap_h.clamp_min(1e-5)).detach().item()),
                "chrom_hdom": float(fhdom.detach().item()),
            }


# =============================================================================
# 4. Stratified Tissue-Masked Focus-Quantile Gate (NX2 Drop-in #1)
# =============================================================================
def tissue_masked_laplacian_var(
    crop_u8: np.ndarray,
    tissue_mask_bool: np.ndarray,
    erode_px: int = 2,
) -> float:
    """Compute 1:1 native Laplacian variance strictly inside eroded tissue pixels.

    Eliminates border-crop bias (empty glass LapVar ~ 3-6) and tissue-edge step leakage
    while upholding AGENTS.md Invariant #2 (1:1 raw sensor pixel crop).
    """
    m = tissue_mask_bool.astype(np.uint8)
    if erode_px > 0:
        k = 2 * int(erode_px) + 1
        m = cv2.erode(m, np.ones((k, k), dtype=np.uint8), iterations=1)
    if int(m.sum()) < 64:
        m = tissue_mask_bool.astype(np.uint8)
        if int(m.sum()) < 32:
            return 0.0
    gray = (
        0.299 * crop_u8[..., 0].astype(np.float64)
        + 0.587 * crop_u8[..., 1].astype(np.float64)
        + 0.114 * crop_u8[..., 2].astype(np.float64)
    )
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[m > 0].var())


def stratified_focus_quantile_gate(
    tissue_lap_vars: Sequence[float],
    is_border_flags: Sequence[bool],
    patient_hashes: Optional[Sequence[str]] = None,
    drop_pct: float = 20.0,
    abs_min_lap: float = 25.0,
    min_patient_keep_frac: float = 0.50,
    soft_gamma: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Stratified dense/border focus-quantile pruning + per-patient floor + soft weights.

    Protects sharp border crops (``tissue_frac < 0.50``) from being cannibalized by
    unmasked global LapVar thresholds, guarantees each patient keeps at least
    ``min_patient_keep_frac`` of its sharpest crops, and outputs continuous soft
    importance weights in ``[0.50, 2.00]``.
    """
    lv = np.asarray(tissue_lap_vars, dtype=np.float64)
    is_b = np.asarray(is_border_flags, dtype=bool)
    n = int(lv.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32), {}
    if is_b.shape[0] != n:
        raise ValueError(f"Length mismatch: tissue_lap_vars={n} vs is_border_flags={is_b.shape[0]}")

    keep_mask = np.ones(n, dtype=bool)
    stratum_thrs: Dict[str, float] = {}
    for label, flag in (("dense", False), ("border", True)):
        idx = np.flatnonzero(is_b == flag)
        if idx.size < 2:
            continue
        q_thr = float(np.percentile(lv[idx], max(0.0, min(60.0, float(drop_pct)))))
        eff_thr = max(q_thr, float(abs_min_lap))
        cap_thr = float(np.percentile(lv[idx], 50.0))
        eff_thr = min(eff_thr, cap_thr)
        keep_mask[idx] = lv[idx] >= eff_thr
        stratum_thrs[f"thr_{label}"] = round(eff_thr, 3)

    rescued = 0
    if patient_hashes is not None:
        if len(patient_hashes) != n:
            raise ValueError(f"Length mismatch: patient_hashes={len(patient_hashes)} vs n={n}")
        by_pat: Dict[str, List[int]] = defaultdict(list)
        for i, ph in enumerate(patient_hashes):
            by_pat[str(ph)].append(i)
        for idxs in by_pat.values():
            arr = np.asarray(idxs, dtype=np.int64)
            min_keep = max(1, int(math.ceil(len(arr) * float(min_patient_keep_frac))))
            cur_keep = int(keep_mask[arr].sum())
            if cur_keep < min_keep:
                order_desc = arr[np.argsort(-lv[arr], kind="mergesort")]
                need = order_desc[:min_keep]
                rescued += int((~keep_mask[need]).sum())
                keep_mask[need] = True

    keep_idx = np.flatnonzero(keep_mask).astype(np.int64)
    if keep_idx.size == 0:
        keep_idx = np.arange(n, dtype=np.int64)
    lv_kept = lv[keep_idx]
    med_kept = max(1e-6, float(np.median(lv_kept))) if lv_kept.size else 1.0
    if float(soft_gamma) > 0.0 and lv_kept.size:
        w_soft = np.clip((lv_kept / med_kept) ** float(soft_gamma), 0.50, 2.00).astype(np.float32)
    else:
        w_soft = np.ones(keep_idx.size, dtype=np.float32)

    qc: Dict[str, object] = {
        "qc_mode": "stratified_tissue_masked_quantile",
        "qc_drop_pct_target": float(drop_pct),
        "qc_actual_drop_pct": round(100.0 * (1.0 - keep_idx.size / float(n)), 2),
        "qc_border_kept_frac": round(float(is_b[keep_idx].mean()), 4) if keep_idx.size else 0.0,
        "qc_patient_floor_rescued": int(rescued),
        "qc_lap_tis_median_before": round(float(np.median(lv)), 3),
        "qc_lap_tis_median_kept": round(med_kept, 3),
        **stratum_thrs,
    }
    return keep_idx, w_soft, qc


# =============================================================================
# 5. Optional SOTA-03 (Haar DWT + HF Discriminator) & SOTA-04 (Bounded-OD Head)
# =============================================================================
class HaarDWT2D(nn.Module):
    """Fixed orthonormal 2D Haar DWT returning ``(LL, HF=[LH, HL, HH])`` in fp32/bf16."""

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
    """2-Level Phase-Jittered High-Frequency Haar Wavelet SN-PatchGAN (DC/vignette-free)."""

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
        ensure_spectral_norm_initialized(self)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        inp = x
        # Keep phase jitter active in both D-step and G-step (CRIT-01), deterministic in no_grad()
        if self.phase_jitter and (self.training or (torch.is_grad_enabled() and x.requires_grad)):
            dy = int(torch.randint(0, 2, (1,)).item())
            dx = int(torch.randint(0, 2, (1,)).item())
            if dy or dx:
                h, w = inp.shape[-2], inp.shape[-1]
                inp = F.pad(inp, (dx, 1 - dx, dy, 1 - dy), mode="reflect")[..., :h, :w]
        ll1, hf1 = self.dwt(inp)
        _, hf2 = self.dwt(ll1)
        return [self.head_l1(hf1).float(), self.head_l2(hf2).float()]


class BoundedBeerLambertResidualHead(nn.Module):
    """Native-I0 geodesic-bounded passive Beer-Lambert H&E head (0-seam, LAW-02 & #4 safe)."""

    def __init__(
        self,
        in_ch: int,
        mag: str = "10X",
        eps_res: float = 0.15,
        c_max: float = 2.8,
        max_angle_tan: float = 0.10,
        i0_lpf_k: int = 15,
    ) -> None:
        super().__init__()
        self.eps_res = float(eps_res)
        self.c_max = float(c_max)
        self.max_angle_tan = float(max_angle_tan)

        if str(mag).upper() == "4X":
            v_h, v_e, b0 = (
                [0.6872, 0.6128, 0.3902],
                [0.1515, 0.9877, 0.0376],
                [0.617, 0.629, 0.623],
            )
        else:
            v_h, v_e, b0 = (
                [0.6545, 0.6515, 0.3837],
                [0.2141, 0.9750, 0.0588],
                [0.706, 0.718, 0.706],
            )

        self.register_buffer("v_h0", F.normalize(torch.tensor(v_h, dtype=torch.float32), dim=0))
        self.register_buffer("v_e0", F.normalize(torch.tensor(v_e, dtype=torch.float32), dim=0))
        self.register_buffer("b0", torch.tensor(b0, dtype=torch.float32).view(1, 3, 1, 1))
        self.delta_vh = nn.Parameter(torch.zeros(3))
        self.delta_ve = nn.Parameter(torch.zeros(3))

        rad = max(1, int(i0_lpf_k) // 2)
        ks = 2 * rad + 1
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (coords / max(1.0, rad / 2.0)) ** 2)
        g1 = g1 / g1.sum()
        self.register_buffer("lpf_kernel", (g1[:, None] * g1[None, :]).view(1, 1, ks, ks))
        self.lpf_pad = rad

        self.head = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(in_ch, 9, kernel_size=3))
        nn.init.normal_(self.head[1].weight, 0.0, 0.01)
        nn.init.zeros_(self.head[1].bias)
        with torch.no_grad():
            self.head[1].bias[0:5].fill_(-2.0)

    def stain_vectors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        vh = F.normalize(self.v_h0 + self.max_angle_tan * torch.tanh(self.delta_vh), dim=0)
        ve = F.normalize(self.v_e0 + self.max_angle_tan * torch.tanh(self.delta_ve), dim=0)
        return vh, ve

    def forward_components(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw = self.head(feat).float()
        c_h = F.softplus(raw[:, 0:1], beta=4.0).clamp(0.0, self.c_max)
        c_e = F.softplus(raw[:, 1:2], beta=4.0).clamp(0.0, self.c_max)
        delta_res = self.eps_res * torch.sigmoid(raw[:, 2:5])

        i0_raw = raw[:, 5:9]
        p = self.lpf_pad
        i0_smooth = F.conv2d(
            F.pad(i0_raw, (p, p, p, p), mode="reflect"),
            self.lpf_kernel.to(device=i0_raw.device, dtype=torch.float32).expand(4, 1, -1, -1),
            groups=4,
        )
        luma_mod = 0.28 * torch.tanh(i0_smooth[:, 0:1])
        tint_mod = 0.03 * torch.tanh(i0_smooth[:, 1:4])
        i0 = (self.b0.to(device=i0_raw.device, dtype=torch.float32) * torch.exp(luma_mod + tint_mod)).clamp(0.40, 0.88)

        vh, ve = self.stain_vectors()
        od = c_h * vh.view(1, 3, 1, 1) + c_e * ve.view(1, 3, 1, 1) + delta_res
        rgb_01 = (i0 * torch.exp(-math.log(10.0) * od)).clamp(0.0, 1.0)
        return {
            "rgb_m11": rgb_01 * 2.0 - 1.0,
            "rgb_01": rgb_01,
            "c_h": c_h,
            "c_e": c_e,
            "i0": i0,
            "delta_res": delta_res,
            "od": od,
        }

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.forward_components(feat)["rgb_m11"]


# =============================================================================
# 6. Wave-5 Clinical Perfection Guards: Fold Saturation Cap & Cross-FRC Band Cap
# =============================================================================
class TissueFoldSaturationCapLoss(nn.Module):
    """One-sided upper-tail Beer-Lambert OD cap suppressing dark-purple tissue fold crush.

    Directly resolves the ``+8.98%`` tissue-fold saturation excess observed in 10X v3
    by anchoring the upper tail ``Q_0.99(||OD_10||_2)`` to real H&E via EMA with detached
    glass ``I_0`` (strictly 0.0 gradient on glass pixels and on normally stained nuclei).
    """

    def __init__(
        self,
        min_od_cap: float = 1.28,
        ema_decay: float = 0.98,
        quantile: float = 0.99,
        min_tissue_px: int = 128,
        mag: str = "10X",
    ) -> None:
        super().__init__()
        self.min_od_cap = float(min_od_cap)
        self.ema_decay = float(ema_decay)
        self.quantile = float(max(0.50, min(0.999, quantile)))
        self.min_tissue_px = int(min_tissue_px)
        i0_fb = [0.617, 0.629, 0.623] if str(mag).upper() == "4X" else [0.706, 0.718, 0.706]
        self.register_buffer("i0_fallback", torch.tensor(i0_fb, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("ema_od_cap", torch.tensor(float(min_od_cap), dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def _od_norm_map(self, x_m11: torch.Tensor, m_glass: torch.Tensor) -> torch.Tensor:
        x01 = (x_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        with torch.no_grad():
            mg = (m_glass.detach().float() > 0.5).float()
            g_cnt = mg.sum(dim=(2, 3), keepdim=True)
            g_mean = (x01.detach() * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
            fallback = self.i0_fallback.to(device=x01.device, dtype=torch.float32)
            i0 = torch.where(g_cnt > 256.0, g_mean, fallback).clamp(0.50, 0.96)
        od10 = (-torch.log10((x01.clamp_min(0.015) / i0).clamp(0.015, 1.0))).clamp_min(0.0)
        return torch.sqrt(od10.pow(2).sum(dim=1, keepdim=True) + 1e-8)

    @staticmethod
    def _eroded_tissue_mask(m_tis: torch.Tensor) -> torch.Tensor:
        mt_bin = (m_tis.detach().float() > 0.5).float()
        return (1.0 - F.max_pool2d(1.0 - mt_bin, 5, stride=1, padding=2)).clamp(0.0, 1.0)

    def update_real_stats(
        self, real_b: torch.Tensor, m_tis_real: torch.Tensor, m_glass_real: torch.Tensor
    ) -> bool:
        """Update detached EMA upper-tail optical-density ceiling from real H&E."""
        dev = real_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
            od_r = self._od_norm_map(real_b.detach(), m_glass_real)
            mt_in = self._eroded_tissue_mask(m_tis_real) > 0.5
            if int(mt_in.sum().item()) < self.min_tissue_px:
                return False
            vals = od_r[mt_in]
            if vals.numel() > 16384:
                step = max(1, vals.numel() // 16384)
                vals = vals[::step]
            q_val = torch.quantile(vals, self.quantile).clamp(min=self.min_od_cap, max=2.60)
            if not bool(self.initialized.item()):
                self.ema_od_cap.copy_(q_val)
                self.initialized.fill_(True)
            else:
                d = self.ema_decay
                self.ema_od_cap.mul_(d).add_(q_val * (1.0 - d))
            return True

    def forward(
        self,
        fake_b: torch.Tensor,
        real_b: Optional[torch.Tensor],
        m_tis_fake: torch.Tensor,
        m_glass_fake: torch.Tensor,
        m_tis_real: Optional[torch.Tensor] = None,
        m_glass_real: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = fake_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        if real_b is not None and m_tis_real is not None and m_glass_real is not None:
            self.update_real_stats(real_b, m_tis_real, m_glass_real)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            tau = float(max(self.min_od_cap, float(self.ema_od_cap.detach().item())))
            od_f = self._od_norm_map(fake_b, m_glass_fake)
            mt_in = self._eroded_tissue_mask(m_tis_fake)
            denom = mt_in.sum()
            if float(denom.item()) < float(self.min_tissue_px):
                return torch.zeros((), device=dev, dtype=torch.float32), {
                    "fold_tau": tau,
                    "fold_excess_frac": 0.0,
                }
            excess = F.relu(od_f - tau)
            loss = (excess.pow(2) * mt_in).sum() / (denom + 1.0)
            ex_frac = float((((od_f.detach() > tau).float() * mt_in).sum() / denom.clamp_min(1.0)).item())
            return loss, {"fold_tau": tau, "fold_excess_frac": ex_frac}


def cross_frc_band_cap_loss(
    pred_m11: torch.Tensor,
    ref_m11: torch.Tensor,
    m_tissue: torch.Tensor,
    f_lo: float = 0.22,
    f_hi: float = 0.45,
    delta_band: float = 0.12,
    win_size: int = 80,
) -> torch.Tensor:
    """One-sided Cross-FRC HF spectral ceiling blocking incoherent hallucination above Teacher 10X.

    Computes windowed 2D rFFT log-amplitude on I0-invariant optical density magnitude strictly in
    FP32 outside autocast, penalizing only spectral excess > ``delta_band`` in ``[f_lo, f_hi]``
    over windows containing >= 35% tissue.
    """
    dev = pred_m11.device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p01 = (pred_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        r01 = (ref_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
        op = (-torch.log10(p01.clamp_min(1.0 / 255.0))).norm(dim=1, keepdim=True)
        oref = (-torch.log10(r01.clamp_min(1.0 / 255.0))).norm(dim=1, keepdim=True)
        mt = m_tissue.detach().float().clamp(0.0, 1.0)
        if mt.shape[-2:] != op.shape[-2:]:
            mt = F.interpolate(mt, size=op.shape[-2:], mode="bilinear", align_corners=False)

        h, w = int(op.shape[-2]), int(op.shape[-1])
        ws = min(int(win_size), h, w)
        if ws < 8:
            return torch.zeros((), device=dev, dtype=torch.float32)
        stride = max(16, ws // 2)
        up = op.unfold(2, ws, stride).unfold(3, ws, stride)
        ur = oref.unfold(2, ws, stride).unfold(3, ws, stride)
        um = mt.unfold(2, ws, stride).unfold(3, ws, stride).mean(dim=(-2, -1))
        keep = um >= 0.35
        if not bool(keep.any()):
            return torch.zeros((), device=dev, dtype=torch.float32)

        hann = torch.hann_window(ws, periodic=False, device=dev, dtype=torch.float32)
        w2d = (hann[:, None] * hann[None, :]).view(1, 1, 1, 1, ws, ws)
        up_c = (up - up.mean(dim=(-2, -1), keepdim=True)) * w2d
        ur_c = (ur - ur.mean(dim=(-2, -1), keepdim=True)) * w2d

        ap = torch.fft.rfft2(up_c, norm="ortho").abs().clamp_min(1e-4)
        ar = torch.fft.rfft2(ur_c, norm="ortho").abs().clamp_min(1e-4)
        fy = torch.fft.fftfreq(ws, device=dev, dtype=torch.float32)[:, None]
        fx = torch.fft.rfftfreq(ws, device=dev, dtype=torch.float32)[None, :]
        fr = torch.sqrt(fy * fy + fx * fx)
        band = (fr >= float(f_lo)) & (fr <= float(f_hi))
        if not bool(band.any()):
            return torch.zeros((), device=dev, dtype=torch.float32)

        excess = F.relu(torch.log(ap) - torch.log(ar) - float(delta_band)).pow(2)
        band_err = excess[..., band].mean(dim=-1)
        return band_err[keep].mean()


# =============================================================================
# 7. Wave-5.1 Optical Physics Weapons: GICytologyStrayLightLoss & Tail-SQUIRREL
# =============================================================================
class GICytologyStrayLightLoss(nn.Module):
    """Unpaired GI-specific Beer-Lambert loss with physical stray-light fold compensation.

    Directly targets the final 10X/4X morphology gap (``CARBON_NBLM_CROSS_NA_AND_10X_V5.md`` §2):
      1. Stray-light-compensated tissue-fold ceiling (``gamma_sl = [0.014, 0.022, 0.014]``)
         + intra-fold Eosin share preservation (prevents crushed-black/indigo fold saturation),
      2. Intra-epithelial goblet mucin vacuole clearing (blocks Eosin bleed ``eps_e=0.035``,
         preserves physiological sialomucin tint ``eps_h=0.060``, 0 glass touch),
      3. Pure Eosin upper-tail preservation ``[Q92..Q99]`` (RBCs, eosinophil & Paneth granules),
      4. Nuclear clock-face radial heterochromatin DoG (``sigma=1.0 vs 2.4``) & 2D Hessian
         isotropic blobness guard (``det H > 0``, prevents 1D Turing stripes).

    Strictly unpaired (LAW-03), Anti-Goodhart (LAW-04), ``bf16``-safe, and ``0.000000`` glass grad.
    """

    def __init__(
        self,
        mag: str = "10X",
        ema_decay: float = 0.98,
        deadzone: float = 0.06,
        eps_goblet_e: float = 0.035,
        eps_goblet_h: float = 0.060,
        min_tissue_px: int = 256,
    ) -> None:
        super().__init__()
        self.mag = str(mag).upper()
        if self.mag == "4X":
            v_he = torch.tensor(
                [[0.6872, 0.6128, 0.3902], [0.1515, 0.9877, 0.0376]], dtype=torch.float32
            )
            i0_fb = [0.617, 0.629, 0.623]
        else:
            v_he = torch.tensor(
                [[0.6545, 0.6515, 0.3837], [0.2141, 0.9750, 0.0588]], dtype=torch.float32
            )
            i0_fb = [0.706, 0.718, 0.706]
        v_he = F.normalize(v_he, dim=1)
        v_perp = torch.linalg.cross(v_he[0], v_he[1])
        v_perp = v_perp / v_perp.norm().clamp_min(1e-8)
        self.register_buffer("pinv", torch.linalg.pinv(v_he))  # (3, 2)
        self.register_buffer("v_perp", v_perp.view(1, 3, 1, 1))
        self.register_buffer("i0_fb", torch.tensor(i0_fb, dtype=torch.float32).view(1, 3, 1, 1))
        # Physical microscope stray-light + uint8 quantization floor gamma_c (PMC8553265 & DF-08)
        self.register_buffer(
            "gamma_sl", torch.tensor([0.014, 0.022, 0.014], dtype=torch.float32).view(1, 3, 1, 1)
        )

        # Fixed 2D DoG (sigma=1.0 vs 2.4) & finite-difference Hessian kernels for clock-face chromatin
        g_coords = torch.arange(-3, 4, dtype=torch.float32)
        xx, yy = torch.meshgrid(g_coords, g_coords, indexing="ij")
        r2 = xx.pow(2) + yy.pow(2)
        g1 = torch.exp(-0.5 * r2 / (1.0 ** 2))
        g2 = torch.exp(-0.5 * r2 / (2.4 ** 2))
        dog = (g1 / g1.sum()) - (g2 / g2.sum())
        self.register_buffer("dog_k", dog.view(1, 1, 7, 7))
        k_xx = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        k_yy = k_xx.t().contiguous()
        k_xy = torch.tensor([[0.25, 0.0, -0.25], [0.0, 0.0, 0.0], [-0.25, 0.0, 0.25]], dtype=torch.float32)
        self.register_buffer("hess_k", torch.stack([k_xx, k_yy, k_xy], dim=0).unsqueeze(1))  # (3, 1, 3, 3)

        self.ema_decay = float(ema_decay)
        self.deadzone = float(deadzone)
        self.eps_goblet_e = float(eps_goblet_e)
        self.eps_goblet_h = float(eps_goblet_h)
        self.min_tissue_px = int(min_tissue_px)
        self.register_buffer("ema_fold_od", torch.tensor(1.25, dtype=torch.float32))
        self.register_buffer("ema_eos_tail", torch.tensor(0.85, dtype=torch.float32))
        self.register_buffer("ema_clock_dog", torch.tensor(0.04, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def _band_mean(vals_1d: torch.Tensor, q_lo: float, q_hi: float) -> torch.Tensor:
        """Smooth rank-band average with uniform subsampling cap (0 single-pixel spikes)."""
        n_raw = int(vals_1d.numel())
        if n_raw > 16384:
            step = max(1, n_raw // 16384)
            vals_1d = vals_1d[::step]
        s, _ = torch.sort(vals_1d)
        n = int(s.numel())
        i0 = max(0, min(n - 1, int(math.floor(q_lo * n))))
        i1 = max(i0 + 1, min(n, int(math.ceil(q_hi * n))))
        return s[i0:i1].mean()

    def _unmix_straylight(
        self, x_m11: torch.Tensor, m_glass: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Avoid .clamp(-1, 1) on the differentiable path so bf16-saturated +-1.0 pixels keep non-zero gradients
        x01 = (x_m11.float() + 1.0) * 0.5
        dev = x01.device
        with torch.no_grad():
            mg = (m_glass.detach().float() > 0.5).float()
            g_cnt = mg.sum(dim=(2, 3), keepdim=True)
            g_mean = (x01.detach().clamp(0.0, 1.0) * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
            i0 = torch.where(g_cnt > 256.0, g_mean, self.i0_fb.to(device=dev, dtype=torch.float32)).clamp(
                0.48, 0.96
            )
        gamma_sl = self.gamma_sl.to(device=dev, dtype=torch.float32)
        tr = x01 / i0
        tr_pos = F.softplus(tr - 0.01, beta=25.0) + 0.01
        od_raw = -torch.log10(((tr_pos + gamma_sl) / (1.0 + gamma_sl)).clamp_min(1e-3))
        od_sl = F.softplus(od_raw, beta=20.0)
        c_he = torch.einsum("bchw,ck->bkhw", od_sl, self.pinv.to(device=dev, dtype=torch.float32)).clamp_min(0.0)
        od_norm = torch.sqrt(od_sl.pow(2).sum(dim=1, keepdim=True) + 1e-8)
        return c_he[:, 0:1], c_he[:, 1:2], od_norm

    def _extract_cohort_targets(
        self, c_h: torch.Tensor, c_e: torch.Tensor, od_norm: torch.Tensor, m_tis: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # 7x7 binary erosion guarantees 7x7 DoG & 3x3 Hessian stencils never read any glass pixel
        mt_bin = (m_tis.detach().float() > 0.5).float()
        mt_in = (1.0 - F.max_pool2d(1.0 - mt_bin, 7, stride=1, padding=3)).clamp(0.0, 1.0)
        sel = mt_in > 0.5
        if int(sel.sum().item()) < self.min_tissue_px:
            return None
        fold_od = self._band_mean(od_norm[sel], 0.96, 0.995).clamp_min(0.40)
        ce_pure = F.relu(c_e - 1.6 * c_h)
        eos_tail = self._band_mean(ce_pure[sel], 0.92, 0.99).clamp_min(0.05)

        dog_k = self.dog_k.to(device=c_h.device, dtype=torch.float32)
        dog_h = F.conv2d(F.pad(c_h, (3, 3, 3, 3), mode="reflect"), dog_k).abs()
        nuc_thr = self._band_mean(c_h.detach()[sel], 0.72, 0.78).detach()
        nuc_sel = sel & (c_h.detach() > nuc_thr)
        if int(nuc_sel.sum().item()) < 64:
            nuc_sel = sel
        clock_dog = torch.sqrt(dog_h[nuc_sel].pow(2).mean() + 1e-8)
        return fold_od, eos_tail, clock_dog

    def update_real_stats(
        self, real_b: torch.Tensor, m_tis_real: torch.Tensor, m_glass_real: torch.Tensor
    ) -> bool:
        """Update detached real-H&E EMA targets (callable during D burn-in or full step)."""
        dev = real_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
            rh, re_c, rod = self._unmix_straylight(real_b.detach(), m_glass_real)
            r_tgt = self._extract_cohort_targets(rh, re_c, rod, m_tis_real)
            if r_tgt is None:
                return False
            rf, re_t, rc = r_tgt
            if not bool(self.initialized.item()):
                self.ema_fold_od.copy_(rf)
                self.ema_eos_tail.copy_(re_t)
                self.ema_clock_dog.copy_(rc)
                self.initialized.fill_(True)
            else:
                d = self.ema_decay
                self.ema_fold_od.mul_(d).add_(rf * (1.0 - d))
                self.ema_eos_tail.mul_(d).add_(re_t * (1.0 - d))
                self.ema_clock_dog.mul_(d).add_(rc * (1.0 - d))
            return True

    def forward(
        self,
        tho_m11: torch.Tensor,
        fake_b: torch.Tensor,
        real_b: Optional[torch.Tensor],
        m_tis_fake: torch.Tensor,
        m_glass_fake: torch.Tensor,
        m_tis_real: Optional[torch.Tensor] = None,
        m_glass_real: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = fake_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        if real_b is not None and m_tis_real is not None and m_glass_real is not None:
            self.update_real_stats(real_b, m_tis_real, m_glass_real)
        if not bool(self.initialized.item()):
            return torch.zeros((), device=dev, dtype=torch.float32), {}

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            fh, fe, fod = self._unmix_straylight(fake_b, m_glass_fake)
            f_tgt = self._extract_cohort_targets(fh, fe, fod, m_tis_fake)
            if f_tgt is None:
                return torch.zeros((), device=dev, dtype=torch.float32), {}
            ffold, feos, fclock = f_tgt
            mt_in = (
                1.0 - F.max_pool2d(1.0 - (m_tis_fake.detach().float() > 0.5).float(), 7, stride=1, padding=3)
            ).clamp(0.0, 1.0)

            # 1) Stray-light tissue-fold ceiling + intra-fold Eosin share guard
            cap = torch.clamp(self.ema_fold_od * 1.03, min=1.18)
            fold_mask = (mt_in > 0.5) & (fod.detach() > self.ema_fold_od * 0.90)
            loss_fold = F.relu(ffold - cap).pow(2) + (F.relu(fod - cap).pow(2) * mt_in).sum() / mt_in.sum().clamp_min(
                1.0
            )
            if int(fold_mask.sum().item()) >= 32:
                e_share = fe[fold_mask] / (fh[fold_mask] + fe[fold_mask] + 1e-4)
                loss_fold = loss_fold + 0.5 * F.relu(0.26 - e_share.mean())

            # 2) Intra-epithelial goblet mucin vacuole clearing (strictly inside tissue hull, 0 glass touch;
            #    excludes bright yellow-green Mie glare spots in dry THÔ so glare is never rewarded as vacuole)
            with torch.no_grad():
                tho_in = tho_m11.detach().float()
                if tho_in.shape[-2:] != fake_b.shape[-2:]:
                    tho_in = F.interpolate(tho_in, size=fake_b.shape[-2:], mode="bilinear", align_corners=False)
                tho01 = (tho_in.clamp(-1.0, 1.0) + 1.0) * 0.5
                l_tho = 0.299 * tho01[:, 0:1] + 0.587 * tho01[:, 1:2] + 0.114 * tho01[:, 2:3]
                l_loc = F.avg_pool2d(F.pad(l_tho, (15, 15, 15, 15), mode="reflect"), 31, stride=1)
                hull_in = 1.0 - F.max_pool2d(m_glass_fake.detach().float(), 21, stride=1, padding=10)
                od_ring = F.avg_pool2d(F.pad(fod.detach(), (4, 4, 4, 4), mode="reflect"), 9, stride=1)
                not_mie_glare = (l_tho < 0.86) & ((tho01[:, 1:2] - tho01[:, 2:3]) < 0.14)
                m_vac = (
                    (hull_in > 0.85)
                    & ((l_tho - l_loc) > 0.055)
                    & (od_ring > 0.18)
                    & (fod.detach() < 0.32)
                    & not_mie_glare
                ).float()
            loss_goblet = (
                (F.relu(fe - self.eps_goblet_e) + 0.5 * F.relu(fh - self.eps_goblet_h)) * m_vac
            ).sum() / (m_vac.sum() + 32.0)

            # 3) Eosinophilic granule / Paneth / RBC pure-Eosin upper-tail preservation
            dz = self.deadzone
            loss_eos = F.relu((torch.log(feos + 1e-4) - torch.log(self.ema_eos_tail + 1e-4)).abs() - dz)

            # 4) Plasma-cell clock-face radial heterochromatin DoG + 2D Hessian isotropic blobness
            loss_clock = F.relu((torch.log(fclock + 1e-5) - torch.log(self.ema_clock_dog + 1e-5)).abs() - dz)
            hess_k = self.hess_k.to(device=dev, dtype=torch.float32)
            hess = F.conv2d(F.pad(fh, (1, 1, 1, 1), mode="reflect"), hess_k)
            hxx, hyy, hxy = hess[:, 0:1], hess[:, 1:2], hess[:, 2:3]
            peak_mask = ((hxx.detach() + hyy.detach()) < -0.04).float() * mt_in
            det_h = hxx * hyy - hxy.pow(2)
            loss_blob = (F.relu(-det_h) * peak_mask).sum() / (peak_mask.sum() + 32.0)

            # 5) Passive Beer-Lambert Mie glare & yellow-green rim guard (strictly inside mt_in, 0 glass grad):
            #    - Passive brightfield tissue cannot exceed incident condenser illumination I_0 (+0.05 tol)
            #    - Both H & E absorb Green strongly -> lamp-normalized T_G <= max(T_R, T_B) + 0.05, and bright
            #      yellow-green rims (min(T_R, T_G) > 0.92 & min(T_R, T_G) - T_B > 0.14) are unphysical (RBC-safe).
            x01_f = (fake_b.float() + 1.0) * 0.5
            with torch.no_grad():
                mg_f = (m_glass_fake.detach().float() > 0.5).float()
                g_cnt_f = mg_f.sum(dim=(2, 3), keepdim=True)
                g_mean_f = (x01_f.detach().clamp(0.0, 1.0) * mg_f).sum(dim=(2, 3), keepdim=True) / g_cnt_f.clamp_min(1.0)
                i0_det = torch.where(
                    g_cnt_f > 256.0, g_mean_f, self.i0_fb.to(device=dev, dtype=torch.float32)
                ).clamp(0.48, 0.96)
                dense_ceil = 0.86 if self.mag == "4X" else 0.96
                ceil_max = 0.92 if self.mag == "4X" else 0.99
                i0_ceil = torch.where(
                    g_cnt_f > 256.0,
                    (g_mean_f + 0.05).clamp(min=0.72, max=ceil_max),
                    torch.full_like(i0_det, dense_ceil),
                )
            ex_hi = F.relu(x01_f - i0_ceil)
            tr_f = x01_f / i0_det
            tr_r, tr_g, tr_b = tr_f[:, 0:1], tr_f[:, 1:2], tr_f[:, 2:3]
            ex_green = F.relu(tr_g - torch.maximum(tr_r, tr_b) - 0.05)
            bright_gate = (torch.minimum(tr_r, tr_g).detach() > 0.92).float()
            ex_yg = F.relu(torch.minimum(tr_r, tr_g) - tr_b - 0.14) * bright_gate
            glare_map = (
                (ex_hi + 2.0 * ex_hi.pow(2)).mean(dim=1, keepdim=True)
                + 1.5 * (ex_green + 2.0 * ex_green.pow(2))
                + 1.0 * (ex_yg + 2.0 * ex_yg.pow(2))
            )
            mt_denom = mt_in.sum().clamp_min(1.0)
            loss_glare = (glare_map * mt_in).sum() / mt_denom
            glare_frac = float(
                (
                    (
                        (
                            (ex_hi.detach().amax(dim=1, keepdim=True) > 0.0)
                            | (ex_green.detach() > 0.0)
                            | (ex_yg.detach() > 0.0)
                        ).float()
                        * mt_in
                    ).sum()
                    / mt_denom
                ).item()
            )

            total = (
                1.2 * loss_fold
                + 0.8 * loss_goblet
                + 0.6 * loss_eos
                + 0.8 * loss_clock
                + 0.5 * loss_blob
                + 6.0 * loss_glare
            )
            return total, {
                "gi_fold_ratio": float((ffold / self.ema_fold_od.clamp_min(1e-4)).detach().item()),
                "gi_eos_ratio": float((feos / self.ema_eos_tail.clamp_min(1e-4)).detach().item()),
                "gi_clock_ratio": float((fclock / self.ema_clock_dog.clamp_min(1e-5)).detach().item()),
                "gi_vac_px": float(m_vac.sum().item()),
                "gi_glare_frac": glare_frac,
            }


def tail_squirrel_od_loss(
    pred_m11: torch.Tensor,
    ref_m11: torch.Tensor,
    lr_hw: Tuple[int, int],
    *,
    m_tissue: Optional[torch.Tensor] = None,
    m_glass: Optional[torch.Tensor] = None,
    mag: str = "10X",
    top_frac: float = 0.02,
    sigma_px: float = 1.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Differentiable Top-2% Tail-SQUIRREL OD error + ``(1 - RSP_OD)`` passband anti-hallucination loss.

    Concentrates ``~50x`` gradient onto localized ``6x6 px`` hallucinated nuclei or broken thin
    muscularis strands in the 4X OTF passband (``CARBON_NBLM_CROSS_NA_AND_10X_V5.md`` §1.3 Layer 2).
    Runs strictly in FP32 outside autocast.
    """
    dev = pred_m11.device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    lh, lw = max(4, int(lr_hw[0])), max(4, int(lr_hw[1]))

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p01 = (pred_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        r01 = (ref_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5

        sig = float(sigma_px)
        if sig > 1e-3:
            rad = max(1, int(math.ceil(sig * 2.5)))
            coords = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
            g1 = torch.exp(-0.5 * (coords / sig) ** 2)
            g1 = g1 / g1.sum()
            kh = g1.view(1, 1, 1, -1).expand(3, 1, 1, -1)
            kv = g1.view(1, 1, -1, 1).expand(3, 1, -1, 1)

            def _blur(x: torch.Tensor) -> torch.Tensor:
                xh = F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="replicate"), kh, groups=3)
                return F.conv2d(F.pad(xh, (0, 0, rad, rad), mode="replicate"), kv, groups=3)

            p_lp = _blur(p01)
            r_lp = _blur(r01)
        else:
            p_lp, r_lp = p01, r01

        p_lr = F.interpolate(p_lp, size=(lh, lw), mode="area")
        r_lr = F.interpolate(r_lp, size=(lh, lw), mode="area")

        with torch.no_grad():
            i0_fb_vals = [0.617, 0.629, 0.623] if str(mag).upper() == "4X" else [0.706, 0.718, 0.706]
            i0_fb = torch.tensor(i0_fb_vals, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            if m_glass is not None:
                mg_lr = (F.interpolate(m_glass.detach().float(), size=(lh, lw), mode="area") > 0.5).float()
                g_cnt = mg_lr.sum(dim=(2, 3), keepdim=True)
                g_mean = (r_lr * mg_lr).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
                i0 = torch.where(g_cnt > 32.0, g_mean, i0_fb).clamp(0.48, 0.96)
            else:
                i0 = i0_fb

        delta = 0.05
        od_p = F.softplus(-torch.log10((p_lr + delta) / (i0 + delta)), beta=25.0)
        od_r = F.softplus(-torch.log10((r_lr + delta) / (i0 + delta)), beta=25.0)
        err_map = torch.sqrt((od_p - od_r).pow(2).sum(dim=1, keepdim=True) + 1e-8)

        if m_tissue is not None:
            mt_lr = F.interpolate(m_tissue.detach().float(), size=(lh, lw), mode="area") > 0.25
            if int(mt_lr.sum().item()) >= 32:
                vals = err_map[mt_lr]
                vp = od_p.norm(dim=1, keepdim=True)[mt_lr]
                vr = od_r.norm(dim=1, keepdim=True)[mt_lr]
            else:
                return torch.zeros((), device=dev, dtype=torch.float32), {"sq_tail_od": 0.0, "sq_rsp": 1.0}
        else:
            vals = err_map.reshape(-1)
            vp = od_p.norm(dim=1).reshape(-1)
            vr = od_r.norm(dim=1).reshape(-1)

        k = max(8, min(int(vals.numel()), int(round(float(top_frac) * int(vals.numel())))))
        tail_vals = torch.topk(vals, k=k, largest=True, sorted=False).values
        tail_mse = tail_vals.pow(2).mean()

        vp_c = vp - vp.mean()
        vr_c = vr - vr.mean()
        denom = torch.sqrt(vp_c.pow(2).sum() * vr_c.pow(2).sum() + 1e-8)
        rsp = ((vp_c * vr_c).sum() / denom).clamp(-1.0, 1.0)
        loss = tail_mse + 0.5 * (1.0 - rsp)
        return loss, {
            "sq_tail_od": float(tail_vals.mean().detach().item()),
            "sq_rsp": float(rsp.detach().item()),
        }



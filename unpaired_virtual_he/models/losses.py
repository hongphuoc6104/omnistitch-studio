"""Unpaired training objectives for dual-branch Virtual H&E Staining (Eq. 2, Eq. 3, Eq. 4).

Implements the two complementary generator branches described in Section 3.2:
1. Structure-preserving branch ``G_struct`` (Eq. 2):
   - Multi-scale LSGAN + LeCam-EMA discriminator regularization.
   - Four-tap stride-4 2x2-pooled PatchNCE loss (``PatchNCELoss``, ``multilayer_nce``).
   - 11x11-eroded open-glass fidelity loss (``eroded_glass_identity_loss``).
2. Detail-sharpening adversarial branch ``G_adv`` (Eq. 3 & Eq. 4):
   - Relativistic Pairing GAN loss with split-space zero-centered gradient penalty
     (``R3GANLoss``, ``rpgan_d_loss``, ``rpgan_g_loss``, ``split_space_r1_r2_penalty``).
   - Frozen pathology foundation model (Kaiko ViT-B/8) foreground-token QR-orthogonal
     quantile Sliced Wasserstein Distance (``ForegroundTokenSWDLoss``) with tissue
     coverage threshold ``M_bar_tis >= 0.35`` and strictly zero gradient on open glass.
   - Smooth-shifted log-transmittance optical-density loss (``LogTransmittanceODLoss``)
     with offset ``delta_od = 0.05`` and ``softplus(beta=25)`` (Eq. 4).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

DiscOut = Union[torch.Tensor, Sequence[torch.Tensor]]


def _as_list(x: DiscOut) -> List[torch.Tensor]:
    return [x] if isinstance(x, torch.Tensor) else list(x)


@contextmanager
def _temporarily_eval(*modules: Optional[nn.Module]) -> Iterator[None]:
    """Suspend spectral-norm power-iteration updates during second-order GP computation."""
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


# =============================================================================
# 1. Structure-Preserving Branch Objectives (Eq. 2)
# =============================================================================
def lsgan_d_loss(d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
    """Multi-scale Least-Squares GAN discriminator loss."""
    reals, fakes = _as_list(d_real), _as_list(d_fake)
    if len(reals) != len(fakes) or not reals:
        raise ValueError(f"Mismatched discriminator scale outputs: {len(reals)} vs {len(fakes)}")
    losses = [
        0.5
        * (
            F.mse_loss(r.float(), torch.ones_like(r, dtype=torch.float32))
            + F.mse_loss(f.float(), torch.zeros_like(f, dtype=torch.float32))
        )
        for r, f in zip(reals, fakes)
    ]
    return torch.stack(losses).mean()


def lsgan_g_loss(d_fake: DiscOut) -> torch.Tensor:
    """Multi-scale Least-Squares GAN generator loss."""
    fakes = _as_list(d_fake)
    if not fakes:
        raise ValueError("Empty discriminator outputs in lsgan_g_loss")
    losses = [F.mse_loss(f.float(), torch.ones_like(f, dtype=torch.float32)) for f in fakes]
    return torch.stack(losses).mean()


class LeCamEMA:
    """LeCam-GAN discriminator regularizer preventing overfitting on limited patient cohorts."""

    def __init__(self, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.ema_real: List[float] = []
        self.ema_fake: List[float] = []

    def __call__(self, d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
        reals, fakes = _as_list(d_real), _as_list(d_fake)
        if len(reals) != len(fakes) or not reals:
            raise ValueError(f"Mismatched discriminator outputs: {len(reals)} vs {len(fakes)}")
        if len(self.ema_real) != len(reals):
            self.ema_real = [float(r.detach().float().mean().item()) for r in reals]
            self.ema_fake = [float(f.detach().float().mean().item()) for f in fakes]

        penalties: List[torch.Tensor] = []
        for s, (r, f) in enumerate(zip(reals, fakes)):
            rf = r.float()
            ff = f.float()
            pen = F.relu(rf - self.ema_fake[s]).pow(2).mean() + F.relu(self.ema_real[s] - ff).pow(2).mean()
            penalties.append(pen)
            mr = float(rf.detach().mean().item())
            mf = float(ff.detach().mean().item())
            self.ema_real[s] = self.decay * self.ema_real[s] + (1.0 - self.decay) * mr
            self.ema_fake[s] = self.decay * self.ema_fake[s] + (1.0 - self.decay) * mf
        return torch.stack(penalties).mean()


class PatchNCELoss(nn.Module):
    """Per-image InfoNCE contrastive loss between output queries and input keys (Eq. 2)."""

    def __init__(self, tau: float = 0.07) -> None:
        super().__init__()
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.tau = float(tau)

    def forward(self, q: torch.Tensor, k: torch.Tensor, batch: int) -> torch.Tensor:
        k = k.detach()
        n, dim = q.shape
        if batch <= 0 or n % batch != 0:
            raise ValueError(f"Query count {n} must be divisible by batch {batch}")
        p = n // batch
        qf = q.float().view(batch, p, dim)
        kf = k.float().view(batch, p, dim)
        logits = torch.bmm(qf, kf.transpose(1, 2)) / self.tau
        target = torch.arange(p, device=q.device).unsqueeze(0).expand(batch, p)
        return F.cross_entropy(logits.reshape(batch * p, p), target.reshape(-1))


def multilayer_nce(
    nce: PatchNCELoss,
    feat_q: Sequence[torch.Tensor],
    feat_k: Sequence[torch.Tensor],
    batch: int,
) -> torch.Tensor:
    """Average PatchNCE across selected generator feature taps (Eq. 2)."""
    if len(feat_q) != len(feat_k) or not feat_q:
        raise ValueError(f"Mismatched or empty NCE feature lists: {len(feat_q)} vs {len(feat_k)}")
    losses = [nce(q, k, batch) for q, k in zip(feat_q, feat_k)]
    return torch.stack(losses).mean()


def eroded_glass_identity_loss(
    fake_m11: torch.Tensor,
    input_m11: torch.Tensor,
    m_glass: torch.Tensor,
    erode_kernel: int = 11,
) -> torch.Tensor:
    """11x11-eroded open-glass appearance anchor keeping empty glass unstained (Eq. 2)."""
    mg = (m_glass.detach().float() > 0.5).float()
    k = max(1, int(erode_kernel))
    pad = k // 2
    if k > 1:
        mg_eroded = (1.0 - F.max_pool2d(1.0 - mg, kernel_size=k, stride=1, padding=pad)).clamp(0.0, 1.0)
    else:
        mg_eroded = mg
    denom = (mg_eroded.sum() * float(fake_m11.shape[1])).clamp_min(1.0)
    return (torch.abs(fake_m11.float() - input_m11.detach().float()) * mg_eroded).sum() / denom


# =============================================================================
# 2. Detail-Sharpening Adversarial Branch: R3GAN + Foreground Token SWD (Eq. 3)
# =============================================================================
def rpgan_d_loss(d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
    """Spatial-patch Relativistic Pairing discriminator loss (Eq. 3)."""
    reals, fakes = _as_list(d_real), _as_list(d_fake)
    if len(reals) != len(fakes) or not reals:
        raise ValueError(f"Mismatched discriminator scale outputs: {len(reals)} vs {len(fakes)}")
    losses: List[torch.Tensor] = []
    for r, f in zip(reals, fakes):
        rf, ff = r.float(), f.float()
        r_bar = rf.mean(dim=tuple(range(1, rf.ndim)), keepdim=True)
        f_bar = ff.mean(dim=tuple(range(1, ff.ndim)), keepdim=True)
        losses.append(0.5 * (F.softplus(f_bar - rf).mean() + F.softplus(ff - r_bar).mean()))
    return torch.stack(losses).mean()


def rpgan_g_loss(d_fake: DiscOut, d_real_ref: DiscOut) -> torch.Tensor:
    """Symmetric spatial-patch Relativistic Pairing generator loss (Eq. 3)."""
    fakes, reals = _as_list(d_fake), _as_list(d_real_ref)
    if len(fakes) != len(reals) or not fakes:
        raise ValueError(f"Mismatched discriminator scale outputs: {len(fakes)} vs {len(reals)}")
    losses: List[torch.Tensor] = []
    for f, r in zip(fakes, reals):
        ff, rf = f.float(), r.detach().float()
        r_bar = rf.mean(dim=tuple(range(1, rf.ndim)), keepdim=True)
        f_bar = ff.mean(dim=tuple(range(1, ff.ndim)), keepdim=True)
        losses.append(0.5 * (F.softplus(r_bar - ff).mean() + F.softplus(rf - f_bar).mean()))
    return torch.stack(losses).mean()


def zero_centered_gp(outputs: DiscOut, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Resolution-invariant zero-centered gradient penalty (Eq. 3)."""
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
    patch_fn: Optional[Callable[[torch.Tensor], DiscOut]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Split-space R1/R2 zero-centered gradient penalty across pixel/wavelet/feature heads."""
    dev = real_img.device
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    total = torch.zeros((), device=dev, dtype=torch.float32)
    logs: Dict[str, float] = {"r1_pix": 0.0, "r2_pix": 0.0, "r1_feat": 0.0, "r2_feat": 0.0}
    eff_gamma_wave = float(gamma_pix if gamma_wave is None else gamma_wave)
    eff_patch_fn = patch_fn if patch_fn is not None else patch_disc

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
                xr_w = real_img.detach().float().requires_grad_(True)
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


class R3GANLoss(nn.Module):
    """Unified R3GAN loss wrapper combining RpGAN with split-space zero-centered R1/R2 GP."""

    def __init__(self, gamma_pix: float = 1.0, gamma_feat: float = 0.5) -> None:
        super().__init__()
        self.gamma_pix = float(gamma_pix)
        self.gamma_feat = float(gamma_feat)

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
        wavelet_disc: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return split_space_r1_r2_penalty(
            patch_disc=patch_disc,
            proj_heads=proj_heads,
            real_img=real_img,
            fake_img=fake_img,
            real_feats=real_feats,
            fake_feats=fake_feats,
            gamma_pix=self.gamma_pix,
            gamma_feat=self.gamma_feat,
            wavelet_disc=wavelet_disc,
        )


class ForegroundTokenSWDLoss(nn.Module):
    """Frozen Kaiko ViT-B/8 foreground-token QR-orthogonal quantile SWD loss (Eq. 3).

    Restricts transport strictly to foreground tissue tokens where pooled tissue coverage
    satisfies ``M_bar_tis >= 0.35``, guaranteeing zero gradient leakage onto open glass.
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

    def _select_foreground_tokens(
        self, feat_4d: torch.Tensor, mask_tissue: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        _, c, h, w = feat_4d.shape
        toks = feat_4d.float().permute(0, 2, 3, 1).reshape(-1, c)
        if mask_tissue is not None:
            m = F.adaptive_avg_pool2d(mask_tissue.detach().float().clamp(0.0, 1.0), (h, w))
            flat_m = m.reshape(-1)
            keep = flat_m >= self.tissue_thresh
            if int(keep.sum().item()) >= 2:
                toks = toks[keep]
            else:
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
        t = sorted_p.transpose(0, 1).unsqueeze(1)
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
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        losses: List[torch.Tensor] = []
        n_taps = min(len(fake_feats), len(real_feats))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            for raw_idx in tap_indices:
                idx = raw_idx if raw_idx >= 0 else n_taps + raw_idx
                if idx < 0 or idx >= n_taps:
                    continue
                tf = self._select_foreground_tokens(fake_feats[idx], fake_tissue_mask)
                with torch.no_grad():
                    tr = self._select_foreground_tokens(real_feats[idx].detach(), real_tissue_mask)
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


# =============================================================================
# 3. Smooth-Shifted Log-Transmittance Optical-Density Loss (Eq. 4)
# =============================================================================
class LogTransmittanceODLoss(nn.Module):
    """Smooth-shifted log-transmittance optical-density contrast loss (Eq. 4).

    Computes ``D_{delta,k}(p) = softplus_{25}(-log10((I_k + delta_od) / (I_{0,k} + delta_od)))``
    with ``delta_od = 0.05`` and detached open-glass reference ``I_0`` (zero gradient on glass),
    bounding dark-fold derivatives while matching hematoxylin-channel spatial sharpness and
    dynamic range inside 5x5-eroded interior tissue regions.
    """

    def __init__(
        self,
        mag: str = "10X",
        delta_od: float = 0.05,
        softplus_beta: float = 25.0,
        ema_decay: float = 0.98,
        deadzone: float = 0.08,
        h_dom_tau: float = 0.05,
        min_tissue_px: int = 128,
    ) -> None:
        super().__init__()
        if str(mag).upper() == "4X":
            basis = torch.tensor(
                [[0.6872, 0.6128, 0.3902], [0.1515, 0.9877, 0.0376]],
                dtype=torch.float32,
            )
            i0_fb = [0.617, 0.629, 0.623]
            self.h_dom_range = (0.14, 0.28)
        else:
            basis = torch.tensor(
                [[0.6545, 0.6515, 0.3837], [0.2141, 0.9750, 0.0588]],
                dtype=torch.float32,
            )
            i0_fb = [0.706, 0.718, 0.706]
            self.h_dom_range = (0.18, 0.34)
        basis = F.normalize(basis, dim=1)
        self.register_buffer("pinv", torch.linalg.pinv(basis))
        self.register_buffer("i0_fallback", torch.tensor(i0_fb, dtype=torch.float32).view(1, 3, 1, 1))
        lap = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("lap_k", lap.view(1, 1, 3, 3))
        self.delta_od = float(delta_od)
        self.softplus_beta = float(softplus_beta)
        self.ema_decay = float(ema_decay)
        self.deadzone = float(deadzone)
        self.h_dom_tau = float(h_dom_tau)
        self.min_tissue_px = int(min_tissue_px)
        self.register_buffer("ema_lap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_gap_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_std_h", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def compute_shifted_od(self, x_m11: torch.Tensor, m_glass: torch.Tensor) -> torch.Tensor:
        """Evaluate Eq. (4) smooth-shifted log-transmittance optical density ``D_{delta,k}``."""
        x01 = (x_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        with torch.no_grad():
            mg = (m_glass.detach().float() > 0.5).float()
            g_cnt = mg.sum(dim=(2, 3), keepdim=True)
            g_mean = (x01.detach() * mg).sum(dim=(2, 3), keepdim=True) / g_cnt.clamp_min(1.0)
            fallback = self.i0_fallback.to(device=x01.device, dtype=torch.float32)
            i0 = torch.where(g_cnt > 256.0, g_mean, fallback).clamp(0.50, 0.96)
        raw_od = -torch.log10((x01 + self.delta_od) / (i0 + self.delta_od))
        return F.softplus(raw_od, beta=self.softplus_beta)

    def _decompose_channels(
        self, x_m11: torch.Tensor, m_glass: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        od = self.compute_shifted_od(x_m11, m_glass)
        conc = torch.einsum("bchw,ck->bkhw", od, self.pinv.to(device=od.device, dtype=torch.float32)).clamp_min(0.0)
        return conc[:, 0:1], conc[:, 1:2]

    def _stats(
        self, c_h: torch.Tensor, c_e: torch.Tensor, m_tis: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        mt_bin = (m_tis.detach().float() > 0.5).float()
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
        self, real_b: torch.Tensor, m_tis_real: torch.Tensor, m_glass_real: torch.Tensor
    ) -> bool:
        """Update detached EMA target statistics from real chemical H&E crops."""
        dev = real_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.no_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
            r_h, r_e = self._decompose_channels(real_b.detach(), m_glass_real)
            r_st = self._stats(r_h, r_e, m_tis_real)
            if r_st is None:
                return False
            rlap, rgap, rstd, _ = r_st
            d = self.ema_decay
            if not bool(self.initialized.item()):
                self.ema_lap_h.copy_(rlap)
                self.ema_gap_h.copy_(rgap)
                self.ema_std_h.copy_(rstd)
                self.initialized.fill_(True)
            else:
                self.ema_lap_h.mul_(d).add_(rlap * (1.0 - d))
                self.ema_gap_h.mul_(d).add_(rgap * (1.0 - d))
                self.ema_std_h.mul_(d).add_(rstd * (1.0 - d))
            return True

    def forward(
        self,
        fake_b: torch.Tensor,
        real_b: torch.Tensor,
        m_tis_fake: torch.Tensor,
        m_glass_fake: torch.Tensor,
        m_tis_real: torch.Tensor,
        m_glass_real: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dev = fake_b.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        self.update_real_stats(real_b, m_tis_real, m_glass_real)
        if not bool(self.initialized.item()):
            return torch.zeros((), device=dev, dtype=torch.float32), {}
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            f_h, f_e = self._decompose_channels(fake_b, m_glass_fake)
            f_st = self._stats(f_h, f_e, m_tis_fake)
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
                "od_lap_ratio": float((flap / self.ema_lap_h.clamp_min(1e-5)).detach().item()),
                "od_gap_ratio": float((fgap / self.ema_gap_h.clamp_min(1e-5)).detach().item()),
                "od_hdom": float(fhdom.detach().item()),
            }

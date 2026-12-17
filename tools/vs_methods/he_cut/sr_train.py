"""Teacher-Paired 2.5x Optical Super-Resolution Virtual Staining Trainer (4X THÔ -> 10X H&E).

Implements ``docs_nckh/research/he_cut/SR_4X_TO_10X_DESIGN.md`` §3.2:
- ``SRPairedBankDataset`` reading same-slide isotopic memmaps ``(x4x [160^2], y10x_he [400^2],
  m_tissue [400^2], m_glass [400^2])`` with synchronized D4 geometric augmentations and
  THÔ-only exposure gain jitter (never altering target H&E colors).
- 6-term objective (strictly Anti-Goodhart: zero Phikon-v2 / Inception-v3 in any loss):
  1. Tissue-weighted Teacher-Paired L1 (``lambda_l1=2.0``, ``alpha_t=1.0``)
  2. Multi-scale Sobel Gradient + Laplacian structure loss (``lambda_grad=0.5``, scales ``1,2,4``)
  3. Optional VGG16-DISTS structure+texture loss (``lambda_dists=0.5``; graceful offline skip)
  4. Dual-scale ``kaiko_vitb8`` Projected/Combined Discriminator + ``LeCamEMA`` (``lambda_adv=0.5``,
     ``lambda_lecam=0.1``) anchored against 50% Real 10X H&E + 50% Teacher 10X H&E
  5. Low-Pass 4X Optical Downsample Consistency (``lambda_opt=1.0``, ``sigma=1.1 px_10x``)
  6. Eroded Masked Glass Loss (``lambda_glass=0.6``) preserving native gray glass & blocking dust bloom
- Warm-start from the locked 4X champion (``--init-4x-ckpt``) for fast 3,000–5,000 step convergence.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks

from .finetune import build_discriminator_param_groups
from .losses import LeCamEMA, lsgan_d_loss, lsgan_g_loss
from .patch_bank import crop_laplacian_var
from .proj_disc import build_discriminator
from .sr_net import DEFAULT_SR_SCALE, SUPPORTED_SR_ARCHS, build_sr_generator
from .train import _atomic_copy, _atomic_torch_save, _make_grad_scaler, _to_u8, ema_update


# ----------------------------------------------------------------------------- datasets
def _npy_shape(path: Path) -> Tuple[int, ...]:
    with path.open("rb") as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        elif ver == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
        else:
            shape, _, _ = np.lib.format._read_array_header(f, ver)
    return tuple(int(s) for s in shape)


class SRPairedBankDataset(Dataset):
    """Memmap-backed dataset of same-slide ``(x4x, y10x_he, m_tissue, m_glass)`` pairs."""

    def __init__(
        self,
        bank_dir: Union[str, Path],
        split: str = "train",
        augment: bool = True,
        tho_gain_range: Tuple[float, float] = (0.90, 1.12),
    ) -> None:
        self.root = Path(bank_dir)
        self.split = str(split)
        self.augment = bool(augment)
        self.tho_gain_range = (float(tho_gain_range[0]), float(tho_gain_range[1]))

        self.p_x4 = self.root / f"{split}_sr_x4x.npy"
        self.p_y10 = self.root / f"{split}_sr_y10x_he.npy"
        self.p_mt = self.root / f"{split}_sr_m_tissue.npy"
        self.p_mg = self.root / f"{split}_sr_m_glass.npy"
        if not self.p_x4.is_file() or not self.p_y10.is_file():
            raise FileNotFoundError(f"Missing SR pair bank files under {self.root} for split={split!r}")

        shp4 = _npy_shape(self.p_x4)
        shp10 = _npy_shape(self.p_y10)
        if shp4[0] != shp10[0]:
            raise ValueError(f"Mismatched SR bank counts: x4={shp4[0]} vs y10={shp10[0]}")
        self.n = int(shp4[0])
        self.has_masks = self.p_mt.is_file() and self.p_mg.is_file()

        self._x4: Optional[np.ndarray] = None
        self._y10: Optional[np.ndarray] = None
        self._mt: Optional[np.ndarray] = None
        self._mg: Optional[np.ndarray] = None

    def _open(self) -> None:
        if self._x4 is None:
            self._x4 = np.load(str(self.p_x4), mmap_mode="r")
            self._y10 = np.load(str(self.p_y10), mmap_mode="r")
            if self.has_masks:
                self._mt = np.load(str(self.p_mt), mmap_mode="r")
                self._mg = np.load(str(self.p_mg), mmap_mode="r")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._open()
        assert self._x4 is not None and self._y10 is not None
        i = int(idx) % self.n

        x4 = np.array(self._x4[i], dtype=np.uint8, copy=True)
        y10 = np.array(self._y10[i], dtype=np.uint8, copy=True)
        if self.has_masks and self._mt is not None and self._mg is not None:
            mt = np.array(self._mt[i], dtype=np.uint8, copy=True)
            mg = np.array(self._mg[i], dtype=np.uint8, copy=True)
        else:
            t_in = torch.from_numpy(x4.transpose(2, 0, 1)).float() / 255.0
            mg_t, mt_t = compute_adaptive_tissue_glass_masks(t_in)
            mg_t = F.interpolate(mg_t[None], size=y10.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            mt_t = F.interpolate(mt_t[None], size=y10.shape[:2], mode="bilinear", align_corners=False)[0, 0]
            mt = np.clip(mt_t.numpy() * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            mg = np.clip(mg_t.numpy() * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        if self.augment:
            k = random.randrange(4)
            if k:
                x4 = np.rot90(x4, k)
                y10 = np.rot90(y10, k)
                mt = np.rot90(mt, k)
                mg = np.rot90(mg, k)
            if random.random() < 0.5:
                x4 = np.ascontiguousarray(x4[:, ::-1])
                y10 = np.ascontiguousarray(y10[:, ::-1])
                mt = np.ascontiguousarray(mt[:, ::-1])
                mg = np.ascontiguousarray(mg[:, ::-1])
            if random.random() < 0.5:
                x4 = np.ascontiguousarray(x4[::-1, :])
                y10 = np.ascontiguousarray(y10[::-1, :])
                mt = np.ascontiguousarray(mt[::-1, :])
                mg = np.ascontiguousarray(mg[::-1, :])

        x4_01 = torch.from_numpy(np.ascontiguousarray(x4)).permute(2, 0, 1).float() / 255.0
        if self.augment and self.tho_gain_range[1] > self.tho_gain_range[0]:
            gain = random.uniform(self.tho_gain_range[0], self.tho_gain_range[1])
            bias = random.uniform(-0.02, 0.02)
            x4_01 = (x4_01 * gain + bias).clamp(0.0, 1.0)
        x4_m11 = x4_01 * 2.0 - 1.0

        y10_m11 = torch.from_numpy(np.ascontiguousarray(y10)).permute(2, 0, 1).float() / 127.5 - 1.0
        mt_01 = torch.from_numpy(np.ascontiguousarray(mt)).unsqueeze(0).float() / 255.0
        mg_01 = torch.from_numpy(np.ascontiguousarray(mg)).unsqueeze(0).float() / 255.0
        return {"x4": x4_m11, "y10": y10_m11, "m_tissue": mt_01, "m_glass": mg_01}


class Real10xHEBankDataset(Dataset):
    """Unpaired native Real 10X H&E memmap sampler (reads ``{split}_he.npy`` from patch_bank)."""

    def __init__(
        self,
        bank_dir: Union[str, Path],
        split: str = "train",
        target_hw: int = 400,
        he_native_only: bool = True,
    ) -> None:
        self.bank_dir = Path(bank_dir)
        self.path = self.bank_dir / f"{split}_he.npy"
        if not self.path.is_file():
            raise FileNotFoundError(f"Real 10X H&E bank not found: {self.path}")
        n_total = int(_npy_shape(self.path)[0])
        if n_total <= 0:
            raise ValueError(f"Real 10X H&E bank is empty: {self.path}")
        self.indices: Optional[np.ndarray] = None
        if he_native_only:
            flag_path = self.bank_dir / f"{split}_he_is_native.npy"
            if flag_path.is_file():
                flags = np.load(str(flag_path)).astype(bool)
                if flags.shape[0] == n_total and bool(flags.any()):
                    self.indices = np.flatnonzero(flags)
        self.n = int(len(self.indices)) if self.indices is not None else n_total
        self.target_hw = int(target_hw)
        self._arr: Optional[np.ndarray] = None

    def _open(self) -> None:
        if self._arr is None:
            self._arr = np.load(str(self.path), mmap_mode="r")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        self._open()
        assert self._arr is not None
        raw_idx = int(self.indices[int(idx) % self.n]) if self.indices is not None else (int(idx) % self.n)
        img = np.array(self._arr[raw_idx], dtype=np.uint8, copy=True)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 127.5 - 1.0
        s = self.target_hw
        # Crop or randomly split-pad each spatial axis independently (fixes OPUS-HIGH-01:
        # eliminates deterministic bottom/right mirror-edge shortcut & handles mixed (H, W) shapes).
        h, w = int(t.shape[-2]), int(t.shape[-1])
        if h > s:
            y0 = random.randint(0, h - s)
            t = t[:, y0 : y0 + s, :]
        elif h < s:
            pad_h = s - h
            pt = random.randint(0, pad_h)
            pb = pad_h - pt
            mode_h = "reflect" if max(pt, pb) < h else "replicate"
            t = F.pad(t.unsqueeze(0), (0, 0, pt, pb), mode=mode_h).squeeze(0)
        if w > s:
            x0 = random.randint(0, w - s)
            t = t[:, :, x0 : x0 + s]
        elif w < s:
            pad_w = s - w
            pl = random.randint(0, pad_w)
            pr = pad_w - pl
            mode_w = "reflect" if max(pl, pr) < w else "replicate"
            t = F.pad(t.unsqueeze(0), (pl, pr, 0, 0), mode=mode_w).squeeze(0)
        # Apply D4 rotation/flip AFTER crop/pad so pad boundaries are uniformly distributed across all 4 sides
        k = random.randrange(4)
        if k:
            t = torch.rot90(t, k, dims=(1, 2))
        if random.random() < 0.5:
            t = torch.flip(t, dims=(2,))
        return t.contiguous()


# ----------------------------------------------------------------------------- SR losses
def tissue_weighted_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
    alpha_t: float = 1.0,
) -> torch.Tensor:
    """Tissue-weighted Teacher-Paired L1 loss (weights tissue ``1 + alpha_t`` vs glass ``1``)."""
    diff = (pred.float() - target.float()).abs()
    if m_tissue is None or alpha_t <= 0.0:
        return diff.mean()
    w = 1.0 + float(alpha_t) * m_tissue.float().clamp(0.0, 1.0)
    if w.shape[-2:] != diff.shape[-2:]:
        w = F.interpolate(w, size=diff.shape[-2:], mode="bilinear", align_corners=False)
    denom = (w.sum() * float(diff.shape[1])).clamp_min(1.0)
    return (diff * w).sum() / denom


def shift_tolerant_patch_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
    alpha_t: float = 1.0,
    max_shift: int = 2,
    patch_k: int = 5,
    spatial_w: float = 0.0015,
) -> torch.Tensor:
    """Patch-coherent bilateral min-shift L1 (CoBi-Patch-L1) tolerant to +-max_shift px drift."""
    if int(max_shift) <= 0:
        return tissue_weighted_l1_loss(pred, target, m_tissue=m_tissue, alpha_t=alpha_t)
    p, t = pred.float(), target.detach().float()
    r, pad_k, h, w = int(max_shift), int(patch_k) // 2, int(p.shape[-2]), int(p.shape[-1])
    t_pad = F.pad(t, (r, r, r, r), mode="reflect")
    costs = [
        F.avg_pool2d(
            F.pad(
                (p - t_pad[..., r + dy : r + dy + h, r + dx : r + dx + w]).abs().mean(1, keepdim=True),
                (pad_k,) * 4,
                mode="reflect",
            ),
            kernel_size=int(patch_k),
            stride=1,
        )
        + float(spatial_w) * float(dy * dy + dx * dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
    ]
    min_cost = torch.stack(costs, dim=0).amin(dim=0)
    if m_tissue is None or alpha_t <= 0.0:
        return min_cost.mean()
    wt = 1.0 + float(alpha_t) * F.interpolate(
        m_tissue.float().clamp(0.0, 1.0), size=(h, w), mode="bilinear", align_corners=False
    )
    return (min_cost * wt).sum() / wt.sum().clamp_min(1.0)


def focal_log_fft_amp_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    win_size: int = 80,
    alpha: float = 1.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """Mean-normalized, nuclear-band-emphasized Local-STFT 2D Log-FFT amplitude loss.

    Explicitly disables autocast and casts to ``float32`` before ``torch.fft.rfft2`` to
    remain safe on non-pow2 window sizes (e.g. 80, 400). Replaces ``wf.amax()`` normalization
    with mean normalization + nuclear-band radial weighting so FFT gradient does not collapse.
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p, t = pred.float(), target.detach().float()
        _, c, h, w = p.shape
        ws = min(int(win_size), h, w)
        st = max(1, ws // 2)
        h1 = torch.hann_window(ws, periodic=False, device=p.device, dtype=torch.float32)
        w2 = (h1[:, None] * h1[None, :]).view(1, 1, ws, ws)
        pu = F.unfold(p, kernel_size=ws, stride=st).transpose(1, 2).reshape(-1, c, ws, ws) * w2
        tu = F.unfold(t, kernel_size=ws, stride=st).transpose(1, 2).reshape(-1, c, ws, ws) * w2
        pf, tf = torch.fft.rfft2(pu, norm="ortho"), torch.fft.rfft2(tu, norm="ortho")
        lp = torch.log1p(float(beta) * torch.sqrt(pf.real.pow(2) + pf.imag.pow(2) + 1e-8))
        lt = torch.log1p(float(beta) * torch.sqrt(tf.real.pow(2) + tf.imag.pow(2) + 1e-8))
        diff = (lp - lt).abs()

        # Radial emphasis: attenuate DC/LF (<0.06, owned by opt4x/L1), emphasize chromatin/HF (>=0.08)
        fy = torch.fft.fftfreq(ws, device=p.device, dtype=torch.float32)[:, None]
        fx = torch.fft.rfftfreq(ws, device=p.device, dtype=torch.float32)[None, :]
        fr = torch.sqrt(fy.pow(2) + fx.pow(2))
        band_w = torch.clamp((fr - 0.04) / 0.08, 0.15, 1.50).view(1, 1, ws, ws // 2 + 1)

        wf = diff.detach().pow(float(alpha)) * band_w
        wf = (wf / wf.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)).clamp(0.10, 4.00)
        return (wf * diff).mean()


def kaiko_patch_token_cobi_loss(
    disc: nn.Module,
    pred_m11: torch.Tensor,
    target_m11: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
    spatial_w: float = 0.08,
) -> torch.Tensor:
    """Shift-jittered, tissue-masked 3x3 token CoBi loss reusing frozen Kaiko-ViT-B/8 in D."""
    proj = getattr(disc, "proj_disc", disc if hasattr(disc, "encoder") else None)
    if proj is None:
        return torch.zeros((), device=pred_m11.device, dtype=torch.float32)
    h, w = int(pred_m11.shape[-2]), int(pred_m11.shape[-1])
    s = min(int(proj.input_size), h, w)
    y0 = int(torch.randint(0, max(1, h - s + 1), (1,)).item())
    x0 = int(torch.randint(0, max(1, w - s + 1), (1,)).item())
    mean = proj.mean.to(pred_m11.device, torch.float32)
    std = proj.std.to(pred_m11.device, torch.float32)
    p_crop = pred_m11[..., y0 : y0 + s, x0 : x0 + s].float().clamp(-1.0, 1.0)
    t_crop = target_m11.detach()[..., y0 : y0 + s, x0 : x0 + s].float().clamp(-1.0, 1.0)
    # Match encoder input_size when training crop < input_size (e.g. 160 in CPU smoke tests)
    if s != int(proj.input_size):
        p_crop = F.interpolate(p_crop, size=(int(proj.input_size), int(proj.input_size)), mode="bilinear", align_corners=False)
        t_crop = F.interpolate(t_crop, size=(int(proj.input_size), int(proj.input_size)), mode="bilinear", align_corners=False)
    fp_all = proj.encoder.forward_features(((p_crop + 1.0) * 0.5 - mean) / std)
    with torch.no_grad():
        ft_all = proj.encoder.forward_features(((t_crop + 1.0) * 0.5 - mean) / std)
    mc = (
        m_tissue.detach().float()[..., y0 : y0 + s, x0 : x0 + s]
        if m_tissue is not None
        else torch.ones_like(pred_m11[:, :1, y0 : y0 + s, x0 : x0 + s])
    )
    if m_tissue is not None and float(mc.mean().item()) < 0.02:
        return torch.zeros((), device=pred_m11.device, dtype=torch.float32)
    terms: List[torch.Tensor] = []
    for fp, ft in zip(fp_all[-2:], ft_all[-2:]):
        fp_n = F.normalize(fp.float(), dim=1)
        ft_p = F.pad(F.normalize(ft.float(), dim=1), (1, 1, 1, 1), mode="replicate")
        th, tw = int(fp_n.shape[-2]), int(fp_n.shape[-1])
        mt = F.adaptive_avg_pool2d(mc.clamp(0.0, 1.0), (th, tw)).clamp(0.05, 1.0)
        nb = [
            1.0 - (fp_n * ft_p[..., 1 + dy : 1 + dy + th, 1 + dx : 1 + dx + tw]).sum(1, keepdim=True)
            + float(spatial_w) * float(dy * dy + dx * dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
        terms.append((torch.stack(nb, dim=0).amin(dim=0) * mt).sum() / mt.sum().clamp_min(1.0))
    return torch.stack(terms).mean()


class MultiScaleGradLapLoss(nn.Module):
    """Multi-scale Sobel gradient + Laplacian structure loss (default coarse scales ``(2, 4)``)."""

    def __init__(self, scales: Sequence[int] = (2, 4), lap_weight: float = 0.25) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        self.lap_weight = float(lap_weight)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        ky = kx.t().contiguous()
        kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))
        self.register_buffer("kl", kl.view(1, 1, 3, 3))

    def _grad_lap(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = int(x.shape[1])
        xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(xp, self.kx.expand(c, 1, 3, 3), groups=c)
        gy = F.conv2d(xp, self.ky.expand(c, 1, 3, 3), groups=c)
        gl = F.conv2d(xp, self.kl.expand(c, 1, 3, 3), groups=c)
        return gx, gy, gl

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        losses: List[torch.Tensor] = []
        for s in self.scales:
            if s > 1:
                if p.shape[-2] < s * 4 or p.shape[-1] < s * 4:
                    continue
                ps = F.avg_pool2d(p, kernel_size=s, stride=s)
                ts = F.avg_pool2d(t, kernel_size=s, stride=s)
            else:
                ps, ts = p, t
            pgx, pgy, pgl = self._grad_lap(ps)
            tgx, tgy, tgl = self._grad_lap(ts)
            term = (pgx - tgx).abs().mean() + (pgy - tgy).abs().mean()
            if self.lap_weight > 0.0:
                term = term + self.lap_weight * (pgl - tgl).abs().mean()
            losses.append(term)
        return torch.stack(losses).mean()


class _L2Pool2d(nn.Module):
    """Anti-aliased L2-pooling (Hanning kernel) from DISTS (Ding et al., TPAMI 2020)."""

    def __init__(self, channels: int, filter_size: int = 5, stride: int = 2) -> None:
        super().__init__()
        self.stride = int(stride)
        self.pad = (filter_size - 1) // 2
        a = np.hanning(filter_size + 2)[1:-1].astype(np.float32)
        g = np.outer(a, a)
        g = g / float(g.sum())
        k = torch.from_numpy(g).view(1, 1, filter_size, filter_size).repeat(channels, 1, 1, 1)
        self.register_buffer("filt", k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x2 = F.pad(xf * xf, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        out = F.conv2d(x2, self.filt.to(device=xf.device, dtype=torch.float32), stride=self.stride, groups=xf.shape[1])
        return torch.sqrt(out.clamp_min(0.0) + 1e-12)


class VGGDistsLoss(nn.Module):
    """DISTS structure+texture perceptual loss on frozen VGG16 (strictly Anti-Goodhart).

    Gracefully sets ``self.enabled = False`` if torchvision VGG16 weights cannot be loaded
    offline, returning ``0.0`` without crashing training or CPU unit tests.
    """

    def __init__(self, load_weights: bool = True) -> None:
        super().__init__()
        self.enabled = False
        self.stages = nn.ModuleList()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if not load_weights:
            return
        try:
            from torchvision.models import VGG16_Weights, vgg16

            feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
            # Split VGG16 into 5 stages with anti-aliased L2 pooling replacing MaxPool2d
            slices = [(0, 4), (5, 9), (10, 16), (17, 23), (24, 30)]
            in_chs = [64, 128, 256, 512]
            for idx, (s, e) in enumerate(slices):
                seq: List[nn.Module] = []
                if idx > 0:
                    seq.append(_L2Pool2d(in_chs[idx - 1], filter_size=5, stride=2))
                for layer in list(feats)[s:e]:
                    seq.append(layer)
                self.stages.append(nn.Sequential(*seq))
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)
            self.enabled = True
        except Exception as exc:
            print(f"[sr_train] VGG16-DISTS weights unavailable ({exc}); relying on MS-Grad/Lap", flush=True)

    def _extract(self, x01: torch.Tensor) -> List[torch.Tensor]:
        h = (x01 - self.mean.to(x01.device, x01.dtype)) / self.std.to(x01.device, x01.dtype)
        outs = [x01]
        for st in self.stages:
            h = st(h)
            outs.append(h)
        return outs

    def forward(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        m_tissue: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros((), device=pred_m11.device, dtype=torch.float32)
        with torch.autocast(device_type=pred_m11.device.type, enabled=False):
            p01 = (pred_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
            t01 = (target_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
            fp = self._extract(p01)
            with torch.no_grad():
                ft = self._extract(t01)
            total = torch.zeros((), device=pred_m11.device, dtype=torch.float32)
            for idx, (a, b) in enumerate(zip(fp, ft)):
                a = a.float()
                b = b.float()
                if m_tissue is not None:
                    w = 1.0 + 2.0 * F.adaptive_avg_pool2d(m_tissue.detach().float().clamp(0.0, 1.0), a.shape[-2:])
                else:
                    w = torch.ones_like(a[:, :1])
                wn = w / w.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                mu_a = (a * wn).mean(dim=(2, 3), keepdim=True)
                mu_b = (b * wn).mean(dim=(2, 3), keepdim=True)
                va = ((a - mu_a).pow(2) * wn).mean(dim=(2, 3), keepdim=True)
                vb = ((b - mu_b).pow(2) * wn).mean(dim=(2, 3), keepdim=True)

                c1 = (0.01 * mu_b.detach().pow(2).mean() + 1e-3).clamp_min(1e-3)
                c2 = (0.01 * vb.detach().mean() + 1e-3).clamp_min(1e-3)
                sa = torch.sqrt(va + c2)
                sb = torch.sqrt(vb + c2)
                s_mu = (2.0 * mu_a * mu_b + c1) / (mu_a.pow(2) + mu_b.pow(2) + c1)
                s_var = (2.0 * sa * sb) / (va + vb + 2.0 * c2)
                s_tex = 0.5 * (s_mu + s_var)

                active = (vb.detach() > 1e-4).float()
                denom = active.sum().clamp_min(1.0)
                if idx < 2:
                    # stride=1 stages (raw RGB & relu1_2): texture-only, omit shift-fragile zero-lag cov
                    st = ((1.0 - s_tex) * active).sum() / denom
                else:
                    # Hanning L2Pool2d coarse stages (stride 2..16): texture + spatial structure cov
                    cov = ((a - mu_a) * (b - mu_b) * wn).mean(dim=(2, 3), keepdim=True)
                    s_str = (2.0 * cov + c2) / (va + vb + c2)
                    st = ((1.0 - 0.5 * (s_tex + s_str)) * active).sum() / denom
                total = total + st
            return total / float(len(fp))


class LowPassOpticalConsistencyLoss(nn.Module):
    """Low-Pass 4X Optical Downsample Consistency (``G_sigma * Y_10x -> area 0.4x``)."""

    def __init__(self, sigma: float = 1.1) -> None:
        super().__init__()
        self.sigma = float(sigma)
        rad = max(1, int(math.ceil(2.5 * self.sigma)))
        ksize = 2 * rad + 1
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        k1d = torch.exp(-0.5 * (coords / max(self.sigma, 1e-4)) ** 2)
        k1d = k1d / k1d.sum()
        k2d = k1d[:, None] * k1d[None, :]
        self.register_buffer("kernel", k2d.view(1, 1, ksize, ksize))
        self.pad = rad

    def downsample_to_4x(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        c = int(x.shape[1])
        xp = F.pad(x.float(), (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        blurred = F.conv2d(xp, self.kernel.expand(c, 1, -1, -1), groups=c)
        return F.interpolate(blurred, size=target_hw, mode="area")

    def forward(
        self,
        pred_10x: torch.Tensor,
        teacher_10x: torch.Tensor,
        lr_hw: Tuple[int, int],
    ) -> torch.Tensor:
        p_lr = self.downsample_to_4x(pred_10x, lr_hw)
        t_lr = self.downsample_to_4x(teacher_10x.detach(), lr_hw)
        return F.l1_loss(p_lr, t_lr)


@torch.no_grad()
def compute_cross_capture_valid_mask(
    x4_m11: torch.Tensor,
    y10_m11: torch.Tensor,
    glass_thresh: float = 0.85,
    dark_10x_thresh: float = 0.38,
) -> torch.Tensor:
    """Return float32 ``(B, 1, H_10x, W_10x)`` validity mask ``0`` on cross-capture 10X reticle/pen artifacts.

    Pixels where ``4X_THÔ`` is clean open glass (``m_glass_4x > glass_thresh``) while the
    co-registered ``10X`` target contains a dark foreign object (``lum_10x < dark_10x_thresh``
    and ``lum_4x - lum_10x > 0.22``) are masked out so L1/FFT/DISTS never force G to hallucinate
    reticle bars or post-capture dust onto clean 4X glass (#532/#533).
    """
    x4_01 = ((x4_m11.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
    y10_01 = ((y10_m11.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
    h10, w10 = int(y10_01.shape[-2]), int(y10_01.shape[-1])

    m_glass_4x, _ = compute_adaptive_tissue_glass_masks(x4_01)
    # Erode 4X glass mask by 3x3 so genuine tissue borders are never flagged
    mg4_eroded = 1.0 - F.max_pool2d(1.0 - m_glass_4x, kernel_size=3, stride=1, padding=1)
    mg4_up = F.interpolate(mg4_eroded, size=(h10, w10), mode="bilinear", align_corners=False)

    lum4 = 0.299 * x4_01[:, 0:1] + 0.587 * x4_01[:, 1:2] + 0.114 * x4_01[:, 2:3]
    lum4_up = F.interpolate(lum4, size=(h10, w10), mode="bilinear", align_corners=False)
    lum10 = 0.299 * y10_01[:, 0:1] + 0.587 * y10_01[:, 1:2] + 0.114 * y10_01[:, 2:3]

    mismatch = (
        (mg4_up > float(glass_thresh))
        & (lum10 < float(dark_10x_thresh))
        & ((lum4_up - lum10) > 0.22)
    ).float()
    if float(mismatch.max().item()) > 0.0:
        mismatch = F.max_pool2d(mismatch, kernel_size=5, stride=1, padding=2)
    return (1.0 - mismatch).clamp(0.0, 1.0)


def masked_glass_loss(
    pred_m11: torch.Tensor,
    teacher_m11: torch.Tensor,
    m_glass: torch.Tensor,
) -> torch.Tensor:
    """Eroded glass regularization anchoring native gray glass & blocking dust bloom."""
    mg = m_glass.float().clamp(0.0, 1.0)
    if mg.shape[-2:] != pred_m11.shape[-2:]:
        mg = F.interpolate(mg, size=pred_m11.shape[-2:], mode="bilinear", align_corners=False)
    # Eroded pure glass mask (identical erosion radius to train.py:534)
    m_glass_eroded = (1.0 - F.max_pool2d(1.0 - mg, 11, stride=1, padding=5)).clamp(0.0, 1.0)
    denom = m_glass_eroded.sum()
    if float(denom.item()) <= 16.0:
        return torch.zeros((), device=pred_m11.device, dtype=torch.float32)

    p01 = (pred_m11.float() + 1.0) * 0.5
    t01 = (teacher_m11.detach().float() + 1.0) * 0.5
    l1_glass = (p01 - t01).abs().mean(dim=1, keepdim=True)
    lum = 0.299 * p01[:, 0:1] + 0.587 * p01[:, 1:2] + 0.114 * p01[:, 2:3]
    pen_chroma = (
        F.relu((p01[:, 0:1] - p01[:, 1:2]).abs() - 0.035)
        + F.relu((p01[:, 2:3] - 0.5 * (p01[:, 0:1] + p01[:, 1:2])).abs() - 0.045)
        + F.relu(0.42 - lum)
    )
    return ((l1_glass + pen_chroma) * m_glass_eroded).sum() / denom.clamp_min(1.0)


class SRAdaptiveGradCalibrator:
    """VQGAN-extended EMA gradient-norm balancer + 3-stage conflict-free SR warmup.

    Measures exact last-layer (``sr_head.out_conv.weight``) gradient norms every
    ``update_every`` steps (<2% GPU overhead) and calibrates effective multipliers toward an
    orthogonal multi-band gradient budget, preventing any single loss from hijacking or
    vanishing.
    """

    DEFAULT_BUDGET: Dict[str, float] = {
        "l1": 0.24,
        "opt4x": 0.14,
        "glass": 0.08,
        "dists": 0.14,
        "fft": 0.12,
        "kaiko_feat": 0.12,
        "adv": 0.12,
        "grad": 0.04,
    }
    DEFAULT_CLAMPS: Dict[str, Tuple[float, float]] = {
        "l1": (1.80, 1.80),
        "opt4x": (0.40, 2.50),
        "glass": (0.25, 1.50),
        "dists": (0.015, 0.25),
        "fft": (0.10, 1.50),
        "kaiko_feat": (0.02, 0.35),
        "adv": (0.05, 1.50),
        "grad": (0.05, 0.80),
    }

    def __init__(
        self,
        anchor_key: str = "l1",
        anchor_lambda: float = 1.80,
        d_prewarm_start: int = 400,
        adv_ramp_start: int = 500,
        adv_ramp_end: int = 1000,
        fft_ramp_end: int = 400,
        update_every: int = 25,
        ema_decay: float = 0.95,
        damping: float = 0.50,
        budget: Optional[Dict[str, float]] = None,
        base_lambdas: Optional[Dict[str, float]] = None,
    ) -> None:
        self.anchor_key = anchor_key
        self.anchor_lambda = float(anchor_lambda)
        self.d_prewarm_start = int(d_prewarm_start)
        self.adv_ramp_start = int(adv_ramp_start)
        self.adv_ramp_end = int(adv_ramp_end)
        self.fft_ramp_end = int(fft_ramp_end)
        self.update_every = max(1, int(update_every))
        self.ema_decay = float(ema_decay)
        self.damping = float(max(0.0, min(1.0, damping)))
        self.budget = dict(budget or self.DEFAULT_BUDGET)
        self.ema_norms: Dict[str, float] = {}
        self.ema_log_ratios: Dict[str, float] = {}
        defaults: Dict[str, float] = {
            "l1": self.anchor_lambda,
            "opt4x": 1.20,
            "glass": 0.60,
            "dists": 0.05,
            "fft": 0.40,
            "kaiko_feat": 0.08,
            "adv": 0.50,
            "grad": 0.25,
        }
        if base_lambdas:
            for k, v in base_lambdas.items():
                if k == self.anchor_key:
                    defaults[k] = self.anchor_lambda
                elif float(v) > 0.0:
                    lo, hi = self.DEFAULT_CLAMPS.get(k, (0.01, 5.0))
                    defaults[k] = float(min(hi, max(lo, float(v))))
        self.base_lambdas: Dict[str, float] = dict(defaults)
        self.eff_lambdas: Dict[str, float] = dict(defaults)

    def should_train_d(self, it: int) -> bool:
        return int(it) >= self.d_prewarm_start

    def schedule_mult(self, key: str, it: int) -> float:
        if key == "adv":
            if it < self.adv_ramp_start:
                return 0.0
            if it >= self.adv_ramp_end:
                return 1.0
            prog = float(it - self.adv_ramp_start) / float(max(1, self.adv_ramp_end - self.adv_ramp_start))
            return 0.5 * (1.0 - math.cos(math.pi * prog))
        if key == "fft":
            if it >= self.fft_ramp_end:
                return 1.0
            return 0.25 + 0.75 * (float(it) / float(max(1, self.fft_ramp_end)))
        return 1.0

    def update_and_combine(
        self,
        it: int,
        losses: Dict[str, torch.Tensor],
        ref_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Update same-step EMA log-ratio gradient norms & return combined FP32 loss.

        Measuring ``log(g_k(t) / g_anc(t))`` on the exact same step ``t`` (ideally w.r.t.
        ``pred_10x``) cancels any shared feature-norm drift ``||h(t)||`` identically (zero
        EMA-lag on delayed losses like ``adv``), while geometric damping (``damping=0.5``)
        and symmetric CLI-anchored clamps prevent long-horizon ceiling pinning.
        """
        do_measure = (int(it) % self.update_every == 0) and bool(ref_tensor.requires_grad)
        if do_measure:
            step_norms: Dict[str, float] = {}
            for k, lv in losses.items():
                if not lv.requires_grad or float(lv.detach().item()) <= 1e-12:
                    continue
                if self.schedule_mult(k, it) <= 0.0:
                    continue
                g = torch.autograd.grad(lv.float(), ref_tensor, retain_graph=True, allow_unused=True)[0]
                if g is None:
                    continue
                gn = float(g.detach().float().norm().item())
                if math.isfinite(gn) and gn > 1e-12:
                    step_norms[k] = gn
                    if k not in self.ema_norms:
                        self.ema_norms[k] = gn
                    else:
                        self.ema_norms[k] = self.ema_decay * self.ema_norms[k] + (1.0 - self.ema_decay) * gn

            g_anc_now = step_norms.get(self.anchor_key, 0.0)
            p_anc = max(1e-6, self.budget.get(self.anchor_key, 0.24))
            if g_anc_now > 1e-12:
                for k, p_k in self.budget.items():
                    if k == self.anchor_key:
                        self.eff_lambdas[k] = self.anchor_lambda
                        continue
                    gk_now = step_norms.get(k, 0.0)
                    if gk_now > 1e-12:
                        log_r = math.log(gk_now / g_anc_now)
                        if k not in self.ema_log_ratios:
                            self.ema_log_ratios[k] = log_r
                        else:
                            self.ema_log_ratios[k] = (
                                self.ema_decay * self.ema_log_ratios[k] + (1.0 - self.ema_decay) * log_r
                            )
                    if k in self.ema_log_ratios:
                        ideal_lam = (p_k / p_anc) * self.anchor_lambda * math.exp(-self.ema_log_ratios[k])
                        base_k = max(1e-6, self.base_lambdas.get(k, ideal_lam))
                        damped_lam = (base_k ** (1.0 - self.damping)) * (max(1e-6, ideal_lam) ** self.damping)
                        lo_abs, hi_abs = self.DEFAULT_CLAMPS.get(k, (0.01, 5.0))
                        lo = max(lo_abs, 0.25 * base_k)
                        hi = min(hi_abs, 2.50 * base_k)
                        if lo > hi:
                            lo, hi = lo_abs, hi_abs
                        self.eff_lambdas[k] = float(min(hi, max(lo, damped_lam)))

        total = torch.zeros((), device=ref_tensor.device, dtype=torch.float32)
        lam_logs: Dict[str, float] = {}
        for k, lv in losses.items():
            w = self.eff_lambdas.get(k, 0.0) * self.schedule_mult(k, it)
            if w > 0.0:
                total = total + w * lv.float()
            lam_logs[f"lam_{k}"] = round(w, 5)
        return total, lam_logs

    def state_dict(self) -> Dict[str, Any]:
        return {
            "ema_norms": dict(self.ema_norms),
            "ema_log_ratios": dict(self.ema_log_ratios),
            "eff_lambdas": dict(self.eff_lambdas),
            "base_lambdas": dict(self.base_lambdas),
        }

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.ema_norms = {str(k): float(v) for k, v in dict(st.get("ema_norms", {})).items()}
        self.ema_log_ratios = {str(k): float(v) for k, v in dict(st.get("ema_log_ratios", {})).items()}
        self.eff_lambdas.update({str(k): float(v) for k, v in dict(st.get("eff_lambdas", {})).items()})
        if "base_lambdas" in st:
            self.base_lambdas.update({str(k): float(v) for k, v in dict(st.get("base_lambdas", {})).items()})


# ----------------------------------------------------------------------------- trainer
class SRTrainer:
    """End-to-end trainer for ``4X THÔ -> 10X H&E`` 2.5x Optical Super-Resolution."""

    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        if self.dev.type == "cuda":
            torch.cuda.manual_seed_all(a.seed)

        sr_arch = str(getattr(a, "sr_arch", "resnet_ps") or "resnet_ps").strip().lower()
        self.G = build_sr_generator(
            sr_arch=sr_arch,
            ngf=int(a.ngf),
            n_blocks=int(a.n_blocks),
            antialias=bool(a.antialias),
            scale=float(a.scale),
            use_base_head=bool(a.use_base_head),
        ).to(self.dev)

        init_4x = str(getattr(a, "init_4x_ckpt", "") or "").strip()
        self._warm_started = bool(init_4x)
        if init_4x:
            rep = self.G.load_from_resnet_generator(init_4x)
            print(f"[sr_init] ({sr_arch}) warm-start from 4X ckpt {init_4x}: {rep}", flush=True)

        self.D = build_discriminator(
            d_type=str(a.d_type),
            ndf=int(a.ndf),
            d_scales=int(a.d_scales),
            proj_backbone=str(a.proj_backbone) if getattr(a, "proj_backbone", None) else "kaiko_vitb8",
            proj_head_ch=int(a.proj_head_ch),
            proj_input_size=int(a.proj_input_size),
            proj_shift_jitter=int(a.proj_shift_jitter),
            dual_scale=bool(a.proj_dual_scale),
            proj_allow_fallback=bool(a.proj_allow_fallback),
        ).to(self.dev)

        self.G_ema = copy.deepcopy(self.G).eval()
        for p in self.G_ema.parameters():
            p.requires_grad_(False)

        eff_trunk_mult = float(a.trunk_lr_mult) if sr_arch == "resnet_ps" else 1.0
        self.opt_g = torch.optim.Adam(
            self.G.param_groups(float(a.lr), trunk_lr_mult=eff_trunk_mult),
            lr=float(a.lr),
            betas=(0.5, 0.999),
        )
        self.opt_d = torch.optim.Adam(
            build_discriminator_param_groups(self.D, float(a.lr_d)),
            lr=float(a.lr_d),
            betas=(0.5, 0.999),
        )

        self.grad_lap_loss = MultiScaleGradLapLoss(scales=(2, 4), lap_weight=0.25).to(self.dev)
        self.opt_cons_loss = LowPassOpticalConsistencyLoss(sigma=float(a.opt_sigma)).to(self.dev)
        self.dists_loss = VGGDistsLoss(load_weights=(float(a.lambda_dists) > 0.0)).to(self.dev)
        self.lecam = LeCamEMA(decay=0.99)
        self.use_adaptive_grad = bool(getattr(a, "adaptive_grad", 1))
        self.grad_cal = SRAdaptiveGradCalibrator(
            anchor_key="l1",
            anchor_lambda=float(a.lambda_l1),
            d_prewarm_start=int(getattr(a, "d_prewarm_start", 400)),
            adv_ramp_start=int(getattr(a, "adv_ramp_start", 500)),
            adv_ramp_end=int(getattr(a, "adv_ramp_end", 1000)),
            fft_ramp_end=int(getattr(a, "fft_ramp_end", 400)),
            update_every=int(getattr(a, "grad_cal_every", 25)),
            base_lambdas={
                "l1": float(a.lambda_l1),
                "opt4x": float(a.lambda_opt),
                "glass": float(a.lambda_glass),
                "dists": min(0.08, float(a.lambda_dists)) if float(a.lambda_dists) > 0.0 else 0.0,
                "fft": float(getattr(a, "lambda_fft", 0.35)),
                "kaiko_feat": min(0.12, float(getattr(a, "lambda_kaiko_feat", 0.25)))
                if float(getattr(a, "lambda_kaiko_feat", 0.25)) > 0.0
                else 0.0,
                "adv": float(a.lambda_adv),
                "grad": float(a.lambda_grad),
            },
        )

        self.amp = self.dev.type == "cuda" and bool(a.amp)
        self.amp_dtype = torch.bfloat16 if (self.amp and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = self.amp and self.amp_dtype == torch.float16
        self.scaler_g = _make_grad_scaler(use_scaler)
        self.scaler_d = _make_grad_scaler(use_scaler)

        self.run = Path(a.run_dir)
        (self.run / "panels").mkdir(parents=True, exist_ok=True)
        self.drive = Path(a.drive_dir) if getattr(a, "drive_dir", None) else None
        if self.drive:
            (self.drive / "panels").mkdir(parents=True, exist_ok=True)

        self.it = 0
        self.best_val_l1 = float("inf")
        self._fixed_val: Optional[Dict[str, torch.Tensor]] = None

    def _lr_for_iter(self, it: int) -> float:
        a = self.a
        if it < a.decay_start or a.iters <= a.decay_start:
            return float(a.lr)
        frac = min(1.0, float(it - a.decay_start) / float(max(1, a.iters - a.decay_start)))
        return float(a.lr) * (1.0 - 0.9 * frac)

    def _apply_lrs(self, lr: float) -> None:
        a = self.a
        sr_arch = str(getattr(a, "sr_arch", "resnet_ps") or "resnet_ps").strip().lower()
        # Only resnet_ps warm-starts its trunk from a 4X champion; convnext_liif_25x & rrdb_25x
        # initialize their trunks from scratch and must train from iter 0 (CRIT-W2-01).
        trunk_frozen = (sr_arch == "resnet_ps") and (self.it < int(a.freeze_trunk_iters))
        self.G.set_trunk_frozen(trunk_frozen)
        for pg in self.opt_g.param_groups:
            if pg.get("group_name") == "sr_trunk":
                pg["lr"] = 0.0 if trunk_frozen else lr * float(pg.get("lr_mult", 1.0))
            else:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))
        d_scale = float(a.lr_d) / max(1e-12, float(a.lr))
        for pg in self.opt_d.param_groups:
            pg["lr"] = lr * d_scale * float(pg.get("lr_mult", 1.0))

    def _get_last_layer_param(self) -> nn.Parameter:
        sr_head = getattr(self.G, "sr_head", None)
        out_conv = getattr(sr_head, "out_conv", None) if sr_head is not None else None
        if out_conv is not None and hasattr(out_conv, "weight") and out_conv.weight.requires_grad:
            return out_conv.weight
        trainable = [p for p in self.G.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("SR generator has no trainable parameters")
        return trainable[-1]

    def _checkpoint_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "it": self.it,
            "best_val_l1": self.best_val_l1,
            "warm_started": bool(self._warm_started),
            "G": self.G.state_dict(),
            "G_ema": self.G_ema.state_dict(),
            "D": self.D.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "lecam": self.lecam.state_dict(),
            "grad_cal": self.grad_cal.state_dict(),
            "scaler_g": self.scaler_g.state_dict(),
            "scaler_d": self.scaler_d.state_dict(),
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "args": vars(self.a),
        }
        if self.dev.type == "cuda":
            try:
                payload["rng_cuda"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
        return payload

    def save(self, tag: Optional[str] = None) -> None:
        payload = self._checkpoint_payload()
        last = self.run / "last.pth"
        _atomic_torch_save(payload, last)
        if self.drive:
            try:
                _atomic_copy(last, self.drive / "last.pth")
            except OSError:
                pass
        if tag:
            ema_p = self.run / f"g_ema_{tag}.pth"
            _atomic_torch_save({"it": self.it, "G_ema": self.G_ema.state_dict(), "args": vars(self.a)}, ema_p)
            if self.drive:
                try:
                    _atomic_copy(ema_p, self.drive / ema_p.name)
                except OSError:
                    pass

    def _save_best(self, val_l1: float) -> None:
        self.best_val_l1 = float(val_l1)
        best_p = self.run / "g_ema_best.pth"
        _atomic_torch_save(
            {"it": self.it, "best_val_l1": self.best_val_l1, "G_ema": self.G_ema.state_dict(), "args": vars(self.a)},
            best_p,
        )
        if self.drive:
            try:
                _atomic_copy(best_p, self.drive / "g_ema_best.pth")
            except OSError:
                pass

    def try_resume(self) -> bool:
        cands = [self.run / "last.pth"]
        if self.drive:
            cands.append(self.drive / "last.pth")
        cands = [p for p in cands if p.is_file()]
        if not cands:
            return False
        best_path: Optional[Path] = None
        best_ck: Optional[Dict[str, Any]] = None
        best_it = -1
        for p in cands:
            try:
                loaded = torch.load(str(p), map_location=self.dev, weights_only=False)
                it_val = int(loaded.get("it", -1))
                if it_val > best_it:
                    best_it = it_val
                    best_path = p
                    best_ck = loaded
            except Exception as exc:
                print(f"[sr_resume] skipping unreadable checkpoint {p}: {exc}", flush=True)
        if best_ck is None or best_path is None:
            return False
        newest = best_path
        ck = best_ck
        frozen_prefix = "frozen_4x_base."
        if (
            hasattr(self.G, "attach_frozen_4x_base")
            and getattr(self.G, "frozen_4x_base", None) is None
            and any(k.startswith(frozen_prefix) for k in ck["G"])
        ):
            from .sr_net import _build_resnet_from_sd

            sub_g = {k[len(frozen_prefix) :]: v for k, v in ck["G"].items() if k.startswith(frozen_prefix)}
            self.G.attach_frozen_4x_base(_build_resnet_from_sd(sub_g).to(self.dev))
            sub_ema = {k[len(frozen_prefix) :]: v for k, v in ck["G_ema"].items() if k.startswith(frozen_prefix)}
            self.G_ema.attach_frozen_4x_base(_build_resnet_from_sd(sub_ema).to(self.dev))
            sr_arch = str(getattr(self.a, "sr_arch", "resnet_ps") or "resnet_ps").strip().lower()
            eff_trunk_mult = float(self.a.trunk_lr_mult) if sr_arch == "resnet_ps" else 1.0
            self.opt_g = torch.optim.Adam(
                self.G.param_groups(float(self.a.lr), trunk_lr_mult=eff_trunk_mult),
                lr=float(self.a.lr),
                betas=(0.5, 0.999),
            )
            self._warm_started = True
        self.G.load_state_dict(ck["G"])
        self.G_ema.load_state_dict(ck["G_ema"])
        self.D.load_state_dict(ck["D"])
        self.opt_g.load_state_dict(ck["opt_g"])
        self.opt_d.load_state_dict(ck["opt_d"])
        if "lecam" in ck:
            self.lecam.load_state_dict(ck["lecam"])
        if "grad_cal" in ck:
            self.grad_cal.load_state_dict(ck["grad_cal"])
        if "scaler_g" in ck:
            try:
                self.scaler_g.load_state_dict(ck["scaler_g"])
            except Exception:
                pass
        if "scaler_d" in ck:
            try:
                self.scaler_d.load_state_dict(ck["scaler_d"])
            except Exception:
                pass
        if "warm_started" in ck:
            self._warm_started = bool(ck["warm_started"])
        try:
            if "rng_python" in ck:
                random.setstate(ck["rng_python"])
            if "rng_numpy" in ck:
                np.random.set_state(ck["rng_numpy"])
            if "rng_torch" in ck:
                torch.set_rng_state(ck["rng_torch"].cpu())
            if self.dev.type == "cuda" and "rng_cuda" in ck:
                torch.cuda.set_rng_state_all([t.cpu() for t in ck["rng_cuda"]])
        except Exception:
            pass
        self.it = int(ck["it"])
        self.best_val_l1 = float(ck.get("best_val_l1", float("inf")))
        print(f"[sr_resume] from {newest} at iter {self.it} (best_val_l1={self.best_val_l1:.4f}, warm_started={self._warm_started})", flush=True)
        return True

    def step(
        self,
        batch: Dict[str, torch.Tensor],
        real_10x_he: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        a = self.a
        lr = self._lr_for_iter(self.it)
        self.G.train()
        self.D.train()
        self.D.requires_grad_(True)
        self._apply_lrs(lr)

        x4 = batch["x4"].to(self.dev, non_blocking=True)
        y10 = batch["y10"].to(self.dev, non_blocking=True)
        m_tissue = batch["m_tissue"].to(self.dev, non_blocking=True)
        m_glass = batch["m_glass"].to(self.dev, non_blocking=True)
        bsz = int(x4.shape[0])
        lr_hw = (int(x4.shape[-2]), int(x4.shape[-1]))

        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        with ac:
            pred_10x = self.G(x4)

        # 1) Discriminator step (mix 50% Real 10X H&E + 50% Teacher 10X H&E when real bank provided)
        loss_d_gan = torch.zeros((), device=self.dev)
        loss_lecam = torch.zeros((), device=self.dev)
        run_d_step = float(a.lambda_adv) > 0.0 and (
            (not self.use_adaptive_grad) or self.grad_cal.should_train_d(self.it)
        )
        if run_d_step:
            if real_10x_he is not None and real_10x_he.shape[0] > 0:
                r10 = real_10x_he.to(self.dev, non_blocking=True)
                n_half = max(1, bsz // 2)
                n_real = min(n_half, int(r10.shape[0]))
                n_teach = bsz - n_real
                d_target = torch.cat([r10[:n_real], y10[:n_teach]], dim=0) if n_teach > 0 else r10[:bsz]
            else:
                d_target = y10

            with ac:
                d_both = self.D(torch.cat([d_target, pred_10x.detach()], dim=0))
                d_real = [o[:bsz].float() for o in d_both]
                d_fake = [o[bsz:].float() for o in d_both]
                loss_d_gan = lsgan_d_loss(d_real, d_fake)
                if float(a.lambda_lecam) > 0.0:
                    loss_lecam = self.lecam(d_real, d_fake)
                    loss_d = loss_d_gan + float(a.lambda_lecam) * loss_lecam
                else:
                    loss_d = loss_d_gan
            self.opt_d.zero_grad(set_to_none=True)
            self.scaler_d.scale(loss_d).backward()
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()

        # 2) Generator step (SR-Loss-v2.1: stabilized DISTS + mean-norm nuclear FFT + adaptive grad calibrator)
        self.D.eval()
        self.D.requires_grad_(False)
        adv_active = float(a.lambda_adv) > 0.0 and (
            (not self.use_adaptive_grad) or self.grad_cal.schedule_mult("adv", self.it) > 0.0
        )
        m_valid_pair = compute_cross_capture_valid_mask(x4, y10)
        if float(m_valid_pair.min().item()) < 0.999:
            y10_eff = y10 * m_valid_pair + pred_10x.detach().to(y10.dtype) * (1.0 - m_valid_pair)
            m_tissue_eff = m_tissue * m_valid_pair
        else:
            y10_eff = y10
            m_tissue_eff = m_tissue
        with ac:
            l_l1 = shift_tolerant_patch_l1_loss(
                pred_10x,
                y10_eff,
                m_tissue=m_tissue_eff,
                alpha_t=float(a.tissue_l1_alpha),
                max_shift=int(getattr(a, "l1_shift_px", 2)),
                patch_k=int(getattr(a, "l1_patch_k", 5)),
                spatial_w=float(getattr(a, "l1_spatial_w", 0.0015)),
            )
            l_fft = (
                focal_log_fft_amp_loss(
                    pred_10x,
                    y10_eff,
                    win_size=int(getattr(a, "fft_win", 80)),
                )
                if float(getattr(a, "lambda_fft", 0.35)) > 0.0
                else torch.zeros((), device=self.dev)
            )
            l_grad = self.grad_lap_loss(pred_10x, y10_eff) if float(a.lambda_grad) > 0.0 else torch.zeros((), device=self.dev)
            l_dists = (
                self.dists_loss(pred_10x, y10_eff, m_tissue=m_tissue_eff)
                if (float(a.lambda_dists) > 0.0 and self.dists_loss.enabled)
                else torch.zeros((), device=self.dev)
            )
            l_kaiko_feat = (
                kaiko_patch_token_cobi_loss(self.D, pred_10x, y10_eff, m_tissue=m_tissue_eff)
                if float(getattr(a, "lambda_kaiko_feat", 0.25)) > 0.0
                else torch.zeros((), device=self.dev)
            )
            l_adv = lsgan_g_loss(self.D(pred_10x)) if adv_active else torch.zeros((), device=self.dev)
            l_opt = (
                self.opt_cons_loss(pred_10x, y10_eff, lr_hw=lr_hw)
                if float(a.lambda_opt) > 0.0
                else torch.zeros((), device=self.dev)
            )
            l_glass = (
                masked_glass_loss(pred_10x, y10_eff, m_glass=m_glass)
                if float(a.lambda_glass) > 0.0
                else torch.zeros((), device=self.dev)
            )

        lam_logs: Dict[str, float] = {}
        if self.use_adaptive_grad:
            active_losses: Dict[str, torch.Tensor] = {}
            if float(a.lambda_l1) > 0.0:
                active_losses["l1"] = l_l1
            if float(a.lambda_opt) > 0.0:
                active_losses["opt4x"] = l_opt
            if float(a.lambda_glass) > 0.0:
                active_losses["glass"] = l_glass
            if float(a.lambda_dists) > 0.0 and self.dists_loss.enabled:
                active_losses["dists"] = l_dists
            if float(getattr(a, "lambda_fft", 0.35)) > 0.0:
                active_losses["fft"] = l_fft
            if float(getattr(a, "lambda_kaiko_feat", 0.25)) > 0.0:
                active_losses["kaiko_feat"] = l_kaiko_feat
            if float(a.lambda_adv) > 0.0:
                active_losses["adv"] = l_adv
            if float(a.lambda_grad) > 0.0:
                active_losses["grad"] = l_grad
            loss_g, lam_logs = self.grad_cal.update_and_combine(
                self.it, active_losses, pred_10x
            )
        else:
            loss_g = (
                float(a.lambda_l1) * l_l1.float()
                + float(getattr(a, "lambda_fft", 0.35)) * l_fft.float()
                + float(a.lambda_grad) * l_grad.float()
                + float(a.lambda_dists) * l_dists.float()
                + float(getattr(a, "lambda_kaiko_feat", 0.25)) * l_kaiko_feat.float()
                + float(a.lambda_adv) * l_adv.float()
                + float(a.lambda_opt) * l_opt.float()
                + float(a.lambda_glass) * l_glass.float()
            )

        self.opt_g.zero_grad(set_to_none=True)
        self.scaler_g.scale(loss_g).backward()
        self.scaler_g.step(self.opt_g)
        self.scaler_g.update()

        sr_arch = str(getattr(a, "sr_arch", "resnet_ps") or "resnet_ps").strip().lower()
        # Only resnet_ps warm-starts trainable trunk weights; convnext_liif_25x & rrdb_25x keep
        # frozen_4x_base fixed while training scratch SR weights -> use EMA warmup ramp (#532).
        ema_warm_started = bool(self._warm_started) and (sr_arch == "resnet_ps")
        ema_update(self.G_ema, self.G, float(a.ema), step=self.it, warm_started=ema_warm_started)

        vals: Dict[str, float] = {
            "d": float(loss_d_gan.detach().item()),
            "lecam": float(loss_lecam.detach().item()),
            "g_total": float(loss_g.detach().item()),
            "l1": float(l_l1.detach().item()),
            "fft": float(l_fft.detach().item()),
            "grad": float(l_grad.detach().item()),
            "dists": float(l_dists.detach().item()),
            "kaiko_feat": float(l_kaiko_feat.detach().item()),
            "g_adv": float(l_adv.detach().item()),
            "opt4x": float(l_opt.detach().item()),
            "glass": float(l_glass.detach().item()),
            "lr": lr,
        }
        vals.update(lam_logs)
        self.it += 1
        if not all(math.isfinite(v) for v in vals.values()):
            raise FloatingPointError(f"non-finite SR loss at iter {self.it}: {vals}")
        return vals

    @torch.no_grad()
    def panel(self, val_ds: SRPairedBankDataset) -> Path:
        self.G_ema.eval()
        if self._fixed_val is None:
            k = min(6, len(val_ds))
            idxs = np.linspace(0, len(val_ds) - 1, num=k).astype(int)
            xs, ys = [], []
            for idx in idxs:
                item = val_ds[int(idx)]
                xs.append(item["x4"])
                ys.append(item["y10"])
            self._fixed_val = {"x4": torch.stack(xs), "y10": torch.stack(ys)}
        x4 = self._fixed_val["x4"].to(self.dev)
        y10 = self._fixed_val["y10"]
        out_hw = (int(y10.shape[-2]), int(y10.shape[-1]))
        x4_up = F.interpolate(x4, size=out_hw, mode="bicubic", align_corners=False, antialias=True).clamp(-1, 1).cpu()
        pred = torch.cat([self.G_ema(x4[i : i + 1]).cpu() for i in range(x4.shape[0])], dim=0)
        rows = [np.concatenate([_to_u8(x4_up[i]), _to_u8(pred[i]), _to_u8(y10[i])], axis=1) for i in range(x4.shape[0])]
        img = np.concatenate(rows, axis=0)
        p = self.run / "panels" / f"iter_{self.it:06d}.png"
        Image.fromarray(img).save(p)
        if self.drive:
            try:
                _atomic_copy(p, self.drive / "panels" / p.name)
            except OSError:
                pass
        return p

    @torch.no_grad()
    def evaluate(self, val_ds: SRPairedBankDataset, max_n: int = 128) -> Dict[str, float]:
        self.G_ema.eval()
        n = min(int(max_n), len(val_ds))
        if n <= 0:
            return {"it": float(self.it), "val_l1": float("nan")}
        l1s: List[float] = []
        psnrs: List[float] = []
        opt_l1s: List[float] = []
        lap_pred: List[float] = []
        lap_teach: List[float] = []
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        bs = max(1, min(8, int(self.a.batch)))
        for s in range(0, n, bs):
            e = min(n, s + bs)
            items = [val_ds[i] for i in range(s, e)]
            x4 = torch.stack([it["x4"] for it in items]).to(self.dev)
            y10 = torch.stack([it["y10"] for it in items]).to(self.dev)
            with ac:
                pred = self.G_ema(x4)
            pred_f = pred.float().clamp(-1.0, 1.0)
            y10_f = y10.float().clamp(-1.0, 1.0)
            p01 = (pred_f + 1.0) * 0.5
            t01 = (y10_f + 1.0) * 0.5
            l1s.append(float((p01 - t01).abs().mean().item()))
            mse = float(((p01 - t01) ** 2).mean().item())
            psnrs.append(float(-10.0 * math.log10(max(mse, 1e-10))))
            opt_l1s.append(
                float(self.opt_cons_loss(pred_f, y10_f, lr_hw=(int(x4.shape[-2]), int(x4.shape[-1]))).item()) * 0.5
            )
            for b in range(pred_f.shape[0]):
                lap_pred.append(crop_laplacian_var(_to_u8(pred_f[b])))
                lap_teach.append(crop_laplacian_var(_to_u8(y10_f[b])))

        med_pred = float(np.median(lap_pred)) if lap_pred else 0.0
        med_teach = float(np.median(lap_teach)) if lap_teach else 1.0
        res = {
            "it": int(self.it),
            "n": n,
            "val_l1": round(float(np.mean(l1s)), 5),
            "val_psnr": round(float(np.mean(psnrs)), 3),
            "val_opt4x_l1": round(float(np.mean(opt_l1s)), 5),
            "val_lap_pred": round(med_pred, 3),
            "val_lap_teacher": round(med_teach, 3),
            "val_lap_ratio": round(med_pred / max(1e-6, med_teach), 4),
        }
        with open(self.run / "eval.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        if self.drive:
            try:
                _atomic_copy(self.run / "eval.jsonl", self.drive / "eval.jsonl")
            except OSError:
                pass
        if math.isfinite(res["val_l1"]) and res["val_l1"] < self.best_val_l1:
            self._save_best(res["val_l1"])
            print(f"[sr_eval] new best val_l1={res['val_l1']:.5f} psnr={res['val_psnr']:.2f}dB at it={self.it}", flush=True)
        return res

    def fit(self) -> None:
        a = self.a
        self.try_resume()
        if self.it >= int(a.iters):
            print(f"[sr_done] already at iter={self.it} >= target={a.iters}", flush=True)
            return

        train_ds = SRPairedBankDataset(
            a.bank_dir,
            split="train",
            augment=True,
            tho_gain_range=(float(a.tho_gain_min), float(a.tho_gain_max)),
        )
        val_dir = Path(a.bank_dir)
        has_val = (val_dir / "val_sr_x4x.npy").is_file() and (val_dir / "val_sr_y10x_he.npy").is_file()
        val_ds = SRPairedBankDataset(a.bank_dir, split="val", augment=False) if has_val else None

        pin = self.dev.type == "cuda"
        sr_sampler = None
        if bool(getattr(a, "use_curriculum", 0)):
            from .curriculum_sampler import (
                CurriculumSampler,
                CurriculumWeightConfig,
                build_sr_curriculum_profile,
            )

            sr_profile = build_sr_curriculum_profile(
                a.bank_dir,
                split="train",
                device=self.dev,
                cache_path=Path(a.bank_dir) / "sr_curriculum_profile_train.npz",
            )
            sr_sampler = CurriculumSampler(
                sr_profile,
                cfg=CurriculumWeightConfig(),
                seed=int(a.seed),
                replacement=True,
            )
            sr_sampler.set_step(self.it, int(a.iters))
            print(f"[sr_curriculum] enabled {json.dumps(sr_sampler.gate_stats)}", flush=True)

        train_loader = DataLoader(
            train_ds,
            batch_size=int(a.batch),
            shuffle=(sr_sampler is None),
            sampler=sr_sampler,
            num_workers=int(a.workers),
            pin_memory=pin,
            drop_last=(len(train_ds) >= int(a.batch)),
        )

        real_loader = None
        real_dir = str(getattr(a, "real_10x_bank_dir", "") or "").strip()
        if real_dir and (Path(real_dir) / "train_he.npy").is_file():
            sample_y10_hw = int(train_ds[0]["y10"].shape[-1])
            real_ds = Real10xHEBankDataset(real_dir, split="train", target_hw=sample_y10_hw)
            real_loader = DataLoader(
                real_ds,
                batch_size=int(a.batch),
                shuffle=True,
                num_workers=int(a.workers),
                pin_memory=pin,
                drop_last=(len(real_ds) >= int(a.batch)),
            )

        def _cycle(loader):
            while True:
                for b in loader:
                    yield b

        pair_it = _cycle(train_loader)
        real_it = _cycle(real_loader) if real_loader is not None else None

        curric_every = max(1, int(getattr(a, "curriculum_update_every", 200)))
        t0 = time.time()
        it0 = self.it
        while self.it < int(a.iters):
            if sr_sampler is not None and self.it > 0 and (self.it % curric_every == 0):
                sr_sampler.set_step(self.it, int(a.iters))
            batch = next(pair_it)
            r10 = next(real_it) if real_it is not None else None
            vals = self.step(batch, real_10x_he=r10)

            if self.it % int(a.log_every) == 0 or self.it == int(a.iters):
                elapsed = max(1e-6, time.time() - t0)
                s_per_it = elapsed / max(1, self.it - it0)
                eta_h = (int(a.iters) - self.it) * s_per_it / 3600.0
                row = dict(vals, it=self.it, s_per_it=round(s_per_it, 4), eta_h=round(eta_h, 3))
                with open(self.run / "log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)

            if val_ds is not None and (self.it % int(a.panel_every) == 0 or self.it == int(a.iters)):
                self.panel(val_ds)

            if val_ds is not None and (self.it % int(a.eval_every) == 0 or self.it == int(a.iters)):
                res = self.evaluate(val_ds, max_n=int(a.eval_n))
                print(f"[sr_eval] {json.dumps(res)}", flush=True)

            if self.it % int(a.save_every) == 0 or self.it == int(a.iters):
                self.save(tag=f"{self.it:06d}")

        print(f"[sr_done] iter={self.it}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train 2.5x Optical Super-Resolution Virtual Stainer (4X THÔ -> 10X H&E)")
    ap.add_argument("--bank-dir", required=True, help="SR pair bank directory from sr_pair_builder.py")
    ap.add_argument("--real-10x-bank-dir", default="", help="Optional Real 10X H&E patch_bank dir for 50/50 D anchoring")
    ap.add_argument("--run-dir", required=True, help="Local run output directory")
    ap.add_argument("--drive-dir", default="", help="Optional Drive backup directory")
    ap.add_argument("--init-4x-ckpt", default="", help="Optional 4X champion checkpoint (G_ema) for warm-start")
    ap.add_argument(
        "--sr-arch",
        default="resnet_ps",
        choices=list(SUPPORTED_SR_ARCHS),
        help="SR generator architecture (resnet_ps, rrdb_25x, convnext_liif_25x)",
    )
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--decay-start", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.25)
    ap.add_argument("--freeze-trunk-iters", type=int, default=300)
    ap.add_argument("--ema", "--ema-decay", dest="ema", type=float, default=0.995)
    ap.add_argument("--adaptive-grad", type=int, default=1, help="Enable SRAdaptiveGradCalibrator + 3-stage warmup (1/0)")
    ap.add_argument("--d-prewarm-start", type=int, default=400, help="Iter to start discriminator prewarm when --adaptive-grad=1")
    ap.add_argument("--adv-ramp-start", type=int, default=500, help="Iter to begin cosine Adv ramp for G")
    ap.add_argument("--adv-ramp-end", type=int, default=1000, help="Iter when cosine Adv ramp reaches 1.0")
    ap.add_argument("--fft-ramp-end", type=int, default=400, help="Iter when nuclear-band Log-FFT ramp reaches 1.0")
    ap.add_argument("--grad-cal-every", type=int, default=25, help="Interval (iters) to measure last-layer grad norms")
    ap.add_argument("--ngf", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=9)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--antialias", type=int, default=1)
    ap.add_argument("--scale", type=float, default=DEFAULT_SR_SCALE)
    ap.add_argument("--use-base-head", type=int, default=1)
    ap.add_argument("--d-type", default="both", choices=["patch", "projected_kaiko", "both"])
    ap.add_argument("--d-scales", type=int, default=2)
    ap.add_argument("--proj-backbone", default="kaiko_vitb8")
    ap.add_argument("--proj-head-ch", type=int, default=128)
    ap.add_argument("--proj-input-size", type=int, default=224)
    ap.add_argument("--proj-shift-jitter", type=int, default=7)
    ap.add_argument("--proj-dual-scale", type=int, default=1)
    ap.add_argument("--proj-allow-fallback", type=int, default=1)
    ap.add_argument("--lambda-l1", type=float, default=1.80)
    ap.add_argument("--l1-shift-px", type=int, default=2, help="CoBi-Patch-L1 search radius in 10X px (0 for strict L1)")
    ap.add_argument("--l1-patch-k", type=int, default=5, help="CoBi-Patch-L1 coherent patch window size")
    ap.add_argument("--l1-spatial-w", type=float, default=0.0015, help="CoBi-Patch-L1 quadratic spatial anchor")
    ap.add_argument("--tissue-l1-alpha", type=float, default=1.0)
    ap.add_argument("--lambda-fft", type=float, default=0.35, help="Local-STFT Focal Log-FFT 2D amplitude weight")
    ap.add_argument("--fft-win", type=int, default=80, help="Local-STFT Hann window size for Log-FFT loss")
    ap.add_argument("--lambda-grad", type=float, default=0.25)
    ap.add_argument("--lambda-dists", type=float, default=0.50)
    ap.add_argument("--lambda-kaiko-feat", type=float, default=0.25, help="Zero-extra-VRAM Kaiko-ViT-B/8 CoBi token loss")
    ap.add_argument("--lambda-adv", type=float, default=0.50)
    ap.add_argument("--lambda-lecam", type=float, default=0.10)
    ap.add_argument("--lambda-opt", type=float, default=1.20)
    ap.add_argument("--opt-sigma", type=float, default=1.1)
    ap.add_argument("--lambda-glass", type=float, default=0.60)
    ap.add_argument("--tho-gain-min", type=float, default=0.90)
    ap.add_argument("--tho-gain-max", type=float, default=1.12)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--panel-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=128)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument(
        "--use-curriculum",
        type=int,
        default=0,
        help="Enable NX8 True-Nyquist + patient-balanced GI stratified CurriculumSampler on SR bank (1/0)",
    )
    ap.add_argument(
        "--curriculum-update-every",
        type=int,
        default=200,
        help="Steps between curriculum phase updates when --use-curriculum=1",
    )
    ap.add_argument("--seed", type=int, default=2026)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    SRTrainer(a).fit()


if __name__ == "__main__":
    main()

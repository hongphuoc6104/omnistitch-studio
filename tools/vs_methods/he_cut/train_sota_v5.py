"""HE-CUT SOTA v5 Trainer: R3GAN-Proj + Tissue-SWD + Beer-Lambert Chromatin + Focus Gate.

Standalone CLI entrypoint (compatible with ``colab_launch.sh --entry tools.vs_methods.he_cut.train_sota_v5``)
that inherits HE-CUT's checkpoint/panel/eval/resume contract (100% compatible with ``infer.py`` and
``tournament.py``) while upgrading training dynamics with:

1. **R3GAN-Proj** (``R3GANProjLoss``): Spatial-patch Relativistic Pairing GAN + Split-Space Lazy
   R1/R2 (pixel GP on PatchGAN/Wavelet-D + feature GP on detached frozen-ViT Kaiko heads -> 0
   double-backward through ViT) with reversed cosine gamma schedule.
2. **Tissue-Stratified Orthogonal Quantile Patch-Token SWD** (``TissueStratifiedPatchSWDLoss``):
   Reuses Kaiko-ViT-B/8 patch tokens already computed by ``ProjectedDiscriminator`` (0 extra ViT
   forward pass, 0.0 glass gradient) with pixel-aligned tissue masks across full-patch crops (CRIT-01).
3. **Beer-Lambert Chromatin Contrast Guard** (``BeerLambertChromatinContrastLoss``):
   Preserves Hematoxylin chromatin sharpness ``C_H`` and physiological ``H_dom`` range with
   detached glass ``I_0`` (0.0 glass gradient).
4. **Warm-Start-Safe Dynamics**:
   - ``ema_update(..., step=None, warm_started=True)`` when ``--init-ckpt`` is set (default ``--ema 0.995``),
   - ``D/Fm`` burn-in (default ``250`` steps) freezing ``G`` & ``G_ema`` while calibrating ``D`` and ``Fm``,
   - Asymmetric TTUR (``lr_D = 0.5 * lr_G``) + cosine LR decay with non-zero floor (``0.20 * lr``),
   - Stratified tissue-masked Focus-Quantile Gate on the H&E train bank protecting border tiles.

Usage:
    python3 -m tools.vs_methods.he_cut.train_sota_v5 --mag 4X \\
        --bank-dir /content/he_cut_bank/4X \\
        --run-dir /content/he_cut_runs/nx_r3gan_swd_4x_v5 \\
        --init-ckpt /path/to/g_ema_best.pth --d-type both --proj-backbone kaiko_vitb8 \\
        --proj-dual-scale 1 --proj-shift-jitter 7 --nce-mode deep_pool2 --iters 4000
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import (
    compute_adaptive_tissue_glass_masks,
    white_balance_he_and_chromatic_mask,
)

from .losses import lsgan_d_loss, lsgan_g_loss, multilayer_nce
from .patch_bank import BankDataset
from .sota_plugins import (
    BeerLambertChromatinContrastLoss,
    GICytologyStrayLightLoss,
    HaarWaveletHFDiscriminator,
    R3GANProjLoss,
    TissueFoldSaturationCapLoss,
    TissueStratifiedPatchSWDLoss,
    ensure_spectral_norm_initialized,
    lr_cosine_with_floor,
    stratified_focus_quantile_gate,
    tissue_masked_laplacian_var,
)
from .train import (
    Trainer,
    _atomic_copy,
    _freeze_bn_stats,
    build_argparser as _base_build_argparser,
    ema_update,
)

ViewMeta = Tuple[Optional[int], Optional[int], int, int, int, int, bool]


def _compute_he_tissue_glass_masks(rgb_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute H&E-aware ``(m_glass, m_tissue)`` without mislabeling pale pink Eosin stroma as glass.

    Combines adaptive THÔ morphology with direct H&E ``max(R, B) - G`` chromaticity detection
    (OPUS-CRIT-03), keeping neutral gray vignetted CTU_P glass strictly in ``m_glass``.
    """
    x = rgb_01.detach().float().clamp(0.0, 1.0)
    m_glass_adp, m_tis_adp = compute_adaptive_tissue_glass_masks(x)
    rb_excess = torch.maximum(x[:, 0:1], x[:, 2:3]) - x[:, 1:2]
    chroma_raw = (rb_excess > 0.042).float()
    # 3x3 morphological opening to suppress isolated 1-px sensor color noise
    eroded = 1.0 - F.max_pool2d(1.0 - chroma_raw, kernel_size=3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
    m_he_chroma = F.avg_pool2d(opened, kernel_size=5, stride=1, padding=2, count_include_pad=False).clamp(0.0, 1.0)
    m_tis = torch.maximum(m_tis_adp.clamp(0.0, 1.0), m_he_chroma).clamp(0.0, 1.0)
    m_glass = (1.0 - m_tis).clamp(0.0, 1.0)
    return m_glass, m_tis


def _load_he_patient_hashes(bank_dir: Path, split: str, n_expected: int) -> Optional[List[str]]:
    """Load optional per-crop patient hashes sidecar so focus-gate preserves >=50% per patient."""
    for fname in (
        f"{split}_he_patient_hash.npy",
        f"{split}_he_patients.npy",
        f"{split}_he_pids.npy",
    ):
        p = Path(bank_dir) / fname
        if p.is_file():
            try:
                arr = np.load(str(p), allow_pickle=False).reshape(-1)
                if arr.shape[0] == n_expected:
                    return [str(x) for x in arr.tolist()]
            except Exception:
                continue
    for jname in (f"{split}_he_patient_hashes.json", f"{split}_he_meta.json"):
        p = Path(bank_dir) / jname
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                seq = obj if isinstance(obj, list) else obj.get("patient_hashes")
                if isinstance(seq, list) and len(seq) == n_expected:
                    return [str(x) for x in seq]
            except Exception:
                continue
    return None


# =============================================================================
# Discriminator Feature Extraction Helpers (CRIT-01 Full-Patch & 0-Extra-ViT)
# =============================================================================
def _get_disc_parts(disc: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    """Split CombinedDiscriminator / ProjectedDiscriminator / PatchGAN without mutating proj_disc.py."""
    patch_mod = getattr(disc, "patch_disc", None)
    proj_mod = getattr(disc, "proj_disc", None)
    if patch_mod is None and proj_mod is None:
        if hasattr(disc, "encoder") and hasattr(disc, "heads"):
            proj_mod = disc
        else:
            patch_mod = disc
    return patch_mod, proj_mod


def _extract_proj_view_with_meta(
    proj_disc: nn.Module,
    x_m11: torch.Tensor,
    *,
    native: bool,
    stochastic: bool,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], ViewMeta]:
    """Run one ProjectedDiscriminator view returning ``(logits, feats, view_meta)``.

    Applies synchronized full-patch random cropping (CRIT-01) and reflection shift jitter
    so tissue masks for SWD align to the exact same pixels as extracted ViT patch tokens.
    """
    h, w = int(x_m11.shape[-2]), int(x_m11.shape[-1])
    s = int(getattr(proj_disc, "input_size", 224))
    y0: Optional[int] = None
    x0: Optional[int] = None
    if native and h > s and w > s:
        if stochastic:
            y0 = int(torch.randint(0, h - s + 1, (1,)).item())
            x0 = int(torch.randint(0, w - s + 1, (1,)).item())
        else:
            y0 = (h - s) // 2
            x0 = (w - s) // 2
        view = x_m11[..., y0 : y0 + s, x0 : x0 + s]
        do_resize = False
    else:
        view = x_m11
        do_resize = True

    raw_j = int(getattr(proj_disc, "shift_jitter", 0))
    j = min(raw_j, int(view.shape[-2]) - 1, int(view.shape[-1]) - 1) if (stochastic and raw_j > 0) else 0
    dy = 0
    dx = 0
    if j > 0:
        dy = int(torch.randint(-j, j + 1, (1,)).item())
        dx = int(torch.randint(-j, j + 1, (1,)).item())
        if dy != 0 or dx != 0:
            vh, vw = int(view.shape[-2]), int(view.shape[-1])
            view = F.pad(view, (j, j, j, j), mode="reflect")[..., j + dy : j + dy + vh, j + dx : j + dx + vw]

    x_norm = proj_disc.preprocess(view, resize=do_resize, stochastic=False)
    unfrozen = int(getattr(proj_disc, "unfrozen_blocks", 0))
    need_enc_grad = bool(
        x_norm.requires_grad
        or unfrozen > 0
        or any(p.requires_grad for p in proj_disc.encoder.parameters())
    )
    enc_in = x_norm
    if not (torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()):
        p_enc = next(proj_disc.encoder.parameters(), None)
        if p_enc is not None and enc_in.dtype != p_enc.dtype:
            enc_in = enc_in.to(dtype=p_enc.dtype)

    with torch.set_grad_enabled(need_enc_grad):
        feats = proj_disc.encoder.forward_features(enc_in)
    logits = [head(f) for head, f in zip(proj_disc.heads, feats)]
    return logits, list(feats), (y0, x0, s, j, dy, dx, do_resize)


def _align_mask_to_view(mask_4d: torch.Tensor, meta: Optional[ViewMeta]) -> torch.Tensor:
    """Apply the exact crop & reflection shift recorded in ``ViewMeta`` to a tissue mask."""
    if meta is None:
        return mask_4d
    y0, x0, s, j, dy, dx, _ = meta
    m = mask_4d
    if y0 is not None and x0 is not None:
        m = m[..., y0 : y0 + s, x0 : x0 + s]
    if j > 0 and (dy != 0 or dx != 0):
        mh, mw = int(m.shape[-2]), int(m.shape[-1])
        m = F.pad(m, (j, j, j, j), mode="reflect")[..., j + dy : j + dy + mh, j + dx : j + dx + mw]
    return m


def _patch_s1_forward(patch_mod: nn.Module, x: torch.Tensor) -> List[torch.Tensor]:
    """Run ONLY PatchGAN scale-1 (0.5x downsampled, 98.3% Mid / 92.7% Nuc on 2688, 0 RGB s0 leak)."""
    if hasattr(patch_mod, "scales") and len(patch_mod.scales) > 1 and hasattr(patch_mod, "downsample"):
        return [patch_mod.scales[1](patch_mod.downsample(x))]
    out = patch_mod(x)
    return [out] if isinstance(out, torch.Tensor) else list(out)


def _forward_disc_with_feats(
    disc: nn.Module,
    x_m11: torch.Tensor,
    *,
    stochastic: bool,
    wavelet_disc: Optional[nn.Module] = None,
    swd_use_global: bool = False,
    patch_s1_only: bool = False,
    skip_proj_native: bool = False,
) -> Dict[str, Any]:
    """Forward discriminator branches returning logits, detached-ready proj feats, and SWD feats.

    In Frequency-Decoupled mode (``patch_s1_only=True, skip_proj_native=True, swd_use_global=True``):
      - Bypasses RGB ``PatchGAN-s0`` and ``Kaiko-Native 1:1`` (eliminating 210,000x color leak &
        tug-of-war while speeding up steps ~35% — TRAP-FD-02 & TRAP-FD-03),
      - Anchors ``SWD`` strictly to ``Kaiko-Global 224x224`` (r=0.99988 on full 30/30 cohort!).
    """
    patch_mod, proj_mod = _get_disc_parts(disc)
    logits: List[torch.Tensor] = []
    if patch_mod is not None:
        if patch_s1_only:
            logits.extend(_patch_s1_forward(patch_mod, x_m11))
        else:
            p_out = patch_mod(x_m11)
            logits.extend([p_out] if isinstance(p_out, torch.Tensor) else list(p_out))
    if wavelet_disc is not None:
        w_out = wavelet_disc(x_m11)
        logits.extend([w_out] if isinstance(w_out, torch.Tensor) else list(w_out))

    proj_feats: List[torch.Tensor] = []
    swd_feats: List[torch.Tensor] = []
    swd_meta: Optional[ViewMeta] = None
    if proj_mod is not None:
        g_logits, g_feats, g_meta = _extract_proj_view_with_meta(
            proj_mod, x_m11, native=False, stochastic=stochastic
        )
        logits.extend(g_logits)
        proj_feats.extend(g_feats)
        if bool(getattr(proj_mod, "dual_scale", False)) and (not skip_proj_native):
            n_logits, n_feats, n_meta = _extract_proj_view_with_meta(
                proj_mod, x_m11, native=True, stochastic=stochastic
            )
            logits.extend(n_logits)
            proj_feats.extend(n_feats)
            if swd_use_global:
                swd_feats = g_feats
                swd_meta = g_meta
            else:
                swd_feats = n_feats
                swd_meta = n_meta
        else:
            swd_feats = g_feats
            swd_meta = g_meta

    return {
        "logits": logits,
        "proj_feats": proj_feats,
        "swd_feats": swd_feats,
        "swd_meta": swd_meta,
    }


@torch.no_grad()
def _real_ref_logits_zero_vit(
    disc: nn.Module,
    real_b: torch.Tensor,
    real_proj_feats_det: Sequence[torch.Tensor],
    *,
    wavelet_disc: Optional[nn.Module] = None,
    real_b_wave: Optional[torch.Tensor] = None,
    patch_s1_only: bool = False,
) -> List[torch.Tensor]:
    """Compute updated ``D(real_b)`` logits after D-step with ZERO extra ViT forward passes."""
    patch_mod, proj_mod = _get_disc_parts(disc)
    outs: List[torch.Tensor] = []
    rb = real_b.detach()
    if patch_mod is not None:
        if patch_s1_only:
            outs.extend(_patch_s1_forward(patch_mod, rb))
        else:
            p_out = patch_mod(rb)
            outs.extend([p_out] if isinstance(p_out, torch.Tensor) else list(p_out))
    if wavelet_disc is not None:
        rb_w = real_b_wave.detach() if real_b_wave is not None else rb
        w_out = wavelet_disc(rb_w)
        outs.extend([w_out] if isinstance(w_out, torch.Tensor) else list(w_out))
    if proj_mod is not None:
        heads = proj_mod.heads
        n_h = len(heads)
        if real_proj_feats_det:
            outs.extend([heads[i % n_h](f) for i, f in enumerate(real_proj_feats_det)])
        else:
            outs.extend(proj_mod(rb))
    return outs


# =============================================================================
# Bank Focus-Quantile Weighting (Non-Invasive, Streaming-Safe)
# =============================================================================
def compute_he_bank_focus_weights(
    bank_dir: Path,
    split: str,
    mag: str,
    *,
    drop_pct: float = 20.0,
    abs_min_lap: Optional[float] = None,
    soft_gamma: float = 0.35,
    cache_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Scan ``{split}_he.npy`` via memmap chunks and build stratified focus sampling weights.

    Returns ``(weights_full_len, qc_summary)`` where dropped out-of-focus crops receive weight
    ``0.0`` and kept crops receive continuous soft weights in ``[0.50, 2.00]``. Respects
    1:1 sensor LapVar (Invariant #2) and chunked memmap streaming (Invariant #3).
    """
    he_path = Path(bank_dir) / f"{split}_he.npy"
    mm = np.load(str(he_path), mmap_mode="r")
    n_b = int(mm.shape[0])
    if n_b == 0:
        return np.empty((0,), dtype=np.float32), {}

    # Reuse precomputed weights from bank_dir or cache_dir if length matches
    sidecar_bank = Path(bank_dir) / f"{split}_he_focus_weight.npy"
    if sidecar_bank.is_file():
        arr = np.load(str(sidecar_bank)).reshape(-1).astype(np.float32)
        if arr.shape[0] == n_b and float(arr.sum()) > 0.0:
            return arr, {"qc_mode": "loaded_bank_sidecar", "n": n_b}

    cache_npy = (Path(cache_dir) / f"{split}_he_focus_gate_weights.npy") if cache_dir else None
    cache_qc = (Path(cache_dir) / f"{split}_focus_gate_qc.json") if cache_dir else None
    if cache_npy is not None and cache_npy.is_file():
        arr = np.load(str(cache_npy)).reshape(-1).astype(np.float32)
        if arr.shape[0] == n_b and float(arr.sum()) > 0.0:
            qc_loaded: Dict[str, object] = {"qc_mode": "loaded_run_cache", "n": n_b}
            if cache_qc is not None and cache_qc.is_file():
                try:
                    qc_loaded = json.loads(cache_qc.read_text(encoding="utf-8"))
                except Exception:
                    pass
            return arr, qc_loaded

    dev = device if device is not None else torch.device("cpu")
    lap_vars = np.zeros(n_b, dtype=np.float64)
    is_borders = np.zeros(n_b, dtype=bool)
    chunk_sz = 64

    def _lap_one(args: Tuple[np.ndarray, np.ndarray]) -> float:
        crop_u8, mask_b = args
        return tissue_masked_laplacian_var(crop_u8, mask_b, erode_px=2)

    max_workers = min(8, max(1, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for s in range(0, n_b, chunk_sz):
            e = min(n_b, s + chunk_sz)
            blk = np.array(mm[s:e], dtype=np.uint8, copy=True)
            h, w = int(blk.shape[1]), int(blk.shape[2])
            t = torch.from_numpy(blk).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
            ds = 4 if min(h, w) >= 128 else 1
            t_sm = F.avg_pool2d(t, ds) if ds > 1 else t
            with torch.no_grad():
                _, m_tis, _ = white_balance_he_and_chromatic_mask(t_sm)
                # Fallback per-sample to adaptive tissue mask if chromatic mask is empty
                flat_max = m_tis.amax(dim=(1, 2, 3))
                if bool((flat_max < 0.05).any().item()):
                    _, m_adp = compute_adaptive_tissue_glass_masks(t_sm)
                    need_fb = (flat_max < 0.05).view(-1, 1, 1, 1)
                    m_tis = torch.where(need_fb, m_adp, m_tis)
                if ds > 1:
                    m_full = F.interpolate(m_tis, size=(h, w), mode="nearest")
                else:
                    m_full = m_tis
                masks_bool = (m_full[:, 0] > 0.35).cpu().numpy()

            fracs = masks_bool.mean(axis=(1, 2))
            is_borders[s:e] = fracs < 0.50
            vals = list(pool.map(_lap_one, [(blk[i], masks_bool[i]) for i in range(e - s)]))
            lap_vars[s:e] = vals

    eff_abs_min = (
        float(abs_min_lap)
        if (abs_min_lap is not None and float(abs_min_lap) >= 0.0)
        else (45.0 if str(mag).upper() == "4X" else 25.0)
    )
    pat_hashes = _load_he_patient_hashes(Path(bank_dir), split, n_b)
    keep_idx, w_soft, qc = stratified_focus_quantile_gate(
        lap_vars,
        is_borders,
        patient_hashes=pat_hashes,
        drop_pct=float(drop_pct),
        abs_min_lap=eff_abs_min,
        soft_gamma=float(soft_gamma),
    )
    full_w = np.zeros(n_b, dtype=np.float32)
    full_w[keep_idx] = w_soft

    if cache_npy is not None:
        cache_npy.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_npy.with_name(cache_npy.stem + ".tmp.npy")
        np.save(str(tmp), full_w)
        os.replace(tmp, cache_npy)
    if cache_qc is not None:
        cache_qc.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return full_w, qc


class FocusWeightedBankDataset(BankDataset):
    """BankDataset with stratified focus-quantile weights + optional Dual-Stream Native HF (TRAP-FD-01)."""

    def __init__(
        self,
        *args: Any,
        he_focus_weights: Optional[np.ndarray] = None,
        dual_stream_native_hf: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dual_stream_native_hf = bool(dual_stream_native_hf)
        self._he_is_native = np.ones(self.n_b, dtype=np.float64)
        flag_path = self.dir / f"{self.split}_he_is_native.npy"
        if flag_path.is_file():
            try:
                arr = np.load(str(flag_path)).reshape(-1)
                if arr.shape[0] == self.n_b:
                    self._he_is_native = (arr > 0).astype(np.float64)
            except Exception:
                pass
        base = np.ones(self.n_b, dtype=np.float64)
        if self._b_indices is not None:
            base[:] = 0.0
            base[self._b_indices] = 1.0
        elif self._b_cdf is not None:
            base = np.diff(np.concatenate(([0.0], self._b_cdf)))
        if he_focus_weights is not None:
            fw = np.asarray(he_focus_weights, dtype=np.float64).reshape(-1)
            if fw.shape[0] != self.n_b:
                raise ValueError(f"he_focus_weights length {fw.shape[0]} != n_b {self.n_b}")
            comb = np.maximum(0.0, base * np.maximum(0.0, fw))
            total = float(comb.sum())
            if total > 0.0:
                self._b_indices = None
                self._b_cdf = np.cumsum(comb) / total
                base = comb

        self._b_hf_cdf: Optional[np.ndarray] = None
        if self.dual_stream_native_hf:
            hf_w = np.maximum(0.0, base * self._he_is_native)
            # Apply 1/sqrt(N_p) patient balance on native HF stream when patient hashes exist
            pat_hashes = _load_he_patient_hashes(self.dir, self.split, self.n_b)
            if pat_hashes is not None and float(hf_w.sum()) > 0.0:
                from .curriculum_sampler import compute_patient_balance_weights, encode_patient_ids

                pids = encode_patient_ids(pat_hashes, self.n_b)
                hf_w = hf_w * compute_patient_balance_weights(pids, patient_power=0.5, active_mask=(hf_w > 0.0))
            hf_tot = float(hf_w.sum())
            if hf_tot > 0.0:
                self._b_hf_cdf = np.cumsum(hf_w) / hf_tot
                self._b_hf_cdf[-1] = 1.0

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if not self.dual_stream_native_hf:
            return super().__getitem__(idx)
        self._open()
        assert self._a is not None and self._b is not None
        eff_idx = int(idx) + self.offset
        mix = ((self.seed * 1000003) ^ (eff_idx * 2654435761)) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(mix)
        a_idx = int(rng.integers(0, self.n_a))
        if self._b_indices is not None:
            b_idx = int(self._b_indices[int(rng.integers(0, len(self._b_indices)))])
        elif self._b_cdf is not None:
            b_idx = min(int(np.searchsorted(self._b_cdf, float(rng.random()), side="right")), self.n_b - 1)
        else:
            b_idx = int(rng.integers(0, self.n_b))
        if self._b_hf_cdf is not None:
            bhf_idx = min(int(np.searchsorted(self._b_hf_cdf, float(rng.random()), side="right")), self.n_b - 1)
        else:
            bhf_idx = b_idx
        return {
            "A": self._crop(self._a[a_idx], rng, is_tho=True),
            "B": self._crop(self._b[b_idx], rng, is_tho=False),
            "B_hf": self._crop(self._b[bhf_idx], rng, is_tho=False),
        }


# =============================================================================
# SOTA v5 Trainer
# =============================================================================
class SotaV5Trainer(Trainer):
    """HE-CUT v5 Trainer integrating R3GAN-Proj, Tissue-SWD, Chromatin Contrast & Focus Gate."""

    def __init__(self, a: argparse.Namespace) -> None:
        super().__init__(a)
        ensure_spectral_norm_initialized(self.D)

        self.gan_loss_mode = str(getattr(a, "gan_loss", "r3gan")).strip().lower()
        self.r3gan = R3GANProjLoss(
            gamma_pix_min=float(getattr(a, "r3_gamma_pix_min", 0.25)),
            gamma_pix_max=float(getattr(a, "r3_gamma_pix_max", 1.0)),
            gamma_feat_min=float(getattr(a, "r3_gamma_feat_min", 0.15)),
            gamma_feat_max=float(getattr(a, "r3_gamma_feat_max", 0.50)),
            burn_in=int(getattr(a, "r3_burn_in", 500)),
            ramp_iters=int(getattr(a, "r3_ramp_iters", 2500)),
            gp_mode=str(getattr(a, "r3_gp_mode", "split_exact")),
        ).to(self.dev)
        self.r3_reg_every = max(1, int(getattr(a, "r3_reg_every", 8)))

        self.lambda_swd = float(getattr(a, "lambda_swd", 1.0))
        self.swd_loss = TissueStratifiedPatchSWDLoss(
            num_projections=int(getattr(a, "swd_proj", 128)),
            num_quantiles=int(getattr(a, "swd_quantiles", 256)),
            tissue_thresh=float(getattr(a, "swd_tissue_thresh", 0.35)),
        ).to(self.dev)

        self.lambda_chromatin = float(getattr(a, "lambda_chromatin", 0.15))
        self.chrom_loss = BeerLambertChromatinContrastLoss(
            mag=str(a.mag),
            deadzone=float(getattr(a, "chromatin_deadzone", 0.08)),
        ).to(self.dev)

        self.lambda_fold_cap = float(getattr(a, "lambda_fold_cap", 0.20))
        self.fold_cap_loss = TissueFoldSaturationCapLoss(
            min_od_cap=float(getattr(a, "fold_cap_min_od", 1.28)),
            quantile=float(getattr(a, "fold_cap_quantile", 0.99)),
            mag=str(a.mag),
        ).to(self.dev)

        self.lambda_gi_cytology = float(getattr(a, "lambda_gi_cytology", 0.20))
        self.gi_cytology_loss = GICytologyStrayLightLoss(
            mag=str(a.mag),
            deadzone=float(getattr(a, "gi_cytology_deadzone", 0.06)),
        ).to(self.dev)
        self.he_native_hf_only = bool(getattr(a, "he_native_hf_only", 0))

        self.wavelet_disc: Optional[HaarWaveletHFDiscriminator] = None
        # Auto-enable DC-free HaarWaveletHFDiscriminator in Frequency-Decoupled mode (TRAP-FD-03)
        if bool(getattr(a, "d_wavelet", 0)) or self.he_native_hf_only:
            self.wavelet_disc = HaarWaveletHFDiscriminator(
                in_ch=3, ndf=max(16, int(a.ndf) * 3 // 4), phase_jitter=True
            ).to(self.dev)
            self.opt_d.add_param_group(
                {
                    "params": list(self.wavelet_disc.parameters()),
                    "lr": float(a.lr) * float(getattr(a, "lr_d_mult", 0.5)),
                    "group_name": "d",
                    "lr_mult": 1.0,
                }
            )

        self.d_burnin_iters = max(0, int(getattr(a, "d_burnin_iters", 250)))
        self.lr_d_mult = float(getattr(a, "lr_d_mult", 0.5))
        self.lr_schedule = str(getattr(a, "lr_schedule", "cosine")).strip().lower()
        self.min_lr_ratio = float(getattr(a, "min_lr_ratio", 0.20))

        # Decoupled StyleGAN2/R3GAN lazy-regularization optimizer (HIGH-W2-03):
        # Keeps opt_d's Adam second moment v_t 100% isolated from periodic k*gp_pen spikes.
        self._lazy_c = float(self.r3_reg_every) / float(self.r3_reg_every + 1)
        reg_groups = [
            {
                "params": list(pg["params"]),
                "lr": float(pg["lr"]) * self._lazy_c,
                "group_name": pg.get("group_name", "d"),
                "lr_mult": float(pg.get("lr_mult", 1.0)),
            }
            for pg in self.opt_d.param_groups
        ]
        self.opt_d_reg = torch.optim.Adam(
            reg_groups,
            lr=float(a.lr) * self.lr_d_mult * self._lazy_c,
            betas=(0.5 ** self._lazy_c, 0.999 ** self._lazy_c),
        )

    def lr_at(self, it: int) -> float:
        if self.lr_schedule == "cosine":
            return lr_cosine_with_floor(
                it,
                self.a.iters,
                self.a.lr,
                decay_start=self.a.decay_start,
                min_lr_ratio=self.min_lr_ratio,
            )
        return super().lr_at(it)

    def state(self) -> dict:
        st = super().state()
        st["warm_started"] = bool(self._warm_started)
        st["opt_d_reg"] = self.opt_d_reg.state_dict()
        st["chrom_loss"] = self.chrom_loss.state_dict()
        st["fold_cap_loss"] = self.fold_cap_loss.state_dict()
        st["gi_cytology_loss"] = self.gi_cytology_loss.state_dict()
        if self.wavelet_disc is not None:
            st["wavelet_disc"] = self.wavelet_disc.state_dict()
        st["sota_v5"] = True
        return st

    def try_resume(self) -> None:
        # Single-pass checkpoint load (MED-W2-03: no double torch.load; preserves warm_started & opt_d_reg)
        candidates: List[Path] = []
        if self.drive:
            candidates.append(self.drive / "last.pth")
        candidates.append(self.run / "last.pth")
        best_src: Optional[Path] = None
        best_st: Optional[dict] = None
        best_it = -1
        for src in candidates:
            if not src.is_file():
                continue
            try:
                st = torch.load(src, map_location=self.dev, weights_only=False)
                iv = int(st["it"])
                if iv > best_it:
                    best_it = iv
                    best_src = src
                    best_st = st
            except Exception as exc:
                print(f"[resume] skipping unreadable checkpoint {src}: {exc}", flush=True)
        if best_st is None or best_src is None:
            return

        self.G.load_state_dict(best_st["G"])
        self.D.load_state_dict(best_st["D"])
        self.Fm.load_state_dict(best_st["F"])
        self.G_ema.load_state_dict(best_st["G_ema"])
        self.G_ema.eval()
        for p in self.G_ema.parameters():
            p.requires_grad_(False)
        if self.wavelet_disc is not None and "wavelet_disc" in best_st:
            self.wavelet_disc.load_state_dict(best_st["wavelet_disc"])
        self.opt_g.load_state_dict(best_st["opt_g"])
        self.opt_d.load_state_dict(best_st["opt_d"])
        if "opt_d_reg" in best_st:
            try:
                self.opt_d_reg.load_state_dict(best_st["opt_d_reg"])
            except Exception:
                pass
        self.opt_f.load_state_dict(best_st["opt_f"])
        if "lecam" in best_st:
            self.lecam.load_state_dict(best_st["lecam"])
        if "freeze" in best_st:
            self.freeze.load_state_dict(best_st["freeze"])
        if self.phase2 is not None and "phase2" in best_st:
            self.phase2.load_state_dict(best_st["phase2"])
        if "scaler_d" in best_st:
            self.scaler_d.load_state_dict(best_st["scaler_d"])
        if "scaler_g" in best_st:
            self.scaler_g.load_state_dict(best_st["scaler_g"])
        if "chrom_loss" in best_st:
            self.chrom_loss.load_state_dict(best_st["chrom_loss"])
        if "fold_cap_loss" in best_st:
            self.fold_cap_loss.load_state_dict(best_st["fold_cap_loss"])
        if "gi_cytology_loss" in best_st:
            self.gi_cytology_loss.load_state_dict(best_st["gi_cytology_loss"])
        if "warm_started" in best_st:
            self._warm_started = bool(best_st["warm_started"])
        if "best_kid" in best_st:
            self.best_kid = float(best_st["best_kid"])
        if "best_it" in best_st:
            self.best_it = int(best_st["best_it"])
        if "rng_torch" in best_st:
            try:
                rng_t = best_st["rng_torch"]
                if isinstance(rng_t, torch.Tensor):
                    torch.set_rng_state(rng_t.cpu())
            except Exception:
                pass
        if self.dev.type == "cuda" and "rng_cuda" in best_st:
            try:
                torch.cuda.set_rng_state_all([t.cpu() for t in best_st["rng_cuda"]])
            except Exception:
                pass
        if "rng_numpy" in best_st:
            try:
                np.random.set_state(best_st["rng_numpy"])
            except Exception:
                pass
        if "rng_python" in best_st:
            try:
                random.setstate(best_st["rng_python"])
            except Exception:
                pass

        self.it = best_it
        self.freeze.apply(self.it, self.lr_at(self.it), opt_g=self.opt_g, opt_d=self.opt_d, training=False)
        print(
            f"[resume] from {best_src} at iter {self.it} "
            f"(best_kid={self.best_kid:.4f}, warm_started={self._warm_started})",
            flush=True,
        )
        for f in ("log.jsonl", "eval.jsonl", "eval_ref.json", "g_ema_best.pth"):
            if self.drive and (self.drive / f).exists() and not (self.run / f).exists():
                try:
                    shutil.copyfile(self.drive / f, self.run / f)
                except OSError:
                    pass

    def step(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        pair_batch: Optional[Dict[str, torch.Tensor]] = None,
        real_b_hf: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        a, bsz = self.a, int(real_a.shape[0])
        lr = self.lr_at(self.it)
        in_burnin = self.it < self.d_burnin_iters

        for g in self.opt_f.param_groups:
            g["lr"] = lr
        if self.phase2 is not None:
            self.phase2.train()
            self.phase2.set_lr(lr)

        if in_burnin:
            self.G.eval()
        else:
            self.G.train()
        self.Fm.train()
        self.D.train()
        self.D.requires_grad_(True)
        if self.wavelet_disc is not None:
            self.wavelet_disc.train()
            self.wavelet_disc.requires_grad_(True)

        self.freeze.apply(self.it, lr, opt_g=self.opt_g, opt_d=self.opt_d, training=(not in_burnin))
        # Asymmetric TTUR: lr_D = lr_d_mult * lr_G; sync decoupled lazy GP optimizer LR
        for pg, pg_reg in zip(self.opt_d.param_groups, self.opt_d_reg.param_groups):
            pg["lr"] = float(pg["lr"]) * self.lr_d_mult
            pg_reg["lr"] = float(pg["lr"]) * self._lazy_c

        layers = self.G.nce_layers
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        # Forward G (no grad during burn-in so G & its BN stats remain untouched!)
        with torch.set_grad_enabled(not in_burnin), ac:
            fake_b, fk_raw = self.G.forward_with_feats(real_a, layers)
        fk = [f.detach() for f in fk_raw]

        idt_b: Optional[torch.Tensor] = None
        fk2: Optional[List[torch.Tensor]] = None
        if a.lambda_idt > 0:
            with torch.set_grad_enabled(not in_burnin), _freeze_bn_stats(self.G), ac:
                idt_b, fk2_raw = self.G.forward_with_feats(real_b, layers)
            fk2 = [f.detach() for f in fk2_raw]

        # Precompute adaptive tissue/glass masks once per step (reused by SWD, Chromatin, GI-Cytology & Glass)
        need_masks = (
            float(getattr(a, "lambda_glass", 0.0)) > 0.0
            or self.lambda_swd > 0.0
            or self.lambda_chromatin > 0.0
            or self.lambda_fold_cap > 0.0
            or self.lambda_gi_cytology > 0.0
        )
        m_glass_a: Optional[torch.Tensor] = None
        m_tis_a: Optional[torch.Tensor] = None
        m_glass_b: Optional[torch.Tensor] = None
        m_tis_b: Optional[torch.Tensor] = None
        m_glass_hf: Optional[torch.Tensor] = None
        m_tis_hf: Optional[torch.Tensor] = None
        use_fd = bool(self.he_native_hf_only and real_b_hf is not None)
        if need_masks:
            with torch.no_grad():
                ra_01 = (real_a.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
                rb_01 = (real_b.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
                m_glass_a, m_tis_a = compute_adaptive_tissue_glass_masks(ra_01)
                # Use H&E-aware chromatic mask for real_b so pale pink Eosin stroma is never treated as glass
                m_glass_b, m_tis_b = _compute_he_tissue_glass_masks(rb_01)
                if use_fd and real_b_hf is not None:
                    rhf_01 = (real_b_hf.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
                    m_glass_hf, m_tis_hf = _compute_he_tissue_glass_masks(rhf_01)

        # ---------------------------------------------------------------------
        # 1) Discriminator step (R3GAN-Proj + Decoupled Lazy R1/R2 + TRAP-FD-01..03)
        # ---------------------------------------------------------------------
        patch_mod, proj_mod = _get_disc_parts(self.D)
        proj_heads = getattr(proj_mod, "heads", None) if proj_mod is not None else None
        lambda_lecam = float(getattr(a, "lambda_lecam", 0.0))
        real_proj_feats_det: List[torch.Tensor] = []
        fake_proj_feats_det: List[torch.Tensor] = []
        real_swd_feats_det: List[torch.Tensor] = []
        real_swd_meta: Optional[ViewMeta] = None
        gp_logs: Dict[str, float] = {}

        if self.freeze.has_trainable_d(self.it):
            with ac:
                if use_fd and real_b_hf is not None:
                    # Frequency-Decoupled Dual-Stream (TRAP-FD-01..03):
                    # - real_b (30/30 BN) -> Kaiko-Global (224x224) + SWD(g_feats) + PatchGAN-s1 (192px)
                    # - real_b_hf (16/16 native 3840) -> DC-free HaarWaveletHFDiscriminator ONLY (rel_DC=2e-6!)
                    d_pack = _forward_disc_with_feats(
                        self.D,
                        torch.cat([real_b, fake_b.detach()], dim=0),
                        stochastic=True,
                        wavelet_disc=None,
                        swd_use_global=True,
                        patch_s1_only=True,
                        skip_proj_native=True,
                    )
                    d_macro = d_pack["logits"]
                    d_real = [o[:bsz].float() for o in d_macro]
                    d_fake = [o[bsz:].float() for o in d_macro]
                    if self.wavelet_disc is not None:
                        w_both = self.wavelet_disc(torch.cat([real_b_hf, fake_b.detach()], dim=0))
                        w_r = [o[:bsz].float() for o in w_both]
                        w_f = [o[bsz:].float() for o in w_both]
                        # Insert Wavelet logits right after PatchGAN to match [PatchGAN, Wavelet, Kaiko] order (BUG-W51-02)
                        n_p = max(0, len(d_macro) - len(d_pack["proj_feats"]))
                        d_real = d_real[:n_p] + w_r + d_real[n_p:]
                        d_fake = d_fake[:n_p] + w_f + d_fake[n_p:]
                else:
                    d_pack = _forward_disc_with_feats(
                        self.D,
                        torch.cat([real_b, fake_b.detach()], dim=0),
                        stochastic=True,
                        wavelet_disc=self.wavelet_disc,
                        swd_use_global=self.he_native_hf_only,
                        patch_s1_only=self.he_native_hf_only,
                        skip_proj_native=self.he_native_hf_only,
                    )
                    d_both = d_pack["logits"]
                    d_real = [o[:bsz].float() for o in d_both]
                    d_fake = [o[bsz:].float() for o in d_both]

                real_proj_feats_det = [f[:bsz].detach() for f in d_pack["proj_feats"]]
                fake_proj_feats_det = [f[bsz:].detach() for f in d_pack["proj_feats"]]
                real_swd_feats_det = [f[:bsz].detach() for f in d_pack["swd_feats"]]
                real_swd_meta = d_pack["swd_meta"]

                if self.gan_loss_mode == "r3gan":
                    loss_d_gan = self.r3gan.d_loss(d_real, d_fake)
                else:
                    loss_d_gan = lsgan_d_loss(d_real, d_fake)

                if lambda_lecam > 0.0:
                    loss_lecam = self.lecam(d_real, d_fake)
                    loss_d = loss_d_gan + lambda_lecam * loss_lecam
                else:
                    loss_lecam = torch.zeros((), device=self.dev)
                    loss_d = loss_d_gan

            # 1a) Pure GAN (+ optional LeCam) D update on opt_d (uncontaminated Adam v_t!)
            self.opt_d.zero_grad(set_to_none=True)
            self.scaler_d.scale(loss_d).backward()
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()

            # 1b) Decoupled Lazy Split-Space R1/R2 every r3_reg_every steps on dedicated opt_d_reg (HIGH-W2-03)
            if self.gan_loss_mode == "r3gan" and (self.it % self.r3_reg_every == 0):
                disc_fn_ar = (
                    (lambda u: _forward_disc_with_feats(
                        self.D,
                        u,
                        stochastic=False,
                        wavelet_disc=self.wavelet_disc,
                        patch_s1_only=self.he_native_hf_only,
                        skip_proj_native=self.he_native_hf_only,
                    )["logits"])
                    if self.r3gan.gp_mode == "approx_ar12"
                    else None
                )
                fd_patch_fn = (
                    (lambda u: _patch_s1_forward(patch_mod, u))
                    if (self.he_native_hf_only and patch_mod is not None)
                    else None
                )
                gp_pen, gp_logs = self.r3gan.r1_r2_penalty(
                    patch_disc=patch_mod,
                    proj_heads=proj_heads,
                    real_img=real_b,
                    fake_img=fake_b,
                    real_feats=real_proj_feats_det,
                    fake_feats=fake_proj_feats_det,
                    it=self.it,
                    wavelet_disc=self.wavelet_disc,
                    real_img_wave=(real_b_hf if use_fd else None),
                    patch_fn=fd_patch_fn,
                    disc_fn=disc_fn_ar,
                    d_real=[o.detach() for o in d_real],
                    d_fake=[o.detach() for o in d_fake],
                )
                self.opt_d_reg.zero_grad(set_to_none=True)
                self.scaler_d.scale(float(self.r3_reg_every) * gp_pen).backward()
                self.scaler_d.step(self.opt_d_reg)
                self.scaler_d.update()
        else:
            loss_d_gan = torch.zeros((), device=self.dev)
            loss_lecam = torch.zeros((), device=self.dev)
            # Keep SWD active even on steps where D is frozen (OPUS-MED-05)
            if self.lambda_swd > 0.0 and not in_burnin and proj_mod is not None:
                with torch.no_grad(), ac:
                    r_pack = _forward_disc_with_feats(
                        self.D,
                        real_b,
                        stochastic=True,
                        swd_use_global=self.he_native_hf_only,
                        patch_s1_only=self.he_native_hf_only,
                        skip_proj_native=self.he_native_hf_only,
                    )
                real_proj_feats_det = [f.detach() for f in r_pack["proj_feats"]]
                real_swd_feats_det = [f.detach() for f in r_pack["swd_feats"]]
                real_swd_meta = r_pack["swd_meta"]

        # ---------------------------------------------------------------------
        # 2) Generator + Fm step (burn-in updates Fm only, freezes G & G_ema!)
        # ---------------------------------------------------------------------
        self.D.eval()
        self.D.requires_grad_(False)
        if self.wavelet_disc is not None:
            self.wavelet_disc.eval()
            self.wavelet_disc.requires_grad_(False)

        nce_mode = str(getattr(a, "nce_mode", "all") or "all").strip().lower()
        pool2_nce = nce_mode == "deep_pool2"

        def _maybe_pool2(feats: List[torch.Tensor]) -> List[torch.Tensor]:
            if not pool2_nce:
                return feats
            return [
                F.avg_pool2d(f, 2, 2) if (f.shape[-2] >= 4 and f.shape[-1] >= 4) else f
                for f in feats
            ]

        loss_gan = torch.zeros((), device=self.dev)
        loss_swd = torch.zeros((), device=self.dev)
        loss_chrom = torch.zeros((), device=self.dev)
        loss_fold = torch.zeros((), device=self.dev)
        loss_gi = torch.zeros((), device=self.dev)
        loss_glass = torch.zeros((), device=self.dev)
        chrom_logs: Dict[str, float] = {}
        fold_logs: Dict[str, float] = {}
        gi_logs: Dict[str, float] = {}
        p2_logs: Dict[str, float] = {}

        if in_burnin:
            # Warm up Chromatin (FD split: lap from native B_hf, macro from 30/30 B), Fold-Cap & GI-Cytology
            if self.lambda_chromatin > 0.0 and m_tis_b is not None and m_glass_b is not None:
                if use_fd and real_b_hf is not None and m_tis_hf is not None and m_glass_hf is not None:
                    self.chrom_loss.update_real_stats(real_b, m_tis_b, m_glass_b, update_lap=False, update_macro=True)
                    self.chrom_loss.update_real_stats(real_b_hf, m_tis_hf, m_glass_hf, update_lap=True, update_macro=False)
                else:
                    self.chrom_loss.update_real_stats(real_b, m_tis_b, m_glass_b)
            if self.lambda_fold_cap > 0.0 and m_tis_b is not None and m_glass_b is not None:
                self.fold_cap_loss.update_real_stats(real_b, m_tis_b, m_glass_b)
            if self.lambda_gi_cytology > 0.0 and m_tis_b is not None and m_glass_b is not None:
                self.gi_cytology_loss.update_real_stats(real_b, m_tis_b, m_glass_b)

            with ac:
                with torch.no_grad(), _freeze_bn_stats(self.G):
                    fq_det = self.G.encode(fake_b.detach(), layers)
                fk_use = _maybe_pool2(fk)
                fq_use = _maybe_pool2([f.detach() for f in fq_det])
                with torch.no_grad():
                    sk, ids = self.Fm(fk_use, a.num_patches)
                sq, _ = self.Fm(fq_use, a.num_patches, ids)
                loss_nce = multilayer_nce(self.nce, sq, sk, bsz)

                loss_idt = torch.zeros((), device=self.dev)
                if idt_b is not None and fk2 is not None:
                    with torch.no_grad(), _freeze_bn_stats(self.G):
                        fq2_det = self.G.encode(idt_b.detach(), layers)
                    fk2_use = _maybe_pool2(fk2)
                    fq2_use = _maybe_pool2([f.detach() for f in fq2_det])
                    with torch.no_grad():
                        sk2, ids2 = self.Fm(fk2_use, a.num_patches)
                    sq2, _ = self.Fm(fq2_use, a.num_patches, ids2)
                    loss_idt = multilayer_nce(self.nce, sq2, sk2, bsz)

                loss_fm = a.lambda_nce * loss_nce + a.lambda_idt * loss_idt

            self.opt_f.zero_grad(set_to_none=True)
            self.scaler_g.scale(loss_fm).backward()
            self.scaler_g.step(self.opt_f)
            self.scaler_g.update()
        else:
            run_p2 = self.phase2 is not None and pair_batch is not None
            lambda_glass = float(getattr(a, "lambda_glass", 0.0))

            with ac:
                g_pack = _forward_disc_with_feats(
                    self.D,
                    fake_b,
                    stochastic=True,
                    wavelet_disc=self.wavelet_disc,
                    swd_use_global=self.he_native_hf_only,
                    patch_s1_only=self.he_native_hf_only,
                    skip_proj_native=self.he_native_hf_only,
                )
                d_fake_g = g_pack["logits"]
                if self.gan_loss_mode == "r3gan":
                    d_real_ref = _real_ref_logits_zero_vit(
                        self.D,
                        real_b,
                        real_proj_feats_det,
                        wavelet_disc=self.wavelet_disc,
                        real_b_wave=(real_b_hf if use_fd else None),
                        patch_s1_only=self.he_native_hf_only,
                    )
                    loss_gan = self.r3gan.g_loss(d_fake_g, d_real_ref)
                else:
                    loss_gan = lsgan_g_loss(d_fake_g)

                with _freeze_bn_stats(self.G):
                    fq = self.G.encode(fake_b, layers)
                fk_use = _maybe_pool2(fk)
                fq_use = _maybe_pool2(fq)
                with torch.no_grad():
                    sk, ids = self.Fm(fk_use, a.num_patches)
                sq, _ = self.Fm(fq_use, a.num_patches, ids)
                loss_nce = multilayer_nce(self.nce, sq, sk, bsz)

                loss_idt = torch.zeros((), device=self.dev)
                if idt_b is not None and fk2 is not None:
                    with _freeze_bn_stats(self.G):
                        fq2 = self.G.encode(idt_b, layers)
                    fk2_use = _maybe_pool2(fk2)
                    fq2_use = _maybe_pool2(fq2)
                    with torch.no_grad():
                        sk2, ids2 = self.Fm(fk2_use, a.num_patches)
                    sq2, _ = self.Fm(fq2_use, a.num_patches, ids2)
                    loss_idt = multilayer_nce(self.nce, sq2, sk2, bsz)

                loss_g = a.lambda_gan * loss_gan + a.lambda_nce * loss_nce + a.lambda_idt * loss_idt

                # Tissue-Stratified Patch-Token SWD (reuses ViT tokens from g_pack & D-step!)
                # Mask SWD grad at fake_b with m_tis_a so ViT global self-attention leaks 0.000000
                # gradient onto empty glass pixels (OPUS-CRIT-02), without affecting loss_gan.
                if self.lambda_swd > 0.0 and g_pack["swd_feats"] and real_swd_feats_det:
                    m_tis_fake_al = _align_mask_to_view(m_tis_a, g_pack["swd_meta"]) if m_tis_a is not None else None
                    m_tis_real_al = _align_mask_to_view(m_tis_b, real_swd_meta) if m_tis_b is not None else None
                    loss_swd = self.swd_loss(
                        g_pack["swd_feats"],
                        real_swd_feats_det,
                        fake_tissue_mask=m_tis_fake_al,
                        real_tissue_mask=m_tis_real_al,
                    )
                    if m_tis_a is not None and fake_b.requires_grad and loss_swd.requires_grad:
                        g_scale = float(self.scaler_g.get_scale()) if self.scaler_g.is_enabled() else 1.0
                        g_swd = torch.autograd.grad(
                            (self.lambda_swd * g_scale) * loss_swd,
                            fake_b,
                            retain_graph=True,
                            only_inputs=True,
                            allow_unused=True,
                        )[0]
                        if g_swd is not None:
                            g_swd_masked = (g_swd.detach().float() / max(g_scale, 1.0)) * m_tis_a.detach().float()
                            loss_g = loss_g + (fake_b.float() * g_swd_masked).sum()
                    else:
                        loss_g = loss_g + self.lambda_swd * loss_swd

                # Beer-Lambert Chromatin Contrast Loss (0.0 glass grad; FD split: lap from B_hf, macro from 30/30 B)
                if (
                    self.lambda_chromatin > 0.0
                    and m_tis_a is not None
                    and m_glass_a is not None
                    and m_tis_b is not None
                    and m_glass_b is not None
                ):
                    loss_chrom, chrom_logs = self.chrom_loss(
                        fake_b,
                        real_b,
                        m_tis_a,
                        m_glass_a,
                        m_tis_b,
                        m_glass_b,
                        real_b_hf=(real_b_hf if use_fd else None),
                        m_tis_hf=(m_tis_hf if use_fd else None),
                        m_glass_hf=(m_glass_hf if use_fd else None),
                    )
                    loss_g = loss_g + self.lambda_chromatin * loss_chrom

                # Upper-Tail Tissue-Fold Saturation Cap (0.0 glass grad, full 30/30 cohort, NX7 §2.2)
                if (
                    self.lambda_fold_cap > 0.0
                    and m_tis_a is not None
                    and m_glass_a is not None
                    and m_tis_b is not None
                    and m_glass_b is not None
                ):
                    loss_fold, fold_logs = self.fold_cap_loss(
                        fake_b, real_b, m_tis_a, m_glass_a, m_tis_b, m_glass_b
                    )
                    loss_g = loss_g + self.lambda_fold_cap * loss_fold

                # Wave-5.1 GI Cytology & Stray-Light Loss (0.0 glass grad, CARBON §2.3)
                if (
                    self.lambda_gi_cytology > 0.0
                    and m_tis_a is not None
                    and m_glass_a is not None
                    and m_tis_b is not None
                    and m_glass_b is not None
                ):
                    loss_gi, gi_logs = self.gi_cytology_loss(
                        real_a, fake_b, real_b, m_tis_a, m_glass_a, m_tis_b, m_glass_b
                    )
                    loss_g = loss_g + self.lambda_gi_cytology * loss_gi

                # Eroded empty-glass chroma/darkness guard
                if lambda_glass > 0.0 and m_glass_a is not None:
                    with torch.no_grad():
                        m_glass_eroded = 1.0 - F.max_pool2d(1.0 - m_glass_a, 11, stride=1, padding=5)
                    if float(m_glass_eroded.sum().item()) > 16.0:
                        fake_01 = (fake_b.float() + 1.0) * 0.5
                        pen = (
                            F.relu((fake_01[:, 0:1] - fake_01[:, 1:2]).abs() - 0.035)
                            + F.relu((fake_01[:, 2:3] - 0.5 * (fake_01[:, 0:1] + fake_01[:, 1:2])).abs() - 0.045)
                            + F.relu(
                                0.42 - (0.299 * fake_01[:, 0:1] + 0.587 * fake_01[:, 1:2] + 0.114 * fake_01[:, 2:3])
                            )
                        )
                        loss_glass = (pen * m_glass_eroded).sum() / m_glass_eroded.sum().clamp_min(1.0)
                        loss_g = loss_g + lambda_glass * loss_glass

                if run_p2 and self.phase2 is not None and pair_batch is not None:
                    ap = pair_batch["Ap"].to(self.dev, non_blocking=True)
                    bp = pair_batch["Bp"].to(self.dev, non_blocking=True)
                    iou = pair_batch.get("iou")
                    if iou is not None:
                        iou = iou.to(self.dev, non_blocking=True)
                    loss_p2, p2_logs = self.phase2.compute(ap, None, bp, self.it, pair_iou=iou)
                    loss_g = loss_g + loss_p2

            train_g = self.freeze.has_trainable_g(self.it)
            if train_g:
                self.opt_g.zero_grad(set_to_none=True)
            self.opt_f.zero_grad(set_to_none=True)
            if run_p2 and self.phase2 is not None:
                self.phase2.zero_grad()
            self.scaler_g.scale(loss_g).backward()
            if train_g:
                self.scaler_g.step(self.opt_g)
            self.scaler_g.step(self.opt_f)
            if run_p2 and self.phase2 is not None:
                self.phase2.step(self.scaler_g)
            self.scaler_g.update()

            # Warm-start-safe EMA: pass step=None when --init-ckpt so pretrained G_ema is never erased
            ema_step = None if self._warm_started else max(0, self.it - self.d_burnin_iters)
            ema_update(
                self.G_ema,
                self.G,
                a.ema,
                step=ema_step,
                warm_started=self._warm_started,
            )

        vals: Dict[str, float] = {
            "d": float(loss_d_gan.detach().item()),
            "lecam": float(loss_lecam.detach().item()),
            "g_gan": float(loss_gan.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "nce_idt": float(loss_idt.detach().item()),
            "swd": float(loss_swd.detach().item()),
            "chrom": float(loss_chrom.detach().item()),
            "fold_cap": float(loss_fold.detach().item()),
            "gi_cyto": float(loss_gi.detach().item()),
            "lr": lr,
            "lr_d": lr * self.lr_d_mult,
            "burnin": 1.0 if in_burnin else 0.0,
        }
        if use_fd:
            vals["fd_dual_stream"] = 1.0
        if float(getattr(a, "lambda_glass", 0.0)) > 0.0:
            vals["glass_reg"] = float(loss_glass.detach().item())
        vals.update(gp_logs)
        vals.update(chrom_logs)
        vals.update(fold_logs)
        vals.update(gi_logs)
        vals.update(p2_logs)
        if self.freeze.is_active:
            vals.update(self.freeze.log_dict(self.it, lr))

        self.it += 1
        if not all(math.isfinite(v) for v in vals.values()):
            raise FloatingPointError(f"non-finite loss at iter {self.it}: {vals}")
        return vals

    def fit(self) -> None:
        a = self.a
        self.try_resume()
        if self.it >= a.iters:
            print(f"[done] already at iter={self.it} >= target={a.iters}", flush=True)
            return

        remaining = a.iters - self.it
        tho_gain_range = (
            float(getattr(a, "tho_gain_min", 0.85)),
            float(getattr(a, "tho_gain_max", 1.20)),
        )

        use_curriculum = bool(getattr(a, "use_curriculum", 0))
        curric_update_every = max(1, int(getattr(a, "curriculum_update_every", 200)))
        curric_ds_handle = None

        if use_curriculum:
            from .curriculum_sampler import CurriculumBankDataset, CurriculumWeightConfig

            pat_pow = float(getattr(a, "curriculum_patient_power", 0.5))
            # When he_native_hf_only=1, keep ALL 30/30 patients (both native 3840 & 2688) for full-cohort
            # color/semantics while gating HF branches strictly on B_is_native == 1!
            cfg_b = CurriculumWeightConfig(
                patient_power=pat_pow,
                enable_nyquist_gate=(not self.he_native_hf_only),
                upscaled_weight=1.0 if self.he_native_hf_only else (
                    0.0 if bool(getattr(a, "he_native_only", False)) else float(getattr(a, "he_upscaled_weight", 0.0))
                ),
                focus_drop_pct=float(getattr(a, "focus_gate_drop_pct", 20.0)),
                focus_soft_gamma=float(getattr(a, "focus_gate_gamma", 0.35)),
            )
            cfg_a = CurriculumWeightConfig(
                patient_power=pat_pow,
                enable_nyquist_gate=False,
                focus_drop_pct=5.0,
                abs_min_lap_tissue=10.0,
                focus_soft_gamma=0.15,
            )
            cfg_b_hf = (
                CurriculumWeightConfig(
                    patient_power=pat_pow,
                    enable_nyquist_gate=True,
                    upscaled_weight=0.0,
                    focus_drop_pct=float(getattr(a, "focus_gate_drop_pct", 20.0)),
                    focus_soft_gamma=float(getattr(a, "focus_gate_gamma", 0.35)),
                )
                if self.he_native_hf_only
                else None
            )
            curric_ds = CurriculumBankDataset(
                a.bank_dir,
                "train",
                a.crop,
                mag=a.mag,
                cfg_a=cfg_a,
                cfg_b=cfg_b,
                dual_he_hf_stream=self.he_native_hf_only,
                cfg_b_hf=cfg_b_hf,
                return_indices=False,
                cache_dir=self.run,
                device=self.dev,
                length=max(a.batch, remaining * a.batch),
                augment=True,
                seed=a.seed,
                offset=self.it * a.batch,
                tho_gain_range=tho_gain_range,
                he_native_only=(False if self.he_native_hf_only else bool(getattr(a, "he_native_only", False))),
                he_upscaled_weight=(1.0 if self.he_native_hf_only else float(getattr(a, "he_upscaled_weight", 1.0))),
            )
            curric_ds.set_step(self.it, a.iters)
            print(f"[curriculum_he] {json.dumps(curric_ds.last_diag_b)}", flush=True)
            if self.he_native_hf_only and getattr(curric_ds, "last_diag_b_hf", None):
                print(f"[curriculum_he_hf] {json.dumps(curric_ds.last_diag_b_hf)}", flush=True)
            train_ds: Any = curric_ds
            curric_ds_handle = curric_ds
        else:
            # Optional Stratified Tissue-Masked Focus-Quantile Gate on H&E train bank
            he_focus_w: Optional[np.ndarray] = None
            focus_drop = float(getattr(a, "focus_gate_drop_pct", 20.0))
            if focus_drop > 0.0:
                abs_min = float(getattr(a, "focus_gate_abs_min", -1.0))
                he_focus_w, qc = compute_he_bank_focus_weights(
                    Path(a.bank_dir),
                    "train",
                    a.mag,
                    drop_pct=focus_drop,
                    abs_min_lap=(abs_min if abs_min >= 0.0 else None),
                    soft_gamma=float(getattr(a, "focus_gate_gamma", 0.35)),
                    cache_dir=self.run,
                    device=self.dev,
                )
                print(f"[focus_gate] {json.dumps(qc)}", flush=True)
                if self.drive and (self.run / "train_focus_gate_qc.json").exists():
                    try:
                        _atomic_copy(
                            self.run / "train_focus_gate_qc.json",
                            self.drive / "train_focus_gate_qc.json",
                        )
                    except OSError:
                        pass

            train_ds = FocusWeightedBankDataset(
                a.bank_dir,
                "train",
                a.crop,
                length=max(a.batch, remaining * a.batch),
                augment=True,
                seed=a.seed,
                offset=self.it * a.batch,
                tho_gain_range=tho_gain_range,
                he_native_only=(False if self.he_native_hf_only else bool(getattr(a, "he_native_only", False))),
                he_upscaled_weight=(1.0 if self.he_native_hf_only else float(getattr(a, "he_upscaled_weight", 1.0))),
                he_focus_weights=he_focus_w,
                dual_stream_native_hf=self.he_native_hf_only,
            )
        val_ds = BankDataset(a.bank_dir, "val", a.crop, augment=False, seed=a.seed)
        loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=a.batch,
            num_workers=a.workers,
            pin_memory=(self.dev.type == "cuda"),
            drop_last=True,
            persistent_workers=a.workers > 0,
        )

        # Optional Phase-2 paired loader (--phase2 asp_lf|reggan, MED-W2-03 & OPUS-HIGH-02)
        pair_loader = None
        pair_iter = None
        pair_every = max(1, int(getattr(a, "pair_every", 1)))
        if self.phase2 is not None:
            from .paired_bank import PairedBankDataset

            pair_batch_sz = int(getattr(a, "pair_batch", 4))
            n_pair_steps = max(1, (remaining + pair_every - 1) // pair_every)
            pair_dir = getattr(a, "pair_bank_dir", "") or a.bank_dir
            pair_ds = PairedBankDataset(
                pair_dir,
                "train",
                a.crop,
                length=max(pair_batch_sz, n_pair_steps * pair_batch_sz),
                augment=True,
                seed=a.seed,
                offset=(self.it // pair_every) * pair_batch_sz,
                tho_gain_range=tho_gain_range,
            )
            pair_loader = torch.utils.data.DataLoader(
                pair_ds,
                batch_size=pair_batch_sz,
                num_workers=a.workers,
                pin_memory=(self.dev.type == "cuda"),
                drop_last=True,
                persistent_workers=a.workers > 0,
            )
            pair_iter = iter(pair_loader)

        t0, last = time.time(), self.it
        with open(self.run / "log.jsonl", "a", encoding="utf-8") as log:
            for batch in loader:
                if self.it >= a.iters:
                    break
                pbatch = None
                if pair_iter is not None and pair_loader is not None and (self.it % pair_every == 0):
                    try:
                        pbatch = next(pair_iter)
                    except StopIteration:
                        pair_iter = iter(pair_loader)
                        pbatch = next(pair_iter)
                if curric_ds_handle is not None and self.it > 0 and (self.it % curric_update_every == 0):
                    curric_ds_handle.set_step(self.it, a.iters)
                b_hf = batch.get("B_hf")
                vals = self.step(
                    batch["A"].to(self.dev, non_blocking=True),
                    batch["B"].to(self.dev, non_blocking=True),
                    pair_batch=pbatch,
                    real_b_hf=(b_hf.to(self.dev, non_blocking=True) if isinstance(b_hf, torch.Tensor) else None),
                )
                is_final = self.it == a.iters
                if a.log_every > 0 and (self.it % a.log_every == 0 or is_final):
                    dt = (time.time() - t0) / max(1, self.it - last)
                    vals.update(
                        {
                            "it": self.it,
                            "s_per_it": round(dt, 4),
                            "eta_h": round(dt * (a.iters - self.it) / 3600.0, 2),
                        }
                    )
                    log.write(json.dumps(vals) + "\n")
                    log.flush()
                    print(json.dumps(vals), flush=True)
                    t0, last = time.time(), self.it
                if a.panel_every > 0 and (self.it % a.panel_every == 0 or is_final):
                    self.panel(val_ds)
                if a.eval_every > 0 and (self.it % a.eval_every == 0 or is_final):
                    r = self.evaluate(val_ds, a.eval_n)
                    if r:
                        print(
                            f"[eval] it={self.it} ({r['backbone']}) KID={r['kid']:.4f}±{r['kid_std']:.4f}",
                            flush=True,
                        )
                if a.ckpt_every > 0 and (self.it % a.ckpt_every == 0 or is_final):
                    is_mile = (a.milestone_every > 0 and self.it % a.milestone_every == 0) or is_final
                    self.save(milestone=is_mile)
        print(f"[done] iter={self.it}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = _base_build_argparser()
    ap.description = "HE-CUT SOTA v5 training (R3GAN-Proj + Tissue-SWD + Chromatin + Focus Gate)"
    # Override v5 defaults while staying 100% flag-compatible with train.py & colab_launch.sh
    ap.set_defaults(
        iters=4000,
        lr=5e-5,
        ema=0.995,
        decay_start=0.35,
        lambda_lecam=0.0,
        eval_every=1000,
        ckpt_every=1000,
        panel_every=1000,
        milestone_every=1000,
    )
    ap.add_argument("--gan-loss", choices=["r3gan", "lsgan"], default="r3gan")
    ap.add_argument("--r3-gp-mode", choices=["split_exact", "approx_ar12"], default="split_exact")
    ap.add_argument("--r3-reg-every", type=int, default=8)
    ap.add_argument("--r3-gamma-pix-min", type=float, default=0.25)
    ap.add_argument("--r3-gamma-pix-max", "--r3-gamma-pix", dest="r3_gamma_pix_max", type=float, default=1.0)
    ap.add_argument("--r3-gamma-feat-min", type=float, default=0.15)
    ap.add_argument("--r3-gamma-feat-max", "--r3-gamma-feat", dest="r3_gamma_feat_max", type=float, default=0.50)
    ap.add_argument("--r3-burn-in", type=int, default=500)
    ap.add_argument("--r3-ramp-iters", type=int, default=2500)
    ap.add_argument("--lambda-swd", type=float, default=1.0)
    ap.add_argument("--swd-proj", type=int, default=128)
    ap.add_argument("--swd-quantiles", type=int, default=256)
    ap.add_argument("--swd-tissue-thresh", type=float, default=0.35)
    ap.add_argument("--lambda-chromatin", type=float, default=0.15)
    ap.add_argument("--chromatin-deadzone", type=float, default=0.08)
    ap.add_argument(
        "--lambda-fold-cap",
        type=float,
        default=0.20,
        help="Upper-tail Beer-Lambert tissue-fold OD saturation cap weight (0 disables; NX7 §2.2)",
    )
    ap.add_argument("--fold-cap-min-od", type=float, default=1.28)
    ap.add_argument("--fold-cap-quantile", type=float, default=0.99)
    ap.add_argument(
        "--lambda-gi-cytology",
        type=float,
        default=0.20,
        help="Wave-5.1 GICytologyStrayLightLoss weight (stray-light fold + goblet + pure-Eosin + clock-face + passive Mie glare guard; 0 disables)",
    )
    ap.add_argument("--gi-cytology-deadzone", type=float, default=0.06)
    ap.add_argument(
        "--he-native-hf-only",
        type=int,
        default=0,
        help="Frequency-Decoupled Full-Cohort + Native-3840 HF gating (1=30/30 BN for Kaiko-global/SWD, native-3840 for HF D & Chromatin)",
    )
    ap.add_argument(
        "--use-curriculum",
        type=int,
        default=0,
        help="Enable patient-balanced CurriculumBankDataset (1/sqrt(N_p) + 7 GI strata + Nyquist/Focus gate)",
    )
    ap.add_argument("--curriculum-update-every", type=int, default=200)
    ap.add_argument("--curriculum-patient-power", type=float, default=0.5)
    ap.add_argument("--d-wavelet", type=int, default=0, help="Enable 2-level HaarWaveletHFDiscriminator (1/0)")
    ap.add_argument("--d-burnin-iters", type=int, default=250, help="D/Fm burn-in iterations freezing G & G_ema")
    ap.add_argument("--lr-d-mult", type=float, default=0.5, help="TTUR discriminator LR multiplier (lr_D = mult * lr_G)")
    ap.add_argument("--lr-schedule", choices=["cosine", "linear"], default="cosine")
    ap.add_argument("--min-lr-ratio", type=float, default=0.20)
    ap.add_argument(
        "--focus-gate-drop-pct",
        type=float,
        default=20.0,
        help="Stratified tissue-masked focus-quantile drop pct on train H&E bank (0 disables)",
    )
    ap.add_argument(
        "--focus-gate-abs-min",
        type=float,
        default=-1.0,
        help="Absolute minimum eroded-tissue LapVar floor (-1 = auto: 45 for 4X, 25 for 10X)",
    )
    ap.add_argument("--focus-gate-gamma", type=float, default=0.35)
    return ap


def main() -> None:
    SotaV5Trainer(build_argparser().parse_args()).fit()


if __name__ == "__main__":
    main()

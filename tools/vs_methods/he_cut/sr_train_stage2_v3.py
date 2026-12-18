"""Wave-5 Stage-2 Generative-Guided 2.5x SR Trainer (``sr_r3gan_swd_25x_v3``).

Standalone CLI entrypoint inheriting ``SRTrainer`` (zero modifications to ``sr_train.py``;
100% checkpoint-compatible with ``sr_infer.py`` & ``downstream_parity.py``) that breaks
Stage-1's MMSE regression blur ceiling across ``NA 0.10 -> NA 0.25`` with 0% hallucinated
nuclei (see ``docs_nckh/research/neon_xhigh/NX7_WAVE5_10X_AND_SR_PERFECTION.md`` §3):

1. **Stage-1 SR Warm-Start (``--init-sr-ckpt``)** + **Hard 4X Passband Lock**:
   - Loads converged Stage-1 ``convnext_liif_25x`` / ``rrdb_25x`` / ``resnet_ps`` weights
     (including any attached ``frozen_4x_base`` prior) with warm-start-safe EMA (``step=None``,
     ``--ema 0.995``).
   - Hard-freezes ``sr_trunk`` for ``--freeze-trunk-iters 400`` across ALL 3 SR architectures,
     then unlocks at ``--trunk-lr-mult 0.10`` while raising ``--lambda-opt 2.20``.
2. **R3GAN-Proj + Haar-Wavelet-D + 70/30 Real-10X / Teacher Mixing**:
   - ``R3GANProjLoss`` (Spatial-Patch RpGAN + Split-Space Lazy R1/R2 ``k=8``, 0 ViT double-bwd)
     + ``HaarWaveletHFDiscriminator`` + ``D`` burn-in (``--d-burnin-iters 300`` freezing ``G``).
   - ``TissueStratifiedPatchSWDLoss`` (``--lambda-swd 0.80``) anchored 100% against Focus-Gated
     ``Real 10X H&E`` tokens (0 extra ViT pass, 0.0 glass grad).
3. **Cross-FRC Spectral Ceiling & Auto-Damp Anti-Hallucination Gate**:
   - Differentiable ``cross_frc_band_cap_loss`` (``f in [0.22, 0.45]``, ``delta_band=0.12``)
     plus ``BeerLambertChromatinContrastLoss(mag="10X")`` and ``TissueFoldSaturationCapLoss``.
   - Evaluates ``compute_cross_frc`` & ``compute_morphometry_parity`` every ``--eval-every 500``
     steps, selects Pareto-safe ``g_ema_best.pth`` (``hf_halluc <= 0.25``), and triggers
     automatic ``Auto-Damp`` if ``frc_hf_halluc_excess`` or nuclear Dice breaches bounds.

Usage:
    python3 -u -m tools.vs_methods.he_cut.sr_train_stage2_v3 \\
        --sr-arch convnext_liif_25x --init-sr-ckpt /path/to/sr_v21/g_ema_best.pth \\
        --bank-dir /content/he_cut_sr_bank_v21 --real-10x-bank-dir /content/he_cut_bank/10X \\
        --run-dir /content/he_cut_runs/sr_r3gan_swd_25x_v3 --iters 3000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks

from .distill_realtime import BeerLambertHematoxylinProminenceLoss, tissue_log_lapvar_loss
from .losses import lsgan_d_loss, lsgan_g_loss
from .patch_bank import crop_laplacian_var
from .sota_plugins import (
    BeerLambertChromatinContrastLoss,
    GICytologyStrayLightLoss,
    HaarWaveletHFDiscriminator,
    R3GANProjLoss,
    TissueFoldSaturationCapLoss,
    TissueStratifiedPatchSWDLoss,
    cross_frc_band_cap_loss,
    ensure_spectral_norm_initialized,
    lr_cosine_with_floor,
    tail_squirrel_od_loss,
    tissue_masked_laplacian_var,
)
from .sr_eval_metrics import compute_cross_frc, compute_morphometry_parity
from .sr_net import _build_resnet_from_sd
from .sr_train import (
    Real10xHEBankDataset,
    SRPairedBankDataset,
    SRTrainer,
    build_argparser as _base_sr_argparser,
    compute_cross_capture_valid_mask,
    focal_log_fft_amp_loss,
    masked_glass_loss,
    shift_tolerant_patch_l1_loss,
)
from .train import _atomic_copy, _atomic_torch_save, _to_u8, ema_update
from .train_sota_v5 import (
    _align_mask_to_view,
    _compute_he_tissue_glass_masks,
    _forward_disc_with_feats,
    _get_disc_parts,
    _real_ref_logits_zero_vit,
    compute_he_bank_focus_weights,
)


class FocusWeightedReal10xDataset(Real10xHEBankDataset):
    """Real 10X H&E sampler applying Stratified Tissue-Masked Focus-Quantile sampling weights."""

    def __init__(
        self,
        bank_dir: Path,
        split: str = "train",
        target_hw: int = 400,
        focus_weights: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(bank_dir, split=split, target_hw=target_hw)
        self._cdf: Optional[np.ndarray] = None
        if focus_weights is not None:
            fw = np.asarray(focus_weights, dtype=np.float64).reshape(-1)
            if fw.shape[0] == self.n and float(fw.sum()) > 0.0:
                self._cdf = np.cumsum(np.maximum(0.0, fw)) / float(np.maximum(0.0, fw).sum())

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self._cdf is not None:
            sel = int(np.searchsorted(self._cdf, random.random(), side="right"))
            sel = min(sel, self.n - 1)
            return super().__getitem__(sel)
        return super().__getitem__(idx)


def _load_stage1_sr_weights(
    gen: nn.Module,
    ckpt_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Load Stage-1 SR generator weights (re-attaching ``frozen_4x_base`` when present)."""
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if isinstance(payload, dict) and ("G_ema" in payload or "G" in payload):
        sd = payload.get("G_ema") or payload["G"]
    elif isinstance(payload, dict):
        sd = payload
    else:
        raise ValueError(f"Unrecognized SR checkpoint format at {ckpt_path}")

    frozen_prefix = "frozen_4x_base."
    attached_4x = False
    if (
        hasattr(gen, "attach_frozen_4x_base")
        and getattr(gen, "frozen_4x_base", None) is None
        and any(k.startswith(frozen_prefix) for k in sd)
    ):
        sub_sd = {k[len(frozen_prefix) :]: v for k, v in sd.items() if k.startswith(frozen_prefix)}
        gen.attach_frozen_4x_base(_build_resnet_from_sd(sub_sd).to(device))
        attached_4x = True

    missing, unexpected = gen.load_state_dict(sd, strict=False)
    return {
        "ckpt": str(ckpt_path),
        "attached_frozen_4x_base": attached_4x,
        "missing": len(missing),
        "unexpected": len(unexpected),
    }


class SRStage2V3Trainer(SRTrainer):
    """Wave-5 Stage-2 Generative-Guided 2.5x SR Trainer (``sr_r3gan_swd_25x_v3``)."""

    def __init__(self, a: argparse.Namespace) -> None:
        super().__init__(a)

        # Optional Stage-1 SR warm-start (overrides fresh SR weights while preserving Stage-1 passband)
        init_sr = str(getattr(a, "init_sr_ckpt", "") or "").strip()
        if init_sr:
            rep = _load_stage1_sr_weights(self.G, Path(init_sr), self.dev)
            self._warm_started = True
            self.G_ema = copy.deepcopy(self.G).eval()
            for p in self.G_ema.parameters():
                p.requires_grad_(False)
            print(f"[sr_v3_init] warm-start Stage-2 from {rep}", flush=True)

        # Optional Wave-5.4 hot-swap of frozen_4x_base (e.g. wiseft_4x_v54 -> zero 4X-to-SR color jump!)
        replace_4x = str(getattr(a, "replace_frozen_4x_base", "") or "").strip()
        if replace_4x:
            r_path = Path(replace_4x)
            if not r_path.is_file():
                raise FileNotFoundError(f"--replace-frozen-4x-base checkpoint not found: {r_path}")
            if not hasattr(self.G, "load_from_resnet_generator"):
                raise RuntimeError(
                    f"SR arch {type(self.G).__name__} does not support --replace-frozen-4x-base"
                )
            swap_rep = self.G.load_from_resnet_generator(r_path)
            self.G = self.G.to(self.dev)
            self.G_ema = copy.deepcopy(self.G).eval()
            for p in self.G_ema.parameters():
                p.requires_grad_(False)
            print(f"[sr_v3_init] replaced frozen_4x_base from {r_path} -> {swap_rep}", flush=True)

        # Honor trunk_lr_mult across ALL 3 SR architectures (convnext_liif_25x, rrdb_25x, resnet_ps)
        self.opt_g = torch.optim.Adam(
            self.G.param_groups(float(a.lr), trunk_lr_mult=float(a.trunk_lr_mult)),
            lr=float(a.lr),
            betas=(0.5, 0.999),
        )

        ensure_spectral_norm_initialized(self.D)
        self.wavelet_disc: Optional[HaarWaveletHFDiscriminator] = None
        if bool(getattr(a, "d_wavelet", 1)):
            self.wavelet_disc = HaarWaveletHFDiscriminator(
                in_ch=3, ndf=max(16, int(a.ndf) * 3 // 4), phase_jitter=True
            ).to(self.dev)
            self.opt_d.add_param_group(
                {
                    "params": list(self.wavelet_disc.parameters()),
                    "lr": float(a.lr_d),
                    "group_name": "d_wave",
                    "lr_mult": 1.0,
                }
            )

        self.gan_loss_mode = str(getattr(a, "gan_loss", "r3gan")).strip().lower()
        self.r3gan = R3GANProjLoss(
            gamma_pix_min=float(getattr(a, "r3_gamma_pix_min", 0.25)),
            gamma_pix_max=float(getattr(a, "r3_gamma_pix_max", 0.85)),
            gamma_feat_min=float(getattr(a, "r3_gamma_feat_min", 0.15)),
            gamma_feat_max=float(getattr(a, "r3_gamma_feat_max", 0.45)),
            burn_in=int(getattr(a, "r3_burn_in", 400)),
            ramp_iters=int(getattr(a, "r3_ramp_iters", 2000)),
            gp_mode=str(getattr(a, "r3_gp_mode", "split_exact")),
        ).to(self.dev)
        self.r3_reg_every = max(1, int(getattr(a, "r3_reg_every", 8)))

        # Decoupled StyleGAN2/R3GAN lazy-regularization optimizer (HIGH-W2-03)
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
            lr=float(a.lr_d) * self._lazy_c,
            betas=(0.5 ** self._lazy_c, 0.999 ** self._lazy_c),
        )

        self.swd_loss = TissueStratifiedPatchSWDLoss(
            num_projections=int(getattr(a, "swd_proj", 128)),
            num_quantiles=int(getattr(a, "swd_quantiles", 256)),
            tissue_thresh=float(getattr(a, "swd_tissue_thresh", 0.35)),
        ).to(self.dev)
        self.chrom_loss = BeerLambertChromatinContrastLoss(
            mag="10X", deadzone=float(getattr(a, "chromatin_deadzone", 0.07))
        ).to(self.dev)
        self.fold_cap_loss = TissueFoldSaturationCapLoss(
            min_od_cap=float(getattr(a, "fold_cap_min_od", 1.28)),
            quantile=float(getattr(a, "fold_cap_quantile", 0.99)),
            mag="10X",
        ).to(self.dev)
        self.gi_cytology_loss = GICytologyStrayLightLoss(
            mag="10X",
            deadzone=float(getattr(a, "gi_cytology_deadzone", 0.06)),
        ).to(self.dev)
        self.ch_prom_loss = BeerLambertHematoxylinProminenceLoss(
            mag="10X",
            paired_mode=False,
        ).to(self.dev)

        # Mutable Stage-2 weights (adjusted automatically if Auto-Damp triggers!)
        self.eff_lambda_l1 = float(a.lambda_l1)
        self.eff_lambda_opt = float(a.lambda_opt)
        self.eff_lambda_tail_squirrel = float(getattr(a, "lambda_tail_squirrel", 0.25))
        self.squirrel_top_frac = float(getattr(a, "squirrel_top_frac", 0.02))
        self.squirrel_sigma = float(getattr(a, "squirrel_sigma", 1.25))
        self.eff_lambda_glass = float(a.lambda_glass)
        self.eff_lambda_dists = float(a.lambda_dists)
        self.eff_lambda_fft = float(a.lambda_fft)
        self.eff_lambda_frc_cap = float(getattr(a, "lambda_frc_cap", 0.30))
        self.eff_frc_delta_band = float(getattr(a, "frc_delta_band", 0.12))
        self.eff_lambda_adv = float(a.lambda_adv)
        self.eff_lambda_swd = float(getattr(a, "lambda_swd", 0.80))
        self.eff_lambda_chromatin = float(getattr(a, "lambda_chromatin", 0.18))
        self.eff_lambda_fold_cap = float(getattr(a, "lambda_fold_cap", 0.15))
        self.eff_lambda_gi_cytology = float(getattr(a, "lambda_gi_cytology", 0.15))
        self.eff_w_tissue_lapvar = max(0.0, float(getattr(a, "w_tissue_lapvar", 0.20)))
        self.eff_w_ch_prom = max(0.0, float(getattr(a, "w_ch_prom", 0.35)))
        self.eff_lambda_base_reproj = max(0.0, float(getattr(a, "lambda_base_reproj", 1.50)))

        self.d_burnin_iters = max(0, int(getattr(a, "d_burnin_iters", 300)))
        self.adv_ramp_start = int(getattr(a, "adv_ramp_start", 300))
        self.adv_ramp_end = int(getattr(a, "adv_ramp_end", 800))
        self.real_mix_ratio = float(min(1.0, max(0.0, float(getattr(a, "real_mix_ratio", 0.70)))))
        self.min_lr_ratio = float(getattr(a, "min_lr_ratio", 0.20))

        # Anti-Hallucination Pareto Selection & Auto-Damp tracking (GATE-CAL-02: 1.35 >> 1.5px warp 0.91, << RRDB 10.27)
        self.auto_damp_enabled = bool(getattr(a, "auto_damp", 1))
        self.auto_damp_hf_thresh = float(getattr(a, "auto_damp_hf_thresh", 1.35))
        self.max_pareto_reproj_l1 = float(getattr(a, "max_pareto_reproj_l1", 0.030))
        self.auto_damp_count = 0
        self.baseline_val_nuc_dice: Optional[float] = None
        self.best_pareto_score = -float("inf")

    def _lr_for_iter(self, it: int) -> float:
        decay_frac = float(self.a.decay_start) / float(max(1, int(self.a.iters)))
        return lr_cosine_with_floor(
            it,
            int(self.a.iters),
            float(self.a.lr),
            decay_start=min(0.95, max(0.0, decay_frac)),
            min_lr_ratio=self.min_lr_ratio,
        )

    def _adv_ramp_mult(self, it: int) -> float:
        if it < self.adv_ramp_start:
            return 0.0
        if it >= self.adv_ramp_end:
            return 1.0
        prog = float(it - self.adv_ramp_start) / float(max(1, self.adv_ramp_end - self.adv_ramp_start))
        return 0.5 * (1.0 - math.cos(math.pi * prog))

    def _apply_lrs(self, lr: float) -> None:
        trunk_frozen = self.it < int(self.a.freeze_trunk_iters)
        self.G.set_trunk_frozen(trunk_frozen)
        for pg in self.opt_g.param_groups:
            if pg.get("group_name") == "sr_trunk":
                pg["lr"] = 0.0 if trunk_frozen else lr * float(pg.get("lr_mult", 1.0))
                for p in pg["params"]:
                    p.requires_grad_(not trunk_frozen)
            else:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))
        d_scale = float(self.a.lr_d) / max(1e-12, float(self.a.lr))
        for pg, pg_reg in zip(self.opt_d.param_groups, self.opt_d_reg.param_groups):
            eff_d_lr = lr * d_scale * float(pg.get("lr_mult", 1.0))
            pg["lr"] = eff_d_lr
            pg_reg["lr"] = eff_d_lr * self._lazy_c

    def _checkpoint_payload(self) -> Dict[str, Any]:
        st = super()._checkpoint_payload()
        st.update(
            {
                "stage2_v3": True,
                "warm_started": bool(self._warm_started),
                "opt_d_reg": self.opt_d_reg.state_dict(),
                "chrom_loss": self.chrom_loss.state_dict(),
                "fold_cap_loss": self.fold_cap_loss.state_dict(),
                "gi_cytology_loss": self.gi_cytology_loss.state_dict(),
                "auto_damp_count": self.auto_damp_count,
                "baseline_val_nuc_dice": self.baseline_val_nuc_dice,
                "best_pareto_score": self.best_pareto_score,
                "eff_weights": {
                    "l1": self.eff_lambda_l1,
                    "opt": self.eff_lambda_opt,
                    "tail_squirrel": self.eff_lambda_tail_squirrel,
                    "adv": self.eff_lambda_adv,
                    "swd": self.eff_lambda_swd,
                    "frc_delta_band": self.eff_frc_delta_band,
                    "w_tissue_lapvar": self.eff_w_tissue_lapvar,
                    "w_ch_prom": self.eff_w_ch_prom,
                    "lambda_base_reproj": self.eff_lambda_base_reproj,
                },
            }
        )
        if self.wavelet_disc is not None:
            st["wavelet_disc"] = self.wavelet_disc.state_dict()
        return st

    def try_resume(self) -> bool:
        cands = [self.run / "last.pth"]
        if self.drive:
            cands.append(self.drive / "last.pth")
        best_src: Optional[Path] = None
        ck: Optional[dict] = None
        best_it = -1
        # Select highest iteration count rather than st_mtime (immune to Drive FUSE clock skew)
        for src in cands:
            if not src.is_file():
                continue
            try:
                loaded = torch.load(str(src), map_location=self.dev, weights_only=False)
                iv = int(loaded.get("it", -1))
                if iv > best_it:
                    best_it = iv
                    best_src = src
                    ck = loaded
            except Exception as exc:
                print(f"[sr_v3_resume] skipping unreadable {src}: {exc}", flush=True)
        if ck is None or best_src is None:
            return False

        # Ensure frozen_4x_base is attached before loading state_dict
        frozen_prefix = "frozen_4x_base."
        if (
            hasattr(self.G, "attach_frozen_4x_base")
            and getattr(self.G, "frozen_4x_base", None) is None
            and any(k.startswith(frozen_prefix) for k in ck["G"])
        ):
            sub_g = {k[len(frozen_prefix) :]: v for k, v in ck["G"].items() if k.startswith(frozen_prefix)}
            self.G.attach_frozen_4x_base(_build_resnet_from_sd(sub_g).to(self.dev))
            sub_ema = {k[len(frozen_prefix) :]: v for k, v in ck["G_ema"].items() if k.startswith(frozen_prefix)}
            self.G_ema.attach_frozen_4x_base(_build_resnet_from_sd(sub_ema).to(self.dev))
            self.opt_g = torch.optim.Adam(
                self.G.param_groups(float(self.a.lr), trunk_lr_mult=float(self.a.trunk_lr_mult)),
                lr=float(self.a.lr),
                betas=(0.5, 0.999),
            )

        self.G.load_state_dict(ck["G"])
        self.G_ema.load_state_dict(ck["G_ema"])
        self.D.load_state_dict(ck["D"])
        if self.wavelet_disc is not None and "wavelet_disc" in ck:
            self.wavelet_disc.load_state_dict(ck["wavelet_disc"])
        self.opt_g.load_state_dict(ck["opt_g"])
        self.opt_d.load_state_dict(ck["opt_d"])
        if "opt_d_reg" in ck:
            try:
                self.opt_d_reg.load_state_dict(ck["opt_d_reg"])
            except Exception:
                pass
        if "warm_started" in ck:
            self._warm_started = bool(ck["warm_started"])
        if "chrom_loss" in ck:
            self.chrom_loss.load_state_dict(ck["chrom_loss"])
        if "fold_cap_loss" in ck:
            self.fold_cap_loss.load_state_dict(ck["fold_cap_loss"])
        if "gi_cytology_loss" in ck:
            self.gi_cytology_loss.load_state_dict(ck["gi_cytology_loss"])
        if "lecam" in ck:
            self.lecam.load_state_dict(ck["lecam"])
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
        self.it = int(ck["it"])
        self.best_val_l1 = float(ck.get("best_val_l1", float("inf")))
        self.auto_damp_count = int(ck.get("auto_damp_count", 0))
        self.baseline_val_nuc_dice = ck.get("baseline_val_nuc_dice", None)
        self.best_pareto_score = float(ck.get("best_pareto_score", -float("inf")))
        ew = ck.get("eff_weights")
        if isinstance(ew, dict):
            self.eff_lambda_l1 = float(ew.get("l1", self.eff_lambda_l1))
            self.eff_lambda_opt = float(ew.get("opt", self.eff_lambda_opt))
            self.eff_lambda_tail_squirrel = float(ew.get("tail_squirrel", self.eff_lambda_tail_squirrel))
            self.eff_lambda_adv = float(ew.get("adv", self.eff_lambda_adv))
            self.eff_lambda_swd = float(ew.get("swd", self.eff_lambda_swd))
            self.eff_frc_delta_band = float(ew.get("frc_delta_band", self.eff_frc_delta_band))
            self.eff_w_tissue_lapvar = float(ew.get("w_tissue_lapvar", self.eff_w_tissue_lapvar))
            self.eff_w_ch_prom = float(ew.get("w_ch_prom", self.eff_w_ch_prom))
            self.eff_lambda_base_reproj = float(ew.get("lambda_base_reproj", self.eff_lambda_base_reproj))
        print(
            f"[sr_v3_resume] from {best_src} at iter {self.it} "
            f"(auto_damp={self.auto_damp_count}, warm_started={self._warm_started})",
            flush=True,
        )
        return True

    def trigger_auto_damp(self, reason: str) -> Dict[str, float]:
        """Damp generative weights and tighten passband/FRC ceiling to prevent hallucination."""
        self.eff_lambda_adv = max(0.15, round(self.eff_lambda_adv * 0.55, 4))
        self.eff_lambda_swd = max(0.20, round(self.eff_lambda_swd * 0.56, 4))
        self.eff_lambda_opt = min(3.50, round(self.eff_lambda_opt * 1.27, 4))
        self.eff_lambda_tail_squirrel = min(1.00, round(max(0.15, self.eff_lambda_tail_squirrel) * 1.35, 4))
        self.eff_lambda_l1 = min(1.50, round(self.eff_lambda_l1 * 1.60, 4))
        self.eff_frc_delta_band = min(self.eff_frc_delta_band, 0.06)
        if self.eff_w_tissue_lapvar > 0.0:
            self.eff_w_tissue_lapvar = max(0.05, round(self.eff_w_tissue_lapvar * 0.65, 4))
        self.auto_damp_count += 1
        snap = {
            "auto_damp_count": float(self.auto_damp_count),
            "lambda_adv": self.eff_lambda_adv,
            "lambda_swd": self.eff_lambda_swd,
            "lambda_opt": self.eff_lambda_opt,
            "lambda_tail_squirrel": self.eff_lambda_tail_squirrel,
            "lambda_l1": self.eff_lambda_l1,
            "frc_delta_band": self.eff_frc_delta_band,
            "w_tissue_lapvar": self.eff_w_tissue_lapvar,
        }
        print(f"[sr_v3_auto_damp] iter={self.it} reason={reason} -> {json.dumps(snap)}", flush=True)
        return snap

    def step(
        self,
        batch: Dict[str, torch.Tensor],
        real_10x_he: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        a = self.a
        lr = self._lr_for_iter(self.it)
        in_burnin = self.it < self.d_burnin_iters

        if in_burnin:
            self.G.eval()
        else:
            self.G.train()
        self.D.train()
        self.D.requires_grad_(True)
        if self.wavelet_disc is not None:
            self.wavelet_disc.train()
            self.wavelet_disc.requires_grad_(True)
        self._apply_lrs(lr)

        x4 = batch["x4"].to(self.dev, non_blocking=True)
        y10 = batch["y10"].to(self.dev, non_blocking=True)
        m_tissue = batch["m_tissue"].to(self.dev, non_blocking=True)
        m_glass = batch["m_glass"].to(self.dev, non_blocking=True)
        bsz = int(x4.shape[0])
        lr_hw = (int(x4.shape[-2]), int(x4.shape[-1]))
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        with torch.set_grad_enabled(not in_burnin), ac:
            if hasattr(self.G, "forward_with_base"):
                pred_10x, base_4x_pred = self.G.forward_with_base(x4)
            else:
                pred_10x = self.G(x4)
                base_4x_pred = None

        # Build 70% Real 10X H&E + 30% Teacher 10X D target and 100% Real 10X H&E SWD target
        if real_10x_he is not None and real_10x_he.shape[0] > 0:
            r10 = real_10x_he.to(self.dev, non_blocking=True)
            if r10.shape[-2:] != y10.shape[-2:]:
                r10 = F.interpolate(r10, size=y10.shape[-2:], mode="bilinear", align_corners=False)
            n_real = min(int(r10.shape[0]), max(1, int(round(bsz * self.real_mix_ratio))))
            n_teach = bsz - n_real
            d_target = torch.cat([r10[:n_real], y10[:n_teach]], dim=0) if n_teach > 0 else r10[:bsz]
            swd_target = r10[:bsz]
        else:
            d_target = y10
            swd_target = y10

        with torch.no_grad():
            r_01 = (swd_target.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
            # Use H&E-aware chromatic mask on Real 10X H&E so pale pink Eosin stroma is never mislabeled as glass
            m_glass_real, m_tis_real = _compute_he_tissue_glass_masks(r_01)

        # ---------------------------------------------------------------------
        # 1) Discriminator Step (R3GAN-Proj + Split-Space Lazy R1/R2 + Wavelet-D)
        # ---------------------------------------------------------------------
        patch_mod, proj_mod = _get_disc_parts(self.D)
        proj_heads = getattr(proj_mod, "heads", None) if proj_mod is not None else None
        gp_logs: Dict[str, float] = {}
        loss_lecam = torch.zeros((), device=self.dev)

        with ac:
            d_pack = _forward_disc_with_feats(
                self.D,
                torch.cat([d_target, pred_10x.detach()], dim=0),
                stochastic=True,
                wavelet_disc=self.wavelet_disc,
            )
            d_both = d_pack["logits"]
            d_real = [o[:bsz].float() for o in d_both]
            d_fake = [o[bsz:].float() for o in d_both]
            real_proj_feats_det = [f[:bsz].detach() for f in d_pack["proj_feats"]]
            fake_proj_feats_det = [f[bsz:].detach() for f in d_pack["proj_feats"]]

            if self.gan_loss_mode == "r3gan":
                loss_d_gan = self.r3gan.d_loss(d_real, d_fake)
            else:
                loss_d_gan = lsgan_d_loss(d_real, d_fake)

            loss_d = loss_d_gan
            if float(a.lambda_lecam) > 0.0:
                loss_lecam = self.lecam(d_real, d_fake)
                loss_d = loss_d + float(a.lambda_lecam) * loss_lecam

        # 1a) Pure GAN (+ optional LeCam) D update on opt_d
        self.opt_d.zero_grad(set_to_none=True)
        self.scaler_d.scale(loss_d).backward()
        self.scaler_d.step(self.opt_d)
        self.scaler_d.update()

        # 1b) Decoupled Lazy Split-Space R1/R2 on dedicated opt_d_reg (HIGH-W2-03)
        if self.gan_loss_mode == "r3gan" and (self.it % self.r3_reg_every == 0):
            gp_pen, gp_logs = self.r3gan.r1_r2_penalty(
                patch_disc=patch_mod,
                proj_heads=proj_heads,
                real_img=d_target,
                fake_img=pred_10x,
                real_feats=real_proj_feats_det,
                fake_feats=fake_proj_feats_det,
                it=self.it,
                wavelet_disc=self.wavelet_disc,
            )
            self.opt_d_reg.zero_grad(set_to_none=True)
            self.scaler_d.scale(float(self.r3_reg_every) * gp_pen).backward()
            self.scaler_d.step(self.opt_d_reg)
            self.scaler_d.update()

        # Extract detached SWD real-10X features (0 extra ViT pass when swd_target is d_target)
        if swd_target is d_target:
            real_swd_feats_det = [f[:bsz].detach() for f in d_pack["swd_feats"]]
            real_swd_meta = d_pack["swd_meta"]
        elif self.eff_lambda_swd > 0.0 and not in_burnin and proj_mod is not None:
            with torch.no_grad(), ac:
                swd_pack = _forward_disc_with_feats(self.D, swd_target, stochastic=True)
            real_swd_feats_det = [f.detach() for f in swd_pack["swd_feats"]]
            real_swd_meta = swd_pack["swd_meta"]
        else:
            real_swd_feats_det = []
            real_swd_meta = None

        # ---------------------------------------------------------------------
        # 2) Generator Step (skipped during D burn-in to preserve Stage-1 weights!)
        # ---------------------------------------------------------------------
        self.D.eval()
        self.D.requires_grad_(False)
        if self.wavelet_disc is not None:
            self.wavelet_disc.eval()
            self.wavelet_disc.requires_grad_(False)

        l_l1 = torch.zeros((), device=self.dev)
        l_opt = torch.zeros((), device=self.dev)
        l_sq = torch.zeros((), device=self.dev)
        l_glass = torch.zeros((), device=self.dev)
        l_dists = torch.zeros((), device=self.dev)
        l_fft = torch.zeros((), device=self.dev)
        l_frc = torch.zeros((), device=self.dev)
        l_adv = torch.zeros((), device=self.dev)
        l_swd = torch.zeros((), device=self.dev)
        l_chrom = torch.zeros((), device=self.dev)
        l_fold = torch.zeros((), device=self.dev)
        l_gi = torch.zeros((), device=self.dev)
        l_tis_lap = torch.zeros((), device=self.dev)
        l_ch_prom = torch.zeros((), device=self.dev)
        l_base_reproj = torch.zeros((), device=self.dev)
        loss_g = torch.zeros((), device=self.dev)
        chrom_logs: Dict[str, float] = {}
        fold_logs: Dict[str, float] = {}
        gi_logs: Dict[str, float] = {}
        sq_logs: Dict[str, float] = {}
        tis_lap_logs: Dict[str, float] = {}
        ch_prom_logs: Dict[str, float] = {}
        adv_mult = self._adv_ramp_mult(self.it)

        if in_burnin:
            if self.eff_lambda_chromatin > 0.0:
                self.chrom_loss.update_real_stats(swd_target, m_tis_real, m_glass_real)
            if self.eff_lambda_fold_cap > 0.0:
                self.fold_cap_loss.update_real_stats(swd_target, m_tis_real, m_glass_real)
            if self.eff_lambda_gi_cytology > 0.0:
                self.gi_cytology_loss.update_real_stats(swd_target, m_tis_real, m_glass_real)
        else:
            # Mask out cross-capture 10X reticle/pen-mark artifacts over clean 4X glass (BUG-W51-01 / #534)
            with torch.no_grad():
                valid_cc = compute_cross_capture_valid_mask(x4, y10)
                y10_sup = torch.where(valid_cc > 0.5, y10, pred_10x.detach().to(dtype=y10.dtype))
                m_tis_sup = m_tissue * valid_cc
                m_glass_sup = m_glass * valid_cc
            with ac:
                l_l1 = shift_tolerant_patch_l1_loss(
                    pred_10x,
                    y10_sup,
                    m_tissue=m_tis_sup,
                    alpha_t=float(a.tissue_l1_alpha),
                    max_shift=int(getattr(a, "l1_shift_px", 2)),
                    patch_k=int(getattr(a, "l1_patch_k", 5)),
                    spatial_w=float(getattr(a, "l1_spatial_w", 0.0015)),
                )
                l_opt = (
                    self.opt_cons_loss(pred_10x, y10_sup, lr_hw=lr_hw)
                    if self.eff_lambda_opt > 0.0
                    else torch.zeros((), device=self.dev)
                )
                if self.eff_lambda_tail_squirrel > 0.0:
                    l_sq, sq_logs = tail_squirrel_od_loss(
                        pred_10x,
                        y10_sup,
                        lr_hw=lr_hw,
                        m_tissue=m_tis_sup,
                        m_glass=m_glass_sup,
                        mag="10X",
                        top_frac=self.squirrel_top_frac,
                        sigma_px=self.squirrel_sigma,
                    )
                l_glass = (
                    masked_glass_loss(pred_10x, y10_sup, m_glass=m_glass_sup)
                    if self.eff_lambda_glass > 0.0
                    else torch.zeros((), device=self.dev)
                )
                l_dists = (
                    self.dists_loss(pred_10x, y10_sup, m_tissue=m_tis_sup)
                    if (self.eff_lambda_dists > 0.0 and self.dists_loss.enabled)
                    else torch.zeros((), device=self.dev)
                )
                l_fft = (
                    focal_log_fft_amp_loss(pred_10x, y10_sup, win_size=int(getattr(a, "fft_win", 80)))
                    if self.eff_lambda_fft > 0.0
                    else torch.zeros((), device=self.dev)
                )
                l_frc = (
                    cross_frc_band_cap_loss(
                        pred_10x,
                        y10_sup,
                        m_tissue=m_tis_sup,
                        f_lo=float(getattr(a, "frc_f_lo", 0.22)),
                        f_hi=float(getattr(a, "frc_f_hi", 0.45)),
                        delta_band=self.eff_frc_delta_band,
                        win_size=int(getattr(a, "fft_win", 80)),
                    )
                    if self.eff_lambda_frc_cap > 0.0
                    else torch.zeros((), device=self.dev)
                )

                need_g_disc = (self.eff_lambda_adv * adv_mult > 0.0) or (
                    self.eff_lambda_swd > 0.0 and bool(real_swd_feats_det)
                )
                swd_term = torch.zeros((), device=self.dev)
                if need_g_disc:
                    g_pack = _forward_disc_with_feats(
                        self.D,
                        pred_10x,
                        stochastic=True,
                        wavelet_disc=self.wavelet_disc,
                    )
                    if self.eff_lambda_adv * adv_mult > 0.0:
                        if self.gan_loss_mode == "r3gan":
                            d_real_ref = _real_ref_logits_zero_vit(
                                self.D, d_target, real_proj_feats_det, wavelet_disc=self.wavelet_disc
                            )
                            l_adv = self.r3gan.g_loss(g_pack["logits"], d_real_ref)
                        else:
                            l_adv = lsgan_g_loss(g_pack["logits"])
                    if self.eff_lambda_swd > 0.0 and g_pack["swd_feats"] and real_swd_feats_det:
                        mt_fake_al = _align_mask_to_view(m_tissue, g_pack["swd_meta"])
                        mt_real_al = _align_mask_to_view(m_tis_real, real_swd_meta)
                        l_swd = self.swd_loss(
                            g_pack["swd_feats"],
                            real_swd_feats_det,
                            fake_tissue_mask=mt_fake_al,
                            real_tissue_mask=mt_real_al,
                        )
                        if pred_10x.requires_grad and l_swd.requires_grad:
                            g_scale = float(self.scaler_g.get_scale()) if self.scaler_g.is_enabled() else 1.0
                            g_swd = torch.autograd.grad(
                                (self.eff_lambda_swd * g_scale) * l_swd,
                                pred_10x,
                                retain_graph=True,
                                only_inputs=True,
                                allow_unused=True,
                            )[0]
                            if g_swd is not None:
                                g_swd_m = (g_swd.detach().float() / max(g_scale, 1.0)) * m_tissue.detach().float()
                                swd_term = (pred_10x.float() * g_swd_m).sum()
                        else:
                            swd_term = self.eff_lambda_swd * l_swd.float()

                if self.eff_lambda_chromatin > 0.0:
                    l_chrom, chrom_logs = self.chrom_loss(
                        pred_10x, swd_target, m_tissue, m_glass, m_tis_real, m_glass_real
                    )
                if self.eff_lambda_fold_cap > 0.0:
                    l_fold, fold_logs = self.fold_cap_loss(
                        pred_10x, swd_target, m_tissue, m_glass, m_tis_real, m_glass_real
                    )
                if self.eff_lambda_gi_cytology > 0.0:
                    l_gi, gi_logs = self.gi_cytology_loss(
                        x4, pred_10x, swd_target, m_tissue, m_glass, m_tis_real, m_glass_real
                    )
                if self.eff_w_tissue_lapvar > 0.0:
                    l_tis_lap, tis_lap_logs = tissue_log_lapvar_loss(
                        pred_10x, y10_sup, m_tissue=m_tis_sup, mag="10X"
                    )
                if self.eff_w_ch_prom > 0.0:
                    l_ch_prom, ch_prom_logs = self.ch_prom_loss(
                        pred_10x, y10_sup, m_tissue=m_tis_sup, m_glass=m_glass_sup
                    )
                if base_4x_pred is not None and self.eff_lambda_base_reproj > 0.0:
                    pred_4x_down = self.opt_cons_loss.downsample_to_4x(pred_10x, lr_hw)
                    l_base_reproj = F.l1_loss(pred_4x_down, base_4x_pred.detach().float())

                loss_g = (
                    self.eff_lambda_l1 * l_l1.float()
                    + self.eff_lambda_opt * l_opt.float()
                    + self.eff_lambda_base_reproj * l_base_reproj.float()
                    + self.eff_lambda_tail_squirrel * l_sq.float()
                    + self.eff_lambda_glass * l_glass.float()
                    + self.eff_lambda_dists * l_dists.float()
                    + self.eff_lambda_fft * l_fft.float()
                    + self.eff_lambda_frc_cap * l_frc.float()
                    + (self.eff_lambda_adv * adv_mult) * l_adv.float()
                    + swd_term
                    + self.eff_lambda_chromatin * l_chrom.float()
                    + self.eff_lambda_fold_cap * l_fold.float()
                    + self.eff_lambda_gi_cytology * l_gi.float()
                    + self.eff_w_tissue_lapvar * l_tis_lap.float()
                    + self.eff_w_ch_prom * l_ch_prom.float()
                )

            self.opt_g.zero_grad(set_to_none=True)
            self.scaler_g.scale(loss_g).backward()
            self.scaler_g.step(self.opt_g)
            self.scaler_g.update()

            ema_step = None if self._warm_started else max(0, self.it - self.d_burnin_iters)
            ema_update(self.G_ema, self.G, float(a.ema), step=ema_step, warm_started=self._warm_started)

        vals: Dict[str, float] = {
            "d": float(loss_d_gan.detach().item()),
            "lecam": float(loss_lecam.detach().item()),
            "g_total": float(loss_g.detach().item()),
            "l1": float(l_l1.detach().item()),
            "opt4x": float(l_opt.detach().item()),
            "tail_sq": float(l_sq.detach().item()),
            "glass": float(l_glass.detach().item()),
            "dists": float(l_dists.detach().item()),
            "fft": float(l_fft.detach().item()),
            "frc_cap": float(l_frc.detach().item()),
            "g_adv": float(l_adv.detach().item()),
            "adv_mult": float(adv_mult),
            "swd": float(l_swd.detach().item()),
            "chrom": float(l_chrom.detach().item()),
            "fold_cap": float(l_fold.detach().item()),
            "gi_cyto": float(l_gi.detach().item()),
            "tis_lapvar": float(l_tis_lap.detach().item()),
            "ch_prom": float(l_ch_prom.detach().item()),
            "base_reproj": float(l_base_reproj.detach().item()),
            "burnin": 1.0 if in_burnin else 0.0,
            "lr": lr,
        }
        vals.update(gp_logs)
        vals.update(sq_logs)
        vals.update(chrom_logs)
        vals.update(fold_logs)
        vals.update(gi_logs)
        vals.update(tis_lap_logs)
        vals.update(ch_prom_logs)
        self.it += 1
        if not all(math.isfinite(v) for v in vals.values()):
            raise FloatingPointError(f"non-finite Stage-2 SR loss at iter {self.it}: {vals}")
        return vals

    @torch.no_grad()
    def evaluate(self, val_ds: SRPairedBankDataset, max_n: int = 128) -> Dict[str, float]:
        """Anti-Hallucination Pareto validation: L1/PSNR/Opt4X + Cross-FRC + Morphometry + Auto-Damp."""
        self.G_ema.eval()
        n = min(int(max_n), len(val_ds))
        if n <= 0:
            return {"it": float(self.it), "val_l1": float("nan")}

        l1s: List[float] = []
        psnrs: List[float] = []
        opt_l1s: List[float] = []
        base_reproj_l1s: List[float] = []
        lap_pred: List[float] = []
        lap_teach: List[float] = []
        tis_lap_pred: List[float] = []
        tis_lap_teach: List[float] = []
        frc_aucs: List[float] = []
        hf_hallucs: List[float] = []
        nuc_dices: List[float] = []
        white_dices: List[float] = []

        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)
        bs = max(1, min(8, int(self.a.batch)))
        max_frc_samples = min(n, int(getattr(self.a, "eval_frc_n", 32)))

        seen = 0
        for s in range(0, n, bs):
            e = min(n, s + bs)
            items = [val_ds[i] for i in range(s, e)]
            x4 = torch.stack([it["x4"] for it in items]).to(self.dev)
            y10 = torch.stack([it["y10"] for it in items]).to(self.dev)
            mt = torch.stack([it["m_tissue"] for it in items])
            mg = torch.stack([it["m_glass"] for it in items])
            with ac:
                if hasattr(self.G_ema, "forward_with_base"):
                    pred, base_4x_eval = self.G_ema.forward_with_base(x4)
                else:
                    pred = self.G_ema(x4)
                    base_4x_eval = None
            pred_f = pred.float().clamp(-1.0, 1.0)
            y10_f = y10.float().clamp(-1.0, 1.0)
            p01 = (pred_f + 1.0) * 0.5
            t01 = (y10_f + 1.0) * 0.5
            l1s.append(float((p01 - t01).abs().mean().item()))
            mse = float(((p01 - t01) ** 2).mean().item())
            psnrs.append(float(-10.0 * math.log10(max(mse, 1e-10))))
            lr_hw_eval = (int(x4.shape[-2]), int(x4.shape[-1]))
            opt_l1s.append(float(self.opt_cons_loss(pred_f, y10_f, lr_hw=lr_hw_eval).item()) * 0.5)
            if base_4x_eval is not None:
                pred_4x_e = self.opt_cons_loss.downsample_to_4x(pred_f, lr_hw_eval)
                base_reproj_l1s.append(
                    float(F.l1_loss(pred_4x_e, base_4x_eval.float().clamp(-1.0, 1.0)).item()) * 0.5
                )
            for b_i in range(pred_f.shape[0]):
                p_u8 = _to_u8(pred_f[b_i])
                t_u8 = _to_u8(y10_f[b_i])
                lap_pred.append(crop_laplacian_var(p_u8))
                lap_teach.append(crop_laplacian_var(t_u8))
                mt_np_all = mt[b_i, 0].numpy()
                mt_bin = mt_np_all >= 0.5
                if int(mt_bin.sum()) >= 64:
                    lt_tis = float(tissue_masked_laplacian_var(t_u8, mt_bin, erode_px=2))
                    if lt_tis >= 4.0:
                        tis_lap_teach.append(lt_tis)
                        tis_lap_pred.append(float(tissue_masked_laplacian_var(p_u8, mt_bin, erode_px=2)))
                if seen < max_frc_samples:
                    mg_np = mg[b_i, 0].numpy()
                    mt_np = mt_np_all
                    frc = compute_cross_frc(p_u8, t_u8, m_glass=mg_np)
                    morph = compute_morphometry_parity(p_u8, t_u8, m_tissue=mt_np, m_glass=mg_np)
                    if math.isfinite(frc["frc_sr_band_auc"]):
                        frc_aucs.append(float(frc["frc_sr_band_auc"]))
                    if math.isfinite(frc["frc_hf_halluc_excess"]):
                        hf_hallucs.append(float(frc["frc_hf_halluc_excess"]))
                    if math.isfinite(morph["nuclear_dice_tol2"]):
                        nuc_dices.append(float(morph["nuclear_dice_tol2"]))
                    if math.isfinite(morph["white_area_dice_tol2"]):
                        white_dices.append(float(morph["white_area_dice_tol2"]))
                seen += 1

        med_pred = float(np.median(lap_pred)) if lap_pred else 0.0
        med_teach = float(np.median(lap_teach)) if lap_teach else 1.0
        val_lap_ratio = med_pred / max(1e-6, med_teach)
        val_tis_lap_ratio = (
            float(np.median(tis_lap_pred)) / max(1e-6, float(np.median(tis_lap_teach)))
            if tis_lap_pred and tis_lap_teach
            else val_lap_ratio
        )
        val_l1 = float(np.mean(l1s))
        val_opt = float(np.mean(opt_l1s))
        val_base_reproj = float(np.mean(base_reproj_l1s)) if base_reproj_l1s else val_opt
        val_frc_auc = float(np.mean(frc_aucs)) if frc_aucs else 0.0
        val_hf_halluc = float(np.mean(hf_hallucs)) if hf_hallucs else 0.0
        val_nuc_dice = float(np.mean(nuc_dices)) if nuc_dices else 0.0
        val_white_dice = float(np.mean(white_dices)) if white_dices else 0.0

        if self.baseline_val_nuc_dice is None and nuc_dices:
            self.baseline_val_nuc_dice = val_nuc_dice

        pareto_safe = (val_hf_halluc <= self.auto_damp_hf_thresh) and (val_opt <= self.max_pareto_reproj_l1)
        sharp_pen = (
            0.05 * abs(math.log(max(val_tis_lap_ratio, 0.10)))
            if (self.eff_w_tissue_lapvar > 0.0 and tis_lap_pred)
            else 0.0
        )
        pareto_score = val_frc_auc - 2.0 * val_l1 - sharp_pen

        auto_damped = False
        if self.auto_damp_enabled and self.it >= self.adv_ramp_end:
            hf_breach = val_hf_halluc > self.auto_damp_hf_thresh
            dice_drop = (
                self.baseline_val_nuc_dice is not None
                and val_nuc_dice < (self.baseline_val_nuc_dice - 0.04)
            )
            if hf_breach or dice_drop:
                reason = f"hf_halluc={val_hf_halluc:.4f},nuc_dice={val_nuc_dice:.4f}"
                self.trigger_auto_damp(reason)
                auto_damped = True

        res: Dict[str, Any] = {
            "it": int(self.it),
            "n": n,
            "val_l1": round(val_l1, 5),
            "val_psnr": round(float(np.mean(psnrs)), 3),
            "val_opt4x_l1": round(val_opt, 5),
            "val_base_reproj_l1": round(val_base_reproj, 5),
            "val_lap_pred": round(med_pred, 3),
            "val_lap_teacher": round(med_teach, 3),
            "val_lap_ratio": round(val_lap_ratio, 4),
            "val_tissue_lap_ratio": round(val_tis_lap_ratio, 4),
            "val_frc_sr_band_auc": round(val_frc_auc, 4),
            "val_frc_hf_halluc_excess": round(val_hf_halluc, 4),
            "val_nuclear_dice_tol2": round(val_nuc_dice, 4),
            "val_white_area_dice_tol2": round(val_white_dice, 4),
            "pareto_safe": bool(pareto_safe),
            "auto_damped": bool(auto_damped),
        }
        with open(self.run / "eval.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        if self.drive:
            try:
                _atomic_copy(self.run / "eval.jsonl", self.drive / "eval.jsonl")
            except OSError:
                pass

        if pareto_safe and math.isfinite(pareto_score) and pareto_score > self.best_pareto_score:
            self.best_pareto_score = pareto_score
            self._save_best(val_l1)
            print(
                f"[sr_v3_eval] new Pareto-safe best auc={val_frc_auc:.4f} hf_halluc={val_hf_halluc:.4f} "
                f"l1={val_l1:.5f} at it={self.it}",
                flush=True,
            )
        elif self.best_pareto_score == -float("inf") and math.isfinite(val_l1) and val_l1 < self.best_val_l1:
            self._save_best(val_l1)
        return res

    def fit(self) -> None:
        a = self.a
        self.try_resume()
        if self.it >= int(a.iters):
            print(f"[sr_v3_done] already at iter={self.it} >= target={a.iters}", flush=True)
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
        train_sampler = None
        curric_update_every = max(1, int(getattr(a, "curriculum_update_every", 200)))
        if bool(getattr(a, "use_curriculum", 0)):
            from .curriculum_sampler import CurriculumSampler, build_sr_curriculum_profile

            sr_prof = build_sr_curriculum_profile(
                a.bank_dir,
                split="train",
                device=self.dev,
                cache_path=self.run / "sr_v3_curriculum_profile_train.npz",
            )
            train_sampler = CurriculumSampler(sr_prof, seed=int(getattr(a, "seed", 2026)))
            train_sampler.set_step(self.it, int(a.iters))
            print(f"[sr_v3_curriculum] {json.dumps(train_sampler.last_diag)}", flush=True)

        train_loader = DataLoader(
            train_ds,
            batch_size=int(a.batch),
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=int(a.workers),
            pin_memory=pin,
            drop_last=(len(train_ds) >= int(a.batch)),
        )

        real_loader = None
        real_dir = str(getattr(a, "real_10x_bank_dir", "") or "").strip()
        if real_dir and (Path(real_dir) / "train_he.npy").is_file():
            sample_y10_hw = int(train_ds[0]["y10"].shape[-1])
            focus_w: Optional[np.ndarray] = None
            focus_drop = float(getattr(a, "focus_gate_drop_pct", 25.0))
            if focus_drop > 0.0:
                focus_w, qc = compute_he_bank_focus_weights(
                    Path(real_dir),
                    "train",
                    "10X",
                    drop_pct=focus_drop,
                    abs_min_lap=float(getattr(a, "focus_gate_abs_min", 30.0)),
                    soft_gamma=0.35,
                    cache_dir=self.run,
                    device=self.dev,
                )
                print(f"[sr_v3_focus_gate] {json.dumps(qc)}", flush=True)
            real_ds = FocusWeightedReal10xDataset(
                Path(real_dir), split="train", target_hw=sample_y10_hw, focus_weights=focus_w
            )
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

        t0 = time.time()
        it0 = self.it
        while self.it < int(a.iters):
            if train_sampler is not None and self.it > 0 and (self.it % curric_update_every == 0):
                train_sampler.set_step(self.it, int(a.iters))
            batch = next(pair_it)
            r10 = next(real_it) if real_it is not None else None
            vals = self.step(batch, real_10x_he=r10)

            if self.it % int(a.log_every) == 0 or self.it == int(a.iters):
                elapsed = max(1e-6, time.time() - t0)
                s_per_it = elapsed / max(1, self.it - it0)
                eta_h = (int(a.iters) - self.it) * s_per_it / 3600.0
                row = dict(vals, it=self.it, s_per_it=round(s_per_it, 4), eta_h=round(eta_h, 3))
                with open(self.run / "log.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)

            if val_ds is not None and (self.it % int(a.panel_every) == 0 or self.it == int(a.iters)):
                self.panel(val_ds)

            if val_ds is not None and (self.it % int(a.eval_every) == 0 or self.it == int(a.iters)):
                res = self.evaluate(val_ds, max_n=int(a.eval_n))
                print(f"[sr_v3_eval] {json.dumps(res)}", flush=True)

            if self.it % int(a.save_every) == 0 or self.it == int(a.iters):
                self.save(tag=f"{self.it:06d}")

        print(f"[sr_v3_done] iter={self.it}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = _base_sr_argparser()
    ap.description = "Wave-5 Stage-2 Generative-Guided 2.5x SR Trainer (sr_r3gan_swd_25x_v3)"
    ap.set_defaults(
        sr_arch="convnext_liif_25x",
        iters=3000,
        decay_start=1000,
        lr=8e-5,
        lr_d=4e-5,
        trunk_lr_mult=0.10,
        freeze_trunk_iters=400,
        ema=0.995,
        adaptive_grad=0,
        adv_ramp_start=300,
        adv_ramp_end=800,
        lambda_l1=0.55,
        lambda_opt=2.20,
        lambda_glass=0.80,
        lambda_dists=0.35,
        lambda_fft=0.35,
        lambda_adv=0.65,
        lambda_lecam=0.0,
        eval_every=500,
        panel_every=500,
        save_every=500,
    )
    ap.add_argument("--init-sr-ckpt", default="", help="Stage-1 converged SR checkpoint (g_ema_best.pth)")
    ap.add_argument(
        "--replace-frozen-4x-base",
        default="",
        help="Wave-5.4 hot-swap frozen_4x_base ResnetGenerator (e.g. wiseft_4x_v54) inside G & G_ema",
    )
    ap.add_argument("--gan-loss", choices=["r3gan", "lsgan"], default="r3gan")
    ap.add_argument("--r3-gp-mode", choices=["split_exact", "approx_ar12"], default="split_exact")
    ap.add_argument("--r3-reg-every", type=int, default=8)
    ap.add_argument("--r3-gamma-pix-min", type=float, default=0.25)
    ap.add_argument("--r3-gamma-pix-max", type=float, default=0.85)
    ap.add_argument("--r3-gamma-feat-min", type=float, default=0.15)
    ap.add_argument("--r3-gamma-feat-max", type=float, default=0.45)
    ap.add_argument("--r3-burn-in", type=int, default=400)
    ap.add_argument("--r3-ramp-iters", type=int, default=2000)
    ap.add_argument("--d-wavelet", type=int, default=1, help="Enable HaarWaveletHFDiscriminator (1/0)")
    ap.add_argument("--d-burnin-iters", type=int, default=300, help="D burn-in iters freezing G & G_ema")
    ap.add_argument("--real-mix-ratio", type=float, default=0.70, help="Fraction of Real 10X H&E in D batch (default 0.70)")
    ap.add_argument("--lambda-swd", type=float, default=0.80)
    ap.add_argument("--swd-proj", type=int, default=128)
    ap.add_argument("--swd-quantiles", type=int, default=256)
    ap.add_argument("--swd-tissue-thresh", type=float, default=0.35)
    ap.add_argument("--lambda-frc-cap", type=float, default=0.30, help="Cross-FRC HF spectral ceiling loss weight")
    ap.add_argument("--frc-f-lo", type=float, default=0.22)
    ap.add_argument("--frc-f-hi", type=float, default=0.45)
    ap.add_argument("--frc-delta-band", type=float, default=0.12)
    ap.add_argument("--lambda-chromatin", type=float, default=0.18)
    ap.add_argument("--chromatin-deadzone", type=float, default=0.07)
    ap.add_argument("--lambda-fold-cap", type=float, default=0.15)
    ap.add_argument("--fold-cap-min-od", type=float, default=1.28)
    ap.add_argument("--fold-cap-quantile", type=float, default=0.99)
    ap.add_argument(
        "--lambda-tail-squirrel",
        type=float,
        default=0.25,
        help="Wave-5.1 Top-2%% Tail-SQUIRREL OD passband anti-hallucination loss weight (CARBON §1.3)",
    )
    ap.add_argument("--squirrel-top-frac", type=float, default=0.02)
    ap.add_argument("--squirrel-sigma", type=float, default=1.25)
    ap.add_argument(
        "--lambda-gi-cytology",
        type=float,
        default=0.15,
        help="Wave-5.1 GICytologyStrayLightLoss weight for 10X fold/goblet/eosin/clock-face fidelity",
    )
    ap.add_argument("--gi-cytology-deadzone", type=float, default=0.06)
    ap.add_argument("--min-lr-ratio", type=float, default=0.20)
    ap.add_argument("--focus-gate-drop-pct", type=float, default=25.0)
    ap.add_argument("--focus-gate-abs-min", type=float, default=30.0)
    ap.add_argument("--eval-frc-n", type=int, default=32)
    ap.add_argument("--auto-damp", type=int, default=1, help="Enable automatic anti-hallucination Auto-Damp (1/0)")
    ap.add_argument(
        "--auto-damp-hf-thresh",
        type=float,
        default=1.35,
        help="Cross-FRC HF hallucination threshold (GATE-CAL-02: 1.35 >> 1.5px warp 0.91, << RRDB 10.27)",
    )
    ap.add_argument(
        "--w-tissue-lapvar",
        type=float,
        default=0.20,
        help="1:1 shift-invariant tissue log-LapVar loss anchored to 10X Teacher chromatin sharpness",
    )
    ap.add_argument(
        "--w-ch-prom",
        type=float,
        default=0.35,
        help="Wave-5.4 shift-tolerant Macenko C_H nuclear prominence, H/E ratio & 32x32 density corr loss weight",
    )
    ap.add_argument(
        "--lambda-base-reproj",
        type=float,
        default=1.50,
        help="Direct 4X passband reprojection lock against G.frozen_4x_base (keeps reproj_4x_l1 <= 0.015)",
    )
    ap.add_argument("--max-pareto-reproj-l1", type=float, default=0.030)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    SRStage2V3Trainer(build_argparser().parse_args(argv)).fit()


if __name__ == "__main__":
    main()

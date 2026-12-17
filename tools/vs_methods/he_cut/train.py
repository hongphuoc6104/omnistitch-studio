"""Long-train HE-CUT: THÔ (unstained brightfield) -> lab-realistic H&E.

Usage (Colab):
    python -m tools.vs_methods.he_cut.train --mag 10X --bank-dir /content/he_cut_bank/10X \
        --run-dir /content/he_cut_runs/10x_v1 --drive-dir /content/drive/MyDrive/CTU_P_Runs_202612/he_cut/10x_v1

Auto-resumes from the newest ``last.pth`` between ``<drive-dir>`` and ``<run-dir>``. Writes:
``log.jsonl`` (losses), ``eval.jsonl`` (RAW-pred vs RAW-real KID with bootstrap std),
``g_ema_best.pth`` (lowest primary KID), ``panels/iter_XXXXXX.png``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks

from .finetune import (
    FreezeSchedule,
    KEY_MAP_PRESETS,
    build_discriminator_param_groups,
    build_generator_param_groups,
    load_partial_init,
)
from .losses import LeCamEMA, PatchNCELoss, lsgan_d_loss, lsgan_g_loss, multilayer_nce
from .networks import (
    PatchSampleMLP,
    ResnetGenerator,
    feature_channels,
)
from .patch_bank import BankDataset
from .proj_disc import build_discriminator


# ----------------------------------------------------------------------------- utils
def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _atomic_torch_save(obj: object, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)


def _to_u8(x: torch.Tensor) -> np.ndarray:
    return ((x.float().clamp(-1, 1) + 1.0) * 127.5 + 0.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@contextmanager
def _freeze_bn_stats(module: nn.Module) -> Iterator[None]:
    """Keep BatchNorm in train-batch mode without mutating running_mean/running_var."""
    saved: List[Tuple[nn.BatchNorm2d, bool]] = []
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved.append((m, m.track_running_stats))
            m.track_running_stats = False
    try:
        yield
    finally:
        for m, prev in saved:
            m.track_running_stats = prev


@torch.no_grad()
def ema_update(
    ema: nn.Module,
    model: nn.Module,
    decay: float,
    step: Optional[int] = None,
    warm_started: bool = False,
) -> None:
    """Update EMA weights and floating-point BN buffers via lerp (warm-start safe)."""
    if warm_started or step is None:
        eff_decay = float(decay)
    else:
        eff_decay = min(float(decay), (1.0 + float(step)) / (10.0 + float(step)))
    alpha = 1.0 - eff_decay
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm.detach().to(pe.dtype), alpha)
    for be, bm in zip(ema.buffers(), model.buffers()):
        if be.is_floating_point():
            be.lerp_(bm.detach().to(be.dtype), alpha)
        else:
            be.copy_(bm)


# ----------------------------------------------------------------------------- KID extractors
class PhikonV2Feat:
    """Pathology foundation-model CLS features (``owkin/phikon-v2``, 1024-d) on RAW RGB."""

    name = "phikon-v2"

    def __init__(self, device: torch.device) -> None:
        self.net = None
        try:
            from transformers import AutoModel
            net = AutoModel.from_pretrained("owkin/phikon-v2")
            net.eval().to(device)
            for p in net.parameters():
                p.requires_grad_(False)
            self.net = net
        except Exception as exc:
            print(f"[eval] Phikon-v2 unavailable ({exc}); will try Inception fallback", flush=True)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x_m11: torch.Tensor) -> torch.Tensor:
        x = (x_m11.to(self.device).float().clamp(-1.0, 1.0) + 1.0) / 2.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        out = self.net(pixel_values=(x - self.mean) / self.std)
        return out.last_hidden_state[:, 0, :].double().cpu()


class InceptionFeat:
    """Inception-v3 pool3 (2048-d) features on RAW RGB; fallback when Phikon-v2 unavailable."""

    name = "inception-v3"

    def __init__(self, device: torch.device) -> None:
        self.net = None
        try:
            from torchvision.models import Inception_V3_Weights, inception_v3
            net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
            net.fc = nn.Identity()
            self.net = net.eval().to(device)
        except Exception as exc:  # offline / no weights: eval is skipped, training continues
            print(f"[eval] Inception unavailable ({exc}); KID disabled", flush=True)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x_m11: torch.Tensor) -> torch.Tensor:
        x = (x_m11.to(self.device).float().clamp(-1.0, 1.0) + 1.0) / 2.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        out = self.net((x - self.mean) / self.std)
        if hasattr(out, "logits"):
            out = out.logits
        return out.double().cpu()


def _build_eval_extractor(backbone: str, device: torch.device) -> Union[PhikonV2Feat, InceptionFeat]:
    mode = str(backbone).lower()
    if mode in ("auto", "phikon"):
        ph = PhikonV2Feat(device)
        if ph.net is not None:
            return ph
    return InceptionFeat(device)


def kid(f1: torch.Tensor, f2: torch.Tensor, n_sub: int = 50, sub: int = 200, seed: int = 0) -> Dict[str, float]:
    """Unbiased polynomial-kernel KID (Binkowski et al. 2018) with subset mean/std."""
    f1 = f1.double()
    f2 = f2.double()
    d = f1.shape[1]
    m = min(sub, f1.shape[0], f2.shape[0])
    if m < 2:
        return {"kid": float("nan"), "kid_std": float("nan"), "n": int(m)}
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_sub):
        x = f1[torch.randperm(f1.shape[0], generator=g)[:m]]
        y = f2[torch.randperm(f2.shape[0], generator=g)[:m]]
        kxx = (x @ x.T / d + 1.0) ** 3
        kyy = (y @ y.T / d + 1.0) ** 3
        kxy = (x @ y.T / d + 1.0) ** 3
        s = (kxx.sum() - kxx.diag().sum() + kyy.sum() - kyy.diag().sum()) / (m * (m - 1)) - 2.0 * kxy.mean()
        vals.append(float(s))
    v = np.array(vals)
    return {"kid": float(v.mean()), "kid_std": float(v.std()), "n": int(m)}


# ----------------------------------------------------------------------------- trainer
def resolve_mag_defaults(a: argparse.Namespace) -> argparse.Namespace:
    """Fill magnification-dependent defaults (4X: crop 384; 10X: crop 256) if omitted."""
    if getattr(a, "crop", None) is None:
        a.crop = 384 if str(a.mag).upper() == "4X" else 256
    if getattr(a, "eval_crop", None) is None:
        a.eval_crop = int(a.crop)
    return a


class Trainer:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = resolve_mag_defaults(a)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        if self.dev.type == "cuda":
            torch.cuda.manual_seed_all(a.seed)

        antialias = bool(getattr(a, "antialias", 1))
        d_scales = int(getattr(a, "d_scales", 2))
        nce_mode = str(getattr(a, "nce_mode", "all") or "all").strip().lower()
        self.G = ResnetGenerator(ngf=a.ngf, antialias=antialias).to(self.dev)
        self.G.configure_nce_layers(nce_mode)
        init_ckpt = getattr(a, "init_ckpt", "") or ""
        self._warm_started = bool(init_ckpt)
        if init_ckpt:
            rep = load_partial_init(
                self.G,
                init_ckpt,
                key_map=getattr(a, "init_key_map", "auto"),
                state_key=getattr(a, "init_state_key", None),
            )
            print(f"[init] {rep.summary()}", flush=True)

        self.D = build_discriminator(
            d_type=getattr(a, "d_type", "patch"),
            ndf=a.ndf,
            d_scales=d_scales,
            proj_backbone=getattr(a, "proj_backbone", None),
            proj_head_ch=int(getattr(a, "proj_head_ch", 128)),
            proj_input_size=int(getattr(a, "proj_input_size", 224)),
            proj_unfreeze_last_n=int(getattr(a, "proj_unfreeze_last_n", 0)),
            proj_unfreeze_after=int(getattr(a, "proj_unfreeze_after", 0)),
            proj_encoder_lr_mult=float(getattr(a, "proj_encoder_lr_mult", 0.1)),
            proj_shift_jitter=int(getattr(a, "proj_shift_jitter", 0)),
            dual_scale=bool(getattr(a, "proj_dual_scale", 0)),
        ).to(self.dev)
        self.Fm = PatchSampleMLP(feature_channels(self.G)).to(self.dev)
        self.G_ema = copy.deepcopy(self.G).eval()
        self.G_ema.configure_nce_layers(nce_mode)
        for p in self.G_ema.parameters():
            p.requires_grad_(False)

        betas = (0.5, 0.999)
        self.opt_g = torch.optim.Adam(build_generator_param_groups(self.G, a.lr), lr=a.lr, betas=betas)
        self.opt_d = torch.optim.Adam(build_discriminator_param_groups(self.D, a.lr), lr=a.lr, betas=betas)
        self.opt_f = torch.optim.Adam(self.Fm.parameters(), lr=a.lr, betas=betas)
        self.freeze = FreezeSchedule(getattr(a, "freeze_spec", ""), gen=self.G, disc=self.D)
        self.nce = PatchNCELoss(a.nce_tau)
        self.lecam = LeCamEMA(decay=0.99)
        self.phase2 = None
        phase2_mode = str(getattr(a, "phase2", "none") or "none").lower()
        if phase2_mode == "asp_lf":
            from .asp import Phase2Loss
            self.phase2 = Phase2Loss(self.G, a)
        elif phase2_mode == "reggan":
            from .reggan import RegGANPhase2Loss
            self.phase2 = RegGANPhase2Loss(self.G, a)
        elif phase2_mode != "none":
            raise ValueError(f"Unsupported --phase2={phase2_mode!r}; expected 'none', 'asp_lf', or 'reggan'")
        self.it = 0
        self.best_kid = float("inf")
        self.best_it = -1

        self.amp = self.dev.type == "cuda" and bool(a.amp)
        self.amp_dtype = torch.bfloat16 if (self.amp and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = self.amp and self.amp_dtype == torch.float16
        self.scaler_d = _make_grad_scaler(enabled=use_scaler)
        self.scaler_g = _make_grad_scaler(enabled=use_scaler)

        self.run = Path(a.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / "panels").mkdir(exist_ok=True)
        self.drive = Path(a.drive_dir) if a.drive_dir else None
        self._fixed: Optional[Dict[str, torch.Tensor]] = None
        self._feat: Optional[Union[PhikonV2Feat, InceptionFeat]] = None
        self._real_feat: Optional[torch.Tensor] = None

    # -- lr: constant first half, linear decay to 0 in second half (CUT/CycleGAN schedule)
    def lr_at(self, it: int) -> float:
        half = self.a.iters * self.a.decay_start
        if it < half:
            return self.a.lr
        return self.a.lr * max(0.0, 1.0 - (it - half) / max(1.0, self.a.iters - half))

    def state(self) -> dict:
        st = {
            "it": self.it,
            "best_kid": self.best_kid,
            "best_it": self.best_it,
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "F": self.Fm.state_dict(),
            "G_ema": self.G_ema.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "opt_f": self.opt_f.state_dict(),
            "lecam": self.lecam.state_dict(),
            "freeze": self.freeze.state_dict(),
            "scaler_d": self.scaler_d.state_dict(),
            "scaler_g": self.scaler_g.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "args": vars(self.a),
        }
        if self.phase2 is not None:
            st["phase2"] = self.phase2.state_dict()
        if self.dev.type == "cuda":
            st["rng_cuda"] = torch.cuda.get_rng_state_all()
        return st

    def save(self, milestone: bool = False) -> None:
        _atomic_torch_save(self.state(), self.run / "last.pth")
        g_ema_payload = {"it": self.it, "G_ema": self.G_ema.state_dict(), "args": vars(self.a)}
        _atomic_torch_save(g_ema_payload, self.run / "g_ema_last.pth")
        if milestone:
            _atomic_copy(self.run / "g_ema_last.pth", self.run / f"g_ema_{self.it:06d}.pth")
        if self.drive:
            try:
                for f in ("last.pth", "g_ema_last.pth", "g_ema_best.pth", "log.jsonl", "eval.jsonl", "eval_ref.json"):
                    if (self.run / f).exists():
                        _atomic_copy(self.run / f, self.drive / f)
                if milestone:
                    _atomic_copy(self.run / f"g_ema_{self.it:06d}.pth", self.drive / f"g_ema_{self.it:06d}.pth")
            except OSError as exc:  # Drive hiccup must not kill a 10h run
                print(f"[ckpt] drive sync failed: {exc}", flush=True)

    def _save_best(self, kid_val: float, backbone: str) -> None:
        self.best_kid = float(kid_val)
        self.best_it = self.it
        payload = {
            "it": self.it,
            "best_kid": self.best_kid,
            "backbone": backbone,
            "G_ema": self.G_ema.state_dict(),
            "args": vars(self.a),
        }
        dst = self.run / "g_ema_best.pth"
        _atomic_torch_save(payload, dst)
        if self.drive:
            try:
                _atomic_copy(dst, self.drive / "g_ema_best.pth")
            except OSError as exc:
                print(f"[ckpt] drive sync g_ema_best failed: {exc}", flush=True)
        print(f"[eval] new best KID={self.best_kid:.4f} ({backbone}) at it={self.it} -> g_ema_best.pth", flush=True)

    def try_resume(self) -> None:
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
                it_val = int(st["it"])
                if it_val > best_it:
                    best_it = it_val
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
        self.opt_g.load_state_dict(best_st["opt_g"])
        self.opt_d.load_state_dict(best_st["opt_d"])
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
        print(f"[resume] from {best_src} at iter {self.it} (best_kid={self.best_kid:.4f})", flush=True)
        for f in ("log.jsonl", "eval.jsonl", "eval_ref.json", "g_ema_best.pth"):
            if self.drive and (self.drive / f).exists() and not (self.run / f).exists():
                try:
                    shutil.copyfile(self.drive / f, self.run / f)
                except OSError:
                    pass

    # -- one optimisation step
    def step(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        pair_batch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, float]:
        a, bsz = self.a, real_a.shape[0]
        lr = self.lr_at(self.it)
        for g in self.opt_f.param_groups:
            g["lr"] = lr
        if self.phase2 is not None:
            self.phase2.train()
            self.phase2.set_lr(lr)

        self.G.train()
        self.Fm.train()
        self.D.train()
        self.D.requires_grad_(True)
        self.freeze.apply(self.it, lr, opt_g=self.opt_g, opt_d=self.opt_d, training=True)

        layers = self.G.nce_layers
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        # Forward G on pure THÔ so BN running_mean/running_var track pure THÔ (matches infer.py)
        with ac:
            fake_b, fk_raw = self.G.forward_with_feats(real_a, layers)
        fk = [f.detach() for f in fk_raw]

        idt_b: Optional[torch.Tensor] = None
        fk2: Optional[List[torch.Tensor]] = None
        if a.lambda_idt > 0:
            with _freeze_bn_stats(self.G), ac:
                idt_b, fk2_raw = self.G.forward_with_feats(real_b, layers)
            fk2 = [f.detach() for f in fk2_raw]

        # 1) Discriminator step: single forward pass -> 1 spectral-norm power iteration per scale
        lambda_lecam = float(getattr(a, "lambda_lecam", 0.1))
        if self.freeze.has_trainable_d(self.it):
            with ac:
                d_both = self.D(torch.cat([real_b, fake_b.detach()], 0))
                d_real = [o[:bsz].float() for o in d_both]
                d_fake = [o[bsz:].float() for o in d_both]
                loss_d_gan = lsgan_d_loss(d_real, d_fake)
                if lambda_lecam > 0:
                    loss_lecam = self.lecam(d_real, d_fake)
                    loss_d = loss_d_gan + lambda_lecam * loss_lecam
                else:
                    loss_lecam = torch.zeros((), device=self.dev)
                    loss_d = loss_d_gan
            self.opt_d.zero_grad(set_to_none=True)
            self.scaler_d.scale(loss_d).backward()
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()
        else:
            loss_d_gan = torch.zeros((), device=self.dev)
            loss_lecam = torch.zeros((), device=self.dev)

        # 2) Generator + PatchSampleMLP (+ optional Phase 2) step: freeze D (eval avoids SN mutation)
        self.D.eval()
        self.D.requires_grad_(False)
        p2_logs: Dict[str, float] = {}
        run_p2 = self.phase2 is not None and pair_batch is not None
        nce_mode = str(getattr(a, "nce_mode", "all") or "all").strip().lower()
        pool2_nce = nce_mode == "deep_pool2"
        lambda_glass = float(getattr(a, "lambda_glass", 0.0))

        def _maybe_pool2(feats: List[torch.Tensor]) -> List[torch.Tensor]:
            if not pool2_nce:
                return feats
            return [F.avg_pool2d(f, 2, 2) if (f.shape[-2] >= 4 and f.shape[-1] >= 4) else f for f in feats]

        with ac:
            loss_gan = lsgan_g_loss(self.D(fake_b))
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

            loss_glass = torch.zeros((), device=self.dev)
            if lambda_glass > 0.0:
                with torch.no_grad():
                    real_a_01 = (real_a.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
                    m_glass = compute_adaptive_tissue_glass_masks(real_a_01)[0]
                    m_glass_eroded = 1.0 - F.max_pool2d(1.0 - m_glass, 11, stride=1, padding=5)
                if float(m_glass_eroded.sum().item()) > 16.0:
                    fake_01 = (fake_b.float() + 1.0) * 0.5
                    pen = (
                        F.relu((fake_01[:, 0:1] - fake_01[:, 1:2]).abs() - 0.035)
                        + F.relu((fake_01[:, 2:3] - 0.5 * (fake_01[:, 0:1] + fake_01[:, 1:2])).abs() - 0.045)
                        + F.relu(0.42 - (0.299 * fake_01[:, 0:1] + 0.587 * fake_01[:, 1:2] + 0.114 * fake_01[:, 2:3]))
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

        ema_update(self.G_ema, self.G, a.ema, step=self.it, warm_started=self._warm_started)
        vals = {
            "d": float(loss_d_gan.detach().item()),
            "lecam": float(loss_lecam.detach().item()),
            "g_gan": float(loss_gan.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "nce_idt": float(loss_idt.detach().item()),
            "lr": lr,
        }
        if lambda_glass > 0.0:
            vals["glass_reg"] = float(loss_glass.detach().item())
        vals.update(p2_logs)
        if self.freeze.is_active:
            vals.update(self.freeze.log_dict(self.it, lr))
        self.it += 1
        if not all(math.isfinite(v) for v in vals.values()):
            raise FloatingPointError(f"non-finite loss at iter {self.it}: {vals}")
        return vals

    # -- visual panel on fixed val crops (native 1:1, no resizing)
    @torch.no_grad()
    def panel(self, val: BankDataset) -> Path:
        self.G_ema.eval()
        if self._fixed is None:
            val._open()
            na, nb = val.n_a, val.n_b
            ia = np.linspace(0, na - 1, num=min(6, na)).astype(int)
            ib = np.linspace(0, nb - 1, num=min(6, nb)).astype(int)
            fa_np = np.stack([np.array(val._a[i], dtype=np.uint8, copy=True) for i in ia])
            fb_np = np.stack([np.array(val._b[i], dtype=np.uint8, copy=True) for i in ib])
            h = (min(fa_np.shape[1], fb_np.shape[1]) // 4) * 4
            w = (min(fa_np.shape[2], fb_np.shape[2]) // 4) * 4
            ya = (fa_np.shape[1] - h) // 2
            xa = (fa_np.shape[2] - w) // 2
            yb = (fb_np.shape[1] - h) // 2
            xb = (fb_np.shape[2] - w) // 2
            fa = torch.from_numpy(np.ascontiguousarray(fa_np[:, ya:ya + h, xa:xa + w])).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            fb = torch.from_numpy(np.ascontiguousarray(fb_np[:, yb:yb + h, xb:xb + w])).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            self._fixed = {"A": fa, "B": fb}
        fa, fb = self._fixed["A"], self._fixed["B"]
        fake = torch.cat([self.G_ema(fa[i:i + 1].to(self.dev)).cpu() for i in range(fa.shape[0])])
        rows = []
        for i in range(fa.shape[0]):
            row = [_to_u8(fa[i]), _to_u8(fake[i]), _to_u8(fb[i % fb.shape[0]])]
            rows.append(np.concatenate(row, 1))
        img = np.concatenate(rows, 0)
        p = self.run / "panels" / f"iter_{self.it:06d}.png"
        Image.fromarray(img).save(p)
        if self.drive:
            try:
                _atomic_copy(p, self.drive / "panels" / p.name)
            except OSError:
                pass
        return p

    @torch.no_grad()
    def evaluate(self, val: BankDataset, n: int) -> Optional[Dict[str, object]]:
        self.G_ema.eval()
        if self._feat is None:
            backbone = getattr(self.a, "eval_backbone", "auto")
            self._feat = _build_eval_extractor(backbone, self.dev)
        if self._feat.net is None:
            return None
        val._open()
        n_a, n_b = min(n, val.n_a), min(n, val.n_b)
        eval_bs = 4
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        def batches(arr: np.ndarray, cnt: int):
            h_full, w_full = arr.shape[1], arr.shape[2]
            ch = (min(self.a.eval_crop, h_full) // 4) * 4
            cw = (min(self.a.eval_crop, w_full) // 4) * 4
            y0 = (h_full - ch) // 2
            x0 = (w_full - cw) // 2
            for s in range(0, cnt, eval_bs):
                sl = np.array(arr[s:min(cnt, s + eval_bs), y0:y0 + ch, x0:x0 + cw], dtype=np.uint8, copy=True)
                x = torch.from_numpy(sl).permute(0, 3, 1, 2).float() / 127.5 - 1.0
                yield x

        if isinstance(self._feat.net, nn.Module):
            self._feat.net.to(self.dev)
            self._feat.device = self.dev
            if hasattr(self._feat, "mean"):
                self._feat.mean = self._feat.mean.to(self.dev)
            if hasattr(self._feat, "std"):
                self._feat.std = self._feat.std.to(self.dev)
        try:
            if self._real_feat is None:
                self._real_feat = torch.cat([self._feat(x) for x in batches(val._b, n_b)])
            fake_chunks: List[torch.Tensor] = []
            for x in batches(val._a, n_a):
                with ac:
                    y_fake = self.G_ema(x.to(self.dev))
                fake_chunks.append(self._feat(y_fake.float()))
            fake_feat = torch.cat(fake_chunks)
            res: Dict[str, object] = dict(kid(fake_feat, self._real_feat))
            res["backbone"] = self._feat.name
            if self.it == 0 or not (self.run / "eval_ref.json").exists():
                tho_feat = torch.cat([self._feat(x) for x in batches(val._a, n_a)])
                ref: Dict[str, object] = {
                    "backbone": self._feat.name,
                    "kid_tho_vs_he": kid(tho_feat, self._real_feat),
                }
                half = self._real_feat.shape[0] // 2
                if half >= 20:
                    ref["kid_he_vs_he_split"] = kid(self._real_feat[:half], self._real_feat[half:])
                (self.run / "eval_ref.json").write_text(json.dumps(ref))
        finally:
            if isinstance(self._feat.net, nn.Module) and self.dev.type == "cuda":
                self._feat.net.to("cpu")
                torch.cuda.empty_cache()

        res["it"] = self.it
        with open(self.run / "eval.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        kid_val = float(res["kid"])
        if math.isfinite(kid_val) and kid_val < self.best_kid:
            self._save_best(kid_val, self._feat.name)
        return res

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
        train = BankDataset(
            a.bank_dir,
            "train",
            a.crop,
            length=max(a.batch, remaining * a.batch),
            augment=True,
            seed=a.seed,
            offset=self.it * a.batch,
            tho_gain_range=tho_gain_range,
            he_native_only=bool(getattr(a, "he_native_only", False)),
            he_upscaled_weight=float(getattr(a, "he_upscaled_weight", 1.0)),
        )
        val = BankDataset(a.bank_dir, "val", a.crop, augment=False, seed=a.seed)
        loader = torch.utils.data.DataLoader(
            train,
            batch_size=a.batch,
            num_workers=a.workers,
            pin_memory=(self.dev.type == "cuda"),
            drop_last=True,
            persistent_workers=a.workers > 0,
        )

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
        self.G.train()
        self.D.train()
        self.Fm.train()

        with open(self.run / "log.jsonl", "a") as log:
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
                vals = self.step(
                    batch["A"].to(self.dev, non_blocking=True),
                    batch["B"].to(self.dev, non_blocking=True),
                    pair_batch=pbatch,
                )
                is_final = self.it == a.iters
                if a.log_every > 0 and (self.it % a.log_every == 0 or is_final):
                    dt = (time.time() - t0) / max(1, self.it - last)
                    vals.update({"it": self.it, "s_per_it": round(dt, 4), "eta_h": round(dt * (a.iters - self.it) / 3600.0, 2)})
                    log.write(json.dumps(vals) + "\n")
                    log.flush()
                    print(json.dumps(vals), flush=True)
                    t0, last = time.time(), self.it
                if a.panel_every > 0 and (self.it % a.panel_every == 0 or is_final):
                    self.panel(val)
                if a.eval_every > 0 and (self.it % a.eval_every == 0 or is_final):
                    r = self.evaluate(val, a.eval_n)
                    if r:
                        print(f"[eval] it={self.it} ({r['backbone']}) KID={r['kid']:.4f}±{r['kid_std']:.4f}", flush=True)
                if a.ckpt_every > 0 and (self.it % a.ckpt_every == 0 or is_final):
                    is_mile = (a.milestone_every > 0 and self.it % a.milestone_every == 0) or is_final
                    self.save(milestone=is_mile)
        print(f"[done] iter={self.it}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HE-CUT long training")
    ap.add_argument("--mag", required=True, choices=["4X", "10X"])
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--drive-dir", default="")
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=None, help="Train crop px (default: 384 for 4X, 256 for 10X)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--decay-start", type=float, default=0.5)
    ap.add_argument("--ngf", type=int, default=64)
    ap.add_argument("--ndf", type=int, default=64)
    ap.add_argument("--antialias", type=int, default=1, help="BlurPool [1,2,1] anti-aliased downsampling (1/0)")
    ap.add_argument("--d-scales", type=int, default=2, help="Number of SN-PatchGAN discriminator scales (1 or 2)")
    ap.add_argument("--lambda-gan", type=float, default=1.0)
    ap.add_argument("--lambda-nce", type=float, default=0.5, help="Weight for PatchNCE(X, G(X)); 0.5+0.5 matches official CUT")
    ap.add_argument("--lambda-idt", type=float, default=0.5, help="Weight for identity PatchNCE(Y, G(Y)); 0 disables")
    ap.add_argument("--lambda-lecam", type=float, default=0.1, help="LeCam-EMA discriminator regularization weight (0 disables)")
    ap.add_argument("--lambda-glass", type=float, default=0.0, help="Eroded empty-glass chroma/darkness guard weight (0 disables)")
    ap.add_argument("--nce-mode", choices=["all", "deep", "deep_pool2"], default="all", help="PatchNCE taps ('all'=5 taps, 'deep'=stride-4 only, 'deep_pool2'=stride-4 + 2x avgpool)")
    ap.add_argument("--nce-tau", type=float, default=0.07)
    ap.add_argument("--num-patches", type=int, default=256)
    ap.add_argument("--ema", "--ema-decay", dest="ema", type=float, default=0.999)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tho-gain-min", type=float, default=0.85, help="Min THÔ-only exposure gain aug (0.85..1.20 covers bright glass)")
    ap.add_argument("--tho-gain-max", type=float, default=1.20, help="Max THÔ-only exposure gain aug (H&E target never augmented)")
    ap.add_argument(
        "--he-native-only",
        action="store_true",
        default=False,
        help="Sample only native 3840x2160 H&E crops when {split}_he_is_native.npy is present in --bank-dir",
    )
    ap.add_argument(
        "--he-upscaled-weight",
        type=float,
        default=1.0,
        help="Sampling weight [0..1] for upscaled 2688x1512 H&E crops when sidecar flag exists (0.0 == --he-native-only)",
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--panel-every", type=int, default=2500)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--eval-crop", type=int, default=None, help="Eval crop px (default: matches --crop)")
    ap.add_argument("--eval-backbone", choices=["auto", "phikon", "inception"], default="auto")
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--milestone-every", type=int, default=20000)
    # Optional Phase 2 quasi-paired serial-section hooks (--phase2 asp_lf | reggan)
    ap.add_argument("--phase2", choices=["none", "asp_lf", "reggan"], default="none")
    ap.add_argument("--pair-bank-dir", default="", help="Paired bank dir (defaults to --bank-dir)")
    ap.add_argument("--pair-batch", type=int, default=4, help="Paired batch size when --phase2 != none")
    ap.add_argument("--pair-every", type=int, default=1, help="Apply Phase 2 loss every N steps")
    ap.add_argument("--lambda-asp", type=float, default=None, help="Override ASP weight (asp_lf)")
    ap.add_argument("--lambda-lf", type=float, default=None, help="Override macro low-freq weight (asp_lf/reggan)")
    ap.add_argument("--asp-radius", type=int, default=None, help="Override stride-4 ASP radius (asp_lf)")
    ap.add_argument("--lambda-reg", type=float, default=None, help="Override RegGAN weight (reggan)")
    ap.add_argument("--dists-backbone", choices=["auto", "vgg16", "frozen_pyramid"], default=None, help="Override RegGAN DISTS backbone")
    # Optional fine-tuning (partial init + freeze/unfreeze schedule) & projected-D flags
    ap.add_argument("--init-ckpt", default="", help="Optional pretrained checkpoint to partially initialize G before training")
    ap.add_argument(
        "--init-key-map",
        default="auto",
        choices=sorted(KEY_MAP_PRESETS),
        help="Checkpoint key mapping preset for --init-ckpt",
    )
    ap.add_argument("--init-state-key", default=None, help="Explicit state dict key inside --init-ckpt (e.g. G_ema)")
    ap.add_argument(
        "--freeze-spec",
        default="",
        help="Progressive freeze/LR schedule (e.g. 'enc:0-10000=frozen,10000+=lr0.1;res:0+=lr1.0;dec:0+=lr1.0')",
    )
    ap.add_argument(
        "--d-type",
        choices=["patch", "projected_kaiko", "projected_phikon", "both"],
        default="patch",
        help="Discriminator type ('projected_kaiko'/'both' default to Anti-Goodhart kaiko_vitb8)",
    )
    ap.add_argument("--proj-backbone", default=None, help="Override projected-D encoder (kaiko_vitb8, lunit_dino, ctranspath, bt_rn50, tiny, ...)")
    ap.add_argument("--proj-head-ch", type=int, default=128)
    ap.add_argument("--proj-input-size", type=int, default=224)
    ap.add_argument("--proj-unfreeze-last-n", type=int, default=0)
    ap.add_argument("--proj-unfreeze-after", type=int, default=0)
    ap.add_argument("--proj-encoder-lr-mult", type=float, default=0.1)
    ap.add_argument("--proj-shift-jitter", type=int, default=0)
    ap.add_argument("--proj-dual-scale", type=int, default=0, help="Dual-scale Projected-D: global resized + 1:1 native 224x224 crop (1/0)")
    return ap


def main() -> None:
    Trainer(build_argparser().parse_args()).fit()


if __name__ == "__main__":
    main()

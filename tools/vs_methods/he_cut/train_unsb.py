"""Long-train UNSB (Unpaired Neural Schrödinger Bridge): THÔ -> lab-realistic H&E.

Tournament candidate against HE-CUT (``train.py``) with identical CLI flags, memmap
``BankDataset`` (THÔ-only exposure augmentation, zero color aug on H&E), RAW-pred vs
RAW-real evaluation (``eval.jsonl``, ``eval_ref.json``), visual ``panels/``, Drive
checkpoint sync, and automatic resume.

Reference:
    Kim et al., "Unpaired Image-to-Image Translation via Neural Schrödinger Bridge"
    (ICLR 2024, arXiv:2305.15086; official repo ``cyclomon/UNSB``).
    See ``unsb.py`` header docstring for the full kept-vs-adapted audit.

Usage (Colab):
    python -m tools.vs_methods.he_cut.train_unsb --mag 10X \\
        --bank-dir /content/he_cut_bank/10X \\
        --run-dir /content/he_cut_runs/unsb_10x_v1 \\
        --drive-dir /content/drive/MyDrive/CTU_P_Runs_202612/he_cut/unsb_10x_v1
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
from PIL import Image

from .losses import LeCamEMA, PatchNCELoss, lsgan_d_loss, lsgan_g_loss, multilayer_nce
from .networks import MultiScalePatchDiscriminator, PatchSampleMLP
from .patch_bank import BankDataset
from .train import InceptionFeat, PhikonV2Feat, ema_update, kid, resolve_mag_defaults
from .unsb import (
    TimeCondEnergyNet,
    UNSBGenerator,
    compute_energy_loss,
    compute_sb_loss,
    unsb_feature_channels,
)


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


def build_eval_extractor(backbone: str, device: torch.device) -> Union[PhikonV2Feat, InceptionFeat]:
    mode = str(backbone).lower()
    if mode in ("auto", "phikon"):
        ph = PhikonV2Feat(device)
        if ph.net is not None:
            return ph
    return InceptionFeat(device)


# ----------------------------------------------------------------------------- trainer
class UNSBTrainer:
    """UNSB trainer matching HE-CUT ``Trainer`` CLI, logging, eval, and resume contract."""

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
        n_blocks = int(getattr(a, "n_blocks", 9))
        num_timesteps = int(getattr(a, "num_timesteps", 5))
        tau = float(getattr(a, "tau", 0.01))
        eval_det = bool(getattr(a, "eval_deterministic", 0))

        self.G = UNSBGenerator(
            ngf=a.ngf,
            n_blocks=n_blocks,
            num_timesteps=num_timesteps,
            tau=tau,
            antialias=antialias,
            default_deterministic=eval_det,
        ).to(self.dev)
        self.D = MultiScalePatchDiscriminator(ndf=a.ndf, num_scales=d_scales).to(self.dev)
        self.E = TimeCondEnergyNet(ndf=a.ndf, n_layers=3, num_timesteps=num_timesteps).to(self.dev)
        self.Fm = PatchSampleMLP(unsb_feature_channels(self.G)).to(self.dev)

        self.G_ema = copy.deepcopy(self.G).eval()
        for p in self.G_ema.parameters():
            p.requires_grad_(False)

        betas = (0.5, 0.999)
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=a.lr, betas=betas)
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=a.lr, betas=betas)
        self.opt_e = torch.optim.Adam(self.E.parameters(), lr=a.lr, betas=betas)
        self.opt_f = torch.optim.Adam(self.Fm.parameters(), lr=a.lr, betas=betas)

        self.nce = PatchNCELoss(a.nce_tau)
        self.lecam = LeCamEMA(decay=0.99)
        self.it = 0
        self.best_kid = float("inf")
        self.best_it = -1

        self.amp = self.dev.type == "cuda" and bool(a.amp)
        self.amp_dtype = torch.bfloat16 if (self.amp and torch.cuda.is_bf16_supported()) else torch.float16
        use_scaler = self.amp and self.amp_dtype == torch.float16
        self.scaler_d = _make_grad_scaler(enabled=use_scaler)
        self.scaler_e = _make_grad_scaler(enabled=use_scaler)
        self.scaler_g = _make_grad_scaler(enabled=use_scaler)

        self.run = Path(a.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / "panels").mkdir(exist_ok=True)
        self.drive = Path(a.drive_dir) if a.drive_dir else None
        self._fixed: Optional[Dict[str, torch.Tensor]] = None
        self._feat: Optional[Union[PhikonV2Feat, InceptionFeat]] = None
        self._real_feat: Optional[torch.Tensor] = None

    def lr_at(self, it: int) -> float:
        half = self.a.iters * self.a.decay_start
        if it < half:
            return self.a.lr
        return self.a.lr * max(0.0, 1.0 - (it - half) / max(1.0, self.a.iters - half))

    def state(self) -> dict:
        st = {
            "model_type": "unsb",
            "it": self.it,
            "best_kid": self.best_kid,
            "best_it": self.best_it,
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "E": self.E.state_dict(),
            "F": self.Fm.state_dict(),
            "G_ema": self.G_ema.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "opt_e": self.opt_e.state_dict(),
            "opt_f": self.opt_f.state_dict(),
            "lecam": self.lecam.state_dict(),
            "scaler_d": self.scaler_d.state_dict(),
            "scaler_e": self.scaler_e.state_dict(),
            "scaler_g": self.scaler_g.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "args": vars(self.a),
        }
        if self.dev.type == "cuda":
            st["rng_cuda"] = torch.cuda.get_rng_state_all()
        return st

    def save(self, milestone: bool = False) -> None:
        _atomic_torch_save(self.state(), self.run / "last.pth")
        g_ema_payload = {
            "model_type": "unsb",
            "it": self.it,
            "G_ema": self.G_ema.state_dict(),
            "args": vars(self.a),
        }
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
            except OSError as exc:
                print(f"[ckpt] drive sync failed: {exc}", flush=True)

    def _save_best(self, kid_val: float, backbone: str) -> None:
        self.best_kid = float(kid_val)
        self.best_it = self.it
        payload = {
            "model_type": "unsb",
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
        self.E.load_state_dict(best_st["E"])
        self.Fm.load_state_dict(best_st["F"])
        self.G_ema.load_state_dict(best_st["G_ema"])
        self.G_ema.eval()
        for p in self.G_ema.parameters():
            p.requires_grad_(False)
        self.opt_g.load_state_dict(best_st["opt_g"])
        self.opt_d.load_state_dict(best_st["opt_d"])
        self.opt_e.load_state_dict(best_st["opt_e"])
        self.opt_f.load_state_dict(best_st["opt_f"])
        if "lecam" in best_st:
            self.lecam.load_state_dict(best_st["lecam"])
        if "scaler_d" in best_st:
            self.scaler_d.load_state_dict(best_st["scaler_d"])
        if "scaler_e" in best_st:
            self.scaler_e.load_state_dict(best_st["scaler_e"])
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
        print(f"[resume] from {best_src} at iter {self.it} (best_kid={self.best_kid:.4f})", flush=True)
        for f in ("log.jsonl", "eval.jsonl", "eval_ref.json", "g_ema_best.pth"):
            if self.drive and (self.drive / f).exists() and not (self.run / f).exists():
                try:
                    shutil.copyfile(self.drive / f, self.run / f)
                except OSError:
                    pass

    def step(self, real_a: torch.Tensor, real_b: torch.Tensor) -> Dict[str, float]:
        a, bsz = self.a, int(real_a.shape[0])
        lr = self.lr_at(self.it)
        for opt in (self.opt_g, self.opt_d, self.opt_e, self.opt_f):
            for pg in opt.param_groups:
                pg["lr"] = lr

        self.G.train()
        self.Fm.train()
        layers = self.G.nce_layers
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)

        # Sample one Markov bridge step index t_i uniformly from {0, ..., N-1}
        step_idx = random.randrange(self.G.num_timesteps)
        t_val = self.G.times[step_idx]

        # Simulate bridge X_{t_0} -> ... -> X_{t_i} under no_grad with frozen BN stats
        with ac:
            x_t = self.G.rollout_to_step(real_a, step_idx, tau=a.tau, deterministic=False)

        z = self.G.sample_z(bsz, self.dev, dtype=real_a.dtype, deterministic=False)
        # Active step updates BN running stats uniformly across t_0..t_{N-1}
        with ac:
            fake_b, fk_raw = self.G.forward_with_feats(x_t, step_idx, z, layers)
        fk = [f.detach() for f in fk_raw]

        idt_b: Optional[torch.Tensor] = None
        fk2: Optional[List[torch.Tensor]] = None
        z_idt: Optional[torch.Tensor] = None
        if a.lambda_idt > 0:
            z_idt = self.G.sample_z(bsz, self.dev, dtype=real_b.dtype, deterministic=False)
            with _freeze_bn_stats(self.G), ac:
                idt_b, fk2_raw = self.G.forward_with_feats(real_b, step_idx, z_idt, layers)
            fk2 = [f.detach() for f in fk2_raw]

        # 1) Discriminator step (single forward pass -> 1 SN power iter per scale)
        self.D.train()
        self.D.requires_grad_(True)
        lambda_lecam = float(getattr(a, "lambda_lecam", 0.1))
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

        # 2) Energy / entropy critic step (netE)
        use_energy = a.lambda_sb > 0 and a.tau > 0
        if use_energy:
            self.E.train()
            self.E.requires_grad_(True)
            with ac:
                loss_e, _ = compute_energy_loss(self.E, x_t, fake_b, step_idx)
            self.opt_e.zero_grad(set_to_none=True)
            self.scaler_e.scale(loss_e).backward()
            self.scaler_e.step(self.opt_e)
            self.scaler_e.update()
        else:
            loss_e = torch.zeros((), device=self.dev)

        # 3) Generator + PatchSampleMLP step (freeze D and E in eval mode)
        self.D.eval()
        self.D.requires_grad_(False)
        self.E.eval()
        self.E.requires_grad_(False)
        with ac:
            loss_gan = lsgan_g_loss(self.D(fake_b))
            if a.lambda_sb > 0:
                loss_sb, loss_ot, loss_ent = compute_sb_loss(
                    x_t,
                    fake_b,
                    t_val=t_val,
                    tau=a.tau,
                    energy_net=(self.E if use_energy else None),
                    time_idx=step_idx,
                )
            else:
                z0 = torch.zeros((), device=self.dev)
                loss_sb, loss_ot, loss_ent = z0, z0, z0

            loss_nce = torch.zeros((), device=self.dev)
            if a.lambda_nce > 0:
                with _freeze_bn_stats(self.G):
                    fq = self.G.encode(fake_b, step_idx, z, layers)
                with torch.no_grad():
                    sk, ids = self.Fm(fk, a.num_patches)
                sq, _ = self.Fm(fq, a.num_patches, ids)
                loss_nce = multilayer_nce(self.nce, sq, sk, bsz)

            loss_idt = torch.zeros((), device=self.dev)
            if idt_b is not None and fk2 is not None and z_idt is not None:
                with _freeze_bn_stats(self.G):
                    fq2 = self.G.encode(idt_b, step_idx, z_idt, layers)
                with torch.no_grad():
                    sk2, ids2 = self.Fm(fk2, a.num_patches)
                sq2, _ = self.Fm(fq2, a.num_patches, ids2)
                loss_idt = multilayer_nce(self.nce, sq2, sk2, bsz)

            loss_g = (
                a.lambda_gan * loss_gan
                + a.lambda_sb * loss_sb
                + a.lambda_nce * loss_nce
                + a.lambda_idt * loss_idt
            )

        self.opt_g.zero_grad(set_to_none=True)
        self.opt_f.zero_grad(set_to_none=True)
        self.scaler_g.scale(loss_g).backward()
        self.scaler_g.step(self.opt_g)
        self.scaler_g.step(self.opt_f)
        self.scaler_g.update()

        ema_update(self.G_ema, self.G, a.ema, step=self.it)
        self.it += 1
        vals = {
            "d": float(loss_d_gan.detach().item()),
            "lecam": float(loss_lecam.detach().item()),
            "e": float(loss_e.detach().item()),
            "g_gan": float(loss_gan.detach().item()),
            "sb": float(loss_sb.detach().item()),
            "sb_ot": float(loss_ot.detach().item()),
            "sb_ent": float(loss_ent.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "nce_idt": float(loss_idt.detach().item()),
            "t_idx": int(step_idx),
            "lr": lr,
        }
        if not all(math.isfinite(float(v)) for v in vals.values()):
            raise FloatingPointError(f"non-finite loss at iter {self.it}: {vals}")
        return vals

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
        det = bool(getattr(self.a, "eval_deterministic", 0))
        fake = torch.cat(
            [
                self.G_ema.sample(fa[i:i + 1].to(self.dev), deterministic=det, seed=self.a.seed + i).cpu()
                for i in range(fa.shape[0])
            ]
        )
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
            self._feat = build_eval_extractor(backbone, self.dev)
        if self._feat.net is None:
            return None
        val._open()
        n_a, n_b = min(n, val.n_a), min(n, val.n_b)
        eval_bs = 4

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

        det = bool(getattr(self.a, "eval_deterministic", 0))
        ac = torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.amp)
        self._feat.net.to(self.dev)
        try:
            if self._real_feat is None:
                self._real_feat = torch.cat([self._feat(x) for x in batches(val._b, n_b)])
            fake_feats: List[torch.Tensor] = []
            for bi, x in enumerate(batches(val._a, n_a)):
                with ac:
                    pred = self.G_ema.sample(x.to(self.dev), deterministic=det, seed=self.a.seed + bi)
                fake_feats.append(self._feat(pred.float()))
            fake_feat = torch.cat(fake_feats)
            res: Dict[str, object] = dict(kid(fake_feat, self._real_feat))
            res["backbone"] = self._feat.name
            res["nfe"] = int(self.G_ema.num_timesteps)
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
            self._feat.net.to("cpu")
            if self.dev.type == "cuda":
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
        train = BankDataset(
            a.bank_dir,
            "train",
            a.crop,
            length=max(a.batch, remaining * a.batch),
            augment=True,
            seed=a.seed,
            offset=self.it * a.batch,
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
        t0, last = time.time(), self.it
        self.G.train()
        self.D.train()
        self.E.train()
        self.Fm.train()

        with open(self.run / "log.jsonl", "a") as log:
            for batch in loader:
                if self.it >= a.iters:
                    break
                vals = self.step(
                    batch["A"].to(self.dev, non_blocking=True),
                    batch["B"].to(self.dev, non_blocking=True),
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
    ap = argparse.ArgumentParser(description="UNSB (Neural Schrödinger Bridge) long training for THÔ -> H&E")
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
    ap.add_argument("--n-blocks", type=int, default=9)
    ap.add_argument("--antialias", type=int, default=1, help="BlurPool [1,2,1] anti-aliased downsampling (1/0)")
    ap.add_argument("--d-scales", type=int, default=2, help="Number of SN-PatchGAN discriminator scales (1 or 2)")
    ap.add_argument("--num-timesteps", "--nfe", dest="num_timesteps", type=int, default=5, help="UNSB NFE steps (default 5)")
    ap.add_argument("--tau", type=float, default=0.01, help="Schrödinger Bridge Brownian variance tau (default 0.01)")
    ap.add_argument("--lambda-sb", type=float, default=1.0, help="Schrödinger Bridge + entropy loss weight (default 1.0)")
    ap.add_argument("--lambda-gan", type=float, default=1.0)
    ap.add_argument("--lambda-nce", type=float, default=0.5, help="Weight for PatchNCE(X_t, G(X_t, t))")
    ap.add_argument("--lambda-idt", type=float, default=0.5, help="Weight for identity PatchNCE(Y, G(Y, t)); 0 disables")
    ap.add_argument("--lambda-lecam", type=float, default=0.1, help="LeCam-EMA discriminator regularization weight (0 disables)")
    ap.add_argument("--nce-tau", type=float, default=0.07)
    ap.add_argument("--num-patches", type=int, default=256)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--panel-every", type=int, default=2500)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--eval-crop", type=int, default=None, help="Eval crop px (default: matches --crop)")
    ap.add_argument("--eval-backbone", choices=["auto", "phikon", "inception"], default="auto")
    ap.add_argument("--eval-deterministic", type=int, default=0, help="Use deterministic ODE rollout at eval/panel (1/0)")
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--milestone-every", type=int, default=20000)
    return ap


def main() -> None:
    UNSBTrainer(build_argparser().parse_args()).fit()


if __name__ == "__main__":
    main()

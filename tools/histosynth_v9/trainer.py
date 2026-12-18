"""Clean-slate CLI trainer for CTU-HistoSynth v9.0.

Zero legacy DGR/UNSB or hemit_weight.pth checkpoint loading. Trains
HistoSynthGenerator + MultiScaleSpectralPatchDiscriminator on 1:1 native
tissue-dense patches and evaluates Full-FOV slides via tiled inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__:
    from .data_pipeline import (
        UnpairedTissuePatchDataset,
        extract_coarse_structural_envelope,
        normalize_gt_and_extract_chromatic_mask,
    )
    from .infer_fullfov import (
        build_validation_rows_for_slide,
        compute_histosynth_kpis,
        infer_fullfov_tiled,
        render_histosynth_validation_panel,
    )
    from .losses import (
        ShiftInvariantPathologyTeacher,
        compute_coarse_structural_nce_loss,
        compute_joint_stain_spatial_swd_loss,
        compute_macro_envelope_and_glass_loss,
        compute_multiscale_gan_d_loss,
        compute_multiscale_gan_g_and_fm_loss,
        compute_pathology_gram_ot_loss,
        compute_r1_gradient_penalty,
    )
    from .models import (
        HistoSynthGenerator,
        MultiScaleSpectralPatchDiscriminator,
    )
else:
    _STUDIO_ROOT = Path(__file__).resolve().parents[2]
    if str(_STUDIO_ROOT) not in sys.path:
        sys.path.insert(0, str(_STUDIO_ROOT))
    from tools.histosynth_v9.data_pipeline import (
        UnpairedTissuePatchDataset,
        extract_coarse_structural_envelope,
        normalize_gt_and_extract_chromatic_mask,
    )
    from tools.histosynth_v9.infer_fullfov import (
        build_validation_rows_for_slide,
        compute_histosynth_kpis,
        infer_fullfov_tiled,
        render_histosynth_validation_panel,
    )
    from tools.histosynth_v9.losses import (
        ShiftInvariantPathologyTeacher,
        compute_coarse_structural_nce_loss,
        compute_joint_stain_spatial_swd_loss,
        compute_macro_envelope_and_glass_loss,
        compute_multiscale_gan_d_loss,
        compute_multiscale_gan_g_and_fm_loss,
        compute_pathology_gram_ot_loss,
        compute_r1_gradient_penalty,
    )
    from tools.histosynth_v9.models import (
        HistoSynthGenerator,
        MultiScaleSpectralPatchDiscriminator,
    )

_V9_FORMAT_TAG = "histosynth_v9"

__all__ = [
    "evaluate_histosynth",
    "main",
    "parse_args",
    "train_step",
]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for CTU-HistoSynth v9.0 training."""
    parser = argparse.ArgumentParser(
        description="CTU-HistoSynth v9.0 — Clean-Slate Native-Resolution Virtual H&E Trainer"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        nargs="+",
        required=True,
        help="One or more dataset directories (e.g. 4X_SORTED 10X_SORTED or trainA/trainB root).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory for v9 checkpoints, metrics.json, training.log, and validation panels.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Total training epochs.")
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Optional global step cap (0 = run all epochs).",
    )
    parser.add_argument(
        "--train_patch_size",
        type=int,
        default=512,
        help="1:1 native sensor crop side length for training.",
    )
    parser.add_argument(
        "--max_samples_per_mag",
        type=int,
        default=160,
        help="Max training patches per magnification per epoch (0 = all).",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--lr_G", type=float, default=2e-4, help="Generator AdamW learning rate.")
    parser.add_argument("--lr_D", type=float, default=2e-4, help="Discriminator AdamW learning rate.")
    parser.add_argument("--base_ch", type=int, default=64, help="Base channel width.")
    parser.add_argument(
        "--use_checkpoint",
        action="store_true",
        help="Enable gradient checkpointing in HistoSynthGenerator.",
    )
    parser.add_argument(
        "--r1_every",
        type=int,
        default=4,
        help="Apply R1 gradient penalty to netD every N steps.",
    )
    parser.add_argument("--w_gan", type=float, default=3.0, help="Multi-scale GAN adversarial weight.")
    parser.add_argument("--w_fm", type=float, default=5.0, help="Discriminator feature matching weight.")
    parser.add_argument("--w_teacher", type=float, default=3.0, help="Pathology teacher DISTS/Gram/OT weight.")
    parser.add_argument("--w_stain", type=float, default=3.5, help="5D stain-spatial SWD + exclusivity weight.")
    parser.add_argument("--w_nce", type=float, default=0.45, help="Coarse 1/4+1/8 PatchNCE weight.")
    parser.add_argument("--w_envelope", type=float, default=2.0, help="Macro envelope + glass cleanliness weight.")
    parser.add_argument("--w_r1", type=float, default=2.5, help="R1 gradient penalty weight.")

    parser.add_argument("--tile_size", type=int, default=1024, help="Full-FOV evaluation tile size.")
    parser.add_argument("--overlap", type=int, default=128, help="Full-FOV evaluation tile overlap.")
    parser.add_argument("--val_max_slides", type=int, default=4, help="Max validation slides per eval.")
    parser.add_argument(
        "--snapshot_steps",
        type=int,
        nargs="*",
        default=[1, 50, 100],
        help="Global step snapshots at which to run Full-FOV validation.",
    )
    parser.add_argument("--amp", action="store_true", help="Enable mixed-precision training.")
    parser.add_argument(
        "--amp_dtype",
        type=str,
        choices=["bf16", "fp16"],
        default="bf16",
        help="Mixed-precision dtype when --amp is enabled.",
    )
    parser.add_argument(
        "--teacher_weights",
        type=str,
        default=None,
        help="Optional path to bt_rn50_ep200.torch for ShiftInvariantPathologyTeacher.",
    )
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default=None,
        help="Optional path to a v9 last_checkpoint.pth to resume training.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(list(argv) if argv is not None else None)


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"histosynth_v9.{log_path.parent.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


def _amp_context(device: torch.device, args: argparse.Namespace) -> tuple[bool, torch.dtype]:
    amp_dtype = torch.bfloat16 if getattr(args, "amp_dtype", "bf16") == "bf16" else torch.float16
    enabled = bool(getattr(args, "amp", False) and (device.type == "cuda" or amp_dtype == torch.bfloat16))
    return enabled, amp_dtype


def _extract_tissue_crops(
    img: torch.Tensor,
    m_tissue: torch.Tensor,
    size: int = 512,
    num_crops: int = 4,
) -> torch.Tensor:
    """Sample 1:1 native tissue-dense crops from Full-FOV frames for cellular PatchGAN."""
    bsz, _, h, w = img.shape
    ch_sz = min(size, h)
    cw_sz = min(size, w)
    if h <= ch_sz and w <= cw_sz:
        return img
    crops: List[torch.Tensor] = []
    # Strided 8x subsampling of tissue mask for fast coordinate picking
    mt_sub = m_tissue[:, 0, ::8, ::8]
    for b in range(bsz):
        fg = torch.nonzero(mt_sub[b] > 0.35, as_tuple=False)
        for _ in range(max(1, num_crops)):
            if fg.size(0) > 0:
                pick = fg[int(torch.randint(0, fg.size(0), (1,), device=img.device).item())]
                cy = int(pick[0].item()) * 8
                cx = int(pick[1].item()) * 8
                y0 = max(0, min(h - ch_sz, cy - ch_sz // 2))
                x0 = max(0, min(w - cw_sz, cx - cw_sz // 2))
            else:
                y0 = int(torch.randint(0, max(1, h - ch_sz + 1), (1,), device=img.device).item())
                x0 = int(torch.randint(0, max(1, w - cw_sz + 1), (1,), device=img.device).item())
            crops.append(img[b : b + 1, :, y0 : y0 + ch_sz, x0 : x0 + cw_sz])
    return torch.cat(crops, dim=0)


def _all_grads_finite(module: nn.Module) -> bool:
    """Return True if all non-None parameter gradients are finite (guards against NaN poisoning)."""
    for p in module.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def train_step(
    batch: Dict[str, Any],
    netG: HistoSynthGenerator,
    netD: MultiScaleSpectralPatchDiscriminator,
    teacher: ShiftInvariantPathologyTeacher,
    opt_G: torch.optim.Optimizer,
    opt_D: torch.optim.Optimizer,
    scaler_G: Optional[torch.amp.GradScaler],
    scaler_D: Optional[torch.amp.GradScaler],
    global_step: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    """Execute one adversarial + pathology-teacher training step (supports both patches and Full-FOV 3840x2144)."""
    x_m11 = batch["input"].to(device=device, dtype=torch.float32, non_blocking=True)
    gt_m11 = batch["gt"].to(device=device, dtype=torch.float32, non_blocking=True)
    struct_3ch = batch["struct"].to(device=device, dtype=torch.float32, non_blocking=True)
    m_glass = batch["m_glass"].to(device=device, dtype=torch.float32, non_blocking=True)
    m_tissue = batch["m_tissue"].to(device=device, dtype=torch.float32, non_blocking=True)

    with torch.no_grad():
        if struct_3ch.numel() == 0 or m_glass.numel() == 0 or m_tissue.numel() == 0:
            struct_3ch, m_glass, m_tissue = extract_coarse_structural_envelope(x_m11)
        gt_wb_01, m_t_gt, _ = normalize_gt_and_extract_chromatic_mask(
            ((gt_m11 + 1.0) * 0.5).clamp(0.0, 1.0)
        )
        gt_target_m11 = gt_wb_01 * 2.0 - 1.0

    amp_enabled, amp_dtype = _amp_context(device, args)
    r1_every = max(1, int(getattr(args, "r1_every", 4)))
    is_fullfov = max(x_m11.shape[-2], x_m11.shape[-1]) > 1024

    # 1. Discriminator update (strictly FP32 so SpectralNorm power iteration never underflows in bf16)
    netD.train()
    netG.train()
    _set_requires_grad(netD, True)
    opt_D.zero_grad(set_to_none=True)

    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            rec_detached = netG(
                x_m11,
                struct_3ch=struct_3ch,
                m_glass=m_glass,
                m_tissue=m_tissue,
                deterministic=False,
            )

    with torch.amp.autocast(device_type=device.type, enabled=False):
        if is_fullfov:
            real_crops_d = _extract_tissue_crops(gt_target_m11.float(), m_t_gt, size=512, num_crops=6)
            fake_crops_d = _extract_tissue_crops(rec_detached.detach().float(), m_tissue, size=512, num_crops=6)
            d_real_logits, _ = netD(real_crops_d)
            d_fake_logits, _ = netD(fake_crops_d)
            loss_d_crops = compute_multiscale_gan_d_loss(d_real_logits, d_fake_logits)

            real_half = F.avg_pool2d(gt_target_m11.float(), kernel_size=2, stride=2)
            fake_half = F.avg_pool2d(rec_detached.detach().float(), kernel_size=2, stride=2)
            d_real_full, _ = netD(real_half)
            d_fake_full, _ = netD(fake_half)
            loss_d_full = compute_multiscale_gan_d_loss(d_real_full, d_fake_full)
            loss_d_adv = 0.65 * loss_d_crops + 0.35 * loss_d_full
        else:
            real_crops_d = gt_target_m11.float()
            d_real_logits, _ = netD(real_crops_d)
            d_fake_logits, _ = netD(rec_detached.detach().float())
            loss_d_adv = compute_multiscale_gan_d_loss(d_real_logits, d_fake_logits)

        loss_r1_val = 0.0
        loss_d_total = loss_d_adv.float()
        if global_step % r1_every == 0:
            loss_r1 = compute_r1_gradient_penalty(netD, real_crops_d)
            loss_r1_val = float(loss_r1.detach().item())
            loss_d_total = loss_d_total + float(args.w_r1) * loss_r1

    if torch.isfinite(loss_d_total):
        loss_d_total.backward()
        if _all_grads_finite(netD):
            torch.nn.utils.clip_grad_norm_(netD.parameters(), max_norm=2.0)
            opt_D.step()
    opt_D.zero_grad(set_to_none=True)

    del rec_detached, d_real_logits, d_fake_logits, real_crops_d

    # 2. Generator update (Full-FOV leaf-decoupled sequential backward when is_fullfov=True)
    _set_requires_grad(netD, False)
    opt_G.zero_grad(set_to_none=True)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        rec_m11 = netG(
            x_m11,
            struct_3ch=struct_3ch,
            m_glass=m_glass,
            m_tissue=m_tissue,
            deterministic=False,
        )

    rec_f32 = rec_m11.float()
    conc_f32 = (
        netG.last_stain_conc.float()
        if getattr(netG, "last_stain_conc", None) is not None
        else None
    )

    if is_fullfov:
        rec_leaf = rec_f32.detach().requires_grad_(True)
        conc_leaf = conc_f32.detach().requires_grad_(True) if conc_f32 is not None else None

        def _accum_leaf(loss_t: torch.Tensor) -> None:
            if torch.isfinite(loss_t) and loss_t.requires_grad:
                if scaler_G is not None and scaler_G.is_enabled():
                    scaler_G.scale(loss_t).backward()
                else:
                    loss_t.backward()

        # (2a) Multi-scale PatchGAN + Feature Matching strictly in FP32
        with torch.amp.autocast(device_type=device.type, enabled=False):
            fake_crops_g = _extract_tissue_crops(rec_leaf, m_tissue, size=512, num_crops=6)
            real_crops_g = _extract_tissue_crops(gt_target_m11.float(), m_t_gt, size=512, num_crops=6)
            d_fake_logits_c, d_fake_feats_c = netD(fake_crops_g)
            with torch.no_grad():
                _, d_real_feats_c = netD(real_crops_g)
            lg_c, lfm_c = compute_multiscale_gan_g_and_fm_loss(d_fake_logits_c, d_fake_feats_c, d_real_feats_c)

            fake_half_g = F.avg_pool2d(rec_leaf, kernel_size=2, stride=2)
            real_half_g = F.avg_pool2d(gt_target_m11.float(), kernel_size=2, stride=2)
            d_fake_logits_h, d_fake_feats_h = netD(fake_half_g)
            with torch.no_grad():
                _, d_real_feats_h = netD(real_half_g)
            lg_h, lfm_h = compute_multiscale_gan_g_and_fm_loss(d_fake_logits_h, d_fake_feats_h, d_real_feats_h)

            loss_gan_t = (0.65 * lg_c + 0.35 * lg_h).float()
            loss_fm_t = (0.65 * lfm_c + 0.35 * lfm_h).float()
            loss_adv_fm = float(args.w_gan) * loss_gan_t + float(args.w_fm) * loss_fm_t
        _accum_leaf(loss_adv_fm)
        loss_gan = loss_gan_t.detach()
        loss_fm = loss_fm_t.detach()
        del fake_crops_g, real_crops_g, d_fake_logits_c, d_fake_feats_c, d_real_feats_c
        del fake_half_g, real_half_g, d_fake_logits_h, d_fake_feats_h, d_real_feats_h, loss_adv_fm

        # (2b) Pathology Teacher DISTS + Gram + Non-Local OT on rec_leaf
        loss_teacher_t = compute_pathology_gram_ot_loss(
            teacher, rec_leaf, gt_target_m11.float(), m_tissue, m_t_gt
        ).float()
        _accum_leaf(float(args.w_teacher) * loss_teacher_t)
        loss_teacher = loss_teacher_t.detach()
        del loss_teacher_t

        # (2c) 5D Stain/Spatial-Derivative SWD + Macro Envelope & Glass on rec_leaf / conc_leaf
        loss_stain_t = compute_joint_stain_spatial_swd_loss(
            rec_leaf, gt_target_m11.float(), m_tissue, m_t_gt, stain_conc=conc_leaf
        ).float()
        loss_env_t = compute_macro_envelope_and_glass_loss(
            rec_leaf, x_m11, m_glass, m_tissue
        ).float()
        _accum_leaf(float(args.w_stain) * loss_stain_t + float(args.w_envelope) * loss_env_t)
        loss_stain = loss_stain_t.detach()
        loss_env = loss_env_t.detach()
        del loss_stain_t, loss_env_t

        # (2d) Coarse 1/4+1/8 PatchNCE + Surrogate backward through netG
        loss_nce_t = compute_coarse_structural_nce_loss(
            netG, x_m11, rec_f32, m_tissue=m_tissue
        ).float()
        surrogate_g = (float(args.w_nce) * loss_nce_t) if torch.isfinite(loss_nce_t) else (rec_f32.sum() * 0.0)
        if scaler_G is not None and scaler_G.is_enabled():
            surrogate_g = scaler_G.scale(surrogate_g)
        if rec_leaf.grad is not None and torch.isfinite(rec_leaf.grad).all():
            surrogate_g = surrogate_g + (rec_f32 * rec_leaf.grad.detach()).sum()
        if conc_leaf is not None and conc_leaf.grad is not None and conc_f32 is not None and torch.isfinite(conc_leaf.grad).all():
            surrogate_g = surrogate_g + (conc_f32 * conc_leaf.grad.detach()).sum()

        if surrogate_g.requires_grad and torch.isfinite(rec_f32).all():
            surrogate_g.backward()
            if _all_grads_finite(netG):
                if scaler_G is not None and scaler_G.is_enabled():
                    scaler_G.unscale_(opt_G)
                    torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=2.0)
                    scaler_G.step(opt_G)
                    scaler_G.update()
                else:
                    torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=2.0)
                    opt_G.step()
            elif scaler_G is not None and scaler_G.is_enabled():
                scaler_G.update()
        opt_G.zero_grad(set_to_none=True)
        loss_nce = loss_nce_t.detach()

        loss_g_total = (
            float(args.w_gan) * loss_gan
            + float(args.w_fm) * loss_fm
            + float(args.w_teacher) * loss_teacher
            + float(args.w_stain) * loss_stain
            + float(args.w_nce) * loss_nce
            + float(args.w_envelope) * loss_env
        )
    else:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            d_fake_logits_g, d_fake_feats_g = netD(rec_f32)
            with torch.no_grad():
                _, d_real_feats_g = netD(gt_target_m11.float())

        loss_gan, loss_fm = compute_multiscale_gan_g_and_fm_loss(
            d_fake_logits_g,
            d_fake_feats_g,
            d_real_feats_g,
        )
        loss_gan = loss_gan.float()
        loss_fm = loss_fm.float()

        loss_teacher = compute_pathology_gram_ot_loss(
            teacher,
            rec_f32,
            gt_target_m11.float(),
            m_tissue,
            m_t_gt,
        ).float()
        loss_stain = compute_joint_stain_spatial_swd_loss(
            rec_f32,
            gt_target_m11.float(),
            m_tissue,
            m_t_gt,
            stain_conc=conc_f32,
        ).float()
        loss_nce = compute_coarse_structural_nce_loss(
            netG,
            x_m11,
            rec_f32,
            m_tissue=m_tissue,
        ).float()
        loss_env = compute_macro_envelope_and_glass_loss(
            rec_f32,
            x_m11,
            m_glass,
            m_tissue,
        ).float()

        loss_g_total = (
            float(args.w_gan) * loss_gan
            + float(args.w_fm) * loss_fm
            + float(args.w_teacher) * loss_teacher
            + float(args.w_stain) * loss_stain
            + float(args.w_nce) * loss_nce
            + float(args.w_envelope) * loss_env
        )

        if torch.isfinite(loss_g_total):
            if scaler_G is not None and scaler_G.is_enabled():
                scaler_G.scale(loss_g_total).backward()
                scaler_G.unscale_(opt_G)
                if _all_grads_finite(netG):
                    torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=2.0)
                    scaler_G.step(opt_G)
                scaler_G.update()
            else:
                loss_g_total.backward()
                if _all_grads_finite(netG):
                    torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=2.0)
                    opt_G.step()
        opt_G.zero_grad(set_to_none=True)

    _set_requires_grad(netD, True)

    return {
        "loss_d": float(loss_d_total.detach().item()),
        "loss_d_adv": float(loss_d_adv.detach().item()),
        "loss_r1": loss_r1_val,
        "loss_g": float(loss_g_total.detach().item()),
        "loss_gan": float(loss_gan.detach().item()),
        "loss_fm": float(loss_fm.detach().item()),
        "loss_teacher": float(loss_teacher.detach().item()),
        "loss_stain": float(loss_stain.detach().item()),
        "loss_nce": float(loss_nce.detach().item()),
        "loss_env": float(loss_env.detach().item()),
    }


def _compute_validation_score(kpis: Dict[str, float]) -> float:
    """Composite ranking score favoring biphasic H&E separation, clean glass, and input decoupling."""
    edge_penalty = max(0.0, kpis["edge_corr_with_input"] - 0.25) * 4.0
    lumen_bonus = min(1.0, kpis["lumen_white_pct"] / 6.0) * 0.5
    sharp_bonus = min(1.5, kpis["lap_var"] / 20.0) * 0.25
    return float(
        kpis["he_biphasic_sep"]
        + kpis["glass_cleanliness"]
        + lumen_bonus
        + sharp_bonus
        - edge_penalty
    )


@torch.no_grad()
def evaluate_histosynth(
    netG: HistoSynthGenerator,
    val_dataset: UnpairedTissuePatchDataset,
    panel_path: Path,
    device: torch.device,
    tile_size: int = 1024,
    overlap: int = 128,
    max_slides: int = 4,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Evaluate generator on Full-FOV validation slides and render 5-column inspection panel."""
    was_training = netG.training
    netG.eval()
    try:
        n_eval = min(len(val_dataset), max(1, max_slides))
        all_rows: List[Dict[str, object]] = []
        per_slide: List[Dict[str, Any]] = []

        for idx in range(n_eval):
            sample = val_dataset[idx]
            x_m11 = sample["input"].unsqueeze(0).to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            gt_m11 = sample["gt"].unsqueeze(0).to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            struct_3ch = sample["struct"].unsqueeze(0).to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            m_glass = sample["m_glass"].unsqueeze(0).to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            m_tissue = sample["m_tissue"].unsqueeze(0).to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            if struct_3ch.numel() == 0 or m_glass.numel() == 0 or m_tissue.numel() == 0:
                struct_3ch, m_glass, m_tissue = extract_coarse_structural_envelope(x_m11)
            mag = str(sample.get("mag", "") or "native")

            rec_full_m11, conc_full_2ch = infer_fullfov_tiled(
                netG,
                x_m11,
                tile_size=tile_size,
                overlap=overlap,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                struct_3ch=struct_3ch,
                m_glass=m_glass,
                m_tissue=m_tissue,
            )

            rec_01 = ((rec_full_m11 + 1.0) * 0.5).clamp(0.0, 1.0)
            x_01 = ((x_m11 + 1.0) * 0.5).clamp(0.0, 1.0)
            slide_kpis = compute_histosynth_kpis(rec_01, x_01, m_tissue)
            per_slide.append({"slide_idx": idx, "mag": mag, **slide_kpis})

            slide_rows = build_validation_rows_for_slide(
                tho_full_m11=x_m11.cpu(),
                struct_full_m11=struct_3ch.cpu(),
                conc_full_2ch=conc_full_2ch.cpu(),
                rec_full_m11=rec_full_m11.cpu(),
                gt_full_m11=gt_m11.cpu(),
                slide_label=f"Val Slide {idx} ({mag})",
                crop_size=384,
            )
            all_rows.extend(slide_rows)

        kpi_keys = (
            "lap_var",
            "edge_corr_with_input",
            "lumen_white_pct",
            "he_biphasic_sep",
            "glass_cleanliness",
        )
        mean_kpis: Dict[str, float] = {}
        for k in kpi_keys:
            vals = [float(s[k]) for s in per_slide]
            mean_kpis[k] = round(sum(vals) / float(max(1, len(vals))), 4)
        mean_kpis["val_score"] = round(_compute_validation_score(mean_kpis), 4)

        saved_panel = render_histosynth_validation_panel(
            save_path=panel_path,
            rows_data=all_rows,
            metrics_summary=mean_kpis,
        )
        return {
            "kpis": mean_kpis,
            "per_slide": per_slide,
            "panel_path": str(saved_panel),
        }
    finally:
        if was_training:
            netG.train()


def _save_v9_checkpoints(
    output_dir: Path,
    netG: HistoSynthGenerator,
    netD: MultiScaleSpectralPatchDiscriminator,
    opt_G: torch.optim.Optimizer,
    opt_D: torch.optim.Optimizer,
    sched_G: torch.optim.lr_scheduler.LRScheduler,
    sched_D: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_score: float,
    kpis: Dict[str, float],
    args: argparse.Namespace,
    is_best: bool,
) -> None:
    last_payload = {
        "format_version": _V9_FORMAT_TAG,
        "epoch": epoch,
        "global_step": global_step,
        "best_score": best_score,
        "kpis": kpis,
        "netG_state_dict": netG.state_dict(),
        "netD_state_dict": netD.state_dict(),
        "opt_G_state_dict": opt_G.state_dict(),
        "opt_D_state_dict": opt_D.state_dict(),
        "sched_G_state_dict": sched_G.state_dict(),
        "sched_D_state_dict": sched_D.state_dict(),
        "args": vars(args),
    }
    torch.save(last_payload, output_dir / "last_checkpoint.pth")

    if is_best:
        best_payload = {
            "format_version": _V9_FORMAT_TAG,
            "epoch": epoch,
            "global_step": global_step,
            "best_score": best_score,
            "kpis": kpis,
            "base_ch": args.base_ch,
            "netG_state_dict": netG.state_dict(),
        }
        torch.save(best_payload, output_dir / "histosynth_netG_best.pth")


def _load_v9_resume_checkpoint(
    ckpt_path: Path,
    netG: HistoSynthGenerator,
    netD: MultiScaleSpectralPatchDiscriminator,
    opt_G: torch.optim.Optimizer,
    opt_D: torch.optim.Optimizer,
    sched_G: torch.optim.lr_scheduler.LRScheduler,
    sched_D: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[int, int, float]:
    """Load strictly a HistoSynth v9 checkpoint (rejecting any legacy weights)."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"v9 resume checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != _V9_FORMAT_TAG:
        raise ValueError(
            f"Refusing non-v9 or legacy checkpoint {ckpt_path!s}: "
            f"expected format_version={_V9_FORMAT_TAG!r}."
        )
    netG.load_state_dict(payload["netG_state_dict"])
    if "netD_state_dict" in payload:
        netD.load_state_dict(payload["netD_state_dict"])
    if "opt_G_state_dict" in payload:
        opt_G.load_state_dict(payload["opt_G_state_dict"])
    if "opt_D_state_dict" in payload:
        opt_D.load_state_dict(payload["opt_D_state_dict"])
    if "sched_G_state_dict" in payload:
        sched_G.load_state_dict(payload["sched_G_state_dict"])
    if "sched_D_state_dict" in payload:
        sched_D.load_state_dict(payload["sched_D_state_dict"])

    start_epoch = int(payload.get("epoch", 0)) + 1
    global_step = int(payload.get("global_step", 0))
    best_score = float(payload.get("best_score", -1e9))
    return start_epoch, global_step, best_score


def _write_metrics_json(
    metrics_path: Path,
    history: List[Dict[str, Any]],
    best_score: float,
    global_step: int,
) -> None:
    payload = {
        "format_version": _V9_FORMAT_TAG,
        "global_step": global_step,
        "best_score": round(best_score, 4),
        "latest": history[-1] if history else {},
        "history": history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Run clean-slate CTU-HistoSynth v9.0 training and Full-FOV evaluation."""
    args = parse_args(argv)
    _seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(output_dir / "training.log")
    metrics_path = output_dir / "metrics.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype = _amp_context(device, args)
    use_grad_scaler = bool(amp_enabled and device.type == "cuda" and amp_dtype == torch.float16)

    data_roots = args.data_root[0] if len(args.data_root) == 1 else args.data_root
    train_dataset = UnpairedTissuePatchDataset(
        data_root=data_roots,
        phase="train",
        crop_size=args.train_patch_size,
        max_samples_per_mag=args.max_samples_per_mag,
        seed=args.seed,
    )
    val_dataset = UnpairedTissuePatchDataset(
        data_root=data_roots,
        phase="val",
        crop_size=0,
        seed=args.seed,
    )
    if len(train_dataset) == 0:
        raise RuntimeError(f"No training images discovered under data_root={args.data_root}")
    if len(val_dataset) == 0:
        raise RuntimeError(f"No validation images discovered under data_root={args.data_root}")

    effective_bs = min(args.batch_size, len(train_dataset))
    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_bs,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_dataset) >= effective_bs),
    )

    netG = HistoSynthGenerator(
        base_ch=args.base_ch,
        use_checkpoint=args.use_checkpoint,
    ).to(device)
    netD = MultiScaleSpectralPatchDiscriminator(
        in_channels=3,
        base_ch=args.base_ch,
        num_scales=3,
    ).to(device)
    teacher = ShiftInvariantPathologyTeacher(weights_path=args.teacher_weights).to(device)

    opt_G = torch.optim.AdamW(netG.parameters(), lr=args.lr_G, betas=(0.5, 0.999), weight_decay=1e-4)
    opt_D = torch.optim.AdamW(netD.parameters(), lr=args.lr_D, betas=(0.5, 0.999), weight_decay=1e-4)
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=max(1, args.epochs), eta_min=1e-6)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=max(1, args.epochs), eta_min=1e-6)

    scaler_G = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if use_grad_scaler else None
    scaler_D = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if use_grad_scaler else None

    start_epoch = 1
    global_step = 0
    best_score = -1e9
    if args.resume_ckpt:
        start_epoch, global_step, best_score = _load_v9_resume_checkpoint(
            Path(args.resume_ckpt),
            netG,
            netD,
            opt_G,
            opt_D,
            sched_G,
            sched_D,
        )
        logger.info("Resumed v9 checkpoint %s at epoch=%d step=%d", args.resume_ckpt, start_epoch, global_step)

    snapshot_set = set(args.snapshot_steps or [])
    history: List[Dict[str, Any]] = []
    if metrics_path.is_file() and args.resume_ckpt:
        try:
            prev = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("history"), list):
                history = prev["history"]
        except Exception:
            pass

    logger.info(
        "Starting CTU-HistoSynth v9.0 | device=%s amp=%s(%s) | train=%d val=%d | teacher=%s",
        device,
        amp_enabled,
        args.amp_dtype,
        len(train_dataset),
        len(val_dataset),
        teacher.loaded_source,
    )

    last_eval: Dict[str, Any] = {}
    stop_early = False

    for epoch in range(start_epoch, args.epochs + 1):
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        t0 = time.time()
        epoch_losses: Dict[str, float] = {}
        num_batches = 0

        for batch in train_loader:
            global_step += 1
            step_stats = train_step(
                batch=batch,
                netG=netG,
                netD=netD,
                teacher=teacher,
                opt_G=opt_G,
                opt_D=opt_D,
                scaler_G=scaler_G,
                scaler_D=scaler_D,
                global_step=global_step,
                args=args,
                device=device,
            )
            num_batches += 1
            for k, v in step_stats.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v

            if global_step in snapshot_set:
                snap_panel = output_dir / f"histosynth_panel_step_{global_step:06d}.png"
                snap_eval = evaluate_histosynth(
                    netG=netG,
                    val_dataset=val_dataset,
                    panel_path=snap_panel,
                    device=device,
                    tile_size=args.tile_size,
                    overlap=args.overlap,
                    max_slides=args.val_max_slides,
                    use_amp=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                vram_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
                logger.info(
                    "Snapshot step=%d (VRAM=%.1fMB) | kpis=%s | panel=%s",
                    global_step,
                    vram_mb,
                    snap_eval["kpis"],
                    snap_panel.name,
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_early = True
                break

        sched_G.step()
        sched_D.step()

        avg_losses = {
            k: round(v / float(max(1, num_batches)), 4) for k, v in epoch_losses.items()
        }
        panel_path = output_dir / f"histosynth_panel_epoch_{epoch:03d}.png"
        eval_res = evaluate_histosynth(
            netG=netG,
            val_dataset=val_dataset,
            panel_path=panel_path,
            device=device,
            tile_size=args.tile_size,
            overlap=args.overlap,
            max_slides=args.val_max_slides,
            use_amp=amp_enabled,
            amp_dtype=amp_dtype,
        )
        last_eval = eval_res
        kpis = eval_res["kpis"]
        val_score = float(kpis["val_score"])
        is_best = val_score >= best_score
        if is_best:
            best_score = val_score

        _save_v9_checkpoints(
            output_dir=output_dir,
            netG=netG,
            netD=netD,
            opt_G=opt_G,
            opt_D=opt_D,
            sched_G=sched_G,
            sched_D=sched_D,
            epoch=epoch,
            global_step=global_step,
            best_score=best_score,
            kpis=kpis,
            args=args,
            is_best=is_best,
        )

        vram_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "lr_G": round(opt_G.param_groups[0]["lr"], 8),
            "lr_D": round(opt_D.param_groups[0]["lr"], 8),
            "elapsed_sec": round(time.time() - t0, 2),
            "vram_peak_mb": vram_mb,
            "losses": avg_losses,
            "kpis": kpis,
            "panel_path": eval_res["panel_path"],
            "is_best": is_best,
        }
        history.append(record)
        _write_metrics_json(metrics_path, history, best_score, global_step)

        logger.info(
            "Epoch %03d/%03d (step=%d, %.1fs, VRAM=%.1fMB) | G=%.4f D=%.4f (FM=%.4f Teach=%.4f Stain=%.4f NCE=%.4f) | KPIs=%s | best=%s",
            epoch,
            args.epochs,
            global_step,
            record["elapsed_sec"],
            vram_mb,
            avg_losses.get("loss_g", 0.0),
            avg_losses.get("loss_d", 0.0),
            avg_losses.get("loss_fm", 0.0),
            avg_losses.get("loss_teacher", 0.0),
            avg_losses.get("loss_stain", 0.0),
            avg_losses.get("loss_nce", 0.0),
            kpis,
            is_best,
        )

        if stop_early:
            break

    return {
        "output_dir": str(output_dir),
        "global_step": global_step,
        "best_score": best_score,
        "last_eval": last_eval,
        "metrics_path": str(metrics_path),
    }


if __name__ == "__main__":
    main()

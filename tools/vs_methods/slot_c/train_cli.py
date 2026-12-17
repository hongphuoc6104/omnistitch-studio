"""CLI entrypoint for Slot C (`@trainer-3`) virtual H&E staining training & 7-gate VAL eval.

Runs inside the isolated Colab venv (`/content/ctup_venv/bin/python -u -m tools.vs_methods.slot_c.train_cli ...`)
launched in `file-child` mode (`CASE-016`) by `drive_queue_worker.py` or `colab_job.py`.

Enforces:
- Hard TEST split veto (`split="test"` raises `PermissionError` unless unlocked by @coordinator).
- Framework Probe (`CASE-022/024`): 1 forward + backward + finite-gradient check on real-shaped
  tensors at exact target precision before entering the long training loop.
- Automatic `CTUP_RESUME_CKPT` cross-account failover from `shared_runs/<job_id>/` (#178).
- Separate `10X` and `4X` model runs with reserved VAL time budget (`CASE-023`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from tools.vs_bench.data import DEFAULT_MANIFEST_PATH
from .engine import SlotCEngineConfig, SlotCTrainer, detect_precision_mode


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_framework_probe(
    model: torch.nn.Module,
    patch_size: int,
    amp_dtype: Optional[torch.dtype],
    device: torch.device,
    batch_size: int = 2,
) -> Dict[str, Any]:
    """Execute 1 synthetic forward+backward probe verifying CUDA, precision & finite grads (CASE-022/024)."""
    probe_b = min(2, max(1, int(batch_size)))
    probe_hw = min(int(patch_size), 256)
    x_dummy = torch.empty((probe_b, 3, probe_hw, probe_hw), device=device).uniform_(-0.8, 0.8)
    y_dummy = torch.empty((probe_b, 3, probe_hw, probe_hw), device=device).uniform_(-0.8, 0.8)
    m_tissue = torch.ones((probe_b, 1, probe_hw, probe_hw), device=device)
    m_glass = torch.zeros((probe_b, 1, probe_hw, probe_hw), device=device)

    probe_batch: Dict[str, Any] = {
        "unstained": x_dummy,
        "he": y_dummy,
        "m_tissue": m_tissue,
        "m_glass": m_glass,
        "pair_iou": torch.tensor([0.65] if probe_b == 1 else [0.0, 0.65], device=device),
        "is_paired": torch.tensor([True] if probe_b == 1 else [False, True], device=device),
        "split": ["train"] * probe_b,
    }

    model.train()
    model.zero_grad(set_to_none=True)
    loss_g, logs_g = model.compute_generator_step(probe_batch, global_step=1, amp_dtype=amp_dtype)
    if not torch.isfinite(loss_g):
        raise FloatingPointError(f"Framework probe failed: non-finite loss_g={loss_g.item()}")
    loss_g.backward()

    checked_grads = 0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            if not torch.isfinite(p.grad).all():
                raise FloatingPointError(f"Framework probe failed: non-finite grad in {name}")
            checked_grads += 1
    if checked_grads == 0:
        raise RuntimeError("Framework probe failed: zero parameters received gradients")

    probe_loss_val = round(float(loss_g.detach().item()), 5)
    del probe_batch, x_dummy, y_dummy, m_tissue, m_glass, loss_g
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return {
        "framework_probe": "OK",
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "probe_loss_g": probe_loss_val,
        "checked_grad_tensors": checked_grads,
        "teacher_source": getattr(getattr(model, "teacher", None), "loaded_source", "none"),
        "logs_keys": sorted(logs_g.keys()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CTU_P Slot C Virtual Staining Trainer CLI")
    p.add_argument("--job-id", default=os.environ.get("CTUP_JOB_ID", "slot_c_run"))
    p.add_argument("--method", default="stego_dcl_beerlambert", help="Registered Slot C method name")
    p.add_argument("--mag", default="10X", choices=("4X", "10X"), help="Isolated magnification")
    p.add_argument(
        "--data-root",
        default=os.environ.get("CTUP_DATA_DIR", "/content/local_clinical_data"),
        help="Root directory containing staged 4X/ and 10X/ cohorts",
    )
    p.add_argument(
        "--manifest",
        default=os.environ.get("CTUP_MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)),
        help="Path to ctup_cohort_manifest.json",
    )
    p.add_argument(
        "--local-work-dir",
        default=os.environ.get("CTUP_JOB_DIR", "/content/ctup_work/slot_c"),
        help="Local VM SSD working directory",
    )
    p.add_argument(
        "--drive-run-dir",
        default=os.environ.get("CTUP_RUN_DRIVE_DIR", ""),
        help="Shared Drive output directory (shared_runs/<job_id>)",
    )
    p.add_argument(
        "--resume-ckpt",
        default=os.environ.get("CTUP_RESUME_CKPT", ""),
        help="Optional explicit checkpoint path to resume",
    )
    p.add_argument(
        "--warm-init-ckpt",
        default="",
        help="Optional prior-round checkpoint path to warm-initialize model weights at step=0 when not resuming",
    )
    p.add_argument(
        "--reset-disc-on-warm-init",
        action="store_true",
        help="Keep fresh netD & LeCam buffers when warm-initializing netG/contrastive weights",
    )
    p.add_argument("--patch-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--lr-g", type=float, default=1.0e-4)
    p.add_argument("--lr-d", type=float, default=1.8e-4)
    p.add_argument("--amp-mode", default=os.environ.get("AMP_DTYPE", "auto"), choices=("auto", "bf16", "fp32", "fp16"))
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--ckpt-every", type=int, default=1_000)
    p.add_argument("--ema-snap-every", type=int, default=2_000)
    p.add_argument("--max-wall-sec", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-val-slides", type=int, default=20, help="Max Full-FOV VAL slides per periodic eval (0=all; 20=full 10X judge set)")
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--tile-overlap", type=int, default=256)
    p.add_argument("--allow-hf-judges", action="store_true", help="Enable Phikon-v2 / Midnight judges on Colab")
    p.add_argument("--model-kwargs-json", default="{}", help="JSON dict of extra method kwargs")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke", action="store_true", help="Short <=10 min smoke mode (60 steps, fast VAL)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    import cv2
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass
    from .data_eval import SlotCDataConfig, assert_not_test_split, build_slot_c_train_loader, evaluate_slot_c_val
    from .model_losses import build_slot_c_method

    args = build_arg_parser().parse_args(argv)
    seed_everything(args.seed)

    # Enforce hard TEST split veto before touching any files
    assert_not_test_split("train")
    assert_not_test_split("val")

    mag = args.mag.upper()
    data_root_p = Path(args.data_root)
    mag_subdir = data_root_p / mag
    data_roots: List[Path] = [mag_subdir] if mag_subdir.is_dir() else [data_root_p]

    max_steps = 60 if args.smoke and args.max_steps == 20_000 else args.max_steps
    eval_every = 30 if args.smoke and args.eval_every == 1_000 else args.eval_every
    ckpt_every = 30 if args.smoke and args.ckpt_every == 1_000 else args.ckpt_every
    ema_snap_every = 20 if args.smoke and args.ema_snap_every == 2_000 else args.ema_snap_every
    early_panels = (10, 20) if args.smoke else (100, 400)
    max_val_slides = 4 if args.smoke and args.max_val_slides == 20 else args.max_val_slides
    max_wall_sec = 480.0 if args.smoke and args.max_wall_sec <= 0.0 else args.max_wall_sec

    model_kwargs = json.loads(args.model_kwargs_json) if args.model_kwargs_json else {}
    model_kwargs.setdefault("magnification", mag)
    if args.allow_hf_judges:
        model_kwargs.setdefault("allow_teacher_download", True)

    engine_cfg = SlotCEngineConfig(
        job_id=args.job_id,
        slot="slot_c",
        method_name=args.method,
        magnification=mag,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_steps=max_steps,
        warmup_steps=min(args.warmup_steps, max(2, max_steps // 4)),
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        amp_mode=args.amp_mode,
        eval_every_steps=eval_every,
        early_panel_steps=early_panels,
        ckpt_every_steps=ckpt_every,
        ema_snapshot_every_steps=ema_snap_every,
        posthoc_sigma_sweep=(0.05, 0.10, 0.15) if args.smoke else (0.03, 0.05, 0.08, 0.12, 0.18),
        max_wall_time_sec=max_wall_sec,
        local_work_dir=args.local_work_dir,
        drive_run_dir=args.drive_run_dir if args.drive_run_dir else None,
        manifest_path=args.manifest,
        seed=args.seed,
        model_kwargs=model_kwargs,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, amp_dtype, _ = detect_precision_mode(engine_cfg.amp_mode, device)

    model = build_slot_c_method({"method_name": args.method, **model_kwargs}).to(device)
    if args.warm_init_ckpt and not args.resume_ckpt and Path(args.warm_init_ckpt).is_file():
        warm_blob = torch.load(args.warm_init_ckpt, map_location="cpu", weights_only=False)
        ms = warm_blob.get("model_state", warm_blob)
        if isinstance(ms, dict):
            if getattr(args, "reset_disc_on_warm_init", False):
                ms = {
                    k: v
                    for k, v in ms.items()
                    if not (
                        k.startswith("netD.")
                        or k.startswith("ema_logit_")
                        or k == "lecam_initialized"
                    )
                }
            missing, unexpected = model.load_state_dict(ms, strict=False)
            # Also seed netG from prior best online_ema_state if present so step=0 starts at best EMA quality!
            ema_sd = (warm_blob.get("ema_state") or {}).get("online_ema_state")
            if isinstance(ema_sd, dict) and hasattr(model, "generator_module"):
                model.generator_module().load_state_dict(ema_sd, strict=False)
            print(
                f"[slot_c] WARM_INIT_OK from {args.warm_init_ckpt} "
                f"(reset_disc={bool(getattr(args, 'reset_disc_on_warm_init', False))}, "
                f"missing={len(missing)}, unexpected={len(unexpected)}, ema_seeded={isinstance(ema_sd, dict)})",
                flush=True,
            )
    probe_info = run_framework_probe(
        model=model,
        patch_size=args.patch_size,
        amp_dtype=amp_dtype,
        device=device,
        batch_size=args.batch_size,
    )
    print("[slot_c] FRAMEWORK_PROBE_OK:", json.dumps(probe_info), flush=True)

    data_cfg = SlotCDataConfig(
        data_roots=[str(p) for p in data_roots],
        manifest_path=args.manifest,
        magnification=mag,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    train_loader = build_slot_c_train_loader(data_cfg)

    def _val_fn(gen_ema: torch.nn.Module, step: int, panel_path: Path) -> Dict[str, Any]:
        rep = evaluate_slot_c_val(
            generator_ema=gen_ema,
            data_roots=data_roots,
            manifest_path=Path(args.manifest),
            magnification=mag,
            output_panel_path=panel_path,
            export_val_preds_dir=Path(args.local_work_dir) / "_val_preds_stage",
            step=step,
            max_slides=max_val_slides,
            tile_size=args.tile_size,
            overlap=args.tile_overlap,
            allow_download=args.allow_hf_judges,
            device=device,
        )
        print(
            f"[slot_c][VAL step={step}] gates_pass={rep.get('all_7_gates_pass')} "
            f"j_rank={rep.get('j_rank')} gates={rep.get('gates_7')}",
            flush=True,
        )
        return rep

    trainer = SlotCTrainer(
        config=engine_cfg,
        model=model,
        train_loader=train_loader,
        val_eval_fn=_val_fn,
        device=device,
    )
    if args.warm_init_ckpt and not args.resume_ckpt and Path(args.warm_init_ckpt).is_file():
        # Preserve warm-initialized EMA smoothing (100 when re-coupling fresh netD, else 400)
        trainer.ema.step_offset = 100 if getattr(args, "reset_disc_on_warm_init", False) else 400
    summary = trainer.train(resume_path=args.resume_ckpt if args.resume_ckpt else None)
    print("[slot_c] RUN_SUMMARY:", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

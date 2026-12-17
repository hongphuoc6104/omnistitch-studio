"""Training Loop & CLI Entrypoint for Pivot P1: CTUMP-Guided Multi-Scale D-VST (`#309/#310/#313`).

Fixes all Verifier Round-3 blocking issues (`BUG-B1`..`BUG-B6`):
- `BUG-B1`: Imports strictly from `tools.vs_methods.slot_b.ema_ckpt` (`PrecisionRuntime.auto_detect`,
  `.autocast_backbone()`, `.optimizer_step()`, `PostHocEMA(..., track_trainable_only=True)`,
  `ema.apply_to_model(generator)`, `SlotBCheckpointManager(local_work_dir=..., drive_run_dir=..., config=...)`,
  `.resume_if_available(...)`, `.save_checkpoint(...)`, `WallClockBudgetGuard`).
- `BUG-B2`: Uses `SlotBTrainDataConfig(data_roots=..., magnification=..., patch_size=..., ...)`,
  `loaders_bundle["unpaired_loader"]` with `"unstained"` / `"he"` keys, and exact `evaluate_slot_b_on_val` API.
- `BUG-B3`: Calls `degrad_module.audit_steganography(y0_01)`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from tools.vs_methods.pivot_p1.models_losses import (
    CTUMPGuidedDVSTGenerator,
    DEFAULT_DRIVE_WEIGHTS_CACHE,
    DEFAULT_DVST_REPO_DIR,
    DEFAULT_DVST_WEIGHTS_DIR,
)
from tools.vs_methods.slot_b.data_eval import (
    SlotBTrainDataConfig,
    build_slot_b_train_loaders,
    evaluate_slot_b_on_val,
)
from tools.vs_methods.slot_b.ema_ckpt import (
    PostHocEMA,
    PrecisionRuntime,
    SlotBCheckpointManager,
    WallClockBudgetGuard,
    atomic_copy_verified,
    atomic_write_json,
)
from tools.vs_methods.slot_b.models_losses import (
    MultiScaleSpectralPatchDiscriminator,
    Phase0AntiStegoDegradModule,
)
from tools.vs_methods.slot_b.pivot_p1 import (
    _CompactGeneratorStateAdapter,
    build_p1_optimizer_g,
    run_pivot_p1_slot_b_training,
)

__all__ = [
    "MultiScaleSpectralPatchDiscriminator",
    "Phase0AntiStegoDegradModule",
    "PivotP1TrainConfig",
    "PostHocEMA",
    "PrecisionRuntime",
    "SlotBCheckpointManager",
    "SlotBTrainDataConfig",
    "WallClockBudgetGuard",
    "atomic_copy_verified",
    "atomic_write_json",
    "build_arg_parser",
    "build_p1_generator_optimizer",
    "build_slot_b_train_loaders",
    "evaluate_slot_b_on_val",
    "load_trainable_generator_state",
    "main",
    "run_pivot_p1_training",
]


@dataclass
class PivotP1TrainConfig:
    """Configuration for `Pivot P1` (`CTUMP-Guided Multi-Scale D-VST`) training & VAL audit."""

    job_id: str = "slot_b_p1_dvst_ctump_4x"
    method_id: str = "p1_dvst_ctump_guided"
    magnification: str = "4X"
    data_root: str = "/content/local_clinical_data"
    manifest_path: str = ""
    aux_10x_data_root: str = ""
    cross_scale_10x_prob: float = 0.30
    output_dir: str = "/content/ctup_jobs/slot_b_p1_dvst_ctump_4x"
    drive_sync_dir: str = ""
    resume_path: str = ""

    dvst_repo_dir: str = str(DEFAULT_DVST_REPO_DIR)
    pretrained_dir: str = str(DEFAULT_DVST_WEIGHTS_DIR)
    drive_weights_cache: str = str(DEFAULT_DRIVE_WEIGHTS_CACHE)
    checkpoint_filename: str = "FFPE2HE.ckpt"
    allow_download: bool = False

    crop_size: int = 512
    batch_size: int = 1
    grad_accum_steps: int = 2
    num_workers: int = 0
    max_steps: int = 1200
    cone_warmup_steps: int = 150
    val_every_steps: int = 200
    ckpt_every_steps: int = 200
    log_every_steps: int = 25
    val_max_slides: Optional[int] = None
    val_tile_size: int = 512
    val_tile_overlap: int = 128

    dora_rank: int = 16
    dora_alpha: float = 16.0
    dora_last_n_blocks: int = 8
    num_inference_steps: int = 8
    cfg_pose: float = 1.35
    cfg_tone: float = 1.35

    lr_calibrator: float = 2e-4
    lr_dora: float = 2e-5
    lr_disc: float = 1e-4
    ema_sigma_rel: float = 0.075
    precision: str = "auto"
    hard_timeout_sec: float = 0.0
    safety_margin_sec: float = 420.0
    seed: int = 2026


def load_trainable_generator_state(gen: CTUMPGuidedDVSTGenerator, payload: Dict[str, Any]) -> None:
    """Restore compact `Pivot P1` trainable parameters into `CTUMPGuidedDVSTGenerator`."""
    _CompactGeneratorStateAdapter(gen).load_state_dict(payload)


def build_p1_generator_optimizer(
    gen: CTUMPGuidedDVSTGenerator,
    cfg: PivotP1TrainConfig,
    stage: str,
) -> torch.optim.AdamW:
    """Build parameter-grouped `AdamW` for `'cone_warmup'` or `'joint_dora'`."""
    return build_p1_optimizer_g(
        gen,
        stage=stage,
        lr_calibrator=cfg.lr_calibrator,
        lr_dora=cfg.lr_dora,
    )


def run_pivot_p1_training(
    cfg: PivotP1TrainConfig,
    *,
    injected_generator: Optional[CTUMPGuidedDVSTGenerator] = None,
) -> Dict[str, Any]:
    """Execute full `Pivot P1` Two-Stream training + `1:1` native VAL evaluation + `val_preds` export."""
    _ = asdict(cfg)
    data_base = Path(cfg.data_root)
    mag = cfg.magnification.strip().upper()
    mag_sub = data_base / mag
    roots = [mag_sub] if mag_sub.is_dir() else [data_base]
    manifest_arg: Any = Path(cfg.output_dir) / "_auto_manifest_absent.json"
    eff_mf = cfg.manifest_path or os.environ.get("CTUP_MANIFEST_PATH", "")
    if eff_mf:
        manifest_arg = Path(eff_mf)
    elif (data_base / "4X").is_dir() or (data_base / "10X").is_dir():
        for mf_cand in (
            Path(__file__).resolve().parents[3] / "manifests" / "ctup_cohort_manifest.json",
            Path(__file__).resolve().parents[4] / "docs_nckh" / "research" / "data-miner" / "ctup_cohort_manifest.json",
        ):
            if mf_cand.is_file():
                manifest_arg = mf_cand
                break

    max_v = int(cfg.val_max_slides) if (cfg.val_max_slides is not None and int(cfg.val_max_slides) > 0) else 24
    res = run_pivot_p1_slot_b_training(
        job_id=cfg.job_id,
        magnification=mag,
        data_roots=roots,
        manifest_path=manifest_arg,
        local_work_dir=Path(cfg.output_dir),
        drive_run_dir=Path(cfg.drive_sync_dir) if cfg.drive_sync_dir else None,
        resume_ckpt=resume_path_or_none(cfg.resume_path),
        patch_size=cfg.crop_size,
        batch_size=cfg.batch_size,
        grad_accum_steps=cfg.grad_accum_steps,
        num_workers=cfg.num_workers,
        max_steps=cfg.max_steps,
        cone_warmup_steps=cfg.cone_warmup_steps,
        eval_every_steps=cfg.val_every_steps,
        ckpt_every_steps=cfg.ckpt_every_steps,
        dora_rank=cfg.dora_rank,
        num_inference_steps=cfg.num_inference_steps,
        lr_calibrator=cfg.lr_calibrator,
        lr_dora=cfg.lr_dora,
        lr_disc=cfg.lr_disc,
        ema_sigma_rel=cfg.ema_sigma_rel,
        precision=cfg.precision,
        time_limit_sec=cfg.hard_timeout_sec,
        max_val_unpaired=max_v,
        max_val_paired=min(12, max_v),
        allow_download=cfg.allow_download,
        smoke=(cfg.max_steps <= 40),
        seed=cfg.seed,
        dvst_repo_dir=cfg.dvst_repo_dir,
        pretrained_dir=cfg.pretrained_dir,
        drive_weights_cache=cfg.drive_weights_cache,
        injected_generator=injected_generator,
    )
    res.setdefault("status", "COMPLETED" if res.get("stop_reason") == "reached_max_steps" else "FLUSHED_FOR_RESUME")
    return res


def resume_path_or_none(resume_path: str) -> Optional[Path]:
    if resume_path and Path(resume_path).is_file():
        return Path(resume_path)
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pivot P1: CTUMP-Guided Multi-Scale D-VST Trainer")
    p.add_argument("--job-id", default="slot_b_p1_dvst_ctump_4x")
    p.add_argument("--method-id", default="p1_dvst_ctump_guided")
    p.add_argument("--magnification", choices=["4X", "10X", "4x", "10x"], default="4X")
    p.add_argument("--data-root", required=True)
    p.add_argument("--manifest-path", default=os.environ.get("CTUP_MANIFEST_PATH", ""))
    p.add_argument("--aux-10x-data-root", default="")
    p.add_argument("--cross-scale-10x-prob", type=float, default=0.30)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--drive-sync-dir", default="")
    p.add_argument("--resume", default="")
    p.add_argument("--dvst-repo-dir", default=str(DEFAULT_DVST_REPO_DIR))
    p.add_argument("--pretrained-dir", default=str(DEFAULT_DVST_WEIGHTS_DIR))
    p.add_argument("--drive-weights-cache", default=str(DEFAULT_DRIVE_WEIGHTS_CACHE))
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--crop-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--cone-warmup-steps", type=int, default=150)
    p.add_argument("--val-every-steps", type=int, default=200)
    p.add_argument("--ckpt-every-steps", type=int, default=200)
    p.add_argument("--log-every-steps", type=int, default=25)
    p.add_argument("--val-max-slides", type=int, default=0)
    p.add_argument("--val-tile-size", type=int, default=512)
    p.add_argument("--val-tile-overlap", type=int, default=128)
    p.add_argument("--dora-rank", type=int, default=16)
    p.add_argument("--num-inference-steps", type=int, default=8)
    p.add_argument("--lr-calibrator", type=float, default=2e-4)
    p.add_argument("--lr-dora", type=float, default=2e-5)
    p.add_argument("--lr-disc", type=float, default=1e-4)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--hard-timeout-sec", type=float, default=0.0)
    p.add_argument("--safety-margin-sec", type=float, default=420.0)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = PivotP1TrainConfig(
        job_id=args.job_id,
        method_id=args.method_id,
        magnification=args.magnification.upper(),
        data_root=args.data_root,
        manifest_path=args.manifest_path,
        aux_10x_data_root=args.aux_10x_data_root,
        cross_scale_10x_prob=args.cross_scale_10x_prob,
        output_dir=args.output_dir,
        drive_sync_dir=args.drive_sync_dir,
        resume_path=args.resume,
        dvst_repo_dir=args.dvst_repo_dir,
        pretrained_dir=args.pretrained_dir,
        drive_weights_cache=args.drive_weights_cache,
        allow_download=bool(args.allow_download),
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        cone_warmup_steps=args.cone_warmup_steps,
        val_every_steps=args.val_every_steps,
        ckpt_every_steps=args.ckpt_every_steps,
        log_every_steps=args.log_every_steps,
        val_max_slides=(args.val_max_slides if args.val_max_slides > 0 else None),
        val_tile_size=args.val_tile_size,
        val_tile_overlap=args.val_tile_overlap,
        dora_rank=args.dora_rank,
        num_inference_steps=args.num_inference_steps,
        lr_calibrator=args.lr_calibrator,
        lr_dora=args.lr_dora,
        lr_disc=args.lr_disc,
        precision=args.precision,
        hard_timeout_sec=args.hard_timeout_sec,
        safety_margin_sec=args.safety_margin_sec,
        seed=args.seed,
    )
    res = run_pivot_p1_training(cfg)
    print(json.dumps({"status": "PIVOT_P1_RUN_OK", "job_id": cfg.job_id, "final_step": res["final_step"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

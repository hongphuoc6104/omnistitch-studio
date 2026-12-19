"""Offline Track C checkpoint evaluator -> full `val_conformal_summary.json` (read-only on `.pt`).

Lets any mirrored mid-run Track C checkpoint (e.g. `checkpoint_latest.pt` copied from a live Colab
GPU VM) emit the same `CALIFUSE-CRC` patient-cluster conformal summary that the trainer writes only
at the very end of training, WITHOUT touching the running job and WITHOUT overwriting the source
checkpoint (`save_checkpoint=False`).

Usage::

    python3 -m trust_histology.track_c_foundation.eval_checkpoint \
        --checkpoint /path/to/checkpoint_latest.pt \
        --data-root /path/to/cohort --patient-manifest /path/to/manifest.json \
        --out-dir /path/to/eval_out [--eval-test] [--device cpu]

Safety defaults (non-circular / honest reporting):
  - Real pretrained frozen teachers are REQUIRED (`allow_mock_fallback=False`) unless
    `--allow-mock-teachers` is passed; mock teachers make the `[0, 1]` loss meaningless.
  - A real `val` split is REQUIRED unless `--allow-synthetic` is passed; otherwise the batch source
    would silently fall back to the synthetic phantom.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch

from .trainer import TrackCConfig, TrackCTrainer, _DirectoryOrSyntheticBatchSource, set_deterministic_seed


def config_from_checkpoint(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Parse the primitive `config_json` stored by `TrackCTrainer.save_checkpoint` (unknown keys dropped)."""
    raw = ckpt.get("config_json", "{}")
    try:
        cfg_dict = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        cfg_dict = {}
    allowed = {f.name for f in fields(TrackCConfig)}
    out = {k: v for k, v in cfg_dict.items() if k in allowed}
    if "teachers" in out and isinstance(out["teachers"], list):
        out["teachers"] = tuple(str(t) for t in out["teachers"])
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a (mirrored) Track C checkpoint and write val_conformal_summary.json"
    )
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--patient-manifest", type=str, default="")
    p.add_argument("--device", type=str, default="", help="cpu / cuda (default: auto)")
    p.add_argument("--batch-size", type=int, default=0, help="Override val batch size (0 = keep ckpt)")
    p.add_argument("--num-val-batches", type=int, default=8)
    p.add_argument("--eval-test", action="store_true", help="Also evaluate fixed tau_hat on `test` split")
    p.add_argument("--num-test-batches", type=int, default=0)
    p.add_argument("--conformal-alpha", type=float, default=-1.0, help="Override alpha (<0 = keep ckpt)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-pretrained-teachers", action="store_true")
    p.add_argument("--allow-mock-teachers", action="store_true")
    p.add_argument("--allow-synthetic", action="store_true")
    return p


def evaluate_track_c_checkpoint(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    args = build_arg_parser().parse_args(argv)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Track C checkpoint not found: {ckpt_path}")
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_kwargs = config_from_checkpoint(ckpt)
    out_dir = Path(args.out_dir)

    cfg_kwargs.update(
        {
            "data_root": args.data_root,
            "patient_manifest": args.patient_manifest,
            "overlap_manifest": "",
            "out_dir": str(out_dir),
            "resume": "",
            "smoke_test": False,
            "seed": int(args.seed),
            "pretrained_teachers": not bool(args.no_pretrained_teachers),
            "allow_mock_fallback": bool(args.allow_mock_teachers),
        }
    )
    if int(args.batch_size) > 0:
        cfg_kwargs["batch_size"] = int(args.batch_size)
    if float(args.conformal_alpha) > 0.0:
        cfg_kwargs["conformal_alpha"] = float(args.conformal_alpha)
    cfg = TrackCConfig(**cfg_kwargs)

    trainer = TrackCTrainer(cfg, device=device)
    # Load only inference weights (student + MIL head); the training-only loss queue is skipped so
    # smoke-sized (queue=128) and full-sized (queue=1024) checkpoints both evaluate cleanly.
    trainer.student.load_state_dict(ckpt["student_state_dict"])
    trainer.mil_head.load_state_dict(ckpt["mil_state_dict"])
    trainer.step_count = int(ckpt.get("step", 0))
    del ckpt
    set_deterministic_seed(int(args.seed))

    val_source = _DirectoryOrSyntheticBatchSource(cfg, split="val")
    if not val_source.he_files and not args.allow_synthetic:
        raise RuntimeError(
            "No real `val` H&E files discovered (check --data-root / --patient-manifest); "
            "refusing to calibrate on the synthetic phantom (pass --allow-synthetic to override)."
        )
    # Use patient-disjoint `train` split for fitting DELTA + OOD subspace when available
    fit_source: Optional[_DirectoryOrSyntheticBatchSource] = _DirectoryOrSyntheticBatchSource(cfg, split="train")
    if not fit_source.he_files and not args.allow_synthetic:
        fit_source = None

    test_source: Optional[_DirectoryOrSyntheticBatchSource] = None
    if args.eval_test:
        test_source = _DirectoryOrSyntheticBatchSource(cfg, split="test")
        if not test_source.he_files and not args.allow_synthetic:
            raise RuntimeError("No real `test` H&E files discovered; refusing synthetic test evaluation.")

    summary = trainer.calibrate_validation_conformal(
        val_source,
        out_dir,
        fit_source=fit_source,
        save_checkpoint=False,
        num_val_batches=int(args.num_val_batches),
        test_source=test_source,
        num_test_batches=int(args.num_test_batches) if int(args.num_test_batches) > 0 else None,
    )
    summary_out = dict(summary)
    summary_out["source_checkpoint_name"] = ckpt_path.name
    (out_dir / "val_conformal_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(json.dumps(summary_out, indent=2))
    return summary_out


if __name__ == "__main__":
    evaluate_track_c_checkpoint()

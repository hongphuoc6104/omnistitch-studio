"""Unified deterministic CLI dispatcher for the 3-Track Thesis GPU Experimental Tournament.

Supports launching and smoke-testing all three standalone tracks from a single interface:
- ``--track a``: Overlap-Equivariant Stochastic Flow Bridge + Shortcut Sampler (GPU Slot 1)
- ``--track b``: Physics-Calibrated Anti-Stego Sim2Real + Panoptic Morphometry (GPU Slot 2)
- ``--track c``: Stain-Free Foundation Alignment + Conformal Risk Control (GPU Slot 3)

Usage examples::

    python3 -m trust_histology.train_tournament --track a --smoke-test --out-dir /tmp/track_a
    python3 -m trust_histology.train_tournament --track b --smoke-test --out-dir /tmp/track_b
    python3 -m trust_histology.train_tournament --track c --smoke-test --out-dir /tmp/track_c
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import torch

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent

TRACK_REGISTRY: Dict[str, Dict[str, str]] = {
    "a": {
        "name": "track_a_stochastic_bridge",
        "package": "trust_histology.track_a_bridge",
        "default_config": "configs/track_a_stochastic_bridge.yaml",
        "description": "Overlap-Equivariant Stochastic Flow Bridge + Shortcut Hallucination Sampler",
    },
    "b": {
        "name": "track_b_sim2real_panoptic",
        "package": "trust_histology.track_b_sim2real",
        "default_config": "configs/track_b_sim2real_panoptic.yaml",
        "description": "Physics-Calibrated Anti-Stego Sim2Real + Closed-Loop Panoptic Morphometry",
    },
    "c": {
        "name": "track_c_foundation_conformal",
        "package": "trust_histology.track_c_foundation",
        "default_config": "configs/track_c_foundation_conformal.yaml",
        "description": "Stain-Free Cross-Modal Foundation Alignment + Conformal Risk Control",
    },
}


def seed_everything(seed: int = 2026) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _fallback_parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "None", "~", ""):
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_fallback_parse_yaml_scalar(tok) for tok in inner.split(",")]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file safely via ``yaml.safe_load`` (with stdlib fallback)."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text)
        return dict(loaded) if isinstance(loaded, Mapping) else {}

    # Minimal indented key-value fallback if PyYAML is absent
    root: Dict[str, Any] = {}
    stack: list[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, rest = line.strip().partition(":")
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest.strip() == "":
            child: Dict[str, Any] = {}
            parent[key.strip()] = child
            stack.append((indent, child))
        else:
            parent[key.strip()] = _fallback_parse_yaml_scalar(rest)
    return root


class JsonlMetricLogger:
    """Append-only structured JSONL training & validation metric logger."""

    def __init__(self, out_dir: Union[str, Path], filename: str = "metrics.jsonl") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / filename
        self.records: list[Dict[str, Any]] = []

    def log(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **dict(record),
        }
        self.records.append(entry)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _call_with_supported_kwargs(fn: Any, kwargs: Mapping[str, Any]) -> Any:
    """Invoke a track entrypoint passing only the keyword arguments it accepts."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_varkw:
        return fn(**dict(kwargs))
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(**filtered)


def _normalize_teachers_arg(raw: Any) -> Optional[str]:
    """Normalize teacher list or comma-separated string into a clean CSV string."""
    if raw is None:
        return None
    if isinstance(raw, str):
        toks = [t.strip() for t in raw.split(",") if t.strip()]
        return ",".join(toks) if toks else None
    if isinstance(raw, Sequence):
        toks = [str(t).strip() for t in raw if str(t).strip()]
        return ",".join(toks) if toks else None
    return None


def _supported_cli_options(trainer_mod: Any, track_key: str) -> set[str]:
    """Discover supported CLI option flags on a track trainer module without invoking it."""
    build_parser = getattr(trainer_mod, "build_arg_parser", None)
    if callable(build_parser):
        try:
            parser = build_parser()
            opts: set[str] = set()
            for action in getattr(parser, "_actions", ()):
                for opt in getattr(action, "option_strings", ()):
                    opts.add(str(opt))
            if opts:
                return opts
        except Exception:
            pass
    # Fallback option registry when a track module builds its parser inside parse_args()
    defaults: Dict[str, set[str]] = {
        "a": {
            "--out-dir",
            "--seed",
            "--smoke-test",
            "--iters",
            "--batch-size",
            "--data-root",
            "--patient-manifest",
            "--cohort-manifest",
            "--manifest",
            "--overlap-manifest",
            "--resume",
            "--lr",
            "--save-every",
            "--val-every",
            "--patch-size",
        },
        "b": {
            "--out-dir",
            "--seed",
            "--smoke-test",
            "--iters",
            "--batch-size",
            "--data-root",
            "--manifest",
            "--overlap-manifest",
            "--resume",
            "--save-every",
            "--patch-size",
        },
        "c": {
            "--out-dir",
            "--seed",
            "--smoke-test",
            "--iters",
            "--batch-size",
            "--data-root",
            "--patient-manifest",
            "--overlap-manifest",
            "--resume",
            "--lr",
            "--save-every",
            "--val-every",
            "--conformal-alpha",
            "--teachers",
            "--variant",
            "--crop-size",
        },
    }
    return set(defaults.get(track_key, set()))


def dispatch_track(
    track: str,
    *,
    config: Dict[str, Any],
    out_dir: Path,
    smoke_test: bool = False,
    epochs: Optional[int] = None,
    steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    val_every: Optional[int] = None,
    save_every: Optional[int] = None,
    conformal_alpha: Optional[float] = None,
    teachers: Optional[Union[str, Sequence[str]]] = None,
    variant: Optional[str] = None,
    crop_size: Optional[int] = None,
    data_root: Optional[str] = None,
    patient_manifest: Optional[str] = None,
    overlap_manifest: Optional[str] = None,
    resume: Optional[str] = None,
    seed: int = 2026,
    device: str = "auto",
) -> Dict[str, Any]:
    """Dispatch execution to the requested track trainer package (a, b, or c)."""
    t_key = str(track).strip().lower()
    if t_key not in TRACK_REGISTRY:
        raise ValueError(f"Unknown track {track!r}; expected one of {sorted(TRACK_REGISTRY)}")

    meta = TRACK_REGISTRY[t_key]
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlMetricLogger(out_dir)

    t0 = time.perf_counter()
    pkg_name = meta["package"]
    trainer_mod = importlib.import_module(f"{pkg_name}.trainer")

    resolved_device = resolve_device(device)
    train_cfg = dict(config.get("training", {})) if isinstance(config.get("training"), Mapping) else {}
    model_cfg = dict(config.get("model", {})) if isinstance(config.get("model"), Mapping) else {}
    eval_cfg = dict(config.get("evaluation", {})) if isinstance(config.get("evaluation"), Mapping) else {}
    data_cfg = dict(config.get("data", {})) if isinstance(config.get("data"), Mapping) else {}

    eff_steps = (
        int(steps)
        if steps is not None
        else (2 if smoke_test else int(train_cfg.get("max_steps", 2000)))
    )
    eff_epochs = (
        int(epochs)
        if epochs is not None
        else (1 if smoke_test else int(train_cfg.get("epochs", 1)))
    )
    eff_batch = (
        int(batch_size)
        if batch_size is not None
        else (2 if smoke_test else int(train_cfg.get("batch_size", 8)))
    )
    eff_lr: Optional[float] = (
        float(lr)
        if lr is not None
        else (float(train_cfg["lr"]) if train_cfg.get("lr") is not None else None)
    )
    eff_val_every: Optional[int] = (
        int(val_every)
        if val_every is not None
        else (int(train_cfg["val_every"]) if train_cfg.get("val_every") is not None else None)
    )
    eff_save_every: Optional[int] = (
        int(save_every)
        if save_every is not None
        else (int(train_cfg["save_every"]) if train_cfg.get("save_every") is not None else None)
    )
    eff_conformal_alpha: Optional[float] = (
        float(conformal_alpha)
        if conformal_alpha is not None
        else (
            float(eval_cfg["conformal_alpha"])
            if eval_cfg.get("conformal_alpha") is not None
            else None
        )
    )
    raw_teachers = (
        teachers
        if teachers is not None
        else (model_cfg.get("frozen_pfm_teachers") or model_cfg.get("teachers"))
    )
    eff_teachers: Optional[str] = _normalize_teachers_arg(raw_teachers)
    eff_variant: Optional[str] = (
        str(variant).strip()
        if variant is not None and str(variant).strip()
        else (
            str(model_cfg["variant"]).strip()
            if (not smoke_test and model_cfg.get("variant") is not None and str(model_cfg["variant"]).strip())
            else None
        )
    )
    eff_crop_size: Optional[int] = (
        int(crop_size)
        if crop_size is not None
        else (
            int(data_cfg["crop_size"])
            if (not smoke_test and data_cfg.get("crop_size") is not None)
            else None
        )
    )
    eff_patient_manifest: Optional[str] = (
        str(patient_manifest)
        if patient_manifest
        else (
            str(data_cfg["patient_manifest"])
            if data_cfg.get("patient_manifest")
            else None
        )
    )

    call_kwargs: Dict[str, Any] = {
        "config": config,
        "out_dir": str(out_dir),
        "smoke_test": bool(smoke_test),
        "epochs": eff_epochs,
        "steps": eff_steps,
        "iters": eff_steps,
        "max_steps": eff_steps,
        "batch_size": eff_batch,
        "lr": eff_lr,
        "val_every": eff_val_every,
        "save_every": eff_save_every,
        "conformal_alpha": eff_conformal_alpha,
        "teachers": eff_teachers,
        "variant": eff_variant,
        "crop_size": eff_crop_size,
        "data_root": data_root,
        "patient_manifest": eff_patient_manifest,
        "overlap_manifest": overlap_manifest,
        "resume": resume,
        "seed": int(seed),
        "device": str(resolved_device),
    }

    # Resolve standard entrypoint hook exported by track trainer modules
    result: Any
    for fn_name in (
        "run_smoke_test" if smoke_test else "run_training",
        "run_training",
        "train_track",
        "run_trainer",
    ):
        fn = getattr(trainer_mod, fn_name, None)
        if callable(fn):
            result = _call_with_supported_kwargs(fn, call_kwargs)
            break
    else:
        # Fallback: build CLI argv for trainer_mod CLI entrypoints (main / run_track_*_cli)
        cli_fn = None
        for cli_name in ("main", f"run_track_{t_key}_cli", "run_cli"):
            cand = getattr(trainer_mod, cli_name, None)
            if callable(cand):
                cli_fn = cand
                break
        if cli_fn is None:
            raise RuntimeError(
                f"Track module {pkg_name}.trainer exposes no runnable entrypoint"
            )
        supported_opts = _supported_cli_options(trainer_mod, t_key)
        cli_argv = ["--out-dir", str(out_dir), "--seed", str(seed)]
        if smoke_test:
            cli_argv.append("--smoke-test")
            if steps is not None and "--iters" in supported_opts:
                cli_argv.extend(["--iters", str(eff_steps)])
            if batch_size is not None and "--batch-size" in supported_opts:
                cli_argv.extend(["--batch-size", str(eff_batch)])
        else:
            if "--iters" in supported_opts:
                cli_argv.extend(["--iters", str(eff_steps)])
            if "--batch-size" in supported_opts:
                cli_argv.extend(["--batch-size", str(eff_batch)])
        if data_root and "--data-root" in supported_opts:
            cli_argv.extend(["--data-root", str(data_root)])
        if eff_patient_manifest:
            if "--patient-manifest" in supported_opts:
                cli_argv.extend(["--patient-manifest", str(eff_patient_manifest)])
            elif "--manifest" in supported_opts:
                cli_argv.extend(["--manifest", str(eff_patient_manifest)])
            elif "--cohort-manifest" in supported_opts:
                cli_argv.extend(["--cohort-manifest", str(eff_patient_manifest)])
        if overlap_manifest and "--overlap-manifest" in supported_opts:
            cli_argv.extend(["--overlap-manifest", str(overlap_manifest)])
        if resume and "--resume" in supported_opts:
            cli_argv.extend(["--resume", str(resume)])
        if eff_lr is not None and "--lr" in supported_opts:
            cli_argv.extend(["--lr", str(eff_lr)])
        if eff_val_every is not None and "--val-every" in supported_opts:
            cli_argv.extend(["--val-every", str(eff_val_every)])
        if eff_save_every is not None and "--save-every" in supported_opts:
            cli_argv.extend(["--save-every", str(eff_save_every)])
        if eff_conformal_alpha is not None and "--conformal-alpha" in supported_opts:
            cli_argv.extend(["--conformal-alpha", str(eff_conformal_alpha)])
        if eff_teachers is not None and "--teachers" in supported_opts:
            cli_argv.extend(["--teachers", str(eff_teachers)])
        if eff_variant is not None and "--variant" in supported_opts:
            cli_argv.extend(["--variant", str(eff_variant)])
        if eff_crop_size is not None:
            if "--crop-size" in supported_opts:
                cli_argv.extend(["--crop-size", str(eff_crop_size)])
            elif "--patch-size" in supported_opts:
                cli_argv.extend(["--patch-size", str(eff_crop_size)])
        result = cli_fn(cli_argv)

    elapsed = round(time.perf_counter() - t0, 4)
    summary: Dict[str, Any] = {
        "track": t_key,
        "track_name": meta["name"],
        "package": pkg_name,
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "device": str(resolved_device),
        "steps": eff_steps,
        "epochs": eff_epochs,
        "batch_size": eff_batch,
        "lr": eff_lr,
        "val_every": eff_val_every,
        "save_every": eff_save_every,
        "conformal_alpha": eff_conformal_alpha,
        "teachers": eff_teachers,
        "variant": eff_variant,
        "crop_size": eff_crop_size,
        "patient_manifest": eff_patient_manifest,
        "elapsed_sec": elapsed,
        "result": result if isinstance(result, Mapping) else {"status": str(result)},
    }
    logger.log({"event": "tournament_run_complete", **summary})
    summary_path = out_dir / "tournament_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m trust_histology.train_tournament",
        description="Unified 3-Track Graduation Thesis GPU Training & Smoke-Test Dispatcher",
    )
    parser.add_argument(
        "--track",
        choices=("a", "b", "c"),
        required=True,
        help="Experimental track to launch: a (Stochastic Bridge), b (Sim2Real Panoptic), c (Foundation Conformal)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (defaults to configs/track_<id>_*.yaml)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast deterministic CPU/GPU smoke test (2 synthetic steps)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--steps", type=int, default=None, help="Override optimization steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--val-every", type=int, default=None, help="Override periodic validation interval")
    parser.add_argument("--save-every", type=int, default=None, help="Override checkpoint save interval")
    parser.add_argument("--conformal-alpha", type=float, default=None, help="Override conformal risk target alpha")
    parser.add_argument(
        "--teachers",
        type=str,
        default=None,
        help="Comma-separated frozen PFM teachers (e.g. kaiko_vitb8,ctranspath)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Model capacity variant (e.g. tiny, small, base for Track C)",
    )
    parser.add_argument("--crop-size", type=int, default=None, help="Override native crop/patch size")
    parser.add_argument("--data-root", type=str, default=None, help="Path to unpacked cohort root")
    parser.add_argument(
        "--patient-manifest",
        "--manifest",
        "--cohort-manifest",
        dest="patient_manifest",
        type=str,
        default=None,
        help="Path to patient-disjoint cohort split manifest JSON",
    )
    parser.add_argument(
        "--overlap-manifest",
        type=str,
        default=None,
        help="Path to intra-slide 3x3 overlap graph JSON manifest",
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for logs & checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume from")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed (default: 2026)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Target compute device",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_path = (
        Path(args.config)
        if args.config is not None
        else (REPO_ROOT / TRACK_REGISTRY[args.track]["default_config"])
    )
    config = load_yaml_config(cfg_path) if cfg_path.is_file() else {}
    summary = dispatch_track(
        args.track,
        config=config,
        out_dir=Path(args.out_dir),
        smoke_test=bool(args.smoke_test),
        epochs=args.epochs,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        val_every=args.val_every,
        save_every=args.save_every,
        conformal_alpha=args.conformal_alpha,
        teachers=args.teachers,
        variant=args.variant,
        crop_size=args.crop_size,
        data_root=args.data_root,
        patient_manifest=args.patient_manifest,
        overlap_manifest=args.overlap_manifest,
        resume=args.resume,
        seed=int(args.seed),
        device=str(args.device),
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

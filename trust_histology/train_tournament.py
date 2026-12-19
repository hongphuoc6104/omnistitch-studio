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


def dispatch_track(
    track: str,
    *,
    config: Dict[str, Any],
    out_dir: Path,
    smoke_test: bool = False,
    epochs: Optional[int] = None,
    steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    data_root: Optional[str] = None,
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
    train_cfg = dict(config.get("training", {}))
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

    call_kwargs: Dict[str, Any] = {
        "config": config,
        "out_dir": str(out_dir),
        "smoke_test": bool(smoke_test),
        "epochs": eff_epochs,
        "steps": eff_steps,
        "iters": eff_steps,
        "max_steps": eff_steps,
        "batch_size": eff_batch,
        "data_root": data_root,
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
        cli_argv = ["--out-dir", str(out_dir), "--seed", str(seed)]
        if smoke_test:
            cli_argv.append("--smoke-test")
        else:
            cli_argv.extend(["--iters", str(eff_steps), "--batch-size", str(eff_batch)])
        if data_root:
            cli_argv.extend(["--data-root", str(data_root)])
        if overlap_manifest:
            cli_argv.extend(["--overlap-manifest", str(overlap_manifest)])
        if resume:
            cli_argv.extend(["--resume", str(resume)])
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
    parser.add_argument("--data-root", type=str, default=None, help="Path to unpacked cohort root")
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
        data_root=args.data_root,
        overlap_manifest=args.overlap_manifest,
        resume=args.resume,
        seed=int(args.seed),
        device=str(args.device),
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Algorithm 1: Resolution-Adaptive Stage-Selective Weight & BatchNorm Blending (Eq. 5-6).

Combines a structure-preserving generator ``G_struct`` and an adversarial detail-sharpening
generator ``G_adv`` into a single 11,383,427-parameter ``ResnetGenerator`` at zero extra
inference cost:

- Eq. (5) — Stagewise parameter mixing across all 13 stages ``b in STAGE_13_ORDER``:
      ``theta_b(alpha_b) = (1 - alpha_b) * theta_{struct,b} + alpha_b * theta_{adv,b}``
- Eq. (6) — Linear BatchNorm running-statistics interpolation (with positive variance floor):
      ``mu_b(alpha_b) = (1 - alpha_b) * mu_{struct,b} + alpha_b * mu_{adv,b}``
      ``sigma^2_b(alpha_b) = max(eps_var, (1 - alpha_b) * sigma^2_{struct,b} + alpha_b * sigma^2_{adv,b})``
- Fixed BlurPool ``.filt`` kernels are copied unchanged; integer ``num_batches_tracked``
  counters take ``max(n_struct, n_adv)`` in int64.
- Optional exact sample-count-weighted SWA-BN recalibration on training unstained tiles.

Canonical presets matching Section 3.3 and Section 4:
- ``10x_raw_best``: Uniform ``alpha = 0.25`` across all 13 stages (#1 raw sweep, KID 0.00911).
- ``10x_deployed``: Uniform ``alpha = 0.18`` across all 13 stages (paired edge-calibrated).
- ``4x_raw_tail``: Frozen-backbone tail ``enc..res_6 = 0.0, res_7..head = 1.0`` (75.93% frozen).
- ``4x_deployed``: Sparse synthesis-tail ``res_7 = 0.75, up2 = 0.95, head = 1.50``, ``0.0``
  elsewhere (88.90% frozen / 11.10% mixed, explicitly skipping ``res_8`` and ``up1`` where
  4x divergence spikes to 9.03% / 5.18°).

CLI usage:
    python3 -m unpaired_virtual_he.blending.weight_blending \\
        --struct /path/to/g_struct_parent.pth \\
        --adv /path/to/g_adv_child.pth \\
        --preset 4x_deployed \\
        --out /path/to/blended_4x.safe.pth
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from ..models.resnet_generator import STAGE_13_ORDER, ResnetGenerator, classify_stage_13

DEFAULT_MAX_CKPT_BYTES = 512 * 1024 * 1024  # 512 MiB safety cap

BLEND_PRESETS: Dict[str, Dict[str, float]] = {
    "10x_raw_best": {stage: 0.25 for stage in STAGE_13_ORDER},
    "10x_deployed": {stage: 0.18 for stage in STAGE_13_ORDER},
    "4x_raw_tail": {
        **{stage: 0.0 for stage in ("enc", "res_0", "res_1", "res_2", "res_3", "res_4", "res_5", "res_6")},
        **{stage: 1.0 for stage in ("res_7", "res_8", "up1", "up2", "head")},
    },
    "4x_deployed": {
        **{stage: 0.0 for stage in STAGE_13_ORDER},
        "res_7": 0.75,
        "up2": 0.95,
        "head": 1.50,
    },
}


def _read_regular_file_bytes(path: Path, max_bytes: int = DEFAULT_MAX_CKPT_BYTES) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise OverflowError(f"Checkpoint exceeds {max_bytes} bytes safety cap: {path.name}")
        chunks: List[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 4 * 1024 * 1024)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise OverflowError(f"Checkpoint exceeds {max_bytes} bytes while reading: {path.name}")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_safe_state_dict(
    ckpt: Union[str, Path, Mapping[str, Any]],
    *,
    allow_legacy_pickle: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load a generator state_dict using Zero-RCE ``weights_only=True`` by default."""
    raw: Any
    if isinstance(ckpt, (str, Path)):
        cp = Path(ckpt)
        if cp.is_symlink():
            raise PermissionError(f"Symlink checkpoint rejected: {cp}")
        raw_bytes = _read_regular_file_bytes(cp)
        try:
            raw = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
        except Exception:
            if not allow_legacy_pickle:
                raise ValueError(
                    f"Checkpoint {cp.name} is not a pure tensor state_dict (weights_only=True failed). "
                    "Pass allow_legacy_pickle=True ONLY for trusted local checkpoints."
                )
            raw = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    else:
        raw = ckpt

    if isinstance(raw, Mapping):
        for nested_key in ("G_ema", "G", "state_dict", "model"):
            if nested_key in raw and isinstance(raw[nested_key], Mapping):
                return {
                    str(k).replace("module.", ""): v.detach().cpu().clone()
                    for k, v in raw[nested_key].items()
                    if isinstance(v, torch.Tensor)
                }
        return {
            str(k).replace("module.", ""): v.detach().cpu().clone()
            for k, v in raw.items()
            if isinstance(v, torch.Tensor)
        }
    raise ValueError(f"Unsupported checkpoint payload type: {type(raw).__name__}")


def save_safe_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    out_path: Union[str, Path],
) -> str:
    """Save a pure tensor-only checkpoint readable with ``weights_only=True`` and return SHA-256."""
    clean = {str(k): v.detach().cpu().contiguous() for k, v in state_dict.items()}
    buf = io.BytesIO()
    torch.save(clean, buf)
    payload = buf.getvalue()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp_p.write_bytes(payload)
    os.replace(str(tmp_p), str(out_p))
    return hashlib.sha256(payload).hexdigest()


def _resolve_alpha_schedule(
    alpha: Union[float, str, Mapping[str, float]],
) -> Dict[str, float]:
    if isinstance(alpha, str):
        key = alpha.strip()
        if key not in BLEND_PRESETS:
            raise ValueError(f"Unknown blend preset {key!r}; valid presets: {sorted(BLEND_PRESETS)}")
        return dict(BLEND_PRESETS[key])
    if isinstance(alpha, Mapping):
        default_a = float(alpha.get("default", 0.0))
        return {stage: float(alpha.get(stage, default_a)) for stage in STAGE_13_ORDER}
    val = float(alpha)
    return {stage: val for stage in STAGE_13_ORDER}


def blend_stage_selective(
    sd_struct: Mapping[str, torch.Tensor],
    sd_adv: Mapping[str, torch.Tensor],
    alpha: Union[float, str, Mapping[str, float]],
    *,
    var_floor: float = 1e-5,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Execute Algorithm 1 (Eq. 5-6) stage-selective weight & BatchNorm statistics blending."""
    keys_a = set(sd_struct.keys())
    keys_b = set(sd_adv.keys())
    if keys_a != keys_b:
        raise ValueError(
            f"State-dict key mismatch: missing={sorted(keys_a - keys_b)[:5]}, "
            f"extra={sorted(keys_b - keys_a)[:5]}"
        )

    schedule = _resolve_alpha_schedule(alpha)
    blended: Dict[str, torch.Tensor] = {}
    frozen_params = 0
    mixed_params = 0

    for k in sd_struct.keys():
        ta = sd_struct[k]
        tb = sd_adv[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch on {k!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}")

        if k.endswith("num_batches_tracked") or not ta.is_floating_point():
            blended[k] = torch.maximum(
                ta.detach().cpu().to(dtype=torch.long),
                tb.detach().cpu().to(dtype=torch.long),
            ).clone()
            continue

        if k.endswith(".filt"):
            blended[k] = ta.detach().cpu().clone()
            continue

        ta_f = ta.detach().cpu().float()
        tb_f = tb.detach().cpu().float()
        if not bool(torch.isfinite(ta_f).all().item()) or not bool(torch.isfinite(tb_f).all().item()):
            raise ValueError(f"Non-finite tensor rejected during weight blending at {k!r}")

        stage = classify_stage_13(k)
        ab = float(schedule[stage])
        val = (1.0 - ab) * ta_f + ab * tb_f

        if not bool(torch.isfinite(val).all().item()):
            raise ValueError(f"Non-finite blended tensor at {k!r}")

        if k.endswith("running_var"):
            floor = max(float(var_floor), 1e-4 if ta.dtype == torch.float16 else float(var_floor))
            val = val.clamp(min=floor)
        elif not k.endswith("running_mean"):
            numel = int(ta.numel())
            if abs(ab) <= 1e-12:
                frozen_params += numel
            else:
                mixed_params += numel

        blended[k] = val.to(dtype=ta.dtype)

    total_params = frozen_params + mixed_params
    summary: Dict[str, Any] = {
        "schedule": schedule,
        "total_params": total_params,
        "frozen_params": frozen_params,
        "mixed_params": mixed_params,
        "frozen_pct": round(100.0 * frozen_params / max(1, total_params), 2),
        "mixed_pct": round(100.0 * mixed_params / max(1, total_params), 2),
    }
    return blended, summary


def build_generator_from_state_dict(
    sd: Mapping[str, torch.Tensor],
    *,
    device: Optional[torch.device] = None,
) -> ResnetGenerator:
    """Instantiate a matching ``ResnetGenerator`` and load ``sd`` with ``strict=True``."""
    ngf = int(sd["model.1.weight"].shape[0])
    antialias = any(k.endswith(".filt") for k in sd.keys())
    res_indices = sorted(
        {
            int(k.split(".")[1])
            for k in sd.keys()
            if k.startswith("model.") and ".body." in k and k.split(".")[1].isdigit()
        }
    )
    n_blocks = len(res_indices) if res_indices else 9
    gen = ResnetGenerator(ngf=ngf, n_blocks=n_blocks, antialias=antialias)
    gen.load_state_dict(sd, strict=True)
    if device is not None:
        gen = gen.to(device)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


@torch.no_grad()
def recalibrate_batchnorm_stats(
    model: nn.Module,
    tiles_u8: Sequence[np.ndarray],
    *,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Exact sample-count-weighted SWA-BN recalibration on training unstained tiles."""
    if len(tiles_u8) == 0:
        raise ValueError("tiles_u8 must be non-empty for BatchNorm recalibration")
    first_p = next(model.parameters(), None)
    dev = device if device is not None else (first_p.device if first_p is not None else torch.device("cpu"))
    if first_p is not None and first_p.device != dev:
        model.to(dev)
    param_dtype = first_p.dtype if (first_p is not None and first_p.is_floating_point()) else torch.float32

    bn_layers: List[nn.BatchNorm2d] = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bn_layers:
        return {"num_bn_layers": 0, "num_samples": 0}

    old_means = [m.running_mean.detach().clone() if m.running_mean is not None else None for m in bn_layers]
    old_vars = [m.running_var.detach().clone() if m.running_var is not None else None for m in bn_layers]
    old_nbt = [
        m.num_batches_tracked.detach().clone() if m.num_batches_tracked is not None else None
        for m in bn_layers
    ]
    old_momenta = [m.momentum for m in bn_layers]
    was_training = model.training

    try:
        for m in bn_layers:
            m.reset_running_stats()
        model.train()
        bs = max(1, int(batch_size))
        n_seen = 0
        for i in range(0, len(tiles_u8), bs):
            chunk = tiles_u8[i : i + bs]
            step_mom = float(len(chunk)) / float(n_seen + len(chunk))
            for m in bn_layers:
                m.momentum = step_mom
            arr = np.stack([np.asarray(t, dtype=np.float32) / 127.5 - 1.0 for t in chunk], axis=0)
            x = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).to(
                device=dev, dtype=param_dtype
            )
            _ = model(x)
            n_seen += len(chunk)
    except BaseException:
        for m, om, ov, on in zip(bn_layers, old_means, old_vars, old_nbt):
            if m.running_mean is not None and om is not None:
                m.running_mean.copy_(om)
            if m.running_var is not None and ov is not None:
                m.running_var.copy_(ov)
            if m.num_batches_tracked is not None and on is not None:
                m.num_batches_tracked.copy_(on)
        raise
    finally:
        for m, mom in zip(bn_layers, old_momenta):
            m.momentum = mom
        model.train(was_training)
        model.eval()

    return {"num_bn_layers": len(bn_layers), "num_samples": len(tiles_u8)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Algorithm 1: Stage-selective weight & BN blending.")
    ap.add_argument("--struct", required=True, help="Path to G_struct parent checkpoint")
    ap.add_argument("--adv", required=True, help="Path to G_adv child checkpoint")
    ap.add_argument(
        "--preset",
        default="10x_deployed",
        choices=sorted(BLEND_PRESETS.keys()),
        help="Named paper preset schedule",
    )
    ap.add_argument("--alpha", type=float, default=None, help="Optional uniform alpha overriding --preset")
    ap.add_argument("--allow-legacy-pickle", action="store_true", help="Allow legacy dict checkpoints")
    ap.add_argument("--out", required=True, help="Destination path for Zero-RCE .safe.pth output")
    args = ap.parse_args(argv)

    sd_a = load_safe_state_dict(args.struct, allow_legacy_pickle=args.allow_legacy_pickle)
    sd_b = load_safe_state_dict(args.adv, allow_legacy_pickle=args.allow_legacy_pickle)
    sched: Union[float, str] = float(args.alpha) if args.alpha is not None else str(args.preset)
    blended, summary = blend_stage_selective(sd_a, sd_b, sched)
    sha = save_safe_state_dict(blended, args.out)
    summary["output_path"] = str(Path(args.out).resolve())
    summary["sha256"] = sha
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

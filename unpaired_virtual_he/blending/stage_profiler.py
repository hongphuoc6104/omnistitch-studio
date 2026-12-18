"""13-stage weight divergence profiler for dual unpaired generators (Table 2 & Fig. 2b).

Measures per-stage parameter count, percentage share of the 11,383,427-parameter
ResNet-9 generator, cosine similarity, relative L2 drift percentage, and geodesic
angle (degrees) between ``G_struct`` and ``G_adv`` checkpoints — strictly excluding
BatchNorm running statistics, ``num_batches_tracked`` counters, and fixed BlurPool
``.filt`` buffers.

CLI usage:
    python3 -m unpaired_virtual_he.blending.stage_profiler \\
        --struct /path/to/g_struct_parent.pth \\
        --adv /path/to/g_adv_child.pth \\
        [--json-out divergence_report.json]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from ..models.resnet_generator import STAGE_13_ORDER, classify_stage_13
from .weight_blending import load_safe_state_dict


@dataclass(frozen=True)
class StageDivergenceRow:
    """Divergence measurements for a single ResNet-9 stage (Table 2)."""

    stage: str
    params: int
    net_pct: float
    cosine: float
    rel_drift_pct: float
    angle_deg: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_learnable_weight_key(key: str, tensor: torch.Tensor) -> bool:
    if not tensor.is_floating_point():
        return False
    if key.endswith("num_batches_tracked") or key.endswith(".filt"):
        return False
    if key.endswith("running_mean") or key.endswith("running_var"):
        return False
    return True


def _vector_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    af = a.detach().cpu().double().reshape(-1)
    bf = b.detach().cpu().double().reshape(-1)
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    denom = max(na * nb, 1e-12)
    cos = max(-1.0, min(1.0, float(torch.dot(af, bf).item() / denom)))
    rel_drift_pct = 100.0 * float((bf - af).norm().item() / max(na, 1e-12))
    angle_deg = math.degrees(math.acos(cos))
    return {
        "cosine": cos,
        "rel_drift_pct": rel_drift_pct,
        "angle_deg": angle_deg,
    }


def profile_13_stage_divergence(
    sd_struct: Mapping[str, torch.Tensor],
    sd_adv: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    """Compute exact 13-stage and global weight divergence between ``G_struct`` and ``G_adv``."""
    keys_a = set(sd_struct.keys())
    keys_b = set(sd_adv.keys())
    if keys_a != keys_b:
        raise ValueError(
            f"State-dict key mismatch: missing={sorted(keys_a - keys_b)[:5]}, "
            f"extra={sorted(keys_b - keys_a)[:5]}"
        )

    stage_a: Dict[str, List[torch.Tensor]] = {s: [] for s in STAGE_13_ORDER}
    stage_b: Dict[str, List[torch.Tensor]] = {s: [] for s in STAGE_13_ORDER}
    all_a: List[torch.Tensor] = []
    all_b: List[torch.Tensor] = []

    for k in sorted(sd_struct.keys()):
        ta = sd_struct[k]
        tb = sd_adv[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Tensor shape mismatch at {k!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if not _is_learnable_weight_key(k, ta):
            continue
        va = ta.detach().cpu().double().reshape(-1)
        vb = tb.detach().cpu().double().reshape(-1)
        st = classify_stage_13(k)
        stage_a[st].append(va)
        stage_b[st].append(vb)
        all_a.append(va)
        all_b.append(vb)

    if not all_a:
        raise ValueError("No learnable floating-point parameters found in state dicts")

    cat_a = torch.cat(all_a)
    cat_b = torch.cat(all_b)
    total_params = int(cat_a.numel())
    total_m = _vector_metrics(cat_a, cat_b)

    rows: List[StageDivergenceRow] = []
    for st in STAGE_13_ORDER:
        if not stage_a[st]:
            continue
        sa = torch.cat(stage_a[st])
        sb = torch.cat(stage_b[st])
        m = _vector_metrics(sa, sb)
        rows.append(
            StageDivergenceRow(
                stage=st,
                params=int(sa.numel()),
                net_pct=round(100.0 * float(sa.numel()) / float(total_params), 2),
                cosine=round(m["cosine"], 6),
                rel_drift_pct=round(m["rel_drift_pct"], 2),
                angle_deg=round(m["angle_deg"], 2),
            )
        )

    peak_stage = max(rows, key=lambda r: r.rel_drift_pct)
    return {
        "total_params": total_params,
        "total_cosine": round(total_m["cosine"], 6),
        "total_rel_drift_pct": round(total_m["rel_drift_pct"], 2),
        "total_angle_deg": round(total_m["angle_deg"], 2),
        "peak_drift_stage": peak_stage.stage,
        "peak_drift_pct": peak_stage.rel_drift_pct,
        "peak_angle_deg": peak_stage.angle_deg,
        "stages": [r.to_dict() for r in rows],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Profile 13-stage ResNet-9 weight divergence (Table 2).")
    ap.add_argument("--struct", required=True, help="Path to G_struct parent checkpoint")
    ap.add_argument("--adv", required=True, help="Path to G_adv child checkpoint")
    ap.add_argument("--allow-legacy-pickle", action="store_true", help="Allow legacy dict checkpoints")
    ap.add_argument("--json-out", default="", help="Optional output path for JSON report")
    args = ap.parse_args(argv)

    sd_a = load_safe_state_dict(args.struct, allow_legacy_pickle=args.allow_legacy_pickle)
    sd_b = load_safe_state_dict(args.adv, allow_legacy_pickle=args.allow_legacy_pickle)
    report = profile_13_stage_divergence(sd_a, sd_b)

    print(f"{'Stage':<8} {'Params':>10} {'%Net':>7} {'Cosine':>10} {'Drift%':>8} {'Angle':>8}")
    for r in report["stages"]:
        print(
            f"{r['stage']:<8} {r['params']:>10,d} {r['net_pct']:>6.2f}% "
            f"{r['cosine']:>10.6f} {r['rel_drift_pct']:>7.2f}% {r['angle_deg']:>7.2f}°"
        )
    print(
        f"{'TOTAL':<8} {report['total_params']:>10,d} {'100.00%':>7} "
        f"{report['total_cosine']:>10.6f} {report['total_rel_drift_pct']:>7.2f}% "
        f"{report['total_angle_deg']:>7.2f}°"
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

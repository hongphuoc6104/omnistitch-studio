"""A/B Tournament Harness for THÔ -> H&E Virtual Staining Candidates.

Implements an independent, apples-to-apples evaluation and promotion protocol for
competing THÔ -> H&E candidates:
- HE-CUT baseline (``he_cut``)
- CUT + aux 10X->4X bank (``cut_aux_10x_4x``, 4X only)
- UNSB (``unsb``)
- ASP-LF-CUT (``asp_lf_cut``)
- RegGAN-CUT (``reggan_cut``)
- Any extra suspect registered via ``RunRegistry.register_extra_suspect`` or JSON config.

Core invariants (see ``docs_nckh/research/he_cut/TOURNAMENT.md`` and ``PLAN.md``):
1. **Never use self-reported training metrics** (``log.jsonl`` / ``eval.jsonl`` / checkpoint
   ``best_kid``) in the leaderboard. Every candidate is loaded from its ``g_ema`` checkpoint
   and scored independently on the exact same frozen ``val`` patch bank.
2. **Val patients only, test sealed**: refuses any bank split named ``test`` or whose
   ``val_meta.json`` reports a non-``val`` split.
3. **Symmetric RAW pred vs RAW real**: zero white-balance or color normalization on either
   predictions or real H&E references, preserving the lab's real gray vignetted glass.
4. **Native 1:1 sharpness & glass photometry**: Laplacian variance (``AGENTS.md`` Invariant #2)
   and gray-glass luminance error are computed on native 1:1 crop pixels without downsampling.
5. **Staged promotion & non-overlapping 95% CI**: Stage-1 gate at 25k iters promotes top-2 per
   magnification to 100k; Stage-2 winner must beat CUT baseline with strictly non-overlapping
   95% bootstrap CI, pass safety gates, and pass explicit visual review.

CLI usage:
    # Export default Stage-1 GPU job list for colab-launcher
    python -m tools.vs_methods.he_cut.tournament jobs --out stage1_jobs.json

    # Score registered runs for one magnification & stage
    python -m tools.vs_methods.he_cut.tournament score \
        --registry stage1_registry.json --mag 4X --stage stage1 \
        --bank-dir /content/he_cut_bank/4X --out-dir /content/tournament/stage1_4x
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime as _dt
import importlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks
from tools.vs_methods.he_cut.infer import load_generator
from tools.vs_methods.he_cut.patch_bank import crop_laplacian_var
from tools.vs_methods.he_cut.train import InceptionFeat, PhikonV2Feat

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/CTU_P_Runs_202612/he_cut"
DEFAULT_BANK_ROOT = "/content/he_cut_bank"
DEFAULT_SEED = 2026
STAGE1_ITERS = 25_000
STAGE2_ITERS = 100_000
DEFAULT_MILESTONE_EVERY = 5_000

# Quantitative safety gates (from PHASE2_DESIGN.md / RECIPE_NOTES.md)
DEFAULT_LAP_VAR_RATIO_RANGE = (0.85, 1.25)
DEFAULT_MAX_GLASS_LUMA_ERR = 0.05

ModelCallable = Callable[[torch.Tensor], torch.Tensor]
LoaderFn = Callable[[Path, torch.device, Dict[str, Any]], ModelCallable]


# ----------------------------------------------------------------------------- Run Registry
@dataclass
class RunSpec:
    """Specification of one tournament run."""

    run_id: str
    candidate: str
    mag: str
    stage: str = "stage1"
    loader_type: str = "cut_resnet"
    entry: str = "tools.vs_methods.he_cut.train"
    iters: int = STAGE1_ITERS
    train_iters: int = STAGE2_ITERS
    milestone_every: int = DEFAULT_MILESTONE_EVERY
    seed: int = DEFAULT_SEED
    bank_dir: str = ""
    drive_dir: str = ""
    ckpt_name: str = ""
    flags: List[str] = field(default_factory=list)
    bank_flags: List[str] = field(default_factory=list)
    with_pairbank: bool = False
    loader_kwargs: Dict[str, Any] = field(default_factory=dict)
    is_baseline: bool = False
    priority: int = 50
    notes: str = ""

    def __post_init__(self) -> None:
        self.mag = str(self.mag).upper()
        if self.mag not in ("4X", "10X"):
            raise ValueError(f"Unsupported mag {self.mag!r}; expected '4X' or '10X'")
        if self.stage not in ("stage1", "stage2"):
            raise ValueError(f"Unsupported stage {self.stage!r}; expected 'stage1' or 'stage2'")
        if not self.drive_dir:
            self.drive_dir = f"{DEFAULT_DRIVE_ROOT}/{self.run_id}"
        if not self.bank_dir:
            self.bank_dir = f"{DEFAULT_BANK_ROOT}/{self.mag}"
        if not self.ckpt_name:
            self.ckpt_name = f"g_ema_{self.iters:06d}.pth"
        self.flags = [str(x) for x in self.flags]
        self.bank_flags = [str(x) for x in self.bank_flags]

    def resolve_checkpoint(self, local_run_root: Optional[Union[str, Path]] = None) -> Path:
        """Resolve checkpoint path (preferring explicit ckpt_name, then g_ema_best/last)."""
        search_dirs: List[Path] = []
        if local_run_root is not None:
            search_dirs.append(Path(local_run_root) / self.run_id)
        search_dirs.append(Path(self.drive_dir))

        names = [self.ckpt_name, "g_ema_best.pth", "g_ema_last.pth", "last.pth"]
        for d in search_dirs:
            for name in names:
                if not name:
                    continue
                p = d / name
                if p.is_file():
                    return p
        return Path(self.drive_dir) / self.ckpt_name

    def colab_launch_command(self) -> str:
        """Build the generic colab_launch.sh command for this run.

        Always launches with the full ``train_iters`` (100k) LR schedule and
        ``--milestone-every 5000`` so Stage-1 scores ``g_ema_025000.pth`` and
        promoted top-2/mag continue seamlessly to 100k without restarting.
        """
        extra_parts = list(self.flags) + [
            "--seed",
            str(self.seed),
            "--milestone-every",
            str(self.milestone_every),
        ]
        extra_str = " ".join(extra_parts)
        parts = [
            "bash omnistitch-studio/tools/vs_methods/he_cut/colab_launch.sh",
            f"--mag {self.mag}",
            f"--run-name {self.run_id}",
            f"--entry {self.entry}",
            f"--bank-dir {self.bank_dir}",
            f"--drive-dir {self.drive_dir}",
            f"--iters {self.train_iters}",
        ]
        if self.with_pairbank:
            parts.append("--with-pairbank")
        if self.bank_flags:
            parts.append(f'--extra-bank-args "{" ".join(self.bank_flags)}"')
        if extra_str:
            parts.append(f'--extra-train-args "{extra_str}"')
        return " ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunSpec":
        return cls(**data)


class RunRegistry:
    """Registry of tournament runs with serialization and Stage-1 job scheduling."""

    def __init__(self, runs: Optional[Sequence[RunSpec]] = None) -> None:
        self._runs: Dict[str, RunSpec] = {}
        if runs:
            for r in runs:
                self.add(r)

    def add(self, spec: RunSpec, overwrite: bool = False) -> None:
        if spec.run_id in self._runs and not overwrite:
            raise ValueError(f"Duplicate run_id in registry: {spec.run_id!r}")
        self._runs[spec.run_id] = spec

    def get(self, run_id: str) -> RunSpec:
        if run_id not in self._runs:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        return self._runs[run_id]

    def __len__(self) -> int:
        return len(self._runs)

    def all(self) -> List[RunSpec]:
        return sorted(self._runs.values(), key=lambda r: (r.priority, r.mag, r.run_id))

    def filter(
        self,
        mag: Optional[str] = None,
        stage: Optional[str] = None,
        candidate: Optional[str] = None,
    ) -> List[RunSpec]:
        mag_u = mag.upper() if mag else None
        out = []
        for r in self.all():
            if mag_u is not None and r.mag != mag_u:
                continue
            if stage is not None and r.stage != stage:
                continue
            if candidate is not None and r.candidate != candidate:
                continue
            out.append(r)
        return out

    def register_extra_suspect(
        self,
        candidate: str,
        mags: Sequence[str] = ("4X", "10X"),
        entry: str = "tools.vs_methods.he_cut.train",
        loader_type: str = "cut_resnet",
        flags: Optional[Sequence[str]] = None,
        loader_kwargs: Optional[Dict[str, Any]] = None,
        stage: str = "stage1",
        iters: int = STAGE1_ITERS,
        train_iters: int = STAGE2_ITERS,
        milestone_every: int = DEFAULT_MILESTONE_EVERY,
        seed: int = DEFAULT_SEED,
        drive_root: str = DEFAULT_DRIVE_ROOT,
        bank_root: str = DEFAULT_BANK_ROOT,
        priority: int = 60,
        notes: str = "",
    ) -> List[RunSpec]:
        """Register an extra literature suspect (e.g. from @lit-suspects) for Stage-1/2."""
        added: List[RunSpec] = []
        for m in mags:
            mu = m.upper()
            run_id = f"{candidate}_{mu.lower()}_v1"
            spec = RunSpec(
                run_id=run_id,
                candidate=candidate,
                mag=mu,
                stage=stage,
                loader_type=loader_type,
                entry=entry,
                iters=iters,
                train_iters=train_iters,
                milestone_every=milestone_every,
                seed=seed,
                bank_dir=f"{bank_root}/{mu}",
                drive_dir=f"{drive_root}/{run_id}",
                flags=list(flags or []),
                loader_kwargs=dict(loader_kwargs or {}),
                is_baseline=False,
                priority=priority,
                notes=notes,
            )
            self.add(spec, overwrite=True)
            added.append(spec)
        return added

    def to_stage2_specs(
        self,
        promoted_run_ids: Sequence[str],
        control_baseline_run_id: Optional[str] = None,
    ) -> List[RunSpec]:
        """Promote Stage-1 runs to Stage-2 (100k) on the exact same run_id & drive_dir."""
        ids: List[str] = list(promoted_run_ids)
        if control_baseline_run_id and control_baseline_run_id not in ids:
            ids.append(control_baseline_run_id)
        out: List[RunSpec] = []
        for rid in ids:
            base = self.get(rid)
            d = base.to_dict()
            d["stage"] = "stage2"
            d["iters"] = STAGE2_ITERS
            d["ckpt_name"] = f"g_ema_{STAGE2_ITERS:06d}.pth"
            out.append(RunSpec.from_dict(d))
        return out

    def export_stage1_jobs(self) -> List[Dict[str, Any]]:
        """Export ordered Stage-1 GPU jobs for @colab-launcher."""
        jobs: List[Dict[str, Any]] = []
        for idx, r in enumerate(self.filter(stage="stage1"), 1):
            jobs.append(
                {
                    "order": idx,
                    "run_id": r.run_id,
                    "candidate": r.candidate,
                    "mag": r.mag,
                    "entry": r.entry,
                    "stage1_eval_iters": r.iters,
                    "train_iters": r.train_iters,
                    "milestone_every": r.milestone_every,
                    "seed": r.seed,
                    "bank_dir": r.bank_dir,
                    "bank_flags": list(r.bank_flags),
                    "with_pairbank": bool(r.with_pairbank),
                    "drive_dir": r.drive_dir,
                    "flags": list(r.flags),
                    "is_baseline": r.is_baseline,
                    "priority": r.priority,
                    "notes": r.notes,
                    "colab_launch_cmd": r.colab_launch_command(),
                }
            )
        return jobs

    def to_dict(self) -> Dict[str, Any]:
        return {"runs": [r.to_dict() for r in self.all()]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunRegistry":
        return cls([RunSpec.from_dict(r) for r in data.get("runs", [])])

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RunRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def build_default_stage1_registry(
    drive_root: str = DEFAULT_DRIVE_ROOT,
    bank_root: str = DEFAULT_BANK_ROOT,
    seed: int = DEFAULT_SEED,
    iters: int = STAGE1_ITERS,
) -> RunRegistry:
    """Build the canonical Stage-1 (25k gate on 100k schedule) registry for 4X and 10X.

    Exact Wave 1–3 launch order (board #113, matching ``train.py`` #100/#109):
      - **Wave 1** (priority 10–13):
        1. ``he_cut_4x_v1`` (baseline, 4X)
        2. ``he_cut_10x_v1`` (baseline, 10X)
        3. ``asp_lf_cut_4x_v1`` (``--phase2 asp_lf``, 4X)
        4. ``asp_lf_cut_10x_v1`` (``--phase2 asp_lf``, 10X)
      - **Wave 2** (priority 20–24):
        5. ``proj_kaiko_cut_4x_v1`` (``--d-type both --proj-backbone kaiko_vitb8 --proj-shift-jitter 7 --freeze-spec proj_kaiko_4x``, 4X)
        6. ``asp_kaiko_cut_4x_v1`` (``--with-pairbank --phase2 asp_lf --d-type both --proj-backbone kaiko_vitb8 --proj-shift-jitter 7 --freeze-spec proj_kaiko_4x``, 4X)
        7. ``proj_ctranspath_asp_10x_v1`` (``--with-pairbank --phase2 asp_lf --d-type both --proj-backbone ctranspath --freeze-spec proj_ctranspath_10x``, 10X)
        8. ``unsb_4x_v1`` (``train_unsb --nfe 5``, 4X)
        9. ``unsb_10x_v1`` (``train_unsb --nfe 5``, 10X)
      - **Wave 3** (priority 30–32):
        10. ``cut_10x_ft_4x_v1`` (``--init-ckpt .../he_cut_10x_v1/g_ema_025000.pth --init-key-map he_cut --freeze-spec cut_10x_ft_4x --lambda-lecam 0.2``, 4X)
        11. ``reggan_cut_4x_v1`` (``--with-pairbank --phase2 reggan``, 4X)
        12. ``reggan_cut_10x_v1`` (``--with-pairbank --phase2 reggan``, 10X)
    """
    reg = RunRegistry()

    # ------------------------------------------------------------------ Wave 1
    for prio, mag in ((10, "4X"), (11, "10X")):
        rid = f"he_cut_{mag.lower()}_v1"
        reg.add(
            RunSpec(
                run_id=rid,
                candidate="he_cut",
                mag=mag,
                stage="stage1",
                loader_type="cut_resnet",
                entry="tools.vs_methods.he_cut.train",
                iters=iters,
                train_iters=STAGE2_ITERS,
                milestone_every=DEFAULT_MILESTONE_EVERY,
                seed=seed,
                bank_dir=f"{bank_root}/{mag}",
                drive_dir=f"{drive_root}/{rid}",
                flags=[],
                is_baseline=True,
                priority=prio,
                notes="Wave 1: Phase-1 HE-CUT baseline (100k schedule, scored at g_ema_025000.pth for Stage-1).",
            )
        )

    for prio, mag in ((12, "4X"), (13, "10X")):
        rid = f"asp_lf_cut_{mag.lower()}_v1"
        reg.add(
            RunSpec(
                run_id=rid,
                candidate="asp_lf_cut",
                mag=mag,
                stage="stage1",
                loader_type="cut_resnet",
                entry="tools.vs_methods.he_cut.train",
                iters=iters,
                train_iters=STAGE2_ITERS,
                milestone_every=DEFAULT_MILESTONE_EVERY,
                seed=seed,
                bank_dir=f"{bank_root}/{mag}",
                drive_dir=f"{drive_root}/{rid}",
                flags=["--phase2", "asp_lf"],
                with_pairbank=True,
                is_baseline=False,
                priority=prio,
                notes="Wave 1: Phase-2 Rank #1 coarse neighborhood ASP + macro low-frequency opponent chroma.",
            )
        )

    reg.add(
        RunSpec(
            run_id="morph_native_kaiko_4x_v4",
            candidate="morph_native_4x_v4",
            mag="4X",
            stage="stage2",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=5000,
            train_iters=5500,
            milestone_every=5000,
            seed=seed,
            bank_dir=f"{bank_root}/4X_he_native",
            bank_flags=["--he-native-only"],
            drive_dir=f"{drive_root}/morph_native_kaiko_4x_v4",
            flags=[
                "--lr",
                "5e-5",
                "--init-ckpt",
                f"{drive_root}/morph_clean_kaiko_4x_v3/g_ema_best.pth",
                "--init-state-key",
                "G_ema",
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.13",
                "--lambda-idt",
                "0.08",
                "--lambda-glass",
                "0.75",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            is_baseline=False,
            priority=17,
            notes="Wave 4 (Nyquist-clean 4X H&E): --he-native-only 3840x2160 H&E target bank, lr=5e-5 polish warm-started from morph_clean_kaiko_4x_v3_best (#450/#451).",
        )
    )

    # ------------------------------------------------------------------ Wave 2 (morph v2 + Projected-D + UNSB)
    reg.add(
        RunSpec(
            run_id="morph_kaiko_4x_v2",
            candidate="morph_kaiko_v2",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=2500,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/morph_kaiko_4x_v2",
            flags=[
                "--init-ckpt",
                f"{drive_root}/proj_kaiko_cut_4x_v1/g_ema_025000.pth",
                "--init-state-key",
                "G_ema",
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.18",
                "--lambda-idt",
                "0.10",
                "--lambda-glass",
                "0.5",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            is_baseline=False,
            priority=18,
            notes="Wave 2 (Morph v2): Deep-pool2 NCE + dual-scale Kaiko-D + glass_reg warm-started from proj_kaiko@25k.",
        )
    )

    reg.add(
        RunSpec(
            run_id="morph_asp_kaiko_4x_v2",
            candidate="morph_asp_kaiko_v2",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=2500,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/morph_asp_kaiko_4x_v2",
            flags=[
                "--phase2",
                "asp_lf",
                "--pair-batch",
                "2",
                "--asp-radius",
                "3",
                "--lambda-lf",
                "0.25",
                "--init-ckpt",
                f"{drive_root}/asp_kaiko_cut_4x_v1/g_ema_last.pth",
                "--init-state-key",
                "G_ema",
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.15",
                "--lambda-idt",
                "0.10",
                "--lambda-glass",
                "0.5",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            with_pairbank=True,
            is_baseline=False,
            priority=19,
            notes="Wave 2 (Morph v2): ASP-LF + deep-pool2 NCE + dual-scale Kaiko-D + glass_reg warm-started from asp_kaiko.",
        )
    )

    reg.add(
        RunSpec(
            run_id="morph_reg_kaiko_4x_v2",
            candidate="morph_reg_kaiko_v2",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=2500,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/morph_reg_kaiko_4x_v2",
            flags=[
                "--phase2",
                "reggan",
                "--dists-backbone",
                "vgg16",
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.12",
                "--lambda-idt",
                "0.08",
                "--lambda-glass",
                "0.5",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--init-ckpt",
                f"{drive_root}/proj_kaiko_cut_4x_v1/g_ema_025000.pth",
                "--init-state-key",
                "G_ema",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            with_pairbank=True,
            is_baseline=False,
            priority=19,
            notes="Wave 2 (High-VRAM Slot D): Coarse-Reg-CUT (vgg16 DISTS) + deep_pool2 + dual-scale Kaiko-D warm-started from proj_kaiko@25k.",
        )
    )

    reg.add(
        RunSpec(
            run_id="morph_free_kaiko_4x_v2",
            candidate="morph_free_kaiko_v2",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=2500,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/morph_free_kaiko_4x_v2",
            flags=[
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.10",
                "--lambda-idt",
                "0.06",
                "--lambda-glass",
                "0.5",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--init-ckpt",
                f"{drive_root}/proj_kaiko_cut_4x_v1/g_ema_025000.pth",
                "--init-state-key",
                "G_ema",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            is_baseline=False,
            priority=19,
            notes="Wave 2 (High-VRAM Slot E): Low-NCE (0.10/0.06) optical-clearing morph v2 + dual-scale Kaiko-D (crop=448, batch=16 on 80-96GB).",
        )
    )

    reg.add(
        RunSpec(
            run_id="morph_free_kaiko_10x_v2",
            candidate="morph_free_kaiko_10x",
            mag="10X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=50_000,
            milestone_every=2500,
            seed=seed,
            bank_dir=f"{bank_root}/10X",
            drive_dir=f"{drive_root}/morph_free_kaiko_10x_v2",
            flags=[
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.10",
                "--lambda-idt",
                "0.08",
                "--lambda-glass",
                "0.6",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            is_baseline=False,
            priority=19,
            notes="Wave 2 (10X Slot-2): Low-NCE (0.10/0.08) + stronger glass_reg (0.6) morph v2 on 10X (crop=384, batch=12).",
        )
    )

    reg.add(
        RunSpec(
            run_id="morph_kaiko_10x_v1",
            candidate="morph_kaiko_10x",
            mag="10X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=DEFAULT_MILESTONE_EVERY,
            seed=seed,
            bank_dir=f"{bank_root}/10X",
            drive_dir=f"{drive_root}/morph_kaiko_10x_v1",
            flags=[
                "--nce-mode",
                "deep_pool2",
                "--lambda-nce",
                "0.20",
                "--lambda-idt",
                "0.10",
                "--lambda-glass",
                "0.5",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-dual-scale",
                "1",
                "--proj-shift-jitter",
                "7",
                "--freeze-spec",
                "proj_kaiko_4x",
                "--tho-gain-min",
                "0.85",
                "--tho-gain-max",
                "1.20",
            ],
            is_baseline=False,
            priority=19,
            notes="Wave 2 (Morph 10X): Deep-pool2 NCE + dual-scale Kaiko-D + glass_reg trained natively at 10X (crop=256).",
        )
    )

    # ------------------------------------------------------------------ Wave 2 (Projected-D v1 + UNSB)
    reg.add(
        RunSpec(
            run_id="proj_kaiko_cut_4x_v1",
            candidate="proj_kaiko_cut",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=DEFAULT_MILESTONE_EVERY,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/proj_kaiko_cut_4x_v1",
            flags=[
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-shift-jitter",
                "7",
                "--freeze-spec",
                "proj_kaiko_4x",
            ],
            is_baseline=False,
            priority=20,
            notes="Wave 2: 2-scale PatchGAN + orthogonal kaiko_vitb8 Projected-D (Anti-Goodhart: no Phikon-v2).",
        )
    )

    reg.add(
        RunSpec(
            run_id="asp_kaiko_cut_4x_v1",
            candidate="asp_kaiko_cut",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=DEFAULT_MILESTONE_EVERY,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/asp_kaiko_cut_4x_v1",
            flags=[
                "--phase2",
                "asp_lf",
                "--d-type",
                "both",
                "--proj-backbone",
                "kaiko_vitb8",
                "--proj-shift-jitter",
                "7",
                "--freeze-spec",
                "proj_kaiko_4x",
            ],
            with_pairbank=True,
            is_baseline=False,
            priority=21,
            notes="Wave 2: Combined ASP-LF-CUT + orthogonal kaiko_vitb8 Projected-D challenger (Anti-Goodhart: no Phikon-v2).",
        )
    )

    reg.add(
        RunSpec(
            run_id="proj_ctranspath_asp_10x_v1",
            candidate="proj_ctranspath_asp",
            mag="10X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=DEFAULT_MILESTONE_EVERY,
            seed=seed,
            bank_dir=f"{bank_root}/10X",
            drive_dir=f"{drive_root}/proj_ctranspath_asp_10x_v1",
            flags=[
                "--phase2",
                "asp_lf",
                "--d-type",
                "both",
                "--proj-backbone",
                "ctranspath",
                "--freeze-spec",
                "proj_ctranspath_10x",
            ],
            with_pairbank=True,
            is_baseline=False,
            priority=22,
            notes="Wave 2: ASP-LF-CUT + orthogonal ctranspath Projected-D (Anti-Goodhart: no Phikon-v2).",
        )
    )

    for prio, mag in ((23, "4X"), (24, "10X")):
        rid = f"unsb_{mag.lower()}_v1"
        reg.add(
            RunSpec(
                run_id=rid,
                candidate="unsb",
                mag=mag,
                stage="stage1",
                loader_type="unsb",
                entry="tools.vs_methods.he_cut.train_unsb",
                iters=iters,
                train_iters=STAGE2_ITERS,
                milestone_every=DEFAULT_MILESTONE_EVERY,
                seed=seed,
                bank_dir=f"{bank_root}/{mag}",
                drive_dir=f"{drive_root}/{rid}",
                flags=["--nfe", "5"],
                loader_kwargs={"nfe": 5, "seed": seed},
                is_baseline=False,
                priority=prio,
                notes="Wave 2: Unpaired Neural Schrödinger Bridge (Kim et al. ICLR 2024, NFE=5).",
            )
        )

    # ------------------------------------------------------------------ Wave 3
    reg.add(
        RunSpec(
            run_id="cut_10x_ft_4x_v1",
            candidate="cut_10x_ft_4x",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=DEFAULT_MILESTONE_EVERY,
            seed=seed,
            bank_dir=f"{bank_root}/4X",
            drive_dir=f"{drive_root}/cut_10x_ft_4x_v1",
            flags=[
                "--init-ckpt",
                f"{drive_root}/he_cut_10x_v1/g_ema_025000.pth",
                "--init-key-map",
                "he_cut",
                "--freeze-spec",
                "cut_10x_ft_4x",
                "--lambda-lecam",
                "0.2",
            ],
            is_baseline=False,
            priority=30,
            notes="Wave 3: 10X->4X progressive-unfreeze checkpoint transfer (avoids 10X 0.71 glass polluting 4X D).",
        )
    )

    for prio, mag in ((31, "4X"), (32, "10X")):
        rid = f"reggan_cut_{mag.lower()}_v1"
        reg.add(
            RunSpec(
                run_id=rid,
                candidate="reggan_cut",
                mag=mag,
                stage="stage1",
                loader_type="cut_resnet",
                entry="tools.vs_methods.he_cut.train",
                iters=iters,
                train_iters=STAGE2_ITERS,
                milestone_every=DEFAULT_MILESTONE_EVERY,
                seed=seed,
                bank_dir=f"{bank_root}/{mag}",
                drive_dir=f"{drive_root}/{rid}",
                flags=["--phase2", "reggan"],
                with_pairbank=True,
                is_baseline=False,
                priority=prio,
                notes="Wave 3: Phase-2 Rank #3 safeguarded coarse registration net + smoothness/equivariance.",
            )
        )

    return reg


def add_lit_suspects_shortlist(
    reg: RunRegistry,
    drive_root: str = DEFAULT_DRIVE_ROOT,
    bank_root: str = DEFAULT_BANK_ROOT,
    seed: int = DEFAULT_SEED,
    iters: int = STAGE1_ITERS,
) -> RunRegistry:
    """Register optional Wave-4 extra suspects from @lit-suspects (#83) not yet in Wave 1–3.

    Note: ``proj_kaiko_cut_4x_v1``, ``proj_ctranspath_asp_10x_v1``, and ``cut_10x_ft_4x_v1``
    are already promoted into the default Wave 2–3 registry above.
    """
    # Optional 4X aux-10X->4X bank ablation (evaluated on native 4X val bank)
    reg.add(
        RunSpec(
            run_id="cut_aux_10x_4x_v1",
            candidate="cut_aux_10x_4x",
            mag="4X",
            stage="stage1",
            loader_type="cut_resnet",
            entry="tools.vs_methods.he_cut.train",
            iters=iters,
            train_iters=STAGE2_ITERS,
            milestone_every=DEFAULT_MILESTONE_EVERY,
            seed=seed,
            bank_dir=f"{bank_root}/4X_aux10x",
            bank_flags=["--aux-10x-to-4x"],
            drive_dir=f"{drive_root}/cut_aux_10x_4x_v1",
            flags=[],
            is_baseline=False,
            priority=60,
            notes="Optional Wave 4: HE-CUT trained on 4X bank built with --aux-10x-to-4x; scored on native 4X val bank.",
        ),
        overwrite=True,
    )

    # Dual-encoder DCL + StegoGAN unmatchability mask (4X & 10X, pending implementation)
    reg.register_extra_suspect(
        candidate="dcl_stego_cut",
        mags=("4X", "10X"),
        entry="tools.vs_methods.he_cut.train",
        loader_type="cut_resnet",
        flags=["--extra-loss", "dcl_stego"],
        iters=iters,
        seed=seed,
        drive_root=drive_root,
        bank_root=bank_root,
        priority=70,
        notes="Optional Wave 4 (@lit-suspects #2): Dual-encoder DCL + StegoGAN unmatchability mask (needs impl).",
    )

    # F-LSeSim + Hneg-SRC on stride-4 taps (10X & 4X, pending implementation)
    reg.register_extra_suspect(
        candidate="hneg_src_flsesim_cut",
        mags=("10X", "4X"),
        entry="tools.vs_methods.he_cut.train",
        loader_type="cut_resnet",
        flags=["--extra-loss", "hneg_src_flsesim"],
        iters=iters,
        seed=seed,
        drive_root=drive_root,
        bank_root=bank_root,
        priority=75,
        notes="Optional Wave 4 (@lit-suspects #3): Stride-4 F-LSeSim + Hneg-SRC (+6% s/it, needs impl).",
    )

    # Bilateral Unbalanced Sinkhorn OT + PSPStain MLCA (10X quasi-paired, pending implementation)
    reg.register_extra_suspect(
        candidate="uot_mlca_cut",
        mags=("10X",),
        entry="tools.vs_methods.he_cut.train",
        loader_type="cut_resnet",
        flags=["--phase2", "uot_mlca", "--pair-every", "2"],
        iters=iters,
        seed=seed,
        drive_root=drive_root,
        bank_root=bank_root,
        priority=80,
        notes="Optional Wave 4 (@lit-suspects #4): Phase-2 Rank #2 Unbalanced Sinkhorn OT + 32-bin opponent-chroma KDE (needs impl).",
    )
    return reg


# ----------------------------------------------------------------------------- Generic Checkpoint Loader
_LOADER_REGISTRY: Dict[str, LoaderFn] = {}


def register_loader(name: str, fn: LoaderFn) -> None:
    """Register a checkpoint loader by ``loader_type`` name."""
    _LOADER_REGISTRY[str(name).lower()] = fn


def _load_cut_resnet(ckpt_path: Path, device: torch.device, kwargs: Dict[str, Any]) -> ModelCallable:
    gen = load_generator(ckpt_path, device=device)

    @torch.no_grad()
    def _predict(x_m11: torch.Tensor) -> torch.Tensor:
        return gen(x_m11.to(device)).clamp(-1.0, 1.0)

    return _predict


def _load_unsb(ckpt_path: Path, device: torch.device, kwargs: Dict[str, Any]) -> ModelCallable:
    """Load a UNSB g_ema checkpoint via ``tools.vs_methods.he_cut.unsb``."""
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    args = payload.get("args", {}) if isinstance(payload, dict) else {}
    nfe = int(kwargs.get("nfe", args.get("nfe", 5)))
    eval_seed = int(kwargs.get("seed", DEFAULT_SEED))

    try:
        unsb_mod = importlib.import_module("tools.vs_methods.he_cut.unsb")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "UNSB module `tools.vs_methods.he_cut.unsb` is not installed/present; "
            "cannot load loader_type='unsb'."
        ) from exc

    if hasattr(unsb_mod, "load_unsb_generator"):
        gen = unsb_mod.load_unsb_generator(ckpt_path, device=device)
    elif hasattr(unsb_mod, "UNSBGenerator"):
        sd = payload.get("G_ema") or payload.get("G") or payload
        ngf = int(args.get("ngf", 64))
        n_blocks = int(args.get("n_blocks", 9))
        antialias = bool(args.get("antialias", True))
        gen = unsb_mod.UNSBGenerator(ngf=ngf, n_blocks=n_blocks, antialias=antialias).to(device)
        gen.load_state_dict(sd, strict=True)
        gen.eval()
        for p in gen.parameters():
            p.requires_grad_(False)
    else:
        raise AttributeError(
            "tools.vs_methods.he_cut.unsb must expose `load_unsb_generator` or `UNSBGenerator`."
        )

    @torch.no_grad()
    def _predict(x_m11: torch.Tensor) -> torch.Tensor:
        x_dev = x_m11.to(device)
        # Deterministic stochastic bridge sampling for reproducible tournament scoring
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        try:
            torch.manual_seed(eval_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(eval_seed)
            if hasattr(gen, "sample"):
                out = gen.sample(x_dev, nfe=nfe)
            else:
                out = gen(x_dev)
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
        return out.clamp(-1.0, 1.0)

    return _predict


register_loader("cut_resnet", _load_cut_resnet)
register_loader("unsb", _load_unsb)


def inspect_checkpoint_iteration(ckpt_path: Path) -> Optional[int]:
    """Read only the iteration number ``it`` from a checkpoint (never train metrics!)."""
    try:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "it" in payload:
            return int(payload["it"])
    except Exception:
        return None
    return None


def load_candidate_model(
    spec: RunSpec,
    ckpt_path: Path,
    device: torch.device,
) -> ModelCallable:
    """Load a candidate's g_ema model using the generic loader registry."""
    key = str(spec.loader_type).lower()
    if key not in _LOADER_REGISTRY:
        raise KeyError(
            f"Unknown loader_type {spec.loader_type!r} for run {spec.run_id!r}. "
            f"Registered loaders: {sorted(_LOADER_REGISTRY)}"
        )
    return _LOADER_REGISTRY[key](ckpt_path, device, dict(spec.loader_kwargs))


# ----------------------------------------------------------------------------- Frozen Val Bank
class FrozenValBank:
    """Deterministic, read-only view of the frozen ``val`` patch bank (test sealed).

    Guarantees:
    - Only reads ``val_tho.npy`` and ``val_he.npy``.
    - Rejects any directory whose ``val_meta.json`` indicates ``split != 'val'``.
    - Returns RAW uint8/float crops (ZERO white balance, ZERO color normalization).
    - Every candidate sees the exact same center-cropped indices ``[0..n-1]``.
    """

    def __init__(
        self,
        bank_dir: Union[str, Path],
        eval_crop: Optional[int] = None,
        max_n: int = 500,
        split: str = "val",
        allow_sealed_test: bool = False,
    ) -> None:
        self.bank_dir = Path(bank_dir)
        self.split = str(split).lower()
        if self.split not in ("val", "test"):
            raise ValueError(f"Unsupported bank split {split!r}; expected 'val' or 'test'")
        if self.split == "test" and not allow_sealed_test:
            raise ValueError(
                "Refusing to open sealed 'test' split without explicit allow_sealed_test=True "
                "(pass --allow-sealed-test only for the final locked 1-shot test evaluation)."
            )
        path_tokens = [tok for part in self.bank_dir.parts for tok in re.split(r"[^a-z0-9]+", part.lower()) if tok]
        if self.split == "val" and "test" in path_tokens:
            raise ValueError(f"Refusing to score on test bank directory: {self.bank_dir}")

        meta_path = self.bank_dir / f"{self.split}_meta.json"
        self.meta: Dict[str, Any] = {}
        if meta_path.is_file():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            split_val = str(self.meta.get("split", self.split)).lower()
            if split_val != self.split:
                raise ValueError(
                    f"Split mismatch: {meta_path.name} reports split={split_val!r} (expected {self.split!r})."
                )

        tho_path = self.bank_dir / f"{self.split}_tho.npy"
        he_path = self.bank_dir / f"{self.split}_he.npy"
        if not tho_path.is_file() or not he_path.is_file():
            raise FileNotFoundError(
                f"Frozen {self.split} bank missing {tho_path.name} or {he_path.name} in {self.bank_dir}"
            )

        self._tho_mm = np.load(str(tho_path), mmap_mode="r")
        self._he_mm = np.load(str(he_path), mmap_mode="r")
        if self._tho_mm.ndim != 4 or self._he_mm.ndim != 4:
            raise ValueError(
                f"Expected 4D (N, H, W, 3) banks, got tho={self._tho_mm.shape} he={self._he_mm.shape}"
            )

        total_tho = int(self._tho_mm.shape[0])
        total_he = int(self._he_mm.shape[0])
        self.n_tho = min(int(max_n), total_tho)
        self.n_he = min(int(max_n), total_he)
        if self.n_tho < 2 or self.n_he < 2:
            raise ValueError(f"Val bank too small for KID: n_tho={self.n_tho}, n_he={self.n_he}")
        # Evenly strided deterministic indices across the entire bank (avoids patient bias of [:max_n])
        self._tho_indices: List[int] = (
            list(range(total_tho))
            if self.n_tho == total_tho
            else np.linspace(0, total_tho - 1, num=self.n_tho, dtype=int).tolist()
        )
        self._he_indices: List[int] = (
            list(range(total_he))
            if self.n_he == total_he
            else np.linspace(0, total_he - 1, num=self.n_he, dtype=int).tolist()
        )

        min_h = min(int(self._tho_mm.shape[1]), int(self._he_mm.shape[1]))
        min_w = min(int(self._tho_mm.shape[2]), int(self._he_mm.shape[2]))
        req = min(min_h, min_w) if eval_crop is None else min(int(eval_crop), min_h, min_w)
        self.crop = (req // 4) * 4
        if self.crop < 4:
            raise ValueError(f"Effective eval_crop too small: {self.crop}")

    def _center_slice(self, arr: np.ndarray, idx: Sequence[int]) -> np.ndarray:
        h, w = int(arr.shape[1]), int(arr.shape[2])
        y0 = (h - self.crop) // 2
        x0 = (w - self.crop) // 2
        return np.stack(
            [np.array(arr[i, y0 : y0 + self.crop, x0 : x0 + self.crop], dtype=np.uint8, copy=True) for i in idx],
            axis=0,
        )

    def iter_tho_batches(self, batch_size: int = 16) -> Iterable[Tuple[np.ndarray, torch.Tensor]]:
        for s in range(0, self.n_tho, batch_size):
            idx = self._tho_indices[s : min(self.n_tho, s + batch_size)]
            u8 = self._center_slice(self._tho_mm, idx)
            t_m11 = torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            yield u8, t_m11

    def iter_he_batches(self, batch_size: int = 16) -> Iterable[Tuple[np.ndarray, torch.Tensor]]:
        for s in range(0, self.n_he, batch_size):
            idx = self._he_indices[s : min(self.n_he, s + batch_size)]
            u8 = self._center_slice(self._he_mm, idx)
            t_m11 = torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            yield u8, t_m11

    def fixed_panel_crops(self, n_panels: int = 6) -> Tuple[np.ndarray, np.ndarray]:
        """Return deterministic 1:1 native ``(tho_u8, he_u8)`` arrays for visual comparison."""
        k_tho = min(int(n_panels), self.n_tho)
        k_he = min(int(n_panels), self.n_he)
        ia = [self._tho_indices[i] for i in np.linspace(0, self.n_tho - 1, num=k_tho).astype(int).tolist()]
        ib = [self._he_indices[i] for i in np.linspace(0, self.n_he - 1, num=k_he).astype(int).tolist()]
        return self._center_slice(self._tho_mm, ia), self._center_slice(self._he_mm, ib)


# ----------------------------------------------------------------------------- Independent Metrics
def kid_bootstrap_ci(
    f1: torch.Tensor,
    f2: torch.Tensor,
    n_boot: int = 1000,
    sub_size: Optional[int] = None,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Unbiased polynomial-kernel KID (Binkowski et al. 2018) with 95% bootstrap CI.

    Uses full-set sampling with replacement (``m = min(n1, n2)`` when ``sub_size is None``)
    and self-collision masking so bootstrap variance matches the full-set U-statistic
    estimator (no m-out-of-N variance inflation).
    """
    f1_d = f1.double().cpu()
    f2_d = f2.double().cpu()
    if f1_d.ndim != 2 or f2_d.ndim != 2 or f1_d.shape[1] != f2_d.shape[1]:
        raise ValueError(f"Feature shape mismatch: {f1_d.shape} vs {f2_d.shape}")

    n1, d = int(f1_d.shape[0]), int(f1_d.shape[1])
    n2 = int(f2_d.shape[0])
    m = min(n1, n2) if (sub_size is None or int(sub_size) <= 0) else min(int(sub_size), n1, n2)
    if m < 2 or d < 1:
        return {
            "kid": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": int(m),
            "n_boot": int(n_boot),
        }

    # Exact unbiased U-statistic point estimate on full feature sets (precomputed Gram matrices).
    kxx_full = (f1_d @ f1_d.T / float(d) + 1.0) ** 3
    kyy_full = (f2_d @ f2_d.T / float(d) + 1.0) ** 3
    kxy_full = (f1_d @ f2_d.T / float(d) + 1.0) ** 3
    point_kid = float(
        (kxx_full.sum() - kxx_full.diag().sum()) / float(n1 * (n1 - 1))
        + (kyy_full.sum() - kyy_full.diag().sum()) / float(n2 * (n2 - 1))
        - 2.0 * kxy_full.mean()
    )

    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(int(n_boot)):
        idx1 = rng.integers(0, n1, size=m)
        idx2 = rng.integers(0, n2, size=m)
        # Mask out ALL duplicate-index self-collisions (idx[a] == idx[b]) so with-replacement
        # bootstrap replicates remain strictly unbiased (zero +O(1/N) collision inflation).
        m1 = torch.from_numpy(idx1[:, None] != idx1[None, :])
        m2 = torch.from_numpy(idx2[:, None] != idx2[None, :])
        if not bool(m1.any()) or not bool(m2.any()):
            continue
        kxx = kxx_full[idx1][:, idx1]
        kyy = kyy_full[idx2][:, idx2]
        kxy = kxy_full[idx1][:, idx2]
        s = kxx[m1].mean() + kyy[m2].mean() - 2.0 * kxy.mean()
        vals.append(float(s))

    arr = np.asarray(vals, dtype=np.float64) if vals else np.asarray([point_kid], dtype=np.float64)
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
    return {
        "kid": point_kid,
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": int(m),
        "n_boot": int(n_boot),
    }


_STUDENT_T_975_TABLE: Dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    12: 2.1788, 15: 2.1314, 20: 2.0860, 30: 2.0423, 60: 2.0003,
}


def _student_t_crit_975(df: int) -> float:
    df_i = max(1, int(df))
    try:
        from scipy.stats import t as _student_t  # type: ignore

        return float(_student_t.ppf(0.975, df=df_i))
    except Exception:
        if df_i in _STUDENT_T_975_TABLE:
            return _STUDENT_T_975_TABLE[df_i]
        keys = sorted(_STUDENT_T_975_TABLE.keys())
        if df_i > keys[-1]:
            return 1.9600
        for lo_k, hi_k in zip(keys[:-1], keys[1:]):
            if lo_k < df_i < hi_k:
                frac = float(df_i - lo_k) / float(hi_k - lo_k)
                return _STUDENT_T_975_TABLE[lo_k] * (1.0 - frac) + _STUDENT_T_975_TABLE[hi_k] * frac
        return 1.9600


def patient_cluster_kid_ci(
    f1: torch.Tensor,
    f2: torch.Tensor,
    pids1: Sequence[Any],
    pids2: Sequence[Any],
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
    paired_domains: bool = False,
) -> Dict[str, float]:
    """Publication-grade unbiased inter-patient U-statistic KID with small-C ``t_{C-1}`` CI.

    Eliminates both (1) the within-patient upward bias of patch-level KID and (2) the
    3.3x-5.3x Kish design-effect CI underestimation of patch-level i.i.d. bootstrap
    (OPUS-CRIT-04). Uses Leave-One-Patient-Out (LOPO) Jackknife + patient-cluster bootstrap.
    """
    x = f1.double().cpu().numpy()
    y = f2.double().cpu().numpy()
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"Feature shape mismatch: {x.shape} vs {y.shape}")
    d = float(x.shape[1])
    p1 = np.asarray(pids1)
    p2 = np.asarray(pids2)
    if len(p1) != x.shape[0] or len(p2) != y.shape[0]:
        raise ValueError("Patient ID arrays must match feature lengths")
    u1, u2 = np.unique(p1), np.unique(p2)
    c1, c2 = len(u1), len(u2)
    if c1 < 2 or c2 < 2:
        raise ValueError(f"Need >= 2 distinct patients per domain, got C1={c1}, C2={c2}")
    if paired_domains:
        if set(u1.tolist()) != set(u2.tolist()):
            raise ValueError(
                f"paired_domains=True requires identical patient ID sets across both domains "
                f"(got {c1} vs {c2}, symmetric diff={len(set(u1.tolist()) ^ set(u2.tolist()))})"
            )
        if c1 < 3:
            raise ValueError(
                f"paired_domains=True requires >= 3 shared patients for non-degenerate inter-patient CI, got C={c1}"
            )

    kxx = (x @ x.T / d + 1.0) ** 3
    kyy = (y @ y.T / d + 1.0) ** 3
    kxy = (x @ y.T / d + 1.0) ** 3
    idx1 = [np.flatnonzero(p1 == c) for c in u1]
    idx2 = [np.flatnonzero(p2 == c) for c in u2]

    bxx = np.array([[kxx[np.ix_(a, b)].mean() for b in idx1] for a in idx1], dtype=np.float64)
    byy = np.array([[kyy[np.ix_(a, b)].mean() for b in idx2] for a in idx2], dtype=np.float64)
    bxy = np.array([[kxy[np.ix_(a, b)].mean() for b in idx2] for a in idx1], dtype=np.float64)
    # GATE-CAL-06: Identify matching patient IDs across domains so unpaired serial-section cohorts
    # sharing identical patients exclude same-patient cross-blocks symmetrically with t_xx & t_yy.
    same_pat_xy = u1[:, None] == u2[None, :]
    has_shared_patients = bool(same_pat_xy.any())

    def _u_eval(ca: np.ndarray, cb: np.ndarray) -> Optional[float]:
        ma = ca[:, None] != ca[None, :]
        mb = cb[:, None] != cb[None, :]
        if not bool(ma.any()) or not bool(mb.any()):
            return None
        t_xx = float(bxx[np.ix_(ca, ca)][ma].mean())
        t_yy = float(byy[np.ix_(cb, cb)][mb].mean())
        if paired_domains:
            mab = ca[:, None] != cb[None, :]
            if not bool(mab.any()):
                return None
            t_xy = float(bxy[np.ix_(ca, cb)][mab].mean())
        elif has_shared_patients:
            mab = ~same_pat_xy[np.ix_(ca, cb)]
            if not bool(mab.any()):
                return None
            t_xy = float(bxy[np.ix_(ca, cb)][mab].mean())
        else:
            t_xy = float(bxy[np.ix_(ca, cb)].mean())
        return float(t_xx + t_yy - 2.0 * t_xy)

    full_a, full_b = np.arange(c1), np.arange(c2)
    pt_val = _u_eval(full_a, full_b)
    pt = float(pt_val) if pt_val is not None else float("nan")

    # Exact Leave-One-Patient-Out (LOPO) Jackknife SE (zero Monte Carlo jitter)
    if paired_domains and c1 == c2:
        jack_vals = [v for drop in range(c1) if (v := _u_eval(np.delete(full_a, drop), np.delete(full_a, drop))) is not None]
        c_eff = c1
        se_jack = (
            math.sqrt((c_eff - 1.0) / float(c_eff) * float(np.sum((np.asarray(jack_vals) - np.mean(jack_vals)) ** 2)))
            if len(jack_vals) >= 2
            else 0.0
        )
    else:
        j1 = [v for d1 in range(c1) if (v := _u_eval(np.delete(full_a, d1), full_b)) is not None]
        j2 = [v for d2 in range(c2) if (v := _u_eval(full_a, np.delete(full_b, d2))) is not None]
        v1 = (c1 - 1.0) / float(c1) * float(np.sum((np.asarray(j1) - np.mean(j1)) ** 2)) if len(j1) >= 2 else 0.0
        v2 = (c2 - 1.0) / float(c2) * float(np.sum((np.asarray(j2) - np.mean(j2)) ** 2)) if len(j2) >= 2 else 0.0
        se_jack = math.sqrt(max(0.0, v1 + v2))
        c_eff = min(c1, c2)

    rng = np.random.default_rng(seed)
    boots: List[float] = []
    for _ in range(int(n_boot)):
        if paired_domains and c1 == c2:
            ca = rng.integers(0, c1, size=c1)
            cb = ca
        else:
            ca = rng.integers(0, c1, size=c1)
            cb = rng.integers(0, c2, size=c2)
        v = _u_eval(ca, cb)
        if v is not None:
            boots.append(v)
    arr = np.asarray(boots, dtype=np.float64) if boots else np.asarray([pt], dtype=np.float64)
    se_boot = float(arr.std(ddof=1)) * math.sqrt(c_eff / float(max(1, c_eff - 1))) if len(arr) > 1 else 0.0
    se_use = max(se_jack, se_boot)
    t_crit = _student_t_crit_975(max(1, c_eff - 1))
    lo_pct, hi_pct = np.percentile(arr, [2.5, 97.5])
    return {
        "kid": pt,
        "se_jack": se_jack,
        "se_boot": se_boot,
        "ci_low": float(pt - t_crit * se_use),
        "ci_high": float(pt + t_crit * se_use),
        "ci_low_pct": float(lo_pct),
        "ci_high_pct": float(hi_pct),
        "c_eff": int(c_eff),
        "df": int(max(1, c_eff - 1)),
    }


def paired_kid_delta_ci(
    f_cand: torch.Tensor,
    f_base: torch.Tensor,
    f_real: torch.Tensor,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Paired bootstrap CI on ``Delta = KID(cand, real) - KID(base, real)`` using shared indices."""
    fc = f_cand.double().cpu()
    fb = f_base.double().cpu()
    fr = f_real.double().cpu()
    if fc.shape != fb.shape or fc.ndim != 2 or fr.ndim != 2 or fc.shape[1] != fr.shape[1]:
        raise ValueError(f"Feature shape mismatch: cand={fc.shape}, base={fb.shape}, real={fr.shape}")
    n_f, d = int(fc.shape[0]), int(fc.shape[1])
    n_r = int(fr.shape[0])
    if n_f < 2 or n_r < 2:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "significant_better": False}

    kcc = (fc @ fc.T / float(d) + 1.0) ** 3
    kbb = (fb @ fb.T / float(d) + 1.0) ** 3
    kcr = (fc @ fr.T / float(d) + 1.0) ** 3
    kbr = (fb @ fr.T / float(d) + 1.0) ** 3
    # Note: K_rr cancels identically in KID(cand, real) - KID(base, real)!
    point_delta = float(
        ((kcc.sum() - kcc.diag().sum()) - (kbb.sum() - kbb.diag().sum())) / float(n_f * (n_f - 1))
        - 2.0 * (kcr.mean() - kbr.mean())
    )
    rng = np.random.default_rng(seed)
    deltas: List[float] = []
    for _ in range(int(n_boot)):
        idx_f = rng.integers(0, n_f, size=n_f)
        idx_r = rng.integers(0, n_r, size=n_r)
        mf = torch.from_numpy(idx_f[:, None] != idx_f[None, :])
        if not bool(mf.any()):
            continue
        dc = kcc[idx_f][:, idx_f][mf].mean() - kbb[idx_f][:, idx_f][mf].mean()
        dr = kcr[idx_f][:, idx_r].mean() - kbr[idx_f][:, idx_r].mean()
        deltas.append(float(dc - 2.0 * dr))
    arr = np.asarray(deltas, dtype=np.float64) if deltas else np.asarray([point_delta], dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "delta": point_delta,
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant_better": bool(hi < 0.0),
    }


def _tensor_m11_to_u8(x_m11: torch.Tensor) -> np.ndarray:
    """Convert ``(B, 3, H, W)`` tensor in ``[-1, 1]`` to RAW uint8 ``(B, H, W, 3)``."""
    return (
        ((x_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 127.5 + 0.5)
        .clamp(0.0, 255.0)
        .byte()
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )


def estimate_glass_luminance(crop_u8: np.ndarray) -> Optional[float]:
    """Estimate median RAW glass luminance in ``[0, 1]`` for one ``(H, W, 3)`` uint8 crop.

    Uses ``compute_adaptive_tissue_glass_masks`` on the RAW RGB crop (no white balance).
    Returns ``None`` if the crop has < 2% glass pixels (dense tissue crop).
    """
    rgb_01 = crop_u8.astype(np.float32) / 255.0
    t = torch.from_numpy(rgb_01.transpose(2, 0, 1)).unsqueeze(0)
    m_glass, _ = compute_adaptive_tissue_glass_masks(t)
    mask = m_glass[0, 0].numpy() > 0.5
    if float(mask.mean()) < 0.02:
        # Fallback: bright low-chroma pixels (top 10% luminance with chroma < 0.12)
        luma = 0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]
        chroma = rgb_01.max(axis=-1) - rgb_01.min(axis=-1)
        thr = float(np.percentile(luma, 90.0))
        mask = (luma >= thr) & (chroma <= 0.12)
        if int(mask.sum()) < 16:
            return None
    luma = 0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]
    return float(np.median(luma[mask]))


def estimate_tissue_laplacian_var(
    crop_u8: np.ndarray,
    min_tissue_frac: float = 0.05,
) -> Optional[float]:
    """Compute 1:1 Laplacian variance strictly inside foreground tissue pixels.

    Uses ``compute_adaptive_tissue_glass_masks`` on RAW RGB (no white balance).
    Returns ``None`` if foreground tissue occupies ``< min_tissue_frac`` of the crop
    (or fewer than 16 pixels), eliminating empty-glass camera sensor shot noise.
    """
    rgb_01 = crop_u8.astype(np.float32) / 255.0
    t = torch.from_numpy(rgb_01.transpose(2, 0, 1)).unsqueeze(0)
    _, m_tissue = compute_adaptive_tissue_glass_masks(t)
    mask = m_tissue[0, 0].numpy() > 0.5
    if float(mask.mean()) < float(min_tissue_frac) or int(mask.sum()) < 16:
        return None
    gray = (
        0.299 * crop_u8[..., 0].astype(np.float64)
        + 0.587 * crop_u8[..., 1].astype(np.float64)
        + 0.114 * crop_u8[..., 2].astype(np.float64)
    )
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[mask].var())


def compute_glass_artifact_fraction(
    tho_crops_u8: Sequence[np.ndarray],
    pred_crops_u8: Sequence[np.ndarray],
    erode_px: int = 4,
    chroma_thresh: float = 0.35,
    dark_luma_thresh: float = 0.08,
) -> Tuple[float, int]:
    """Fraction of eroded empty-glass pixels with neon chroma blowup or jet-black collapse.

    Empty-glass pixels are determined from the input ``THÔ`` crop via
    ``compute_adaptive_tissue_glass_masks`` (``m_glass > 0.5``), eroded by ``erode_px``
    using ``F.max_pool2d`` on the complement (zero extra dependencies) so pixels within
    ``erode_px`` of tissue edges are excluded. An artifact pixel satisfies either:
      - neon chroma blowup: ``(max(R,G,B) - min(R,G,B)) > chroma_thresh`` in ``[0, 1]``
      - jet-black collapse: ``luma < dark_luma_thresh`` in ``[0, 1]``

    Returns ``(artifact_frac, total_eroded_glass_pixels)``. Returns ``(nan, 0)`` if no
    eroded empty-glass pixels exist across the evaluated crops.
    """
    if len(tho_crops_u8) != len(pred_crops_u8):
        raise ValueError(f"Mismatched crop counts: tho={len(tho_crops_u8)} vs pred={len(pred_crops_u8)}")

    total_glass = 0
    total_bad = 0
    k = 2 * int(erode_px) + 1

    for tho_u8, pred_u8 in zip(tho_crops_u8, pred_crops_u8):
        tho_01 = tho_u8.astype(np.float32) / 255.0
        t = torch.from_numpy(tho_01.transpose(2, 0, 1)).unsqueeze(0)
        m_glass, _ = compute_adaptive_tissue_glass_masks(t)
        glass_bin = (m_glass > 0.5).float()  # (1, 1, H, W)
        if int(erode_px) > 0:
            # Erode glass mask by dilating non-glass (complement) with max_pool2d;
            # pad with 0 on non-glass so image borders are not falsely treated as tissue.
            non_glass = 1.0 - glass_bin
            dilated_non_glass = F.max_pool2d(non_glass, kernel_size=k, stride=1, padding=int(erode_px))
            eroded = (dilated_non_glass < 0.5)[0, 0].numpy()
        else:
            eroded = (glass_bin > 0.5)[0, 0].numpy()

        n_g = int(eroded.sum())
        if n_g == 0:
            continue

        pred_01 = pred_u8.astype(np.float32) / 255.0
        chroma = pred_01.max(axis=-1) - pred_01.min(axis=-1)
        luma = 0.299 * pred_01[..., 0] + 0.587 * pred_01[..., 1] + 0.114 * pred_01[..., 2]
        bad = eroded & ((chroma > float(chroma_thresh)) | (luma < float(dark_luma_thresh)))
        total_glass += n_g
        total_bad += int(bad.sum())

    if total_glass == 0:
        return float("nan"), 0
    return float(total_bad / total_glass), int(total_glass)


def compute_crop_photometry(crops_u8: Sequence[np.ndarray]) -> Dict[str, float]:
    """Compute native 1:1 median LapVar, tissue-only LapVar, and median gray-glass luminance."""
    lap_vals = [crop_laplacian_var(c) for c in crops_u8]
    tissue_lap_vals = [lv for c in crops_u8 if (lv := estimate_tissue_laplacian_var(c)) is not None]
    glass_vals = [g for c in crops_u8 if (g := estimate_glass_luminance(c)) is not None]
    return {
        "lap_var_median": float(np.median(lap_vals)) if lap_vals else float("nan"),
        "tissue_lap_var_median": float(np.median(tissue_lap_vals)) if tissue_lap_vals else float("nan"),
        "tissue_crop_count": int(len(tissue_lap_vals)),
        "glass_luma_median": float(np.median(glass_vals)) if glass_vals else float("nan"),
        "glass_crop_count": int(len(glass_vals)),
    }


# ----------------------------------------------------------------------------- Side-by-Side 1:1 Panel Grid
def _make_header_strip(labels: Sequence[str], tile_w: int, header_h: int = 28) -> np.ndarray:
    """Create a crisp header strip labeling each 1:1 column without resizing any crop."""
    total_w = tile_w * len(labels)
    img = Image.new("RGB", (total_w, header_h), color=(28, 28, 32))
    draw = ImageDraw.Draw(img)
    for i, label in enumerate(labels):
        x0 = i * tile_w
        if i > 0:
            draw.line([(x0, 0), (x0, header_h - 1)], fill=(90, 90, 100), width=1)
        text = str(label)[: max(8, tile_w // 7)]
        draw.text((x0 + 6, 7), text, fill=(240, 240, 245))
    return np.asarray(img, dtype=np.uint8)


def save_comparison_panel(
    tho_u8: np.ndarray,
    he_u8: np.ndarray,
    candidate_preds: Sequence[Tuple[str, np.ndarray]],
    out_path: Union[str, Path],
) -> Path:
    """Save a 1:1 native-resolution side-by-side PNG grid across all candidates.

    Columns: ``[THO | cand_1 | cand_2 | ... | REAL_HE]``.
    Rows: identical fixed val THÔ inputs across all candidates. Zero resizing.
    """
    n_rows, h, w, _ = tho_u8.shape
    labels = ["THO"] + [name for name, _ in candidate_preds] + ["REAL_HE"]
    header = _make_header_strip(labels, tile_w=w, header_h=28)

    rows = [header]
    for i in range(n_rows):
        cols = [tho_u8[i]]
        for _, preds in candidate_preds:
            cols.append(preds[i])
        cols.append(he_u8[i % he_u8.shape[0]])
        rows.append(np.concatenate(cols, axis=1))

    grid = np.concatenate(rows, axis=0)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(dst)
    return dst


# ----------------------------------------------------------------------------- Independent Scorer & Protocol
@dataclass
class CandidateScore:
    """Independent evaluation record for one run (contains ZERO self-reported train metrics)."""

    run_id: str
    candidate: str
    mag: str
    stage: str
    is_baseline: bool
    ckpt_path: str
    target_iters: int
    ckpt_iters: Optional[int]
    seed: int
    kid_phikon_v2: Dict[str, float]
    kid_inception: Dict[str, float]
    primary_metric: str
    primary_kid: float
    primary_ci_low: float
    primary_ci_high: float
    pred_lap_var_median: float
    real_he_lap_var_median: float
    lap_var_ratio: float
    pred_glass_luma: float
    real_he_glass_luma: float
    glass_luma_err: float
    glass_luma_diff: float
    safety_passed: bool
    safety_reasons: List[str] = field(default_factory=list)
    visual_check: str = "pending"  # "passed" | "failed" | "pending"
    pred_tissue_lap_var_median: float = float("nan")
    real_he_tissue_lap_var_median: float = float("nan")
    tissue_lap_var_ratio: float = float("nan")
    glass_artifact_frac: float = float("nan")
    glass_artifact_pixels: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _check_non_overlapping_ci(cand: CandidateScore, baseline: CandidateScore) -> bool:
    """True iff candidate's 95% CI upper bound is strictly below baseline's lower bound."""
    if not (math.isfinite(cand.primary_ci_high) and math.isfinite(baseline.primary_ci_low)):
        return False
    return bool(cand.primary_ci_high < baseline.primary_ci_low)


def evaluate_stage_promotion_and_winner(
    scores: Sequence[CandidateScore],
    stage: str,
    promote_top_k: int = 2,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply the staged protocol rules to ranked candidate scores.

    - Stage-1 (25k): promote top-2 candidates per mag to Stage-2 (100k); track baseline as control.
    - Stage-2 (100k): winner must beat CUT baseline with strictly non-overlapping 95% CI,
      pass safety checks (LapVar ratio & glass luma error), AND pass visual check.
    """
    ranked = sorted(
        scores,
        key=lambda s: (float("inf") if not math.isfinite(s.primary_kid) else s.primary_kid, s.run_id),
    )
    baselines = [s for s in ranked if s.is_baseline]
    baseline = baselines[0] if baselines else None

    top_k = ranked[: max(1, int(promote_top_k))]
    promoted_ids = [s.run_id for s in top_k]
    stage1_promotion = {
        "promote_top_k": int(promote_top_k),
        "promoted_run_ids": promoted_ids,
        "control_baseline_run_id": baseline.run_id if baseline else None,
        "baseline_in_top_k": (baseline.run_id in promoted_ids) if baseline else False,
    }

    if stage == "stage1":
        decision = {
            "status": "stage1_gate_complete",
            "winner_run_id": None,
            "promoted_to_stage2": promoted_ids,
            "reasons": [
                f"Stage-1 gate (25k iters): promoted top-{len(promoted_ids)} ({', '.join(promoted_ids)}) to Stage-2 (100k)."
            ],
        }
        return stage1_promotion, decision

    # Stage-2 (100k) winner gate
    if baseline is None:
        return stage1_promotion, {
            "status": "no_baseline",
            "winner_run_id": None,
            "beats_baseline_non_overlapping_ci": False,
            "safety_passed": False,
            "visual_check_status": "pending",
            "reasons": ["No HE-CUT baseline run found in Stage-2 scores; cannot declare winner."],
        }

    # Check best non-baseline candidate first
    non_baselines = [s for s in ranked if not s.is_baseline]
    for cand in non_baselines:
        beats_ci = _check_non_overlapping_ci(cand, baseline)
        if not beats_ci:
            continue
        if not cand.safety_passed:
            continue
        if cand.visual_check == "failed":
            continue
        if cand.visual_check == "passed":
            return stage1_promotion, {
                "status": "winner",
                "winner_run_id": cand.run_id,
                "baseline_run_id": baseline.run_id,
                "beats_baseline_non_overlapping_ci": True,
                "safety_passed": True,
                "visual_check_status": "passed",
                "reasons": [
                    f"{cand.run_id} beats baseline {baseline.run_id} with non-overlapping 95% CI "
                    f"({cand.primary_ci_high:.5f} < {baseline.primary_ci_low:.5f}), "
                    f"passed safety gates, and passed visual check."
                ],
            }
        # Visual check still pending -> provisional only
        return stage1_promotion, {
            "status": "provisional_pending_visual",
            "winner_run_id": cand.run_id,
            "baseline_run_id": baseline.run_id,
            "beats_baseline_non_overlapping_ci": True,
            "safety_passed": True,
            "visual_check_status": "pending",
            "reasons": [
                f"{cand.run_id} beats baseline {baseline.run_id} with non-overlapping 95% CI "
                f"({cand.primary_ci_high:.5f} < {baseline.primary_ci_low:.5f}) and passed safety gates; "
                f"awaiting explicit visual check approval."
            ],
        }

    return stage1_promotion, {
        "status": "baseline_retained",
        "winner_run_id": baseline.run_id,
        "baseline_run_id": baseline.run_id,
        "beats_baseline_non_overlapping_ci": False,
        "safety_passed": baseline.safety_passed,
        "visual_check_status": baseline.visual_check,
        "reasons": [
            f"No candidate beat baseline {baseline.run_id} with non-overlapping 95% CI + safety + visual check; "
            f"retaining HE-CUT baseline."
        ],
    }


class TournamentScorer:
    """Independent evaluator for a set of tournament runs on one frozen val bank."""

    def __init__(
        self,
        bank: FrozenValBank,
        device: Optional[Union[str, torch.device]] = None,
        phikon_extractor: Optional[Any] = None,
        inception_extractor: Optional[Any] = None,
        n_boot: int = 1000,
        sub_size: Optional[int] = None,
        seed: int = DEFAULT_SEED,
        batch_size: int = 16,
        lap_var_ratio_range: Tuple[float, float] = DEFAULT_LAP_VAR_RATIO_RANGE,
        max_glass_luma_err: float = DEFAULT_MAX_GLASS_LUMA_ERR,
    ) -> None:
        self.bank = bank
        if device is None or str(device).lower() == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.n_boot = int(n_boot)
        self.sub_size: Optional[int] = None if (sub_size is None or int(sub_size) <= 0) else int(sub_size)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.lap_var_ratio_range = (float(lap_var_ratio_range[0]), float(lap_var_ratio_range[1]))
        self.max_glass_luma_err = float(max_glass_luma_err)

        self._phikon = phikon_extractor if phikon_extractor is not None else PhikonV2Feat(self.device)
        self._inception = inception_extractor if inception_extractor is not None else InceptionFeat(self.device)

        # Cached real H&E features & photometry (computed once on frozen val bank)
        self._real_phikon: Optional[torch.Tensor] = None
        self._real_inception: Optional[torch.Tensor] = None
        self._tho_phikon: Optional[torch.Tensor] = None
        self._tho_inception: Optional[torch.Tensor] = None
        self._real_photo: Optional[Dict[str, float]] = None
        self._ref_floors: Optional[Dict[str, Any]] = None

    @staticmethod
    def _extractor_ready(ext: Any) -> bool:
        if ext is None:
            return False
        if hasattr(ext, "net"):
            return ext.net is not None
        return callable(ext)

    @torch.no_grad()
    def _prepare_real_references(self) -> None:
        if self._real_photo is not None:
            return

        real_crops: List[np.ndarray] = []
        ph_real_list: List[torch.Tensor] = []
        inc_real_list: List[torch.Tensor] = []

        use_ph = self._extractor_ready(self._phikon)
        use_inc = self._extractor_ready(self._inception)

        for u8_batch, t_m11 in self.bank.iter_he_batches(self.batch_size):
            for i in range(u8_batch.shape[0]):
                real_crops.append(u8_batch[i])
            if use_ph:
                ph_real_list.append(self._phikon(t_m11))
            if use_inc:
                inc_real_list.append(self._inception(t_m11))

        self._real_photo = compute_crop_photometry(real_crops)
        self._real_phikon = torch.cat(ph_real_list, dim=0) if ph_real_list else None
        self._real_inception = torch.cat(inc_real_list, dim=0) if inc_real_list else None

        ph_tho_list: List[torch.Tensor] = []
        inc_tho_list: List[torch.Tensor] = []
        for _, t_m11 in self.bank.iter_tho_batches(self.batch_size):
            if use_ph:
                ph_tho_list.append(self._phikon(t_m11))
            if use_inc:
                inc_tho_list.append(self._inception(t_m11))

        self._tho_phikon = torch.cat(ph_tho_list, dim=0) if ph_tho_list else None
        self._tho_inception = torch.cat(inc_tho_list, dim=0) if inc_tho_list else None

        floors: Dict[str, Any] = {
            "real_he_lap_var_median": self._real_photo["lap_var_median"],
            "real_he_tissue_lap_var_median": self._real_photo["tissue_lap_var_median"],
            "real_he_tissue_crop_count": self._real_photo["tissue_crop_count"],
            "real_he_glass_luma": self._real_photo["glass_luma_median"],
            "real_he_glass_crop_count": self._real_photo["glass_crop_count"],
        }
        if self._real_phikon is not None and self._tho_phikon is not None:
            floors["kid_phikon_v2_tho_vs_he"] = kid_bootstrap_ci(
                self._tho_phikon, self._real_phikon, self.n_boot, self.sub_size, self.seed
            )
            half = self._real_phikon.shape[0] // 2
            if half >= 2:
                perm = np.random.default_rng(self.seed + 17).permutation(self._real_phikon.shape[0])
                floors["kid_phikon_v2_he_split"] = kid_bootstrap_ci(
                    self._real_phikon[perm[:half]], self._real_phikon[perm[half:]], self.n_boot, self.sub_size, self.seed
                )
        if self._real_inception is not None and self._tho_inception is not None:
            floors["kid_inception_tho_vs_he"] = kid_bootstrap_ci(
                self._tho_inception, self._real_inception, self.n_boot, self.sub_size, self.seed
            )
            half = self._real_inception.shape[0] // 2
            if half >= 2:
                perm = np.random.default_rng(self.seed + 17).permutation(self._real_inception.shape[0])
                floors["kid_inception_he_split"] = kid_bootstrap_ci(
                    self._real_inception[perm[:half]], self._real_inception[perm[half:]], self.n_boot, self.sub_size, self.seed
                )
        self._ref_floors = floors

    @torch.no_grad()
    def score_run(
        self,
        spec: RunSpec,
        ckpt_path: Optional[Union[str, Path]] = None,
        local_run_root: Optional[Union[str, Path]] = None,
        visual_check: str = "pending",
    ) -> Tuple[CandidateScore, np.ndarray]:
        """Independently score one run from its ``g_ema`` checkpoint.

        Returns ``(CandidateScore, panel_preds_u8)`` where ``panel_preds_u8`` are
        1:1 native predictions for the fixed panel crops.
        """
        self._prepare_real_references()
        assert self._real_photo is not None

        resolved_ckpt = Path(ckpt_path) if ckpt_path is not None else spec.resolve_checkpoint(local_run_root)
        if not resolved_ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found for {spec.run_id}: {resolved_ckpt}")

        ckpt_it = inspect_checkpoint_iteration(resolved_ckpt)
        model = load_candidate_model(spec, resolved_ckpt, self.device)

        use_ph = self._real_phikon is not None and self._extractor_ready(self._phikon)
        use_inc = self._real_inception is not None and self._extractor_ready(self._inception)

        tho_crops: List[np.ndarray] = []
        pred_crops: List[np.ndarray] = []
        ph_pred_list: List[torch.Tensor] = []
        inc_pred_list: List[torch.Tensor] = []

        for tho_u8_batch, t_m11 in self.bank.iter_tho_batches(self.batch_size):
            fake_m11 = model(t_m11).clamp(-1.0, 1.0)
            u8 = _tensor_m11_to_u8(fake_m11)
            for i in range(u8.shape[0]):
                tho_crops.append(tho_u8_batch[i])
                pred_crops.append(u8[i])
            if use_ph:
                ph_pred_list.append(self._phikon(fake_m11))
            if use_inc:
                inc_pred_list.append(self._inception(fake_m11))

        nan_kid = {
            "kid": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": 0,
            "n_boot": self.n_boot,
        }
        kid_ph = (
            kid_bootstrap_ci(
                torch.cat(ph_pred_list, dim=0),
                self._real_phikon,
                n_boot=self.n_boot,
                sub_size=self.sub_size,
                seed=self.seed,
            )
            if use_ph and ph_pred_list
            else dict(nan_kid)
        )
        kid_inc = (
            kid_bootstrap_ci(
                torch.cat(inc_pred_list, dim=0),
                self._real_inception,
                n_boot=self.n_boot,
                sub_size=self.sub_size,
                seed=self.seed,
            )
            if use_inc and inc_pred_list
            else dict(nan_kid)
        )

        if math.isfinite(kid_ph["kid"]):
            primary_metric = "kid_phikon_v2"
            prim = kid_ph
        elif math.isfinite(kid_inc["kid"]):
            primary_metric = "kid_inception"
            prim = kid_inc
        else:
            primary_metric = "none"
            prim = nan_kid

        pred_photo = compute_crop_photometry(pred_crops)
        real_lap = float(self._real_photo["lap_var_median"])
        pred_lap = float(pred_photo["lap_var_median"])
        lap_ratio = pred_lap / max(real_lap, 1e-8) if math.isfinite(real_lap) else float("nan")

        real_tissue_lap = float(self._real_photo.get("tissue_lap_var_median", float("nan")))
        pred_tissue_lap = float(pred_photo.get("tissue_lap_var_median", float("nan")))
        tissue_lap_ratio = (
            pred_tissue_lap / max(real_tissue_lap, 1e-8)
            if (math.isfinite(real_tissue_lap) and math.isfinite(pred_tissue_lap))
            else float("nan")
        )
        glass_art_frac, glass_art_px = compute_glass_artifact_fraction(tho_crops, pred_crops)

        real_glass = float(self._real_photo["glass_luma_median"])
        pred_glass = float(pred_photo["glass_luma_median"])
        if math.isfinite(real_glass) and math.isfinite(pred_glass):
            glass_diff = pred_glass - real_glass
            glass_err = abs(glass_diff)
        else:
            glass_diff = float("nan")
            glass_err = float("nan")

        safety_reasons: List[str] = []
        lo_lap, hi_lap = self.lap_var_ratio_range
        if not math.isfinite(lap_ratio) or not (lo_lap <= lap_ratio <= hi_lap):
            safety_reasons.append(f"lap_var_ratio={lap_ratio:.3f} outside [{lo_lap:.2f}, {hi_lap:.2f}]")
        if math.isfinite(glass_err) and glass_err > self.max_glass_luma_err:
            safety_reasons.append(f"glass_luma_err={glass_err:.4f} > {self.max_glass_luma_err:.3f}")
        if ckpt_it is not None and ckpt_it != spec.iters:
            safety_reasons.append(f"ckpt_iters={ckpt_it} != target_iters={spec.iters}")

        safety_passed = len(safety_reasons) == 0

        # Generate fixed 1:1 panel predictions
        panel_tho_u8, _ = self.bank.fixed_panel_crops()
        panel_t = torch.from_numpy(panel_tho_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        panel_pred_chunks = [
            _tensor_m11_to_u8(model(panel_t[i : i + 1])) for i in range(panel_t.shape[0])
        ]
        panel_preds_u8 = np.concatenate(panel_pred_chunks, axis=0)

        score = CandidateScore(
            run_id=spec.run_id,
            candidate=spec.candidate,
            mag=spec.mag,
            stage=spec.stage,
            is_baseline=spec.is_baseline,
            ckpt_path=str(resolved_ckpt),
            target_iters=spec.iters,
            ckpt_iters=ckpt_it,
            seed=spec.seed,
            kid_phikon_v2=kid_ph,
            kid_inception=kid_inc,
            primary_metric=primary_metric,
            primary_kid=float(prim["kid"]),
            primary_ci_low=float(prim["ci_low"]),
            primary_ci_high=float(prim["ci_high"]),
            pred_lap_var_median=pred_lap,
            real_he_lap_var_median=real_lap,
            lap_var_ratio=float(lap_ratio),
            pred_glass_luma=pred_glass,
            real_he_glass_luma=real_glass,
            glass_luma_err=float(glass_err),
            glass_luma_diff=float(glass_diff),
            safety_passed=safety_passed,
            safety_reasons=safety_reasons,
            visual_check=str(visual_check),
            pred_tissue_lap_var_median=pred_tissue_lap,
            real_he_tissue_lap_var_median=real_tissue_lap,
            tissue_lap_var_ratio=float(tissue_lap_ratio),
            glass_artifact_frac=float(glass_art_frac),
            glass_artifact_pixels=int(glass_art_px),
        )
        return score, panel_preds_u8

    def run_tournament(
        self,
        specs: Sequence[RunSpec],
        out_dir: Union[str, Path],
        stage: str = "stage1",
        local_run_root: Optional[Union[str, Path]] = None,
        ckpt_overrides: Optional[Dict[str, Union[str, Path]]] = None,
        visual_checks: Optional[Dict[str, str]] = None,
        promote_top_k: int = 2,
        n_panels: int = 6,
    ) -> Dict[str, Any]:
        """Score all specs on the same frozen val bank, save 1:1 panel + JSON/MD leaderboards."""
        if not specs:
            raise ValueError("No RunSpec entries provided to run_tournament")

        mags = {s.mag for s in specs}
        if len(mags) != 1:
            raise ValueError(f"All runs in one tournament call must share one mag, got {sorted(mags)}")
        mag = next(iter(mags))

        self._prepare_real_references()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        overrides = ckpt_overrides or {}
        vis_map = visual_checks or {}

        scores: List[CandidateScore] = []
        panel_preds: List[Tuple[str, np.ndarray]] = []
        for spec in specs:
            vis = vis_map.get(spec.run_id, "pending")
            sc, preds_u8 = self.score_run(
                spec,
                ckpt_path=overrides.get(spec.run_id),
                local_run_root=local_run_root,
                visual_check=vis,
            )
            scores.append(sc)
            panel_preds.append((spec.candidate, preds_u8))

        # Sort scores by primary KID ascending and reorder panel columns to match ranking
        order = sorted(
            range(len(scores)),
            key=lambda i: (
                float("inf") if not math.isfinite(scores[i].primary_kid) else scores[i].primary_kid,
                scores[i].run_id,
            ),
        )
        ranked_scores = [scores[i] for i in order]
        ranked_panels = [panel_preds[i] for i in order]

        tho_u8, he_u8 = self.bank.fixed_panel_crops(n_panels=n_panels)
        panel_path = save_comparison_panel(
            tho_u8=tho_u8,
            he_u8=he_u8,
            candidate_preds=ranked_panels,
            out_path=out / f"panel_{stage}_{mag.lower()}.png",
        )

        stage1_promo, winner_decision = evaluate_stage_promotion_and_winner(
            ranked_scores,
            stage=stage,
            promote_top_k=promote_top_k,
        )

        primary_metric = ranked_scores[0].primary_metric if ranked_scores else "none"
        leaderboard: Dict[str, Any] = {
            "schema_version": "he_cut_tournament_v1",
            "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "protocol": {
                "stage": stage,
                "mag": mag,
                "split": self.bank.split,
                "bank_dir": str(self.bank.bank_dir),
                "eval_crop": self.bank.crop,
                "n_tho": self.bank.n_tho,
                "n_he": self.bank.n_he,
                "n_boot": self.n_boot,
                "sub_size": self.sub_size,
                "seed": self.seed,
                "primary_metric": primary_metric,
                "raw_pred_vs_raw_real": True,
                "white_balance": False,
                "self_reported_train_metrics_used": False,
                "lap_var_ratio_range": list(self.lap_var_ratio_range),
                "max_glass_luma_err": self.max_glass_luma_err,
            },
            "reference_floors": self._ref_floors or {},
            "rankings": [
                {"rank": idx, **sc.to_dict()} for idx, sc in enumerate(ranked_scores, 1)
            ],
            "stage1_promotion": stage1_promo,
            "winner_decision": winner_decision,
            "panel_path": str(panel_path),
        }

        json_path = out / "leaderboard.json"
        md_path = out / "leaderboard.md"
        json_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
        md_path.write_text(render_leaderboard_markdown(leaderboard), encoding="utf-8")
        return leaderboard


# ----------------------------------------------------------------------------- Markdown Renderer
def _fmt_kid_ci(k: Dict[str, float]) -> str:
    val = k.get("kid", float("nan"))
    lo = k.get("ci_low", float("nan"))
    hi = k.get("ci_high", float("nan"))
    if not math.isfinite(val):
        return "N/A"
    return f"{val:.5f} [{lo:.5f}, {hi:.5f}]"


def render_leaderboard_markdown(lb: Dict[str, Any]) -> str:
    """Render a tournament leaderboard dictionary into a GitHub-Flavored Markdown report."""
    proto = lb["protocol"]
    floors = lb.get("reference_floors", {})
    rankings = lb.get("rankings", [])
    promo = lb.get("stage1_promotion", {})
    decision = lb.get("winner_decision", {})

    lines: List[str] = [
        f"# HE-CUT A/B Tournament Leaderboard — {proto['mag']} ({proto['stage'].upper()})",
        "",
        f"- **Generated (UTC)**: `{lb.get('generated_at_utc', '')}`",
        f"- **Bank (val only, test sealed)**: `{proto['bank_dir']}` (`n_tho={proto['n_tho']}`, `n_he={proto['n_he']}`, `crop={proto['eval_crop']}px`)",
        f"- **Primary Metric**: `{proto['primary_metric']}` (RAW pred vs RAW real, **no white balance**, `n_boot={proto['n_boot']}`, `seed={proto['seed']}`)",
        f"- **Self-reported train metrics used**: `False` (independent `g_ema` checkpoint scoring only)",
        f"- **Side-by-side 1:1 Panel**: `{lb.get('panel_path', '')}`",
        "",
        "## Reference Floors (RAW val bank)",
        "",
    ]

    if "kid_phikon_v2_tho_vs_he" in floors:
        lines.append(
            f"- **Phikon-v2 KID (RAW THÔ vs RAW H&E ceiling)**: `{_fmt_kid_ci(floors['kid_phikon_v2_tho_vs_he'])}`"
        )
    if "kid_phikon_v2_he_split" in floors:
        lines.append(
            f"- **Phikon-v2 KID (RAW H&E split noise floor)**: `{_fmt_kid_ci(floors['kid_phikon_v2_he_split'])}`"
        )
    if "kid_inception_tho_vs_he" in floors:
        lines.append(
            f"- **Inception-v3 KID (RAW THÔ vs RAW H&E ceiling)**: `{_fmt_kid_ci(floors['kid_inception_tho_vs_he'])}`"
        )
    if "kid_inception_he_split" in floors:
        lines.append(
            f"- **Inception-v3 KID (RAW H&E split noise floor)**: `{_fmt_kid_ci(floors['kid_inception_he_split'])}`"
        )
    real_lap = floors.get("real_he_lap_var_median", float("nan"))
    real_tissue_lap = floors.get("real_he_tissue_lap_var_median", float("nan"))
    real_glass = floors.get("real_he_glass_luma", float("nan"))
    lines.append(
        f"- **Real H&E Photometry**: `LapVar_median = {real_lap:.2f}`, "
        f"`Tissue_LapVar_median = {real_tissue_lap:.2f}`, `Glass_luma_median = {real_glass:.4f}`"
    )

    lines += [
        "",
        "## Ranked Candidates",
        "",
        "| Rank | Run ID | Candidate | Iters | KID Phikon-v2 [95% CI] | KID Inception [95% CI] | LapVar Ratio | Tissue LapVar Ratio | Glass Luma Err | Glass Artifact Frac | Safety | Visual |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in rankings:
        base_tag = " *(baseline)*" if row.get("is_baseline") else ""
        it_str = (
            f"{row['ckpt_iters']}/{row['target_iters']}"
            if row.get("ckpt_iters") is not None
            else f"?/{row['target_iters']}"
        )
        lap_str = f"{row['lap_var_ratio']:.3f}" if math.isfinite(row["lap_var_ratio"]) else "N/A"
        tlap_val = float(row.get("tissue_lap_var_ratio", float("nan")))
        tlap_str = f"{tlap_val:.3f}" if math.isfinite(tlap_val) else "N/A"
        gl_str = f"{row['glass_luma_err']:.4f}" if math.isfinite(row["glass_luma_err"]) else "N/A"
        gart_val = float(row.get("glass_artifact_frac", float("nan")))
        gart_str = f"{gart_val:.4f}" if math.isfinite(gart_val) else "N/A"
        safe_str = "PASS" if row.get("safety_passed") else "FAIL"
        lines.append(
            f"| {row['rank']} | `{row['run_id']}`{base_tag} | `{row['candidate']}` | {it_str} | "
            f"{_fmt_kid_ci(row['kid_phikon_v2'])} | {_fmt_kid_ci(row['kid_inception'])} | "
            f"{lap_str} | {tlap_str} | {gl_str} | {gart_str} | {safe_str} | {row.get('visual_check', 'pending')} |"
        )

    lines += [
        "",
        "## Protocol Decision",
        "",
        f"- **Status**: `{decision.get('status', 'unknown')}`",
        f"- **Stage-1 Top-{promo.get('promote_top_k', 2)} Promoted**: `{promo.get('promoted_run_ids', [])}`",
    ]
    if decision.get("winner_run_id"):
        lines.append(f"- **Winner / Retained Run**: `{decision['winner_run_id']}`")
    for reason in decision.get("reasons", []):
        lines.append(f"- {reason}")
    lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="HE-CUT A/B Tournament Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_jobs = sub.add_parser("jobs", help="Export default Stage-1 registry and GPU job list")
    p_jobs.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    p_jobs.add_argument("--bank-root", default=DEFAULT_BANK_ROOT)
    p_jobs.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_jobs.add_argument("--iters", type=int, default=STAGE1_ITERS)
    p_jobs.add_argument(
        "--include-extra-suspects",
        action="store_true",
        default=False,
        help="Include @lit-suspects top-5 extra suspects in exported Stage-1 registry/jobs",
    )
    p_jobs.add_argument("--out-registry", default="", help="Optional path to save registry JSON")
    p_jobs.add_argument("--out-jobs", default="", help="Optional path to save ordered jobs JSON")

    p_score = sub.add_parser("score", help="Independently score registered runs on frozen val bank")
    p_score.add_argument("--registry", default="", help="Path to registry JSON (default: built-in Stage-1)")
    p_score.add_argument("--mag", required=True, choices=["4X", "10X"])
    p_score.add_argument("--stage", default="stage1", choices=["stage1", "stage2"])
    p_score.add_argument("--bank-dir", required=True, help="Frozen val patch bank directory")
    p_score.add_argument("--out-dir", required=True, help="Output directory for leaderboard + 1:1 panel")
    p_score.add_argument("--local-run-root", default="", help="Optional local SSD root to check before Drive")
    p_score.add_argument("--eval-crop", type=int, default=None, help="Eval crop px (default: 384 for 4X, 256 for 10X)")
    p_score.add_argument("--eval-n", type=int, default=500)
    p_score.add_argument("--n-boot", type=int, default=1000)
    p_score.add_argument("--sub-size", type=int, default=0, help="Bootstrap sample size (0 = full min(n1, n2), recommended)")
    p_score.add_argument("--batch-size", type=int, default=16)
    p_score.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_score.add_argument("--device", default="auto")
    p_score.add_argument("--visual-checks", default="", help="Optional JSON mapping run_id -> passed|failed|pending")
    p_score.add_argument(
        "--split",
        default="val",
        choices=["val", "test"],
        help="Bank split to evaluate (default: val; 'test' requires --allow-sealed-test)",
    )
    p_score.add_argument(
        "--allow-sealed-test",
        action="store_true",
        default=False,
        help="Explicit opt-in required to unlock the sealed 6-patient test split for final 1-shot evaluation",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_argparser().parse_args(argv)
    if a.cmd == "jobs":
        reg = build_default_stage1_registry(
            drive_root=a.drive_root,
            bank_root=a.bank_root,
            seed=a.seed,
            iters=a.iters,
        )
        if a.include_extra_suspects:
            add_lit_suspects_shortlist(
                reg,
                drive_root=a.drive_root,
                bank_root=a.bank_root,
                seed=a.seed,
                iters=a.iters,
            )
        jobs = reg.export_stage1_jobs()
        if a.out_registry:
            reg.save(a.out_registry)
        if a.out_jobs:
            Path(a.out_jobs).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out_jobs).write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        print(json.dumps(jobs, indent=2))
        return

    reg = RunRegistry.load(a.registry) if a.registry else build_default_stage1_registry()
    specs = reg.filter(mag=a.mag, stage=a.stage)
    if not specs:
        raise SystemExit(f"No runs matched mag={a.mag} stage={a.stage}")

    eval_crop = a.eval_crop if a.eval_crop is not None else (384 if a.mag == "4X" else 256)
    bank = FrozenValBank(
        a.bank_dir,
        eval_crop=eval_crop,
        max_n=a.eval_n,
        split=a.split,
        allow_sealed_test=bool(a.allow_sealed_test),
    )
    vis_checks = json.loads(Path(a.visual_checks).read_text(encoding="utf-8")) if a.visual_checks else {}

    scorer = TournamentScorer(
        bank=bank,
        device=a.device,
        n_boot=a.n_boot,
        sub_size=a.sub_size,
        seed=a.seed,
        batch_size=a.batch_size,
    )
    lb = scorer.run_tournament(
        specs=specs,
        out_dir=a.out_dir,
        stage=a.stage,
        local_run_root=(a.local_run_root or None),
        visual_checks=vis_checks,
    )
    print(f"[tournament] wrote {Path(a.out_dir) / 'leaderboard.json'} and leaderboard.md")
    print(f"[tournament] decision: {json.dumps(lb['winner_decision'])}")


if __name__ == "__main__":
    main()

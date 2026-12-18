"""Fine-tuning infrastructure for HE-CUT: freeze/unfreeze schedules & partial checkpoint init.

Provides two building blocks that compose cleanly with ``tools.vs_methods.he_cut.train``:

1. ``FreezeSchedule``:
   Parses a compact schedule spec such as:
       ``"enc:0-10000=frozen,10000+=lr0.1;res:0+=lr1.0;dec:0+=lr1.0"``
   Partitions ``ResnetGenerator`` into disjoint layer groups (``enc``, ``res``, ``dec``)
   plus discriminator groups (``d``, and optional ``d_head`` / ``d_enc`` / ``d_patch`` /
   ``d_proj`` for projected/combined discriminators). At each step it applies:
     - progressive unfreezing (``requires_grad`` toggles + clearing stale ``.grad``),
     - discriminative per-group learning-rate multipliers on ``opt_g`` / ``opt_d``,
     - strict ``eval()`` mode on ``BatchNorm`` (and other layers) inside frozen groups so
       pretrained running statistics never drift while frozen.

2. ``load_partial_init(model, ckpt, key_map=None, ...)``:
   Initialises ``model`` from an external checkpoint (HE-CUT ``G_ema``/``G``, official
   CUT/CycleGAN ResNet-9, D-VST / StainNet / generic ``state_dict``) with shape-checked,
   finiteness-checked key mapping and a structured ``PartialLoadReport`` listing loaded,
   unmapped, shape-mismatched, and missing keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm

from .networks import ResBlock, ResnetGenerator, UpBlock

# Supported schedule group names (case-insensitive in DSL; normalized to lowercase).
GENERATOR_GROUPS: Tuple[str, ...] = ("enc", "res", "dec")
DISCRIMINATOR_GROUPS: Tuple[str, ...] = ("d", "d_head", "d_enc", "d_patch", "d_proj")
VALID_GROUPS = frozenset((*GENERATOR_GROUPS, "g", *DISCRIMINATOR_GROUPS))

KeyMap = Union[str, Mapping[str, str], Callable[[str], Optional[str]]]


# ----------------------------------------------------------------------------- schedule DSL
@dataclass(frozen=True)
class GroupState:
    """Resolved freeze/LR state for one layer group at a given iteration."""

    frozen: bool = False
    lr_mult: float = 1.0


@dataclass(frozen=True)
class StageRule:
    """Half-open iteration interval ``[start, end)`` (or ``[start, +inf)`` when ``end is None``)."""

    start: int
    end: Optional[int]
    frozen: bool
    lr_mult: float

    def matches(self, it: int) -> bool:
        if it < self.start:
            return False
        if self.end is not None and it >= self.end:
            return False
        return True


_RANGE_DASH_RE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_RANGE_PLUS_RE = re.compile(r"^(\d+)\+$")
_LR_ACTION_RE = re.compile(r"^lr\s*=?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$")


def _parse_range(tok: str) -> Tuple[int, Optional[int]]:
    s = tok.strip().lower()
    if s in ("*", "all"):
        return 0, None
    m = _RANGE_DASH_RE.match(s)
    if m:
        start, end = int(m.group(1)), int(m.group(2))
        if end <= start:
            raise ValueError(f"Invalid range {tok!r}: end ({end}) must be > start ({start})")
        return start, end
    m = _RANGE_PLUS_RE.match(s)
    if m:
        return int(m.group(1)), None
    raise ValueError(f"Invalid stage range {tok!r}; expected 'A-B', 'A+', or '*'")


def _parse_action(tok: str) -> Tuple[bool, float]:
    s = tok.strip().lower()
    if s in ("frozen", "freeze"):
        return True, 0.0
    if s in ("unfrozen", "train", "active"):
        return False, 1.0
    m = _LR_ACTION_RE.match(s)
    if m:
        mult = float(m.group(1))
        if not math.isfinite(mult) or mult < 0.0:
            raise ValueError(f"LR multiplier must be finite and >= 0, got {tok!r}")
        if mult == 0.0:
            return True, 0.0
        return False, mult
    raise ValueError(
        f"Invalid stage action {tok!r}; expected 'frozen', 'unfrozen', or 'lr<float>' (e.g. 'lr0.1')"
    )


def parse_freeze_spec(spec: Optional[str]) -> Dict[str, Tuple[StageRule, ...]]:
    """Parse a freeze/LR schedule string into validated per-group ``StageRule`` tuples.

    Example:
        ``"enc:0-10000=frozen,10000+=lr0.1;res:0+=lr1.0;dec:0+=lr1.0;d:0-1000=frozen,1000+=lr0.5"``

    Intervals ``A-B`` are half-open ``[A, B)`` so ``0-10000`` and ``10000+`` abut cleanly
    without overlap or gaps. Overlapping stages within the same group raise ``ValueError``.
    """
    if spec is None:
        return {}
    raw = str(spec).strip()
    if not raw or raw.lower() == "none":
        return {}

    parsed: Dict[str, Tuple[StageRule, ...]] = {}
    g_alias_rules: Optional[Tuple[StageRule, ...]] = None

    for clause in raw.split(";"):
        clause = clause.strip()
        if not clause:
            continue
        if ":" not in clause:
            raise ValueError(f"Malformed freeze clause {clause!r}; expected '<group>:<stages>'")
        grp_raw, stages_raw = clause.split(":", 1)
        grp = grp_raw.strip().lower()
        if grp not in VALID_GROUPS:
            raise ValueError(
                f"Unknown layer group {grp_raw!r}; expected one of {sorted(VALID_GROUPS)}"
            )
        if grp == "g":
            if g_alias_rules is not None:
                raise ValueError("Duplicate group definition for 'g'")
        elif grp in parsed:
            raise ValueError(f"Duplicate group definition for {grp!r}")

        stage_tokens = [t.strip() for t in stages_raw.split(",") if t.strip()]
        if not stage_tokens:
            raise ValueError(f"Group {grp!r} has no stage rules in {clause!r}")

        rules: List[StageRule] = []
        for st_tok in stage_tokens:
            if "=" not in st_tok:
                raise ValueError(
                    f"Malformed stage {st_tok!r} in group {grp!r}; expected '<range>=<action>'"
                )
            rng_tok, act_tok = st_tok.split("=", 1)
            start, end = _parse_range(rng_tok)
            frozen, lr_mult = _parse_action(act_tok)
            rules.append(StageRule(start=start, end=end, frozen=frozen, lr_mult=lr_mult))

        rules.sort(key=lambda r: (r.start, float("inf") if r.end is None else r.end))
        for prev, cur in zip(rules, rules[1:]):
            if prev.end is None or prev.end > cur.start:
                raise ValueError(
                    f"Overlapping stages in group {grp!r}: "
                    f"[{prev.start}, {prev.end}) overlaps [{cur.start}, {cur.end})"
                )

        if grp == "g":
            g_alias_rules = tuple(rules)
        else:
            parsed[grp] = tuple(rules)

    if g_alias_rules is not None:
        for sub in GENERATOR_GROUPS:
            if sub not in parsed:
                parsed[sub] = g_alias_rules

    return parsed


# Named convenience presets for common fine-tuning regimes (aligned with PRETRAINED_CATALOG.md).
FREEZE_PRESETS: Dict[str, str] = {
    "none": "",
    "warm_enc_10k": "enc:0-10000=frozen,10000+=lr0.1;res:0+=lr1.0;dec:0+=lr1.0",
    "progressive_cut": "enc:0-5000=frozen,5000-15000=lr0.1,15000+=lr0.25;res:0-2500=lr0.25,2500+=lr1.0;dec:0+=lr1.0",
    "discriminative_ft": "enc:0+=lr0.1;res:0+=lr0.5;dec:0+=lr1.0",
    "cut_10x_ft_4x": "enc:0-5000=frozen,5000-15000=lr0.2,15000+=lr0.5;res:0-2500=lr0.25,2500+=lr1.0;dec:0+=lr1.0",
    "proj_kaiko_4x": "d_patch:0+=lr1.0;d_proj:0+=lr1.0",
    "proj_ctranspath_10x": "d_patch:0+=lr1.0;d_proj:0+=lr1.0;d_enc:0-40000=frozen,40000+=lr0.05",
    "cyclegan_mt2he_ft": "enc:0+=lr1.0;res:0-5000=lr0.25,5000+=lr1.0;dec:0+=lr1.0",
}


# ----------------------------------------------------------------------------- module partitioning
def _unique_params(modules: Iterable[nn.Module]) -> List[nn.Parameter]:
    seen: set[int] = set()
    out: List[nn.Parameter] = []
    for mod in modules:
        for p in mod.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                out.append(p)
    return out


def partition_generator_groups(gen: nn.Module) -> Dict[str, List[nn.Module]]:
    """Partition ``ResnetGenerator`` (or compatible module) into disjoint ``enc``/``res``/``dec`` lists."""
    if isinstance(gen, ResnetGenerator) or (
        hasattr(gen, "model") and isinstance(getattr(gen, "model"), nn.Sequential)
    ):
        seq: nn.Sequential = gen.model  # type: ignore[assignment]
        layers = list(seq)
        res_indices = [i for i, m in enumerate(layers) if isinstance(m, ResBlock)]
        if res_indices:
            res_start = res_indices[0]
            res_end = res_indices[-1] + 1
        else:
            up_indices = [i for i, m in enumerate(layers) if isinstance(m, UpBlock)]
            if not up_indices:
                raise ValueError(
                    "Cannot partition Sequential generator: no ResBlock or UpBlock found"
                )
            res_start = up_indices[0]
            res_end = up_indices[0]

        groups = {
            "enc": layers[:res_start],
            "res": layers[res_start:res_end],
            "dec": layers[res_end:],
        }
        # Verify complete, disjoint parameter coverage on ResnetGenerator
        covered = {id(p) for mods in groups.values() for p in _unique_params(mods)}
        all_ids = {id(p) for p in gen.parameters()}
        if covered != all_ids:
            raise RuntimeError(
                f"Generator partition missed {len(all_ids - covered)} parameter(s)"
            )
        return groups

    # Generic attribute-based fallback for custom generators
    groups = {"enc": [], "res": [], "dec": []}
    for key, aliases in (
        ("enc", ("enc", "encoder")),
        ("res", ("res", "bottleneck", "mid")),
        ("dec", ("dec", "decoder")),
    ):
        for attr in aliases:
            sub = getattr(gen, attr, None)
            if isinstance(sub, nn.Module):
                groups[key] = [sub]
                break
    if not any(groups.values()):
        raise ValueError(
            f"Unsupported generator type {type(gen).__name__}; expected ResnetGenerator or "
            "a module with enc/res/dec attributes"
        )
    return groups


def partition_discriminator_groups(disc: Optional[nn.Module]) -> Dict[str, List[nn.Module]]:
    """Return named discriminator subgroups without exposing permanently frozen foundation backbones."""
    if disc is None:
        return {}
    getter = getattr(disc, "get_named_subgroups", None)
    if callable(getter):
        raw = getter()
        return {str(k).lower(): list(v) for k, v in raw.items() if v}
    return {"d": [disc]}


def build_generator_param_groups(
    gen: nn.Module,
    base_lr: float,
    weight_decay: float = 0.0,
) -> List[Dict[str, Any]]:
    """Create tagged optimizer param groups (``enc``, ``res``, ``dec``) for ``ResnetGenerator``."""
    groups = partition_generator_groups(gen)
    param_groups: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for name in GENERATOR_GROUPS:
        params = [p for p in _unique_params(groups.get(name, ())) if id(p) not in seen]
        for p in params:
            seen.add(id(p))
        if params:
            pg: Dict[str, Any] = {
                "params": params,
                "lr": float(base_lr),
                "group_name": name,
                "lr_mult": 1.0,
            }
            if weight_decay != 0.0:
                pg["weight_decay"] = float(weight_decay)
            param_groups.append(pg)
    return param_groups


def build_discriminator_param_groups(
    disc: nn.Module,
    base_lr: float,
    weight_decay: float = 0.0,
) -> List[Dict[str, Any]]:
    """Create tagged optimizer param groups for PatchGAN, ProjectedDiscriminator, or CombinedDiscriminator."""
    pg_builder = getattr(disc, "param_groups", None)
    if callable(pg_builder):
        groups = pg_builder(float(base_lr))
        if weight_decay != 0.0:
            for pg in groups:
                pg.setdefault("weight_decay", float(weight_decay))
        return groups
    params = list(disc.parameters())
    pg: Dict[str, Any] = {
        "params": params,
        "lr": float(base_lr),
        "group_name": "d",
        "lr_mult": 1.0,
    }
    if weight_decay != 0.0:
        pg["weight_decay"] = float(weight_decay)
    return [pg]


# ----------------------------------------------------------------------------- FreezeSchedule
class FreezeSchedule:
    """Progressive unfreezing + discriminative LR + frozen-BN-eval controller for HE-CUT."""

    def __init__(
        self,
        spec: Optional[str],
        gen: Optional[nn.Module] = None,
        disc: Optional[nn.Module] = None,
    ) -> None:
        resolved_spec = FREEZE_PRESETS.get(str(spec).strip().lower(), spec) if spec is not None else ""
        self.spec: str = "" if resolved_spec is None else str(resolved_spec).strip()
        self.rules: Dict[str, Tuple[StageRule, ...]] = parse_freeze_spec(self.spec)
        self.gen = gen
        self.disc = disc
        self._g_groups: Dict[str, List[nn.Module]] = (
            partition_generator_groups(gen) if gen is not None else {}
        )
        self._d_groups: Dict[str, List[nn.Module]] = (
            partition_discriminator_groups(disc) if disc is not None else {}
        )
        self.last_it: int = -1

    @property
    def is_active(self) -> bool:
        return bool(self.rules)

    def state_at(self, group: str, it: int) -> GroupState:
        """Resolve ``GroupState(frozen, lr_mult)`` for ``group`` at iteration ``it``."""
        g = str(group).strip().lower()
        rules = self.rules.get(g)
        if rules is None and g in ("d_head", "d_patch", "d_proj"):
            # Fall back to umbrella "d" rule if specific D subgroup was not overridden
            rules = self.rules.get("d")
        if rules is None:
            return GroupState(frozen=False, lr_mult=1.0)
        for r in rules:
            if r.matches(it):
                return GroupState(frozen=r.frozen, lr_mult=r.lr_mult)
        return GroupState(frozen=False, lr_mult=1.0)

    def _apply_module_group(self, modules: Sequence[nn.Module], st: GroupState, training: bool) -> None:
        for mod in modules:
            for p in mod.parameters():
                p.requires_grad_(not st.frozen)
                if st.frozen:
                    p.grad = None
            if st.frozen:
                mod.eval()
                for sub in mod.modules():
                    if isinstance(sub, _BatchNorm):
                        sub.eval()
            elif training:
                mod.train()

    def _update_optimizer_lrs(
        self,
        opt: torch.optim.Optimizer,
        it: int,
        base_lr: float,
        default_group: str,
    ) -> None:
        has_named = any("group_name" in pg for pg in opt.param_groups)
        if not has_named and len(opt.param_groups) == 1:
            if default_group == "g" and any(k in self.rules for k in GENERATOR_GROUPS):
                g_states = {self.state_at(k, it) for k in GENERATOR_GROUPS}
                if len(g_states) > 1:
                    raise ValueError(
                        "FreezeSchedule specifies distinct per-group LRs for enc/res/dec, "
                        "but opt_g has a single unnamed param group. Construct opt_g with "
                        "build_generator_param_groups(G, base_lr)."
                    )
                st = next(iter(g_states))
            else:
                st = self.state_at(default_group, it)
            opt.param_groups[0]["lr"] = 0.0 if st.frozen else float(base_lr) * st.lr_mult
            return

        for pg in opt.param_groups:
            gname = str(pg.get("group_name", default_group)).lower()
            if gname == "d_enc" and "d_enc" not in self.rules:
                # Preserve discriminator-managed encoder LR mult (e.g. ProjectedDiscriminator.maybe_unfreeze)
                base_mult = float(pg.get("base_lr_mult", pg.get("lr_mult", 1.0)))
                any_grad = any(p.requires_grad for p in pg["params"])
                pg["lr"] = float(base_lr) * base_mult if any_grad else 0.0
                continue
            st = self.state_at(gname, it)
            pg["lr_mult"] = st.lr_mult
            pg["lr"] = 0.0 if st.frozen else float(base_lr) * st.lr_mult

    def apply(
        self,
        it: int,
        base_lr: float,
        opt_g: Optional[torch.optim.Optimizer] = None,
        opt_d: Optional[torch.optim.Optimizer] = None,
        training: bool = True,
    ) -> Dict[str, GroupState]:
        """Apply freeze flags, BN eval preservation, and per-group LRs for step ``it``.

        Call this *after* ``G.train()`` / ``D.train()`` at the top of each training step so
        frozen groups' BatchNorm layers remain strictly in ``eval()`` mode.
        """
        resolved: Dict[str, GroupState] = {}

        if self.gen is not None:
            for gname in GENERATOR_GROUPS:
                st = self.state_at(gname, it)
                resolved[gname] = st
                self._apply_module_group(self._g_groups.get(gname, ()), st, training=training)

        if self.disc is not None:
            # First let Projected/Combined discriminator apply its own optional block unfreeze
            maybe_unfreeze = getattr(self.disc, "maybe_unfreeze", None)
            if callable(maybe_unfreeze):
                maybe_unfreeze(it, opt_d=opt_d, base_lr=base_lr)

            # Apply schedule rules to discriminator subgroups (never accidentally unfreezing
            # a frozen foundation backbone unless "d_enc" is explicitly scheduled).
            if "d_patch" in self._d_groups or "d_proj" in self._d_groups:
                for sub_name in ("d_patch", "d_proj"):
                    if sub_name in self._d_groups:
                        st = self.state_at(sub_name, it)
                        resolved[sub_name] = st
                        self._apply_module_group(self._d_groups[sub_name], st, training=training)
                resolved["d"] = self.state_at("d", it)
            elif "d_head" in self._d_groups:
                st = self.state_at("d_head", it)
                resolved["d_head"] = st
                resolved["d"] = st
                self._apply_module_group(self._d_groups["d_head"], st, training=training)
            elif "d" in self._d_groups:
                st = self.state_at("d", it)
                resolved["d"] = st
                self._apply_module_group(self._d_groups["d"], st, training=training)

            if "d_enc" in self.rules and "d_enc" in self._d_groups:
                st_enc = self.state_at("d_enc", it)
                resolved["d_enc"] = st_enc
                self._apply_module_group(self._d_groups["d_enc"], st_enc, training=training)

        if opt_g is not None:
            self._update_optimizer_lrs(opt_g, it, base_lr, default_group="g")
        if opt_d is not None:
            self._update_optimizer_lrs(opt_d, it, base_lr, default_group="d")

        self.last_it = int(it)
        return resolved

    def enforce_frozen_eval(self, it: int) -> None:
        """Re-enforce ``.eval()`` on frozen groups (e.g. if ``G.train()`` was called)."""
        if self.gen is not None:
            for gname in GENERATOR_GROUPS:
                if self.state_at(gname, it).frozen:
                    for mod in self._g_groups.get(gname, ()):
                        mod.eval()
        if self.disc is not None:
            for sub_name, mods in self._d_groups.items():
                if sub_name == "d_enc" and "d_enc" not in self.rules:
                    continue
                if self.state_at(sub_name, it).frozen:
                    for mod in mods:
                        mod.eval()

    def has_trainable_g(self, it: int) -> bool:
        if self.gen is None:
            return any(not self.state_at(g, it).frozen for g in GENERATOR_GROUPS)
        return any(
            not self.state_at(g, it).frozen and bool(_unique_params(self._g_groups.get(g, ())))
            for g in GENERATOR_GROUPS
        )

    def has_trainable_d(self, it: int) -> bool:
        if self.disc is None:
            return not self.state_at("d", it).frozen
        for name, mods in self._d_groups.items():
            if name == "d_enc":
                if "d_enc" in self.rules and not self.state_at("d_enc", it).frozen:
                    if _unique_params(mods):
                        return True
                elif any(p.requires_grad for p in _unique_params(mods)):
                    return True
            else:
                if not self.state_at(name, it).frozen and _unique_params(mods):
                    return True
        return False

    def log_dict(self, it: int, base_lr: float) -> Dict[str, float]:
        """Finite float LR metrics for ``log.jsonl``."""
        out: Dict[str, float] = {}
        for g in GENERATOR_GROUPS:
            st = self.state_at(g, it)
            out[f"lr_{g}"] = 0.0 if st.frozen else float(base_lr) * st.lr_mult
        st_d = self.state_at("d", it)
        out["lr_d"] = 0.0 if st_d.frozen else float(base_lr) * st_d.lr_mult
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {"spec": self.spec, "last_it": self.last_it}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "last_it" in state:
            self.last_it = int(state["last_it"])


# ----------------------------------------------------------------------------- partial checkpoint init
@dataclass
class PartialLoadReport:
    """Detailed audit of keys loaded/skipped by ``load_partial_init``."""

    loaded: List[str] = field(default_factory=list)
    skipped_unmapped: List[str] = field(default_factory=list)
    skipped_shape: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = field(default_factory=list)
    skipped_nonfinite: List[str] = field(default_factory=list)
    missing_target: List[str] = field(default_factory=list)
    mapped_pairs: List[Tuple[str, str]] = field(default_factory=list)
    source_key: Optional[str] = None
    num_total_target: int = 0

    @property
    def num_loaded(self) -> int:
        return len(self.loaded)

    def summary(self) -> str:
        return (
            f"loaded={len(self.loaded)}/{self.num_total_target} "
            f"skipped_unmapped={len(self.skipped_unmapped)} "
            f"skipped_shape={len(self.skipped_shape)} "
            f"skipped_nonfinite={len(self.skipped_nonfinite)} "
            f"missing_target={len(self.missing_target)}"
            + (f" source_key={self.source_key!r}" if self.source_key else "")
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_key": self.source_key,
            "num_loaded": self.num_loaded,
            "num_total_target": self.num_total_target,
            "loaded": list(self.loaded),
            "skipped_unmapped": list(self.skipped_unmapped),
            "skipped_shape": [
                {"key": k, "src_shape": list(s), "dst_shape": list(d)}
                for k, s, d in self.skipped_shape
            ],
            "skipped_nonfinite": list(self.skipped_nonfinite),
            "missing_target": list(self.missing_target),
        }


_DEFAULT_STATE_KEYS: Tuple[str, ...] = (
    "G_ema",
    "netG_A",
    "netG",
    "G",
    "generator",
    "model_state_dict",
    "state_dict",
    "model",
    "weights",
)

_DEFAULT_STRIP_PREFIXES: Tuple[str, ...] = (
    "module.",
    "netG_A.",
    "netG.",
    "G_ema.",
    "G.",
    "generator.",
    "net.",
)


def _extract_state_dict(
    ckpt: Union[str, Path, Mapping[str, Any]],
    state_key: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Optional[str]]:
    if isinstance(ckpt, (str, Path)):
        path = Path(ckpt)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        if path.suffix.lower() == ".safetensors":
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise ImportError(
                    "Loading .safetensors checkpoints requires the 'safetensors' package"
                ) from exc
            obj: Any = load_file(str(path), device="cpu")
        else:
            obj = torch.load(path, map_location="cpu", weights_only=False)
    elif isinstance(ckpt, Mapping):
        obj = ckpt
    else:
        raise TypeError(f"Unsupported ckpt type {type(ckpt).__name__}; expected path or Mapping")

    if not isinstance(obj, Mapping):
        raise ValueError(f"Checkpoint root must be a dict/Mapping, got {type(obj).__name__}")

    if state_key is not None:
        if state_key not in obj or not isinstance(obj[state_key], Mapping):
            raise KeyError(
                f"state_key={state_key!r} not found as a Mapping in checkpoint "
                f"(available: {list(obj.keys())[:15]})"
            )
        raw = obj[state_key]
        return {k: v for k, v in raw.items() if isinstance(v, torch.Tensor)}, state_key

    # Already a flat tensor state_dict?
    tensor_vals = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    if tensor_vals and len(tensor_vals) >= len(obj) * 0.5:
        return tensor_vals, None

    for key in _DEFAULT_STATE_KEYS:
        sub = obj.get(key)
        if isinstance(sub, Mapping):
            sub_tensors = {k: v for k, v in sub.items() if isinstance(v, torch.Tensor)}
            if sub_tensors:
                return sub_tensors, key

    raise ValueError(
        f"Could not locate tensor state_dict inside checkpoint keys={list(obj.keys())[:15]}; "
        "pass state_key=... explicitly."
    )


def _strip_known_prefixes(key: str, prefixes: Sequence[str]) -> str:
    cur = key
    changed = True
    while changed:
        changed = False
        for pref in prefixes:
            if cur.startswith(pref):
                cur = cur[len(pref) :]
                changed = True
    return cur


def _build_resnet_auto_remapper(
    target_gen: ResnetGenerator,
    src_keys: Sequence[str],
    strip_prefixes: Sequence[str],
    preset: str = "auto",
) -> Callable[[str], Optional[str]]:
    """Build deterministic key mapper between CUT/CycleGAN/HE-CUT ResNet-9 variants and ``target_gen``."""
    target_sd = target_gen.state_dict()
    tgt_aa = bool(target_gen.antialias)
    tgt_layers = list(target_gen.model)
    tgt_res_indices = [i for i, m in enumerate(tgt_layers) if isinstance(m, ResBlock)]
    tgt_res_start = tgt_res_indices[0] if tgt_res_indices else (12 if tgt_aa else 10)
    tgt_n_blocks = len(tgt_res_indices)
    tgt_dec_start = tgt_res_start + tgt_n_blocks

    # Target canonical slots
    tgt_conv1_idx = 1
    tgt_norm1_idx = 2
    tgt_down1_conv_idx = 5 if tgt_aa else 4
    tgt_down1_norm_idx = 6 if tgt_aa else 5
    tgt_down2_conv_idx = 9 if tgt_aa else 7
    tgt_down2_norm_idx = 10 if tgt_aa else 8
    # Final 7x7 conv is after UpBlock, UpBlock, ReflectionPad2d(3)
    tgt_out_conv_idx = tgt_dec_start + 3

    norm_src_keys = [_strip_known_prefixes(k, strip_prefixes) for k in src_keys]

    # Identify source ResBlock index range first so layout detection uses exact start index
    res_block_pat = re.compile(r"^model\.(\d+)\.(conv_block|body)\.(.+)$")
    src_res_ids = sorted(
        {int(m.group(1)) for k in norm_src_keys if (m := res_block_pat.match(k)) is not None}
    )

    # Detect source ResNet layout from key topology
    is_official_conv_block = any(".conv_block." in k for k in norm_src_keys)
    # Official CUT antialias=True puts Downsample at model.7 and model.11 (ResBlocks start at 12)
    is_official_aa = is_official_conv_block and (
        any(k.startswith("model.7.filt") or k.startswith("model.7.pad") for k in norm_src_keys)
        or (bool(src_res_ids) and src_res_ids[0] == 12)
    )
    # HE-CUT antialias=True puts BlurPool at model.4 and model.8 (ResBlocks start at 12)
    is_he_cut_aa = (not is_official_conv_block) and (
        any(k.startswith("model.4.filt") for k in norm_src_keys)
        or (bool(src_res_ids) and src_res_ids[0] == 12)
    )
    src_res_start = src_res_ids[0] if src_res_ids else (12 if (is_official_aa or is_he_cut_aa) else 10)

    # Identify source final 7x7 conv (last model.<idx>.weight matching 3 out-channels if present)
    conv_w_pat = re.compile(r"^model\.(\d+)\.(weight|bias)$")
    src_tail_indices = sorted(
        {
            int(m.group(1))
            for k in norm_src_keys
            if (m := conv_w_pat.match(k)) is not None and int(m.group(1)) > (src_res_ids[-1] if src_res_ids else src_res_start)
        }
    )
    src_out_conv_idx = src_tail_indices[-1] if src_tail_indices else None

    # Build source->target index map for encoder layers
    if is_official_aa:
        enc_idx_map = {
            1: tgt_conv1_idx,
            2: tgt_norm1_idx,
            4: tgt_down1_conv_idx,
            5: tgt_down1_norm_idx,
            8: tgt_down2_conv_idx,
            9: tgt_down2_norm_idx,
        }
    elif is_he_cut_aa:
        enc_idx_map = {
            1: tgt_conv1_idx,
            2: tgt_norm1_idx,
            4: 4 if tgt_aa else -1,
            5: tgt_down1_conv_idx,
            6: tgt_down1_norm_idx,
            8: 8 if tgt_aa else -1,
            9: tgt_down2_conv_idx,
            10: tgt_down2_norm_idx,
        }
    else:
        # Standard no-antialias CUT / CycleGAN / HE-CUT(antialias=0)
        enc_idx_map = {
            1: tgt_conv1_idx,
            2: tgt_norm1_idx,
            4: tgt_down1_conv_idx,
            5: tgt_down1_norm_idx,
            7: tgt_down2_conv_idx,
            8: tgt_down2_norm_idx,
        }

    # Check if official ResnetBlock had Dropout at conv_block.4 (shifting 2nd conv from 5->6, norm from 6->7)
    has_res_dropout = any(
        ".conv_block.6.weight" in k and any(k.replace(".conv_block.6.", ".conv_block.7.") in norm_src_keys for _ in (0,))
        for k in norm_src_keys
    )

    def _remap(src_key: str) -> Optional[str]:
        stripped = _strip_known_prefixes(src_key, strip_prefixes)
        if preset == "auto" and stripped in target_sd and not is_official_conv_block and (is_he_cut_aa == tgt_aa):
            return stripped

        # 1) ResBlock mapping (conv_block -> body, index shift across antialias variants)
        m = res_block_pat.match(stripped)
        if m:
            s_idx = int(m.group(1))
            rest = m.group(3)
            rel = s_idx - src_res_start
            if 0 <= rel < tgt_n_blocks:
                if has_res_dropout:
                    # conv_block.{1,2,6,7} -> body.{1,2,5,6}
                    if rest.startswith("6."):
                        rest = "5." + rest[2:]
                    elif rest.startswith("7."):
                        rest = "6." + rest[2:]
                cand = f"model.{tgt_res_start + rel}.body.{rest}"
                return cand if cand in target_sd else None
            return None

        # 2) UpBlock mapping for HE-CUT antialias=0 <-> antialias=1
        m_up = re.match(r"^model\.(\d+)\.(conv\..+)$", stripped)
        if m_up and src_res_ids:
            s_idx = int(m_up.group(1))
            rest = m_up.group(2)
            rel = s_idx - (src_res_ids[-1] + 1)
            if rel in (0, 1):
                cand = f"model.{tgt_dec_start + rel}.{rest}"
                return cand if cand in target_sd else None

        # 3) Encoder + final output 7x7 conv mapping
        m_top = re.match(r"^model\.(\d+)\.(.+)$", stripped)
        if m_top:
            s_idx = int(m_top.group(1))
            rest = m_top.group(2)
            if s_idx in enc_idx_map:
                t_idx = enc_idx_map[s_idx]
                if t_idx >= 0:
                    cand = f"model.{t_idx}.{rest}"
                    return cand if cand in target_sd else None
                return None
            if src_out_conv_idx is not None and s_idx == src_out_conv_idx:
                cand = f"model.{tgt_out_conv_idx}.{rest}"
                return cand if cand in target_sd else None

        # 4) Fallback direct match on stripped key
        if stripped in target_sd:
            return stripped
        return None

    return _remap


# Extensible registry for named key-mapping presets (aligned with PRETRAINED_CATALOG.md).
KEY_MAP_PRESETS: Dict[str, str] = {
    "auto": "Auto-detect HE-CUT / official CUT / CycleGAN / direct state_dict",
    "identity": "Exact key names only (no heuristic remapping)",
    "he_cut": "HE-CUT ResnetGenerator checkpoint (supports antialias 0 <-> 1)",
    "cut_official": "Official taesungp/CUT ResNet-9 -> HE-CUT ResnetGenerator",
    "cyclegan_official": "Official junyanz/CycleGAN ResNet-9 -> HE-CUT ResnetGenerator",
    "dvst_resnet": "D-VST / ResNet virtual-staining generator -> HE-CUT ResnetGenerator",
    "dsd_resnet": "DigitalStainingKD (DSD_U/DSD_P) model_body 9 ResBlocks -> HE-CUT ResBlocks",
    "bt_rn50_stem": "Lunit Barlow Twins ResNet-50 conv1 (64x3x7x7) -> HE-CUT conv1 stem (no BN stats)",
}


def load_partial_init(
    model: nn.Module,
    ckpt: Union[str, Path, Mapping[str, Any]],
    key_map: Optional[KeyMap] = None,
    *,
    state_key: Optional[str] = None,
    strip_prefixes: Sequence[str] = _DEFAULT_STRIP_PREFIXES,
) -> PartialLoadReport:
    """Initialise ``model`` partially from ``ckpt`` with strict shape & finiteness checking.

    Args:
        model: Target PyTorch module (e.g. ``ResnetGenerator`` or ``ProjectedDiscriminator``).
        ckpt: Path to ``.pth``/``.pt``/``.torch``/``.safetensors`` file, or loaded dict/state_dict.
        key_map:
            - ``None`` or ``"auto"``: direct + prefix-stripped + ResNet-9 variant auto-remap.
            - ``"identity"``: exact key match only.
            - ``"he_cut"`` / ``"cut_official"`` / ``"cyclegan_official"`` / ``"dvst_resnet"``:
              preset ResNet-9 remappers.
            - ``Mapping[str, str]``: exact key map (``"src": "dst"``) and/or prefix map
              (keys ending in ``"."``, e.g. ``{"encoder.": "model."}``).
            - ``Callable[[str], Optional[str]]``: custom function ``src_key -> dst_key | None``.
        state_key: Optional explicit sub-dict key to unpack (e.g. ``"G_ema"``, ``"netG"``).
        strip_prefixes: Common wrapper prefixes stripped before matching in auto/preset modes.

    Returns:
        ``PartialLoadReport`` detailing loaded, skipped (unmapped / shape / non-finite), and
        still-missing target keys.
    """
    src_sd, used_state_key = _extract_state_dict(ckpt, state_key=state_key)
    target_sd = model.state_dict()
    report = PartialLoadReport(source_key=used_state_key, num_total_target=len(target_sd))

    # Build key-resolution callable
    if key_map is None or (isinstance(key_map, str) and key_map.lower() in ("auto", "he_cut", "cut_official", "cyclegan_official", "dvst_resnet")):
        preset = "auto" if key_map is None else key_map.lower()
        if isinstance(model, ResnetGenerator):
            mapper = _build_resnet_auto_remapper(model, list(src_sd.keys()), strip_prefixes, preset=preset)
        else:
            def mapper(src_k: str) -> Optional[str]:
                if src_k in target_sd:
                    return src_k
                stripped = _strip_known_prefixes(src_k, strip_prefixes)
                return stripped if stripped in target_sd else None
    elif isinstance(key_map, str) and key_map.lower() == "dsd_resnet":
        res_indices = (
            [i for i, m in enumerate(model.model) if isinstance(m, ResBlock)]
            if isinstance(model, ResnetGenerator)
            else []
        )
        res_start = res_indices[0] if res_indices else 12
        n_res = len(res_indices)
        dsd_pat = re.compile(r"^model_body\.(\d+)\.conv_block\.(.+)$")

        def mapper(src_k: str) -> Optional[str]:
            stripped = _strip_known_prefixes(src_k, strip_prefixes)
            m = dsd_pat.match(stripped)
            if m:
                rel = int(m.group(1))
                if 0 <= rel < n_res:
                    cand = f"model.{res_start + rel}.body.{m.group(2)}"
                    return cand if cand in target_sd else None
            return None
    elif isinstance(key_map, str) and key_map.lower() == "bt_rn50_stem":
        def mapper(src_k: str) -> Optional[str]:
            stripped = _strip_known_prefixes(src_k, strip_prefixes)
            if stripped == "conv1.weight" and "model.1.weight" in target_sd:
                return "model.1.weight"
            return None
    elif isinstance(key_map, str) and key_map.lower() == "identity":
        def mapper(src_k: str) -> Optional[str]:
            return src_k if src_k in target_sd else None
    elif isinstance(key_map, str):
        raise ValueError(
            f"Unknown key_map preset {key_map!r}; expected one of {sorted(KEY_MAP_PRESETS)}"
        )
    elif callable(key_map):
        mapper = key_map
    elif isinstance(key_map, Mapping):
        exact_map = {k: v for k, v in key_map.items() if not k.endswith(".")}
        prefix_rules = sorted(
            ((k, v) for k, v in key_map.items() if k.endswith(".")),
            key=lambda kv: -len(kv[0]),
        )

        def mapper(src_k: str) -> Optional[str]:
            if src_k in exact_map:
                return exact_map[src_k]
            stripped = _strip_known_prefixes(src_k, strip_prefixes)
            if stripped in exact_map:
                return exact_map[stripped]
            for sp, dp in prefix_rules:
                if src_k.startswith(sp):
                    return dp + src_k[len(sp) :]
                if stripped.startswith(sp):
                    return dp + stripped[len(sp) :]
            if src_k in target_sd:
                return src_k
            if stripped in target_sd:
                return stripped
            return None
    else:
        raise TypeError(f"Unsupported key_map type: {type(key_map).__name__}")

    to_load: Dict[str, torch.Tensor] = {}
    for src_k, src_t in src_sd.items():
        dst_k = mapper(src_k)
        if dst_k is None or dst_k not in target_sd:
            report.skipped_unmapped.append(src_k)
            continue
        dst_t = target_sd[dst_k]
        if tuple(src_t.shape) != tuple(dst_t.shape):
            report.skipped_shape.append((dst_k, tuple(src_t.shape), tuple(dst_t.shape)))
            continue
        if src_t.is_floating_point() and not bool(torch.isfinite(src_t).all().item()):
            report.skipped_nonfinite.append(dst_k)
            continue
        to_load[dst_k] = src_t.detach().to(device=dst_t.device, dtype=dst_t.dtype)
        report.loaded.append(dst_k)
        report.mapped_pairs.append((src_k, dst_k))

    if to_load:
        with torch.no_grad():
            model.load_state_dict(to_load, strict=False)

    loaded_set = set(report.loaded)
    report.missing_target = [k for k in target_sd.keys() if k not in loaded_set]
    return report

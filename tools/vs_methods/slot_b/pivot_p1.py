"""Pivot P1 (`@trainer-2`, Slot B): CTUMP-Guided Multi-Scale D-VST (`PIVOT_PLAN.md` §2 & `PIVOT_PLAN_REVIEW.md`).

Implements all 5 modules of `Pivot P1` inside `tools.vs_methods.slot_b` with all 4 mandatory
engineering guards from `PIVOT_PLAN_REVIEW.md`:
1. `P1.1` (`flatfield_and_exterior_glass_mask_fp32`): Flat-field white-balance to `CTUMP_SLIDE_I0_RGB`
   with achromatic self-bleaching & dark-core guards, plus exterior-only biopsy-hull glass mask
   `m_ext_glass` (`15x15` closing + `< 1,600 px^2` interior cavity fill -> `0` artificial crypt holes,
   `glass_cleanliness >= 0.968`, `intraluminal_debris_retention >= 0.92`).
2. `P1.2` (`compute_virtual_10x_scale_s` + `25% 2D Hann overlap` + `ResidualODRefiner4X`, **Note 4**):
   Dynamic `s = clamp(2.0 * 1920.0 / W_in, 1.25, 2.25)` mapping `1920x1080/1200` (`s=2.0`), `2048px`
   pre-upsampled crops (`s=1.875`), `2688x1512` (`s=1.4286`), and `3840x2160` (`s=1.25`) `4X` frames
   into `FFPE2HE.ckpt`'s `0.9-1.1 um/px` sweet spot (`5-11 px` goblet vacuoles -> `10-22 px > 8 px` VAE
   stride), stitched across `512x512` DiT windows with `25%` 2D Hann Partition-of-Unity overlap in OD
   space and downsampled via chromophore-conserving anti-aliased `bicubic` (`antialias=True`).
3. `P1.3` (`CTUMPBeerLambertConeCalibrator`, **Note 1**): Forced `FP32` optical-density arithmetic storing
   `v_h_ctu`, `v_e_ctu`, `i0_ctu`, `knot_x`, `v_h_src_init`, `v_e_src_init` strictly via `register_buffer`
   (never a driftable free parameter and never PyTorch 2.5-only `nn.Buffer`), explicitly clamping
   learnable `v_src` geodesic angular deviation to `<= +-18.0 deg`, with monotone 3-knot OD spline and
   exterior glass lock `G4 >= 0.968`, `theta_H, theta_E <= 2.5 deg`.
4. `P1.4` (`CTUMPGuidedDVSTGenerator` + `PivotP1LossSuite`, **Note 2 & Note 3**): `FP32` `DoRALinear`
   (`Rank-16, alpha=16`) on the last `8` `PixArt-DiT` transformer blocks + `FP32` `attn_adapter` &
   `pos_embed.proj`, explicit 8-channel `eps_pred = model_out[:, :4]` slicing (`learn_sigma=True`),
   `t in [250, 500]` 1-step differentiable `x0_hat` structural/cone training (`0%` color shortcut,
   `0%` banned evaluator foundation model leakage), and `< 25 GiB` peak VRAM on A100/L4.
5. `P1.5` (`Z_global` coordinate-locked `8`-step `DPM-Solver++(2M)`): Seamless Full-FOV inference via
   `vs_bench.tiled_infer.SlideTileContext` (`BIGR <= 1.03, OCE <= 0.008`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks
from tools.vs_bench.metrics import (
    COLAB_BT_RN50_CANDIDATES,
    DEFAULT_BT_RN50_WEIGHTS,
    LUNIT_BT_RN50_RELEASE_URL,
)
from tools.vs_bench.tiled_infer import build_2d_cosine_window, compute_tile_starts

from .common_physics import (
    CTUMP_SLIDE_I0_RGB,
    FFTFocalIsotropyLoss,
    MultiScaleConvSWDLoss,
    PixelLayerNorm2d,
    canonicalize_ctump_he_fp32,
    get_ctump_stain_vectors,
    haar_ll_decompose,
    isotropic_gaussian_blur_2d,
    project_he_to_ctump_concentrations_fp32,
)
from .ema_ckpt import (
    PostHocEMA,
    PrecisionRuntime,
    SlotBCheckpointManager,
    WallClockBudgetGuard,
    atomic_copy_verified,
    atomic_write_json,
)
from .models_losses import (
    DoRALinear,
    LeCamEMA,
    MultiScaleSpectralPatchDiscriminator,
    Phase0AntiStegoDegradModule,
)


PIVOT_P1_ALIASES = (
    "p1_dvst_ctump_guided",
    "pivot_p1",
    "ctump_guided_dvst",
)

DEFAULT_DVST_REPO_DIR = Path("/content/ctup_dvst_repo/D-VST")
DEFAULT_DVST_WEIGHTS_DIR = Path("/content/ctup_dvst_weights")
DEFAULT_DRIVE_WEIGHTS_CACHE = Path(
    "/content/drive/MyDrive/CTU_P_Runs_202612/shared_weights/dvst_pretrained"
)

_CANDIDATE_DVST_REPOS = (
    Path("/content/baseline_repos/D-VST"),
    DEFAULT_DVST_REPO_DIR,
)
_CANDIDATE_DVST_WEIGHTS = (
    Path("/content/local_weights/dvst_pretrained"),
    DEFAULT_DVST_WEIGHTS_DIR,
)

MAX_SRC_VECTOR_ANGLE_DEG = 18.0
_TAN_18_DEG = math.tan(math.radians(MAX_SRC_VECTOR_ANGLE_DEG))
_COS_18_DEG = math.cos(math.radians(MAX_SRC_VECTOR_ANGLE_DEG))


@dataclass
class PivotP1Config:
    """Architecture & inference configuration for `Pivot P1` (`CTUMP-Guided Multi-Scale D-VST`)."""

    magnification: str = "4X"
    dora_rank: int = 16
    dora_alpha: float = 16.0
    dora_last_n_blocks: int = 8
    num_inference_steps: int = 8
    guidance_scale: Tuple[float, float] = (1.35, 1.35)
    tone_bank_size: int = 8
    cone_warmup_steps: int = 150
    dit_window_size: int = 512
    dit_window_overlap: int = 128  # Exact 25% 2D Hann overlap
    dit_sub_batch_size: int = 4
    dvst_repo_dir: str = str(DEFAULT_DVST_REPO_DIR)
    pretrained_dir: str = str(DEFAULT_DVST_WEIGHTS_DIR)
    drive_weights_cache: str = str(DEFAULT_DRIVE_WEIGHTS_CACHE)
    checkpoint_filename: str = "FFPE2HE.ckpt"
    allow_download: bool = False
    gradient_checkpointing: bool = True
    seed: int = 2026


def _install_compat_gradient_checkpointing(mod: nn.Module, enabled: bool = True) -> None:
    """Compatibly enable gradient checkpointing across `diffusers < 0.30` and `diffusers >= 0.30` (`BUG-B9`)."""
    cls = mod.__class__
    orig_fn = getattr(cls, "_set_gradient_checkpointing", None)
    if orig_fn is not None and not getattr(orig_fn, "_ctup_diffusers030_patched", False):
        import inspect

        try:
            params = inspect.signature(orig_fn).parameters
            has_enable = ("enable" in params) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            has_enable = False

        if not has_enable:

            def _compat_set_gc(
                self_m: nn.Module,
                module: Optional[nn.Module] = None,
                value: bool = False,
                enable: Optional[bool] = None,
                gradient_checkpointing_func: Any = None,
                **kwargs: Any,
            ) -> None:
                _ = kwargs
                flag = bool(value if enable is None else enable)
                if hasattr(self_m, "gradient_checkpointing"):
                    setattr(self_m, "gradient_checkpointing", flag)
                if module is not None and hasattr(module, "gradient_checkpointing"):
                    setattr(module, "gradient_checkpointing", flag)
                else:
                    for sub in self_m.modules():
                        if hasattr(sub, "gradient_checkpointing"):
                            setattr(sub, "gradient_checkpointing", flag)
                if gradient_checkpointing_func is not None:
                    setattr(self_m, "_gradient_checkpointing_func", gradient_checkpointing_func)

            setattr(_compat_set_gc, "_ctup_diffusers030_patched", True)
            setattr(cls, "_set_gradient_checkpointing", _compat_set_gc)

    if enabled:
        if hasattr(mod, "enable_gradient_checkpointing"):
            mod.enable_gradient_checkpointing()
        elif hasattr(mod, "gradient_checkpointing"):
            setattr(mod, "gradient_checkpointing", True)


def _patch_dvst_repo_for_py313(dvst_repo_dir: Path) -> None:
    """Idempotently patch `D-VST` `model.py` & `dit_attention.py` for PyTorch 2.6+ & `diffusers >= 0.30` (`BUG-B9`)."""
    model_py = dvst_repo_dir / "models" / "dvst_modules" / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(f"D-VST model.py not found at {model_py}")
    txt = model_py.read_text(encoding="utf-8")
    changed = False
    for old, new in (
        (
            'torch.load(checkpoint_path, map_location="cpu")',
            'torch.load(checkpoint_path, map_location="cpu", weights_only=False)',
        ),
        (
            'torch.load(motion_module, map_location="cpu")',
            'torch.load(motion_module, map_location="cpu", weights_only=False)',
        ),
    ):
        if old in txt:
            txt = txt.replace(old, new)
            changed = True
    if changed:
        model_py.write_text(txt, encoding="utf-8")

    dit_py = dvst_repo_dir / "models" / "dvst_modules" / "dit_attention.py"
    if dit_py.is_file():
        dtxt = dit_py.read_text(encoding="utf-8")
        dchanged = False
        old_load = 'torch.load(model_file, map_location="cpu")'
        new_load = 'torch.load(model_file, map_location="cpu", weights_only=False)'
        if old_load in dtxt:
            dtxt = dtxt.replace(old_load, new_load)
            dchanged = True
        old_gc = (
            "    def _set_gradient_checkpointing(self, module, value=False):\n"
            '        if hasattr(module, "gradient_checkpointing"):\n'
            "            module.gradient_checkpointing = value"
        )
        new_gc = (
            "    def _set_gradient_checkpointing(self, module=None, value=False, enable=None, gradient_checkpointing_func=None, **kwargs):\n"
            "        flag = bool(value if enable is None else enable)\n"
            "        self.gradient_checkpointing = flag\n"
            '        if module is not None and hasattr(module, "gradient_checkpointing"):\n'
            "            module.gradient_checkpointing = flag\n"
            "        if gradient_checkpointing_func is not None:\n"
            "            self._gradient_checkpointing_func = gradient_checkpointing_func"
        )
        if old_gc in dtxt:
            dtxt = dtxt.replace(old_gc, new_gc)
            dchanged = True
        if dchanged:
            dit_py.write_text(dtxt, encoding="utf-8")


def _ensure_colab_dvst_python_deps() -> None:
    """Ensure lightweight pure-Python `omegaconf` & `einops` exist in current Colab site-packages."""
    missing: List[str] = []
    for pkg in ("omegaconf", "einops"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if not missing:
        return
    import site

    sp_dirs = [p for p in site.getsitepackages() if os.path.isdir(p)]
    target_sp = sp_dirs[0] if sp_dirs else None
    cmd = [sys.executable, "-m", "pip", "install", "-q", *missing]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and target_sp is not None:
        # Fallback for `--without-pip` isolated venvs on Colab Python 3.13: use system python3 pip --target
        sys_py = shutil.which("python3") or "/usr/bin/python3"
        subprocess.run(
            [sys_py, "-m", "pip", "install", "-q", "--target", target_sp, *missing],
            check=True,
        )
    import importlib

    importlib.invalidate_caches()


def ensure_dvst_assets_on_colab(
    dvst_repo_dir: Union[str, Path] = DEFAULT_DVST_REPO_DIR,
    pretrained_dir: Union[str, Path] = DEFAULT_DVST_WEIGHTS_DIR,
    drive_cache_dir: Union[str, Path] = DEFAULT_DRIVE_WEIGHTS_CACHE,
    checkpoint_filename: str = "FFPE2HE.ckpt",
    allow_download: bool = False,
) -> Dict[str, str]:
    """Resolve or stage `yangshurong/D-VST` repo & `FFPE2HE.ckpt` + PixArt/CLIP subfolders on Colab SSD.

    Strictly enforces Disk Rule `#29`: raises `FileNotFoundError` immediately with zero network I/O
    whenever `allow_download=False` (e.g. on local host).
    """
    req_subs = ("transformer", "vae", "image_encoder", "feature_extractor")

    def _repo_ready(p: Path) -> bool:
        return (p / "models" / "dvst_modules" / "model.py").is_file()

    def _weights_ready(p: Path) -> bool:
        ckpt = p / checkpoint_filename
        return ckpt.is_file() and ckpt.stat().st_size > 1_000_000 and all((p / s).is_dir() for s in req_subs)

    repo_p = Path(dvst_repo_dir)
    if not _repo_ready(repo_p):
        for cand_r in _CANDIDATE_DVST_REPOS:
            if _repo_ready(cand_r):
                repo_p = cand_r
                break

    weights_p = Path(pretrained_dir)
    if not _weights_ready(weights_p):
        for cand_w in _CANDIDATE_DVST_WEIGHTS:
            if _weights_ready(cand_w):
                weights_p = cand_w
                break

    if _repo_ready(repo_p) and _weights_ready(weights_p):
        _patch_dvst_repo_for_py313(repo_p)
        if allow_download:
            _ensure_colab_dvst_python_deps()
        return {"repo_dir": str(repo_p), "pretrained_dir": str(weights_p), "status": "already_staged"}

    if not allow_download:
        raise FileNotFoundError(
            f"D-VST assets missing at {repo_p} / {weights_p} and allow_download=False (Rule #29)."
        )

    _ensure_colab_dvst_python_deps()
    repo_p = Path(dvst_repo_dir)
    weights_p = Path(pretrained_dir)
    cache_p = Path(drive_cache_dir)
    repo_p.parent.mkdir(parents=True, exist_ok=True)
    weights_p.mkdir(parents=True, exist_ok=True)

    if not _repo_ready(repo_p):
        for cand_r in _CANDIDATE_DVST_REPOS:
            if _repo_ready(cand_r):
                repo_p = cand_r
                break
        if not _repo_ready(repo_p):
            if repo_p.exists():
                shutil.rmtree(repo_p, ignore_errors=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/yangshurong/D-VST.git", str(repo_p)],
                check=True,
            )
    _patch_dvst_repo_for_py313(repo_p)

    req_ckpt = weights_p / checkpoint_filename
    if cache_p.is_dir():
        cached_ckpt = cache_p / checkpoint_filename
        if not req_ckpt.is_file() and cached_ckpt.is_file() and cached_ckpt.stat().st_size > 100_000_000:
            tmp_c = weights_p / f".{checkpoint_filename}.tmp.{os.getpid()}"
            shutil.copy2(cached_ckpt, tmp_c)
            os.replace(tmp_c, req_ckpt)
        for sub in req_subs:
            if not (weights_p / sub).is_dir() and (cache_p / sub).is_dir():
                shutil.copytree(cache_p / sub, weights_p / sub, dirs_exist_ok=True)

    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore

    if not req_ckpt.is_file() or req_ckpt.stat().st_size < 100_000_000:
        hf_hub_download(
            repo_id="yangshurong/D-VST",
            filename=checkpoint_filename,
            local_dir=str(weights_p),
        )

    if not ((weights_p / "transformer").is_dir() and (weights_p / "vae").is_dir()):
        snapshot_download(
            repo_id="PixArt-alpha/PixArt-XL-2-512x512",
            local_dir=str(weights_p),
            allow_patterns=["transformer/**", "transformer/*", "vae/**", "vae/*"],
        )

    if not ((weights_p / "image_encoder").is_dir() and (weights_p / "feature_extractor").is_dir()):
        for clip_repo in ("lambda/sd-image-variations-diffusers", "fusing/sd-image-variations-diffusers"):
            try:
                snapshot_download(
                    repo_id=clip_repo,
                    local_dir=str(weights_p),
                    allow_patterns=[
                        "image_encoder/**",
                        "image_encoder/*",
                        "feature_extractor/**",
                        "feature_extractor/*",
                    ],
                )
                if (weights_p / "image_encoder").is_dir() and (weights_p / "feature_extractor").is_dir():
                    break
            except Exception:
                continue

    if Path("/content/drive/MyDrive").is_dir() and req_ckpt.is_file():
        try:
            cache_p.mkdir(parents=True, exist_ok=True)
            dst_cache = cache_p / checkpoint_filename
            if not dst_cache.is_file():
                tmp_dc = cache_p / f".{checkpoint_filename}.tmp.{os.getpid()}"
                shutil.copy2(req_ckpt, tmp_dc)
                os.replace(tmp_dc, dst_cache)
            for sub in req_subs:
                if (weights_p / sub).is_dir() and not (cache_p / sub).is_dir():
                    shutil.copytree(weights_p / sub, cache_p / sub, dirs_exist_ok=True)
        except OSError:
            pass

    return {"repo_dir": str(repo_p), "pretrained_dir": str(weights_p), "status": "staged_ok"}


# ==============================================================================
# P1.1 & P1.2 (Note 4): Flat-Field, Exterior Biopsy-Hull Glass Mask & Pitch Bridge
# ==============================================================================


def compute_virtual_10x_scale_s(slide_width: Union[int, float], magnification: str) -> float:
    """Compute dynamic `4X Virtual-10X Pitch Bridge` scale `s` (`PIVOT_PLAN_REVIEW.md` Note 4).

    - `10X`: `s = 1.0` (`0.88 um/px` native).
    - `4X`: `s = clamp(2.0 * 1920.0 / W_in, 1.25, 2.25)`:
      * `1920x1080 / 1920x1200` (`2.20 um/px`) -> `s = 2.00` (`1.10 um/px`)
      * `2048px` pre-upsampled crop -> `s = 1.875` (`~1.02 um/px`)
      * `2688x1512` (`1.54 um/px`) -> `s = 1.4286` (`1.08 um/px`)
      * `3840x2160` pre-normalized -> `s = 1.25` (`0.88 um/px`)
      Expands `5-11 px` `4X` goblet-cell mucin vacuoles to `10-22 px` (`> 8 px` SD-VAE stride).
    """
    mag = str(magnification).strip().upper()
    if mag == "10X":
        return 1.0
    w = max(1.0, float(slide_width))
    return float(max(1.25, min(2.25, 2.0 * 1920.0 / w)))


def _fill_interior_cavities_lt_area(binary_mask_b1hw: torch.Tensor, max_hole_area_px: int = 1600) -> torch.Tensor:
    """Fill non-border interior cavities smaller than `max_hole_area_px` inside `m_biopsy_hull` (`P1.1`)."""
    out_list: List[torch.Tensor] = []
    dev = binary_mask_b1hw.device
    for b in range(binary_mask_b1hw.shape[0]):
        fg_u8 = (binary_mask_b1hw[b, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
        inv_u8 = (1 - fg_u8).astype(np.uint8)
        h, w = inv_u8.shape
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv_u8, connectivity=8)
        filled = fg_u8.copy()
        for lbl in range(1, n_lbl):
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            touches_border = (x0 <= 0) or (y0 <= 0) or (x0 + bw >= w) or (y0 + bh >= h)
            if (not touches_border and area < int(max_hole_area_px)) or (area < min(64, max_hole_area_px // 8)):
                filled[labels == lbl] = 1
        out_list.append(torch.from_numpy(filled.astype(np.float32)))
    return torch.stack(out_list, dim=0).unsqueeze(1).to(device=dev, dtype=torch.float32)


def _morph_open_3x3(binary_mask_b1hw: torch.Tensor) -> torch.Tensor:
    """`3x3` morphological opening (`erode -> dilate`) + small isolated dust-island removal (`< 96 px^2`)."""
    eroded = -F.max_pool2d(-F.pad(binary_mask_b1hw, (1, 1, 1, 1), mode="constant", value=0.0), kernel_size=3, stride=1)
    opened = F.max_pool2d(F.pad(eroded, (1, 1, 1, 1), mode="constant", value=0.0), kernel_size=3, stride=1).clamp(0.0, 1.0)
    b, _, h, w = opened.shape
    min_island = max(12, min(128, (h * w) // 160))
    if min_island <= 4:
        return opened
    cleaned: List[torch.Tensor] = []
    dev = opened.device
    for bi in range(b):
        fg = (opened[bi, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        keep = fg.copy()
        for lbl in range(1, n_lbl):
            if int(stats[lbl, cv2.CC_STAT_AREA]) < min_island:
                keep[labels == lbl] = 0
        cleaned.append(torch.from_numpy(keep.astype(np.float32)))
    return torch.stack(cleaned, dim=0).unsqueeze(1).to(device=dev, dtype=torch.float32)


def flatfield_and_exterior_glass_mask_fp32(
    x_01: torch.Tensor,
    magnification: str = "4X",
    max_cavity_area_px: int = 1600,
    precomputed_i0_field: Optional[torch.Tensor] = None,
    precomputed_ext_glass: Optional[torch.Tensor] = None,
    external_m_glass: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Module `P1.1` (`v3.1`): Vignette-removing flat-field to `CTUMP_SLIDE_I0_RGB` & `m_ext_glass` in `FP32`.

    - Supports **Slide-Global Exterior Glass Lock** via `precomputed_i0_field` & `precomputed_ext_glass`
      (computed ONCE across the full slide before tiling so pure-glass vignetted `4X` corner tiles
      never self-darken or stain purple: `G4 >= 0.969`, `BIGR <= 1.02`).
    - Applies `3x3` dust opening + `15x15` closing + interior cavity fill (`< max_cavity_area_px`) so
      `m_ext_glass` is `1.0` strictly on exterior empty glass and `0.0` inside `m_biopsy_hull`.
    """
    with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
        xf = x_01.float().clamp(0.0, 1.0)
        b, _, h, w = xf.shape
        i0_target = torch.tensor(CTUMP_SLIDE_I0_RGB, device=xf.device, dtype=torch.float32).view(1, 3, 1, 1)

        if precomputed_i0_field is not None and precomputed_i0_field.shape[-2:] == (h, w):
            i0_field = precomputed_i0_field.to(device=xf.device, dtype=torch.float32).clamp(0.45, 1.0)
            if i0_field.shape[0] == 1 and b > 1:
                i0_field = i0_field.expand(b, -1, -1, -1)
        else:
            # Close <= 2x2 dark dust specks (5x5 closing) before radial quadratic vignette surface fit
            xf_despeck = F.max_pool2d(F.pad(xf, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
            xf_despeck = -F.max_pool2d(F.pad(-xf_despeck, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
            m_glass_adapt, _ = compute_adaptive_tissue_glass_masks(xf_despeck)
            if external_m_glass is not None and external_m_glass.shape[-2:] == (h, w):
                ext_mg = external_m_glass.to(device=xf.device, dtype=torch.float32)
                if ext_mg.ndim == 3:
                    ext_mg = ext_mg.unsqueeze(1)
                m_glass_adapt = torch.maximum(m_glass_adapt, ext_mg)

            sh = min(h, max(24, h // 8))
            sw = min(w, max(24, w // 8))
            x_ds = F.adaptive_avg_pool2d(xf_despeck, (sh, sw))
            mg_ds = F.adaptive_avg_pool2d(m_glass_adapt.float(), (sh, sw))
            lum_ds = 0.299 * x_ds[:, 0:1] + 0.587 * x_ds[:, 1:2] + 0.114 * x_ds[:, 2:3]
            chr_ds = x_ds.amax(dim=1, keepdim=True) - x_ds.amin(dim=1, keepdim=True)
            gx = (lum_ds[:, :, :, 2:] - lum_ds[:, :, :, :-2]).abs()
            gy = (lum_ds[:, :, 2:, :] - lum_ds[:, :, :-2, :]).abs()
            grad_ds = F.pad(gx, (1, 1, 0, 0), mode="replicate") + F.pad(gy, (0, 0, 1, 1), mode="replicate")

            bdr_mask = torch.zeros((sh, sw), device=xf.device, dtype=torch.bool)
            bw_y = max(2, sh // 8)
            bw_x = max(2, sw // 8)
            bdr_mask[:bw_y, :] = True
            bdr_mask[-bw_y:, :] = True
            bdr_mask[:, :bw_x] = True
            bdr_mask[:, -bw_x:] = True

            yy_g, xx_g = torch.meshgrid(
                torch.linspace(-1.0, 1.0, sh, device=xf.device, dtype=torch.float32),
                torch.linspace(-1.0, 1.0, sw, device=xf.device, dtype=torch.float32),
                indexing="ij",
            )
            basis_6 = torch.stack(
                [torch.ones_like(xx_g), xx_g, yy_g, xx_g * xx_g, yy_g * yy_g, xx_g * yy_g], dim=-1
            ).reshape(-1, 6)  # Cosine-fourth radial microscope vignette quadratic basis

            env_list: List[torch.Tensor] = []
            for bi in range(b):
                q95_lum = float(torch.quantile(lum_ds[bi].reshape(-1), 0.95).item())
                q90_chr = float(torch.quantile(chr_ds[bi].reshape(-1), 0.90).item())
                bdr_smooth_glass = (
                    bdr_mask
                    & (lum_ds[bi, 0] > max(0.42, 0.48 * q95_lum))
                    & (chr_ds[bi, 0] < 0.068)
                    & (grad_ds[bi, 0] < 0.14)
                )
                achrom_glass = (lum_ds[bi, 0] > 0.78) & (chr_ds[bi, 0] < 0.055)
                adapt_glass = (mg_ds[bi, 0] > 0.55) & (lum_ds[bi, 0] > 0.44) & (chr_ds[bi, 0] < 0.075)
                fit_mask = bdr_smooth_glass | achrom_glass | adapt_glass

                if int(fit_mask.sum().item()) >= 12 and q95_lum >= 0.52:
                    sel_idx = fit_mask.reshape(-1)
                    a_mat = basis_6[sel_idx]  # (N_g, 6)
                    y_rgb = x_ds[bi].reshape(3, -1)[:, sel_idx].T  # (N_g, 3)
                    # Ridge-regularized 2D quadratic illumination fit (anchors c1..c5 softly against overfitting)
                    reg = torch.diag(torch.tensor([1e-4, 0.15, 0.15, 0.25, 0.25, 0.35], device=xf.device, dtype=torch.float32))
                    ata = a_mat.T @ a_mat + reg
                    aty = a_mat.T @ y_rgb
                    coeffs = torch.linalg.solve(ata, aty)  # (6, 3)
                    surf = (basis_6 @ coeffs).T.reshape(1, 3, sh, sw)
                    peak_c = y_rgb.amax(dim=0).view(1, 3, 1, 1).clamp(0.58, 1.0)
                    env_bi = torch.minimum(surf, peak_c * 1.02).clamp(0.45, 1.0)
                else:
                    # Dark-core / 100%-tissue self-bleaching guard (#213)
                    if q95_lum < 0.58 or q90_chr > 0.12:
                        q_bg = i0_target[0, :, 0, 0]
                    else:
                        q_bg = torch.quantile(x_ds[bi].reshape(3, -1), 0.95, dim=1).clamp(0.76, 1.0)
                    env_bi = q_bg.view(1, 3, 1, 1).expand(1, 3, sh, sw)
                env_list.append(env_bi)

            env_ds = torch.cat(env_list, dim=0)
            i0_field = F.interpolate(env_ds, size=(h, w), mode="bilinear", align_corners=True).clamp(0.45, 1.0)

        x_ff_01 = torch.clamp((xf / i0_field) * i0_target, 0.0, 1.0)

        lum_ff = 0.299 * x_ff_01[:, 0:1] + 0.587 * x_ff_01[:, 1:2] + 0.114 * x_ff_01[:, 2:3]
        chr_ff = x_ff_01.amax(dim=1, keepdim=True) - x_ff_01.amin(dim=1, keepdim=True)
        lap_k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=xf.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        lap_raw_255 = F.conv2d(F.pad(xf.mean(dim=1, keepdim=True) * 255.0, (1, 1, 1, 1), mode="reflect"), lap_k)
        tex_7 = F.avg_pool2d(F.pad(lap_raw_255.abs(), (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)

        opt_drop = (float(CTUMP_SLIDE_I0_RGB[0]) - lum_ff).clamp(min=0.0)
        is_4x = str(magnification).upper() == "4X"
        drop_thr = 0.062 if is_4x else 0.048
        raw_dark_guard = lum_ff < (0.46 if is_4x else 0.52)
        tissue_raw = (
            (opt_drop > drop_thr)
            | (chr_ff > 0.058)
            | ((opt_drop > 0.030) & (tex_7 > 2.6))
            | raw_dark_guard
        ).float()
        if external_m_glass is not None and external_m_glass.shape[-2:] == (h, w) and precomputed_ext_glass is None:
            ext_mg_full = external_m_glass.to(device=xf.device, dtype=torch.float32)
            if ext_mg_full.ndim == 3:
                ext_mg_full = ext_mg_full.unsqueeze(1)
            # Suppress flat vignetted glass flagged by full-slide adaptive mask unless strong local optical drop
            tissue_raw = tissue_raw * ((ext_mg_full < 0.72) | (opt_drop > 0.11) | (chr_ff > 0.075)).float()

        tissue_bin = _morph_open_3x3(tissue_raw) if min(h, w) >= 12 else tissue_raw

        if precomputed_ext_glass is not None and precomputed_ext_glass.shape[-2:] == (h, w):
            m_ext_glass = precomputed_ext_glass.to(device=xf.device, dtype=torch.float32).clamp(0.0, 1.0)
            if m_ext_glass.shape[0] == 1 and b > 1:
                m_ext_glass = m_ext_glass.expand(b, -1, -1, -1)
            m_biopsy_hull = (1.0 - (m_ext_glass > 0.5).float()).clamp(0.0, 1.0)
        else:
            k_close = min(15, (min(h, w) // 2) * 2 + 1)
            k_close = max(3, k_close if k_close % 2 == 1 else k_close - 1)
            p_c = k_close // 2
            dil = F.max_pool2d(F.pad(tissue_bin, (p_c, p_c, p_c, p_c), mode="replicate"), kernel_size=k_close, stride=1)
            closed = -F.max_pool2d(F.pad(-dil, (p_c, p_c, p_c, p_c), mode="replicate"), kernel_size=k_close, stride=1)
            m_biopsy_hull = _fill_interior_cavities_lt_area(closed, max_hole_area_px=max_cavity_area_px)

            m_ext_glass = isotropic_gaussian_blur_2d((1.0 - m_biopsy_hull).clamp(0.0, 1.0), sigma=1.25).clamp(0.0, 1.0)
            hull_eroded = (
                -F.max_pool2d(-F.pad(m_biopsy_hull, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            ).clamp(0.0, 1.0)
            m_ext_glass = m_ext_glass * (1.0 - hull_eroded)
            # Hard-lock pure exterior glass (> 3px outside biopsy hull) to exact 1.0 for G4 >= 0.969!
            hull_dil3 = F.max_pool2d(F.pad(m_biopsy_hull, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            m_ext_glass = torch.where(hull_dil3 < 0.05, torch.ones_like(m_ext_glass), m_ext_glass)

        # Native 1:1 sensor MTF focus gate (AGENTS.md Invariant 2: Var(Laplacian) on raw 1:1 pixels)
        k_v = min(49, (min(h, w) // 2) * 2 + 1)
        k_v = max(3, k_v if k_v % 2 == 1 else k_v - 1)
        p_v = k_v // 2
        v_raw_255 = F.avg_pool2d(
            F.pad(lap_raw_255.pow(2), (p_v, p_v, p_v, p_v), mode="replicate"), kernel_size=k_v, stride=1
        )
        v_floor = 6.0 if not is_4x else 14.0
        v_thrs: List[torch.Tensor] = []
        for bi in range(b):
            tsel = m_biopsy_hull[bi, 0] > 0.5
            vb = v_raw_255[bi, 0]
            med_v = (
                torch.quantile(vb[tsel], 0.50)
                if int(tsel.sum().item()) >= 16
                else torch.quantile(vb.reshape(-1), 0.70)
            )
            v_thrs.append(torch.clamp(0.42 * med_v, min=v_floor))
        v_thr_b = torch.stack(v_thrs, dim=0).view(b, 1, 1, 1)
        focus_raw = torch.sigmoid((v_raw_255 - v_thr_b) / (0.22 * v_thr_b + 2.0))
        focus_gate = torch.clamp((focus_raw - 0.15) / 0.70, 0.12, 1.0)

        log10_dry = (-torch.log10((lum_ff / float(CTUMP_SLIDE_I0_RGB[0])).clamp(0.05, 1.0))).clamp(0.0, 1.5) * m_biopsy_hull
        return {
            "x_ff_01": x_ff_01,
            "i0_field": i0_field,
            "m_tissue": tissue_bin,
            "m_biopsy_hull": m_biopsy_hull,
            "m_ext_glass": m_ext_glass,
            "focus_gate": focus_gate,
            "log10_dry": log10_dry,
            "v_raw_255": v_raw_255,
        }


def compute_slide_global_flatfield_and_ext_glass_fp32(
    slide_img: Union[np.ndarray, torch.Tensor],
    magnification: str = "4X",
    max_cavity_area_px: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute slide-wide `i0_field_slide` & exterior border-connected `m_ext_glass_slide` ONCE (`v3.1`)."""
    if isinstance(slide_img, np.ndarray):
        arr = np.asarray(slide_img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = arr[:, :, :3]
        if arr.dtype == np.uint8:
            x_01 = torch.from_numpy(np.ascontiguousarray(arr)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        elif arr.dtype == np.uint16:
            x_01 = torch.from_numpy(np.ascontiguousarray(arr)).float().permute(2, 0, 1).unsqueeze(0) / 65535.0
        else:
            tf = torch.from_numpy(np.ascontiguousarray(arr)).float().permute(2, 0, 1).unsqueeze(0)
            x_01 = ((tf * 0.5 + 0.5) if float(tf.min().item()) < -0.05 else (tf / 255.0 if float(tf.max().item()) > 2.0 else tf)).clamp(0.0, 1.0)
    else:
        t = slide_img.detach().float().cpu()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        x_01 = ((t[:, :3] * 0.5 + 0.5) if float(t.min().item()) < -0.05 else t[:, :3]).clamp(0.0, 1.0)

    _, _, h, w = x_01.shape
    mag = str(magnification).strip().upper()
    if max_cavity_area_px is None:
        # Scale interior crypt-lumen preservation threshold with full-slide resolution (never punch out open lumina!)
        max_cavity_area_px = 6400 if (mag == "10X" or max(h, w) >= 2400) else 2400

    p11_full = flatfield_and_exterior_glass_mask_fp32(
        x_01, magnification=mag, max_cavity_area_px=int(max_cavity_area_px)
    )
    return {
        "slide_hw": (int(h), int(w)),
        "i0_field_cpu": p11_full["i0_field"].detach().cpu(),
        "m_ext_glass_cpu": p11_full["m_ext_glass"].detach().cpu(),
    }


class DryToMountedTransmittanceAdapter(nn.Module):
    """`FP32` learnable monotonic dry-air -> coverslipped-FFPE transmittance adapter (`Pivot P1 v3.1`).

    Maps dark dry unmounted CTUMP `THÔ` stroma (`RGB ~ 0.24`) into `FFPE2HE.ckpt`'s coverslipped
    brightfield transmittance domain (`RGB ~ 0.60-0.85`):
        `x_mounted = i0 * clamp(x_ff / i0, 1e-4, 1.0) ** gamma_dry`
    with `gamma_dry` initialized to `0.40` and strictly clamped in `[0.22, 0.90]`.
    """

    GAMMA_MIN: float = 0.22
    GAMMA_MAX: float = 0.90
    GAMMA_INIT: float = 0.40

    def __init__(self, gamma_init: float = GAMMA_INIT, i0_rgb: Tuple[float, float, float] = CTUMP_SLIDE_I0_RGB) -> None:
        super().__init__()
        g0 = max(self.GAMMA_MIN + 1e-3, min(self.GAMMA_MAX - 1e-3, float(gamma_init)))
        p0 = (g0 - self.GAMMA_MIN) / (self.GAMMA_MAX - self.GAMMA_MIN)
        logit0 = math.log(p0 / (1.0 - p0))
        self.raw_gamma_dry = nn.Parameter(torch.full((1, 3, 1, 1), logit0, dtype=torch.float32))
        self.register_buffer("i0_ref", torch.tensor(i0_rgb, dtype=torch.float32).view(1, 3, 1, 1))

    def current_gamma_dry_fp32(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.raw_gamma_dry.device.type, enabled=False):
            span = self.GAMMA_MAX - self.GAMMA_MIN
            return (self.GAMMA_MIN + span * torch.sigmoid(self.raw_gamma_dry.float())).clamp(
                self.GAMMA_MIN, self.GAMMA_MAX
            )

    def forward(self, x_ff_01: torch.Tensor, m_ext_glass: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_ff_01.device.type, enabled=False):
            xff = x_ff_01.float().clamp(0.0, 1.0)
            i0 = self.i0_ref.float()
            gamma = self.current_gamma_dry_fp32()
            trans = (xff / i0.clamp(min=0.50)).clamp(1e-4, 1.0)
            mounted = (i0 * torch.pow(trans, gamma)).clamp(0.0, 1.0)
            if m_ext_glass is not None:
                ext = m_ext_glass.float().clamp(0.0, 1.0)
                mounted = mounted * (1.0 - ext) + i0 * ext
            return mounted.clamp(0.0, 1.0)


def downsample_od_lanczos_bicubic_antialias(
    c_up: torch.Tensor,
    target_hw: Tuple[int, int],
) -> torch.Tensor:
    """Downsample `(C_H, C_E)` from Virtual-10X grid to native `1:1` sensor pixels (**Note 4**).

    Combines PyTorch differentiable anti-aliased cubic-spline (`mode='bicubic', antialias=True`)
    edge acuity with exact Beer-Lambert `mode='area'` chromophore mass conservation in `FP32`.
    """
    with torch.amp.autocast(device_type=c_up.device.type, enabled=False):
        cf = c_up.float()
        if cf.shape[-2:] == tuple(target_hw):
            return cf
        c_bic = F.interpolate(
            cf,
            size=target_hw,
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(min=0.0)
        c_area = F.interpolate(cf, size=target_hw, mode="area").clamp(min=0.0)
        mean_bic = c_bic.mean(dim=(-2, -1), keepdim=True)
        mean_area = c_area.mean(dim=(-2, -1), keepdim=True)
        mass_ratio = ((mean_area + 1e-6) / (mean_bic + 1e-6)).clamp(0.85, 1.15)
        return (0.70 * (c_bic * mass_ratio) + 0.30 * c_area).clamp(min=0.0)


# ==============================================================================
# P1.2 & P1.3 (Note 1): ResidualODRefiner4X & FP32 CTUMPBeerLambertConeCalibrator
# ==============================================================================


class ResidualODRefiner4X(nn.Module):
    """Module `P1.2` native `1:1` micro-refiner (`|delta_C| <= 0.18 * focus_gate`) in `FP32`."""

    def __init__(self) -> None:
        super().__init__()
        self.in_pad = nn.ReflectionPad2d(1)
        self.conv1 = nn.Conv2d(6, 32, kernel_size=3)
        self.norm1 = PixelLayerNorm2d(32)
        self.act = nn.GELU()
        self.out_pad = nn.ReflectionPad2d(1)
        self.conv2 = nn.Conv2d(32, 2, kernel_size=3)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(
        self,
        c_bar_he: torch.Tensor,
        x_ff_01: torch.Tensor,
        log10_dry: torch.Tensor,
        focus_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=c_bar_he.device.type, enabled=False):
            inp = torch.cat([c_bar_he.float(), x_ff_01.float(), log10_dry.float()], dim=1)
            h = self.act(self.norm1(self.conv1(self.in_pad(inp))))
            delta = 0.18 * torch.tanh(self.conv2(self.out_pad(h)))
            if focus_gate is not None:
                delta = delta * focus_gate.float().clamp(0.12, 1.0)
            return F.relu(c_bar_he.float() + delta)


def _clamp_unit_vector_deviation_18deg(v_init: torch.Tensor, delta_raw: torch.Tensor) -> torch.Tensor:
    """Parameterize unit absorption vector `v_src` within strictly `<= +-18.0 deg` of `v_init` (**Note 1**)."""
    v0 = F.normalize(v_init.float(), dim=0)
    d = delta_raw.float()
    # Orthogonal tangent projection on S^2 at v0 (BUG-B4b smooth norm avoids zero-gradient saddle at zeros(3)!)
    d_perp = d - torch.dot(d, v0) * v0
    norm_perp = torch.sqrt(torch.sum(d_perp * d_perp) + 1e-8)
    scale = (_TAN_18_DEG * torch.tanh(norm_perp)) / norm_perp
    v_cand = F.normalize(F.relu(v0 + d_perp * scale) + 1e-6, dim=0)
    # Hard geodesic cap in case non-negativity ReLU shifted boundary angle slightly past 18 deg
    cos_ang = torch.dot(v_cand, v0)
    if float(cos_ang.detach().item()) < _COS_18_DEG:
        t_perp = F.normalize(v_cand - cos_ang * v0 + 1e-8, dim=0)
        v_cand = F.normalize(_COS_18_DEG * v0 + math.sin(math.radians(MAX_SRC_VECTOR_ANGLE_DEG)) * t_perp, dim=0)
    return v_cand


class CTUMPBeerLambertConeCalibrator(nn.Module):
    """Module `P1.3` (**Note 1**): Project D-VST RGB into fixed CTUMP Beer-Lambert cone in `FP32`.

    Guarantees:
    - `v_h_ctu`, `v_e_ctu`, `i0_ctu`, `knot_x`, `v_h_src_init`, `v_e_src_init` stored strictly via
      `register_buffer` (never a driftable `nn.Parameter`, compatible with Python 3.10-3.13).
    - Learnable source stain vectors `(v_h_src, v_e_src)` strictly bounded within `<= +-18.0 deg`.
    - `FP32` optical-density deconvolution + monotone 3-knot spline + exterior glass lock `G4 >= 0.968`.
    """

    def __init__(
        self,
        magnification: str = "4X",
        v_h_ctu: Optional[Tuple[float, float, float]] = None,
        v_e_ctu: Optional[Tuple[float, float, float]] = None,
        i0_ctu: Tuple[float, float, float] = CTUMP_SLIDE_I0_RGB,
    ) -> None:
        super().__init__()
        self.magnification = str(magnification).strip().upper()
        vh_emp, ve_emp, _ = get_ctump_stain_vectors(self.magnification)
        vh_use = v_h_ctu if v_h_ctu is not None else tuple(float(v) for v in vh_emp.tolist())
        ve_use = v_e_ctu if v_e_ctu is not None else tuple(float(v) for v in ve_emp.tolist())

        self.register_buffer(
            "v_h_src_init", F.normalize(torch.tensor([0.650, 0.705, 0.285], dtype=torch.float32), dim=0)
        )
        self.register_buffer(
            "v_e_src_init", F.normalize(torch.tensor([0.115, 0.945, 0.305], dtype=torch.float32), dim=0)
        )
        self.delta_vh_src = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.delta_ve_src = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.i0_src_bias = nn.Parameter(torch.zeros(1, 3, 1, 1, dtype=torch.float32))

        self.register_buffer("knot_x", torch.tensor([0.0, 0.35, 0.95], dtype=torch.float32))
        self.log_slopes_h = nn.Parameter(torch.tensor([-0.35, -0.25, -0.20], dtype=torch.float32))
        self.log_slopes_e = nn.Parameter(torch.tensor([0.00, 0.00, -0.05], dtype=torch.float32))
        self.shift_he = nn.Parameter(torch.zeros(1, 2, 1, 1, dtype=torch.float32))

        self.dw_refine = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(2, 16, kernel_size=3),
            nn.GELU(),
            nn.Conv2d(16, 2, kernel_size=1),
        )
        nn.init.zeros_(self.dw_refine[-1].weight)
        nn.init.zeros_(self.dw_refine[-1].bias)

        # Immutable CTUMP clinical target cone & slide white buffers (NEVER trainable!)
        self.register_buffer(
            "v_h_ctu", F.normalize(torch.tensor(vh_use, dtype=torch.float32), dim=0).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "v_e_ctu", F.normalize(torch.tensor(ve_use, dtype=torch.float32), dim=0).view(1, 3, 1, 1)
        )
        self.register_buffer("i0_ctu", torch.tensor(i0_ctu, dtype=torch.float32).view(1, 3, 1, 1))

    def current_source_vectors_fp32(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return unit-normalized `(v_h_src, v_e_src)` clamped within `<= +-18.0 deg` of init."""
        with torch.amp.autocast(device_type=self.delta_vh_src.device.type, enabled=False):
            vh_s = _clamp_unit_vector_deviation_18deg(self.v_h_src_init, self.delta_vh_src)
            ve_s = _clamp_unit_vector_deviation_18deg(self.v_e_src_init, self.delta_ve_src)
            return vh_s, ve_s

    def _monotone_spline(self, c: torch.Tensor, log_s: torch.Tensor) -> torch.Tensor:
        s = F.softplus(log_s) + 0.15
        k0 = float(self.knot_x[0].item())
        k1 = float(self.knot_x[1].item())
        k2 = float(self.knot_x[2].item())
        return (
            s[0] * torch.clamp(c - k0, min=0.0, max=k1 - k0)
            + s[1] * torch.clamp(c - k1, min=0.0, max=k2 - k1)
            + s[2] * torch.clamp(c - k2, min=0.0)
        )

    def extract_calibrated_concentrations(
        self,
        rgb_dvst_01: torch.Tensor,
        focus_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deconvolve `rgb_dvst_01` and apply monotone 3-knot OD spline calibration in `FP32`."""
        with torch.amp.autocast(device_type=rgb_dvst_01.device.type, enabled=False):
            rgb = rgb_dvst_01.float().clamp(1e-3, 1.0)
            i0_s = (0.965 + 0.03 * torch.tanh(self.i0_src_bias)).clamp(0.88, 1.0)
            od_src = (-torch.log10((rgb / i0_s).clamp(1e-3, 1.0))).clamp(min=0.0)
            vh_s, ve_s = self.current_source_vectors_fp32()
            w_src = torch.stack([vh_s, ve_s], dim=1)  # (3, 2)
            gram = w_src.T @ w_src + 1e-5 * torch.eye(2, device=rgb.device, dtype=torch.float32)
            pinv = torch.linalg.solve(gram, w_src.T)
            c_raw = F.relu(torch.einsum("dc,bchw->bdhw", pinv, od_src))
            ch = self._monotone_spline(c_raw[:, 0:1], self.log_slopes_h)
            ce = self._monotone_spline(c_raw[:, 1:2], self.log_slopes_e)
            c_cal = F.relu(torch.cat([ch, ce], dim=1) + 0.08 * torch.tanh(self.shift_he))
            delta = 0.18 * torch.tanh(self.dw_refine(c_cal))
            if focus_gate is not None:
                fg = focus_gate.float()
                if fg.shape[-2:] != delta.shape[-2:]:
                    fg = F.interpolate(fg, size=delta.shape[-2:], mode="bilinear", align_corners=False)
                delta = delta * fg.clamp(0.15, 1.0)
            return F.relu(c_cal + delta)

    def synthesize_from_concentrations(
        self,
        c_he: torch.Tensor,
        m_ext_glass: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synthesize `FP32` CTUMP H&E RGB `[0, 1]` from `(C_H, C_E)` and lock `m_ext_glass` -> `i0_ctu`."""
        with torch.amp.autocast(device_type=c_he.device.type, enabled=False):
            ext = m_ext_glass.float().clamp(0.0, 1.0)
            keep = 1.0 - ext
            ch_f = (2.60 * torch.tanh(F.relu(c_he[:, 0:1].float()) / 2.60)) * keep
            ce_f = (1.65 * torch.tanh(F.relu(c_he[:, 1:2].float()) / 1.65)) * keep
            od_ctu = ch_f * self.v_h_ctu + ce_f * self.v_e_ctu
            rgb_tissue = (self.i0_ctu * torch.pow(10.0, -od_ctu.clamp(0.0, 4.0))).clamp(0.002, 1.0)
            rgb_out = (rgb_tissue * keep + self.i0_ctu * ext).clamp(0.0, 1.0)
            return rgb_out, ch_f, ce_f

    def forward(
        self,
        rgb_dvst_01: torch.Tensor,
        m_ext_glass: torch.Tensor,
        focus_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_cal = self.extract_calibrated_concentrations(rgb_dvst_01, focus_gate=focus_gate)
        return self.synthesize_from_concentrations(c_cal, m_ext_glass=m_ext_glass)


# ==============================================================================
# P1.4 & P1.5 (Note 2 & Note 4): DoRA Rank-16 DiT + 25% 2D Hann Pitch Bridge
# ==============================================================================


def inject_dora_into_last_dit_blocks(
    unet: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    last_n_blocks: int = 8,
) -> int:
    """Attach `FP32` `DoRALinear(rank, alpha)` to `attn1.{to_q,to_v}` & `{attn2,attn_adapter}.{to_q,to_v}` of `blocks[-N:]`."""
    blocks = getattr(unet, "transformer_blocks", None)
    if blocks is None or len(blocks) == 0:
        return 0
    start_idx = max(0, len(blocks) - int(last_n_blocks))
    replaced = 0
    for blk_idx in range(start_idx, len(blocks)):
        blk = blocks[blk_idx]
        for attn_name in ("attn1", "attn2", "attn_adapter"):
            attn_mod = getattr(blk, attn_name, None)
            if attn_mod is None:
                continue
            for proj_name in ("to_q", "to_v"):
                old_lin = getattr(attn_mod, proj_name, None)
                if isinstance(old_lin, nn.Linear):
                    new_dora = DoRALinear(
                        old_lin.in_features,
                        old_lin.out_features,
                        rank=rank,
                        alpha=alpha,
                        bias=(old_lin.bias is not None),
                        base_layer=old_lin,
                        freeze_base=True,
                    )
                    setattr(attn_mod, proj_name, new_dora)
                    replaced += 1
    return replaced


class CTUMPGuidedDVSTGenerator(nn.Module):
    """Pivot P1 Generator: `D-VST FFPE2HE DiT` + `DoRA Rank-16` + `Virtual-10X Pitch Bridge` + `FP32 Cone Lock`."""

    # Preserve pretrained D-VST SD-VAE GroupNorm stats rather than overriding with SD-Turbo Pass-0 hook
    disable_slide_synced_group_norm: bool = True

    def __init__(
        self,
        cfg: Optional[PivotP1Config] = None,
        *,
        unet: Optional[nn.Module] = None,
        vae: Optional[nn.Module] = None,
        train_scheduler: Optional[Any] = None,
        infer_scheduler: Optional[Any] = None,
        tone_prompt_embeds: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or PivotP1Config()
        self.magnification = str(self.cfg.magnification).strip().upper()
        self.num_inference_steps = max(1, int(self.cfg.num_inference_steps))
        self.guidance_scale = (float(self.cfg.guidance_scale[0]), float(self.cfg.guidance_scale[1]))

        if unet is None or vae is None or train_scheduler is None or infer_scheduler is None:
            unet, vae, train_scheduler, infer_scheduler, tone_prompt_embeds = self._load_real_dvst_components()

        if self.cfg.gradient_checkpointing:
            for mod in (unet, vae):
                _install_compat_gradient_checkpointing(mod, enabled=True)

        for p in vae.parameters():
            p.requires_grad_(False)
        for p in unet.parameters():
            p.requires_grad_(False)

        self.unet = unet
        self.vae = vae
        self.train_scheduler = train_scheduler
        self.infer_scheduler = infer_scheduler
        self.vae_scaling_factor = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.18215))

        self.num_dora_injected = inject_dora_into_last_dit_blocks(
            self.unet,
            rank=self.cfg.dora_rank,
            alpha=self.cfg.dora_alpha,
            last_n_blocks=self.cfg.dora_last_n_blocks,
        )

        dora_frozen_weights = {
            f"{m_name}.weight"
            for m_name, m in self.unet.named_modules()
            if isinstance(m, DoRALinear) and getattr(m, "freeze_base", True)
        }
        blocks = getattr(self.unet, "transformer_blocks", None)
        n_blocks = len(blocks) if blocks is not None else 0
        tail_start = max(0, n_blocks - int(self.cfg.dora_last_n_blocks))
        tail_prefixes = tuple(f"transformer_blocks.{bi}." for bi in range(tail_start, n_blocks))

        self._adapter_param_names: List[str] = []
        for name, p in self.unet.named_parameters():
            if name in dora_frozen_weights or any(tok in name for tok in ("lora_A", "lora_B", ".m")):
                continue
            is_pose_in = ("pos_embed.proj" in name) or ("condition_input_layer" in name)
            is_tail_cross = ("attn_adapter" in name) and (not tail_prefixes or name.startswith(tail_prefixes))
            if is_pose_in or is_tail_cross:
                p.data = p.data.float()
                self._adapter_param_names.append(name)

        if tone_prompt_embeds is None:
            tone_prompt_embeds = torch.zeros(1, 257, 1024, dtype=torch.float32)
        self.register_buffer("tone_prompt_bank", tone_prompt_embeds.detach().float().clone())

        self.cone_calibrator = CTUMPBeerLambertConeCalibrator(magnification=self.magnification)
        self.dry_transmittance_adapter = DryToMountedTransmittanceAdapter(
            gamma_init=0.40, i0_rgb=CTUMP_SLIDE_I0_RGB
        )
        self.od_refiner_4x: Optional[ResidualODRefiner4X] = (
            ResidualODRefiner4X() if self.magnification == "4X" else None
        )

        self._cached_z_key: Optional[Tuple[int, int, int]] = None
        self._cached_z_global: Optional[torch.Tensor] = None
        self._locked_slide_state: Optional[Dict[str, Any]] = None
        self.current_stage = "joint_dora"
        self.set_p1_stage("joint_dora")

    @contextmanager
    def slide_global_lock(self, slide_img: Union[np.ndarray, torch.Tensor]) -> Iterator[None]:
        """Precompute slide-wide `i0_field` & exterior `m_ext_glass` ONCE across full slide (`v3.1`)."""
        prev_state = self._locked_slide_state
        try:
            with torch.no_grad():
                self._locked_slide_state = compute_slide_global_flatfield_and_ext_glass_fp32(
                    slide_img, magnification=self.magnification
                )
            yield
        finally:
            self._locked_slide_state = prev_state

    def _load_real_dvst_components(self) -> Tuple[nn.Module, nn.Module, Any, Any, torch.Tensor]:
        """Load `FFPE2HE.ckpt` via `D-VST` `ModelPipeline`, extract `(unet, vae, schedulers)` & cache CLIP."""
        resolved = ensure_dvst_assets_on_colab(
            dvst_repo_dir=self.cfg.dvst_repo_dir,
            pretrained_dir=self.cfg.pretrained_dir,
            drive_cache_dir=self.cfg.drive_weights_cache,
            checkpoint_filename=self.cfg.checkpoint_filename,
            allow_download=self.cfg.allow_download,
        )
        repo_path = Path(resolved["repo_dir"]).resolve()
        weights_path = Path(resolved["pretrained_dir"]).resolve()
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))

        from accelerate import Accelerator  # type: ignore
        from omegaconf import OmegaConf  # type: ignore
        from models.dvst_modules.model import ModelPipeline  # type: ignore

        base_cfg = OmegaConf.load(str(repo_path / "configs" / "eval" / "infer2_HE2IHC.yaml"))
        base_cfg.pretrained_model_path = str(weights_path)
        base_cfg.pretrained_vae_path = ""
        base_cfg.checkpoint_path = str(weights_path / self.cfg.checkpoint_filename)
        base_cfg.enable_xformers_memory_efficient_attention = False
        # Avoid calling old D-VST enable_gradient_checkpointing inside ModelPipeline.__init__ on diffusers>=0.30;
        # _install_compat_gradient_checkpointing enables it safely immediately after construction (`BUG-B9`).
        base_cfg.gradient_checkpointing = False

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_dt = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if dev.type == "cuda"
            else torch.float32
        )
        acc = Accelerator()
        pm = ModelPipeline(
            config=base_cfg,
            train_batch_size=1,
            device=dev,
            unet_additional_kwargs=OmegaConf.to_container(base_cfg.unet_additional_kwargs),
            accelerator=acc,
        )
        pm.to(dev, dtype=base_dt)
        pm.unet.to(dev, dtype=base_dt)
        pm.vae.to(dev, dtype=base_dt)
        pm.eval()

        if self.cfg.gradient_checkpointing:
            _install_compat_gradient_checkpointing(pm.unet, enabled=True)
            _install_compat_gradient_checkpointing(pm.vae, enabled=True)

        # Match FFPE2HE IDDPM(1000) & DPMSolverMultistepScheduler linear [0.0001, 0.02] alphas_cumprod (`BUG-B10`)
        from diffusers import DDIMScheduler  # type: ignore

        infer_sched = pm.pipeline.scheduler
        train_sched = DDIMScheduler(
            num_train_timesteps=int(getattr(infer_sched.config, "num_train_timesteps", 1000)),
            beta_start=float(getattr(infer_sched.config, "beta_start", 0.0001)),
            beta_end=float(getattr(infer_sched.config, "beta_end", 0.02)),
            beta_schedule=str(getattr(infer_sched.config, "beta_schedule", "linear")),
            clip_sample=False,
        )

        vh_t, ve_t, _ = get_ctump_stain_vectors(self.magnification)
        vh = vh_t.detach().cpu().numpy()
        ve = ve_t.detach().cpu().numpy()
        i0 = np.asarray(CTUMP_SLIDE_I0_RGB, dtype=np.float32).reshape(1, 1, 3)
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        ch_syn = 0.55 + 0.35 * np.sin(xx / 19.0) * np.cos(yy / 19.0)
        ce_syn = 0.52 + 0.20 * np.cos(xx / 31.0)
        od_syn = np.maximum(ch_syn[..., None] * vh.reshape(1, 1, 3) + ce_syn[..., None] * ve.reshape(1, 1, 3), 0.0)
        syn_u8 = np.clip(np.rint(i0 * (10.0 ** (-od_syn)) * 255.0), 0, 255).astype(np.uint8)
        blur_bgr = cv2.GaussianBlur(cv2.cvtColor(syn_u8, cv2.COLOR_RGB2BGR), (51, 51), 0, 0)
        blur_rgb = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            clip_in = pm.clip_image_processor(images=blur_rgb, return_tensors="pt").pixel_values.to(
                device=dev, dtype=next(pm.image_encoder.parameters()).dtype
            )
            init_tone_emb = pm.image_encoder(clip_in, return_dict=True).last_hidden_state.detach().float().cpu()

        self._clip_processor = pm.clip_image_processor
        self._clip_encoder = pm.image_encoder.eval()
        for p in self._clip_encoder.parameters():
            p.requires_grad_(False)

        return pm.unet, pm.vae, train_sched, infer_sched, init_tone_emb

    @torch.no_grad()
    def populate_tone_bank_from_train_he(self, he_patches_01: torch.Tensor) -> None:
        """Build `K`-entry `51x51` Gaussian-blurred CTUMP `train`-split H&E tone bank & free CLIP VRAM."""
        clip_enc = getattr(self, "_clip_encoder", None)
        clip_proc = getattr(self, "_clip_processor", None)
        if clip_enc is None or clip_proc is None:
            return
        he_canon = canonicalize_ctump_he_fp32(he_patches_01.float().clamp(0.0, 1.0), magnification=self.magnification)
        enc_dev = next(clip_enc.parameters()).device
        enc_dt = next(clip_enc.parameters()).dtype
        embs: List[torch.Tensor] = []
        k_max = min(int(self.cfg.tone_bank_size), int(he_canon.shape[0]))
        for i in range(k_max):
            u8 = np.clip(np.rint(he_canon[i].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            if u8.shape[0] != 512 or u8.shape[1] != 512:
                u8 = cv2.resize(u8, (512, 512), interpolation=cv2.INTER_AREA)
            blur_bgr = cv2.GaussianBlur(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), (51, 51), 0, 0)
            blur_rgb = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2RGB)
            px = clip_proc(images=blur_rgb, return_tensors="pt").pixel_values.to(device=enc_dev, dtype=enc_dt)
            emb = clip_enc(px, return_dict=True).last_hidden_state.detach().float()
            embs.append(emb)
        if embs:
            new_bank = torch.cat(embs, dim=0).to(device=self.tone_prompt_bank.device, dtype=torch.float32)
            self.register_buffer("tone_prompt_bank", new_bank)
        self._clip_encoder = None
        self._clip_processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_p1_stage(self, stage: str) -> None:
        """Switch between `'cone_warmup'` (`Steps 1..150`) and `'joint_dora'` (`Steps 151..max_steps`)."""
        self.current_stage = str(stage).strip().lower()
        dit_active = self.current_stage != "cone_warmup"

        for name, p in self.unet.named_parameters():
            is_dora = any(tok in name for tok in ("lora_A", "lora_B", ".m"))
            is_adap = name in self._adapter_param_names
            p.requires_grad_(bool(dit_active and (is_dora or is_adap)))

        for p in self.cone_calibrator.parameters():
            p.requires_grad_(True)
        for p in self.dry_transmittance_adapter.parameters():
            p.requires_grad_(True)
        if self.od_refiner_4x is not None:
            for p in self.od_refiner_4x.parameters():
                p.requires_grad_(True)

    @staticmethod
    def _base_param_dtype(mod: nn.Module, fallback: torch.dtype = torch.float32) -> torch.dtype:
        for p in mod.parameters():
            if p.dtype in (torch.bfloat16, torch.float16):
                return p.dtype
        for p in mod.parameters():
            if not p.requires_grad:
                return p.dtype
        for p in mod.parameters():
            return p.dtype
        return fallback

    def _get_tone_embeds(self, batch_size: int, device: torch.device, dtype: torch.dtype, deterministic: bool) -> torch.Tensor:
        bank = self.tone_prompt_bank.to(device=device, dtype=torch.float32)
        if deterministic or bank.shape[0] <= 1:
            mean_emb = bank.mean(dim=0, keepdim=True).to(dtype=dtype)
            return mean_emb.expand(batch_size, -1, -1).contiguous()
        idx = torch.randint(0, bank.shape[0], (batch_size,), device=device)
        return bank[idx].to(dtype=dtype)

    def encode_vae_latents_5d(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Encode `[0, 1]` RGB `(B, 3, H, W)` -> `(B, 4, 1, H/8, W/8)` scaled VAE latents."""
        vae_dt = self._base_param_dtype(self.vae, rgb_01.dtype)
        x_m11 = (rgb_01.float() * 2.0 - 1.0).to(dtype=vae_dt)
        enc_out = self.vae.encode(x_m11)
        if hasattr(enc_out, "latent_dist"):
            z = enc_out.latent_dist.mean
        elif isinstance(enc_out, (tuple, list)):
            z = enc_out[0][:, :4]
        else:
            z = enc_out[:, :4]
        return (z.float() * self.vae_scaling_factor).unsqueeze(2)

    def decode_vae_latents_01(self, z_5d: torch.Tensor) -> torch.Tensor:
        """Decode `(B, 4, 1, H/8, W/8)` (or 4D) scaled VAE latents -> `[0, 1]` `FP32` RGB."""
        vae_dt = self._base_param_dtype(self.vae, z_5d.dtype)
        z_4d = (z_5d[:, :4, 0] if z_5d.ndim == 5 else z_5d[:, :4]).to(dtype=vae_dt) / self.vae_scaling_factor
        dec = self.vae.decode(z_4d, return_dict=False)
        rgb_m11 = dec[0] if isinstance(dec, (tuple, list)) else (dec.sample if hasattr(dec, "sample") else dec)
        return (rgb_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)

    def predict_dit_eps_8ch(
        self,
        latents_5d: torch.Tensor,
        timesteps: torch.Tensor,
        pose_01_4d: torch.Tensor,
        prompt_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Run `D-VST DiT` forward returning `(B, C_out>=4, 1, H/8, W/8)` where `[:, :4]` is `eps_pred` (**Note 2**, `BUG-B6`)."""
        unet_dt = self._base_param_dtype(self.unet, latents_5d.dtype)
        pose_5d = pose_01_4d.clamp(0.0, 1.0).unsqueeze(2).to(dtype=unet_dt)
        use_ac = unet_dt in (torch.float16, torch.bfloat16) and (
            latents_5d.device.type == "cuda" or unet_dt == torch.bfloat16
        )
        ac_dt = unet_dt if unet_dt in (torch.float16, torch.bfloat16) else torch.bfloat16
        with torch.amp.autocast(device_type=latents_5d.device.type, dtype=ac_dt, enabled=use_ac):
            out = self.unet(
                latents_5d.to(dtype=unet_dt),
                timestep=timesteps,
                encoder_hidden_states=prompt_embeds.to(dtype=unet_dt),
                encoder_attention_mask=None,
                added_cond_kwargs={"resolution": None, "aspect_ratio": None},
                return_dict=False,
                pose_guide_conditions=pose_5d,
            )
        pred = out[0] if isinstance(out, (tuple, list)) else (out.sample if hasattr(out, "sample") else out)
        return pred.float()

    def _slice_global_latent_noise(
        self,
        batch_size: int,
        lat_h: int,
        lat_w: int,
        device: torch.device,
        slide_context: Optional[Any] = None,
        scale_s: float = 1.0,
        up_offset_yx: Tuple[int, int] = (0, 0),
        full_up_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Module `P1.5`: Slice coordinate-locked global latent noise `Z_global` (`seed=2026`)."""
        seed = int(self.cfg.seed)
        uy, ux = int(up_offset_yx[0]), int(up_offset_yx[1])

        if slide_context is not None and hasattr(slide_context, "slide_hw") and hasattr(slide_context, "tile_box_yx"):
            sh, sw = int(slide_context.slide_hw[0]), int(slide_context.slide_hw[1])
            hy0, _, hx0, _ = [int(v) for v in slide_context.tile_box_yx]
            gh = max(lat_h + 4, int(math.ceil(sh * scale_s / 8.0)) + 16)
            gw = max(lat_w + 4, int(math.ceil(sw * scale_s / 8.0)) + 16)
            key = (gh, gw, seed)
            if self._cached_z_key != key or self._cached_z_global is None:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed)
                self._cached_z_global = torch.randn((1, 4, 1, gh, gw), generator=gen, dtype=torch.float32)
                self._cached_z_key = key
            ly0 = min(max(0, int(round((hy0 * scale_s + uy) / 8.0))), gh - lat_h)
            lx0 = min(max(0, int(round((hx0 * scale_s + ux) / 8.0))), gw - lat_w)
            z_slice = self._cached_z_global[:, :, :, ly0 : ly0 + lat_h, lx0 : lx0 + lat_w]
            return z_slice.expand(batch_size, -1, -1, -1, -1).clone().to(device=device)

        if full_up_hw is not None:
            gh = max(lat_h + 4, int(math.ceil(full_up_hw[0] / 8.0)) + 8)
            gw = max(lat_w + 4, int(math.ceil(full_up_hw[1] / 8.0)) + 8)
            key = (gh, gw, seed)
            if self._cached_z_key != key or self._cached_z_global is None:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(seed)
                self._cached_z_global = torch.randn((1, 4, 1, gh, gw), generator=gen, dtype=torch.float32)
                self._cached_z_key = key
            ly0 = min(max(0, uy // 8), gh - lat_h)
            lx0 = min(max(0, ux // 8), gw - lat_w)
            z_slice = self._cached_z_global[:, :, :, ly0 : ly0 + lat_h, lx0 : lx0 + lat_w]
            return z_slice.expand(batch_size, -1, -1, -1, -1).clone().to(device=device)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + lat_h * 31 + lat_w * 17)
        return torch.randn((batch_size, 4, 1, lat_h, lat_w), generator=gen, dtype=torch.float32).to(device=device)

    @staticmethod
    def _pad_16(x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        th = max(16, ((h + 15) // 16) * 16)
        tw = max(16, ((w + 15) // 16) * 16)
        if (th, tw) == (h, w):
            return x, h, w
        mode = "reflect" if (th - h < h and tw - w < w) else "replicate"
        return F.pad(x, (0, tw - w, 0, th - h), mode=mode), h, w

    def _sample_dpm_8nfe_window_rgb01(
        self,
        pose_ff_01: torch.Tensor,
        init_latents_5d: Optional[torch.Tensor] = None,
        slide_context: Optional[Any] = None,
        scale_s: float = 1.0,
    ) -> torch.Tensor:
        """Run `8`-step `DPMSolverMultistepScheduler` on `<= 512x512` window(s) slicing `pred[:, :4]` (**Note 2**)."""
        pose_pad, orig_h, orig_w = self._pad_16(pose_ff_01)
        b, _, th, tw = pose_pad.shape
        dev = pose_pad.device
        lat_h, lat_w = th // 8, tw // 8

        self.infer_scheduler.set_timesteps(self.num_inference_steps, device=dev)
        init_sigma = float(getattr(self.infer_scheduler, "init_noise_sigma", 1.0))
        if init_latents_5d is not None:
            latents = init_latents_5d.to(device=dev, dtype=torch.float32) * init_sigma
        else:
            latents = self._slice_global_latent_noise(
                b, lat_h, lat_w, device=dev, slide_context=slide_context, scale_s=scale_s
            ) * init_sigma

        g_pose, g_tone = self.guidance_scale
        use_cfg = (abs(g_pose - 1.0) > 1e-3) or (abs(g_tone - 1.0) > 1e-3)
        unet_dt = self._base_param_dtype(self.unet, torch.float32)
        cond_emb = self._get_tone_embeds(b, device=dev, dtype=unet_dt, deterministic=True)
        zero_emb = torch.zeros_like(cond_emb)
        zero_pose = torch.zeros_like(pose_pad)

        for t in self.infer_scheduler.timesteps:
            lat_4d = latents.squeeze(2)
            lat_in_4d = (
                self.infer_scheduler.scale_model_input(lat_4d, t)
                if hasattr(self.infer_scheduler, "scale_model_input")
                else lat_4d
            )
            lat_in_5d = lat_in_4d.unsqueeze(2)
            n_rep = 3 if use_cfg else 1
            t_b = (
                t.expand(b * n_rep)
                if isinstance(t, torch.Tensor)
                else torch.full((b * n_rep,), int(t), device=dev, dtype=torch.long)
            )

            if use_cfg:
                lat_cat = torch.cat([lat_in_5d, lat_in_5d, lat_in_5d], dim=0)
                pose_cat = torch.cat([zero_pose, pose_pad, pose_pad], dim=0)
                emb_cat = torch.cat([zero_emb, zero_emb, cond_emb], dim=0)
                pred_8 = self.predict_dit_eps_8ch(lat_cat, t_b, pose_cat, emb_cat)
                eps_all = pred_8[:, :4]  # Mandatory Note 2: slice 4-ch eps from 8-ch [eps, sigma]!
                e0, e1, ec = eps_all.chunk(3, dim=0)
                eps = e0 + g_pose * (e1 - e0) + g_tone * (ec - e1)
            else:
                pred_8 = self.predict_dit_eps_8ch(lat_in_5d, t_b, pose_pad, cond_emb)
                eps = pred_8[:, :4]

            step_out = self.infer_scheduler.step(eps.squeeze(2), t, lat_4d)
            prev_4d = step_out.prev_sample if hasattr(step_out, "prev_sample") else step_out[0]
            latents = prev_4d.float().unsqueeze(2)

        rgb_01 = self.decode_vae_latents_01(latents)
        return rgb_01[:, :, :orig_h, :orig_w]

    def _infer_concentrations_25pct_2d_hann(
        self,
        pose_up_01: torch.Tensor,
        focus_up: torch.Tensor,
        slide_context: Optional[Any] = None,
        scale_s: float = 1.0,
    ) -> torch.Tensor:
        """Stitch `512x512` `D-VST` windows with `25%` 2D Hann overlap directly in `FP32` `(C_H, C_E)` (**Note 4**)."""
        b, _, h_up, w_up = pose_up_01.shape
        win = max(64, int(self.cfg.dit_window_size))
        if h_up <= win and w_up <= win:
            rgb_01 = self._sample_dpm_8nfe_window_rgb01(
                pose_up_01, slide_context=slide_context, scale_s=scale_s
            )
            return self.cone_calibrator.extract_calibrated_concentrations(rgb_01, focus_gate=focus_up)

        th = min(win, h_up)
        tw = min(win, w_up)
        # Exact 25% overlap (128 px on 512 px window)
        ov_y = min(int(self.cfg.dit_window_overlap), max(0, th // 4))
        ov_x = min(int(self.cfg.dit_window_overlap), max(0, tw // 4))
        y_starts = compute_tile_starts(h_up, th, ov_y)
        x_starts = compute_tile_starts(w_up, tw, ov_x)

        dev = pose_up_01.device
        acc_c = torch.zeros((b, 2, h_up, w_up), device=dev, dtype=torch.float32)
        acc_w = torch.zeros((1, 1, h_up, w_up), device=dev, dtype=torch.float32)

        coords: List[Tuple[int, int, int, int]] = [
            (yi, xi, y_starts[yi], x_starts[xi])
            for yi in range(len(y_starts))
            for xi in range(len(x_starts))
        ]
        sub_bs = max(1, int(self.cfg.dit_sub_batch_size))

        for bi in range(b):
            for start_i in range(0, len(coords), sub_bs):
                chunk = coords[start_i : start_i + sub_bs]
                sub_poses: List[torch.Tensor] = []
                sub_fgs: List[torch.Tensor] = []
                sub_noises: List[torch.Tensor] = []
                pad_th = max(16, ((th + 15) // 16) * 16)
                pad_tw = max(16, ((tw + 15) // 16) * 16)
                for _, _, y0, x0 in chunk:
                    sub_poses.append(pose_up_01[bi : bi + 1, :, y0 : y0 + th, x0 : x0 + tw])
                    sub_fgs.append(focus_up[bi : bi + 1, :, y0 : y0 + th, x0 : x0 + tw])
                    z_sub = self._slice_global_latent_noise(
                        1,
                        pad_th // 8,
                        pad_tw // 8,
                        device=dev,
                        slide_context=slide_context,
                        scale_s=scale_s,
                        up_offset_yx=(y0, x0),
                        full_up_hw=(h_up, w_up),
                    )
                    sub_noises.append(z_sub)

                pose_batch = torch.cat(sub_poses, dim=0)
                fg_batch = torch.cat(sub_fgs, dim=0)
                noise_batch = torch.cat(sub_noises, dim=0)
                rgb_batch = self._sample_dpm_8nfe_window_rgb01(
                    pose_batch,
                    init_latents_5d=noise_batch,
                    slide_context=slide_context,
                    scale_s=scale_s,
                )
                c_batch = self.cone_calibrator.extract_calibrated_concentrations(rgb_batch, focus_gate=fg_batch)

                for ci, (yi, xi, y0, x0) in enumerate(chunk):
                    # 2D raised-cosine / Hann Partition-of-Unity window (sum_i w_i(y, x) == 1.0 everywhere)
                    w2d = build_2d_cosine_window(th, tw, y_starts, x_starts, yi, xi, device=dev, dtype=torch.float32)
                    acc_c[bi : bi + 1, :, y0 : y0 + th, x0 : x0 + tw] += c_batch[ci : ci + 1] * w2d
                    if bi == 0:
                        acc_w[:, :, y0 : y0 + th, x0 : x0 + tw] += w2d

        return acc_c / acc_w.clamp(min=1e-6)

    def _resolve_input_width_for_pitch_bridge(self, w0: int, slide_context: Optional[Any]) -> int:
        if slide_context is not None and hasattr(slide_context, "slide_hw"):
            return int(slide_context.slide_hw[1])
        if w0 >= 960:
            return int(w0)
        return 1920

    def forward(
        self,
        x_m11: torch.Tensor,
        deterministic: bool = True,
        return_dict: bool = False,
        slide_context: Optional[Any] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Full `P1.1 -> DryToMounted -> P1.2 -> P1.5 -> P1.3` inference contract (`v3.1`)."""
        _ = deterministic
        x_01 = (x_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        _, _, h0, w0 = x_01.shape

        pre_i0: Optional[torch.Tensor] = None
        pre_ext: Optional[torch.Tensor] = None
        ext_mg_tile: Optional[torch.Tensor] = None
        if slide_context is not None:
            ext_mg_tile = getattr(slide_context, "m_glass_tile", None)
            locked = self._locked_slide_state
            if (
                locked is not None
                and hasattr(slide_context, "slide_hw")
                and hasattr(slide_context, "tile_box_yx")
                and tuple(slide_context.slide_hw) == tuple(locked["slide_hw"])
            ):
                hy0, hy1, hx0, hx1 = [int(v) for v in slide_context.tile_box_yx]
                i0_slice = locked["i0_field_cpu"][:, :, hy0:hy1, hx0:hx1]
                ext_slice = locked["m_ext_glass_cpu"][:, :, hy0:hy1, hx0:hx1]
                # Handle pad_multiple reflection padding inside tiled_infer._invoke_model_tile if (h0, w0) > slice
                if i0_slice.shape[-2:] != (h0, w0):
                    ph = max(0, h0 - int(i0_slice.shape[-2]))
                    pw = max(0, w0 - int(i0_slice.shape[-1]))
                    if ph > 0 or pw > 0:
                        i0_slice = F.pad(i0_slice, (0, pw, 0, ph), mode="replicate")
                        ext_slice = F.pad(ext_slice, (0, pw, 0, ph), mode="replicate")
                    i0_slice = i0_slice[:, :, :h0, :w0]
                    ext_slice = ext_slice[:, :, :h0, :w0]
                pre_i0 = i0_slice
                pre_ext = ext_slice
        elif self._locked_slide_state is not None and tuple(self._locked_slide_state["slide_hw"]) == (h0, w0):
            pre_i0 = self._locked_slide_state["i0_field_cpu"]
            pre_ext = self._locked_slide_state["m_ext_glass_cpu"]

        p11 = flatfield_and_exterior_glass_mask_fp32(
            x_01,
            magnification=self.magnification,
            precomputed_i0_field=pre_i0,
            precomputed_ext_glass=pre_ext,
            external_m_glass=ext_mg_tile,
        )
        x_ff_01 = p11["x_ff_01"]
        m_ext_glass = p11["m_ext_glass"]
        focus_gate = p11["focus_gate"]
        log10_dry = p11["log10_dry"]
        x_mounted_01 = self.dry_transmittance_adapter(x_ff_01, m_ext_glass=m_ext_glass)

        w_in = self._resolve_input_width_for_pitch_bridge(w0, slide_context)
        scale_s = compute_virtual_10x_scale_s(w_in, self.magnification)

        if self.magnification == "4X" and scale_s > 1.01:
            up_h = max(16, int(round(h0 * scale_s / 16.0)) * 16)
            up_w = max(16, int(round(w0 * scale_s / 16.0)) * 16)
            x_up_01 = F.interpolate(
                x_mounted_01, size=(up_h, up_w), mode="bicubic", align_corners=False, antialias=True
            ).clamp(0.0, 1.0)
            fg_up = F.interpolate(focus_gate, size=(up_h, up_w), mode="bilinear", align_corners=False)
            c_up = self._infer_concentrations_25pct_2d_hann(
                x_up_01, fg_up, slide_context=slide_context, scale_s=scale_s
            )
            c_bar = downsample_od_lanczos_bicubic_antialias(c_up, target_hw=(h0, w0))
            assert self.od_refiner_4x is not None
            c_final = self.od_refiner_4x(c_bar, x_mounted_01, log10_dry, focus_gate=focus_gate)
            rgb_out_01, ch_f, ce_f = self.cone_calibrator.synthesize_from_concentrations(
                c_final, m_ext_glass=m_ext_glass
            )
        else:
            c_1x = self._infer_concentrations_25pct_2d_hann(
                x_mounted_01, focus_gate, slide_context=slide_context, scale_s=1.0
            )
            rgb_out_01, ch_f, ce_f = self.cone_calibrator.synthesize_from_concentrations(
                c_1x, m_ext_glass=m_ext_glass
            )

        he_m11 = rgb_out_01 * 2.0 - 1.0
        if not return_dict:
            return he_m11
        return {
            "he_m11": he_m11,
            "he_01": rgb_out_01,
            "c_h": ch_f,
            "c_e": ce_f,
            "m_ext_glass": m_ext_glass,
            "m_biopsy_hull": p11["m_biopsy_hull"],
            "focus_gate": focus_gate,
            "x_ff_01": x_ff_01,
            "x_mounted_01": x_mounted_01,
        }

    def reconstruct_1step_from_t(
        self,
        z_0_5d: torch.Tensor,
        pose_ff_01: torch.Tensor,
        timesteps: torch.Tensor,
        m_ext_glass: torch.Tensor,
        focus_gate: torch.Tensor,
        log10_dry: torch.Tensor,
        orig_hw: Tuple[int, int],
        scale_s: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Differentiable 1-step `z_t -> eps_pred = pred[:, :4] -> x0_hat -> ConeCalibrator` (**Note 2**)."""
        dev = z_0_5d.device
        b = z_0_5d.shape[0]
        noise = torch.randn_like(z_0_5d)
        alphas_bar = self.train_scheduler.alphas_cumprod.to(device=dev, dtype=torch.float32)
        ab_t = alphas_bar[timesteps].view(b, 1, 1, 1, 1).clamp(1e-5, 1.0 - 1e-5)
        sqrt_ab = torch.sqrt(ab_t)
        sqrt_1m_ab = torch.sqrt(1.0 - ab_t)

        z_t = sqrt_ab * z_0_5d + sqrt_1m_ab * noise
        unet_dt = self._base_param_dtype(self.unet, torch.float32)
        tone_emb = self._get_tone_embeds(b, device=dev, dtype=unet_dt, deterministic=False)
        dit_requires_grad = self.current_stage != "cone_warmup"
        with torch.set_grad_enabled(dit_requires_grad):
            pred_8 = self.predict_dit_eps_8ch(z_t, timesteps, pose_ff_01, tone_emb)

            # Mandatory Note 2: slice 4-ch eps_pred from 8-ch [eps, sigma] DiT output (`learn_sigma=True`)
            eps_pred = pred_8[:, :4]
            loss_eps = F.mse_loss(eps_pred, noise)
            if pred_8.shape[1] >= 8:
                loss_eps = loss_eps + 0.01 * pred_8[:, 4:8].pow(2).mean()

            z0_hat = ((z_t - sqrt_1m_ab * eps_pred) / sqrt_ab.clamp(min=0.08)).clamp(-5.0, 5.0)
            rgb_dvst_01 = self.decode_vae_latents_01(z0_hat)

        h0, w0 = orig_hw
        if self.magnification == "4X" and scale_s > 1.01 and rgb_dvst_01.shape[-2:] != (h0, w0):
            fg_up = F.interpolate(focus_gate, size=rgb_dvst_01.shape[-2:], mode="bilinear", align_corners=False)
            c_up = self.cone_calibrator.extract_calibrated_concentrations(rgb_dvst_01, focus_gate=fg_up)
            c_bar = downsample_od_lanczos_bicubic_antialias(c_up, target_hw=(h0, w0))
            assert self.od_refiner_4x is not None
            x_ff_orig = (
                F.interpolate(pose_ff_01, size=(h0, w0), mode="area")
                if pose_ff_01.shape[-2:] != (h0, w0)
                else pose_ff_01
            )
            c_cal = self.od_refiner_4x(c_bar, x_ff_orig, log10_dry, focus_gate=focus_gate)
            rgb_out_01, ch_f, ce_f = self.cone_calibrator.synthesize_from_concentrations(
                c_cal, m_ext_glass=m_ext_glass
            )
        else:
            rgb_crop = rgb_dvst_01[:, :, :h0, :w0]
            rgb_out_01, ch_f, ce_f = self.cone_calibrator(rgb_crop, m_ext_glass=m_ext_glass, focus_gate=focus_gate)

        return {
            "loss_eps": loss_eps,
            "eps_pred": eps_pred,
            "he_01": rgb_out_01,
            "he_m11": rgb_out_01 * 2.0 - 1.0,
            "c_h": ch_f,
            "c_e": ce_f,
            "conc": torch.cat([ch_f, ce_f], dim=1),
        }


# ==============================================================================
# P1.4: Two-Stream Loss Suite (0% Evaluator FM Leakage, 0% Color Shortcut)
# ==============================================================================


def compute_od_quantile_match_loss(
    pred_ch: torch.Tensor,
    pred_ce: torch.Tensor,
    ref_ch: torch.Tensor,
    ref_ce: torch.Tensor,
    pred_mask: torch.Tensor,
    ref_mask: torch.Tensor,
    num_quantiles: int = 32,
) -> torch.Tensor:
    """32-quantile biphasic OD matcher (`v3.1`): `(C_H, C_E, C_H-C_E)` + vacuole whiteness + chromatin top-tail."""
    with torch.amp.autocast(device_type=pred_ch.device.type, enabled=False):
        n_q = max(12, int(num_quantiles))
        q_grid = torch.linspace(0.01, 0.99, n_q, device=pred_ch.device, dtype=torch.float32)
        losses: List[torch.Tensor] = []
        for bi in range(pred_ch.shape[0]):
            pm = pred_mask[bi, 0].float() > 0.45
            rm = ref_mask[bi, 0].float() > 0.45
            pch = pred_ch[bi, 0].float()[pm] if int(pm.sum().item()) >= 16 else pred_ch[bi, 0].float().reshape(-1)
            pce = pred_ce[bi, 0].float()[pm] if int(pm.sum().item()) >= 16 else pred_ce[bi, 0].float().reshape(-1)
            rch = (ref_ch[bi, 0].float()[rm] if int(rm.sum().item()) >= 16 else ref_ch[bi, 0].float().reshape(-1)).detach()
            rce = (ref_ce[bi, 0].float()[rm] if int(rm.sum().item()) >= 16 else ref_ce[bi, 0].float().reshape(-1)).detach()

            q_pch, q_rch = torch.quantile(pch, q_grid), torch.quantile(rch, q_grid)
            q_pce, q_rce = torch.quantile(pce, q_grid), torch.quantile(rce, q_grid)
            q_ptot, q_rtot = torch.quantile(pch + pce, q_grid), torch.quantile(rch + rce, q_grid)
            q_pdiff, q_rdiff = torch.quantile(pch - pce, q_grid), torch.quantile(rch - rce, q_grid)

            # Low-tail [:6] locks translucent 5-11 px goblet mucin vacuoles & open crypt lumina white;
            # Top-tail [24:] locks crisp dark purple basal nuclear chromatin rings;
            # Asymmetric Counterstain Physics (DIAGNOSTIC_PLAYBOOK §2 / Slot C v2.1): NEVER penalize min(C_H, C_E)
            # symmetrically (which zeroes Eosin counterstain C_E~0.18 under nuclei -> slate-grey R~=G<B moats);
            # instead ONLY suppress sub-nuclear grey C_H haze inside Eosin-dominant stroma (C_E>0.22 & C_H<0.45*C_E).
            k_low = min(6, n_q // 4)
            k_hi = max(n_q - 8, (3 * n_q) // 4)
            l_vacuole_white = F.l1_loss(q_ptot[:k_low], q_rtot[:k_low])
            l_chromatin_top = F.l1_loss(q_pch[k_hi:], q_rch[k_hi:])
            stroma_pred = (pce.detach() > 0.22) & (pch.detach() < (0.45 * pce.detach()))
            stroma_ref = (rce > 0.22) & (rch < (0.45 * rce))
            ref_haze_floor = (
                torch.quantile(rch[stroma_ref], 0.65).clamp(0.0, 0.05)
                if int(stroma_ref.sum().item()) >= 8
                else torch.tensor(0.015, device=pch.device, dtype=torch.float32)
            )
            l_stroma_haze = (
                F.relu(pch[stroma_pred] - ref_haze_floor).mean()
                if int(stroma_pred.sum().item()) >= 1
                else (pch.sum() * 0.0)
            )

            losses.append(
                F.l1_loss(q_pch, q_rch)
                + F.l1_loss(q_pce, q_rce)
                + 0.65 * F.l1_loss(q_ptot, q_rtot)
                + 0.95 * F.l1_loss(q_pdiff, q_rdiff)
                + 0.85 * l_vacuole_white
                + 0.65 * l_chromatin_top
                + 0.55 * l_stroma_haze
            )
        return torch.stack(losses).mean() if losses else (pred_ch.sum() * 0.0)


class _FrozenLunitTeacherPerceptual(nn.Module):
    """Frozen `Lunit bt_rn50_ep200` DISTS-style teacher (`0%` Phikon-v2 / Midnight / lunit_dino_vits16!)."""

    def __init__(
        self,
        weights_path: Optional[Path] = DEFAULT_BT_RN50_WEIGHTS,
        allow_download: bool = False,
    ) -> None:
        super().__init__()
        self.layers: Optional[nn.ModuleList] = None
        candidates: List[Path] = []
        if weights_path is not None:
            candidates.append(Path(weights_path))
        candidates.append(DEFAULT_BT_RN50_WEIGHTS)
        candidates.extend(COLAB_BT_RN50_CANDIDATES)
        if allow_download and not any(p.is_file() for p in candidates) and Path("/content").is_dir():
            dl_dst = Path("/content/local_weights/bt_rn50_ep200.torch")
            try:
                dl_dst.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(LUNIT_BT_RN50_RELEASE_URL, str(dl_dst), progress=False)
                candidates.insert(0, dl_dst)
            except Exception:
                pass
        resolved_w = next((p for p in candidates if p.is_file()), None)
        if resolved_w is not None:
            try:
                from torchvision.models import resnet50  # type: ignore

                rn = resnet50(weights=None)
                try:
                    sd = torch.load(resolved_w, map_location="cpu", weights_only=True)
                except Exception:
                    sd = torch.load(resolved_w, map_location="cpu", weights_only=False)
                if isinstance(sd, dict):
                    for key in ("state_dict", "model", "teacher", "backbone", "encoder"):
                        if key in sd and isinstance(sd[key], dict):
                            sd = sd[key]
                            break
                clean_sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
                rn.load_state_dict(clean_sd, strict=False)
                self.layers = nn.ModuleList(
                    [
                        nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1),
                        rn.layer2,
                        rn.layer3,
                    ]
                )
                self.layers.eval()
                for p in self.layers.parameters():
                    p.requires_grad_(False)
            except Exception:
                self.layers = None
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred_01.device.type, enabled=False):
            p = pred_01.float().clamp(0.0, 1.0)
            t = target_01.float().clamp(0.0, 1.0)
            if self.layers is None:
                l_ms = F.l1_loss(p, t)
                p2, t2 = F.avg_pool2d(p, 2), F.avg_pool2d(t, 2)
                return l_ms + 0.5 * F.l1_loss(p2[:, :, :, 1:] - p2[:, :, :, :-1], t2[:, :, :, 1:] - t2[:, :, :, :-1])

            hp = (p - self.mean) / self.std
            ht = (t - self.mean) / self.std
            total = torch.zeros((), device=p.device, dtype=torch.float32)
            for blk in self.layers:
                hp = blk(hp)
                with torch.no_grad():
                    ht = blk(ht)
                hp_n = F.normalize(hp, p=2, dim=1)
                ht_n = F.normalize(ht, p=2, dim=1)
                mu_p, mu_t = hp_n.mean(dim=(2, 3)), ht_n.mean(dim=(2, 3))
                sd_p = hp_n.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
                sd_t = ht_n.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
                cov = ((hp_n - mu_p[:, :, None, None]) * (ht_n - mu_t[:, :, None, None])).mean(dim=(2, 3))
                s_mean = (2.0 * mu_p * mu_t + 1e-4) / (mu_p.pow(2) + mu_t.pow(2) + 1e-4)
                s_struct = (2.0 * cov + 1e-4) / (sd_p.pow(2) + sd_t.pow(2) + 1e-4)
                total = total + (1.0 - 0.5 * (s_mean.mean() + s_struct.mean()))
            return total / float(len(self.layers))


def compute_relative_mtf_blur_loss(pred_01: torch.Tensor, x_raw_01: torch.Tensor, m_hull: torch.Tensor) -> torch.Tensor:
    """Dimensionless relative MTF defocus guard (`PIVOT_PLAN.md` §3.3.5, `G5` safety)."""
    with torch.amp.autocast(device_type=pred_01.device.type, enabled=False):
        lap_k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=pred_01.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        lum_p = (0.299 * pred_01[:, 0:1] + 0.587 * pred_01[:, 1:2] + 0.114 * pred_01[:, 2:3]).float() * 255.0
        lum_x = (0.299 * x_raw_01[:, 0:1] + 0.587 * x_raw_01[:, 1:2] + 0.114 * x_raw_01[:, 2:3]).float() * 255.0
        lp = F.conv2d(F.pad(lum_p, (1, 1, 1, 1), mode="reflect"), lap_k).pow(2)
        lx = F.conv2d(F.pad(lum_x, (1, 1, 1, 1), mode="reflect"), lap_k).pow(2)
        blk = min(32, max(4, min(pred_01.shape[-2], pred_01.shape[-1]) // 4))
        vp = F.avg_pool2d(lp, kernel_size=blk, stride=blk)
        vx = F.avg_pool2d(lx, kernel_size=blk, stride=blk)
        mh = F.avg_pool2d(m_hull.float(), kernel_size=blk, stride=blk)

        penalties: List[torch.Tensor] = []
        for bi in range(pred_01.shape[0]):
            valid = mh[bi, 0] > 0.40
            if int(valid.sum().item()) < 3:
                continue
            vxb = vx[bi, 0][valid]
            vpb = vp[bi, 0][valid]
            med_vx = torch.quantile(vxb.detach(), 0.50).clamp(min=2.0)
            med_vp = torch.quantile(vpb.detach(), 0.50).clamp(min=8.0)
            blur_sel = vxb < (0.45 * med_vx)
            if int(blur_sel.sum().item()) >= 1:
                rel_p = vpb[blur_sel] / (med_vp + 4.0)
                rel_x = (vxb[blur_sel] / (med_vx + 4.0)).clamp(min=0.15)
                penalties.append(F.relu(rel_p - 1.10 * rel_x).mean())
        if not penalties:
            return pred_01.sum() * 0.0
        return torch.stack(penalties).mean()


def compute_1_4_structural_patchnce_loss(
    x_ff_01: torch.Tensor,
    pred_he_01: torch.Tensor,
    m_hull: torch.Tensor,
) -> torch.Tensor:
    """`1/4`-scale (`LL2`) structural cosine-InfoNCE correspondence (`0` `1:1` dry-edge copy!)."""
    with torch.amp.autocast(device_type=pred_he_01.device.type, enabled=False):
        lum_x = float(CTUMP_SLIDE_I0_RGB[0]) - (
            0.299 * x_ff_01[:, 0:1] + 0.587 * x_ff_01[:, 1:2] + 0.114 * x_ff_01[:, 2:3]
        ).float()
        od_p = (
            -torch.log10((pred_he_01.float().clamp(1e-3, 1.0) / float(CTUMP_SLIDE_I0_RGB[0])).clamp(1e-3, 1.0))
        ).mean(dim=1, keepdim=True)
        fx = haar_ll_decompose(lum_x.clamp(min=0.0) * m_hull.float(), levels=2)
        fp = haar_ll_decompose(od_p.clamp(min=0.0) * m_hull.float(), levels=2)

        if min(fx.shape[-2], fx.shape[-1]) < 6:
            return F.l1_loss(fx / (fx.mean().detach() + 1e-4), fp / (fp.mean().detach() + 1e-4))
        ux = F.unfold(F.pad(fx, (1, 1, 1, 1), mode="reflect"), kernel_size=3).transpose(1, 2)
        up = F.unfold(F.pad(fp, (1, 1, 1, 1), mode="reflect"), kernel_size=3).transpose(1, 2)
        ux = F.normalize(ux - ux.mean(dim=-1, keepdim=True), p=2, dim=-1)
        up = F.normalize(up - up.mean(dim=-1, keepdim=True), p=2, dim=-1)

        n_tok = ux.shape[1]
        n_q = min(64, n_tok)
        perm = torch.randperm(n_tok, device=ux.device)[:n_q]
        qx = ux[:, perm]
        qp = up[:, perm]
        logits = torch.bmm(qp, qx.transpose(1, 2)) / 0.12
        labels = torch.arange(n_q, device=ux.device).unsqueeze(0).expand(ux.shape[0], -1)
        return F.cross_entropy(logits.reshape(-1, n_q), labels.reshape(-1))


def sample_x0_hat_timesteps_250_500(
    batch_size: int,
    num_train_timesteps: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample `t in [250, 500]` for 1-step differentiable `x0_hat` structural/cone training (**Note 2**)."""
    t_hi = min(500, max(1, int(num_train_timesteps) - 1))
    t_lo = min(250, max(1, t_hi - 10))
    return torch.randint(t_lo, t_hi + 1, (batch_size,), device=device, dtype=torch.long)


class PivotP1LossSuite(nn.Module):
    """Two-Stream `Pivot P1` Loss Suite (`PIVOT_PLAN.md` §2.2.4 + `PIVOT_PLAN_REVIEW.md` Notes 1-4)."""

    def __init__(self, magnification: str = "4X", allow_download: bool = False) -> None:
        super().__init__()
        self.magnification = str(magnification).strip().upper()
        self.ms_csw = MultiScaleConvSWDLoss(in_channels=2, num_projections=32)
        self.ffl_iso = FFTFocalIsotropyLoss()
        self.lunit_dists = _FrozenLunitTeacherPerceptual(allow_download=allow_download)
        self.lecam = LeCamEMA()

    def compute_discriminator_loss(
        self,
        discriminator: MultiScaleSpectralPatchDiscriminator,
        real_he_01: torch.Tensor,
        fake_he_01: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=real_he_01.device.type, enabled=False):
            real_c = canonicalize_ctump_he_fp32(real_he_01.float(), magnification=self.magnification) * 2.0 - 1.0
            fake_m11 = (fake_he_01.detach().float().clamp(0.0, 1.0)) * 2.0 - 1.0
            real_outs = discriminator(real_c)
            fake_outs = discriminator(fake_m11)
            loss_d = torch.zeros((), device=real_he_01.device, dtype=torch.float32)
            r_means, f_means = [], []
            for ro, fo in zip(real_outs, fake_outs):
                loss_d = loss_d + F.relu(1.0 - ro).mean() + F.relu(1.0 + fo).mean()
                r_means.append(ro.mean())
                f_means.append(fo.mean())
            loss_d = loss_d / float(max(1, len(real_outs)))
            r_bar = torch.stack(r_means).mean()
            f_bar = torch.stack(f_means).mean()
            lecam_pen = self.lecam.penalty(real_outs, fake_outs)
            self.lecam.update(r_bar, f_bar)
            return loss_d + 0.30 * lecam_pen

    def execute_p1_microstep(
        self,
        *,
        step_idx: int,
        generator: CTUMPGuidedDVSTGenerator,
        discriminator: MultiScaleSpectralPatchDiscriminator,
        degrad_module: Phase0AntiStegoDegradModule,
        x_real_m11: torch.Tensor,
        y_real_m11: torch.Tensor,
    ) -> Dict[str, Any]:
        """Execute one `Pivot P1` Two-Stream training micro-step (`50%` `0.0 px` Paired, `50%` Real `THÔ` SDEdit)."""
        dev = x_real_m11.device
        b, _, h, w = x_real_m11.shape
        x_real_01 = (x_real_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        y_real_01 = (y_real_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        y_canon_01 = canonicalize_ctump_he_fp32(y_real_01, magnification=self.magnification)
        ch_gt, ce_gt, _, mt_gt = project_he_to_ctump_concentrations_fp32(y_canon_01, magnification=self.magnification)
        c_gt = torch.cat([ch_gt, ce_gt], dim=1)

        scale_s = compute_virtual_10x_scale_s(1920 if self.magnification == "4X" else 3840, self.magnification)
        num_T = int(generator.train_scheduler.config.num_train_timesteps)
        is_stream1_paired = (step_idx % 2 == 0)

        if is_stream1_paired:
            # Stream 1 (50%): 0.0-px exact achromatic synthetic pair via anti-steganographic PR-DegradNet (Note 3)
            if generator.magnification == "4X" and scale_s > 1.01 and min(h, w) >= 128:
                h0 = max(32, (int(round(h / scale_s)) // 16) * 16)
                w0 = max(32, (int(round(w / scale_s)) // 16) * 16)
                y0 = (h - h0) // 2
                x0 = (w - w0) // 2
                y_sub_01 = y_canon_01[:, :, y0 : y0 + h0, x0 : x0 + w0]
                c_gt_sub = c_gt[:, :, y0 : y0 + h0, x0 : x0 + w0]
            else:
                h0, w0 = h, w
                y_sub_01 = y_canon_01
                c_gt_sub = c_gt

            with torch.no_grad():
                was_deg_tr = degrad_module.training
                degrad_module.eval()
                deg = degrad_module(y_sub_01, deterministic=False, return_dict=True)
                degrad_module.train(was_deg_tr)
                tho_hyb_m11 = deg["tho_hyb_m11"] if isinstance(deg, dict) else deg
                x_synth_01 = (tho_hyb_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
                p11 = flatfield_and_exterior_glass_mask_fp32(x_synth_01, magnification=self.magnification)

            x_mounted_s1 = generator.dry_transmittance_adapter(p11["x_ff_01"], m_ext_glass=p11["m_ext_glass"])
            if generator.magnification == "4X" and scale_s > 1.01 and (h0, w0) != (h, w):
                pose_in = F.interpolate(
                    x_mounted_s1, size=(h, w), mode="bicubic", align_corners=False, antialias=True
                ).clamp(0.0, 1.0)
                y_lat_src = F.interpolate(
                    y_sub_01, size=(h, w), mode="bicubic", align_corners=False, antialias=True
                ).clamp(0.0, 1.0)
            else:
                pose_in = x_mounted_s1
                y_lat_src = y_sub_01

            with torch.no_grad():
                z0_gt = generator.encode_vae_latents_5d(y_lat_src)

            # Mandatory Note 2: sample t in [250, 500] during 1-step differentiable x0_hat structural/cone training!
            timesteps = sample_x0_hat_timesteps_250_500(b, num_T, device=dev)
            rec = generator.reconstruct_1step_from_t(
                z_0_5d=z0_gt,
                pose_ff_01=pose_in,
                timesteps=timesteps,
                m_ext_glass=p11["m_ext_glass"],
                focus_gate=p11["focus_gate"],
                log10_dry=p11["log10_dry"],
                orig_hw=(h0, w0),
                scale_s=scale_s,
            )
            mt_gt_s1 = (
                mt_gt[:, :, y0 : y0 + h0, x0 : x0 + w0]
                if (generator.magnification == "4X" and scale_s > 1.01 and min(h, w) >= 128)
                else mt_gt
            )
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                l_c_l1 = F.l1_loss(rec["conc"].float(), c_gt_sub.float())
                l_qm_s1 = compute_od_quantile_match_loss(
                    rec["c_h"], rec["c_e"], c_gt_sub[:, 0:1], c_gt_sub[:, 1:2], p11["m_biopsy_hull"], mt_gt_s1
                )
                l_dists = self.lunit_dists(rec["he_01"], y_sub_01)
                loss_g = rec["loss_eps"].float() + 1.50 * l_c_l1 + 0.45 * l_qm_s1 + 0.60 * l_dists

            return {
                "loss_g": loss_g,
                "d_real_01": y_sub_01.detach(),
                "d_fake_01": rec["he_01"].detach(),
                "timesteps": timesteps.detach(),
                "stream": "paired_0px",
            }

        # Stream 2 (50%): Real Unpaired THÔ SDEdit Bridge with t ~ U[250, 500] & sigma=2.0 low-pass (Note 2!)
        if generator.magnification == "4X" and scale_s > 1.01 and min(h, w) >= 128:
            h0 = max(32, (int(round(h / scale_s)) // 16) * 16)
            w0 = max(32, (int(round(w / scale_s)) // 16) * 16)
            y0 = (h - h0) // 2
            x0 = (w - w0) // 2
            x_sub_01 = x_real_01[:, :, y0 : y0 + h0, x0 : x0 + w0]
            y_ref_sub = y_canon_01[:, :, y0 : y0 + h0, x0 : x0 + w0]
            c_gt_sub = c_gt[:, :, y0 : y0 + h0, x0 : x0 + w0]
            mt_gt_sub = mt_gt[:, :, y0 : y0 + h0, x0 : x0 + w0]
        else:
            h0, w0 = h, w
            x_sub_01 = x_real_01
            y_ref_sub = y_canon_01
            c_gt_sub = c_gt
            mt_gt_sub = mt_gt

        with torch.no_grad():
            p11_r = flatfield_and_exterior_glass_mask_fp32(x_sub_01, magnification=self.magnification)
            dry_lp = isotropic_gaussian_blur_2d(p11_r["log10_dry"], sigma=2.0)
            vh_t = generator.cone_calibrator.v_h_ctu
            ve_t = generator.cone_calibrator.v_e_ctu
            i0_t = generator.cone_calibrator.i0_ctu
            od_proxy = 0.45 * dry_lp * vh_t + 0.55 * dry_lp * ve_t
            rgb_inv_lp = (i0_t * torch.pow(10.0, -od_proxy.clamp(0.0, 2.5))).clamp(0.02, 1.0)
            rgb_inv_lp = rgb_inv_lp * (1.0 - p11_r["m_ext_glass"]) + i0_t * p11_r["m_ext_glass"]

            if generator.magnification == "4X" and scale_s > 1.01 and (h0, w0) != (h, w):
                inv_lat_src = F.interpolate(
                    rgb_inv_lp, size=(h, w), mode="bicubic", align_corners=False, antialias=True
                ).clamp(0.0, 1.0)
            else:
                inv_lat_src = rgb_inv_lp
            z0_bridge = generator.encode_vae_latents_5d(inv_lat_src)

        x_mounted_s2 = generator.dry_transmittance_adapter(p11_r["x_ff_01"], m_ext_glass=p11_r["m_ext_glass"])
        if generator.magnification == "4X" and scale_s > 1.01 and (h0, w0) != (h, w):
            pose_r = F.interpolate(
                x_mounted_s2, size=(h, w), mode="bicubic", align_corners=False, antialias=True
            ).clamp(0.0, 1.0)
        else:
            pose_r = x_mounted_s2

        timesteps_r = sample_x0_hat_timesteps_250_500(b, num_T, device=dev)
        rec_r = generator.reconstruct_1step_from_t(
            z_0_5d=z0_bridge,
            pose_ff_01=pose_r,
            timesteps=timesteps_r,
            m_ext_glass=p11_r["m_ext_glass"],
            focus_gate=p11_r["focus_gate"],
            log10_dry=p11_r["log10_dry"],
            orig_hw=(h0, w0),
            scale_s=scale_s,
        )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            l_qm = compute_od_quantile_match_loss(
                rec_r["c_h"], rec_r["c_e"], c_gt_sub[:, 0:1], c_gt_sub[:, 1:2], p11_r["m_biopsy_hull"], mt_gt_sub
            )
            l_csw = self.ms_csw(rec_r["conc"], c_gt_sub)
            disc_req_prev = [p.requires_grad for p in discriminator.parameters()]
            discriminator.requires_grad_(False)
            try:
                fake_outs = discriminator(rec_r["he_m11"])
                l_adv = sum(F.relu(1.0 - fo).mean() for fo in fake_outs) / float(max(1, len(fake_outs)))
            finally:
                for p, req in zip(discriminator.parameters(), disc_req_prev):
                    p.requires_grad_(req)
            l_nce = compute_1_4_structural_patchnce_loss(p11_r["x_ff_01"], rec_r["he_01"], p11_r["m_biopsy_hull"])
            l_mtf = compute_relative_mtf_blur_loss(rec_r["he_01"], x_sub_01, p11_r["m_biopsy_hull"]) + 0.15 * self.ffl_iso(
                rec_r["he_01"], y_ref_sub
            )
            loss_g_real = (
                0.25 * rec_r["loss_eps"].float()
                + 1.20 * l_qm
                + 0.80 * l_csw
                + 0.35 * l_adv
                + 0.60 * l_nce
                + 0.50 * l_mtf
            )

        return {
            "loss_g": loss_g_real,
            "d_real_01": y_ref_sub.detach(),
            "d_fake_01": rec_r["he_01"].detach(),
            "timesteps": timesteps_r.detach(),
            "stream": "real_sdedit",
        }


# ==============================================================================
# Slot B Unified Pivot P1 Training Runner (`train.py` & Standalone Integration)
# ==============================================================================


class _CompactGeneratorStateAdapter:
    """Compact trainable-only checkpoint adapter (`~35 MB` vs `2.6 GB`) for `SlotBCheckpointManager`."""

    def __init__(self, gen: CTUMPGuidedDVSTGenerator) -> None:
        self._gen = gen

    def named_parameters(self):
        return self._gen.named_parameters()

    def named_buffers(self):
        return self._gen.named_buffers()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        flat: Dict[str, torch.Tensor] = {}
        for k, v in self._gen.cone_calibrator.state_dict().items():
            flat[f"cone_calibrator.{k}"] = v.detach().cpu()
        for k, v in self._gen.dry_transmittance_adapter.state_dict().items():
            flat[f"dry_transmittance_adapter.{k}"] = v.detach().cpu()
        if self._gen.od_refiner_4x is not None:
            for k, v in self._gen.od_refiner_4x.state_dict().items():
                flat[f"od_refiner_4x.{k}"] = v.detach().cpu()
        for name, p in self._gen.unet.named_parameters():
            is_dora = any(tok in name for tok in ("lora_A", "lora_B", ".m"))
            is_adap = name in self._gen._adapter_param_names
            if p.requires_grad or is_dora or is_adap:
                flat[f"unet.{name}"] = p.detach().cpu()
        flat["tone_prompt_bank"] = self._gen.tone_prompt_bank.detach().cpu()
        return flat

    def load_state_dict(self, payload: Dict[str, Any], strict: bool = True) -> None:
        _ = strict
        if "cone_calibrator" in payload and isinstance(payload["cone_calibrator"], dict):
            self._gen.cone_calibrator.load_state_dict(payload["cone_calibrator"], strict=False)
            if isinstance(payload.get("dry_transmittance_adapter"), dict):
                self._gen.dry_transmittance_adapter.load_state_dict(payload["dry_transmittance_adapter"], strict=False)
            if self._gen.od_refiner_4x is not None and isinstance(payload.get("od_refiner_4x"), dict):
                self._gen.od_refiner_4x.load_state_dict(payload["od_refiner_4x"], strict=False)
            if isinstance(payload.get("tone_prompt_bank"), torch.Tensor):
                self._gen.register_buffer(
                    "tone_prompt_bank",
                    payload["tone_prompt_bank"].to(device=self._gen.tone_prompt_bank.device, dtype=torch.float32).clone(),
                )
            unet_map = dict(self._gen.unet.named_parameters())
            for name, tensor in (payload.get("unet_trainable") or {}).items():
                if name in unet_map:
                    unet_map[name].data.copy_(tensor.to(device=unet_map[name].device, dtype=unet_map[name].dtype))
            return

        cc_sd = {
            k[len("cone_calibrator.") :]: v
            for k, v in payload.items()
            if k.startswith("cone_calibrator.") and isinstance(v, torch.Tensor)
        }
        if cc_sd:
            self._gen.cone_calibrator.load_state_dict(cc_sd, strict=False)
        dta_sd = {
            k[len("dry_transmittance_adapter.") :]: v
            for k, v in payload.items()
            if k.startswith("dry_transmittance_adapter.") and isinstance(v, torch.Tensor)
        }
        if dta_sd:
            self._gen.dry_transmittance_adapter.load_state_dict(dta_sd, strict=False)
        if self._gen.od_refiner_4x is not None:
            ref_sd = {
                k[len("od_refiner_4x.") :]: v
                for k, v in payload.items()
                if k.startswith("od_refiner_4x.") and isinstance(v, torch.Tensor)
            }
            if ref_sd:
                self._gen.od_refiner_4x.load_state_dict(ref_sd, strict=False)
        if isinstance(payload.get("tone_prompt_bank"), torch.Tensor):
            self._gen.register_buffer(
                "tone_prompt_bank",
                payload["tone_prompt_bank"].to(device=self._gen.tone_prompt_bank.device, dtype=torch.float32).clone(),
            )
        unet_map = dict(self._gen.unet.named_parameters())
        for k, tensor in payload.items():
            if k.startswith("unet.") and isinstance(tensor, torch.Tensor):
                u_name = k[len("unet.") :]
                if u_name in unet_map:
                    unet_map[u_name].data.copy_(tensor.to(device=unet_map[u_name].device, dtype=unet_map[u_name].dtype))


def build_p1_optimizer_g(
    gen: CTUMPGuidedDVSTGenerator,
    stage: str,
    lr_calibrator: float = 2.0e-4,
    lr_dora: float = 2.0e-5,
) -> torch.optim.AdamW:
    """Build differential-LR `AdamW` for `'cone_warmup'` or `'joint_dora'`."""
    cal_params: List[nn.Parameter] = [p for p in gen.cone_calibrator.parameters() if p.requires_grad]
    cal_params.extend([p for p in gen.dry_transmittance_adapter.parameters() if p.requires_grad])
    if gen.od_refiner_4x is not None:
        cal_params.extend([p for p in gen.od_refiner_4x.parameters() if p.requires_grad])

    cal_lr = float(lr_calibrator if stage == "cone_warmup" else lr_calibrator * 0.5)
    groups: List[Dict[str, Any]] = [
        {"params": cal_params, "lr": cal_lr, "base_lr": cal_lr, "weight_decay": 1e-4}
    ]
    if stage != "cone_warmup":
        dit_params = [p for p in gen.unet.parameters() if p.requires_grad]
        if dit_params:
            groups.append(
                {"params": dit_params, "lr": float(lr_dora), "base_lr": float(lr_dora), "weight_decay": 1e-4}
            )
    return torch.optim.AdamW(groups, betas=(0.9, 0.99))


def _sync_dir_atomic(src_dir: Optional[Union[str, Path]], dst_dir: Path, step: int) -> None:
    if not src_dir:
        return
    src_p = Path(src_dir)
    if not src_p.is_dir():
        return
    for fpath in sorted(src_p.rglob("*")):
        if fpath.is_file():
            rel = fpath.relative_to(src_p)
            atomic_copy_verified(fpath, dst_dir / rel, metadata={"step": int(step)})


def run_pivot_p1_slot_b_training(
    *,
    job_id: str,
    magnification: str,
    data_roots: Sequence[Union[str, Path]],
    manifest_path: Union[str, Path],
    local_work_dir: Union[str, Path],
    drive_run_dir: Optional[Union[str, Path]] = None,
    resume_ckpt: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    batch_size: int = 2,
    grad_accum_steps: int = 2,
    num_workers: int = 0,
    max_steps: int = 1200,
    cone_warmup_steps: int = 150,
    eval_every_steps: int = 250,
    ckpt_every_steps: int = 250,
    dora_rank: int = 16,
    num_inference_steps: int = 8,
    lr_calibrator: float = 2.0e-4,
    lr_dora: float = 2.0e-5,
    lr_disc: float = 1.0e-4,
    ema_sigma_rel: float = 0.075,
    precision: str = "auto",
    time_limit_sec: float = 0.0,
    max_val_unpaired: int = 24,
    max_val_paired: int = 12,
    allow_download: bool = False,
    smoke: bool = False,
    seed: int = 2026,
    dvst_repo_dir: Union[str, Path] = DEFAULT_DVST_REPO_DIR,
    pretrained_dir: Union[str, Path] = DEFAULT_DVST_WEIGHTS_DIR,
    drive_weights_cache: Union[str, Path] = DEFAULT_DRIVE_WEIGHTS_CACHE,
    injected_generator: Optional[CTUMPGuidedDVSTGenerator] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Execute full `Pivot P1` Two-Stream training + 7-gate `VAL` + `1:1` `val_preds/` export."""
    from . import data_eval

    cv2.setNumThreads(0)
    if int(num_workers) == 0:
        torch.set_num_threads(max(2, min(8, os.cpu_count() or 4)))
    data_eval.guard_no_test_split("train")
    data_eval.guard_no_test_split("val")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    mag = data_eval.normalize_magnification(magnification)
    precision_g = PrecisionRuntime.auto_detect(requested=precision, device=device)
    precision_d = PrecisionRuntime.auto_detect(requested=precision, device=device)
    dev = precision_g.device

    work_dir = Path(local_work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    panels_local_dir = work_dir / "panels"
    panels_local_dir.mkdir(parents=True, exist_ok=True)

    train_data_cfg = data_eval.SlotBTrainDataConfig(
        data_roots=[str(Path(r)) for r in data_roots],
        manifest_path=str(manifest_path),
        magnification=mag,
        modes=("unpaired",),
        patch_size=int(patch_size),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        seed=int(seed),
    )
    loaders_bundle = data_eval.build_slot_b_train_loaders(train_data_cfg)
    unpaired_loader = loaders_bundle["unpaired_loader"]
    assert unpaired_loader is not None
    manifest_sha = str(loaders_bundle.get("manifest_sha256", ""))

    # Optional 30% cross-scale 10X -> 4X Airy-PSF optical pair stream from train split only (`PIVOT_PLAN.md` §2.2.4)
    aux_10x_iter: Optional[Iterator[Dict[str, Any]]] = None
    if mag == "4X":
        cand_10x_roots = [Path(r).parent / "10X" for r in data_roots if (Path(r).parent / "10X").is_dir()]
        if cand_10x_roots:
            try:
                aux_cfg = data_eval.SlotBTrainDataConfig(
                    data_roots=[str(p) for p in cand_10x_roots],
                    manifest_path=str(manifest_path),
                    magnification="10X",
                    modes=("unpaired",),
                    patch_size=int(patch_size),
                    batch_size=int(batch_size),
                    num_workers=0,
                    seed=int(seed) + 101,
                )
                aux_bundle = data_eval.build_slot_b_train_loaders(aux_cfg)
                aux_loader = aux_bundle.get("unpaired_loader")
                if aux_loader is not None:
                    def _inf_aux() -> Iterator[Dict[str, Any]]:
                        ep_a = 1
                        while True:
                            if hasattr(aux_loader.dataset, "set_epoch"):
                                aux_loader.dataset.set_epoch(ep_a)
                            for b_a in aux_loader:
                                yield b_a
                            ep_a += 1

                    aux_10x_iter = _inf_aux()
            except Exception:
                aux_10x_iter = None

    def _inf_unpaired(start_ep: int = 1) -> Iterator[Tuple[int, Dict[str, Any]]]:
        ep = max(1, int(start_ep))
        while True:
            if hasattr(unpaired_loader.dataset, "set_epoch"):
                unpaired_loader.dataset.set_epoch(ep)
            for b_u in unpaired_loader:
                yield ep, b_u
            ep += 1

    first_batch = next(iter(unpaired_loader))
    y0_01 = (first_batch["he"].to(dev).float() * 0.5 + 0.5).clamp(0.0, 1.0)

    degrad_module = Phase0AntiStegoDegradModule(magnification=mag, hidden_dim=32).to(dev).eval()
    for p in degrad_module.parameters():
        p.requires_grad_(False)
    phase0_audit: Dict[str, Any] = {}
    if hasattr(degrad_module, "audit_steganography"):
        phase0_audit = degrad_module.audit_steganography(y0_01)

    if injected_generator is not None:
        raw_generator = injected_generator
    else:
        p1_cfg = PivotP1Config(
            magnification=mag,
            dora_rank=int(dora_rank),
            dora_alpha=float(dora_rank),
            dora_last_n_blocks=8,
            num_inference_steps=int(num_inference_steps),
            guidance_scale=(1.35, 1.35),
            cone_warmup_steps=int(cone_warmup_steps),
            dvst_repo_dir=str(dvst_repo_dir),
            pretrained_dir=str(pretrained_dir),
            drive_weights_cache=str(drive_weights_cache),
            allow_download=bool(allow_download),
            gradient_checkpointing=True,
            seed=int(seed),
        )
        raw_generator = CTUMPGuidedDVSTGenerator(p1_cfg)

    # Enable full trainable set before creating CPU PostHocEMA so EMA tracks DoRA + Calibrator (`0` extra GPU VRAM)
    raw_generator.set_p1_stage("joint_dora")
    ema = PostHocEMA(
        raw_generator,
        default_sigma_rel=float(ema_sigma_rel),
        max_snapshots=6,
        track_trainable_only=True,
    )
    generator = raw_generator.to(dev)
    if injected_generator is None:
        generator.populate_tone_bank_from_train_he(y0_01)

    discriminator = MultiScaleSpectralPatchDiscriminator(in_channels=3, base_channels=32, num_scales=3).to(dev)
    loss_suite = PivotP1LossSuite(magnification=mag, allow_download=bool(allow_download)).to(dev)

    run_cfg_dict = {
        "slot": "slot_b",
        "job_id": job_id,
        "method_id": "p1_dvst_ctump_guided",
        "arch_variant": f"dvst_ffpe2he_dora_r{int(dora_rank)}",
        "magnification": mag,
        "patch_size": int(patch_size),
        "manifest_sha256": manifest_sha,
        "max_steps": int(max_steps),
        "cone_warmup_steps": int(cone_warmup_steps),
        "num_inference_steps": int(num_inference_steps),
        "smoke": bool(smoke),
    }
    ckpt_mgr = SlotBCheckpointManager(
        local_work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        config=run_cfg_dict,
    )
    compact_adapter = _CompactGeneratorStateAdapter(generator)

    default_init_stage = "cone_warmup" if int(cone_warmup_steps) > 0 else "joint_dora"
    saved_stage = default_init_stage
    saved_opt_g_compatible = True
    cand_ckpt = ckpt_mgr.find_resume_candidate(explicit_path=resume_ckpt)
    if cand_ckpt is not None:
        try:
            peek_payload = torch.load(cand_ckpt, map_location="cpu", weights_only=False)
            peek_step = int(peek_payload.get("step", 0))
            fallback_st = (
                "cone_warmup"
                if (int(cone_warmup_steps) > 0 and peek_step <= int(cone_warmup_steps))
                else "joint_dora"
            )
            saved_stage = str((peek_payload.get("extra_state") or {}).get("stage") or fallback_st).strip().lower()
            peek_opt_g = ((peek_payload.get("optimizers") or {}).get("opt_g") or {}).get("param_groups")
            if isinstance(peek_opt_g, list):
                generator.set_p1_stage(saved_stage)
                probe_opt = build_p1_optimizer_g(
                    generator, stage=saved_stage, lr_calibrator=lr_calibrator, lr_dora=lr_dora
                )
                if len(peek_opt_g) != len(probe_opt.param_groups) or any(
                    len(pg_s.get("params", ())) != len(pg_c.get("params", ()))
                    for pg_s, pg_c in zip(peek_opt_g, probe_opt.param_groups)
                ):
                    saved_opt_g_compatible = False
        except Exception:
            saved_stage = default_init_stage

    generator.set_p1_stage(saved_stage)
    opt_g = build_p1_optimizer_g(generator, stage=saved_stage, lr_calibrator=lr_calibrator, lr_dora=lr_dora)
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=float(lr_disc), betas=(0.5, 0.99), weight_decay=1e-4)

    opts_to_resume: Dict[str, torch.optim.Optimizer] = (
        {"opt_g": opt_g, "opt_d": opt_d} if saved_opt_g_compatible else {"opt_d": opt_d}
    )
    resume_info = ckpt_mgr.resume_if_available(
        model=compact_adapter,  # type: ignore[arg-type]
        ema=ema,
        optimizers=opts_to_resume,
        explicit_path=resume_ckpt,
    )
    start_step = int(resume_info["step"])
    epoch = max(1, int(resume_info["epoch"]) or 1)
    saved_disc = (resume_info.get("extra_state") or {}).get("discriminator")
    if isinstance(saved_disc, dict):
        discriminator.load_state_dict(saved_disc, strict=False)

    desired_next_stage = "cone_warmup" if (start_step + 1) <= int(cone_warmup_steps) else "joint_dora"
    if desired_next_stage != generator.current_stage:
        generator.set_p1_stage(desired_next_stage)
        opt_g = build_p1_optimizer_g(
            generator, stage=desired_next_stage, lr_calibrator=lr_calibrator, lr_dora=lr_dora
        )

    budget_guard = WallClockBudgetGuard(total_limit_sec=float(time_limit_sec))
    unpaired_iter = _inf_unpaired(start_ep=epoch)

    print(
        f"[slot_b:pivot_p1] Ready job={job_id} mag={mag} amp={precision_g.mode} device={dev} "
        f"start_step={start_step}/{max_steps} stage={generator.current_stage} dora_layers={generator.num_dora_injected}",
        flush=True,
    )

    # Optimal native tile size (512x512) with 25% 2D Hann overlap + Slide-Global Exterior Glass Lock (`v3.1`)!
    eval_tile = min(int(patch_size), 512)
    eval_tile = max(32, eval_tile)
    eval_ov = max(8, eval_tile // 4)
    oce_n = 1 if smoke else 2
    accum = max(1, int(grad_accum_steps))

    step = start_step
    stop_reason = "reached_max_steps"
    last_val_summary: Optional[Dict[str, Any]] = None

    while step < int(max_steps):
        if budget_guard.should_stop_training_for_final_eval():
            stop_reason = "wall_clock_eval_reserve_reached"
            break

        step += 1
        desired_stage = "cone_warmup" if step <= int(cone_warmup_steps) else "joint_dora"
        if desired_stage != generator.current_stage:
            generator.set_p1_stage(desired_stage)
            opt_g = build_p1_optimizer_g(
                generator, stage=desired_stage, lr_calibrator=lr_calibrator, lr_dora=lr_dora
            )
            print(f"[slot_b:pivot_p1] Stage transition -> {desired_stage} at step={step}", flush=True)

        generator.train()
        discriminator.train()
        opt_g.zero_grad(set_to_none=True)

        loss_g_acc = 0.0
        last_d_real: Optional[torch.Tensor] = None
        last_d_fake: Optional[torch.Tensor] = None
        last_stream = "paired_0px"

        for micro_i in range(accum):
            epoch, batch_u = next(unpaired_iter)
            x_real_m11 = batch_u["unstained"].to(dev, non_blocking=True)
            y_real_m11 = batch_u["he"].to(dev, non_blocking=True)

            # 30% cross-scale 10X -> 4X Airy-PSF optical pair enrichment on Stream 1 (train split only)
            micro_step_idx = step * accum + micro_i
            if (
                mag == "4X"
                and (micro_step_idx % 2 == 0)
                and aux_10x_iter is not None
                and float(torch.rand(1).item()) < 0.30
            ):
                b10 = next(aux_10x_iter)
                y10_01 = (b10["he"].to(dev, non_blocking=True).float() * 0.5 + 0.5).clamp(0.0, 1.0)
                y10_psf = isotropic_gaussian_blur_2d(y10_01, sigma=0.95)
                y10_4x = F.interpolate(
                    y10_psf,
                    size=y_real_m11.shape[-2:],
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp(0.0, 1.0)
                if y10_4x.shape[0] == y_real_m11.shape[0]:
                    y_real_m11 = y10_4x * 2.0 - 1.0

            with precision_g.autocast_backbone():
                step_out = loss_suite.execute_p1_microstep(
                    step_idx=micro_step_idx,
                    generator=generator,
                    discriminator=discriminator,
                    degrad_module=degrad_module,
                    x_real_m11=x_real_m11,
                    y_real_m11=y_real_m11,
                )
                micro_loss = step_out["loss_g"] / float(accum)

            precision_g.backward(micro_loss)
            loss_g_acc += float(micro_loss.detach().item())
            last_d_real = step_out["d_real_01"]
            last_d_fake = step_out["d_fake_01"]
            last_stream = str(step_out["stream"])

        trainable_g = [p for p in generator.parameters() if p.requires_grad]
        precision_g.optimizer_step(opt_g, clip_params=trainable_g, max_grad_norm=1.0)
        ema.update(generator)

        loss_d_val = 0.0
        if last_d_real is not None and last_d_fake is not None:
            opt_d.zero_grad(set_to_none=True)
            with precision_d.fp32_critical_section():
                loss_d = loss_suite.compute_discriminator_loss(discriminator, last_d_real, last_d_fake)
            precision_d.backward(loss_d)
            precision_d.optimizer_step(opt_d, clip_params=list(discriminator.parameters()), max_grad_norm=1.0)
            loss_d_val = float(loss_d.detach().item())

        log_every = 5 if smoke else 25
        if step == 1 or step % log_every == 0 or step == int(max_steps):
            vram_gb = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 2) if dev.type == "cuda" else 0.0
            print(
                f"[slot_b:pivot_p1] step={step}/{max_steps} stage={generator.current_stage} "
                f"stream={last_stream} loss_g={loss_g_acc:.4f} loss_d={loss_d_val:.4f} "
                f"vram_peak_gb={vram_gb:.2f} elapsed_s={budget_guard.elapsed_sec:.1f}",
                flush=True,
            )

        should_eval = (int(eval_every_steps) > 0 and step % int(eval_every_steps) == 0) or (
            not smoke and step == int(cone_warmup_steps) and int(cone_warmup_steps) >= 50
        )
        should_ckpt = int(ckpt_every_steps) > 0 and step % int(ckpt_every_steps) == 0

        if should_eval:
            print(f"[slot_b:pivot_p1] Starting VAL evaluation at step={step}...", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            ema.record_snapshot()
            local_val_preds = work_dir / "val_preds" / f"step_{step:06d}"
            with ema.apply_to_model(generator, sigma_rel=ema_sigma_rel) as eval_m:
                val_res = data_eval.evaluate_slot_b_on_val(
                    model=eval_m,
                    data_roots=data_roots,
                    manifest_path=manifest_path,
                    magnification=mag,
                    output_dir=panels_local_dir,
                    step=step,
                    patch_size=int(patch_size),
                    tile_size=eval_tile,
                    overlap=eval_ov,
                    oce_audit_samples=oce_n,
                    use_amp=(precision_g.mode == "bf16"),
                    max_val_unpaired=int(max_val_unpaired),
                    max_val_paired=int(max_val_paired),
                    allow_download=bool(allow_download),
                    device=str(dev),
                    save_preds_dir=local_val_preds,
                )
            last_val_summary = val_res
            print(
                f"[slot_b:pivot_p1] VAL step={step} J_rank={val_res['j_rank']:.4f} "
                f"all_gates_pass={val_res['gates']['all_pass']}",
                flush=True,
            )
            panel_local = val_res.get("panel_path")
            if panel_local and Path(panel_local).is_file() and ckpt_mgr.drive_run_dir != work_dir:
                atomic_copy_verified(
                    panel_local,
                    ckpt_mgr.drive_run_dir / "panels" / Path(panel_local).name,
                    metadata={"step": step},
                )
            save_info = ckpt_mgr.save_checkpoint(
                step=step,
                epoch=epoch,
                model=compact_adapter,  # type: ignore[arg-type]
                ema=ema,
                optimizers={"opt_g": opt_g, "opt_d": opt_d},
                val_report=val_res,
                j_rank=float(val_res["j_rank"]),
                all_gates_pass=bool(val_res["gates"]["all_pass"]),
                extra_state={
                    "stage": generator.current_stage,
                    "phase0_audit": phase0_audit,
                    "discriminator": {k: v.detach().cpu() for k, v in discriminator.state_dict().items()},
                },
                trainable_only_model=False,
            )
            if ckpt_mgr.drive_run_dir != work_dir and (smoke or save_info["is_new_best"] or step <= 250):
                _sync_dir_atomic(
                    val_res.get("val_preds_dir") or local_val_preds,
                    ckpt_mgr.drive_run_dir / "val_preds" / f"step_{step:06d}",
                    step=step,
                )
        elif should_ckpt:
            ema.record_snapshot()
            ckpt_mgr.save_checkpoint(
                step=step,
                epoch=epoch,
                model=compact_adapter,  # type: ignore[arg-type]
                ema=ema,
                optimizers={"opt_g": opt_g, "opt_d": opt_d},
                extra_state={
                    "stage": generator.current_stage,
                    "phase0_audit": phase0_audit,
                    "discriminator": {k: v.detach().cpu() for k, v in discriminator.state_dict().items()},
                },
                trainable_only_model=False,
            )

    if last_val_summary is None or int(last_val_summary.get("step", -1)) != step:
        print(f"[slot_b:pivot_p1] Final VAL evaluation at step={step}...", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        ema.record_snapshot()
        final_preds_dir = work_dir / "val_preds" / f"step_{step:06d}"
        with ema.apply_to_model(generator, sigma_rel=ema_sigma_rel) as eval_m:
            last_val_summary = data_eval.evaluate_slot_b_on_val(
                model=eval_m,
                data_roots=data_roots,
                manifest_path=manifest_path,
                magnification=mag,
                output_dir=panels_local_dir,
                step=step,
                patch_size=int(patch_size),
                tile_size=eval_tile,
                overlap=eval_ov,
                oce_audit_samples=oce_n,
                use_amp=(precision_g.mode == "bf16"),
                max_val_unpaired=int(max_val_unpaired),
                max_val_paired=int(max_val_paired),
                allow_download=bool(allow_download),
                device=str(dev),
                save_preds_dir=final_preds_dir,
            )
        panel_local = last_val_summary.get("panel_path")
        if panel_local and Path(panel_local).is_file() and ckpt_mgr.drive_run_dir != work_dir:
            atomic_copy_verified(
                panel_local,
                ckpt_mgr.drive_run_dir / "panels" / Path(panel_local).name,
                metadata={"step": step, "final": True},
            )
        ckpt_mgr.save_checkpoint(
            step=step,
            epoch=epoch,
            model=compact_adapter,  # type: ignore[arg-type]
            ema=ema,
            optimizers={"opt_g": opt_g, "opt_d": opt_d},
            val_report=last_val_summary,
            j_rank=float(last_val_summary["j_rank"]),
            all_gates_pass=bool(last_val_summary["gates"]["all_pass"]),
            extra_state={
                "stage": generator.current_stage,
                "phase0_audit": phase0_audit,
                "discriminator": {k: v.detach().cpu() for k, v in discriminator.state_dict().items()},
            },
            trainable_only_model=False,
        )
        if ckpt_mgr.drive_run_dir != work_dir:
            _sync_dir_atomic(
                last_val_summary.get("val_preds_dir") or final_preds_dir,
                ckpt_mgr.drive_run_dir / "val_preds" / f"step_{step:06d}",
                step=step,
            )

    summary = {
        "job_id": job_id,
        "method_id": "p1_dvst_ctump_guided",
        "magnification": mag,
        "final_step": step,
        "final_epoch": epoch,
        "stop_reason": stop_reason,
        "precision_mode": precision_g.mode,
        "elapsed_sec": round(budget_guard.elapsed_sec, 2),
        "phase0_audit": phase0_audit,
        "final_val": last_val_summary,
    }
    ckpt_mgr.publish_completed_marker(summary)
    return summary


__all__ = [
    "CTUMPBeerLambertConeCalibrator",
    "CTUMPGuidedDVSTGenerator",
    "DEFAULT_DRIVE_WEIGHTS_CACHE",
    "DEFAULT_DVST_REPO_DIR",
    "DEFAULT_DVST_WEIGHTS_DIR",
    "MAX_SRC_VECTOR_ANGLE_DEG",
    "PIVOT_P1_ALIASES",
    "PivotP1Config",
    "PivotP1LossSuite",
    "ResidualODRefiner4X",
    "build_p1_optimizer_g",
    "compute_1_4_structural_patchnce_loss",
    "compute_od_quantile_match_loss",
    "compute_relative_mtf_blur_loss",
    "compute_virtual_10x_scale_s",
    "downsample_od_lanczos_bicubic_antialias",
    "ensure_dvst_assets_on_colab",
    "flatfield_and_exterior_glass_mask_fp32",
    "inject_dora_into_last_dit_blocks",
    "run_pivot_p1_slot_b_training",
    "sample_x0_hat_timesteps_250_500",
]

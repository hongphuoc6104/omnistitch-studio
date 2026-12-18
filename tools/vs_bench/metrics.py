"""Comprehensive paired, misaligned-paired & unpaired evaluation suite for CTU_P virtual staining.

Implements both proposal-committed metrics and clinical/physics anti-hallucination gates:
1. Paired / Reference-Aligned Metrics:
   - PSNR (full & tissue-masked), Gaussian SSIM (full & tissue-masked), 5-scale MS-SSIM.
   - SCM (Structural Correlation Metric, Saleem et al. 2026) eliminating white-glass bias.
   - LPIPS & Shift-Tolerant DISTS perceptual distance (uses `lpips` when installed on Colab,
     with zero-download offline fallback to frozen Lunit SSL Pathology ResNet50 `bt_rn50_ep200`).
2. Unpaired Distributional Metrics:
   - Standard FID & unbiased cubic-polynomial KID (Bińkowski et al. ICLR 2018).
   - Pathology-domain `fid_pathology` & `kid_pathology` + Gaussian RBF `cmmd_pathology`
     + `histofid_floor_ratio` calibration (Bhat et al. 2026) on frozen Lunit SSL ResNet50
     or pluggable foundation encoders (`UNI`, `CONCH`, `Virchow2`, `Phikon-v2`, `CTransPath`).
   - Beer-Lambert / Macenko stain-vector angular error (deg) and 1D Wasserstein distances
     `W1(C_H)`, `W1(C_E)`, `W1(OD)` against real target H&E.
3. Reference-Free Physics & Anti-Hallucination Diagnostics:
   - `edge_corr_with_input` (3x3 Laplacian) & `sobel_corr_with_input` (anti-tinting gate).
   - `he_biphasic_sep`, `stroma_warm_eosin_frac`, `gray_mud_frac`, `lumen_white_pct`,
     `beer_lambert_residual` (AGENTS.md Stain Fidelity Invariant 4).
   - `tissue_mask_dice` (anti-hallucination in empty lumens/glass), `glass_cleanliness`.
   - `laplacian_var_255` & `lap_var_1k` strictly on 1:1 native pixels (AGENTS.md Invariant 2).
   - `spectral_anisotropy_ratio` (2D-FFT high-frequency angular ratio catching Turing stripes).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy import linalg as sp_linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from .data import (
    STUDIO_ROOT,
    WORKSPACE_ROOT,
    compute_adaptive_tissue_glass_masks,
    contained_path,
    load_native_rgb_01,
    white_balance_he_and_chromatic_mask,
)

DEFAULT_BT_RN50_WEIGHTS = STUDIO_ROOT / "data" / "external_weights" / "bt_rn50_ep200.torch"
COLAB_BT_RN50_CANDIDATES = (
    Path("/content/local_weights/bt_rn50_ep200.torch"),
    Path("/content/ctup_work/weights/bt_rn50_ep200.torch"),
    Path("/content/drive/MyDrive/CTU_P_HistoSynth_v90/external_weights/bt_rn50_ep200.torch"),
    Path("/content/drive/MyDrive/Nckh/bt_rn50_ep200.torch"),
)
LUNIT_BT_RN50_RELEASE_URL = (
    "https://github.com/lunit-io/benchmark-ssl-pathology/releases/download/"
    "pretrained-weights/bt_rn50_ep200.torch"
)

# Canonical Ruifrok & Johnston / CTU_P Beer-Lambert absorption vectors & slide white I0
CANONICAL_V_H = (0.650, 0.704, 0.286)
CANONICAL_V_E = (0.072, 0.990, 0.105)
SLIDE_I0_RGB = (0.965, 0.965, 0.970)

_LAPLACIAN_3X3 = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)
_SOBEL_X = torch.tensor(
    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor(
    [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
).view(1, 1, 3, 3)


def to_rgb_01_bchw(image: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
    """Convert NumPy HWC (`uint8`/`uint16`/`float`) or Torch `[-1,1]`/`[0,1]` to `(B,3,H,W)` `[0,1]`."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.ndim == 3:
            if arr.shape[0] == 3 and arr.shape[-1] != 3:
                arr = np.transpose(arr, (1, 2, 0))
            arr = arr[None, ...]
        if arr.dtype == np.uint8:
            t = torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0
        elif arr.dtype == np.uint16:
            t = torch.from_numpy(np.ascontiguousarray(arr)).float() / 65535.0
        else:
            t = torch.from_numpy(np.ascontiguousarray(arr)).float()
            if float(t.max().item()) > 2.0:
                t = t / 255.0
            elif float(t.min().item()) < -0.05:
                t = (t + 1.0) * 0.5
        if t.shape[-1] in (3, 4) and t.shape[1] not in (3, 4):
            t = t.permute(0, 3, 1, 2)
        return t[:, :3].clamp(0.0, 1.0)

    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Unsupported image type {type(image)}")
    t = image.detach().float()
    if t.ndim == 3:
        if t.shape[0] not in (1, 3, 4) and t.shape[-1] in (3, 4):
            t = t.permute(2, 0, 1)
        t = t.unsqueeze(0)
    elif t.ndim == 4 and t.shape[1] not in (1, 3, 4) and t.shape[-1] in (3, 4):
        t = t.permute(0, 3, 1, 2)
    if t.shape[1] == 1:
        t = t.repeat(1, 3, 1, 1)
    t = t[:, :3]
    if float(t.min().item()) < -0.05:
        t = (t + 1.0) * 0.5
    elif float(t.max().item()) > 2.0:
        t = t / 255.0
    return t.clamp(0.0, 1.0)


def _gaussian_1d_kernel(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return g / g.sum()


def _gaussian_filter_2d(x: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    c = x.shape[1]
    k1d = _gaussian_1d_kernel(window_size, sigma, x.device, x.dtype)
    kh = k1d.view(1, 1, 1, window_size).expand(c, 1, 1, window_size)
    kv = k1d.view(1, 1, window_size, 1).expand(c, 1, window_size, 1)
    pad = window_size // 2
    out = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    out = F.conv2d(out, kh, groups=c)
    out = F.conv2d(out, kv, groups=c)
    return out


@torch.no_grad()
def compute_psnr(
    pred_01: torch.Tensor,
    ref_01: torch.Tensor,
    mask_01: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute full-frame and tissue-masked PSNR (dB) on `[0, 1]` RGB tensors."""
    p = to_rgb_01_bchw(pred_01)
    r = to_rgb_01_bchw(ref_01).to(p.device)
    sq_err = (p - r) ** 2
    mse_full = float(sq_err.mean().item())
    psnr_full = 100.0 if mse_full <= 1e-10 else float(-10.0 * math.log10(mse_full))

    if mask_01 is None:
        _, mask_01 = compute_adaptive_tissue_glass_masks(r)
    m = (mask_01.to(p.device).float() > 0.35).float()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    denom = float((m.sum() * p.shape[1]).item())
    if denom >= 16.0:
        mse_t = float(((sq_err * m).sum()).item()) / denom
        psnr_tissue = 100.0 if mse_t <= 1e-10 else float(-10.0 * math.log10(mse_t))
    else:
        psnr_tissue = psnr_full

    return {
        "psnr": round(psnr_full, 4),
        "psnr_tissue": round(psnr_tissue, 4),
    }


@torch.no_grad()
def compute_ssim_and_scm(
    pred_01: torch.Tensor,
    ref_01: torch.Tensor,
    mask_01: Optional[torch.Tensor] = None,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Dict[str, float]:
    """Compute Gaussian SSIM (full & tissue-masked) and HistDiT SCM (white-glass invariant)."""
    p = to_rgb_01_bchw(pred_01)
    r = to_rgb_01_bchw(ref_01).to(p.device)
    _, _, h, w = p.shape
    win = min(window_size, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1)
    win = max(3, win)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu1 = _gaussian_filter_2d(p, win, sigma)
    mu2 = _gaussian_filter_2d(r, win, sigma)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = torch.clamp(_gaussian_filter_2d(p * p, win, sigma) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(_gaussian_filter_2d(r * r, win, sigma) - mu2_sq, min=0.0)
    sigma12 = _gaussian_filter_2d(p * r, win, sigma) - mu12

    lum_term = (2.0 * mu12 + c1) / (mu1_sq + mu2_sq + c1)
    cs_term = (2.0 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = (lum_term * cs_term).mean(dim=1, keepdim=True)
    scm_map = cs_term.mean(dim=1, keepdim=True)

    ssim_full = float(ssim_map.mean().item())
    scm_full = float(scm_map.mean().item())

    if mask_01 is None:
        _, mask_01 = compute_adaptive_tissue_glass_masks(r)
    m = (mask_01.to(p.device).float() > 0.35).float()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    m_sum = float(m.sum().item())
    if m_sum >= 16.0:
        ssim_tissue = float(((ssim_map * m).sum()).item()) / m_sum
        scm_tissue = float(((scm_map * m).sum()).item()) / m_sum
    else:
        ssim_tissue = ssim_full
        scm_tissue = scm_full

    return {
        "ssim": round(ssim_full, 4),
        "ssim_tissue": round(ssim_tissue, 4),
        "scm": round(scm_tissue, 4),
    }


@torch.no_grad()
def compute_ms_ssim(pred_01: torch.Tensor, ref_01: torch.Tensor) -> float:
    """Compute multi-scale SSIM (up to 5 scales depending on patch spatial size)."""
    p = to_rgb_01_bchw(pred_01)
    r = to_rgb_01_bchw(ref_01).to(p.device)
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    mcs_list: List[torch.Tensor] = []
    ssim_last = torch.tensor(1.0, device=p.device)

    levels = 0
    for idx in range(len(weights)):
        if min(p.shape[-2], p.shape[-1]) < 15:
            break
        levels += 1
        mu1 = _gaussian_filter_2d(p, 11, 1.5)
        mu2 = _gaussian_filter_2d(r, 11, 1.5)
        s1_sq = torch.clamp(_gaussian_filter_2d(p * p, 11, 1.5) - mu1 * mu1, min=0.0)
        s2_sq = torch.clamp(_gaussian_filter_2d(r * r, 11, 1.5) - mu2 * mu2, min=0.0)
        s12 = _gaussian_filter_2d(p * r, 11, 1.5) - mu1 * mu2

        c1, c2 = 0.01 ** 2, 0.03 ** 2
        cs = ((2.0 * s12 + c2) / (s1_sq + s2_sq + c2)).clamp(min=1e-6).mean()
        lum = ((2.0 * mu1 * mu2 + c1) / (mu1 * mu1 + mu2 * mu2 + c1)).clamp(min=1e-6).mean()
        mcs_list.append(cs)
        ssim_last = lum * cs
        if idx < len(weights) - 1:
            p = F.avg_pool2d(p, kernel_size=2, stride=2)
            r = F.avg_pool2d(r, kernel_size=2, stride=2)

    if levels == 0:
        return compute_ssim_and_scm(p, r)["ssim"]
    w_used = torch.tensor(weights[:levels], device=p.device, dtype=torch.float32)
    w_used = w_used / w_used.sum()
    prod = torch.tensor(1.0, device=p.device)
    for i in range(levels - 1):
        prod = prod * (mcs_list[i] ** w_used[i])
    prod = prod * (ssim_last.clamp(min=1e-6) ** w_used[levels - 1])
    return round(float(prod.item()), 4)


class PathologyFeatureExtractor(nn.Module):
    """Pluggable frozen feature & multi-scale perceptual extractor for FID/KID/LPIPS/DISTS.

    Supports:
        - ``"lunit_bt_rn50"``: Lunit SSL Pathology BarlowTwins ResNet50 (`bt_rn50_ep200.torch`,
          open weights pre-staged in `omnistitch-studio/data/external_weights/`, zero network!).
        - ``"inception_v3"``: Standard ImageNet InceptionV3 2048-D pool features (uses local
          checkpoint or Colab cache when `allow_download=True`; never downloads on local rule #29).
        - ``"custom"``: Any user/Colab foundation encoder (`UNI`, `CONCH`, `Virchow2`,
          `Phikon-v2`, `CTransPath`) passed as `custom_fn(rgb_01_bchw) -> (B, D)`.
    """

    def __init__(
        self,
        backend: str = "lunit_bt_rn50",
        weights_path: Optional[Union[str, Path]] = None,
        allow_download: bool = False,
        custom_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.allow_download = bool(allow_download)
        self.custom_fn = custom_fn
        self.loaded_source = "uninitialized"
        self.device_obj = torch.device(device) if device is not None else torch.device("cpu")

        self.register_buffer(
            "im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.resnet: Optional[nn.Module] = None
        self.inception: Optional[nn.Module] = None

        if backend == "custom":
            if custom_fn is None:
                raise ValueError("custom_fn must be provided when backend='custom'")
            self.loaded_source = "custom_foundation_fn"
        elif backend == "lunit_bt_rn50":
            self._init_lunit_rn50(weights_path)
        elif backend == "inception_v3":
            self._init_inception(weights_path)
        elif backend in (
            "phikon_v2",
            "ctranspath",
            "lunit_dino_vits16",
            "kaiko_vitb8",
            "kaiko_midnight",
            "plip",
        ):
            self._init_colab_foundation_encoder(backend, weights_path)
        else:
            raise ValueError(f"Unsupported backend {backend!r}")

        self.to(self.device_obj)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _init_lunit_rn50(self, weights_path: Optional[Union[str, Path]]) -> None:
        torch.manual_seed(2026)
        rn = tv_models.resnet50(weights=None)
        candidates: List[Path] = []
        if weights_path is not None:
            candidates.append(Path(weights_path))
        candidates.append(DEFAULT_BT_RN50_WEIGHTS)
        candidates.extend(COLAB_BT_RN50_CANDIDATES)

        if self.allow_download and not any(p.is_file() for p in candidates):
            dl_dst = Path("/content/local_weights/bt_rn50_ep200.torch")
            if Path("/content").is_dir():
                try:
                    dl_dst.parent.mkdir(parents=True, exist_ok=True)
                    torch.hub.download_url_to_file(LUNIT_BT_RN50_RELEASE_URL, str(dl_dst), progress=False)
                    candidates.insert(0, dl_dst)
                except Exception:
                    pass

        for ckpt_p in candidates:
            if ckpt_p.is_file():
                try:
                    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                except Exception:
                    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    for key in ("state_dict", "model", "teacher", "backbone", "encoder"):
                        if key in ckpt and isinstance(ckpt[key], dict):
                            ckpt = ckpt[key]
                            break
                    cleaned = {}
                    for k, v in ckpt.items():
                        nk = k
                        for pref in ("module.", "backbone.", "encoder."):
                            if nk.startswith(pref):
                                nk = nk[len(pref) :]
                        if not nk.startswith("fc."):
                            cleaned[nk] = v
                    rn.load_state_dict(cleaned, strict=False)
                    self.loaded_source = f"lunit_bt_rn50:{ckpt_p.name}"
                    break
        else:
            self.loaded_source = "resnet50_deterministic_offline"
        self.resnet = rn

    def _init_inception(self, weights_path: Optional[Union[str, Path]]) -> None:
        if weights_path is not None and Path(weights_path).is_file():
            inc = tv_models.inception_v3(weights=None, aux_logits=False, init_weights=False)
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
            inc.load_state_dict(sd, strict=False)
            inc.fc = nn.Identity()
            self.inception = inc
            self.loaded_source = f"inception_v3:{Path(weights_path).name}"
            return
        if self.allow_download:
            inc = tv_models.inception_v3(
                weights=tv_models.Inception_V3_Weights.IMAGENET1K_V1,
                aux_logits=True,
            )
            inc.fc = nn.Identity()
            self.inception = inc
            self.loaded_source = "inception_v3:IMAGENET1K_V1"
            return
        # Strictly zero local downloads (Rule #29): check if already cached in torch hub dir
        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        cached = list(hub_dir.glob("inception_v3_google-*.pth")) if hub_dir.is_dir() else []
        if cached:
            inc = tv_models.inception_v3(weights=None, aux_logits=True, init_weights=False)
            sd = torch.load(cached[0], map_location="cpu", weights_only=True)
            inc.load_state_dict(sd, strict=False)
            inc.fc = nn.Identity()
            self.inception = inc
            self.loaded_source = f"inception_v3_cached:{cached[0].name}"
        else:
            # Fallback to Lunit ResNet50 2048-D pool when offline with no cached InceptionV3
            self._init_lunit_rn50(None)
            self.loaded_source = f"offline_proxy_{self.loaded_source}"

    def _init_colab_foundation_encoder(
        self, backend: str, weights_path: Optional[Union[str, Path]]
    ) -> None:
        """Load zero-gated pathology foundation models on Colab (`allow_download=True`) or local weights.

        Supported zero-gated encoders recommended by @lit-foundation (#85) and @lit-eval (#91):
            - `phikon_v2`: `owkin/phikon-v2` (stain-sensitive ViT-L/16 DINOv2)
            - `ctranspath`: `hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath` (10X 1.0 mpp ConvStem+Swin)
            - `lunit_dino_vits16`: `hf-hub:1aurent/vit_small_patch16_224.lunit_dino` (384-D decoupled from bt_rn50)
            - `kaiko_vitb8`: `hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms` (5X-40X)
        """
        if not self.allow_download and (weights_path is None or not Path(weights_path).exists()):
            # Strictly respect Local Disk & Network Rule #29 when allow_download=False
            self._init_lunit_rn50(None)
            self.loaded_source = f"offline_fallback_for_{backend}:{self.loaded_source}"
            return

        if backend in ("phikon_v2", "kaiko_midnight", "plip"):
            from transformers import AutoModel  # type: ignore

            default_repos = {
                "phikon_v2": "owkin/phikon-v2",
                "kaiko_midnight": "kaiko-ai/midnight",
                "plip": "vinid/plip",
            }
            src = str(weights_path) if weights_path is not None else default_repos[backend]
            hf_model = AutoModel.from_pretrained(src).eval().to(self.device_obj)

            def _run_hf(x_01: torch.Tensor) -> torch.Tensor:
                x_224 = F.interpolate(x_01, size=(224, 224), mode="bilinear", align_corners=False)
                if backend == "kaiko_midnight":
                    xn = (x_224 - 0.5) / 0.5
                elif backend == "plip":
                    c_mu = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x_01.device).view(1, 3, 1, 1)
                    c_sd = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x_01.device).view(1, 3, 1, 1)
                    xn = (x_224 - c_mu) / c_sd
                    if hasattr(hf_model, "get_image_features"):
                        return hf_model.get_image_features(pixel_values=xn)
                else:
                    xn = (x_224 - self.im_mean.to(x_01.device)) / self.im_std.to(x_01.device)
                out = hf_model(pixel_values=xn)
                return out.last_hidden_state[:, 0, :]

            self.custom_fn = _run_hf
            self.loaded_source = f"{backend}:{src}"
            return

        import timm  # type: ignore

        timm_map = {
            "ctranspath": ("hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath", False),
            "lunit_dino_vits16": ("hf-hub:1aurent/vit_small_patch16_224.lunit_dino", False),
            "kaiko_vitb8": ("hf-hub:1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms", True),
        }
        hub_id, half_norm = timm_map[backend]
        vit_m = timm.create_model(hub_id, pretrained=(weights_path is None), num_classes=0)
        if weights_path is not None and Path(weights_path).is_file():
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
            vit_m.load_state_dict(sd, strict=False)
        vit_m.eval()
        vit_m.to(self.device_obj)

        def _run_timm(x_01: torch.Tensor) -> torch.Tensor:
            x_224 = F.interpolate(x_01, size=(224, 224), mode="bilinear", align_corners=False)
            if half_norm:
                xn = (x_224 - 0.5) / 0.5
            else:
                xn = (x_224 - self.im_mean.to(x_01.device)) / self.im_std.to(x_01.device)
            emb = vit_m(xn)
            if backend == "lunit_dino_vits16":
                emb = emb.reshape(emb.shape[0], -1)
                emb = F.normalize(emb, p=2, dim=1) * math.sqrt(float(emb.shape[1]))
            return emb

        self.custom_fn = _run_timm
        self.loaded_source = f"{backend}:{hub_id}"

    def train(self, mode: bool = True) -> "PathologyFeatureExtractor":
        return super().train(False)

    @torch.no_grad()
    def extract_multiscale_maps(self, rgb_01: torch.Tensor) -> List[torch.Tensor]:
        """Extract intermediate spatial feature maps `[f1, f2, f3]` for LPIPS/DISTS."""
        x = to_rgb_01_bchw(rgb_01).to(self.device_obj)
        if max(x.shape[-2], x.shape[-1]) > 1024:
            scale = 1024.0 / float(max(x.shape[-2], x.shape[-1]))
            nh = max(64, int(round(x.shape[-2] * scale)))
            nw = max(64, int(round(x.shape[-1] * scale)))
            x = F.interpolate(x, size=(nh, nw), mode="area")
        if self.resnet is None:
            self._init_lunit_rn50(None)
            assert self.resnet is not None
            self.resnet.to(self.device_obj).eval()

        xn = (x - self.im_mean) / self.im_std
        h = self.resnet.conv1(xn)
        h = self.resnet.bn1(h)
        h = self.resnet.relu(h)
        h = self.resnet.maxpool(h)
        f1 = self.resnet.layer1(h)
        f2 = self.resnet.layer2(f1)
        f3 = self.resnet.layer3(f2)
        return [f1, f2, f3]

    @torch.no_grad()
    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Extract 2D global embedding `(B, D)` for FID/KID/CMMD."""
        x = to_rgb_01_bchw(rgb_01).to(self.device_obj)
        if self.custom_fn is not None:
            emb = self.custom_fn(x)
            return emb.reshape(emb.shape[0], -1).float().cpu()

        if self.inception is not None:
            x_inc = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            xn = (x_inc - 0.5) / 0.5
            out = self.inception(xn)
            if hasattr(out, "logits"):
                out = out.logits
            return out.reshape(out.shape[0], -1).float().cpu()

        assert self.resnet is not None
        if max(x.shape[-2], x.shape[-1]) > 512:
            x = F.interpolate(x, size=(256, 256), mode="area")
        xn = (x - self.im_mean) / self.im_std
        h = self.resnet.conv1(xn)
        h = self.resnet.bn1(h)
        h = self.resnet.relu(h)
        h = self.resnet.maxpool(h)
        h = self.resnet.layer1(h)
        h = self.resnet.layer2(h)
        h = self.resnet.layer3(h)
        h = self.resnet.layer4(h)
        pooled = self.resnet.avgpool(h).flatten(1)
        if "deterministic_offline" in self.loaded_source:
            pooled = F.normalize(pooled, p=2, dim=1) * math.sqrt(float(pooled.shape[1]))
        return pooled.float().cpu()


@torch.no_grad()
def compute_perceptual_lpips_and_dists(
    pred_01: torch.Tensor,
    ref_01: torch.Tensor,
    extractor: Optional[PathologyFeatureExtractor] = None,
    allow_download: bool = False,
) -> Dict[str, Any]:
    """Compute spatial LPIPS distance and shift-tolerant DISTS distance.

    Uses official `lpips` package if already installed and cached (or `allow_download=True`
    on Colab); otherwise computes unit-normalized multi-scale spatial feature L2 distance
    and DISTS structure+texture distance on frozen Lunit Pathology ResNet50 (0 downloads).
    """
    p = to_rgb_01_bchw(pred_01)
    r = to_rgb_01_bchw(ref_01)

    lpips_val: Optional[float] = None
    lpips_backend = "pathology_rn50_multiscale"

    if allow_download and importlib.util.find_spec("lpips") is not None:
        try:
            import lpips as lpips_pkg  # type: ignore

            loss_fn = lpips_pkg.LPIPS(net="alex", verbose=False).to(p.device).eval()
            lpips_val = float(loss_fn(p * 2.0 - 1.0, r.to(p.device) * 2.0 - 1.0).mean().item())
            lpips_backend = "lpips_alex"
        except Exception:
            lpips_val = None

    ext = extractor if extractor is not None else PathologyFeatureExtractor("lunit_bt_rn50", device=p.device)
    p_maps = ext.extract_multiscale_maps(p)
    r_maps = ext.extract_multiscale_maps(r)

    spatial_l2_terms: List[float] = []
    dists_terms: List[float] = []
    c1, c2 = 1e-6, 1e-6
    for fp, fr in zip(p_maps, r_maps):
        # Unit-normalize across channels (Zhang et al. CVPR 2018 LPIPS formulation)
        fp_n = fp / (torch.norm(fp, p=2, dim=1, keepdim=True) + 1e-8)
        fr_n = fr / (torch.norm(fr, p=2, dim=1, keepdim=True) + 1e-8)
        spatial_l2_terms.append(float(((fp_n - fr_n) ** 2).sum(dim=1).mean().item()))

        # DISTS global texture mean + spatial variance/covariance similarity (Ding et al. TPAMI 2020)
        mu_p = fp.mean(dim=(2, 3), keepdim=True)
        mu_r = fr.mean(dim=(2, 3), keepdim=True)
        var_p = ((fp - mu_p) ** 2).mean(dim=(2, 3), keepdim=True)
        var_r = ((fr - mu_r) ** 2).mean(dim=(2, 3), keepdim=True)
        cov_pr = ((fp - mu_p) * (fr - mu_r)).mean(dim=(2, 3), keepdim=True)

        tex_sim = (2.0 * mu_p * mu_r + c1) / (mu_p * mu_p + mu_r * mu_r + c1)
        struct_sim = (2.0 * cov_pr + c2) / (var_p + var_r + c2)
        dists_layer = 1.0 - 0.5 * (tex_sim.mean() + struct_sim.mean())
        dists_terms.append(float(dists_layer.clamp(min=0.0).item()))

    rn50_lpips = float(sum(spatial_l2_terms) / max(1, len(spatial_l2_terms)))
    if lpips_val is None:
        lpips_val = rn50_lpips

    return {
        "lpips": round(lpips_val, 4),
        "lpips_backend": lpips_backend,
        "dists_pathology": round(float(sum(dists_terms) / max(1, len(dists_terms))), 4),
    }


def compute_frechet_distance(feats_a: np.ndarray, feats_b: np.ndarray, eps: float = 1e-6) -> float:
    """Compute exact Fréchet Distance (FID / FD_path) in float64 with fast low-rank dual SVD.

    When `max(m, n) < D` (e.g. `N = 6..1000` biopsy patches in `D = 2048` dimensions),
    uses the exact cyclic eigenvalue identity:
        `eig_nonzero((A^T A)(B^T B)) == eig_nonzero((A B^T)^T (A B^T)) == sigma(A B^T)^2`
    reducing `O(D^3)` (`2048^3`) eigendecomposition to an `m x n` SVD (`>1000x` faster on CPU)
    while matching full `D x D` symmetric PSD eigendecomposition to machine precision.
    """
    xa = np.asarray(feats_a, dtype=np.float64)
    xb = np.asarray(feats_b, dtype=np.float64)
    if xa.ndim != 2 or xb.ndim != 2 or xa.shape[1] != xb.shape[1]:
        raise ValueError(f"Invalid feature shapes for FID: {xa.shape} vs {xb.shape}")
    m, d = xa.shape
    n, _ = xb.shape
    if m < 2 or n < 2:
        raise ValueError("At least 2 samples per domain are required to compute FID covariance")

    mu1 = np.mean(xa, axis=0)
    mu2 = np.mean(xb, axis=0)
    diff = mu1 - mu2

    if max(m, n) < d:
        a_centered = (xa - mu1) / math.sqrt(float(m - 1))
        b_centered = (xb - mu2) / math.sqrt(float(n - 1))
        tr_s1 = float(np.sum(a_centered * a_centered))
        tr_s2 = float(np.sum(b_centered * b_centered))
        cross_mn = a_centered @ b_centered.T  # (m, n)
        sing_vals = np.linalg.svd(cross_mn, compute_uv=False)
        trace_covmean = float(np.sum(np.maximum(sing_vals, 0.0)))
        fid = float(diff.dot(diff) + tr_s1 + tr_s2 - 2.0 * trace_covmean)
        return max(0.0, round(fid, 4))

    sigma1 = np.atleast_2d(np.cov(xa, rowvar=False)) + np.eye(d, dtype=np.float64) * eps
    sigma2 = np.atleast_2d(np.cov(xb, rowvar=False)) + np.eye(d, dtype=np.float64) * eps

    vals1, vecs1 = np.linalg.eigh(0.5 * (sigma1 + sigma1.T))
    sqrt_vals1 = np.sqrt(np.maximum(vals1, 0.0))
    sqrt_sigma1 = (vecs1 * sqrt_vals1[None, :]) @ vecs1.T

    sym_prod = sqrt_sigma1 @ (0.5 * (sigma2 + sigma2.T)) @ sqrt_sigma1
    sym_prod = 0.5 * (sym_prod + sym_prod.T)
    prod_eigs = np.linalg.eigvalsh(sym_prod)
    trace_covmean = float(np.sum(np.sqrt(np.maximum(prod_eigs, 0.0))))

    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * trace_covmean)
    return max(0.0, round(fid, 4))


def compute_kid_polynomial_mmd(
    feats_a: np.ndarray,
    feats_b: np.ndarray,
    num_subsets: int = 50,
    max_subset_size: int = 100,
    seed: int = 2026,
) -> Tuple[float, float]:
    """Compute unbiased cubic-polynomial Kernel Inception Distance (Bińkowski et al. ICLR 2018).

    Remains mathematically unbiased even for small biopsy cohorts `N >= 4` where FID has
    large `O(1/N)` positive bias.

    Returns:
        Tuple ``(kid_mean, kid_std)``.
    """
    xa = np.asarray(feats_a, dtype=np.float64)
    xb = np.asarray(feats_b, dtype=np.float64)
    if xa.shape[0] < 2 or xb.shape[0] < 2:
        raise ValueError("At least 2 samples per domain are required for unbiased KID")

    dim = float(xa.shape[1])
    sub_m = min(max_subset_size, xa.shape[0], xb.shape[0])
    rng = np.random.default_rng(seed)

    def _mmd2_unbiased(x: np.ndarray, y: np.ndarray) -> float:
        m = x.shape[0]
        n = y.shape[0]
        k_xx = (x @ x.T / dim + 1.0) ** 3
        k_yy = (y @ y.T / dim + 1.0) ** 3
        k_xy = (x @ y.T / dim + 1.0) ** 3
        sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / float(m * (m - 1))
        sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / float(n * (n - 1))
        sum_xy = np.mean(k_xy)
        return float(sum_xx + sum_yy - 2.0 * sum_xy)

    if xa.shape[0] <= max_subset_size and xb.shape[0] <= max_subset_size:
        exact = _mmd2_unbiased(xa, xb)
        if min(xa.shape[0], xb.shape[0]) < 6:
            return round(exact, 6), 0.0
        half = max(3, int(round(0.75 * sub_m)))
        boot_vals = [
            _mmd2_unbiased(
                xa[rng.choice(xa.shape[0], size=half, replace=False)],
                xb[rng.choice(xb.shape[0], size=half, replace=False)],
            )
            for _ in range(min(25, num_subsets))
        ]
        return round(exact, 6), round(float(np.std(boot_vals)), 6)

    vals = [
        _mmd2_unbiased(
            xa[rng.choice(xa.shape[0], size=sub_m, replace=False)],
            xb[rng.choice(xb.shape[0], size=sub_m, replace=False)],
        )
        for _ in range(num_subsets)
    ]
    return round(float(np.mean(vals)), 6), round(float(np.std(vals)), 6)


def compute_cmmd_rbf(feats_a: np.ndarray, feats_b: np.ndarray, sigma: float = 10.0) -> float:
    """Compute unbiased Gaussian RBF-kernel MMD (`CMMD` Jayasumana et al. CVPR 2024, scaled x1000)."""
    xa = np.asarray(feats_a, dtype=np.float64)
    xb = np.asarray(feats_b, dtype=np.float64)
    if xa.shape[0] < 2 or xb.shape[0] < 2:
        return 0.0
    gamma = 1.0 / (2.0 * sigma * sigma)

    def _sq_dists(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u2 = np.sum(u * u, axis=1, keepdims=True)
        v2 = np.sum(v * v, axis=1, keepdims=True).T
        return np.maximum(u2 + v2 - 2.0 * (u @ v.T), 0.0)

    m, n = xa.shape[0], xb.shape[0]
    k_xx = np.exp(-gamma * _sq_dists(xa, xa))
    k_yy = np.exp(-gamma * _sq_dists(xb, xb))
    k_xy = np.exp(-gamma * _sq_dists(xa, xb))
    mmd2 = (
        (np.sum(k_xx) - np.trace(k_xx)) / float(m * (m - 1))
        + (np.sum(k_yy) - np.trace(k_yy)) / float(n * (n - 1))
        - 2.0 * float(np.mean(k_xy))
    )
    return round(float(1000.0 * mmd2), 4)


def compute_histofid_floor_ratio(
    feats_pred: np.ndarray,
    feats_ref: np.ndarray,
    seed: int = 2026,
) -> Optional[float]:
    """Compute HistoFID Floor Ratio `FD(pred, ref) / FD(ref_A, ref_B)` (Bhat et al. 2026)."""
    if feats_ref.shape[0] < 6 or feats_pred.shape[0] < 2:
        return None
    rng = np.random.default_rng(seed)
    perm = rng.permutation(feats_ref.shape[0])
    mid = feats_ref.shape[0] // 2
    fd_model = compute_frechet_distance(feats_pred, feats_ref)
    fd_floor = compute_frechet_distance(feats_ref[perm[:mid]], feats_ref[perm[mid:]])
    return round(float(fd_model / max(1e-4, fd_floor)), 4)


@torch.no_grad()
def deconvolve_he_beer_lambert(
    rgb_01: torch.Tensor,
    v_h: Sequence[float] = CANONICAL_V_H,
    v_e: Sequence[float] = CANONICAL_V_E,
    i0_rgb: Sequence[float] = SLIDE_I0_RGB,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deconvolve RGB `[0, 1]` into `(c_h, c_e, od_norm, residual_norm)` via Beer-Lambert."""
    x = to_rgb_01_bchw(rgb_01)
    vh = torch.tensor(v_h, device=x.device, dtype=torch.float32)
    vh = vh / vh.norm().clamp(min=1e-8)
    ve = torch.tensor(v_e, device=x.device, dtype=torch.float32)
    ve = ve / ve.norm().clamp(min=1e-8)
    stain_m = torch.stack([vh, ve], dim=1)  # (3, 2)
    pinv = torch.linalg.pinv(stain_m)  # (2, 3)

    i0 = torch.tensor(i0_rgb, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    od = torch.clamp(-torch.log(x.clamp(min=1e-4, max=1.0) / i0), min=0.0)
    conc = torch.einsum("sc,bchw->bshw", pinv, od).clamp(min=0.0)
    c_h = conc[:, 0:1]
    c_e = conc[:, 1:2]

    od_recon = torch.einsum("cs,bshw->bchw", stain_m, conc)
    residual = torch.sqrt(((od - od_recon) ** 2).sum(dim=1, keepdim=True) + 1e-10)
    od_norm = torch.sqrt((od * od).sum(dim=1, keepdim=True) + 1e-10)
    return c_h, c_e, od_norm, residual


def estimate_macenko_stain_vectors(
    rgb_01: Union[np.ndarray, torch.Tensor],
    tissue_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Estimate empirical `(v_H, v_E)` stain unit vectors via Macenko (2009) SVD on H&E only."""
    t = to_rgb_01_bchw(rgb_01)
    if tissue_mask is None:
        _, m_t, _ = white_balance_he_and_chromatic_mask(t)
    else:
        m_t = tissue_mask if isinstance(tissue_mask, torch.Tensor) else torch.from_numpy(tissue_mask)
        if m_t.ndim == 2:
            m_t = m_t.unsqueeze(0).unsqueeze(0)
        elif m_t.ndim == 3:
            m_t = m_t.unsqueeze(1)

    arr = t.permute(0, 2, 3, 1).cpu().numpy().reshape(-1, 3)
    mask_flat = (m_t.cpu().numpy().reshape(-1)) > 0.35
    if int(mask_flat.sum()) < 100:
        return None

    lum = 0.299 * arr[:, 0] + 0.587 * arr[:, 1] + 0.114 * arr[:, 2]
    q90, q99 = np.percentile(lum, [90, 99])
    bg = (lum >= q90) & (lum <= q99 + 1e-5)
    i0 = np.median(arr[bg], axis=0) if int(bg.sum()) >= 30 else np.array(SLIDE_I0_RGB, dtype=np.float32)
    i0 = np.clip(i0, 0.55, 1.0)

    od = -np.log10(np.clip(arr[mask_flat] / i0[None, :], 1.0 / 255.0, 1.0))
    if od.shape[0] > 32768:
        rng = np.random.default_rng(2026)
        od = od[rng.choice(od.shape[0], size=32768, replace=False)]
    od_norms = np.linalg.norm(od, axis=1)
    od_dense = od[od_norms > 0.22]
    od_valid = od_dense if od_dense.shape[0] >= 128 else od[od_norms > 0.12]
    if od_valid.shape[0] < 64:
        return None

    _, _, vt = np.linalg.svd(od_valid, full_matrices=False)
    plane = vt[:2, :]
    if plane[0].sum() < 0:
        plane[0] = -plane[0]
    proj = od_valid @ plane.T
    ang = np.arctan2(proj[:, 1], proj[:, 0])
    p_lo, p_hi = (0.5, 99.5) if od_valid.shape[0] >= 256 else (1.0, 99.0)
    a1, a2 = np.percentile(ang, [p_lo, p_hi])
    v1 = np.cos(a1) * plane[0] + np.sin(a1) * plane[1]
    v2 = np.cos(a2) * plane[0] + np.sin(a2) * plane[1]
    v_h, v_e = (v1, v2) if v1[0] >= v2[0] else (v2, v1)
    v_h = np.clip(v_h, 0.0, None)
    v_e = np.clip(v_e, 0.0, None)
    nh, ne = np.linalg.norm(v_h), np.linalg.norm(v_e)
    if nh < 1e-6 or ne < 1e-6:
        return None
    return (v_h / nh).astype(np.float64), (v_e / ne).astype(np.float64)


def wasserstein_1d(u: np.ndarray, v: np.ndarray, num_quantiles: int = 256) -> float:
    """Compute exact quantile-approximated 1D Wasserstein-1 distance between empirical samples."""
    ua = np.asarray(u, dtype=np.float64).ravel()
    va = np.asarray(v, dtype=np.float64).ravel()
    if ua.size == 0 or va.size == 0:
        return 0.0
    qs = np.linspace(0.0, 1.0, num_quantiles)
    qu = np.quantile(ua, qs)
    qv = np.quantile(va, qs)
    return round(float(np.mean(np.abs(qu - qv))), 4)


@torch.no_grad()
def compute_edge_corr_with_input(
    pred_01: torch.Tensor,
    unstained_01: torch.Tensor,
    m_tissue: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute 1:1 native Laplacian (`edge_corr_with_input`) and Sobel edge correlations."""
    pred = to_rgb_01_bchw(pred_01)
    xin = to_rgb_01_bchw(unstained_01).to(pred.device)
    if m_tissue is None:
        _, m_tissue = compute_adaptive_tissue_glass_masks(xin)
    mt = m_tissue.to(pred.device).float()
    if mt.ndim == 3:
        mt = mt.unsqueeze(1)

    lum_p = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
    lum_x = 0.299 * xin[:, 0:1] + 0.587 * xin[:, 1:2] + 0.114 * xin[:, 2:3]

    lap_k = _LAPLACIAN_3X3.to(pred.device)
    sx_k = _SOBEL_X.to(pred.device)
    sy_k = _SOBEL_Y.to(pred.device)

    p_pad = F.pad(lum_p, (1, 1, 1, 1), mode="reflect")
    x_pad = F.pad(lum_x, (1, 1, 1, 1), mode="reflect")

    lap_p = F.conv2d(p_pad, lap_k)
    lap_x = F.conv2d(x_pad, lap_k)
    sob_p = torch.sqrt(F.conv2d(p_pad, sx_k) ** 2 + F.conv2d(p_pad, sy_k) ** 2 + 1e-10)
    sob_x = torch.sqrt(F.conv2d(x_pad, sx_k) ** 2 + F.conv2d(x_pad, sy_k) ** 2 + 1e-10)

    eval_mask = mt > 0.35
    if pred.shape[-2] > 4 and pred.shape[-1] > 4:
        interior = torch.zeros_like(eval_mask)
        interior[:, :, 1:-1, 1:-1] = True
        eval_mask = eval_mask & interior
    if int(eval_mask.sum().item()) < 16:
        eval_mask = torch.ones_like(eval_mask)

    def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
        av = a[eval_mask]
        bv = b[eval_mask]
        ac = av - av.mean()
        bc = bv - bv.mean()
        den = float(torch.sqrt((ac * ac).sum() * (bc * bc).sum()).item())
        if den <= 1e-10:
            return 0.0
        return max(-1.0, min(1.0, float((ac * bc).sum().item()) / den))

    # Meso/macro 32x32 tissue optical-density envelope correlation (CTU_P-EVAL Gate G1: #140)
    k_macro = min(32, int(pred.shape[-2]), int(pred.shape[-1]))
    stride_m = max(1, k_macro // 2)
    dens_p = (1.0 - lum_p) * mt
    dens_x = (1.0 - lum_x) * mt
    env_p = F.avg_pool2d(dens_p, kernel_size=k_macro, stride=stride_m)
    env_x = F.avg_pool2d(dens_x, kernel_size=k_macro, stride=stride_m)
    if env_p.numel() >= 4:
        ep_c = env_p.reshape(-1) - env_p.mean()
        ex_c = env_x.reshape(-1) - env_x.mean()
        den_m = float(torch.sqrt((ep_c * ep_c).sum() * (ex_c * ex_c).sum()).item())
        macro_corr = max(-1.0, min(1.0, float((ep_c * ex_c).sum().item()) / den_m)) if den_m > 1e-10 else 0.0
    else:
        macro_corr = 1.0

    return {
        "edge_corr_with_input": round(_pearson(lap_p, lap_x), 4),
        "sobel_corr_with_input": round(_pearson(sob_p, sob_x), 4),
        "macro_corr_with_input": round(macro_corr, 4),
    }


@torch.no_grad()
def compute_he_stain_and_glass_diagnostics(
    pred_01: torch.Tensor,
    unstained_01: Optional[torch.Tensor] = None,
    m_tissue_input: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute reference-free H&E stain physics, glass cleanliness, clarity, and anti-stripe metrics."""
    pred = to_rgb_01_bchw(pred_01)
    if m_tissue_input is not None:
        mt = m_tissue_input.to(pred.device).float()
        if mt.ndim == 3:
            mt = mt.unsqueeze(1)
    elif unstained_01 is not None:
        _, mt = compute_adaptive_tissue_glass_masks(to_rgb_01_bchw(unstained_01).to(pred.device))
    else:
        _, mt, _ = white_balance_he_and_chromatic_mask(pred)

    lum = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
    chroma = pred.max(dim=1, keepdim=True).values - pred.min(dim=1, keepdim=True).values
    tissue_bool = mt > 0.35
    if int(tissue_bool.sum().item()) < 16:
        tissue_bool = torch.ones_like(tissue_bool)

    # 1. Beer-Lambert H&E separation & residual energy
    c_h, c_e, od_norm, residual = deconvolve_he_beer_lambert(pred)
    diff_he = c_h - c_e
    t_diff = diff_he[tissue_bool]
    nuc_mask = tissue_bool & (c_h > 0.25) & (c_h > c_e)
    str_mask = tissue_bool & (c_e > 0.20) & (c_e >= c_h)

    nuc_vals = diff_he[nuc_mask] if int(nuc_mask.sum().item()) >= 8 else t_diff
    str_vals = diff_he[str_mask] if int(str_mask.sum().item()) >= 8 else t_diff
    if nuc_vals.numel() > 100_000:
        nuc_vals = nuc_vals[:: max(1, nuc_vals.numel() // 100_000)]
    if str_vals.numel() > 100_000:
        str_vals = str_vals[:: max(1, str_vals.numel() // 100_000)]
    he_biphasic_sep = float(torch.quantile(nuc_vals, 0.85).item() - torch.quantile(str_vals, 0.15).item())
    bl_residual = float(residual[tissue_bool].mean().item())

    # 2. Warm Eosin stroma compliance (R > B > G, CASE-039 & AGENTS.md Invariant 4) & gray mud collapse
    r_ch, g_ch, b_ch = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    warm_eosin = (r_ch > b_ch) & (b_ch > g_ch)
    if int(str_mask.sum().item()) >= 8:
        stroma_warm_eosin_frac = float(warm_eosin[str_mask].float().mean().item())
    else:
        stroma_warm_eosin_frac = float(warm_eosin[tissue_bool].float().mean().item())

    gray_mud = (lum < 0.80) & (chroma < 0.08)
    gray_mud_frac = float(gray_mud[tissue_bool].float().mean().item())

    # 3. Open white crypt lumens inside morphologically closed tissue envelope
    mt_dil = F.max_pool2d(mt, kernel_size=9, stride=1, padding=4)
    mt_closed = -F.max_pool2d(-mt_dil, kernel_size=9, stride=1, padding=4)
    mt_eff = torch.maximum(mt, mt_closed) > 0.35
    is_lumen = (lum > 0.82) & (chroma < 0.14)
    lumen_white_pct = float(is_lumen[mt_eff].float().mean().item()) * 100.0 if bool(mt_eff.any()) else 0.0

    # 4. Glass cleanliness & residual glass chroma
    glass_bool = (1.0 - mt) > 0.5
    if int(glass_bool.sum().item()) > 0:
        glass_rgb = pred.masked_select(glass_bool.expand_as(pred))
        glass_cleanliness = float(glass_rgb.mean().item())
        glass_chroma = float(chroma[glass_bool].mean().item())
    else:
        glass_cleanliness = 0.965
        glass_chroma = 0.0

    # 5. Tissue envelope Dice against unstained input (catches tissue painted onto empty glass)
    if unstained_01 is not None:
        _, mt_pred, _ = white_balance_he_and_chromatic_mask(pred)
        mp_closed = -F.max_pool2d(
            -F.max_pool2d(mt_pred, kernel_size=9, stride=1, padding=4), kernel_size=9, stride=1, padding=4
        )
        a_bin = mt_eff.float()
        b_bin = (torch.maximum(mt_pred, mp_closed) > 0.35).float()
        inter = float((a_bin * b_bin).sum().item())
        denom = float((a_bin.sum() + b_bin.sum()).item())
        tissue_mask_dice = 1.0 if denom < 1.0 else (2.0 * inter / denom)
    else:
        tissue_mask_dice = 1.0

    # 6. Strictly 1:1 native sensor Laplacian variance inside tissue (AGENTS.md Invariant 2)
    lap_k = _LAPLACIAN_3X3.to(pred.device)
    lap_01 = F.conv2d(F.pad(lum, (1, 1, 1, 1), mode="reflect"), lap_k)
    interior_t = tissue_bool.clone()
    if pred.shape[-2] > 4 and pred.shape[-1] > 4:
        interior_t[:, :, 0, :] = False
        interior_t[:, :, -1, :] = False
        interior_t[:, :, :, 0] = False
        interior_t[:, :, :, -1] = False
    if int(interior_t.sum().item()) < 16:
        interior_t = tissue_bool
    lap_var_01 = float(lap_01[interior_t].var(unbiased=False).item())
    lap_var_1k = lap_var_01 * 1000.0
    laplacian_var_255 = lap_var_01 * (255.0 * 255.0)

    # 7. 2D-FFT high-frequency angular anisotropy ratio (catches diagonal Turing zebra stripes, #39)
    aniso_list: List[float] = []
    for b in range(pred.shape[0]):
        gray_np = (lum[b, 0].cpu().numpy() * 255.0).astype(np.float64)
        tm_np = tissue_bool[b, 0].cpu().numpy()
        aniso_list.append(_compute_2d_fft_anisotropy_np(gray_np, tm_np))
    spectral_anisotropy = float(np.mean(aniso_list))

    return {
        "he_biphasic_sep": round(he_biphasic_sep, 4),
        "beer_lambert_residual": round(bl_residual, 4),
        "stroma_warm_eosin_frac": round(stroma_warm_eosin_frac, 4),
        "gray_mud_frac": round(gray_mud_frac, 4),
        "lumen_white_pct": round(lumen_white_pct, 4),
        "glass_cleanliness": round(glass_cleanliness, 4),
        "glass_chroma": round(glass_chroma, 4),
        "tissue_mask_dice": round(tissue_mask_dice, 4),
        "laplacian_var_255": round(laplacian_var_255, 2),
        "lap_var_1k": round(lap_var_1k, 4),
        "spectral_anisotropy_ratio": round(spectral_anisotropy, 4),
    }


def _compute_2d_fft_anisotropy_np(gray_255: np.ndarray, tissue_mask: np.ndarray) -> float:
    """Measure interior-tissue 2D-FFT high-frequency angular max/min sector power ratio.

    Erodes and apodizes the tissue mask before FFT so straight outer biopsy/glass cut
    edges do not inject `0°/90°` step-edge sinc spikes, isolating internal periodic
    artifacts such as Turing diagonal zebra stripes (#39).
    """
    h, w = gray_255.shape
    win_side = min(512, h, w)
    if win_side < 32:
        return 1.0

    windows: List[Tuple[np.ndarray, np.ndarray]] = []
    if h > win_side or w > win_side:
        scored_wins: List[Tuple[int, int, int]] = []
        # Non-overlapping stride across Full-FOV to average up to K=4 tissue crops (#295.5)
        for y in range(0, h - win_side + 1, win_side):
            for x in range(0, w - win_side + 1, win_side):
                c = int(tissue_mask[y : y + win_side, x : x + win_side].sum())
                scored_wins.append((c, y, x))
        if not scored_wins:
            scored_wins.append((int(tissue_mask[:win_side, :win_side].sum()), 0, 0))
        scored_wins.sort(key=lambda item: (-item[0], item[1], item[2]))
        min_px = int(0.25 * win_side * win_side)
        for c, by, bx in scored_wins[:4]:
            if c < min_px and windows:
                break
            windows.append((gray_255[by : by + win_side, bx : bx + win_side], tissue_mask[by : by + win_side, bx : bx + win_side]))
    else:
        windows.append((gray_255, tissue_mask))

    ph, pw = win_side, win_side
    cy, cx = ph // 2, pw // 2
    yy, xx = np.ogrid[:ph, :pw]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = float(min(cy, cx))
    hf_ring = (rr >= 0.15 * rmax) & (rr <= 0.45 * rmax)
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 180.0) % 180.0
    hann = np.outer(np.hanning(ph), np.hanning(pw))

    psd_accum = np.zeros((ph, pw), dtype=np.float64)
    n_valid_w = 0
    for patch, tmask_p in windows:
        eroded = cv2.erode(tmask_p.astype(np.uint8), np.ones((7, 7), np.uint8))
        active = eroded > 0 if int(eroded.sum()) >= 128 else (tmask_p > 0)
        if int(active.sum()) < 64:
            active = np.ones_like(patch, dtype=bool)
        apod = cv2.GaussianBlur(active.astype(np.float64), (9, 9), 2.0)
        mean_val = float(np.mean(patch[active]))
        centered = (patch - mean_val) * apod * hann
        psd_w = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
        ring_mean = float(np.mean(psd_w[hf_ring])) if bool(hf_ring.any()) else 1.0
        if ring_mean > 1e-10:
            psd_accum += psd_w / ring_mean
            n_valid_w += 1

    if n_valid_w == 0:
        return 1.0
    psd = psd_accum / float(n_valid_w)

    sector_means: List[float] = []
    for b in range(12):
        sel = hf_ring & (ang >= b * 15.0) & (ang < (b + 1) * 15.0)
        if int(sel.sum()) >= 6:
            sector_means.append(float(np.mean(psd[sel])))
    if len(sector_means) < 2:
        return 1.0
    return float(max(sector_means) / max(1e-8, min(sector_means)))


@dataclass
class _AccumulatorBucket:
    """Per-magnification or global accumulator for paired and unpaired evaluation."""

    scalar_lists: Dict[str, List[float]] = field(default_factory=dict)
    pred_path_feats: List[np.ndarray] = field(default_factory=list)
    ref_path_feats: List[np.ndarray] = field(default_factory=list)
    pred_inc_feats: List[np.ndarray] = field(default_factory=list)
    ref_inc_feats: List[np.ndarray] = field(default_factory=list)
    pred_ch_samples: List[np.ndarray] = field(default_factory=list)
    ref_ch_samples: List[np.ndarray] = field(default_factory=list)
    pred_ce_samples: List[np.ndarray] = field(default_factory=list)
    ref_ce_samples: List[np.ndarray] = field(default_factory=list)
    pred_od_samples: List[np.ndarray] = field(default_factory=list)
    ref_od_samples: List[np.ndarray] = field(default_factory=list)
    pred_vh_vecs: List[np.ndarray] = field(default_factory=list)
    pred_ve_vecs: List[np.ndarray] = field(default_factory=list)
    ref_vh_vecs: List[np.ndarray] = field(default_factory=list)
    ref_ve_vecs: List[np.ndarray] = field(default_factory=list)
    n_pred: int = 0
    n_ref: int = 0
    n_paired: int = 0

    def push_scalars(self, d: Dict[str, Any]) -> None:
        for k, v in d.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                self.scalar_lists.setdefault(k, []).append(float(v))


class VirtualStainEvaluator:
    """Method-agnostic evaluator running seamlessly on both paired/quasi-paired and unpaired cohorts."""

    def __init__(
        self,
        pathology_weights_path: Optional[Union[str, Path]] = None,
        custom_pathology_extractor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        enable_inception_fid: bool = False,
        allow_download: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.allow_download = bool(allow_download)

        if custom_pathology_extractor is not None:
            self.path_extractor = PathologyFeatureExtractor(
                backend="custom",
                custom_fn=custom_pathology_extractor,
                device=self.device,
            )
        else:
            self.path_extractor = PathologyFeatureExtractor(
                backend="lunit_bt_rn50",
                weights_path=pathology_weights_path,
                allow_download=False,
                device=self.device,
            )

        self.inc_extractor: Optional[PathologyFeatureExtractor] = None
        if enable_inception_fid:
            self.inc_extractor = PathologyFeatureExtractor(
                backend="inception_v3",
                allow_download=self.allow_download,
                device=self.device,
            )

        self._global = _AccumulatorBucket()
        self._by_mag: Dict[str, _AccumulatorBucket] = {}

    def _sample_1d_vals(self, tensor_b1hw: torch.Tensor, mask_b1hw: torch.Tensor, cap: int = 4096) -> np.ndarray:
        vals = tensor_b1hw[mask_b1hw > 0.35].detach().cpu().numpy().ravel()
        if vals.size == 0:
            vals = tensor_b1hw.detach().cpu().numpy().ravel()
        if vals.size > cap:
            vals = vals[:: max(1, vals.size // cap)][:cap]
        return vals.astype(np.float32)

    @torch.no_grad()
    def update(
        self,
        pred_he: Union[np.ndarray, torch.Tensor],
        unstained: Optional[Union[np.ndarray, torch.Tensor]] = None,
        ref_he: Optional[Union[np.ndarray, torch.Tensor]] = None,
        is_paired: bool = False,
        magnification: str = "10X",
    ) -> Dict[str, Any]:
        """Ingest one image or batch `(pred_he, [unstained], [ref_he])` in paired or unpaired mode."""
        pred_01 = to_rgb_01_bchw(pred_he)
        xin_01 = to_rgb_01_bchw(unstained) if unstained is not None else None
        ref_01 = to_rgb_01_bchw(ref_he) if ref_he is not None else None
        mag_key = (magnification or "UNK").upper()

        buckets = [self._global, self._by_mag.setdefault(mag_key, _AccumulatorBucket())]

        if xin_01 is not None:
            _, mt_in = compute_adaptive_tissue_glass_masks(xin_01)
            edge_stats = compute_edge_corr_with_input(pred_01, xin_01, m_tissue=mt_in)
            phys_stats = compute_he_stain_and_glass_diagnostics(pred_01, unstained_01=xin_01, m_tissue_input=mt_in)
        else:
            _, mt_in, _ = white_balance_he_and_chromatic_mask(pred_01)
            edge_stats = {}
            phys_stats = compute_he_stain_and_glass_diagnostics(pred_01, unstained_01=None, m_tissue_input=mt_in)

        step_metrics: Dict[str, Any] = {**edge_stats, **phys_stats}

        # Paired / misaligned-paired reference comparisons
        if is_paired and ref_01 is not None and ref_01.shape == pred_01.shape:
            _, mt_ref, _ = white_balance_he_and_chromatic_mask(ref_01)
            joint_mt = torch.maximum(mt_in.to(mt_ref.device), mt_ref)
            psnr_d = compute_psnr(pred_01, ref_01, mask_01=joint_mt)
            ssim_d = compute_ssim_and_scm(pred_01, ref_01, mask_01=joint_mt)
            msssim_v = compute_ms_ssim(pred_01, ref_01)
            perc_d = compute_perceptual_lpips_and_dists(
                pred_01, ref_01, extractor=self.path_extractor, allow_download=self.allow_download
            )
            paired_d = {**psnr_d, **ssim_d, "ms_ssim": msssim_v, **perc_d}
            step_metrics.update(paired_d)
            for b in buckets:
                b.n_paired += int(pred_01.shape[0])

        # Feature embeddings & Beer-Lambert OD samples for unpaired distribution comparison
        p_feat = self.path_extractor(pred_01).numpy()
        p_inc = self.inc_extractor(pred_01).numpy() if self.inc_extractor is not None else None
        ch_p, ce_p, od_p, _ = deconvolve_he_beer_lambert(pred_01)
        ch_p_s = self._sample_1d_vals(ch_p, mt_in.to(ch_p.device))
        ce_p_s = self._sample_1d_vals(ce_p, mt_in.to(ce_p.device))
        od_p_s = self._sample_1d_vals(od_p, mt_in.to(od_p.device))
        mac_p = estimate_macenko_stain_vectors(pred_01, mt_in)

        for b in buckets:
            b.n_pred += int(pred_01.shape[0])
            b.push_scalars(step_metrics)
            b.pred_path_feats.append(p_feat)
            if p_inc is not None:
                b.pred_inc_feats.append(p_inc)
            b.pred_ch_samples.append(ch_p_s)
            b.pred_ce_samples.append(ce_p_s)
            b.pred_od_samples.append(od_p_s)
            if mac_p is not None:
                b.pred_vh_vecs.append(mac_p[0])
                b.pred_ve_vecs.append(mac_p[1])

        if ref_01 is not None:
            r_feat = self.path_extractor(ref_01).numpy()
            r_inc = self.inc_extractor(ref_01).numpy() if self.inc_extractor is not None else None
            _, mt_r, _ = white_balance_he_and_chromatic_mask(ref_01)
            ch_r, ce_r, od_r, _ = deconvolve_he_beer_lambert(ref_01)
            ch_r_s = self._sample_1d_vals(ch_r, mt_r.to(ch_r.device))
            ce_r_s = self._sample_1d_vals(ce_r, mt_r.to(ce_r.device))
            od_r_s = self._sample_1d_vals(od_r, mt_r.to(od_r.device))
            mac_r = estimate_macenko_stain_vectors(ref_01, mt_r)

            for b in buckets:
                b.n_ref += int(ref_01.shape[0])
                b.ref_path_feats.append(r_feat)
                if r_inc is not None:
                    b.ref_inc_feats.append(r_inc)
                b.ref_ch_samples.append(ch_r_s)
                b.ref_ce_samples.append(ce_r_s)
                b.ref_od_samples.append(od_r_s)
                if mac_r is not None:
                    b.ref_vh_vecs.append(mac_r[0])
                    b.ref_ve_vecs.append(mac_r[1])

        return step_metrics

    def _summarize_bucket(self, b: _AccumulatorBucket) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "n_pred_images": b.n_pred,
            "n_ref_images": b.n_ref,
            "n_paired_images": b.n_paired,
            "pathology_feature_source": self.path_extractor.loaded_source,
        }
        for k, vals in sorted(b.scalar_lists.items()):
            if vals:
                out[k] = round(float(np.mean(vals)), 4)

        # Unpaired distribution metrics (Pathology FM + optional InceptionV3)
        if b.pred_path_feats and b.ref_path_feats:
            fp = np.concatenate(b.pred_path_feats, axis=0)
            fr = np.concatenate(b.ref_path_feats, axis=0)
            if fp.shape[0] >= 2 and fr.shape[0] >= 2:
                out["fid_pathology"] = compute_frechet_distance(fp, fr)
                kid_m, kid_s = compute_kid_polynomial_mmd(fp, fr)
                out["kid_pathology_mean"] = kid_m
                out["kid_pathology_std"] = kid_s
                out["cmmd_pathology"] = compute_cmmd_rbf(fp, fr)
                floor_r = compute_histofid_floor_ratio(fp, fr)
                if floor_r is not None:
                    out["histofid_floor_ratio_pathology"] = floor_r

        if b.pred_inc_feats and b.ref_inc_feats:
            ip = np.concatenate(b.pred_inc_feats, axis=0)
            ir = np.concatenate(b.ref_inc_feats, axis=0)
            if ip.shape[0] >= 2 and ir.shape[0] >= 2:
                out["fid"] = compute_frechet_distance(ip, ir)
                kid_m, kid_s = compute_kid_polynomial_mmd(ip, ir)
                out["kid_mean"] = kid_m
                out["kid_std"] = kid_s
        elif "fid_pathology" in out:
            # Expose unified fid/kid keys backed by pathology features when Inception is disabled offline
            out["fid"] = out["fid_pathology"]
            out["kid_mean"] = out["kid_pathology_mean"]
            out["kid_std"] = out["kid_pathology_std"]
            out["fid_backend"] = self.path_extractor.loaded_source

        # Unpaired Beer-Lambert OD & Macenko stain distribution distances
        if b.pred_ch_samples and b.ref_ch_samples:
            out["w1_c_h"] = wasserstein_1d(
                np.concatenate(b.pred_ch_samples), np.concatenate(b.ref_ch_samples)
            )
            out["w1_c_e"] = wasserstein_1d(
                np.concatenate(b.pred_ce_samples), np.concatenate(b.ref_ce_samples)
            )
            out["w1_od_total"] = wasserstein_1d(
                np.concatenate(b.pred_od_samples), np.concatenate(b.ref_od_samples)
            )

        if b.pred_vh_vecs:
            p_vh = np.mean(np.stack(b.pred_vh_vecs, axis=0), axis=0)
            p_vh /= max(1e-8, np.linalg.norm(p_vh))
            p_ve = np.mean(np.stack(b.pred_ve_vecs, axis=0), axis=0)
            p_ve /= max(1e-8, np.linalg.norm(p_ve))
            if b.ref_vh_vecs:
                r_vh = np.mean(np.stack(b.ref_vh_vecs, axis=0), axis=0)
                r_vh /= max(1e-8, np.linalg.norm(r_vh))
                r_ve = np.mean(np.stack(b.ref_ve_vecs, axis=0), axis=0)
                r_ve /= max(1e-8, np.linalg.norm(r_ve))
            else:
                r_vh = np.array(CANONICAL_V_H, dtype=np.float64)
                r_vh /= np.linalg.norm(r_vh)
                r_ve = np.array(CANONICAL_V_E, dtype=np.float64)
                r_ve /= np.linalg.norm(r_ve)
            ang_h = math.degrees(math.acos(np.clip(float(np.dot(p_vh, r_vh)), -1.0, 1.0)))
            ang_e = math.degrees(math.acos(np.clip(float(np.dot(p_ve, r_ve)), -1.0, 1.0)))
            out["stain_angle_h_deg"] = round(ang_h, 2)
            out["stain_angle_e_deg"] = round(ang_e, 2)

        # Automated failure-mode quality gates (HANDBOOK CASE-035..046 & #39)
        edge_c = out.get("edge_corr_with_input", 0.0)
        aniso = out.get("spectral_anisotropy_ratio", 1.0)
        gray_m = out.get("gray_mud_frac", 0.0)
        glass_c = out.get("glass_cleanliness", 0.965)
        biphasic = out.get("he_biphasic_sep", 0.0)
        out["quality_gates"] = {
            "anti_tinting_pass": bool(edge_c <= 0.35),
            "anti_zebra_stripe_pass": bool(aniso <= 4.5),
            "anti_gray_collapse_pass": bool(gray_m <= 0.15 and biphasic >= 0.25),
            "clean_slide_glass_pass": bool(glass_c >= 0.92),
        }
        return out

    def summarize(self) -> Dict[str, Any]:
        """Return aggregated overall and magnification-stratified (`4X` vs `10X`) metrics."""
        return {
            "overall": self._summarize_bucket(self._global),
            "by_magnification": {
                mag: self._summarize_bucket(bucket)
                for mag, bucket in sorted(self._by_mag.items())
            },
        }


def _collect_sorted_images(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CTU_P vs_bench paired & unpaired evaluation CLI.")
    parser.add_argument("--pred-dir", required=True, type=Path, help="Folder of virtual H&E predictions")
    parser.add_argument("--unstained-dir", type=Path, default=None, help="Optional folder of input THÔ images")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Optional folder of real H&E references")
    parser.add_argument("--paired", action="store_true", help="Enable pixel/perceptual paired metrics")
    parser.add_argument("--mag", default="10X", help="Default magnification label if not in path")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    pred_files = _collect_sorted_images(args.pred_dir)
    if not pred_files:
        raise ValueError(f"No prediction images found in {args.pred_dir}")

    xin_by_name = (
        {p.stem: p for p in _collect_sorted_images(args.unstained_dir)}
        if args.unstained_dir and args.unstained_dir.is_dir()
        else {}
    )
    ref_files = _collect_sorted_images(args.ref_dir) if args.ref_dir and args.ref_dir.is_dir() else []
    ref_by_name = {p.stem: p for p in ref_files}

    evaluator = VirtualStainEvaluator(device=args.device)
    for idx, pf in enumerate(pred_files):
        p_img = load_native_rgb_01(pf)
        x_img = load_native_rgb_01(xin_by_name[pf.stem]) if pf.stem in xin_by_name else None
        r_img: Optional[np.ndarray] = None
        if args.paired and pf.stem in ref_by_name:
            r_img = load_native_rgb_01(ref_by_name[pf.stem])
        elif not args.paired and idx < len(ref_files):
            r_img = load_native_rgb_01(ref_files[idx])
        mag = "4X" if "4x" in pf.as_posix().lower() else ("10X" if "10x" in pf.as_posix().lower() else args.mag)
        evaluator.update(p_img, unstained=x_img, ref_he=r_img, is_paired=args.paired, magnification=mag)

    # Also ingest any remaining unpaired reference H&E images so cohort distribution is complete
    if not args.paired and len(ref_files) > len(pred_files):
        for rf in ref_files[len(pred_files) :]:
            r_01 = to_rgb_01_bchw(load_native_rgb_01(rf))
            r_feat = evaluator.path_extractor(r_01).numpy()
            _, mt_r, _ = white_balance_he_and_chromatic_mask(r_01)
            ch_r, ce_r, od_r, _ = deconvolve_he_beer_lambert(r_01)
            mag = "4X" if "4x" in rf.as_posix().lower() else ("10X" if "10x" in rf.as_posix().lower() else args.mag)
            for b in (evaluator._global, evaluator._by_mag.setdefault(mag, _AccumulatorBucket())):
                b.n_ref += 1
                b.ref_path_feats.append(r_feat)
                b.ref_ch_samples.append(evaluator._sample_1d_vals(ch_r, mt_r.to(ch_r.device)))
                b.ref_ce_samples.append(evaluator._sample_1d_vals(ce_r, mt_r.to(ce_r.device)))
                b.ref_od_samples.append(evaluator._sample_1d_vals(od_r, mt_r.to(od_r.device)))

    report = evaluator.summarize()
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        out_p = contained_path(WORKSPACE_ROOT, args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Safeguarded Coarse-Reg-CUT (RegGAN-style Phase 2 candidate) for THÔ -> H&E.

Adapts Kong et al. (NeurIPS 2021, "Breaking the Dilemma of Medical Image-to-Image
Translation") to adjacent serial histology sections (4-5 um microtome cuts, where
individual nuclei appear/disappear and ~25.5% of raw slides are mirror-flipped;
see ``docs_nckh/research/he_cut/PHASE2_DESIGN.md`` Option 3 and ``HANDBOOK.md``
CASE-036 / CASE-041 / CASE-042).

Core safeguards against adjacent-section failure modes:
1. **No raw full-resolution pixel L1**: Alignment is evaluated strictly at coarse
   feature level (anti-aliased ``WeightedDISTSLoss`` at stride >= 2..16, Ding et al.
   IEEE TPAMI 2020) plus macro low-frequency opponent-chroma envelopes (scales >= 16 px).
   Never uses sealed pathology judge backbones (Phikon-v2 / Midnight / Lunit-DINO).
2. **Low-rank capped B-spline displacement field**: ``CoarseBSplineRegNet`` predicts a
   coarse control-point grid ``(G x G)`` bounded by ``tanh * max_disp_px`` (20 px at 4X,
   36 px at 10X), bicubically upsampled and hard-clamped so overshoot cannot exceed the cap.
   Final layer is zero-initialized (identity warp at iter 0). Input ``fake_b`` is detached
   into ``R`` to prevent ``G-R`` collusion through smoothness gradients.
3. **Diffeomorphic smoothness & folding guard**: Penalizes spatial flow gradients
   ``||grad phi||_2^2`` plus Jacobian folding ``10 * mean(ReLU(-det J_phi))``.
4. **Detached confidence gating (CASE-042 invariant)**: ``M_conf`` is computed strictly
   under ``torch.no_grad()`` and ``.detach()``ed (multiplied by in-bounds warp validity)
   so missing/mismatched cells across serial cuts are silenced without gradient sign inversion.
5. **Mirror-aware orientation guard**: Before running ``R``, checks axis-aligned V4
   orientations (identity, H-flip, V-flip, 180 deg) on coarse domain-invariant tissue
   structure descriptors of ``(real_a, real_b)`` so residual mirror flips never force
   non-diffeomorphic folding. Upstream ``paired_bank.py`` D4 registration + ``pair_iou``
   confidence weights ``q_b`` remain primary.
6. **Deformation-equivariance guard (Honkamaa et al., MedIA 2023)**: Periodically checks
   ``||G(T_psi(X)) - T_psi(sg(G(X)))||_1`` under random smooth warps ``T_psi`` with
   frozen ``G`` BatchNorm running stats so ``G`` cannot shift anatomy to collude with ``R``.

Hook API (shared with ``asp.py`` Phase2Loss for ``train.py --phase2 reggan``):
- ``RegGANPhase2Loss(gen, cfg)`` (alias ``Phase2Loss``)
- ``compute(real_a_pair, fake_b_pair, real_b_pair, it, pair_iou=None) -> (loss, logs)``
- ``set_lr(lr)``, ``zero_grad()``, ``step(scaler=None)``, ``state_dict()``, ``load_state_dict(state)``
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_MAX_DISP_BY_MAG: Dict[str, float] = {"4X": 20.0, "10X": 36.0}
DEFAULT_IOU_MIN_BY_MAG: Dict[str, float] = {"4X": 0.55, "10X": 0.50}


@dataclass
class RegGANConfig:
    """Hyperparameters for Coarse-Reg-CUT (PHASE2_DESIGN.md Option 3)."""

    mag: str = "4X"
    iters: int = 100_000
    lr: float = 2e-4
    lr_r: float = 1e-4
    lr_r_ratio: Optional[float] = None
    reg_channels: int = 32
    grid_size: int = 16
    max_disp_px: Optional[float] = None
    iou_min: Optional[float] = None
    iou_max: float = 0.85
    conf_pool: int = 16
    conf_thresh: float = 0.35
    lambda_reg: float = 0.40
    lambda_dists: float = 1.0
    lambda_lf: float = 0.50
    lf_scales: Tuple[int, ...] = (16, 32)
    lambda_smooth: float = 2.0
    lambda_fold: float = 10.0
    lambda_eq: float = 0.50
    equiv_every: int = 4
    equiv_max_disp_px: float = 12.0
    equiv_grid_size: int = 4
    mirror_aware: bool = True
    mirror_margin: float = 0.10
    mirror_pool_grid: int = 8
    dists_backbone: str = "auto"  # "auto" | "vgg16" | "frozen_pyramid"
    grad_clip_r: float = 5.0

    def __post_init__(self) -> None:
        mag_u = str(self.mag).upper()
        if mag_u not in DEFAULT_MAX_DISP_BY_MAG:
            raise ValueError(f"Unsupported mag={self.mag!r}; expected '4X' or '10X'")
        self.mag = mag_u
        if self.max_disp_px is None:
            self.max_disp_px = DEFAULT_MAX_DISP_BY_MAG[mag_u]
        else:
            self.max_disp_px = float(self.max_disp_px)
        if self.max_disp_px <= 0.0:
            raise ValueError(f"max_disp_px must be > 0, got {self.max_disp_px}")
        if self.iou_min is None:
            self.iou_min = DEFAULT_IOU_MIN_BY_MAG[mag_u]
        else:
            self.iou_min = float(self.iou_min)
        if self.lr_r_ratio is None:
            self.lr_r_ratio = float(self.lr_r) / max(1e-12, float(self.lr))
        else:
            self.lr_r_ratio = float(self.lr_r_ratio)
        if self.grid_size < 2:
            raise ValueError(f"grid_size must be >= 2, got {self.grid_size}")
        self.lf_scales = tuple(int(s) for s in self.lf_scales)
        if any(s < 16 for s in self.lf_scales):
            raise ValueError(
                f"lf_scales must be macro-only (>= 16 px, no full-res pixel L1), got {self.lf_scales}"
            )
        if self.dists_backbone not in ("auto", "vgg16", "frozen_pyramid"):
            raise ValueError(f"Unsupported dists_backbone={self.dists_backbone!r}")

    @classmethod
    def from_obj(
        cls,
        cfg: Optional[Union["RegGANConfig", Mapping[str, Any], argparse.Namespace]],
    ) -> "RegGANConfig":
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        raw: Dict[str, Any] = dict(cfg) if isinstance(cfg, Mapping) else dict(vars(cfg))
        if "iters" not in raw and "total_iters" in raw and raw["total_iters"] is not None:
            raw["iters"] = raw["total_iters"]
        valid_fields = set(cls.__dataclass_fields__.keys())
        kwargs: Dict[str, Any] = {}
        for k in valid_fields:
            if k in raw and raw[k] is not None:
                kwargs[k] = raw[k]
        # Map optional CLI-style prefixed flags (e.g., reggan_max_disp_px) if present
        prefix = "reggan_"
        for k, v in raw.items():
            if k.startswith(prefix) and v is not None:
                short = k[len(prefix):]
                if short in valid_fields and short not in kwargs:
                    kwargs[short] = v
        return cls(**kwargs)

    @classmethod
    def from_any(
        cls,
        cfg: Optional[Union["RegGANConfig", Mapping[str, Any], argparse.Namespace]],
    ) -> "RegGANConfig":
        return cls.from_obj(cfg)


# ----------------------------------------------------------------------------- utils
@contextmanager
def _freeze_bn_stats(module: nn.Module) -> Iterator[None]:
    """Keep BatchNorm in train-batch mode without mutating running_mean/running_var."""
    saved: List[Tuple[nn.BatchNorm2d, bool]] = []
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved.append((m, m.track_running_stats))
            m.track_running_stats = False
    try:
        yield
    finally:
        for m, prev in saved:
            m.track_running_stats = prev


def _safe_group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    g = min(max_groups, channels)
    while g > 1 and (channels % g) != 0:
        g -= 1
    return nn.GroupNorm(g, channels)


def _gaussian_1d_kernel(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    return k / k.sum().clamp(min=1e-12)


def _separable_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Reflect-padded separable 2D Gaussian low-pass filter (no zero-padding border drop)."""
    if sigma <= 0.0:
        return x
    c = x.shape[1]
    k1d = _gaussian_1d_kernel(sigma, x.device, x.dtype)
    pad = k1d.numel() // 2
    # Clamp reflect pad when input is tiny (must be < spatial size)
    max_pad = max(0, min(x.shape[2], x.shape[3]) - 1)
    if pad > max_pad:
        pad = max_pad
        if pad == 0:
            return x
        coords = torch.arange(-pad, pad + 1, device=x.device, dtype=x.dtype)
        k1d = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
        k1d = k1d / k1d.sum().clamp(min=1e-12)
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    y = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    y = F.conv2d(y, kx, groups=c)
    y = F.pad(y, (0, 0, pad, pad), mode="reflect")
    y = F.conv2d(y, ky, groups=c)
    return y


def _macro_pool(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Gaussian-smoothed stride-s macro pooling (suppresses high-frequency nuclear shift)."""
    h, w = x.shape[2], x.shape[3]
    s = max(1, min(int(scale), h, w))
    if s <= 1:
        return x
    blurred = _separable_gaussian_blur(x, sigma=0.5 * s)
    return F.avg_pool2d(blurred, kernel_size=s, stride=s)


def rgb_to_opponent_chroma(x_m11: torch.Tensor) -> torch.Tensor:
    """Map RGB in [-1, 1] to weighted luminance-opponent chroma [0.5*L, 1.5*C_RG, 1.5*C_BY].

    Follows PHASE2_DESIGN.md: preserves free RGB + native gray glass while weighting
    H&E green-absorption (R - G) and Hematoxylin blue-yellow contrast 3x over luminance.
    """
    x01 = (x_m11.float() + 1.0) * 0.5
    r, g, b = x01[:, 0:1], x01[:, 1:2], x01[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    c_rg = r - g
    c_by = b - 0.5 * (r + g)
    return torch.cat([0.5 * lum, 1.5 * c_rg, 1.5 * c_by], dim=1)


def pair_confidence_weights(
    pair_iou: Optional[torch.Tensor],
    batch: int,
    device: torch.device,
    iou_min: float,
    iou_max: float = 0.85,
) -> torch.Tensor:
    """Detached slide-pair overlap weights q_b in [0.25, 1.0] (PHASE2_DESIGN.md Sec. 4)."""
    if pair_iou is None:
        return torch.ones(batch, device=device, dtype=torch.float32)
    iou = pair_iou.detach().to(device=device, dtype=torch.float32).reshape(-1)
    if iou.numel() == 1 and batch > 1:
        iou = iou.expand(batch)
    if iou.numel() != batch:
        raise ValueError(f"Expected pair_iou of length {batch}, got {iou.numel()}")
    denom = max(1e-6, float(iou_max) - float(iou_min))
    return ((iou - float(iou_min)) / denom).clamp(0.25, 1.0)


# ----------------------------------------------------------------------------- warping & smoothness
def warp_image(
    img: torch.Tensor,
    flow_px: torch.Tensor,
    padding_mode: str = "border",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiably warp ``img`` by pixel displacement ``flow_px = (dx, dy)``.

    Uses ``padding_mode='border'`` (never zero-fill) to avoid artificial black/gray
    border artifacts (CASE-041). Returns ``(warped, valid_mask)`` where ``valid_mask``
    is a detached ``(B, 1, H, W)`` float32 mask marking strictly in-bounds samples.
    """
    if img.ndim != 4 or flow_px.ndim != 4 or flow_px.shape[1] != 2:
        raise ValueError(f"Expected img (B,C,H,W) and flow_px (B,2,H,W), got {img.shape} and {flow_px.shape}")
    b, _, h, w = img.shape
    if flow_px.shape[0] != b or flow_px.shape[2] != h or flow_px.shape[3] != w:
        raise ValueError(f"Shape mismatch: img={img.shape} vs flow_px={flow_px.shape}")

    dev = img.device
    ys = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32)
    base_y, base_x = torch.meshgrid(ys, xs, indexing="ij")
    scale_x = 2.0 / max(w - 1, 1)
    scale_y = 2.0 / max(h - 1, 1)

    flow_f = flow_px.float()
    grid_x = base_x.unsqueeze(0) + flow_f[:, 0] * scale_x
    grid_y = base_y.unsqueeze(0) + flow_f[:, 1] * scale_y
    grid = torch.stack([grid_x, grid_y], dim=-1)

    warped = F.grid_sample(
        img.float(),
        grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )
    with torch.no_grad():
        valid = ((grid_x.abs() <= 1.0) & (grid_y.abs() <= 1.0)).float().unsqueeze(1).detach()
    return warped, valid


def deformation_smoothness_loss(
    flow_px: torch.Tensor,
    lambda_fold: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Smoothness gradient energy + diffeomorphic Jacobian folding penalty.

    Computes ``||grad phi||_2^2 + lambda_fold * mean(ReLU(-det J_phi))`` in pixel
    units, where ``J_phi = I + grad(phi)``. Identity or pure translation gives 0.
    """
    flow_f = flow_px.float()
    dx_x = flow_f[:, 0, :, 1:] - flow_f[:, 0, :, :-1]
    dy_x = flow_f[:, 0, 1:, :] - flow_f[:, 0, :-1, :]
    dx_y = flow_f[:, 1, :, 1:] - flow_f[:, 1, :, :-1]
    dy_y = flow_f[:, 1, 1:, :] - flow_f[:, 1, :-1, :]

    grad_pen = (dx_x.pow(2).mean() + dy_x.pow(2).mean()) + (dx_y.pow(2).mean() + dy_y.pow(2).mean())

    # Align partial derivatives on the common (H - 1, W - 1) grid
    j11 = 1.0 + dx_x[:, :-1, :]
    j12 = dy_x[:, :, :-1]
    j21 = dx_y[:, :-1, :]
    j22 = 1.0 + dy_y[:, :, :-1]
    det_j = j11 * j22 - j12 * j21
    fold_pen = F.relu(-det_j).mean()

    total = grad_pen + float(lambda_fold) * fold_pen
    with torch.no_grad():
        mag = torch.sqrt(flow_f[:, 0].pow(2) + flow_f[:, 1].pow(2) + 1e-12)
        logs = {
            "reg_smooth_grad": float(grad_pen.detach().item()),
            "reg_smooth_fold": float(fold_pen.detach().item()),
            "reg_fold_frac": float((det_j <= 0.0).float().mean().item()),
            "reg_disp_mean_px": float(mag.mean().item()),
            "reg_disp_max_px": float(mag.max().item()),
        }
    return total, logs


# ----------------------------------------------------------------------------- registration net
class CoarseBSplineRegNet(nn.Module):
    """Lightweight 4-layer CNN predicting a capped coarse B-spline control-point grid.

    Takes ``cat([fake_b, real_b], dim=1)`` (6 ch in [-1, 1]), outputs a ``(B, 2, G, G)``
    control grid bounded by ``tanh * max_disp_px``, and bicubically upsamples it to a
    smooth dense displacement field ``phi`` in ``[-max_disp_px, max_disp_px]``.
    """

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 32,
        grid_size: int = 16,
        max_disp_px: float = 20.0,
    ) -> None:
        super().__init__()
        if grid_size < 2:
            raise ValueError(f"grid_size must be >= 2, got {grid_size}")
        if max_disp_px <= 0.0:
            raise ValueError(f"max_disp_px must be > 0, got {max_disp_px}")
        c = int(base_channels)
        self.grid_size = int(grid_size)
        self.max_disp_px = float(max_disp_px)

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
            _safe_group_norm(c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
            _safe_group_norm(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
            _safe_group_norm(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, c * 4, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
            _safe_group_norm(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))
        self.refine = nn.Sequential(
            nn.Conv2d(c * 4, c * 4, 3, padding=1, padding_mode="reflect", bias=False),
            _safe_group_norm(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flow_head = nn.Conv2d(c * 4, 2, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Strict zero-init on displacement head -> identity warp at iteration 0
        nn.init.zeros_(self.flow_head.weight)
        if self.flow_head.bias is not None:
            nn.init.zeros_(self.flow_head.bias)

    def predict_control_grid(self, moving: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        x = torch.cat([moving.float(), fixed.float()], dim=1)
        h = self.refine(self.pool(self.encoder(x)))
        return self.max_disp_px * torch.tanh(self.flow_head(h))

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        h_out, w_out = moving.shape[2], moving.shape[3]
        ctrl = self.predict_control_grid(moving, fixed)
        flow = F.interpolate(ctrl, size=(h_out, w_out), mode="bicubic", align_corners=True)
        # Hard clamp prevents bicubic spline ringing from exceeding the displacement cap
        return flow.clamp(-self.max_disp_px, self.max_disp_px)


# ----------------------------------------------------------------------------- mirror-aware guard
def _apply_v4_op(x: torch.Tensor, op: int) -> torch.Tensor:
    """Apply axis-aligned V4 orientation op: 0=id, 1=hflip, 2=vflip, 3=hvflip (180 deg)."""
    if op == 0:
        return x
    if op == 1:
        return torch.flip(x, dims=(-1,))
    if op == 2:
        return torch.flip(x, dims=(-2,))
    if op == 3:
        return torch.flip(x, dims=(-2, -1))
    raise ValueError(f"Invalid V4 op={op}")


@torch.no_grad()
def _coarse_structure_descriptor(x_m11: torch.Tensor, pool_grid: int = 8) -> torch.Tensor:
    """Domain-invariant coarse tissue-structure descriptor for brightfield THÔ & H&E.

    Combines relative tissue darkness (below per-image 90th-percentile glass brightness)
    with local contrast so glass is near 0 and tissue density correlates positively
    across unstained THÔ and stained H&E slides.
    """
    x01 = ((x_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    lum = 0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3]
    b = lum.shape[0]
    flat = lum.reshape(b, -1)
    q90 = torch.quantile(flat, 0.90, dim=1).view(b, 1, 1, 1)
    dark = F.relu(q90 - lum)
    local_mean = F.avg_pool2d(F.pad(lum, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    contrast = (lum - local_mean).abs()
    desc = dark + 0.5 * contrast
    return F.adaptive_avg_pool2d(desc, (pool_grid, pool_grid))


@torch.no_grad()
def resolve_mirror_orientation(
    real_a: torch.Tensor,
    real_b: torch.Tensor,
    margin: float = 0.10,
    pool_grid: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detect residual mirror flips (V4) between THÔ ``real_a`` and H&E ``real_b``.

    For each sample in the batch, compares Pearson correlation of coarse tissue-structure
    descriptors under ``{identity, hflip, vflip, hvflip}``. Switches away from identity
    only if a flipped orientation beats identity by at least ``margin``.
    Returns ``(aligned_real_b, chosen_ops)`` with ``chosen_ops`` in ``{0, 1, 2, 3}``.
    """
    da = _coarse_structure_descriptor(real_a, pool_grid=pool_grid)
    db = _coarse_structure_descriptor(real_b, pool_grid=pool_grid)
    b = da.shape[0]

    def _norm_vec(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v = t.reshape(b, -1)
        v = v - v.mean(dim=1, keepdim=True)
        n = v.norm(dim=1, keepdim=True)
        return v / n.clamp(min=1e-6), n.squeeze(1)

    va, na = _norm_vec(da)
    sims = []
    nb_base = None
    for op in range(4):
        vb, nb = _norm_vec(_apply_v4_op(db, op))
        if op == 0:
            nb_base = nb
        sims.append((va * vb).sum(dim=1))
    sim_mat = torch.stack(sims, dim=1)  # (B, 4)

    best_sim, best_op = sim_mat.max(dim=1)
    id_sim = sim_mat[:, 0]
    valid_signal = (na > 1e-4) & (nb_base > 1e-4)  # type: ignore[operator]
    choose_flip = valid_signal & (best_op != 0) & (best_sim > id_sim + float(margin))
    chosen_ops = torch.where(choose_flip, best_op, torch.zeros_like(best_op))

    if not bool(choose_flip.any().item()):
        return real_b, chosen_ops

    out = real_b.clone()
    for i in range(b):
        op_i = int(chosen_ops[i].item())
        if op_i != 0:
            out[i] = _apply_v4_op(real_b[i : i + 1], op_i)[0]
    return out, chosen_ops


# ----------------------------------------------------------------------------- confidence mask
@torch.no_grad()
def compute_detached_confidence_mask(
    warped_fake: torch.Tensor,
    real_b: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    pool_scale: int = 16,
    conf_thresh: float = 0.35,
) -> torch.Tensor:
    """Compute strictly detached spatial confidence mask M_conf in [0, 1] (CASE-042).

    Evaluated at macro scale ``pool_scale`` on [0, 1] images so cell birth/death across
    4-5 um serial sections receives near-zero weight without ever backpropagating into
    the mask (preventing CASE-042 gradient sign inversion).
    """
    h, w = warped_fake.shape[2], warped_fake.shape[3]
    wf01 = ((warped_fake.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
    rb01 = ((real_b.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
    s = max(1, min(int(pool_scale), max(1, min(h, w) // 2)))
    p_wf = _macro_pool(wf01, s)
    p_rb = _macro_pool(rb01, s)
    l1_diff = (p_wf - p_rb).abs().mean(dim=1, keepdim=True)
    conf_coarse = (1.0 - l1_diff / max(float(conf_thresh), 1e-6)).clamp(0.0, 1.0)
    conf = F.interpolate(conf_coarse, size=(h, w), mode="bilinear", align_corners=False)
    if valid_mask is not None:
        conf = conf * valid_mask.detach().float()
    return conf.clamp(0.0, 1.0).detach()


# ----------------------------------------------------------------------------- DISTS + Macro LF losses
class L2Pool2d(nn.Module):
    """Anti-aliased Hanning-window L2 pooling (Ding et al., IEEE TPAMI 2020 DISTS)."""

    def __init__(self, channels: int, filter_size: int = 5, stride: int = 2) -> None:
        super().__init__()
        self.channels = int(channels)
        self.stride = int(stride)
        self.pad = (filter_size - 1) // 2
        hann = torch.hann_window(filter_size + 2, periodic=False)[1:-1]
        k2d = hann[:, None] * hann[None, :]
        k2d = k2d / k2d.sum()
        self.register_buffer("filt", k2d[None, None].repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = x.float().pow(2)
        p = min(self.pad, max(0, min(x_sq.shape[2], x_sq.shape[3]) - 1))
        if p > 0:
            x_sq = F.pad(x_sq, (p, p, p, p), mode="reflect")
        # If input is smaller than filter, fall back safely to avg_pool2d
        if x_sq.shape[2] < self.filt.shape[2] or x_sq.shape[3] < self.filt.shape[3]:
            return torch.sqrt(F.avg_pool2d(x.float().pow(2), self.stride, stride=self.stride) + 1e-12)
        pooled = F.conv2d(x_sq, self.filt, stride=self.stride, groups=self.channels)
        return torch.sqrt(pooled.clamp(min=0.0) + 1e-12)


class _FrozenPyramidExtractor(nn.Module):
    """Zero-download, strictly frozen multi-scale anti-aliased feature extractor.

    Produces coarse feature maps at strides 4, 8, and 16 (zero full-res pixel stage)
    using deterministic opponent-chroma + oriented/orthogonal conv banks and L2Pool2d.
    Used when ``dists_backbone='frozen_pyramid'`` or as offline fallback for ``'auto'``.
    """

    name = "frozen_pyramid"

    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, padding_mode="reflect", bias=False)
        self.p1a = L2Pool2d(16, stride=2)
        self.p1b = L2Pool2d(16, stride=2)  # stride 4
        self.c2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, padding_mode="reflect", bias=False)
        self.p2 = L2Pool2d(32, stride=2)  # stride 8
        self.c3 = nn.Conv2d(32, 48, kernel_size=3, padding=1, padding_mode="reflect", bias=False)
        self.p3 = L2Pool2d(48, stride=2)  # stride 16

        g = torch.Generator().manual_seed(202604)
        for conv in (self.c1, self.c2, self.c3):
            w = torch.randn(conv.weight.shape, generator=g)
            w = w / (w.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-6)
            with torch.no_grad():
                conv.weight.copy_(w)
            conv.weight.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "_FrozenPyramidExtractor":
        return super().train(False)

    def forward(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        opp = rgb_to_opponent_chroma(x_m11)
        f1 = self.p1b(self.p1a(F.relu(self.c1(opp))))
        f2 = self.p2(F.relu(self.c2(f1)))
        f3 = self.p3(F.relu(self.c3(f2)))
        return [f1, f2, f3]


class _VGG16L2PoolExtractor(nn.Module):
    """Frozen anti-aliased ImageNet VGG16-L2Pool extractor (Ding et al. 2020 DISTS).

    Extracts coarse stages ``relu2_2`` (stride 2), ``relu3_3`` (stride 4),
    ``relu4_3`` (stride 8), and ``relu5_3`` (stride 16) — strictly omitting full-res
    raw pixel stage 0 and ``relu1_2``. Respects Anti-Goodhart rule (ImageNet weights,
    never Phikon-v2 / Midnight / Lunit-DINO).
    """

    name = "vgg16_l2pool"

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.stage1 = nn.Sequential(*[feats[i] for i in range(0, 4)])
        self.stage2 = nn.Sequential(L2Pool2d(64), *[feats[i] for i in range(5, 9)])
        self.stage3 = nn.Sequential(L2Pool2d(128), *[feats[i] for i in range(10, 16)])
        self.stage4 = nn.Sequential(L2Pool2d(256), *[feats[i] for i in range(17, 23)])
        self.stage5 = nn.Sequential(L2Pool2d(512), *[feats[i] for i in range(24, 30)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "_VGG16L2PoolExtractor":
        return super().train(False)

    def forward(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        x01 = ((x_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        h = (x01 - self.mean) / self.std
        h = self.stage1(h)
        h2 = self.stage2(h)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)
        h5 = self.stage5(h4)
        return [h2, h3, h4, h5]


def _build_dists_extractor(backbone: str) -> nn.Module:
    if backbone == "frozen_pyramid":
        return _FrozenPyramidExtractor()
    if backbone == "vgg16":
        return _VGG16L2PoolExtractor()
    # "auto": prefer genuine ImageNet VGG16-L2Pool when available, fall back offline
    try:
        return _VGG16L2PoolExtractor()
    except Exception:
        return _FrozenPyramidExtractor()


class WeightedDISTSLoss(nn.Module):
    """Confidence-weighted coarse-feature DISTS loss (Ding et al., IEEE TPAMI 2020).

    Computes spatially confidence-weighted texture (mean) and structure (var/cov)
    similarity over strictly coarse feature stages (no full-resolution raw pixel L1).
    """

    def __init__(
        self,
        backbone: str = "auto",
        c1: float = 1e-6,
        c2: float = 1e-6,
    ) -> None:
        super().__init__()
        self.extractor = _build_dists_extractor(backbone)
        self.backbone_name: str = str(getattr(self.extractor, "name", backbone))
        self.c1 = float(c1)
        self.c2 = float(c2)

    def train(self, mode: bool = True) -> "WeightedDISTSLoss":
        super().train(False)
        self.extractor.eval()
        return self

    def forward(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        conf_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return per-sample DISTS distance in [0, ~2], shape ``(B,)``."""
        feats_x = self.extractor(pred_m11)
        with torch.no_grad():
            feats_y = [f.detach() for f in self.extractor(target_m11)]

        b = pred_m11.shape[0]
        per_stage: List[torch.Tensor] = []
        for fx, fy in zip(feats_x, feats_y):
            fx = fx.float()
            fy = fy.float()
            hk, wk = fx.shape[2], fx.shape[3]
            if conf_mask is not None:
                w = F.interpolate(conf_mask.detach().float(), size=(hk, wk), mode="area")
                w_sum = w.sum(dim=(2, 3), keepdim=True)
                has_conf = (w_sum.squeeze(1).squeeze(1).squeeze(1) > 1e-4).float()
                w_norm = w / w_sum.clamp(min=1e-6)
            else:
                has_conf = torch.ones(b, device=fx.device, dtype=torch.float32)
                w_norm = torch.full((b, 1, hk, wk), 1.0 / float(hk * wk), device=fx.device, dtype=torch.float32)

            mu_x = (w_norm * fx).sum(dim=(2, 3), keepdim=True)
            mu_y = (w_norm * fy).sum(dim=(2, 3), keepdim=True)
            dx = fx - mu_x
            dy = fy - mu_y
            var_x = (w_norm * dx.pow(2)).sum(dim=(2, 3), keepdim=True)
            var_y = (w_norm * dy.pow(2)).sum(dim=(2, 3), keepdim=True)
            cov_xy = (w_norm * dx * dy).sum(dim=(2, 3), keepdim=True)

            l_sim = (2.0 * mu_x * mu_y + self.c1) / (mu_x.pow(2) + mu_y.pow(2) + self.c1)
            s_sim = (2.0 * cov_xy + self.c2) / (var_x + var_y + self.c2)
            # Distance = 1 - 0.5*(texture + structure), averaged across channels
            dist_k = (1.0 - 0.5 * (l_sim + s_sim)).squeeze(-1).squeeze(-1).mean(dim=1)
            per_stage.append(dist_k * has_conf)

        return torch.stack(per_stage, dim=0).mean(dim=0)


class MacroLowFreqAlignLoss(nn.Module):
    """Macro-only (>= 16 px) confidence-weighted opponent-chroma alignment loss.

    Provides smooth low-frequency registration gradients for ``R`` without ever
    comparing raw full-resolution pixels (zero nuclear blurring / CASE-036 safe).
    """

    def __init__(self, scales: Sequence[int] = (16, 32)) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        if not self.scales or any(s < 16 for s in self.scales):
            raise ValueError(f"Macro scales must all be >= 16 px, got {self.scales}")

    def forward(
        self,
        pred_m11: torch.Tensor,
        target_m11: torch.Tensor,
        conf_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return per-sample macro opponent-chroma L1 distance, shape ``(B,)``."""
        cp = rgb_to_opponent_chroma(pred_m11)
        ct = rgb_to_opponent_chroma(target_m11.detach())
        b = cp.shape[0]
        per_scale: List[torch.Tensor] = []
        for s in self.scales:
            pp = _macro_pool(cp, s)
            pt = _macro_pool(ct, s)
            diff = (pp - pt).abs().mean(dim=1, keepdim=True)  # (B, 1, Hs, Ws)
            if conf_mask is not None:
                w = F.interpolate(conf_mask.detach().float(), size=pp.shape[2:], mode="area")
                w_sum = w.sum(dim=(1, 2, 3))
                has_conf = (w_sum > 1e-4).float()
                val = (diff * w).sum(dim=(1, 2, 3)) / w_sum.clamp(min=1e-6)
                per_scale.append(val * has_conf)
            else:
                per_scale.append(diff.mean(dim=(1, 2, 3)))
        if not per_scale:
            return torch.zeros(b, device=cp.device, dtype=torch.float32)
        return torch.stack(per_scale, dim=0).mean(dim=0)


# ----------------------------------------------------------------------------- equivariance guard
def sample_smooth_random_flow(
    batch: int,
    h: int,
    w: int,
    max_disp_px: float,
    grid_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample a smooth random deformation field ``psi`` bounded in ``[-max_disp_px, max_disp_px]``."""
    ctrl = (torch.rand(batch, 2, grid_size, grid_size, device=device, dtype=torch.float32) * 2.0 - 1.0) * float(
        max_disp_px
    )
    flow = F.interpolate(ctrl, size=(h, w), mode="bicubic", align_corners=True)
    return flow.clamp(-float(max_disp_px), float(max_disp_px))


def deformation_equivariance_loss(
    gen: nn.Module,
    real_a_pair: torch.Tensor,
    fake_b_pair: torch.Tensor,
    max_disp_px: float = 12.0,
    grid_size: int = 4,
) -> torch.Tensor:
    """Honkamaa et al. (MedIA 2023) deformation-equivariance loss.

    Computes ``||G(T_psi(X)) - T_psi(sg(G(X)))||_1`` over strictly in-bounds warped
    coordinates while freezing ``G``'s BatchNorm running statistics so pure-THÔ stats
    are never perturbed by warped crops.
    """
    b, _, h, w = real_a_pair.shape
    psi = sample_smooth_random_flow(b, h, w, max_disp_px, grid_size, real_a_pair.device)
    warped_a, valid = warp_image(real_a_pair.detach(), psi, padding_mode="border")
    with torch.no_grad():
        warped_fake_target, _ = warp_image(fake_b_pair.detach(), psi, padding_mode="border")
    with _freeze_bn_stats(gen):
        pred_from_warped = gen(warped_a.to(dtype=real_a_pair.dtype)).float()
    diff = (pred_from_warped - warped_fake_target.detach()).abs().mean(dim=1, keepdim=True)
    denom = valid.sum().clamp(min=1.0)
    return (diff * valid).sum() / denom


# ----------------------------------------------------------------------------- Phase 2 hook class
class RegGANPhase2Loss:
    """Safeguarded Coarse-Reg-CUT Phase 2 loss hook compatible with ``train.py``.

    Exposes the same hook contract as ``asp.py`` ``Phase2Loss``:
    - ``compute(real_a_pair, fake_b_pair, real_b_pair, it, pair_iou=None) -> (loss, logs)``
    - ``set_lr(lr)``, ``zero_grad()``, ``step(scaler=None)``, ``state_dict()``, ``load_state_dict(state)``
    """

    name: str = "reggan"

    def __init__(
        self,
        gen: nn.Module,
        cfg: Optional[Union[RegGANConfig, Mapping[str, Any], argparse.Namespace]] = None,
    ) -> None:
        self.gen = gen
        self.cfg = RegGANConfig.from_obj(cfg)
        p = next(gen.parameters(), None)
        self.device = p.device if p is not None else torch.device("cpu")

        self.reg_net = CoarseBSplineRegNet(
            in_channels=6,
            base_channels=self.cfg.reg_channels,
            grid_size=self.cfg.grid_size,
            max_disp_px=float(self.cfg.max_disp_px),
        ).to(self.device)
        self.dists = WeightedDISTSLoss(backbone=self.cfg.dists_backbone).to(self.device)
        self.lf_loss = MacroLowFreqAlignLoss(scales=self.cfg.lf_scales).to(self.device)
        self.opt_r = torch.optim.Adam(
            self.reg_net.parameters(),
            lr=float(self.cfg.lr_r),
            betas=(0.5, 0.999),
        )
        self._last_flow: Optional[torch.Tensor] = None
        self._last_conf: Optional[torch.Tensor] = None
        self._last_mirror_ops: Optional[torch.Tensor] = None

    def parameters(self) -> Iterator[nn.Parameter]:
        return self.reg_net.parameters()

    def train(self, mode: bool = True) -> "RegGANPhase2Loss":
        self.reg_net.train(mode)
        self.dists.eval()
        return self

    def eval(self) -> "RegGANPhase2Loss":
        return self.train(False)

    def to(self, device: Union[str, torch.device]) -> "RegGANPhase2Loss":
        self.device = torch.device(device)
        self.reg_net.to(self.device)
        self.dists.to(self.device)
        self.lf_loss.to(self.device)
        return self

    def set_lr(self, lr: float) -> None:
        lr_r = float(lr) * float(self.cfg.lr_r_ratio)
        for group in self.opt_r.param_groups:
            group["lr"] = lr_r

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.opt_r.zero_grad(set_to_none=set_to_none)

    def step(self, scaler: Optional[Any] = None) -> None:
        if scaler is not None:
            if self.cfg.grad_clip_r > 0.0:
                scaler.unscale_(self.opt_r)
                torch.nn.utils.clip_grad_norm_(self.reg_net.parameters(), self.cfg.grad_clip_r)
            scaler.step(self.opt_r)
        else:
            if self.cfg.grad_clip_r > 0.0:
                torch.nn.utils.clip_grad_norm_(self.reg_net.parameters(), self.cfg.grad_clip_r)
            self.opt_r.step()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "reg_net": self.reg_net.state_dict(),
            "opt_r": self.opt_r.state_dict(),
            "config": asdict(self.cfg),
            "dists_backbone": self.dists.backbone_name,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.reg_net.load_state_dict(state["reg_net"])
        if "opt_r" in state:
            self.opt_r.load_state_dict(state["opt_r"])

    def compute(
        self,
        real_a_pair: torch.Tensor,
        fake_b_pair: Optional[torch.Tensor],
        real_b_pair: torch.Tensor,
        it: int,
        pair_iou: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute safeguarded Coarse-Reg-CUT Phase 2 loss and scalar log dictionary.

        Args:
            real_a_pair: ``(B, 3, H, W)`` unstained THÔ pair crops in ``[-1, 1]``.
            fake_b_pair: ``(B, 3, H, W)`` generator predictions ``G(real_a_pair)`` in ``[-1, 1]``
                (if ``None``, computed via ``gen(real_a_pair)`` under frozen BN stats).
            real_b_pair: ``(B, 3, H, W)`` registered serial H&E target crops in ``[-1, 1]``.
            it: Current global training iteration (0-based integer).
            pair_iou: Optional ``(B,)`` slide-pair silhouette IoU from ``PairedBankDataset``.

        Returns:
            ``(total_loss, logs)`` where ``total_loss`` is a scalar float32 tensor with
            gradients flowing to both ``G`` (via ``fake_b_pair`` and equivariance) and
            ``reg_net`` (via ``phi``), and ``logs`` maps metric names to finite floats.
        """
        cfg = self.cfg
        if fake_b_pair is None:
            with _freeze_bn_stats(self.gen):
                fake_b_pair = self.gen(real_a_pair)
        dev = fake_b_pair.device
        if dev != self.device:
            self.to(dev)
        bsz = real_a_pair.shape[0]
        if fake_b_pair.shape != real_a_pair.shape or real_b_pair.shape != real_a_pair.shape:
            raise ValueError(
                f"Paired tensor shape mismatch: real_a={real_a_pair.shape}, "
                f"fake_b={fake_b_pair.shape}, real_b={real_b_pair.shape}"
            )

        # 1) Mirror-aware orientation guard (detached)
        with torch.autocast(device_type=dev.type, enabled=False):
            real_a_f = real_a_pair.float()
            fake_b_f = fake_b_pair.float()
            real_b_f = real_b_pair.float()

            if cfg.mirror_aware:
                real_b_use, mirror_ops = resolve_mirror_orientation(
                    real_a_f,
                    real_b_f,
                    margin=cfg.mirror_margin,
                    pool_grid=cfg.mirror_pool_grid,
                )
            else:
                real_b_use = real_b_f
                mirror_ops = torch.zeros(bsz, device=dev, dtype=torch.long)
            self._last_mirror_ops = mirror_ops

            # 2) Slide-pair IoU confidence weight q_b
            q_b = pair_confidence_weights(
                pair_iou,
                batch=bsz,
                device=dev,
                iou_min=float(cfg.iou_min),
                iou_max=cfg.iou_max,
            )

            # 3) Coarse B-spline flow prediction (detach fake_b at R input to block G-R collusion)
            flow_px = self.reg_net(fake_b_f.detach(), real_b_use.detach())
            warped_fake, valid_mask = warp_image(fake_b_f, flow_px, padding_mode="border")
            self._last_flow = flow_px.detach()

            # 4) Strictly detached macro confidence mask M_conf (CASE-042 invariant)
            m_conf = compute_detached_confidence_mask(
                warped_fake,
                real_b_use,
                valid_mask=valid_mask,
                pool_scale=cfg.conf_pool,
                conf_thresh=cfg.conf_thresh,
            )
            self._last_conf = m_conf

            # 5) Feature-level DISTS + macro low-frequency opponent-chroma alignment (NO raw pixel L1)
            dists_per = self.dists(warped_fake, real_b_use, conf_mask=m_conf)
            lf_per = self.lf_loss(warped_fake, real_b_use, conf_mask=m_conf)
            loss_dists = (q_b * dists_per).mean()
            loss_lf = (q_b * lf_per).mean()
            loss_align = cfg.lambda_dists * loss_dists + cfg.lambda_lf * loss_lf

            # 6) Smoothness + diffeomorphic Jacobian folding guard
            loss_smooth, smooth_logs = deformation_smoothness_loss(flow_px, lambda_fold=cfg.lambda_fold)

        # 7) Honkamaa (2023) deformation-equivariance guard (periodic, BN-stats frozen)
        run_equiv = cfg.lambda_eq > 0.0 and cfg.equiv_every > 0 and (int(it) % int(cfg.equiv_every) == 0)
        if run_equiv:
            loss_equiv = deformation_equivariance_loss(
                self.gen,
                real_a_pair,
                fake_b_pair,
                max_disp_px=cfg.equiv_max_disp_px,
                grid_size=cfg.equiv_grid_size,
            ).float()
        else:
            loss_equiv = torch.zeros((), device=dev, dtype=torch.float32)

        total = cfg.lambda_reg * loss_align + cfg.lambda_smooth * loss_smooth + cfg.lambda_eq * loss_equiv

        logs: Dict[str, float] = {
            "p2_total": float(total.detach().item()),
            "reg_align": float(loss_align.detach().item()),
            "reg_dists": float(loss_dists.detach().item()),
            "reg_lf": float(loss_lf.detach().item()),
            "reg_smooth": float(loss_smooth.detach().item()),
            "reg_equiv": float(loss_equiv.detach().item()),
            "reg_conf_mean": float(m_conf.mean().item()),
            "reg_mirror_frac": float((mirror_ops != 0).float().mean().item()),
            "reg_q_mean": float(q_b.mean().item()),
            **smooth_logs,
        }
        if not all(math.isfinite(v) for v in logs.values()):
            raise FloatingPointError(f"Non-finite RegGAN Phase 2 logs at iter {it}: {logs}")
        return total, logs


# Alias matching the shared Phase 2 hook name
Phase2Loss = RegGANPhase2Loss

__all__ = [
    "DEFAULT_IOU_MIN_BY_MAG",
    "DEFAULT_MAX_DISP_BY_MAG",
    "CoarseBSplineRegNet",
    "L2Pool2d",
    "MacroLowFreqAlignLoss",
    "Phase2Loss",
    "RegGANConfig",
    "RegGANPhase2Loss",
    "WeightedDISTSLoss",
    "compute_detached_confidence_mask",
    "deformation_equivariance_loss",
    "deformation_smoothness_loss",
    "pair_confidence_weights",
    "resolve_mirror_orientation",
    "rgb_to_opponent_chroma",
    "sample_smooth_random_flow",
    "warp_image",
]

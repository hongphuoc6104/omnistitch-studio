"""Phase 2 (ASP-LF-CUT) weak-paired supervision for HE-CUT on adjacent serial sections.

Implements Rank #1 option from ``docs_nckh/research/he_cut/PHASE2_DESIGN.md``:
1. Coarse-scale Neighborhood Adaptive Supervised PatchNCE (``NeighborhoodASPLoss``):
   - Taps strictly stride-4 semantic encoder layers of ``ResnetGenerator`` (auto-discovered
     so it is invariant to BlurPool / ResBlock counts, excluding shallow stride-1/2 taps).
   - Dedicated target-domain 2-layer MLP head ``F_asp`` (never shares weights with CUT's
     cross-domain ``Fm``) with float32 L2 normalization (``eps=1e-6``).
   - Soft local neighborhood pooling over ``N_r(s) = {u : ||u - s||_inf <= r}``
     (``r=2`` -> +/-8 px at 4X; ``r=4`` -> +/-16 px at 10X; ``r=0`` recovers vanilla ASP
     of Li et al., MICCAI 2023).
   - Scheduled Gaussian down-weighting ``w_t(c) = (1 - g(t/T)) + g(t/T) * h(c)`` silencing
     mismatched/absent glands across adjacent 4-5 um serial cuts.
   - Freezes ``G`` BatchNorm running stats during all H&E / ``encode()`` passes so
     ``G_ema.eval()`` tiled inference always normalizes THÔ with pure-THÔ stats.
2. Macro-only Low-Frequency Opponent-Chroma & Glass Envelope Loss (``MacroLowFreqChromaLoss``):
   - Converts ``[-1, 1]`` RGB to ``C(I) = [0.5*L, 1.5*C_RG, 1.5*C_BY]`` emphasizing H&E
     chromatic absorption 3x over luminance.
   - Applies separable Gaussian smoothing + strided avg-pool strictly at macro scales
     ``s_k in {32, 64} px`` (``sigma_k = s_k / 2``; < -40 dB gain below 20 px -> zero
     nuclear blur risk while locking patient stain balance & native gray glass).
3. Unified Phase 2 hook API ``Phase2Loss(gen, cfg)`` shared with ``--phase2 asp_lf|reggan``:
   - ``compute(real_a_pair, fake_b_pair, real_b_pair, it, pair_iou=None) -> (loss, logs)``
   - Aux optimizer lifecycle: ``set_lr``, ``zero_grad``, ``step``, ``state_dict``,
     ``load_state_dict``, ``parameters``, ``to``, ``train``, ``eval``.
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

from tools.vs_bench.data import compute_adaptive_tissue_glass_masks

from .networks import init_weights

_DEFAULTS_BY_MAG: Dict[str, Dict[str, float]] = {
    "4X": {"lambda_asp": 0.50, "lambda_lf": 0.50, "asp_radius": 2.0, "iou_tau": 0.55},
    "10X": {"lambda_asp": 0.35, "lambda_lf": 0.30, "asp_radius": 4.0, "iou_tau": 0.50},
}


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


@dataclass
class Phase2Config:
    """Configuration for ASP-LF-CUT Phase 2 weak-paired supervision."""

    mag: str = "4X"
    total_iters: int = 100_000
    lr: float = 2e-4
    lambda_asp: Optional[float] = None
    lambda_lf: Optional[float] = None
    asp_radius: Optional[int] = None
    iou_tau: Optional[float] = None
    asp_layers: Optional[Tuple[int, ...]] = None
    num_patches: int = 256
    mlp_dim: int = 256
    tau_asp: float = 0.07
    tau_w: float = 0.10
    u0: float = 0.10
    u1: float = 0.60
    mu: float = 0.75
    sigma: float = 0.25
    lf_scales: Tuple[int, ...] = (32, 64)
    pair_every: int = 1

    def __post_init__(self) -> None:
        self.mag = str(self.mag).upper()
        defaults = _DEFAULTS_BY_MAG.get(self.mag, _DEFAULTS_BY_MAG["4X"])
        if self.lambda_asp is None:
            self.lambda_asp = float(defaults["lambda_asp"])
        else:
            self.lambda_asp = float(self.lambda_asp)
        if self.lambda_lf is None:
            self.lambda_lf = float(defaults["lambda_lf"])
        else:
            self.lambda_lf = float(self.lambda_lf)
        if self.asp_radius is None:
            self.asp_radius = int(defaults["asp_radius"])
        else:
            self.asp_radius = int(self.asp_radius)
        if self.iou_tau is None:
            self.iou_tau = float(defaults["iou_tau"])
        else:
            self.iou_tau = float(self.iou_tau)

        if self.total_iters <= 0:
            raise ValueError(f"total_iters must be > 0, got {self.total_iters}")
        if self.asp_radius < 0:
            raise ValueError(f"asp_radius must be >= 0, got {self.asp_radius}")
        if self.tau_asp <= 0 or self.tau_w <= 0:
            raise ValueError(f"Temperatures must be > 0, got tau_asp={self.tau_asp}, tau_w={self.tau_w}")
        if self.sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if self.u1 <= self.u0:
            raise ValueError(f"u1 ({self.u1}) must be > u0 ({self.u0})")
        if self.asp_layers is not None:
            self.asp_layers = tuple(int(i) for i in self.asp_layers)
        self.lf_scales = tuple(int(s) for s in self.lf_scales)
        if any(s < 16 for s in self.lf_scales):
            raise ValueError(
                f"lf_scales must be strictly macro (>= 16 px; default (32, 64)), got {self.lf_scales}"
            )

    @classmethod
    def from_any(cls, cfg: Optional[Union["Phase2Config", argparse.Namespace, Mapping[str, Any]]]) -> "Phase2Config":
        """Normalize a ``Phase2Config``, ``argparse.Namespace``, dict, or ``None``."""
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        raw = dict(vars(cfg)) if isinstance(cfg, argparse.Namespace) else dict(cfg)
        kwargs: Dict[str, Any] = {}
        if "mag" in raw and raw["mag"] is not None:
            kwargs["mag"] = raw["mag"]
        if "total_iters" in raw and raw["total_iters"] is not None:
            kwargs["total_iters"] = int(raw["total_iters"])
        elif "iters" in raw and raw["iters"] is not None:
            kwargs["total_iters"] = int(raw["iters"])
        if "lr" in raw and raw["lr"] is not None:
            kwargs["lr"] = float(raw["lr"])
        for key in (
            "lambda_asp",
            "lambda_lf",
            "asp_radius",
            "iou_tau",
            "asp_layers",
            "num_patches",
            "mlp_dim",
            "tau_asp",
            "tau_w",
            "u0",
            "u1",
            "mu",
            "sigma",
            "lf_scales",
            "pair_every",
        ):
            if key in raw and raw[key] is not None:
                kwargs[key] = raw[key]
        return cls(**kwargs)


def pair_confidence_weights(
    pair_iou: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    tau_iou: float = 0.55,
) -> torch.Tensor:
    """Compute detached pair confidence ``q_b = clamp((IoU - tau) / (0.85 - tau), 0.25, 1.0)``."""
    if pair_iou is None:
        return torch.ones((batch_size,), device=device, dtype=torch.float32)
    iou_t = torch.as_tensor(pair_iou, device=device, dtype=torch.float32).detach().reshape(-1)
    if iou_t.numel() == 1 and batch_size > 1:
        iou_t = iou_t.expand(batch_size)
    if iou_t.numel() != batch_size:
        raise ValueError(f"pair_iou length {iou_t.numel()} != batch_size {batch_size}")
    denom = max(1e-6, 0.85 - float(tau_iou))
    return ((iou_t - float(tau_iou)) / denom).clamp(0.25, 1.0)


def resolve_stride4_asp_layers(
    gen: nn.Module,
    explicit_layers: Optional[Sequence[int]] = None,
) -> Tuple[Tuple[int, ...], List[int]]:
    """Discover stride-4 semantic encoder taps and their channel widths without mutating BN stats."""
    p = next(gen.parameters(), None)
    dev = p.device if p is not None else torch.device("cpu")
    dtype = p.dtype if p is not None else torch.float32
    probe_hw = 64

    with torch.no_grad():
        was_training = gen.training
        gen.eval()
        try:
            dummy = torch.zeros(1, 3, probe_hw, probe_hw, device=dev, dtype=dtype)
            if explicit_layers is not None:
                req = tuple(int(i) for i in explicit_layers)
                feats = gen.encode(dummy, req)
                return req, [int(f.shape[1]) for f in feats]

            nce_layers = tuple(int(i) for i in getattr(gen, "nce_layers", ()))
            stride4: List[int] = []
            if nce_layers:
                feats = gen.encode(dummy, nce_layers)
                for idx, feat in zip(nce_layers, feats):
                    if feat.shape[-2] == probe_hw // 4 and feat.shape[-1] == probe_hw // 4:
                        stride4.append(idx)

            # Fallback/augmentation if generator has <3 stride-4 taps in nce_layers (e.g. legacy indexing)
            if len(stride4) < 3 and hasattr(gen, "model"):
                h = dummy
                first_s4: Optional[int] = None
                for i, layer in enumerate(gen.model):
                    if h.shape[-2] == probe_hw // 4 and h.shape[-1] == probe_hw // 4:
                        if first_s4 is None:
                            first_s4 = i
                            break
                    h = layer(h)
                if first_s4 is not None and first_s4 not in stride4:
                    stride4.insert(0, first_s4)

            if not stride4:
                raise ValueError("Could not find any stride-4 encoder taps in generator")

            stride4_tuple = tuple(sorted(set(stride4)))
            feats_final = gen.encode(dummy, stride4_tuple)
            return stride4_tuple, [int(f.shape[1]) for f in feats_final]
        finally:
            gen.train(was_training)


class ASPPatchMLP(nn.Module):
    """Dedicated target-domain 2-layer MLP head ``F_asp`` with float32 L2 normalization."""

    def __init__(self, in_channels: Sequence[int], nc: int = 256) -> None:
        super().__init__()
        if not in_channels:
            raise ValueError("in_channels must be non-empty")
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(int(c), int(nc)), nn.ReLU(True), nn.Linear(int(nc), int(nc)))
            for c in in_channels
        )
        self.nc = int(nc)
        init_weights(self)

    def project(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Project ``(..., C)`` tensor through MLP ``layer_idx`` and L2-normalize in fp32."""
        orig_shape = x.shape[:-1]
        c = x.shape[-1]
        y = self.mlps[layer_idx](x.reshape(-1, c))
        y = F.normalize(y.float(), dim=-1, eps=1e-6)
        return y.reshape(*orig_shape, self.nc)


class NeighborhoodASPLoss(nn.Module):
    """Shift-tolerant Neighborhood-Pooled Adaptive Supervised PatchNCE (Li et al., MICCAI 2023)."""

    def __init__(
        self,
        num_patches: int = 256,
        radius: int = 2,
        tau_asp: float = 0.07,
        tau_w: float = 0.10,
        total_iters: int = 100_000,
        u0: float = 0.10,
        u1: float = 0.60,
        mu: float = 0.75,
        sigma: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_patches = int(num_patches)
        self.radius = int(radius)
        self.tau_asp = float(tau_asp)
        self.tau_w = float(tau_w)
        self.total_iters = int(total_iters)
        self.u0 = float(u0)
        self.u1 = float(u1)
        self.mu = float(mu)
        self.sigma = float(sigma)

    def schedule_progress(self, it: int) -> float:
        """Linear schedule ``g(t/T) = clamp((t/T - u0) / (u1 - u0), 0, 1)``."""
        u = float(max(0, it)) / float(max(1, self.total_iters))
        return max(0.0, min(1.0, (u - self.u0) / max(1e-8, self.u1 - self.u0)))

    def gaussian_weight(self, cos_sim: torch.Tensor, it: int) -> Tuple[torch.Tensor, float]:
        """Compute ``w_t(c) = (1 - g(t/T)) + g(t/T) * exp(-(min(c, mu) - mu)^2 / (2 sigma^2))``."""
        g_u = self.schedule_progress(it)
        c = cos_sim.detach().float()
        delta = torch.clamp(c, max=self.mu) - self.mu
        h_c = torch.exp(-(delta * delta) / (2.0 * self.sigma * self.sigma))
        w_t = (1.0 - g_u) + g_u * h_c
        return w_t, g_u

    def _single_layer(
        self,
        f_fake: torch.Tensor,
        f_real: torch.Tensor,
        f_asp: ASPPatchMLP,
        layer_idx: int,
        it: int,
    ) -> Tuple[torch.Tensor, float, float, float]:
        b, c, h, w = f_fake.shape
        hw = h * w
        p = min(self.num_patches, hw)
        device = f_fake.device

        pid = torch.randperm(hw, device=device)[:p]
        ys = torch.div(pid, w, rounding_mode="floor")
        xs = pid % w

        # Query embeddings (grad flows through fake_b_pair -> G and F_asp)
        flat_q = f_fake.permute(0, 2, 3, 1).reshape(b, hw, c)
        z_q = f_asp.project(layer_idx, flat_q[:, pid, :])  # (B, P, D), fp32 unit norm

        # Target key embeddings (strictly detached: no grad into G or F_asp via real_b_pair)
        with torch.no_grad():
            flat_k = f_real.detach().permute(0, 2, 3, 1).reshape(b, hw, c)
            r = self.radius
            if r == 0:
                z_k_center = f_asp.project(layer_idx, flat_k[:, pid, :])  # (B, P, D)
                z_pos = z_k_center
            else:
                offs = torch.arange(-r, r + 1, device=device)
                dy, dx = torch.meshgrid(offs, offs, indexing="ij")
                dy_flat = dy.reshape(1, -1)  # (1, K)
                dx_flat = dx.reshape(1, -1)  # (1, K)
                ny = ys.unsqueeze(1) + dy_flat  # (P, K)
                nx = xs.unsqueeze(1) + dx_flat  # (P, K)
                in_bounds = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)  # (P, K)
                ny_c = ny.clamp(0, h - 1)
                nx_c = nx.clamp(0, w - 1)
                neigh_ids = ny_c * w + nx_c  # (P, K)

                # Project only unique target spatial pixels (at most min(P*K, H*W))
                uniq_ids, inv = torch.unique(neigh_ids.reshape(-1), return_inverse=True)
                z_uniq = f_asp.project(layer_idx, flat_k[:, uniq_ids, :])  # (B, U, D)
                k_sz = (2 * r + 1) ** 2
                z_neigh = z_uniq[:, inv, :].reshape(b, p, k_sz, -1)  # (B, P, K, D)
                center_idx = r * (2 * r + 1) + r
                z_k_center = z_neigh[:, :, center_idx, :]  # (B, P, D)

                sim_nb = (z_q.detach().unsqueeze(2) * z_neigh).sum(dim=-1)  # (B, P, K)
                sim_nb = sim_nb.masked_fill(~in_bounds.unsqueeze(0), float("-inf"))
                alpha = F.softmax(sim_nb / self.tau_w, dim=-1)  # (B, P, K)
                z_pos = F.normalize((alpha.unsqueeze(-1) * z_neigh).sum(dim=2), dim=-1, eps=1e-6)

        # InfoNCE: positive = z_pos, negatives = other sampled target locations n != s
        l_pos = (z_q * z_pos).sum(dim=-1, keepdim=True) / self.tau_asp  # (B, P, 1)
        l_all = torch.bmm(z_q, z_k_center.transpose(1, 2)) / self.tau_asp  # (B, P, P)
        diag_mask = torch.eye(p, device=device, dtype=torch.bool).unsqueeze(0)
        l_neg = l_all.masked_fill(diag_mask, float("-inf"))
        logits = torch.cat([l_pos, l_neg], dim=-1)  # (B, P, P + 1), target = 0
        target = torch.zeros((b * p,), device=device, dtype=torch.long)
        per_loc = F.cross_entropy(logits.reshape(b * p, p + 1), target, reduction="none").view(b, p)

        cos_sim = (z_q.detach() * z_pos).sum(dim=-1)  # (B, P)
        w_t, g_u = self.gaussian_weight(cos_sim, it)
        per_sample = (w_t * per_loc).mean(dim=1)  # (B,)
        return per_sample, g_u, float(w_t.mean().item()), float(cos_sim.mean().item())

    def forward(
        self,
        feats_fake: Sequence[torch.Tensor],
        feats_real: Sequence[torch.Tensor],
        f_asp: ASPPatchMLP,
        it: int,
        pair_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if len(feats_fake) != len(feats_real) or not feats_fake:
            raise ValueError(f"Mismatched or empty ASP feature lists: {len(feats_fake)} vs {len(feats_real)}")
        b = feats_fake[0].shape[0]
        device = feats_fake[0].device
        q = (
            torch.ones((b,), device=device, dtype=torch.float32)
            if pair_weights is None
            else pair_weights.detach().float().to(device)
        )

        per_layer: List[torch.Tensor] = []
        w_means: List[float] = []
        cos_means: List[float] = []
        g_u = 0.0
        for idx, (ff, fr) in enumerate(zip(feats_fake, feats_real)):
            ps, g_u, wm, cm = self._single_layer(ff, fr, f_asp, idx, it)
            per_layer.append(ps)
            w_means.append(wm)
            cos_means.append(cm)

        mean_over_layers = torch.stack(per_layer, dim=0).mean(dim=0)  # (B,)
        loss = (q * mean_over_layers).mean()
        stats = {
            "g_sched": float(g_u),
            "w_mean": float(sum(w_means) / len(w_means)),
            "cos_mean": float(sum(cos_means) / len(cos_means)),
        }
        return loss, stats


def _gaussian_1d_kernel(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build normalized 1D Gaussian kernel of size ``4 * round(sigma) + 1``."""
    half = max(1, int(round(2.0 * float(sigma))))
    coords = torch.arange(-half, half + 1, device=device, dtype=dtype)
    k = torch.exp(-(coords * coords) / (2.0 * float(sigma) * float(sigma)))
    return k / k.sum()


def rgb_m11_to_opponent_chroma(x_m11: torch.Tensor) -> torch.Tensor:
    """Map ``[-1, 1]`` RGB to ``[0.5*L, 1.5*C_RG, 1.5*C_BY]`` in float32.

    ``C_RG = R - G`` directly tracks H&E green-channel absorption dip;
    ``C_BY = B - 0.5*(R + G)`` tracks Hematoxylin purple-blue balance.
    """
    x = x_m11.float()
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    c_rg = r - g
    c_by = b - 0.5 * (r + g)
    return torch.cat([0.5 * lum, 1.5 * c_rg, 1.5 * c_by], dim=1)


class MacroLowFreqChromaLoss(nn.Module):
    """Macro-only low-frequency opponent-chroma & glass envelope loss (scales >= 32 px).

    Zero gradient at nuclear scales (< 20 px) because each scale applies a separable
    Gaussian low-pass filter with ``sigma_k = s_k / 2`` followed by stride-``s_k`` AvgPool.
    """

    def __init__(self, scales: Sequence[int] = (32, 64)) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        if not self.scales or any(s < 16 for s in self.scales):
            raise ValueError(f"MacroLowFreqChromaLoss scales must be >= 16 px, got {self.scales}")
        for s in self.scales:
            k1d = _gaussian_1d_kernel(sigma=float(s) * 0.5, device=torch.device("cpu"), dtype=torch.float32)
            self.register_buffer(f"k1d_{s}", k1d)

    def _lowpass_pool(self, z: torch.Tensor, scale: int) -> torch.Tensor:
        k1d: torch.Tensor = getattr(self, f"k1d_{scale}").to(device=z.device, dtype=z.dtype)
        pad = k1d.numel() // 2
        h, w = z.shape[-2], z.shape[-1]
        c = z.shape[1]

        # Reflect padding on standard crops (256/384); safe replicate fallback on tiny CPU test crops
        pad_mode_w = "reflect" if pad < w else "replicate"
        pad_mode_h = "reflect" if pad < h else "replicate"

        kw = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
        kh = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)

        out = F.pad(z, (pad, pad, 0, 0), mode=pad_mode_w)
        out = F.conv2d(out, kw, groups=c)
        out = F.pad(out, (0, 0, pad, pad), mode=pad_mode_h)
        out = F.conv2d(out, kh, groups=c)

        eff_s = min(scale, h, w)
        return F.avg_pool2d(out, kernel_size=eff_s, stride=eff_s)

    def forward(
        self,
        fake_b_m11: torch.Tensor,
        real_b_m11: torch.Tensor,
        pair_weights: Optional[torch.Tensor] = None,
        tissue_ref_m11: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = fake_b_m11.shape[0]
        device = fake_b_m11.device
        q = (
            torch.ones((b,), device=device, dtype=torch.float32)
            if pair_weights is None
            else pair_weights.detach().float().to(device)
        )
        z_fake = rgb_m11_to_opponent_chroma(fake_b_m11)
        z_real = rgb_m11_to_opponent_chroma(real_b_m11.detach())

        # Detached foreground tissue mask so pure bright/empty glass receives zero LF gradient
        # and stays governed by unpaired D + nce_idt (prevents bright-glass neon blowups).
        ref_m11 = real_b_m11 if tissue_ref_m11 is None else tissue_ref_m11
        with torch.no_grad():
            ref_01 = ((ref_m11.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
            _, m_tissue = compute_adaptive_tissue_glass_masks(ref_01)
            m_tissue = m_tissue.detach().float()  # (B, 1, H, W) in [0, 1]

        h, w = fake_b_m11.shape[-2], fake_b_m11.shape[-1]
        per_scale: List[torch.Tensor] = []
        for s in self.scales:
            pf = self._lowpass_pool(z_fake, s)
            pr = self._lowpass_pool(z_real, s)
            err = (pf - pr).abs().mean(dim=1, keepdim=True)  # (B, 1, Hs, Ws)
            eff_s = min(s, h, w)
            w_scale = F.avg_pool2d(m_tissue, kernel_size=eff_s, stride=eff_s)  # (B, 1, Hs, Ws)
            w_sum = w_scale.sum(dim=(1, 2, 3))  # (B,)
            masked = (err * w_scale).sum(dim=(1, 2, 3)) / w_sum.clamp(min=1e-6)
            fallback = err.mean(dim=(1, 2, 3))
            per_scale.append(torch.where(w_sum > 1e-6, masked, fallback))

        mean_over_scales = torch.stack(per_scale, dim=0).mean(dim=0)  # (B,)
        return (q * mean_over_scales).mean()


class Phase2Loss:
    """Unified Phase 2 hook for HE-CUT Trainer (ASP-LF-CUT: ``--phase2 asp_lf``).

    Owns ``F_asp`` (dedicated target-domain MLP) and its Adam optimizer ``opt``, while
    holding a non-module reference to ``gen`` so ``parameters()`` and ``state_dict()``
    never duplicate generator weights.
    """

    def __init__(
        self,
        gen: nn.Module,
        cfg: Optional[Union[Phase2Config, argparse.Namespace, Mapping[str, Any]]] = None,
    ) -> None:
        self.cfg = Phase2Config.from_any(cfg)
        self._gen = gen
        p = next(gen.parameters(), None)
        self.device = p.device if p is not None else torch.device("cpu")

        self.asp_layers, self.asp_channels = resolve_stride4_asp_layers(gen, explicit_layers=self.cfg.asp_layers)
        self.f_asp = ASPPatchMLP(self.asp_channels, nc=self.cfg.mlp_dim).to(self.device)
        self.asp_loss = NeighborhoodASPLoss(
            num_patches=self.cfg.num_patches,
            radius=int(self.cfg.asp_radius),
            tau_asp=self.cfg.tau_asp,
            tau_w=self.cfg.tau_w,
            total_iters=self.cfg.total_iters,
            u0=self.cfg.u0,
            u1=self.cfg.u1,
            mu=self.cfg.mu,
            sigma=self.cfg.sigma,
        ).to(self.device)
        self.lf_loss = MacroLowFreqChromaLoss(scales=self.cfg.lf_scales).to(self.device)
        self.opt = torch.optim.Adam(self.f_asp.parameters(), lr=self.cfg.lr, betas=(0.5, 0.999))

    def parameters(self):
        return self.f_asp.parameters()

    def to(self, device: Union[str, torch.device]) -> "Phase2Loss":
        self.device = torch.device(device)
        self.f_asp.to(self.device)
        self.asp_loss.to(self.device)
        self.lf_loss.to(self.device)
        return self

    def train(self, mode: bool = True) -> "Phase2Loss":
        self.f_asp.train(mode)
        return self

    def eval(self) -> "Phase2Loss":
        return self.train(False)

    def set_lr(self, lr: float) -> None:
        for group in self.opt.param_groups:
            group["lr"] = float(lr)

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)

    def step(self, scaler: Optional[Any] = None) -> None:
        if scaler is not None:
            scaler.step(self.opt)
        else:
            self.opt.step()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "f_asp": self.f_asp.state_dict(),
            "opt": self.opt.state_dict(),
            "asp_layers": list(self.asp_layers),
            "cfg": asdict(self.cfg),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.f_asp.load_state_dict(state["f_asp"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])

    def compute(
        self,
        real_a_pair: Optional[torch.Tensor],
        fake_b_pair: Optional[torch.Tensor],
        real_b_pair: torch.Tensor,
        it: int,
        pair_iou: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute ``lambda_asp * L_N-ASP + lambda_lf * L_LF`` with BN running stats frozen.

        If ``fake_b_pair`` is ``None``, runs ``gen(real_a_pair)`` under frozen BN stats.
        """
        if fake_b_pair is None:
            if real_a_pair is None:
                raise ValueError("Either real_a_pair or fake_b_pair must be provided")
            with _freeze_bn_stats(self._gen):
                fake_b_pair = self._gen(real_a_pair)

        b = fake_b_pair.shape[0]
        device = fake_b_pair.device
        q = pair_confidence_weights(pair_iou, b, device, tau_iou=float(self.cfg.iou_tau))

        with _freeze_bn_stats(self._gen):
            feats_fake = self._gen.encode(fake_b_pair, self.asp_layers)
            with torch.no_grad():
                feats_real = self._gen.encode(real_b_pair, self.asp_layers)

        loss_asp, asp_stats = self.asp_loss(feats_fake, feats_real, self.f_asp, it=int(it), pair_weights=q)
        loss_lf = self.lf_loss(
            fake_b_pair,
            real_b_pair,
            pair_weights=q,
            tissue_ref_m11=real_a_pair if real_a_pair is not None else real_b_pair,
        )
        total = float(self.cfg.lambda_asp) * loss_asp + float(self.cfg.lambda_lf) * loss_lf

        logs: Dict[str, float] = {
            "p2_total": float(total.detach().item()),
            "p2_asp": float(loss_asp.detach().item()),
            "p2_lf": float(loss_lf.detach().item()),
            "p2_g_sched": float(asp_stats["g_sched"]),
            "p2_w_mean": float(asp_stats["w_mean"]),
            "p2_cos_mean": float(asp_stats["cos_mean"]),
            "p2_q_mean": float(q.mean().item()),
        }
        return total, logs

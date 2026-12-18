"""Unpaired Neural Schrödinger Bridge (UNSB) for THÔ -> lab-realistic H&E.

Reference:
    Beomsu Kim, Gihyun Kwon, Kwanyoung Kim, and Jong Chul Ye,
    "Unpaired Image-to-Image Translation via Neural Schrödinger Bridge" (ICLR 2024,
    arXiv:2305.15086; official repository: ``cyclomon/UNSB``).

Faithfulness audit — what is KEPT from Kim et al. (ICLR 2024) / ``cyclomon/UNSB``:
- Multi-step Markov Schrödinger Bridge decomposition with ``num_timesteps = 5`` (NFE = 5)
  default and the official non-uniform time grid ``times`` concentrated near ``t = 1``
  (for NFE=5: ``[0.0, 0.5, 0.74, 0.86, 0.94, 1.0]``).
- Exact Brownian Bridge posterior transition between consecutive steps ``t_{i-1} -> t_i``
  controlled by diffusion variance ``tau = 0.01`` (default):
      alpha = delta / (1 - t_{i-1})
      sigma = sqrt(tau * delta * (1 - alpha))
      X_{t_i} = (1 - alpha) * X_{t_{i-1}} + alpha * X1_pred + sigma * eps.
- Time- and latent-noise-conditioned ResNet-9 generator: sinusoidal timestep embedding +
  ``PixelNorm``-normalized Gaussian latent ``z`` MLP injected into every residual block so
  ``q_phi(X_1 | X_{t_i})`` is a genuine stochastic conditional distribution.
- Schrödinger Bridge / conditional-entropy objective combining quadratic transport cost
  ``||X1_pred - X_{t_i}||^2 / (2 * (1 - t_i))`` with an energy critic ``TimeCondEnergyNet``
  (``netE``) trained on joint ``(X_{t_i}, X1_pred)`` vs marginal ``(X_{t_i}, X1_perm)``
  pairs (JSD/logistic density-ratio estimator for ``I(X_{t_i}; X_1) = H(X_1) - H(X_1|X_{t_i})``),
  with paper default ``lambda_sb = 1.0`` and ``tau = 0.01``.
- Multi-layer PatchNCE structural regularization (``lambda_nce = 0.5`` + identity
  ``lambda_idt = 0.5``) + adversarial target-domain matching.

What is CHANGED / adapted for the CTU_P THÔ -> H&E tournament (see ``PLAN.md`` & ``RECIPE_NOTES.md``):
- Generator backbone reuses HE-CUT's ResNet-9 design invariants for an apples-to-apples
  comparison and seam-free WSI inference: free RGB ``Tanh`` output (no Beer-Lambert /
  white-glass priors), ``BlurPool([1, 2, 1])`` anti-aliased stride-2 downsampling
  (``antialias=True``), checkerboard-free bilinear+conv ``UpBlock`` decoder (zero
  ``ConvTranspose2d``), and ``BatchNorm2d`` (zero ``InstanceNorm2d``).
- PatchNCE taps drop raw-RGB tap 0 (tapping 5 post-ReLU / ResBlock layers) so 1-4 px
  air-dried THÔ Mie scatter streaks are not copied into H&E tinting.
- Adversarial branch uses HE-CUT's 2-scale spectral-norm PatchGAN + ``LeCamEMA``
  (``lambda_lecam = 0.1``), and ``TimeCondEnergyNet`` uses spectral normalization without
  BatchNorm for Lipschitz stability on small 4X cohorts.
- ``compute_sb_loss`` uses the ``tau``-scaled equivalent form
  ``OT / (2 * (1 - t_i)) + tau * E(X_{t_i}, X1_pred, t_i)`` (identical minimizer to
  ``OT / (2 * tau * (1 - t_i)) + E``) so gradient norms stay O(1) across ``tau``.
- Inference supports both paper-faithful stochastic sampling (optional ``seed`` for
  reproducible KID / multi-seed hallucination variance) and deterministic mean-field
  rollout (``deterministic=True``, ``z=0, eps=0``) for zero-ghosting tiled WSI inference
  with ``infer.infer_tiled``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import BlurPool, UpBlock, init_weights


def make_sb_times(num_timesteps: int = 5) -> Tuple[float, ...]:
    """Build the ``cyclomon/UNSB`` non-uniform time grid on ``[0, 1]`` of length ``N + 1``.

    For ``num_timesteps = 5`` (paper default): ``(0.0, 0.5, 0.74, 0.86, 0.94, 1.0)``.
    For ``num_timesteps = 1``: ``(0.0, 1.0)``.
    """
    n = int(num_timesteps)
    if n < 1:
        raise ValueError(f"num_timesteps must be >= 1, got {num_timesteps}")
    if n == 1:
        return (0.0, 1.0)
    incs = np.array([0.0] + [1.0 / (i + 1) for i in range(n - 1)], dtype=np.float64)
    t = np.cumsum(incs)
    t = t / t[-1]
    t = 0.5 * t[-1] + 0.5 * t
    times = np.concatenate([np.zeros(1, dtype=np.float64), t])
    times[-1] = 1.0
    return tuple(float(v) for v in times)


def sb_bridge_step(
    x_t: torch.Tensor,
    x1_pred: torch.Tensor,
    t_prev: float,
    t_curr: float,
    tau: float = 0.01,
    noise: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Exact Brownian Bridge posterior transition ``p(X_{t_curr} | X_{t_prev}, X_1 = x1_pred)``."""
    delta = float(t_curr - t_prev)
    denom = float(1.0 - t_prev)
    if delta < 0.0 or denom <= 0.0:
        raise ValueError(f"Invalid bridge interval: t_prev={t_prev}, t_curr={t_curr}")
    alpha = min(1.0, max(0.0, delta / denom))
    mean = (1.0 - alpha) * x_t + alpha * x1_pred
    var = max(0.0, float(tau) * delta * (1.0 - alpha))
    if deterministic or var <= 0.0:
        return mean
    if noise is None:
        if generator is not None:
            noise = torch.randn(x_t.shape, dtype=x_t.dtype, device=x_t.device, generator=generator)
        else:
            noise = torch.randn_like(x_t)
    return mean + math.sqrt(var) * noise


class PixelNorm(nn.Module):
    """Per-sample feature-vector normalization for latent noise ``z`` (``cyclomon/UNSB``)."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps).to(x.dtype)


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal time encoding + 2-layer SiLU MLP mapping ``t in [0, 1]`` -> ``emb_dim``."""

    def __init__(self, emb_dim: int, base_dim: int = 64) -> None:
        super().__init__()
        self.base_dim = int(base_dim)
        self.emb_dim = int(emb_dim)
        half = self.base_dim // 2
        if half < 1:
            raise ValueError(f"base_dim must be >= 2, got {base_dim}")
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1)
        )
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(half * 2, self.emb_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.emb_dim, self.emb_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) continuous time in [0, 1]
        t_scaled = t.float().view(-1, 1) * 1000.0
        args = t_scaled * self.freqs.to(device=t.device, dtype=torch.float32).unsqueeze(0)
        sin_cos = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(sin_cos.to(self.mlp[0].weight.dtype))


class LatentMappingMLP(nn.Module):
    """Gaussian latent ``z`` mapping network (``PixelNorm`` + 2-layer SiLU MLP)."""

    def __init__(self, z_dim: int, emb_dim: int) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.emb_dim = int(emb_dim)
        self.net = nn.Sequential(
            PixelNorm(),
            nn.Linear(self.z_dim, self.emb_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.emb_dim, self.emb_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CondResBlock(nn.Module):
    """BatchNorm ResBlock modulated by time + latent embedding via FiLM (scale & shift)."""

    def __init__(self, ch: int, emb_dim: int) -> None:
        super().__init__()
        self.pad1 = nn.ReflectionPad2d(1)
        self.conv1 = nn.Conv2d(ch, ch, 3, bias=False)
        self.norm1 = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)
        self.cond_proj = nn.Linear(emb_dim, ch * 2)
        self.pad2 = nn.ReflectionPad2d(1)
        self.conv2 = nn.Conv2d(ch, ch, 3, bias=False)
        self.norm2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(self.pad1(x)))
        scale, shift = self.cond_proj(F.silu(emb)).chunk(2, dim=1)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.act(h)
        h = self.norm2(self.conv2(self.pad2(h)))
        return x + h


def _init_conditioning_mlps(module: nn.Module) -> None:
    """Use Xavier init for time/latent MLPs so embeddings stay O(1) (NCSN/UNSB convention)."""
    for m in module.modules():
        if isinstance(m, (SinusoidalTimestepEmbedding, LatentMappingMLP)):
            for sub in m.modules():
                if isinstance(sub, nn.Linear):
                    w = getattr(sub, "weight_orig", sub.weight)
                    nn.init.xavier_uniform_(w)
                    if sub.bias is not None:
                        nn.init.zeros_(sub.bias)
        elif isinstance(m, CondResBlock):
            nn.init.xavier_uniform_(m.cond_proj.weight, gain=0.5)
            if m.cond_proj.bias is not None:
                nn.init.zeros_(m.cond_proj.bias)


class UNSBGenerator(nn.Module):
    """Time- & noise-conditioned ResNet-9 generator for Neural Schrödinger Bridge.

    Architecture invariants shared with HE-CUT ``ResnetGenerator``:
    - Free RGB ``Tanh`` output in ``[-1, 1]`` (no Beer-Lambert / white-glass priors).
    - ``BlurPool([1, 2, 1])`` anti-aliased stride-2 downsampling (when ``antialias=True``).
    - Checkerboard-free bilinear + reflection-pad 3x3 conv ``UpBlock`` decoder (zero
      ``ConvTranspose2d``).
    - ``BatchNorm2d`` everywhere (zero ``InstanceNorm2d``) for seam-free tiled WSI inference.
    - 5 post-ReLU / ResBlock ``nce_layers`` dropping raw-RGB tap 0.

    Calling conventions:
    - ``gen(x, time_idx, z)`` / ``gen.forward_step(x, time_idx, z)``: single NFE step
      predicting endpoint ``X1_pred = G(X_t, t, z)``.
    - ``gen(x)`` (``time_idx is None``) / ``gen.sample(x)``: full multi-step SB rollout
      using ``num_timesteps`` NFEs (default 5), drop-in compatible with ``infer.infer_tiled``.
    """

    def __init__(
        self,
        ngf: int = 64,
        n_blocks: int = 9,
        num_timesteps: int = 5,
        tau: float = 0.01,
        z_dim: Optional[int] = None,
        antialias: bool = True,
        default_deterministic: bool = False,
    ) -> None:
        super().__init__()
        self.ngf = int(ngf)
        self.n_blocks = int(n_blocks)
        self.num_timesteps = int(num_timesteps)
        self.tau = float(tau)
        self.antialias = bool(antialias)
        self.default_deterministic = bool(default_deterministic)
        self.times: Tuple[float, ...] = make_sb_times(self.num_timesteps)
        self.register_buffer("times_tensor", torch.tensor(self.times, dtype=torch.float32))

        emb_dim = max(32, self.ngf * 4)
        self.emb_dim = emb_dim
        self.z_dim = int(z_dim) if z_dim is not None else emb_dim
        self.time_embed = SinusoidalTimestepEmbedding(emb_dim=emb_dim, base_dim=max(32, min(64, self.ngf * 2)))
        self.z_embed = LatentMappingMLP(z_dim=self.z_dim, emb_dim=emb_dim)

        layers: List[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, self.ngf, 7, bias=False),
            nn.BatchNorm2d(self.ngf),
            nn.ReLU(True),
        ]
        tap_conv1 = len(layers)

        if self.antialias:
            layers += [
                BlurPool(self.ngf, stride=2),
                nn.Conv2d(self.ngf, self.ngf * 2, 3, stride=1, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 2),
                nn.ReLU(True),
            ]
        else:
            layers += [
                nn.Conv2d(self.ngf, self.ngf * 2, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 2),
                nn.ReLU(True),
            ]
        tap_down1 = len(layers)

        if self.antialias:
            layers += [
                BlurPool(self.ngf * 2, stride=2),
                nn.Conv2d(self.ngf * 2, self.ngf * 4, 3, stride=1, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 4),
                nn.ReLU(True),
            ]
        else:
            layers += [
                nn.Conv2d(self.ngf * 2, self.ngf * 4, 3, stride=2, padding=1, padding_mode="reflect", bias=False),
                nn.BatchNorm2d(self.ngf * 4),
                nn.ReLU(True),
            ]
        tap_down2 = len(layers)
        res_start = tap_down2

        layers += [CondResBlock(self.ngf * 4, emb_dim) for _ in range(self.n_blocks)]
        layers += [
            UpBlock(self.ngf * 4, self.ngf * 2),
            UpBlock(self.ngf * 2, self.ngf),
            nn.ReflectionPad2d(3),
            nn.Conv2d(self.ngf, 3, 7),
            nn.Tanh(),
        ]
        self.layers = nn.ModuleList(layers)

        raw_taps = [
            tap_conv1,
            tap_down1,
            tap_down2,
            res_start + min(4, self.n_blocks),
            res_start + min(8, self.n_blocks),
        ]
        seen = set()
        taps: List[int] = []
        for idx in raw_taps:
            if idx not in seen:
                seen.add(idx)
                taps.append(idx)
        self.nce_layers: Tuple[int, ...] = tuple(taps)
        init_weights(self)
        _init_conditioning_mlps(self)

    def _resolve_time_continuous(
        self,
        time_idx: Union[int, torch.Tensor],
        batch: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Convert integer step index ``0..N-1`` or continuous ``t in [0, 1]`` into ``(B,)`` float."""
        if isinstance(time_idx, int):
            if time_idx < 0 or time_idx >= self.num_timesteps:
                raise ValueError(f"time_idx {time_idx} out of range [0, {self.num_timesteps - 1}]")
            return torch.full((batch,), self.times[time_idx], device=device, dtype=torch.float32)
        t = time_idx.to(device=device)
        if t.ndim == 0:
            t = t.expand(batch)
        if not t.is_floating_point():
            idx = t.long().clamp(0, self.num_timesteps - 1)
            return self.times_tensor.to(device=device)[idx]
        return t.float().clamp(0.0, 1.0)

    def sample_z(
        self,
        batch: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Draw latent conditioning vector ``z ~ N(0, I)`` (or zeros if ``deterministic``)."""
        if deterministic:
            return torch.zeros(batch, self.z_dim, device=device, dtype=dtype)
        if generator is not None:
            return torch.randn((batch, self.z_dim), device=device, dtype=dtype, generator=generator)
        return torch.randn(batch, self.z_dim, device=device, dtype=dtype)

    def _cond_embedding(
        self,
        x: torch.Tensor,
        time_idx: Union[int, torch.Tensor],
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = int(x.shape[0])
        t_cont = self._resolve_time_continuous(time_idx, bsz, x.device)
        temb = self.time_embed(t_cont)
        if z is None:
            z = self.sample_z(bsz, x.device, dtype=temb.dtype, deterministic=not self.training)
        else:
            z = z.to(device=x.device, dtype=temb.dtype)
        return temb + self.z_embed(z)

    def forward_step(
        self,
        x: torch.Tensor,
        time_idx: Union[int, torch.Tensor],
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single NFE step: predict target endpoint ``X1_pred = G(X_t, t, z)``."""
        emb = self._cond_embedding(x, time_idx, z)
        h = x
        for layer in self.layers:
            if isinstance(layer, CondResBlock):
                h = layer(h, emb)
            else:
                h = layer(h)
        return h

    def forward_with_feats(
        self,
        x: torch.Tensor,
        time_idx: Union[int, torch.Tensor],
        z: Optional[torch.Tensor] = None,
        layers: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run one generator NFE step while capturing pre-layer PatchNCE features."""
        req = tuple(self.nce_layers if layers is None else layers)
        want = set(req)
        captured: Dict[int, torch.Tensor] = {}
        emb = self._cond_embedding(x, time_idx, z)
        h = x
        for i, layer in enumerate(self.layers):
            if i in want:
                captured[i] = h
            if isinstance(layer, CondResBlock):
                h = layer(h, emb)
            else:
                h = layer(h)
        return h, [captured[i] for i in req]

    def encode(
        self,
        x: torch.Tensor,
        time_idx: Union[int, torch.Tensor],
        z: Optional[torch.Tensor] = None,
        layers: Optional[Sequence[int]] = None,
    ) -> List[torch.Tensor]:
        """Extract intermediate pre-layer features up to ``max(layers)``."""
        req = tuple(self.nce_layers if layers is None else layers)
        if not req:
            return []
        want = set(req)
        last = max(req)
        if last >= len(self.layers) or min(req) < 0:
            raise ValueError(f"Invalid layer indices {req} for model of length {len(self.layers)}")
        emb = self._cond_embedding(x, time_idx, z)
        captured: Dict[int, torch.Tensor] = {}
        h = x
        for i, layer in enumerate(self.layers):
            if i in want:
                captured[i] = h
            if i == last:
                break
            if isinstance(layer, CondResBlock):
                h = layer(h, emb)
            else:
                h = layer(h)
        return [captured[i] for i in req]

    @torch.no_grad()
    def rollout_to_step(
        self,
        x0: torch.Tensor,
        target_step: int,
        tau: Optional[float] = None,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Simulate the Schrödinger Bridge under ``no_grad`` from ``t_0`` to ``t_{target_step}``.

        Freezes ``BatchNorm2d`` running stats during intermediate rollout steps so early
        timesteps are not over-counted in BN population statistics.
        """
        step = int(target_step)
        if step < 0 or step >= self.num_timesteps:
            raise ValueError(f"target_step {step} out of range [0, {self.num_timesteps - 1}]")
        if step == 0:
            return x0
        eff_tau = self.tau if tau is None else float(tau)
        saved_bn: List[Tuple[nn.BatchNorm2d, bool]] = []
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                saved_bn.append((m, m.track_running_stats))
                m.track_running_stats = False
        try:
            x_t = x0
            bsz = int(x0.shape[0])
            for s in range(step):
                z = self.sample_z(bsz, x0.device, dtype=x0.dtype, deterministic=deterministic, generator=generator)
                x1_pred = self.forward_step(x_t, s, z)
                x_t = sb_bridge_step(
                    x_t,
                    x1_pred,
                    t_prev=self.times[s],
                    t_curr=self.times[s + 1],
                    tau=eff_tau,
                    deterministic=deterministic,
                    generator=generator,
                )
            return x_t
        finally:
            for m, prev in saved_bn:
                m.track_running_stats = prev

    @torch.no_grad()
    def sample(
        self,
        x0: torch.Tensor,
        nfe: Optional[int] = None,
        tau: Optional[float] = None,
        deterministic: bool = False,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Run full multi-step Schrödinger Bridge sampling ``X_0 -> X_1`` (default ``NFE=5``)."""
        steps = self.num_timesteps if nfe is None else int(nfe)
        if steps < 1:
            raise ValueError(f"nfe must be >= 1, got {steps}")
        eff_tau = self.tau if tau is None else float(tau)
        times = self.times if steps == self.num_timesteps else make_sb_times(steps)
        if generator is None and seed is not None:
            generator = torch.Generator(device=x0.device)
            generator.manual_seed(int(seed))

        x_t = x0
        bsz = int(x0.shape[0])
        x1_pred = x0
        for s in range(steps):
            t_cont = torch.full((bsz,), times[s], device=x0.device, dtype=torch.float32)
            z = self.sample_z(bsz, x0.device, dtype=x0.dtype, deterministic=deterministic, generator=generator)
            x1_pred = self.forward_step(x_t, t_cont, z)
            if s < steps - 1:
                x_t = sb_bridge_step(
                    x_t,
                    x1_pred,
                    t_prev=times[s],
                    t_curr=times[s + 1],
                    tau=eff_tau,
                    deterministic=deterministic,
                    generator=generator,
                )
        return x1_pred

    def forward(
        self,
        x: torch.Tensor,
        time_idx: Optional[Union[int, torch.Tensor]] = None,
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Dispatch single-step (when ``time_idx`` given) or full multi-step SB rollout."""
        if time_idx is None:
            return self.sample(x, deterministic=self.default_deterministic)
        return self.forward_step(x, time_idx, z)


def unsb_feature_channels(gen: UNSBGenerator) -> List[int]:
    """Return channel widths at ``gen.nce_layers`` without mutating BN stats or device."""
    p = next(gen.parameters(), None)
    dev = p.device if p is not None else torch.device("cpu")
    dtype = p.dtype if p is not None else torch.float32
    with torch.no_grad():
        was = gen.training
        gen.eval()
        feats = gen.encode(torch.zeros(1, 3, 64, 64, device=dev, dtype=dtype), 0, layers=gen.nce_layers)
        gen.train(was)
    return [int(f.shape[1]) for f in feats]


class TimeCondEnergyNet(nn.Module):
    """Spectral-normed time-conditioned energy critic ``E_psi(X_t, X_1, t)`` for SB entropy.

    Estimates the log-density ratio ``log[p(X_t, X_1) / (p(X_t) p(X_1))]`` whose
    expectation under the joint equals ``I(X_t; X_1) = H(X_1) - H(X_1 | X_t)``.
    Uses spectral normalization and no BatchNorm to keep Lipschitz bounds stable without
    cross-batch coupling between joint and marginal pairs.
    """

    def __init__(
        self,
        ndf: int = 64,
        n_layers: int = 3,
        num_timesteps: int = 5,
    ) -> None:
        super().__init__()
        self.ndf = int(ndf)
        self.n_layers = int(n_layers)
        self.num_timesteps = int(num_timesteps)
        self.times: Tuple[float, ...] = make_sb_times(self.num_timesteps)
        self.register_buffer("times_tensor", torch.tensor(self.times, dtype=torch.float32))

        sn = nn.utils.spectral_norm
        emb_dim = max(32, self.ndf * 2)
        self.time_embed = SinusoidalTimestepEmbedding(emb_dim=emb_dim, base_dim=max(16, min(64, self.ndf)))

        self.stem = sn(nn.Conv2d(6, self.ndf, 4, stride=2, padding=1))
        self.blocks = nn.ModuleList()
        self.time_projs = nn.ModuleList()
        ch = self.ndf
        for n in range(1, self.n_layers + 1):
            nxt = min(self.ndf * (2 ** n), self.ndf * 8)
            stride = 2 if n < self.n_layers else 1
            self.blocks.append(sn(nn.Conv2d(ch, nxt, 4, stride=stride, padding=1)))
            self.time_projs.append(sn(nn.Linear(emb_dim, nxt)))
            ch = nxt
        self.head = sn(nn.Linear(ch, 1))
        init_weights(self)
        _init_conditioning_mlps(self)

    def _resolve_time(self, time_idx: Union[int, torch.Tensor], batch: int, device: torch.device) -> torch.Tensor:
        if isinstance(time_idx, int):
            idx = max(0, min(self.num_timesteps - 1, time_idx))
            return torch.full((batch,), self.times[idx], device=device, dtype=torch.float32)
        t = time_idx.to(device=device)
        if t.ndim == 0:
            t = t.expand(batch)
        if not t.is_floating_point():
            idx = t.long().clamp(0, self.num_timesteps - 1)
            return self.times_tensor.to(device=device)[idx]
        return t.float().clamp(0.0, 1.0)

    def forward(
        self,
        x_t: torch.Tensor,
        x1: torch.Tensor,
        time_idx: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        bsz = int(x_t.shape[0])
        t_cont = self._resolve_time(time_idx, bsz, x_t.device)
        temb = F.silu(self.time_embed(t_cont))
        h = F.leaky_relu(self.stem(torch.cat([x_t, x1], dim=1)), 0.2, inplace=True)
        for conv, proj in zip(self.blocks, self.time_projs):
            h = conv(h) + proj(temb)[:, :, None, None]
            h = F.leaky_relu(h, 0.2, inplace=True)
        pooled = h.mean(dim=(2, 3))
        return self.head(pooled).squeeze(-1)  # (B,)


def compute_energy_loss(
    energy_net: TimeCondEnergyNet,
    x_t: torch.Tensor,
    x1_pred: torch.Tensor,
    time_idx: Union[int, torch.Tensor],
    x1_neg: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Train ``TimeCondEnergyNet`` via JSD/logistic density-ratio objective.

    Positive pairs are coupled ``(X_t, X1_pred)``; negative pairs are independent marginals
    ``(X_t, roll(X1_pred, 1))`` for ``B >= 2`` (or spatially rotated fallback for ``B == 1``).
    """
    xt_d = x_t.detach()
    x1_d = x1_pred.detach()
    if x1_neg is None:
        if x1_d.shape[0] >= 2:
            x1_neg = torch.roll(x1_d, shifts=1, dims=0)
        else:
            x1_neg = torch.flip(x1_d, dims=(2, 3))
    else:
        x1_neg = x1_neg.detach()

    e_joint = energy_net(xt_d, x1_d, time_idx).float()
    e_marg = energy_net(xt_d, x1_neg, time_idx).float()
    loss_e = F.softplus(-e_joint).mean() + F.softplus(e_marg).mean()
    logs = {
        "e_joint": float(e_joint.detach().mean().item()),
        "e_marg": float(e_marg.detach().mean().item()),
    }
    return loss_e, logs


def compute_sb_loss(
    x_t: torch.Tensor,
    x1_pred: torch.Tensor,
    t_val: float,
    tau: float = 0.01,
    energy_net: Optional[TimeCondEnergyNet] = None,
    time_idx: Optional[Union[int, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute UNSB Schrödinger Bridge loss ``(loss_sb, loss_ot, loss_ent)``.

    Uses the ``tau``-scaled equivalent form of Kim et al. (ICLR 2024) Theorem 1:
        loss_ot  = ||X1_pred - X_t||_2^2 / (2 * (1 - t))   (mean over B, C, H, W)
        loss_ent = tau * E[E_psi(X_t, X1_pred, t)]         (when energy_net is provided)
        loss_sb  = loss_ot + loss_ent.
    """
    denom = max(1.0 - float(t_val), 1e-3)
    loss_ot = (x1_pred.float() - x_t.detach().float()).pow(2).mean() / (2.0 * denom)
    if energy_net is not None and float(tau) > 0.0:
        t_arg: Union[int, torch.Tensor] = (
            time_idx
            if time_idx is not None
            else torch.full((x_t.shape[0],), float(t_val), device=x_t.device, dtype=torch.float32)
        )
        e_val = energy_net(x_t.detach(), x1_pred, t_arg).float().mean()
        loss_ent = float(tau) * e_val
    else:
        loss_ent = torch.zeros((), device=x_t.device, dtype=torch.float32)
    return loss_ot + loss_ent, loss_ot, loss_ent


def load_unsb_generator(
    ckpt_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    deterministic: bool = False,
) -> UNSBGenerator:
    """Load a saved UNSB EMA (or raw) generator checkpoint in ``eval()`` mode.

    Compatible with ``g_ema_best.pth``, ``g_ema_*.pth``, ``last.pth``, or raw state_dict.
    Pass ``deterministic=True`` when running ``infer.infer_tiled`` for zero tile-seam
    phase ghosting across overlapping tiles.
    """
    if device is None or str(device).lower() == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    if isinstance(payload, dict) and ("G_ema" in payload or "G" in payload):
        sd = payload.get("G_ema") or payload["G"]
        args = payload.get("args") or {}
    elif isinstance(payload, dict):
        sd = payload
        args = {}
    else:
        raise ValueError(f"Unrecognized UNSB checkpoint format at {ckpt_path}")

    ngf = int(args.get("ngf", sd["layers.1.weight"].shape[0]))
    inferred_blocks = sum(1 for k in sd if k.endswith(".cond_proj.weight"))
    n_blocks = int(args.get("n_blocks", inferred_blocks if inferred_blocks > 0 else 9))
    inferred_aa = any(k.endswith(".filt") for k in sd)
    antialias = bool(args["antialias"]) if "antialias" in args else inferred_aa
    inferred_steps = int(sd["times_tensor"].shape[0] - 1) if "times_tensor" in sd else 5
    num_timesteps = int(args.get("num_timesteps", inferred_steps))
    tau = float(args.get("tau", 0.01))
    z_dim_default = int(sd["z_embed.net.1.weight"].shape[1]) if "z_embed.net.1.weight" in sd else None
    z_dim = int(args["z_dim"]) if "z_dim" in args and args["z_dim"] is not None else z_dim_default

    gen = UNSBGenerator(
        ngf=ngf,
        n_blocks=n_blocks,
        num_timesteps=num_timesteps,
        tau=tau,
        z_dim=z_dim,
        antialias=antialias,
        default_deterministic=deterministic,
    ).to(dev)
    gen.load_state_dict(sd, strict=True)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen

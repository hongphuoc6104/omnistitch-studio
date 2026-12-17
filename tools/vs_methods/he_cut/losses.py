"""Losses for HE-CUT (single/multi-scale LSGAN + LeCam-EMA reg + multi-layer PatchNCE)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

DiscOut = Union[torch.Tensor, Sequence[torch.Tensor]]


def _as_list(x: DiscOut) -> List[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    return list(x)


def lsgan_d_loss(d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
    reals, fakes = _as_list(d_real), _as_list(d_fake)
    if len(reals) != len(fakes) or not reals:
        raise ValueError(f"Mismatched D scale outputs: {len(reals)} vs {len(fakes)}")
    losses = [
        0.5 * (F.mse_loss(r.float(), torch.ones_like(r, dtype=torch.float32))
               + F.mse_loss(f.float(), torch.zeros_like(f, dtype=torch.float32)))
        for r, f in zip(reals, fakes)
    ]
    return torch.stack(losses).mean()


def lsgan_g_loss(d_fake: DiscOut) -> torch.Tensor:
    fakes = _as_list(d_fake)
    if not fakes:
        raise ValueError("Empty D outputs in lsgan_g_loss")
    losses = [F.mse_loss(f.float(), torch.ones_like(f, dtype=torch.float32)) for f in fakes]
    return torch.stack(losses).mean()


class LeCamEMA:
    """LeCam-GAN discriminator regularization (Tseng et al., CVPR 2021).

    Prevents discriminator overfitting on limited-cohort datasets (e.g. 4X slides) by
    anchoring D(real) and D(fake) against exponential moving averages of opposite logits.
    """

    def __init__(self, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.ema_real: List[float] = []
        self.ema_fake: List[float] = []

    def __call__(self, d_real: DiscOut, d_fake: DiscOut) -> torch.Tensor:
        reals, fakes = _as_list(d_real), _as_list(d_fake)
        if len(reals) != len(fakes) or not reals:
            raise ValueError(f"Mismatched D scale outputs in LeCamEMA: {len(reals)} vs {len(fakes)}")
        if len(self.ema_real) != len(reals):
            self.ema_real = [float(r.detach().float().mean().item()) for r in reals]
            self.ema_fake = [float(f.detach().float().mean().item()) for f in fakes]

        penalties: List[torch.Tensor] = []
        for s, (r, f) in enumerate(zip(reals, fakes)):
            rf = r.float()
            ff = f.float()
            pen = F.relu(rf - self.ema_fake[s]).pow(2).mean() + F.relu(self.ema_real[s] - ff).pow(2).mean()
            penalties.append(pen)
            # Update EMAs after penalty evaluation using detached batch means
            mr = float(rf.detach().mean().item())
            mf = float(ff.detach().mean().item())
            self.ema_real[s] = self.decay * self.ema_real[s] + (1.0 - self.decay) * mr
            self.ema_fake[s] = self.decay * self.ema_fake[s] + (1.0 - self.decay) * mf

        return torch.stack(penalties).mean()

    def state_dict(self) -> Dict[str, object]:
        return {"decay": self.decay, "ema_real": list(self.ema_real), "ema_fake": list(self.ema_fake)}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.ema_real = [float(v) for v in state.get("ema_real", [])]
        self.ema_fake = [float(v) for v in state.get("ema_fake", [])]


class PatchNCELoss(nn.Module):
    """InfoNCE between query patches (output) and key patches (input) at the same location.

    Negatives are other locations of the same image (CUT, ``nce_includes_all_negatives_from_minibatch=False``).
    """

    def __init__(self, tau: float = 0.07) -> None:
        super().__init__()
        if tau <= 0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.tau = float(tau)

    def forward(self, q: torch.Tensor, k: torch.Tensor, batch: int) -> torch.Tensor:
        k = k.detach()
        n, dim = q.shape
        if batch <= 0 or n % batch != 0:
            raise ValueError(f"Query count {n} must be divisible by batch {batch}")
        p = n // batch
        q = q.float().view(batch, p, dim)
        k = k.float().view(batch, p, dim)
        logits = torch.bmm(q, k.transpose(1, 2)) / self.tau  # (B, P, P); diagonal = positives
        target = torch.arange(p, device=q.device).unsqueeze(0).expand(batch, p)
        return F.cross_entropy(logits.reshape(batch * p, p), target.reshape(-1))


def multilayer_nce(
    nce: PatchNCELoss,
    feat_q: Sequence[torch.Tensor],
    feat_k: Sequence[torch.Tensor],
    batch: int,
) -> torch.Tensor:
    if len(feat_q) != len(feat_k) or not feat_q:
        raise ValueError(f"Mismatched or empty NCE feature lists: {len(feat_q)} vs {len(feat_k)}")
    losses: List[torch.Tensor] = [nce(q, k, batch) for q, k in zip(feat_q, feat_k)]
    return torch.stack(losses).mean()

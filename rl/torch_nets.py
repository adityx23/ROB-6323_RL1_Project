"""Small PyTorch networks for the ACT / DP RL methods (residual_rl.py, critic_rl.py)."""

from __future__ import annotations

import torch
from torch import nn


def mlp(i, o, hidden=(512, 512, 512), zero_last=False):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
        d = h
    last = nn.Linear(d, o)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class QEnsemble(nn.Module):
    """E independent Q(x) heads; forward returns (E, B)."""

    def __init__(self, i, ens=2, hidden=(512, 512, 512)):
        super().__init__()
        self.qs = nn.ModuleList([mlp(i, 1, hidden) for _ in range(ens)])

    def forward(self, x):
        return torch.stack([q(x)[..., 0] for q in self.qs])


class Normalizer(nn.Module):
    """Fixed per-dim standardization of observation features, fit once on the first batch."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))

    def fit(self, x):
        if not bool(self.fitted):
            self.mu.copy_(x.mean(0))
            self.sd.copy_(x.std(0).clamp_min(1e-3))
            self.fitted.fill_(True)

    def forward(self, x):
        return ((x - self.mu) / self.sd).clamp(-10, 10)


@torch.no_grad()
def polyak(target, source, tau):
    for pt, p in zip(target.parameters(), source.parameters()):
        pt.lerp_(p, tau)

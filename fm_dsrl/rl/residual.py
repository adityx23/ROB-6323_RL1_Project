"""Bounded corrections in robot units, trained on complete simulated episodes."""

import numpy as np
import torch
from torch import nn

# Preserve the five training colors first, then the four novel evaluation colors.
PALETTE = ("red", "blue", "green", "yellow", "purple", "orange", "cyan", "pink", "brown")
ROWS = 5
OBS_DIM = 19 + 2 * 7 + 2 * len(PALETTE) + ROWS * 7
GAMMA = 0.99


def features(observation, poses, pair, chunk):
    """Two role-ordered xyz/wxyz poses and goals. Only the VLA sees the original prompt."""
    goals = np.eye(len(PALETTE), dtype=np.float32)[[PALETTE.index(c) for c in pair]]
    vector = np.concatenate((observation["observation/state"], poses.ravel(), goals.ravel(), chunk[:ROWS].ravel()))
    if vector.shape != (OBS_DIM,) or not np.isfinite(vector).all():
        raise ValueError("Invalid residual observation")
    return vector.astype(np.float32)


def correct(chunk, raw, joint_delta):
    # One shared correction for all five executed rows. OCBench enforces actuator
    # limits at each tick. Keeping clipping there preserves exact zero equivalence.
    adjusted = chunk.copy()
    adjusted[:ROWS] += np.tanh(raw) * (0.25 * joint_delta)
    return adjusted


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.actor = nn.Linear(128, 7)
        self.critic = nn.Linear(128, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        self.log_std = nn.Parameter(torch.full((7,), -0.7))

    def forward(self, inputs):
        hidden = self.body(inputs)
        # Store the pre-tanh sample. The same fixed transformation cancels in
        # the PPO probability ratio for the old and new policies.
        dist = torch.distributions.Independent(
            torch.distributions.Normal(self.actor(hidden), self.log_std.clamp(-4, 1).exp()), 1
        )
        return dist, self.critic(hidden).squeeze(-1)


def update(model, optimizer, episodes):
    """One on-policy PPO update. The task has a finite 2500-tick horizon."""
    rows, advantages = [], []
    for episode in episodes:
        advantage = next_value = 0.0
        reversed_advantages = []
        for _, _, _, value, reward in reversed(episode):
            delta = reward + GAMMA * next_value - value
            advantage = delta + GAMMA * 0.95 * advantage
            reversed_advantages.append(advantage)
            next_value = value
        rows.extend(episode)
        advantages.extend(reversed(reversed_advantages))
    inputs, samples, log_probs, values, _ = zip(*rows)
    inputs = torch.from_numpy(np.stack(inputs))
    samples = torch.stack(samples)
    old_logp = torch.tensor(log_probs)
    adv = torch.tensor(advantages, dtype=torch.float32)
    returns = adv + torch.tensor(values)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(4):
        for idx in torch.randperm(len(rows)).split(128):
            dist, value = model(inputs[idx])
            ratio = (dist.log_prob(samples[idx]) - old_logp[idx]).exp()
            surrogate = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
            loss = -surrogate.mean() + 0.5 * (value - returns[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
    return len(rows)

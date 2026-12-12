"""Frozen ACT-120k wrapper and bounded PPO residual policy.

Copied from branch ma9911 (rl/act_residual_ppo.py, Mudit, commit 21067ed); only the PROJ default path changed.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

PROJ = pathlib.Path(os.environ.get("PROJ", pathlib.Path(__file__).resolve().parents[2]))
OVERNIGHT = PROJ / "overnight"
if str(OVERNIGHT) not in sys.path:
    sys.path.insert(0, str(OVERNIGHT))


class FrozenACT120k:
    """Run frozen ACT in batches and expose its encoder representation plus absolute action chunks."""

    def __init__(self, run_dir: str | pathlib.Path, device: str = "cuda"):
        from lerobot.common.policies.act.modeling_act import ACTPolicy

        self.run_dir = pathlib.Path(run_dir)
        self.meta = json.loads((self.run_dir / "meta.json").read_text())
        progress = json.loads((self.run_dir / "progress.json").read_text())
        if int(progress.get("step", -1)) != 120000:
            raise ValueError(f"Expected ACT-120k checkpoint, got step={progress.get('step')}")
        if self.meta.get("bench") != "diverse" or not self.meta.get("arm_delta"):
            raise ValueError("Expected the diverse ACT checkpoint trained on arm-delta targets")
        self.device = torch.device(device)
        self.policy = ACTPolicy.from_pretrained(self.run_dir / "policy").to(self.device).eval()
        self.tasks = {str(prompt).strip(): i for i, prompt in enumerate(self.meta["tasks"])}
        missing = set(self.meta["images"]) - set(self.policy.config.input_features)
        if missing:
            raise ValueError(f"ACT checkpoint is missing configured image inputs: {sorted(missing)}")
        self._features: torch.Tensor | None = None
        self._hook = self.policy.model.encoder.register_forward_hook(self._save_encoder_features)
        self.action_horizon = int(self.policy.config.chunk_size)
        self.feature_dim = int(self.policy.config.dim_model)

    def _save_encoder_features(self, _module, _inputs, output):
        # ACT encoder output is (sequence, batch, dim); mean pool its state,
        # task, and two-camera tokens as the residual policy representation.
        self._features = output.mean(dim=0).detach()

    @torch.inference_mode()
    def predict(self, observations: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        if not observations:
            raise ValueError("ACT inference requires at least one observation")
        p = self.policy
        batch: dict[str, torch.Tensor] = {}
        for key in self.meta["images"]:
            short = key.rsplit(".", 1)[-1]
            values = np.stack([np.asarray(o[f"observation/{short}"]) for o in observations])
            batch[key] = torch.from_numpy(np.ascontiguousarray(values)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        states = np.stack([np.asarray(o["observation/state"], dtype=np.float32) for o in observations])
        batch["observation.state"] = torch.as_tensor(states, device=self.device)
        if self.tasks:
            task_ids = []
            for obs in observations:
                prompt = str(obs["prompt"]).strip()
                if prompt not in self.tasks:
                    raise KeyError(f"Prompt is absent from ACT training metadata: {prompt!r}")
                task_ids.append(self.tasks[prompt])
            batch["observation.environment_state"] = torch.nn.functional.one_hot(
                torch.as_tensor(task_ids, device=self.device), num_classes=len(self.tasks)
            ).float()

        batch = p.normalize_inputs(batch)
        batch["observation.images"] = [batch[key] for key in p.config.image_features]
        self._features = None
        action_norm, _ = p.model(batch)
        if self._features is None:
            raise RuntimeError("ACT encoder hook did not capture its representation")
        actions = p.unnormalize_outputs({"action": action_norm})["action"]
        # ACT was trained on arm deltas from each chunk's initial joint state.
        actions = actions.clone()
        raw_state = torch.as_tensor(states, device=self.device)
        actions[..., :6] += raw_state[:, None, :6]
        return self._features.float(), actions.float()

    @torch.inference_mode()
    def infer_one(self, observation: dict, residual_actor: "ResidualActorCritic | None" = None) -> dict:
        features, chunk = self.predict([observation])
        if residual_actor is not None:
            state = torch.as_tensor(np.asarray(observation["observation/state"], np.float32),
                                    device=residual_actor.device)[None]
            actor_obs = make_actor_observation(features, state, chunk[:, 0, :7])
            delta, _raw, _logp, _value = residual_actor.act(actor_obs, deterministic=True)
            chunk = apply_residual(chunk, delta.cpu().numpy(), rows=5)
        return {"actions": chunk[0].cpu().numpy()}


def make_actor_observation(features: torch.Tensor, proprio: torch.Tensor, first_action: torch.Tensor) -> torch.Tensor:
    return torch.cat((features.float(), proprio.float(), first_action.float()), dim=-1)


def apply_residual(chunk: torch.Tensor, residual: np.ndarray | torch.Tensor, rows: int = 5) -> torch.Tensor:
    corrected = chunk.clone()
    delta = torch.as_tensor(residual, dtype=corrected.dtype, device=corrected.device)
    corrected[:, :rows, :7] += delta[:, None, :]
    return corrected


@dataclass
class PPOConfig:
    obs_dim: int = 538  # ACT encoder 512 + proprio 19 + first ACT target 7
    action_dim: int = 7
    hidden_dim: int = 256
    residual_scale: tuple[float, ...] = (0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.005
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256


class ResidualActorCritic(nn.Module):
    def __init__(self, cfg: PPOConfig, device: str = "cuda"):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        def mlp(out_dim):
            return nn.Sequential(nn.LayerNorm(cfg.obs_dim), nn.Linear(cfg.obs_dim, cfg.hidden_dim), nn.Tanh(),
                                 nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.Tanh(),
                                 nn.Linear(cfg.hidden_dim, out_dim))
        self.actor = mlp(cfg.action_dim)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = mlp(1)
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), -0.5))
        self.register_buffer("scale", torch.tensor(cfg.residual_scale, dtype=torch.float32))
        self.to(self.device)

    def _distribution(self, obs: torch.Tensor):
        mean = self.actor(obs)
        log_std = self.log_std.clamp(-4.0, 0.5).expand_as(mean)
        return Normal(mean, log_std.exp())

    def _log_prob(self, dist: Normal, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squashed = torch.tanh(raw)
        logp = dist.log_prob(raw) - torch.log(1.0 - squashed.square() + 1e-6) - torch.log(self.scale)
        return logp.sum(dim=-1), squashed * self.scale

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        obs = obs.to(self.device, dtype=torch.float32)
        dist = self._distribution(obs)
        raw = dist.mean if deterministic else dist.rsample()
        logp, action = self._log_prob(dist, raw)
        value = self.critic(obs).squeeze(-1)
        return action, raw, logp, value

    def evaluate_actions(self, obs: torch.Tensor, raw: torch.Tensor):
        dist = self._distribution(obs)
        logp, _ = self._log_prob(dist, raw)
        value = self.critic(obs).squeeze(-1)
        # Base Gaussian entropy is a stable PPO entropy bonus; log-prob ratios
        # still include tanh and action-scale Jacobians.
        entropy = dist.entropy().sum(dim=-1)
        return logp, entropy, value


def ppo_update(model: ResidualActorCritic, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor],
               cfg: PPOConfig, rng: np.random.Generator) -> dict[str, float]:
    device = model.device
    obs = batch["obs"].to(device)
    raw = batch["raw"].to(device)
    old_logp = batch["logp"].to(device)
    returns = batch["returns"].to(device)
    advantages = batch["advantages"].to(device)
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    records = []
    n = obs.shape[0]
    for _ in range(cfg.epochs):
        permutation = rng.permutation(n)
        for start in range(0, n, cfg.minibatch_size):
            ix = torch.as_tensor(permutation[start:start + cfg.minibatch_size], device=device)
            logp, entropy, value = model.evaluate_actions(obs[ix], raw[ix])
            ratio = torch.exp(logp - old_logp[ix])
            unclipped = ratio * advantages[ix]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * advantages[ix]
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = 0.5 * torch.square(value - returns[ix]).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - (logp - old_logp[ix])).mean()
                clip_fraction = ((ratio - 1.0).abs() > cfg.clip_ratio).float().mean()
            records.append({"loss": float(loss.detach()), "policy_loss": float(policy_loss.detach()),
                            "value_loss": float(value_loss.detach()), "entropy": float(entropy_mean.detach()),
                            "approx_kl": float(approx_kl), "clip_fraction": float(clip_fraction),
                            "grad_norm": float(grad_norm)})
    return {key: float(np.mean([row[key] for row in records])) for key in records[0]}

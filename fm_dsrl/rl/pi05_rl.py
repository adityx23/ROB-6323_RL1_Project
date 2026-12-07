"""Batched, in-process π0.5 for RL (DSRL, iterative AWBC, PPO, GRPO) on the diverse colored cube-stacking expert.

One object wraps the trained checkpoint (diverse/pi05_diverse.py config) and exposes the pieces every method needs,
as pure jitted functions of the model state so the action expert can be trained:

  prepare(obs_list)                 per-world dicts (front, wrist, state, prompt) -> batched openpi Observation
  encode(state, obs)                frozen PaliGemma prefix pass -> Ctx(kv_cache, prefix_mask, feat)
                                    feat = mean-pooled prefix output (b, 2048): the observation features the
                                    DSRL / PPO critics and the AWBC value use (VLM frozen, so they never change)
  velocity(state, ctx, obs, x, t)   action-expert velocity v(x_t, t) in model space (b, H, 32)
  ode(state, ctx, obs, noise)       deterministic 10-step Euler decode (the evaluated policy; DSRL decodes its noise)
  sde(state, ctx, obs, key, sigma)  stochastic decode for policy gradients: every Euler step becomes a Gaussian
                                    x_{k+1} ~ N(x_k + dt v(x_k, t_k), sigma_k^2) on the 7 used action dims
                                    (ReinFlow / pi_RL "flow-noise" style), returns the chain and per-step log-probs
  step_logprob(state, ctx, obs, x_k, x_k1, k, sigma)   log-prob of one recorded transition (PPO/GRPO ratio)
  bc_loss(state, obs, actions, w)   per-sample flow-matching loss (AWBC; RTC train-time prefix as in training)
  to_robot(x0, obs)                 model-space chunk -> absolute joint targets (b, H, 7) via the output transforms

Conventions (openpi): t = 1 is noise, t = 0 is the action; x_t = t * noise + (1 - t) * a; v = noise - a; dt = -1/K.
Model space = quantile-normalized arm deltas (from the chunk-start joints) + absolute gripper, padded to 32 dims.
Trainable split (PG methods): the action expert (`llm ... _1`), action_in/out_proj, time_mlp_in/out; PaliGemma
(vision + 2B LM) stays frozen.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

PROJ = os.environ.get("PROJ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, "diverse"))

import pi05_diverse  # noqa: E402  (also puts lair-openpi on sys.path via the ladder/overnight configs)
import flax.nnx as nnx  # noqa: E402
import openpi.models.model as _model  # noqa: E402
import openpi.models.pi0 as _pi0  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
from openpi.policies import policy_config  # noqa: E402

D_USED = 7  # 6 arm joints + gripper; dims 7..31 are padding

TRAINABLE = nnx.Any(nnx_utils.PathRegex(".*llm.*_1.*"), nnx_utils.PathRegex(".*action_in_proj.*"),
                    nnx_utils.PathRegex(".*action_out_proj.*"), nnx_utils.PathRegex(".*time_mlp.*"))


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Ctx:
    kv_cache: Any
    prefix_mask: jax.Array  # (b, p)
    feat: jax.Array  # (b, 2048) mean-pooled prefix output, float32


class Pi05RL:
    def __init__(self, ckpt: str, num_steps: int = 10, *, inference_only=False):
        self.cfg = pi05_diverse.get(inference_only=inference_only)
        policy = policy_config.create_trained_policy(self.cfg, ckpt)
        self.policy = policy  # the stock openpi Policy (reference for tests)
        self._in_tf, self._out_tf = policy._input_transform, policy._output_transform
        model = policy._model
        self.H, self.AD, self.K = model.action_horizon, model.action_dim, num_steps
        self.graphdef, self.state = nnx.split(model)
        self.train_state, self.frozen_state = nnx.state(model, TRAINABLE), nnx.state(model, nnx.Not(TRAINABLE))
        self.dt = -1.0 / num_steps
        self._jit()

    # ------------------------------------------------------------------ batching / transforms (numpy, per world)
    def prepare(self, obs_list: list[dict]) -> _model.Observation:
        items = [self._in_tf(dict(o)) for o in obs_list]
        batch = jax.tree.map(lambda *x: jnp.asarray(np.stack(x)), *items)
        return _model.preprocess_observation(None, _model.Observation.from_dict(batch), train=False)

    def to_robot(self, x0, obs: _model.Observation) -> np.ndarray:
        """Model-space chunks -> absolute joint targets. `obs` is the prepared batch: the output transforms
        un-normalize its (normalized, padded) state, exactly as openpi's Policy.infer does."""
        x0 = np.asarray(x0, np.float32)
        st = np.asarray(obs.state, np.float32)
        out = [self._out_tf({"state": st[i], "actions": x0[i]})["actions"] for i in range(len(x0))]
        return np.stack(out)  # (b, H, 7) absolute joint targets + gripper

    def model_actions(self, robot_actions: np.ndarray, obs_list: list[dict]) -> np.ndarray:
        """Absolute (b, H, 7) robot chunks -> model space (b, H, 32): the input transform applied to actions."""
        out = []
        for a, o in zip(robot_actions, obs_list):
            d = self._in_tf(dict(o, actions=np.asarray(a, np.float32)))
            out.append(np.asarray(d["actions"]))
        return np.stack(out)

    # ------------------------------------------------------------------ pure model functions
    def _merge(self, state):
        return nnx.merge(self.graphdef, state)

    def _encode(self, state, obs):
        m = self._merge(state)
        tokens, mask, ar = m.embed_prefix(obs)
        attn = _pi0.make_attn_mask(mask, ar)
        pos = jnp.cumsum(mask, axis=1) - 1
        (out, _), kv = m.PaliGemma.llm([tokens, None], mask=attn, positions=pos)
        w = mask.astype(jnp.float32)[..., None]
        feat = (out.astype(jnp.float32) * w).sum(1) / jnp.maximum(w.sum(1), 1.0)
        return Ctx(jax.lax.stop_gradient(kv), mask, jax.lax.stop_gradient(feat))

    def _velocity(self, state, ctx: Ctx, obs, x_t, t):
        m = self._merge(state)
        b = x_t.shape[0]
        t = jnp.broadcast_to(jnp.asarray(t, jnp.float32), (b,))
        suf, suf_mask, suf_ar, adarms = m.embed_suffix(obs, x_t, t)
        suf_attn = _pi0.make_attn_mask(suf_mask, suf_ar)
        pre_attn = jnp.repeat(ctx.prefix_mask[:, None, :], suf.shape[1], axis=1)
        full = jnp.concatenate([pre_attn, suf_attn], axis=-1)
        pos = jnp.sum(ctx.prefix_mask, axis=-1)[:, None] + jnp.cumsum(suf_mask, axis=-1) - 1
        (_, out), _ = m.PaliGemma.llm([None, suf], mask=full, positions=pos, kv_cache=ctx.kv_cache,
                                      adarms_cond=[None, adarms])
        return m.action_out_proj(out[:, -self.H:])

    def _ode(self, state, ctx, obs, noise):
        def body(k, x):
            t = 1.0 + k * self.dt
            return x + self.dt * self._velocity(state, ctx, obs, x, t)
        return jax.lax.fori_loop(0, self.K, body, noise)

    def _mean_next(self, state, ctx, obs, x, k, c=0.0):
        """Mean of denoising step k (scalar or one index per sample). c = sigma_t^2 of the Flow-GRPO SDE (0 = the
        plain Euler step). Flow-GRPO's marginal-preserving reverse SDE for rectified flow (openpi convention, t=1
        noise, x_t = t*noise + (1-t)*a, v = noise - a, score = -(x + (1-t) v) / t):
            mean = x + dt * (v + c / (2t) * (x + (1 - t) v)),   std = sqrt(c * |dt|)."""
        t = 1.0 + jnp.asarray(k, jnp.float32) * self.dt
        v = self._velocity(state, ctx, obs, x, t)
        c = jnp.asarray(c, jnp.float32)
        tb = t.reshape(t.shape + (1, 1)) if t.ndim == 1 else t
        cb = c.reshape(c.shape + (1, 1)) if c.ndim == 1 else c
        drift = v + cb / (2 * jnp.maximum(tb, 1e-3)) * (x + (1 - tb) * v)
        return x + self.dt * drift

    def _sde(self, state, ctx, obs, key, sigma, c=None, x_init=None):
        """Stochastic decode. sigma: (K,) per-step std on the used dims (0 -> deterministic step); c: (K,) Flow-GRPO
        drift coefficients (None -> plain Euler means). x_init: optional initial noise (b, H, AD), e.g. shared
        within a GRPO group so outcome differences come only from the scored step noise."""
        b = obs.state.shape[0]
        x = jax.random.normal(key, (b, self.H, self.AD)) if x_init is None else x_init
        keys = jax.random.split(jax.random.fold_in(key, 1), self.K)
        c = jnp.zeros_like(sigma) if c is None else c

        def body(x, inp):
            k, kk, s, ck = inp
            mu = self._mean_next(state, ctx, obs, x, k, ck)
            eps = jax.random.normal(kk, mu.shape).at[..., D_USED:].set(0.0)
            x1 = mu + s * eps
            return x1, (x, x1, _gauss_logp(x1, mu, s))

        x0, (xs, x1s, lps) = jax.lax.scan(body, x, (jnp.arange(self.K), keys, sigma, c))
        return x0, xs, x1s, lps  # (b,H,AD), (K,b,H,AD) x2, (K,b)

    def _step_logprob(self, state, ctx, obs, x, x1, k, s, c=0.0):
        mu = self._mean_next(state, ctx, obs, x, k, c)
        return _gauss_logp(x1, mu, s)

    def _bc_loss(self, state, obs, actions, rng):
        m = self._merge(state)
        return m.compute_loss(rng, obs, actions, train=False).mean(-1)  # (b,)

    def _fm_loss_rows(self, state, obs, actions, rng):
        """Per-row flow-matching loss (b, H) on the 7 used dims, WITHOUT the train-time RTC prefix (delay 0, which
        the expert also saw in training). For rollout chunks, where only the first C rows were executed and judged,
        the caller masks the rows. `obs` must be prepared (Pi05RL.prepare)."""
        m = self._merge(state)
        noise_rng, time_rng = jax.random.split(rng)
        noise = jax.random.normal(noise_rng, actions.shape)
        t = jax.random.beta(time_rng, 1.5, 1, actions.shape[:1]) * 0.999 + 0.001
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
        u_t = noise - actions
        pre, pre_mask, pre_ar = m.embed_prefix(obs)
        suf, suf_mask, suf_ar, adarms = m.embed_suffix(obs, x_t, t)
        mask = jnp.concatenate([pre_mask, suf_mask], axis=1)
        ar = jnp.concatenate([pre_ar, suf_ar], axis=0)
        attn = _pi0.make_attn_mask(mask, ar)
        pos = jnp.cumsum(mask, axis=1) - 1
        (_, out), _ = m.PaliGemma.llm([pre, suf], mask=attn, positions=pos, adarms_cond=[None, adarms])
        v_t = m.action_out_proj(out[:, -self.H:])
        return jnp.mean(jnp.square(v_t - u_t)[..., :D_USED].astype(jnp.float32), axis=-1)

    def _jit(self):
        self.encode = jax.jit(self._encode)
        self.velocity = jax.jit(self._velocity)
        self.ode = jax.jit(self._ode)
        self.sde = jax.jit(self._sde)
        self.step_logprob = jax.jit(self._step_logprob)
        self.bc_loss = jax.jit(self._bc_loss)

    # ------------------------------------------------------------------ state helpers
    def full_state(self, train_state=None, frozen=None):
        """Recombine a (possibly updated) trainable state with the frozen rest (cast back to the stored dtypes).
        Inside jit, pass `frozen` (self.frozen_state) as a function ARGUMENT: closing over it would bake 3B
        parameters into the program as constants (slow compiles, double memory)."""
        if train_state is None:
            return self.state
        ts = jax.tree.map(lambda x, ref: x.astype(ref.dtype), train_state, self.train_state)
        return nnx.State.merge(self.frozen_state if frozen is None else frozen, ts)

    def train_params_f32(self):
        """Float32 master copy of the trainable params (the optimizer works on this)."""
        return jax.tree.map(lambda x: x.astype(jnp.float32), self.train_state)


def flow_grpo_schedule(K: int, a: float, t_max: float = 0.95):
    """Per-step (std, c) for the Flow-GRPO SDE with noise level a: sigma_t = a * sqrt(t / (1 - t)) (t clipped to
    t_max at the start, where it diverges), c = sigma_t^2, std = sigma_t * sqrt(1/K). The last step is deterministic."""
    t = 1.0 - np.arange(K) / K
    sig = a * np.sqrt(np.minimum(t, t_max) / (1 - np.minimum(t, t_max)))
    c = sig ** 2
    std = sig * np.sqrt(1.0 / K)
    c[-1] = std[-1] = 0.0
    return jnp.asarray(std, jnp.float32), jnp.asarray(c, jnp.float32)


def _gauss_logp(x1, mu, s):
    """log N(x1; mu, s^2) summed over (H, used dims); s == 0 -> 0 (deterministic step)."""
    s = jnp.asarray(s, jnp.float32)  # scalar or (b,)
    sb = s.reshape(s.shape + (1, 1)) if s.ndim == 1 else s
    safe = jnp.maximum(sb, 1e-6)
    d = (x1[..., :D_USED] - mu[..., :D_USED]).astype(jnp.float32)
    lp = -0.5 * jnp.square(d / safe) - jnp.log(safe) - 0.5 * jnp.log(2 * jnp.pi)
    return jnp.where(s > 0, lp.sum(axis=(-1, -2)), 0.0)

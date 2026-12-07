"""Batched episode collection on ColoredStackEnv with the in-process π0.5 (shared by GRPO, PPO, AWBC, DSRL).

`collect` runs one batch of N parallel episodes to the end and returns flat per-decision records (live worlds
only) plus per-episode outcomes. Modes:
  ode    deterministic decode from N(0, I) initial noise (the evaluated policy; AWBC collection)
  sde    stochastic flow-noise decode (PPO / GRPO): records the denoising chain x_0..x_K and per-step log-probs
  noise  decode an initial noise chosen by `noise_fn(feat, state) -> (N, H, 7)` (DSRL actor; base frozen)
"""

from __future__ import annotations

import dataclasses
import time

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass
class Batch:
    world: np.ndarray        # (M,) world index
    t: np.ndarray            # (M,) decision index within the episode
    front: np.ndarray        # (M, 128, 128, 3) uint8
    wrist: np.ndarray        # (M, 128, 128, 3) uint8
    state: np.ndarray        # (M, 19)
    prompt: list             # (M,) str
    feat: np.ndarray         # (M, 2048) frozen prefix features
    x0: np.ndarray           # (M, H, 32) model-space chunk that was decoded
    reward: np.ndarray       # (M,)
    done: np.ndarray         # (M,) episode ended after this decision
    chain: np.ndarray | None = None   # (M, K+1, H, 32) sde: x_k along the denoising chain (x_0 = noise)
    logp: np.ndarray | None = None    # (M, K) sde: per-step log-probs under the collecting policy
    noise: np.ndarray | None = None   # (M, H, 7) noise mode: the actor's noise (used dims)
    phi0: np.ndarray | None = None    # (M,) progress potential at the decision (color_env.progress)
    phi1: np.ndarray | None = None    # (M,) progress potential after it
    ep_success: np.ndarray | None = None  # (N,) per world
    ep_stacked: np.ndarray | None = None
    ep_length: np.ndarray | None = None
    ep_max_phi: np.ndarray | None = None
    seconds: float = 0.0

    def obs_list(self, idx):
        return [{"observation/front": self.front[i], "observation/wrist": self.wrist[i],
                 "observation/state": self.state[i], "prompt": self.prompt[i]} for i in idx]

    def __len__(self):
        return len(self.world)


def collect(env, pol, state, key, mode="ode", sigma=None, noise_fn=None, seeds=None, pairs=None, top_idx=None,
            noise_scale: float = 1.0,
            sde_c=None, x_groups=None):
    """sde_c: Flow-GRPO drift coefficients per step (None = Euler means). x_groups: (N,) group id per world; worlds
    of a group share the initial noise of every decision (GRPO common random numbers)."""
    t0 = time.time()
    o = env.reset(seeds=seeds, pairs=pairs, top_idx=top_idx)
    rec = {k: [] for k in ("world", "t", "front", "wrist", "state", "prompt", "feat", "x0", "reward", "done",
                           "chain", "logp", "noise", "phi0", "phi1")}
    step = 0
    while o is not None:
        live = np.where(env.live)[0]
        ob = pol.prepare(o)
        ctx = pol.encode(state, ob)
        key, k = jax.random.split(key)
        chain = logp = noise = None
        if mode == "ode":
            x0 = pol.ode(state, ctx, ob, noise_scale * jax.random.normal(k, (env.n, pol.H, pol.AD)))
        elif mode == "sde":
            x_init = None
            if x_groups is not None:
                g = jax.random.normal(jax.random.fold_in(k, 7), (int(np.max(x_groups)) + 1, pol.H, pol.AD))
                x_init = g[jnp.asarray(x_groups)]
            x0, xs, x1s, lps = pol.sde(state, ctx, ob, k, sigma, sde_c, x_init)
            chain = np.concatenate([np.asarray(xs), np.asarray(x1s[-1:])], axis=0).transpose(1, 0, 2, 3)
            logp = np.asarray(lps).T
        elif mode == "noise":
            feat = np.asarray(ctx.feat)
            states = np.stack([x["observation/state"] for x in o])
            noise = np.asarray(noise_fn(feat, states))  # (N, H, 7)
            # the actor sets the 7 used dims; the padding dims keep N(0, I) noise as in base training
            full = jax.random.normal(k, (env.n, pol.H, pol.AD)).at[..., :7].set(jnp.asarray(noise))
            x0 = pol.ode(state, ctx, ob, full)
        else:
            raise ValueError(mode)
        chunk = pol.to_robot(x0, ob)
        phi0 = env.phi.copy()
        o_next, r, d, info = env.step(chunk)
        x0 = np.asarray(x0)
        feat = np.asarray(ctx.feat)
        for i in live:
            rec["world"].append(i)
            rec["t"].append(step)
            rec["front"].append(o[i]["observation/front"])
            rec["wrist"].append(o[i]["observation/wrist"])
            rec["state"].append(o[i]["observation/state"])
            rec["prompt"].append(o[i]["prompt"])
            rec["feat"].append(feat[i])
            rec["x0"].append(x0[i])
            rec["reward"].append(r[i])
            rec["done"].append(d[i])
            rec["phi0"].append(phi0[i])
            rec["phi1"].append(info["phi"][i])
            if chain is not None:
                rec["chain"].append(chain[i])
                rec["logp"].append(logp[i])
            if noise is not None:
                rec["noise"].append(noise[i])
        o = o_next
        step += 1
    arr = {k: (np.stack(v) if v and k != "prompt" else (v if k == "prompt" else None)) for k, v in rec.items()}
    return Batch(**arr, ep_success=info["success"], ep_stacked=info["stacked"], ep_length=info["length"],
                 ep_max_phi=info["max_phi"], seconds=time.time() - t0)


def shaped_rewards(batch: Batch, gamma: float, coef: float) -> np.ndarray:
    """Potential-based shaping (Ng et al. 1999; leaves the optimal policy unchanged): r + coef (gamma phi' - phi),
    with phi' = 0 after a stack (terminal). Timeouts keep phi' (truncation)."""
    term = batch.done & batch.ep_stacked[batch.world]
    return (batch.reward + coef * (gamma * np.where(term, 0.0, batch.phi1) - batch.phi0)).astype(np.float32)


def subset(batch: Batch, worlds) -> Batch:
    """The decisions of the given worlds only (per-episode fields kept whole)."""
    m = np.isin(batch.world, np.asarray(worlds))
    idx = np.where(m)[0]
    kw = {}
    for f in dataclasses.fields(Batch):
        v = getattr(batch, f.name)
        if f.name == "prompt":
            v = [v[i] for i in idx]
        elif isinstance(v, np.ndarray) and f.name not in ("ep_success", "ep_stacked", "ep_length", "ep_max_phi"):
            v = v[idx]
        kw[f.name] = v
    return Batch(**kw)


def discounted_returns(batch: Batch, gamma: float) -> np.ndarray:
    """Monte Carlo return per decision. A batch holds one episode per world (collect() runs each to its end)."""
    G = np.zeros(len(batch), np.float32)
    for w in np.unique(batch.world):
        idx = np.where(batch.world == w)[0]
        idx = idx[np.argsort(batch.t[idx])]
        g = 0.0
        for j in idx[::-1]:
            g = batch.reward[j] + gamma * g
            G[j] = g
    return G


def gae(batch: Batch, values: np.ndarray, gamma: float, lam: float, trunc: np.ndarray | None = None):
    """GAE over each world's decisions. A terminal (stack) bootstraps 0. If `trunc` (from transitions()) marks a
    timeout, its last decision bootstraps V of that same decision (no observation after the timeout is kept)."""
    adv = np.zeros(len(batch), np.float32)
    for w in np.unique(batch.world):
        idx = np.where(batch.world == w)[0]
        idx = idx[np.argsort(batch.t[idx])]
        last = 0.0
        for n, j in enumerate(idx[::-1]):
            if n == 0:
                v_next = float(values[j]) if (trunc is not None and trunc[j]) else 0.0
            else:
                v_next = values[idx[::-1][n - 1]]
            delta = batch.reward[j] + gamma * v_next - values[j]
            last = delta + gamma * lam * last
            adv[j] = last
    return adv, adv + values


def eval_set(env, seed: int = 123):
    """Fixed evaluation episodes (training color pairs) for in-loop evals: same seeds/pairs/cube order every time."""
    r = np.random.default_rng(seed)
    pairs = [env.train_pairs[i] for i in r.integers(len(env.train_pairs), size=env.n)]
    return dict(seeds=np.arange(900000, 900000 + env.n), pairs=pairs, top_idx=r.integers(2, size=env.n))


def transitions(batch: Batch):
    """(index, next index, terminal) per decision: next = the same world's next decision. Terminal only when the
    episode ended in a stack (success or wrong order); a timeout is a truncation and bootstraps."""
    nxt = np.arange(len(batch))
    term = np.zeros(len(batch), bool)
    stacked = batch.ep_stacked
    for w in np.unique(batch.world):
        idx = np.where(batch.world == w)[0]
        idx = idx[np.argsort(batch.t[idx])]
        nxt[idx[:-1]] = idx[1:]
        nxt[idx[-1]] = idx[-1]
        term[idx[-1]] = bool(stacked[w])
    trunc = batch.done & ~term
    return nxt, term, trunc

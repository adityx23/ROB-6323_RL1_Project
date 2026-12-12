"""RL methods for the diverse colored cube-stacking pi0.5 (rl/pi05_rl.py + rl/color_env.py + rl/rollout.py).

Every method has the same interface, used by rl/color_rl.py:

    m = METHODS[name](pol, env, args)
    m.collect(key, seeds, pairs, top_idx) -> rollout.Batch      one batch of N full episodes with the current policy
    m.update(batch) -> dict                                     learn from it; returns logged scalars
    m.eval_kwargs() -> dict                                     collect() kwargs for the deterministic eval policy
    m.state_dict() / m.load_state_dict(d)                       resume
    m.export(path)                                              what rl/color_rl.py eval loads (--params / --agent)

  dsrl   frozen pi0.5; SAC over the initial flow noise (7 used dims x H rows). Actor/critic input: the frozen
         PaliGemma prefix features (2048) + proprio (19), i.e. what pi0.5 sees, no privileged state.
  awbc   iterative advantage-weighted BC: ODE rollouts, MC returns, value baseline V(feat, proprio),
         weights clip(exp(A / beta), w_max) on the flow-matching loss of the executed chunk rows. Trains the
         action expert (PaliGemma frozen, rl/pi05_rl.py TRAINABLE).
  ppo    flow-noise policy gradient (ReinFlow / pi_RL style): SDE rollouts (Flow-GRPO marginal-preserving schedule),
         each denoising step a Gaussian action; per-step clipped ratio, GAE with a value net. Action expert trained.
  grpo   same SDE and per-step clipped ratio, no value net: groups of G worlds share seed, colors, cube order and
         initial noise; advantage = episode outcome standardized within the group (Flow-GRPO / pi_RL GRPO).

Log-probs and BC losses use only the chunk rows that are executed (env.C, default 5): later rows never reach the
robot, so their noise only adds variance.
"""

from __future__ import annotations

import pickle

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

import rollout
from dsrl import DSRL, DSRLConfig, Replay
from pi05_rl import D_USED, flow_grpo_schedule

PROPRIO = 19


def obs_dim(pol) -> int:
    """Width of the frozen prefix features (PaliGemma width: 2048 for pi0.5) + proprio."""
    for path, x in jax.tree_util.tree_leaves_with_path(pol.state):
        if "input_embedding" in jax.tree_util.keystr(path):
            return int(x.shape[-1]) + PROPRIO
    raise ValueError("no PaliGemma input_embedding in the model state")


def obs_vec(batch, idx=None):
    idx = np.arange(len(batch)) if idx is None else idx
    return np.concatenate([batch.feat[idx], batch.state[idx]], axis=1).astype(np.float32)


def milestone_bonus(batch, thresholds=(0.4, 0.9)):
    """(M,) number of progress milestones first reached at each decision: phi >= 0.4 = the prompted cube fully
    lifted (5 cm), phi >= 0.9 = lifted and carried nearly over the bottom cube (color_env.progress). Each milestone
    pays once per episode."""
    out = np.zeros(len(batch), np.float32)
    for w in np.unique(batch.world):
        idx = np.where(batch.world == w)[0]
        idx = idx[np.argsort(batch.t[idx])]
        best = float(batch.phi0[idx[0]])
        for i in idx:
            out[i] = sum(best < th <= batch.phi1[i] for th in thresholds)
            best = max(best, float(batch.phi1[i]))
    return out


def rewards(batch, a):
    """Per-decision reward = sparse success (1 when the prompted cube ends on top), plus the optional terms
    (all off by default; flags of `color_rl.py train`):
      --shaping c         potential-based progress shaping c (gamma phi' - phi)  (does not change the optimal policy)
      --wrong-penalty p   -p when the episode ends in a wrong-order stack
      --time-penalty k    -k every decision (favors finishing sooner; 15% of base failures were too slow)
      --milestone m       +m the first time per episode the prompted cube is lifted, and again when it is carried
                          over the bottom cube (not potential-based: can change what is optimal)"""
    g = lambda n: float(getattr(a, n, 0.0) or 0.0)  # noqa: E731  (older configs lack the newer flags)
    r = rollout.shaped_rewards(batch, a.gamma, g("shaping")) if g("shaping") else batch.reward.astype(np.float32)
    if g("wrong_penalty"):
        r = r - g("wrong_penalty") * (batch.done & batch.ep_stacked[batch.world] & ~batch.ep_success[batch.world])
    if g("time_penalty"):
        r = r - g("time_penalty")
    if g("milestone"):
        r = r + g("milestone") * milestone_bonus(batch)
    return r.astype(np.float32)


# ---------------------------------------------------------------------------------------------------- value net
class _MLP(nn.Module):
    hidden: tuple = (512, 512)

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.relu(nn.LayerNorm()(nn.Dense(h)(x)))
        return nn.Dense(1)(x)[..., 0]


class ValueNet:
    """V(feat, proprio) regression on returns; input standardization frozen at the first fit."""

    def __init__(self, dim, lr=3e-4, seed=0):
        self.net = _MLP()
        self.params = self.net.init(jax.random.key(seed), jnp.zeros((1, dim)))
        self.tx = optax.adam(lr)
        self.opt = self.tx.init(self.params)
        self.mean = self.std = None
        self.rng = np.random.default_rng(seed)

        def step(params, opt, x, y):
            loss, g = jax.value_and_grad(lambda p: jnp.mean((self.net.apply(p, x) - y) ** 2))(params)
            upd, opt = self.tx.update(g, opt, params)
            return optax.apply_updates(params, upd), opt, loss

        self._step = jax.jit(step)
        self._pred = jax.jit(self.net.apply)

    def _n(self, x):
        return (x - self.mean) / self.std

    def predict(self, x):
        if self.mean is None:
            return np.zeros(len(x), np.float32)
        return np.concatenate([np.asarray(self._pred(self.params, jnp.asarray(self._n(x[i:i + 4096]))))
                               for i in range(0, len(x), 4096)])

    def fit(self, x, y, epochs=4, bs=256):
        if self.mean is None:
            self.mean, self.std = x.mean(0), x.std(0) + 1e-3
        xn, losses = self._n(x), []
        for _ in range(epochs):
            perm = self.rng.permutation(len(x))
            for i in range(0, len(x), bs):
                j = perm[i:i + bs]
                self.params, self.opt, l = self._step(self.params, self.opt, jnp.asarray(xn[j]), jnp.asarray(y[j]))
                losses.append(float(l))
        return float(np.mean(losses)) if losses else 0.0

    def state_dict(self):
        return dict(params=jax.device_get(self.params), opt=jax.device_get(self.opt), mean=self.mean, std=self.std)

    def load_state_dict(self, d):
        self.params, self.opt, self.mean, self.std = d["params"], d["opt"], d["mean"], d["std"]


# ---------------------------------------------------------------------------------------- trainable action expert
class ExpertTrainer:
    """f32 master copy of the action expert + AdamW; rollouts use pol.full_state(params) (stored dtypes)."""

    def __init__(self, pol, lr, clip=1.0):
        self.pol = pol
        self.tp = pol.train_params_f32()
        self.tx = optax.chain(optax.clip_by_global_norm(clip), optax.adamw(lr, weight_decay=0.0))
        self.opt = self.tx.init(self.tp)

    def state(self):
        return self.pol.full_state(self.tp)

    def make_step(self, loss_fn):
        """loss_fn(full_state, *args) -> (loss, aux). Returns jitted step(tp, opt, frozen, *args)."""
        pol, tx = self.pol, self.tx

        def step(tp, opt, frozen, *args):
            def f(p):
                return loss_fn(pol.full_state(p, frozen), *args)

            (loss, aux), g = jax.value_and_grad(f, has_aux=True)(tp)
            upd, opt = tx.update(g, opt, tp)
            return optax.apply_updates(tp, upd), opt, loss, aux, optax.global_norm(g)

        return jax.jit(step)

    def state_dict(self):
        return dict(tp=jax.device_get(self.tp.to_pure_dict()), opt=jax.device_get(self.opt))

    def load_state_dict(self, d):
        tp = jax.tree.map(lambda x: x, self.tp)
        tp.replace_by_pure_dict(d["tp"])
        self.tp = jax.tree.map(jnp.asarray, tp)
        self.opt = jax.tree.map(jnp.asarray, d["opt"])

    def export(self, path):
        """Action-expert params in the checkpoint dtypes (what `color_rl.py eval --params` loads)."""
        st = jax.tree.map(lambda x, ref: x.astype(ref.dtype), self.tp, self.pol.train_state)
        with open(path, "wb") as f:
            pickle.dump(jax.device_get(st.to_pure_dict()), f)


def load_expert_params(pol, path):
    """Full model state with the exported action expert swapped in."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    ts = jax.tree.map(lambda x: x, pol.train_state)
    ts.replace_by_pure_dict(d)
    return pol.full_state(jax.tree.map(jnp.asarray, ts))


# ------------------------------------------------------------------------------------------------------- DSRL
class DSRLMethod:
    def __init__(self, pol, env, a):
        self.pol, self.env, self.a = pol, env, a
        cfg = DSRLConfig(horizon=pol.H, model_action_dim=pol.AD, steer_dims=D_USED, noise_scale=a.noise_scale,
                         hidden=tuple(a.hidden), lr=a.lr_critic, gamma=a.gamma, batch_size=a.batch_size,
                         init_alpha=a.init_alpha, mode=a.dsrl_mode, beta_kl=a.beta_kl, actor_lr=a.actor_lr)
        self.agent = DSRL(cfg, obs_dim(pol), seed=a.seed)
        self.replay = Replay(a.buffer, obs_dim(pol), cfg.latent_dim)
        self.it = 0

    def _noise_fn(self, deterministic=False, warm=False):
        H = self.pol.H

        def fn(feat, states):
            s = np.concatenate([feat, states], 1).astype(np.float32)
            z = self.agent.random_latent(len(s)) if warm else self.agent.act(s, deterministic=deterministic)
            return z.reshape(len(s), H, D_USED)

        return fn

    def collect(self, key, **episodes):
        warm = self.it < self.a.warmup_iters
        return rollout.collect(self.env, self.pol, self.pol.state, key, "noise",
                               noise_fn=self._noise_fn(warm=warm), **episodes)

    def eval_kwargs(self):  # sampled noise, like the base policy (and RL_all_AP's headline DSRL numbers)
        return dict(mode="noise", noise_fn=self._noise_fn(deterministic=False))

    def update(self, b):
        nxt, term, _ = rollout.transitions(b)
        s = obs_vec(b)
        self.replay.add(s, b.noise.reshape(len(b), -1), rewards(b, self.a), s[nxt], term)
        self.it += 1
        if self.it < self.a.warmup_iters:
            return {"buffer": self.replay.n}
        if self.it == self.a.warmup_iters:
            self.agent.set_obs_stats(self.replay.states())
        train_actor = self.it > self.a.warmup_iters + self.a.actor_warmup  # critic-only head start first
        infos = [self.agent.update(self.replay, train_actor) for _ in range(max(1, int(self.a.utd * len(b))))]
        return {"buffer": self.replay.n, "actor_on": train_actor, **{k: float(np.mean([i[k] for i in infos])) for k in infos[0]}}

    def state_dict(self):
        a = self.agent
        return dict(it=self.it, params=jax.device_get(a.params), opt=jax.device_get(a.opt), mean=a.obs_mean,
                    std=a.obs_std, replay={k: v[: self.replay.n] for k, v in self.replay.d.items()},
                    rn=self.replay.n, ri=self.replay.i)

    def load_state_dict(self, d):
        a = self.agent
        self.it, a.params, a.opt, a.obs_mean, a.obs_std = d["it"], d["params"], d["opt"], d["mean"], d["std"]
        for k, v in d["replay"].items():
            self.replay.d[k][: len(v)] = v
        self.replay.n, self.replay.i = d["rn"], d["ri"]

    def export(self, path):
        self.agent.save(path)


# -------------------------------------------------------------------------------------------------------- AWBC
class AWBCMethod:
    def __init__(self, pol, env, a):
        self.pol, self.env, self.a = pol, env, a
        self.tr = ExpertTrainer(pol, a.lr)
        self.value = ValueNet(obs_dim(pol), seed=a.seed)
        self.buffer: list = []
        self.rng = np.random.default_rng(a.seed)
        C = env.C

        def bc_loss(state, ob, actions, w, rng):
            rows = pol._fm_loss_rows(state, ob, actions, rng)[:, :C].mean(-1)
            return jnp.sum(w * rows) / jnp.maximum(jnp.sum(w), 1e-6), rows.mean()

        self._step = self.tr.make_step(bc_loss)
        self.key = jax.random.key(a.seed + 1)

    def collect(self, key, **episodes):
        return rollout.collect(self.env, self.pol, self.tr.state(), key, "ode", **episodes)

    def eval_kwargs(self):
        return dict(mode="ode", state=self.tr.state())

    def update(self, b):
        a = self.a
        G = rollout.discounted_returns(dataclass_replace_reward(b, rewards(b, a)), a.gamma)
        x = obs_vec(b)
        vloss = self.value.fit(x, G)
        self.buffer = (self.buffer + [(b, G)])[-a.keep_iters:]
        data = [(bb, i, g - v) for bb, gg in self.buffer
                for i, g, v in zip(range(len(bb)), gg, self.value.predict(obs_vec(bb)))]
        adv = np.array([d[2] for d in data], np.float32)
        w = np.minimum(np.exp((adv - adv.mean()) / (a.beta * (adv.std() + 1e-6))), a.w_max).astype(np.float32)
        losses, gn = [], []
        for _ in range(a.bc_steps):
            idx = self.rng.choice(len(data), a.minibatch, p=w / w.sum()) if a.sample_by_weight else \
                self.rng.integers(len(data), size=a.minibatch)
            obs = [data[i][0].obs_list([data[i][1]])[0] for i in idx]
            act = np.stack([data[i][0].x0[data[i][1]] for i in idx])
            wi = np.ones(len(idx), np.float32) if a.sample_by_weight else w[idx]
            self.key, k = jax.random.split(self.key)
            self.tr.tp, self.tr.opt, loss, _, g = self._step(self.tr.tp, self.tr.opt, self.pol.frozen_state,
                                                             self.pol.prepare(obs), jnp.asarray(act),
                                                             jnp.asarray(wi), k)
            losses.append(float(loss))
            gn.append(float(g))
        return {"value_loss": vloss, "bc_loss": float(np.mean(losses)), "grad_norm": float(np.mean(gn)),
                "w_mean": float(w.mean()), "w_max": float(w.max()), "adv_std": float(adv.std()),
                "buffer_decisions": len(data)}

    def state_dict(self):
        return dict(tr=self.tr.state_dict(), value=self.value.state_dict())

    def load_state_dict(self, d):
        self.tr.load_state_dict(d["tr"])
        self.value.load_state_dict(d["value"])

    def export(self, path):
        self.tr.export(path)


def dataclass_replace_reward(b, r):
    import dataclasses

    return dataclasses.replace(b, reward=r)


# ------------------------------------------------------------------------------------------ PPO / GRPO (flow SDE)
class _FlowPG:
    """Shared SDE collection + per-denoising-step clipped policy-gradient update."""

    def __init__(self, pol, env, a):
        self.pol, self.env, self.a = pol, env, a
        self.tr = ExpertTrainer(pol, a.lr)
        self.sigma, self.c = flow_grpo_schedule(pol.K, a.sde_a)
        self.steps = np.where(np.asarray(self.sigma) > 0)[0]  # stochastic (scored) denoising steps
        self.rng = np.random.default_rng(a.seed)
        R, eps = env.C, a.clip

        def logp(state, ctx, ob, x, x1, k, s, c):
            mu = pol._mean_next(state, ctx, ob, x, k, c)
            d = (x1[:, :R, :D_USED] - mu[:, :R, :D_USED]).astype(jnp.float32) / s[:, None, None]
            return (-0.5 * d ** 2 - jnp.log(s)[:, None, None] - 0.5 * jnp.log(2 * jnp.pi)).sum((1, 2))

        def pg_loss(state, ctx, ob, x, x1, k, s, c, lp_old, adv):
            lr = logp(state, ctx, ob, x, x1, k, s, c) - lp_old
            ratio = jnp.exp(jnp.clip(lr, -20.0, 20.0))
            loss = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv))
            return loss, (jnp.mean((ratio - 1) - lr), jnp.mean(jnp.abs(ratio - 1) > eps))

        self._logp = jax.jit(logp)
        self._step = self.tr.make_step(pg_loss)

    def collect(self, key, **episodes):
        return rollout.collect(self.env, self.pol, self.tr.state(), key, "sde", sigma=self.sigma, sde_c=self.c,
                               **episodes)

    def eval_kwargs(self):
        return dict(mode="ode", state=self.tr.state())

    def advantages(self, b) -> tuple[np.ndarray, dict]:
        raise NotImplementedError

    def update(self, b):
        a = self.a
        adv, info = self.advantages(b)
        keep = np.where(np.abs(adv) > 1e-8)[0]
        if len(keep) == 0:
            return {**info, "pg_samples": 0}
        # (decision, denoising step) samples
        j = np.repeat(keep, a.steps_per_decision)
        k = self.rng.choice(self.steps, size=len(j))
        if len(j) > a.pg_samples:
            pick = self.rng.choice(len(j), a.pg_samples, replace=False)
            j, k = j[pick], k[pick]
        sig, cc = np.asarray(self.sigma), np.asarray(self.c)
        state0, mb = self.tr.state(), a.minibatch

        def tensors(idx, state):
            jj, kk = j[idx], k[idx]
            ob = self.pol.prepare(b.obs_list(jj))
            ctx = self.pol.encode(state, ob)
            return (ctx, ob, jnp.asarray(b.chain[jj, kk]), jnp.asarray(b.chain[jj, kk + 1]), jnp.asarray(kk),
                    jnp.asarray(sig[kk]), jnp.asarray(cc[kk]))

        # old log-probs on the executed rows under the collecting policy (recomputed: the rollout's logp sums all rows)
        lp_old = np.zeros(len(j), np.float32)
        for i in range(0, len(j), mb):
            idx = np.arange(i, min(i + mb, len(j)))
            ctx, ob, x, x1, kk, s, c = tensors(idx, state0)
            lp_old[idx] = np.asarray(self._logp(state0, ctx, ob, x, x1, kk, s, c))
        stats = {"loss": [], "kl": [], "clipfrac": [], "grad_norm": []}
        for _ in range(a.epochs):
            perm = self.rng.permutation(len(j))
            for i in range(0, len(perm) - mb + 1, mb):
                idx = perm[i:i + mb]
                ctx, ob, x, x1, kk, s, c = tensors(idx, state0)  # prefix (frozen VLM) does not change
                self.tr.tp, self.tr.opt, loss, (kl, cf), g = self._step(
                    self.tr.tp, self.tr.opt, self.pol.frozen_state, ctx, ob, x, x1, kk, s, c,
                    jnp.asarray(lp_old[idx]), jnp.asarray(adv[j[idx]]))
                for n, v in (("loss", loss), ("kl", kl), ("clipfrac", cf), ("grad_norm", g)):
                    stats[n].append(float(v))
            if stats["kl"] and np.mean(stats["kl"][-max(1, len(perm) // mb):]) > a.target_kl:
                break
        return {**info, "pg_samples": len(j), **{n: float(np.mean(v)) if v else 0.0 for n, v in stats.items()}}

    def state_dict(self):
        return dict(tr=self.tr.state_dict())

    def load_state_dict(self, d):
        self.tr.load_state_dict(d["tr"])

    def export(self, path):
        self.tr.export(path)


class PPOMethod(_FlowPG):
    def __init__(self, pol, env, a):
        super().__init__(pol, env, a)
        self.value = ValueNet(obs_dim(pol), seed=a.seed)

    def advantages(self, b):
        a = self.a
        _, _, trunc = rollout.transitions(b)
        x = obs_vec(b)
        v = self.value.predict(x)
        adv, ret = rollout.gae(dataclass_replace_reward(b, rewards(b, a)), v, a.gamma, a.lam, trunc)
        vloss = self.value.fit(x, ret.astype(np.float32))
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        return adv.astype(np.float32), {"value_loss": vloss}

    def state_dict(self):
        return dict(tr=self.tr.state_dict(), value=self.value.state_dict())

    def load_state_dict(self, d):
        self.tr.load_state_dict(d["tr"])
        self.value.load_state_dict(d["value"])


class GRPOMethod(_FlowPG):
    def collect(self, key, seeds, pairs, top_idx):
        """Groups of G consecutive worlds share seed, colors, cube order and initial noise; the episode's
        outcome differences then come from the scored SDE noise."""
        G = self.a.group
        g = np.arange(self.env.n) // G
        seeds, top_idx = np.asarray(seeds)[g * G], np.asarray(top_idx)[g * G]
        pairs = [pairs[i * G] for i in g]
        return rollout.collect(self.env, self.pol, self.tr.state(), key, "sde", sigma=self.sigma, sde_c=self.c,
                               seeds=seeds, pairs=pairs, top_idx=top_idx, x_groups=g)

    def advantages(self, b):
        G = self.a.group
        out = b.ep_success.astype(np.float32)
        if self.a.shaping:  # outcome + shaping coefficient * best progress reached
            out = out + self.a.shaping * b.ep_max_phi.astype(np.float32)
        wp = float(getattr(self.a, "wrong_penalty", 0.0) or 0.0)
        if wp:  # (grpo scores whole episodes: --time-penalty / --milestone do not apply)
            out = out - wp * (b.ep_stacked & ~b.ep_success).astype(np.float32)
        grp = out.reshape(-1, G)
        ep_adv = ((grp - grp.mean(1, keepdims=True)) / (grp.std(1, keepdims=True) + 1e-6)).reshape(-1)
        ep_adv[np.repeat(grp.std(1) < 1e-6, G)] = 0.0
        return ep_adv[b.world].astype(np.float32), {"groups_with_signal": float((grp.std(1) > 1e-6).mean())}


METHODS = {"dsrl": DSRLMethod, "awbc": AWBCMethod, "ppo": PPOMethod, "grpo": GRPOMethod}

"""DSRL (diffusion steering via RL) for a frozen pi0.5: SAC over the flow's initial noise.

The pi0.5 weights never change. A small tanh-Gaussian actor pi(z | s) picks the noise the flow sampler starts from;
a twin Q(s, z) critic is trained on (s, z, r, s') macro-step transitions (Wagenmaker et al. 2025, "Steering Your
Diffusion Policy with Latent Space Reinforcement Learning", the DSRL-SAC variant; OCBench's impls/agents/dsrl.py is
the noise-aliased DSRL-NA variant for small flow policies).

Latent action: the first `steer_dims` (default 7 = real action dims) of every chunk row, bounded to
[-noise_scale, noise_scale] by tanh; the remaining (padding) model dims get fresh N(0, 1) noise each call.
Actor / critic input: OCBench's privileged state vector (proprio + object state), standardized with statistics
frozen at the end of warm-up. That is a sim-only choice (asymmetric: pi0.5 itself still sees only images + proprio).

Two actor modes (DSRLConfig.mode):
  sac  tanh-Gaussian SAC with auto-tuned entropy (the original; used by rl/run_dsrl.py on the ladder).
  kl   the design that worked on the colored pi0.5 (branch RL_all_AP, rl/dsrl.py v2; its tanh-SAC v1 collapsed from
       59% to ~2% in 5 iterations): Gaussian actor whose output layers start at zero, so the untrained actor IS the
       base policy (noise ~ N(0, I)); noise clipped to [-clip, clip]; actor loss
       beta_kl * latent_dim * KL(N(mu, std) || N(0, I)) - mean_ens Q; no entropy term; separate actor lr; the
       critic sees z / clip. Critic-only updates while `train_actor` is False (the caller's actor warm-up).
"""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax


@dataclasses.dataclass
class DSRLConfig:
    horizon: int = 30
    model_action_dim: int = 32
    steer_dims: int = 7
    noise_scale: float = 1.5
    hidden: tuple = (512, 512, 512)
    lr: float = 3e-4
    gamma: float = 0.99          # per macro step (replan * hold control steps)
    tau: float = 0.005
    init_alpha: float = 0.1
    target_entropy_mult: float = 0.5  # target entropy = -mult * latent_dim
    batch_size: int = 256
    mode: str = "sac"            # "sac" | "kl" (see module docstring)
    beta_kl: float = 0.05        # kl: weight of KL(actor || N(0, I)), per latent dim
    actor_lr: float = 1e-4       # kl: actor learning rate (lr is the critic's)
    clip: float = 3.0            # kl: latent noise clipped to [-clip, clip]

    @property
    def latent_dim(self) -> int:
        return self.horizon * self.steer_dims


class MLP(nn.Module):
    hidden: tuple
    out: int

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.relu(nn.LayerNorm()(nn.Dense(h)(x)))
        return nn.Dense(self.out, kernel_init=nn.initializers.variance_scaling(1e-2, "fan_in", "uniform"))(x)


class Critic(nn.Module):
    hidden: tuple

    @nn.compact
    def __call__(self, s, z):
        x = jnp.concatenate([s, z], -1)
        q = nn.vmap(MLP, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None, out_axes=0,
                    axis_size=2)(self.hidden, 1)(x)
        return q[..., 0]  # (2, B)


class Actor(nn.Module):
    hidden: tuple
    dim: int

    @nn.compact
    def __call__(self, s):
        out = MLP(self.hidden, 2 * self.dim)(s)
        mean, log_std = jnp.split(out, 2, -1)
        return mean, jnp.clip(log_std, -5.0, 2.0)


class GaussActor(nn.Module):
    """kl mode: zero-initialized mean / log-std heads, so the untrained actor outputs N(0, I)."""
    hidden: tuple
    dim: int

    @nn.compact
    def __call__(self, s):
        x = s
        for h in self.hidden:
            x = nn.gelu(nn.LayerNorm()(nn.Dense(h)(x)))
        mu = nn.Dense(self.dim, kernel_init=nn.initializers.zeros)(x)
        log_std = nn.Dense(self.dim, kernel_init=nn.initializers.zeros)(x)
        return mu, jnp.clip(log_std, -3.0, 0.5)


def _tanh_sample(mean, log_std, key, scale):
    std = jnp.exp(log_std)
    u = mean + std * jax.random.normal(key, mean.shape)
    logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
    logp -= (jnp.log(1 - jnp.tanh(u) ** 2 + 1e-6) + jnp.log(scale)).sum(-1)
    return scale * jnp.tanh(u), logp


class DSRL:
    def __init__(self, cfg: DSRLConfig, state_dim: int, seed: int = 0):
        self.cfg, self.state_dim = cfg, int(state_dim)
        assert cfg.mode in ("sac", "kl"), cfg.mode
        kl = cfg.mode == "kl"
        self.actor = (GaussActor if kl else Actor)(cfg.hidden, cfg.latent_dim)
        self.critic = Critic(cfg.hidden)
        k = jax.random.split(jax.random.key(seed), 3)
        s0, z0 = jnp.zeros((1, state_dim)), jnp.zeros((1, cfg.latent_dim))
        cp = self.critic.init(k[1], s0, z0)
        self.params = {"actor": self.actor.init(k[0], s0), "critic": cp, "target": cp,
                       "log_alpha": jnp.log(jnp.asarray(cfg.init_alpha, jnp.float32))}
        self.tx = {"actor": optax.adam(cfg.actor_lr if kl else cfg.lr), "critic": optax.adam(cfg.lr),
                   "log_alpha": optax.adam(cfg.lr)}
        self.opt = {n: t.init(self.params[n]) for n, t in self.tx.items()}
        self.obs_mean, self.obs_std = np.zeros(state_dim, np.float32), np.ones(state_dim, np.float32)
        self.rng = k[2]
        self.np_rng = np.random.default_rng(seed)
        self._update = jax.jit(self._update_kl_impl if kl else self._update_impl)
        self._act = jax.jit(self._act_impl, static_argnames="deterministic")

    # ------------------------------------------------------------------------------------------------ acting
    def set_obs_stats(self, states: np.ndarray):
        self.obs_mean = states.mean(0).astype(np.float32)
        self.obs_std = (states.std(0) + 1e-3).astype(np.float32)

    def norm(self, s):
        return (np.asarray(s, np.float32) - self.obs_mean) / self.obs_std

    def _act_impl(self, actor_params, s, key, deterministic: bool):
        mean, log_std = self.actor.apply(actor_params, s)
        if self.cfg.mode == "kl":
            z = mean if deterministic else mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
            return jnp.clip(z, -self.cfg.clip, self.cfg.clip)
        if deterministic:
            return self.cfg.noise_scale * jnp.tanh(mean)
        return _tanh_sample(mean, log_std, key, self.cfg.noise_scale)[0]

    def act(self, states: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """(N, latent_dim) latent actions."""
        self.rng, key = jax.random.split(self.rng)
        return np.asarray(self._act(self.params["actor"], jnp.asarray(self.norm(states)), key,
                                    deterministic=deterministic))

    def random_latent(self, n: int) -> np.ndarray:
        """Warm-up latents: the untrained actor's distribution (sac: scale * tanh(N(0, 1)); kl: clipped N(0, 1))."""
        if self.cfg.mode == "kl":
            return np.clip(self.np_rng.standard_normal((n, self.cfg.latent_dim)), -self.cfg.clip,
                           self.cfg.clip).astype(np.float32)
        return (self.cfg.noise_scale * np.tanh(self.np_rng.standard_normal((n, self.cfg.latent_dim)))).astype(np.float32)

    def to_noise(self, z: np.ndarray) -> np.ndarray:
        """Latent (N, latent_dim) -> full flow noise (N, H, model_action_dim); padding dims get N(0, 1)."""
        c = self.cfg
        noise = self.np_rng.standard_normal((z.shape[0], c.horizon, c.model_action_dim)).astype(np.float32)
        noise[:, :, : c.steer_dims] = z.reshape(-1, c.horizon, c.steer_dims)
        return noise

    # ---------------------------------------------------------------------------------------------- learning
    def _update_impl(self, params, opt, batch, key):
        c = self.cfg
        k1, k2 = jax.random.split(key)
        alpha = jnp.exp(params["log_alpha"])
        s, z, r, s2, m = batch["s"], batch["z"], batch["r"], batch["s2"], batch["mask"]

        mean2, log_std2 = self.actor.apply(params["actor"], s2)
        z2, logp2 = _tanh_sample(mean2, log_std2, k1, c.noise_scale)
        q_next = self.critic.apply(params["target"], s2, z2).min(0) - alpha * logp2
        target = jax.lax.stop_gradient(r + c.gamma * m * q_next)

        def critic_loss(cp):
            q = self.critic.apply(cp, s, z)
            return ((q - target[None]) ** 2).mean(), q.mean()

        (lc, q_mean), gc = jax.value_and_grad(critic_loss, has_aux=True)(params["critic"])

        def actor_loss(ap):
            mean, log_std = self.actor.apply(ap, s)
            zz, logp = _tanh_sample(mean, log_std, k2, c.noise_scale)
            q = self.critic.apply(params["critic"], s, zz).min(0)
            return (alpha * logp - q).mean(), logp

        (la, logp), ga = jax.value_and_grad(actor_loss, has_aux=True)(params["actor"])
        target_ent = -c.target_entropy_mult * c.latent_dim

        def alpha_loss(log_alpha):
            return -(jnp.exp(log_alpha) * jax.lax.stop_gradient(logp + target_ent)).mean()

        lal, gal = jax.value_and_grad(alpha_loss)(params["log_alpha"])
        new, new_opt = dict(params), dict(opt)
        for name, g in (("critic", gc), ("actor", ga), ("log_alpha", gal)):
            upd, new_opt[name] = self.tx[name].update(g, opt[name], params[name])
            new[name] = optax.apply_updates(params[name], upd)
        new["target"] = jax.tree.map(lambda t, p: (1 - c.tau) * t + c.tau * p, params["target"], new["critic"])
        info = {"critic_loss": lc, "actor_loss": la, "alpha": alpha, "q": q_mean, "entropy": -logp.mean()}
        return new, new_opt, info

    def _update_kl_impl(self, params, opt, batch, key, train_actor):
        c = self.cfg
        k1, k2 = jax.random.split(key)
        s, z, r, s2, m = batch["s"], batch["z"], batch["r"], batch["s2"], batch["mask"]

        def sample(ap, x, k):
            mu, ls = self.actor.apply(ap, x)
            return jnp.clip(mu + jnp.exp(ls) * jax.random.normal(k, mu.shape), -c.clip, c.clip), mu, ls

        z2, _, _ = sample(params["actor"], s2, k1)
        target = jax.lax.stop_gradient(r + c.gamma * m * self.critic.apply(params["target"], s2, z2 / c.clip).min(0))

        def critic_loss(cp):
            q = self.critic.apply(cp, s, z / c.clip)
            return ((q - target[None]) ** 2).mean(), q.mean()

        (lc, q_mean), gc = jax.value_and_grad(critic_loss, has_aux=True)(params["critic"])
        upd, opt_c = self.tx["critic"].update(gc, opt["critic"], params["critic"])
        critic = optax.apply_updates(params["critic"], upd)

        def actor_loss(ap):
            zz, mu, ls = sample(ap, s, k2)
            kl = jnp.mean(0.5 * (jnp.exp(2 * ls) + mu ** 2 - 1.0) - ls, -1)
            q = self.critic.apply(critic, s, zz / c.clip).mean(0)
            return (c.beta_kl * c.latent_dim * kl - q).mean(), (kl.mean(), jnp.abs(mu).mean(), jnp.exp(ls).mean())

        (la, (kl, mu_abs, std)), ga = jax.value_and_grad(actor_loss, has_aux=True)(params["actor"])
        upd, opt_a = self.tx["actor"].update(ga, opt["actor"], params["actor"])
        actor = optax.apply_updates(params["actor"], upd)
        keep = lambda n_, o_: jax.tree.map(lambda x, y: jnp.where(train_actor, x, y), n_, o_)  # noqa: E731
        new, new_opt = dict(params), dict(opt)
        new["critic"], new_opt["critic"] = critic, opt_c
        new["actor"], new_opt["actor"] = keep(actor, params["actor"]), keep(opt_a, opt["actor"])
        new["target"] = jax.tree.map(lambda t, p: (1 - c.tau) * t + c.tau * p, params["target"], critic)
        info = {"critic_loss": lc, "actor_loss": la, "q": q_mean, "kl": kl, "mu_abs": mu_abs, "std": std}
        return new, new_opt, info

    def update(self, buffer: "Replay", train_actor: bool = True) -> dict:
        b = buffer.sample(self.cfg.batch_size, self.np_rng)
        b = {k: jnp.asarray(self.norm(v) if k in ("s", "s2") else v) for k, v in b.items()}
        self.rng, key = jax.random.split(self.rng)
        if self.cfg.mode == "kl":
            self.params, self.opt, info = self._update(self.params, self.opt, b, key, jnp.asarray(train_actor))
        else:
            self.params, self.opt, info = self._update(self.params, self.opt, b, key)
        return {k: float(v) for k, v in info.items()}

    # ------------------------------------------------------------------------------------------------- io
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"cfg": dataclasses.asdict(self.cfg), "state_dim": self.state_dim,
                         "params": jax.device_get(self.params), "opt": jax.device_get(self.opt),
                         "obs_mean": self.obs_mean, "obs_std": self.obs_std}, f)

    @classmethod
    def load(cls, path, seed: int = 0) -> "DSRL":
        with open(path, "rb") as f:
            d = pickle.load(f)
        cfg = d["cfg"]
        cfg["hidden"] = tuple(cfg["hidden"])  # (older pickles lack the kl fields: defaults = sac)
        agent = cls(DSRLConfig(**cfg), d["state_dim"], seed)
        agent.params, agent.opt = d["params"], d["opt"]
        agent.obs_mean, agent.obs_std = d["obs_mean"], d["obs_std"]
        return agent


class Replay:
    def __init__(self, capacity: int, state_dim: int, latent_dim: int):
        self.cap, self.n, self.i = int(capacity), 0, 0
        self.d: dict[str, Any] = {"s": np.zeros((capacity, state_dim), np.float32),
                                  "z": np.zeros((capacity, latent_dim), np.float32),
                                  "r": np.zeros(capacity, np.float32),
                                  "s2": np.zeros((capacity, state_dim), np.float32),
                                  "mask": np.zeros(capacity, np.float32)}

    def add(self, s, z, r, s2, terminated):
        for j in range(len(r)):
            for k, v in (("s", s[j]), ("z", z[j]), ("r", r[j]), ("s2", s2[j]), ("mask", 1.0 - float(terminated[j]))):
                self.d[k][self.i] = v
            self.i = (self.i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng):
        idx = rng.integers(0, self.n, b)
        return {k: v[idx] for k, v in self.d.items()}

    def states(self):
        return self.d["s"][: self.n]

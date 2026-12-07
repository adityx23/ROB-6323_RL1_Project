"""DSRL on the π0.5 flow-matching expert, v2: steer the initial flow noise, base policy frozen. See rl/PLAN.md.

v1 (runs/rl/v1gh_dsrl) collapsed from 59% to ~2% within 5 iterations: a tanh-squashed SAC actor with auto-tuned
entropy (alpha fell 0.1 -> 0.001) pushed the noise far outside N(0, I) before the critic knew anything. v2:
  * the actor is a Gaussian over the 7 used dims of the (H x 7) initial noise whose output layers start at zero,
    so the untrained actor IS the base policy (noise ~ N(0, I)); noise is clipped to [-3, 3]
  * KL regularization to the base noise prior instead of SAC entropy:
        actor loss = beta_kl * KL(N(mu, std) || N(0, I)) - mean_ensemble Q(s, a ~ actor)
  * critic head start: no actor updates for the first --actor-warmup iterations (critic learns from base-quality
    data, ~55% success); critic target = r + gamma (1 - terminal) min_ens Q_targ(s', a' ~ actor)
  * timeouts are truncations (bootstrap), stacks are terminal
  * --fixed-start (every episode from one start state; learnability check), eval with sampled noise (like the base)
    and with the actor mean
The replay holds the frozen 2048-d prefix features, proprio and noise only (no images, no π0.5 calls to train).

    python dsrl.py --ckpt <pi05 ckpt> --out <dir> [--iters 60 --beta-kl 0.05 ...]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax


def nets(act_dim, hidden=(512, 512, 512), ens=2):
    import flax.linen as nn

    class Actor(nn.Module):
        @nn.compact
        def __call__(self, feat, state):
            x = jnp.concatenate([feat, state], -1)
            for h in hidden:
                x = nn.gelu(nn.LayerNorm()(nn.Dense(h)(x)))
            mu = nn.Dense(act_dim, kernel_init=nn.initializers.zeros)(x)
            log_std = jnp.clip(nn.Dense(act_dim, kernel_init=nn.initializers.zeros)(x), -3.0, 0.5)
            return mu, log_std

    class Q(nn.Module):
        @nn.compact
        def __call__(self, feat, state, act):
            x = jnp.concatenate([feat, state, act / 3.0], -1)
            for h in hidden:
                x = nn.gelu(nn.LayerNorm()(nn.Dense(h)(x)))
            return nn.Dense(1)(x)[..., 0]

    QE = nn.vmap(Q, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None, out_axes=0,
                 axis_size=ens)
    return Actor(), QE()


class Replay:
    def __init__(self, cap, act_dim):
        self.cap, self.n, self.i = cap, 0, 0
        self.buf = dict(f=np.zeros((cap, 2048), np.float32), s=np.zeros((cap, 19), np.float32),
                        a=np.zeros((cap, act_dim), np.float32), r=np.zeros(cap, np.float32),
                        term=np.zeros(cap, np.float32), f2=np.zeros((cap, 2048), np.float32),
                        s2=np.zeros((cap, 19), np.float32))

    def add(self, **kw):
        m = len(kw["r"])
        idx = (self.i + np.arange(m)) % self.cap
        for k, v in kw.items():
            self.buf[k][idx] = v
        self.i = (self.i + m) % self.cap
        self.n = min(self.n + m, self.cap)

    def sample(self, rng, b):
        j = rng.integers(0, self.n, b)
        return tuple(self.buf[k][j] for k in ("f", "s", "a", "r", "term", "f2", "s2"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--beta-kl", type=float, default=0.05, help="weight of KL(actor || N(0, I)) per noise dim")
    ap.add_argument("--actor-warmup", type=int, default=3, help="iterations of critic-only training first")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--utd", type=float, default=0.5, help="gradient updates per new decision")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4, help="critic")
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--ens", type=int, default=2)
    ap.add_argument("--capacity", type=int, default=400000)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--fixed-start", action="store_true")
    ap.add_argument("--save-every", type=int, default=25, help="also keep ckpt/iter_<n>.pkl every n iterations")
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from pi05_rl import Pi05RL
    from rollout import collect, eval_set, transitions

    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = Pi05RL(a.ckpt)
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    rng = np.random.default_rng(a.seed)
    key = jax.random.key(a.seed)
    H, A = pol.H, pol.H * 7
    actor, qnet = nets(A, ens=a.ens)
    f0, s0, a0 = jnp.zeros((1, 2048)), jnp.zeros((1, 19)), jnp.zeros((1, A))
    ap_ = actor.init(jax.random.key(1), f0, s0)
    qp = qnet.init(jax.random.key(2), f0, s0, a0)
    qt = qp
    aopt, qopt = optax.adam(a.actor_lr), optax.adam(a.lr)
    aos, qos = aopt.init(ap_), qopt.init(qp)

    def sample_act(p, f, s, k):
        mu, ls = actor.apply(p, f, s)
        return jnp.clip(mu + jnp.exp(ls) * jax.random.normal(k, mu.shape), -3.0, 3.0), mu, ls

    def kl_prior(mu, ls):  # KL(N(mu, e^ls) || N(0, 1)) per dim, averaged
        return jnp.mean(0.5 * (jnp.exp(2 * ls) + mu ** 2 - 1.0) - ls, axis=-1)

    act_sample = jax.jit(lambda p, f, s, k: sample_act(p, f, s, k)[0])
    act_mean = jax.jit(lambda p, f, s: jnp.clip(actor.apply(p, f, s)[0], -3.0, 3.0))

    @jax.jit
    def update(ap_, qp, qt, aos, qos, batch, k, train_actor):
        f, s, act, r, term, f2, s2 = batch
        k1, k2 = jax.random.split(k)
        a2, _, _ = sample_act(ap_, f2, s2, k1)
        y = r + a.gamma * (1 - term) * qnet.apply(qt, f2, s2, a2).min(0)

        def qloss(p):
            return jnp.mean(jnp.square(qnet.apply(p, f, s, act) - y[None]))
        ql, g = jax.value_and_grad(qloss)(qp)
        upd, qos = qopt.update(g, qos, qp)
        qp = optax.apply_updates(qp, upd)

        def aloss(p):
            an, mu, ls = sample_act(p, f, s, k2)
            kl = kl_prior(mu, ls)
            return jnp.mean(a.beta_kl * A * kl - qnet.apply(qp, f, s, an).mean(0)), (kl.mean(), jnp.abs(mu).mean(),
                                                                                       jnp.exp(ls).mean())
        (al, (kl, mabs, std)), g = jax.value_and_grad(aloss, has_aux=True)(ap_)
        upd, aos2 = aopt.update(g, aos, ap_)
        ap2 = optax.apply_updates(ap_, upd)
        ap_ = jax.tree.map(lambda n_, o_: jnp.where(train_actor, n_, o_), ap2, ap_)
        aos = jax.tree.map(lambda n_, o_: jnp.where(train_actor, n_, o_), aos2, aos)
        qt = jax.tree.map(lambda t_, s_: (1 - a.tau) * t_ + a.tau * s_, qt, qp)
        q_mean = qnet.apply(qp, f, s, act).mean()
        return ap_, qp, qt, aos, qos, dict(q_loss=ql, actor_loss=al, kl=kl, mu_abs=mabs, std=std, q_mean=q_mean)

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate():
        res = {}
        for name, fn in (("sample", lambda f, s: act_sample(ap_, f, s, jax.random.key(int(rng.integers(1 << 30))))),
                         ("mean", lambda f, s: act_mean(ap_, f, s))):
            b = collect(env, pol, pol.state, jax.random.key(777), "noise",
                        noise_fn=lambda f, s, fn=fn: np.asarray(fn(f, s)).reshape(-1, H, 7), **ev)
            res[f"eval_success_{name}"] = float(b.ep_success.mean())
        return res

    log(dict(iter=-1, **evaluate()))
    rb = Replay(a.capacity, A)
    best = -1.0
    fixed = dict(seeds=np.full(a.envs, 424242), pairs=[env.train_pairs[0]] * a.envs,
                 top_idx=np.zeros(a.envs, int)) if a.fixed_start else {}
    for it in range(a.iters):
        t0 = time.time()

        def noise_fn(f, s):
            nonlocal key
            key, k = jax.random.split(key)
            return np.asarray(act_sample(ap_, f, s, k)).reshape(-1, H, 7)

        b = collect(env, pol, pol.state, jax.random.key(10_000 + it), "noise", noise_fn=noise_fn, **fixed)
        nxt, term, _ = transitions(b)
        rb.add(f=b.feat, s=b.state, a=b.noise.reshape(len(b), -1), r=b.reward, term=term.astype(np.float32),
               f2=b.feat[nxt], s2=b.state[nxt])
        train_actor = jnp.asarray(it >= a.actor_warmup)
        stats = []
        for _ in range(int(a.utd * len(b))):
            key, k = jax.random.split(key)
            batch = tuple(jnp.asarray(x) for x in rb.sample(rng, a.batch))
            ap_, qp, qt, aos, qos, m = update(ap_, qp, qt, aos, qos, batch, k, train_actor)
            stats.append(m)
        rec = dict(iter=it, success=float(b.ep_success.mean()), length=float(b.ep_length.mean()), decisions=len(b),
                   replay=rb.n, actor_training=bool(train_actor), rollout_s=round(b.seconds),
                   total_s=round(time.time() - t0),
                   **{k_: float(np.mean([float(s_[k_]) for s_ in stats])) for k_ in (stats[0] if stats else {})})
        if (it + 1) % a.eval_every == 0:
            rec.update(evaluate())
        log(rec)
        blob = dict(iter=it, actor=jax.tree.map(np.asarray, ap_), critic=jax.tree.map(np.asarray, qp))
        pickle.dump(blob, open(out / "ckpt" / "latest.pkl", "wb"))
        if (it + 1) % a.save_every == 0:
            pickle.dump(blob, open(out / "ckpt" / f"iter_{it}.pkl", "wb"))
        if rec.get("eval_success_sample", -1) > best:
            best = rec["eval_success_sample"]
            pickle.dump(blob, open(out / "ckpt" / "best.pkl", "wb"))


if __name__ == "__main__":
    main()

"""GRPO diagnostic: does one round of updates make successful behavior more likely, and does success move?

From ONE fixed-start batch (B groups x G replicas, Flow-GRPO SDE, shared x0), for each weighting
  uniform      decisions sampled uniformly (pg.py default; failed episodes are ~2x longer -> negative mass dominates)
  per_episode  decisions sampled with prob ~ 1/episode length (every episode weighs the same)
  pos_only     only positive-advantage decisions (pure reinforcement of successes)
it runs --updates minibatch steps from the base, then reports
  * the advantage mass (sum over decisions) positive vs negative
  * mean change of the per-step log-prob on HELD-OUT transitions (not used in the update) of successful vs failed
    episodes: a working update raises the first relative to the second
  * the fixed-start success of the updated policy (SDE rollouts, --eval-batches x N episodes) vs the base

    python grpo_debug.py --ckpt <pi05 ckpt> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--noise-level", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--updates", type=int, default=64)
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.04)
    ap.add_argument("--eval-batches", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from pi05_rl import D_USED, Pi05RL, _gauss_logp, flow_grpo_schedule
    from rollout import collect

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    N = a.groups * a.group_size
    pol = Pi05RL(a.ckpt)
    env = ColoredStackEnv(num_envs=N, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    K = pol.K
    sigma, sde_c = flow_grpo_schedule(K, a.noise_level)
    fixed = dict(seeds=np.full(N, 424242), pairs=[env.train_pairs[0]] * N, top_idx=np.zeros(N, int))
    xg = np.arange(N) // a.group_size
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "debug.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    @jax.jit
    def pg_step(params, frozen, ref, opt_state, ctx, obs, x, x1, k, s, c, old_lp, adv):
        mu_ref = jax.lax.stop_gradient(pol._mean_next(ref, ctx, obs, x, k, c))

        def loss_fn(p):
            mu = pol._mean_next(pol.full_state(p, frozen), ctx, obs, x, k, c)
            lp = _gauss_logp(x1, mu, s)
            ratio = jnp.exp(lp - old_lp)
            pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * adv).mean()
            d = (mu - mu_ref)[..., :D_USED].astype(jnp.float32)
            kl = (jnp.sum(jnp.square(d), axis=(-1, -2)) / (2 * jnp.square(s))).mean()
            return pg + a.kl * kl
        g = jax.grad(loss_fn)(params)
        upd, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, upd), opt_state

    def fixed_success(state, key, n_batches):
        return float(np.mean([collect(env, pol, state, jax.random.fold_in(key, i), "sde", sigma=sigma, sde_c=sde_c,
                                      x_groups=xg, **fixed).ep_success.mean() for i in range(n_batches)]))

    key = jax.random.key(a.seed)
    b = collect(env, pol, pol.state, key, "sde", sigma=sigma, sde_c=sde_c, x_groups=xg, **fixed)
    R = b.ep_success.astype(np.float32).reshape(a.groups, a.group_size)
    Ag = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)
    Ag[R.std(1) == 0] = 0.0
    adv = Ag.reshape(-1)[b.world].astype(np.float32)
    ep_len = np.bincount(b.world, minlength=N).astype(np.float64)
    succ_dec = b.ep_success[b.world]
    log(dict(stage="batch", success=float(b.ep_success.mean()), groups_with_signal=int((R.std(1) > 0).sum()),
             adv_pos_mass=float(adv[adv > 0].sum()), adv_neg_mass=float(adv[adv < 0].sum()),
             mean_len_success=float(ep_len[b.ep_success].mean()) if b.ep_success.any() else None,
             mean_len_fail=float(ep_len[~b.ep_success].mean())))

    # held-out transitions: a fixed sample of (decision, step) from success / failure episodes, not trained on
    cand = np.where(adv != 0)[0]
    held = rng.choice(np.arange(len(b)), size=min(512, len(b)), replace=False)
    held_k = rng.integers(0, K - 1, len(held))
    train_pool = np.setdiff1d(cand, held)

    def held_logp(state):
        lps = []
        for i in range(0, len(held), a.mb):
            j, kk = held[i:i + a.mb], held_k[i:i + a.mb]
            obs = pol.prepare(b.obs_list(j))
            ctx = pol.encode(pol.state, obs)
            lps.append(np.asarray(pol.step_logprob(state, ctx, obs, jnp.asarray(b.chain[j, kk]),
                                                   jnp.asarray(b.chain[j, kk + 1]), jnp.asarray(kk), sigma[kk],
                                                   sde_c[kk])))
        return np.concatenate(lps)

    lp0 = held_logp(pol.state)
    base_sr = fixed_success(pol.state, jax.random.key(99), a.eval_batches)
    log(dict(stage="base", fixed_success_sde=base_sr))
    hs = succ_dec[held]
    for mode in ("uniform", "per_episode", "pos_only"):
        params = pol.train_params_f32()
        opt_state = opt.init(params)
        pool = train_pool[adv[train_pool] > 0] if mode == "pos_only" else train_pool
        p = None
        if mode == "per_episode":
            w = 1.0 / ep_len[b.world[pool]]
            p = w / w.sum()
        for _ in range(a.updates):
            j = rng.choice(pool, a.mb, p=p)
            kk = rng.integers(0, K - 1, a.mb)
            obs = pol.prepare(b.obs_list(j))
            ctx = pol.encode(pol.state, obs)
            params, opt_state = pg_step(params, pol.frozen_state, pol.state, opt_state, ctx, obs,
                                        jnp.asarray(b.chain[j, kk]), jnp.asarray(b.chain[j, kk + 1]), jnp.asarray(kk),
                                        sigma[kk], sde_c[kk], jnp.asarray(b.logp[j, kk]), jnp.asarray(adv[j]))
        st = pol.full_state(params)
        d = held_logp(st) - lp0
        sr = fixed_success(st, jax.random.key(99), a.eval_batches)
        log(dict(stage=mode, dlogp_heldout_success=float(d[hs].mean()) if hs.any() else None,
                 dlogp_heldout_fail=float(d[~hs].mean()), fixed_success_sde=sr, delta_vs_base=sr - base_sr))


if __name__ == "__main__":
    main()

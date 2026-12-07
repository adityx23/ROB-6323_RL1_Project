"""PPO and GRPO on the π0.5 flow-matching expert (action expert trained, PaliGemma frozen). See rl/PLAN.md.

Policy: the flow-noise SDE sampler of rl/pi05_rl.py (every Euler step Gaussian with std sigma on the 7 used
dims, the last step deterministic), so each denoising transition has a log-prob. The update is the clipped ratio
per denoising transition (Flow-GRPO style), with the decision's advantage:
  grpo  B start states x G replicas (same seed, colors, cube assignment); episode reward = success
        (optionally * (1 - speed_bonus * length / max_steps)); advantage = group-normalized reward
  ppo   N independent episodes; value head V(feat, proprio) on the frozen prefix features; GAE over decisions
Each iteration: one batch of full episodes -> `samples_per_iter` random (decision, step) pairs -> minibatches.

v2 (v1 runs drifted: GRPO 55% -> 5%, PPO 61% -> 23% over 150 iterations, clip fraction rising to 0.25):
  * KL to the starting policy per denoising step, exact for two Gaussians with the same sigma:
    KL_k = |mu_k - mu_ref,k|^2 / (2 sigma^2) on the used dims, weighted by --kl (Flow-GRPO style)
  * lr 1e-6 (was 3e-6) and 512 (decision, step) samples per iteration (was 2048)
  * early stop when the eval drops more than --stop-drop below the starting eval twice in a row
  * ppo: a timeout bootstraps V of the last decision instead of 0 (it is a truncation, not a terminal)
  * --fixed-start: every episode uses the same start state each iteration (learnability check: that state's
    success should rise toward 1); grpo and ppo
v2b (fixed-start checks at lr 1e-6 / 3e-6 / 1e-5 drifted, never learned): the scored step noise (sigma 0.1)
was small next to the unscored initial noise that decides each chunk, so credit went to the wrong randomness.
  * --sde flow: Flow-GRPO marginal-preserving SDE, sigma_t = a sqrt(t/(1-t)) (--noise-level a), so most of the
    sampling randomness is in the scored steps; the KL term uses the per-step std
  * --shared-x0 (grpo): the replicas of a start state share each decision's initial noise
Outputs in --out: metrics.jsonl, ckpt/iter_<n>.pkl (float32 trainable params; best + latest kept), config.json.

    python pg.py --algo grpo --ckpt <pi05 ckpt> --out <dir> [--groups 8 --group-size 8 --iters 100 ...]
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


def value_net():
    import flax.linen as nn

    class ValueNet(nn.Module):
        @nn.compact
        def __call__(self, feat, state):
            x = jnp.concatenate([feat, state], -1)
            for h in (512, 512):
                x = nn.gelu(nn.LayerNorm()(nn.Dense(h)(x)))
            return nn.Dense(1)(x)[..., 0]

    return ValueNet()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["grpo", "ppo"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--groups", type=int, default=8, help="grpo: start states per batch")
    ap.add_argument("--group-size", type=int, default=8, help="grpo: replicas per start state")
    ap.add_argument("--envs", type=int, default=64, help="ppo: parallel episodes per batch")
    ap.add_argument("--sigma", type=float, default=0.1, help="euler sde: noise std on denoising steps 0..K-2")
    ap.add_argument("--sde", choices=["euler", "flow"], default="euler",
                    help="euler: N(Euler mean, sigma^2) per step (v1/v2); flow: Flow-GRPO marginal-preserving SDE")
    ap.add_argument("--noise-level", type=float, default=0.5, help="flow sde: a in sigma_t = a sqrt(t/(1-t))")
    ap.add_argument("--per-episode", action="store_true",
                    help="sample training decisions with prob ~ 1/episode length: every episode weighs the same, so "
                         "group-normalized advantages balance (failed episodes are ~2x longer than successes)")
    ap.add_argument("--shared-x0", action="store_true",
                    help="grpo: replicas of a start state share each decision's initial noise")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl", type=float, default=0.04, help="weight of the per-step KL to the starting policy")
    ap.add_argument("--stop-drop", type=float, default=0.15)
    ap.add_argument("--fixed-start", action="store_true")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--samples-per-iter", type=int, default=512, help="(decision, step) pairs per iteration")
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--gamma", type=float, default=0.99, help="ppo: per decision")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--vf-lr", type=float, default=3e-4)
    ap.add_argument("--vf-epochs", type=int, default=4)
    ap.add_argument("--speed-bonus", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--save-opt", action="store_true", help="also save Adam state (3x larger checkpoints)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from pi05_rl import D_USED, Pi05RL, _gauss_logp, flow_grpo_schedule
    from rollout import collect, eval_set, gae, transitions

    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    N = a.groups * a.group_size if a.algo == "grpo" else a.envs
    pol = Pi05RL(a.ckpt)
    env = ColoredStackEnv(num_envs=N, max_steps=a.max_steps, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    key = jax.random.key(a.seed)
    K = pol.K
    if a.sde == "flow":
        sigma, sde_c = flow_grpo_schedule(K, a.noise_level)
    else:
        sigma, sde_c = jnp.array([a.sigma] * (K - 1) + [0.0], jnp.float32), jnp.zeros(K, jnp.float32)

    params = pol.train_params_f32()
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    opt_state = opt.init(params)
    start_it = 0
    latest = sorted((out / "ckpt").glob("iter_*.pkl"), key=lambda p: int(p.stem.split("_")[1]))
    if latest:  # resume
        blob = pickle.load(open(latest[-1], "rb"))
        params, start_it = jax.tree.map(jnp.asarray, blob["params"]), blob["iter"] + 1
        opt_state = blob["opt_state"] if blob.get("opt_state") is not None else opt.init(params)
        print(f"resumed from {latest[-1]}", flush=True)

    vnet = vparams = vopt = vopt_state = None
    if a.algo == "ppo":
        vnet = value_net()
        vparams = vnet.init(jax.random.key(1), jnp.zeros((1, 2048)), jnp.zeros((1, 19)))
        vopt = optax.adam(a.vf_lr)
        vopt_state = vopt.init(vparams)

    @jax.jit
    def pg_step(params, frozen, ref, opt_state, ctx, obs, x, x1, k, s, c, old_lp, adv):
        mu_ref = jax.lax.stop_gradient(pol._mean_next(ref, ctx, obs, x, k, c))  # starting policy (frozen copy)

        def loss_fn(p):
            mu = pol._mean_next(pol.full_state(p, frozen), ctx, obs, x, k, c)
            lp = _gauss_logp(x1, mu, s)
            ratio = jnp.exp(lp - old_lp)
            pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * adv).mean()
            d = (mu - mu_ref)[..., :D_USED].astype(jnp.float32)
            kl = (jnp.sum(jnp.square(d), axis=(-1, -2)) / (2 * jnp.square(s))).mean()
            return pg + a.kl * kl, dict(ratio=ratio.mean(), clipfrac=(jnp.abs(ratio - 1) > a.clip).mean(),
                                        approx_kl=(old_lp - lp).mean(), kl_ref=kl, pg_loss=pg)
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params)
        upd, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, upd), opt_state, dict(aux, loss=loss, grad_norm=optax.global_norm(g))

    if vnet is not None:
        @jax.jit
        def v_step(vp, vs, feat, st, ret):
            l, g = jax.value_and_grad(lambda p: jnp.mean(jnp.square(vnet.apply(p, feat, st) - ret)))(vp)
            upd, vs = vopt.update(g, vs, vp)
            return optax.apply_updates(vp, upd), vs, l
        v_apply = jax.jit(vnet.apply)

    ev = eval_set(env)  # same fixed eval episodes as awbc.py / dsrl.py
    best, base_eval, low_streak = -1.0, None, 0
    hist = [json.loads(l) for l in open(out / "metrics.jsonl")] if (out / "metrics.jsonl").exists() else []
    if hist:
        evs = [h for h in hist if "eval_success" in h]
        best = max([h["eval_success"] for h in evs] + [-1.0])
        base_eval = next((h["eval_success"] for h in evs if h["iter"] == -1), None)

    def evaluate(params, it):
        nonlocal best, base_eval, low_streak
        b = collect(env, pol, pol.full_state(params), jax.random.key(777), "ode", **ev)
        sr = float(b.ep_success.mean())
        rec = dict(iter=it, eval_success=sr, eval_length=float(b.ep_length.mean()), eval_seconds=b.seconds)
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if base_eval is None:
            base_eval = sr
        low_streak = low_streak + 1 if sr < base_eval - a.stop_drop else 0
        if sr > best:
            best = sr
            save(params, None, it, out / "ckpt" / "best.pkl")
        return low_streak >= 2

    def save(params, opt_state, it, path):
        blob = dict(iter=it, params=jax.tree.map(np.asarray, params),
                    opt_state=jax.tree.map(np.asarray, opt_state) if (opt_state is not None and a.save_opt) else None)
        pickle.dump(blob, open(path, "wb"))

    if start_it == 0:
        evaluate(params, -1)

    for it in range(start_it, a.iters):
        t0 = time.time()
        st = pol.full_state(params)
        key, k_roll = jax.random.split(key)
        if a.algo == "grpo":
            base_seeds = rng.integers(0, 2**31 - 1, size=a.groups)
            base_pairs = env.sample_pairs(a.groups)
            base_top = rng.integers(2, size=a.groups)
            if a.fixed_start:  # one start state for every group, every iteration
                base_seeds[:] = 424242
                base_pairs = [env.train_pairs[0]] * a.groups
                base_top[:] = 0
            seeds = np.repeat(base_seeds, a.group_size)
            pairs = [p for p in base_pairs for _ in range(a.group_size)]
            top = np.repeat(base_top, a.group_size)
        elif a.fixed_start:
            seeds, pairs, top = np.full(N, 424242), [env.train_pairs[0]] * N, np.zeros(N, int)
        else:
            seeds, pairs, top = None, None, None
        xg = np.arange(N) // a.group_size if (a.algo == "grpo" and a.shared_x0) else None
        b = collect(env, pol, st, k_roll, "sde", sigma=sigma, seeds=seeds, pairs=pairs, top_idx=top, sde_c=sde_c,
                    x_groups=xg)
        R = b.ep_success.astype(np.float32)
        if a.speed_bonus:
            R = R * (1 - a.speed_bonus * b.ep_length / a.max_steps)

        if a.algo == "grpo":
            Rg = R.reshape(a.groups, a.group_size)
            Ag = (Rg - Rg.mean(1, keepdims=True)) / (Rg.std(1, keepdims=True) + 1e-4)
            Ag[Rg.std(1) == 0] = 0.0
            adv = Ag.reshape(-1)[b.world].astype(np.float32)
            vf_loss = None
        else:
            rew = b.reward.copy()
            if a.speed_bonus:  # put the shaped episode reward on its final decision
                rew = np.where(b.done, R[b.world], 0.0).astype(np.float32)
                b.reward = rew
            values = np.concatenate([np.asarray(v_apply(vparams, b.feat[i:i + 1024], b.state[i:i + 1024]))
                                     for i in range(0, len(b), 1024)])
            _, _, trunc = transitions(b)
            adv, ret = gae(b, values, a.gamma, a.lam, trunc=trunc)
            adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).astype(np.float32)
            vl = []
            for _ in range(a.vf_epochs):
                perm = rng.permutation(len(b))
                for i in range(0, len(perm), 256):
                    j = perm[i:i + 256]
                    vparams, vopt_state, l = v_step(vparams, vopt_state, b.feat[j], b.state[j], ret[j])
                    vl.append(float(l))
            vf_loss = float(np.mean(vl))

        # (decision, step) samples with a non-zero advantage, noisy steps only
        cand = np.where(adv != 0)[0]
        stats = []
        if len(cand):
            nsamp = min(a.samples_per_iter, len(cand) * (K - 1))
            if a.per_episode:
                ep_len = np.bincount(b.world, minlength=N).astype(np.float64)
                pw = 1.0 / ep_len[b.world[cand]]
                dj = rng.choice(cand, nsamp, p=pw / pw.sum())
            else:
                dj = rng.choice(cand, nsamp)
            dk = rng.integers(0, K - 1, nsamp)
            for i in range(0, nsamp - a.mb + 1, a.mb):
                j, kk = dj[i:i + a.mb], dk[i:i + a.mb]
                obs = pol.prepare(b.obs_list(j))
                ctx = pol.encode(pol.state, obs)  # frozen prefix: independent of the trainable params
                params, opt_state, m = pg_step(
                    params, pol.frozen_state, pol.state, opt_state, ctx, obs, jnp.asarray(b.chain[j, kk]), jnp.asarray(b.chain[j, kk + 1]),
                    jnp.asarray(kk), sigma[kk], sde_c[kk], jnp.asarray(b.logp[j, kk]), jnp.asarray(adv[j]))
                stats.append({k_: float(v) for k_, v in m.items()})
        adv_mass = dict(adv_pos_mass=float(adv[adv > 0].sum()), adv_neg_mass=float(adv[adv < 0].sum()))
        rec = dict(iter=it, success=float(b.ep_success.mean()), stacked=float(b.ep_stacked.mean()), **adv_mass,
                   length=float(b.ep_length.mean()), decisions=len(b), rollout_s=round(b.seconds),
                   update_s=round(time.time() - t0 - b.seconds), nonzero_adv=float((adv != 0).mean()),
                   vf_loss=vf_loss, **{k_: float(np.mean([s_[k_] for s_ in stats])) for k_ in (stats[0] if stats else {})})
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            save(params, opt_state, it, out / "ckpt" / f"iter_{it}.pkl")
            for old in sorted((out / "ckpt").glob("iter_*.pkl"), key=lambda p: int(p.stem.split("_")[1]))[:-1]:
                old.unlink()
            if vparams is not None:
                pickle.dump(jax.tree.map(np.asarray, vparams), open(out / "ckpt" / "value.pkl", "wb"))
        if (it + 1) % a.eval_every == 0 and evaluate(params, it):
            print(f"early stop: eval below the start by more than {a.stop_drop} twice in a row", flush=True)
            save(params, opt_state, it, out / "ckpt" / f"iter_{it}.pkl")
            (out / "STOPPED").write_text(f"early stop at iter {it}\n")
            break


if __name__ == "__main__":
    main()

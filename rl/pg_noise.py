"""PPO and GRPO in DSRL's noise space: the policy is a Gaussian over the (H x 7) initial flow noise, π0.5 frozen.

Why: PPO/GRPO on the action-expert weights (pg.py) never learned (signal-to-noise: one sparse episode reward
spread over a 10-step denoising chain of 30x7 actions and 430M weights; even positive-only updates lowered
held-out success log-probs). DSRL learns in the 210-d initial-noise space with the base frozen. This script keeps
that action space and swaps DSRL's Q-learning for on-policy policy gradients, so it tests whether the failure was
the parameter space or the algorithm.

Policy: dsrl.nets actor (zero-init output layers, so the untrained actor IS the base policy: noise ~ N(0, I)),
input = frozen 2048-d prefix features + proprio; sampled noise is clipped to [-3, 3] (log-probs are taken on the
clipped value). Loss per decision: clipped ratio PPO objective + beta_kl * A * KL(N(mu, std) || N(0, I)) (the same
prior regularizer as DSRL v2), optionally weighted 1 / episode length (--per-episode).
  grpo  B start states x G replicas; advantage = group-normalized episode success, on every decision
  ppo   N independent episodes; value net V(feat, proprio); GAE over decisions; timeouts bootstrap
Several epochs of minibatches per batch, stopped early when approx KL to the collecting policy > --target-kl.
v4b --shape: dense progress reward from color_env.progress (lift the prompted top cube, carry it over the bottom
cube), potential shaping for ppo, success + c * max progress as the grpo episode score.
Checkpoints are in dsrl.py's format (iter, actor[, value]) so eval_full.py --dsrl evaluates them directly.

    python pg_noise.py --algo grpo --ckpt <pi05 ckpt> --out <dir> [--fixed-start --iters 30 ...]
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


def gauss_logp(actor, p, f, s, act):
    mu, ls = actor.apply(p, f, s)
    lp = jnp.sum(-0.5 * jnp.square((act - mu) / jnp.exp(ls)) - ls - 0.5 * jnp.log(2 * jnp.pi), -1)
    return lp, mu, ls


def make_update(actor, opt, A, clip, beta_kl):
    @jax.jit
    def update(p, os, f, s, act, old_lp, adv, w):
        def loss_fn(p):
            lp, mu, ls = gauss_logp(actor, p, f, s, act)
            ratio = jnp.exp(lp - old_lp)
            obj = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
            pg = -jnp.sum(w * obj) / jnp.sum(w)
            kl = jnp.mean(0.5 * (jnp.exp(2 * ls) + mu ** 2 - 1.0) - ls, axis=-1)  # per dim, vs N(0, 1)
            klm = jnp.sum(w * kl) / jnp.sum(w)
            return pg + beta_kl * A * klm, dict(pg_loss=pg, kl_prior=klm, approx_kl=jnp.mean(old_lp - lp),
                                                clipfrac=jnp.mean(jnp.abs(ratio - 1) > clip),
                                                mu_abs=jnp.abs(mu).mean(), std=jnp.exp(ls).mean())
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
        upd, os = opt.update(g, os, p)
        return optax.apply_updates(p, upd), os, dict(aux, loss=l, grad_norm=optax.global_norm(g))
    return update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["grpo", "ppo"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--groups", type=int, default=8, help="grpo: start states per batch")
    ap.add_argument("--group-size", type=int, default=8, help="grpo: replicas per start state")
    ap.add_argument("--envs", type=int, default=64, help="ppo: parallel episodes per batch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta-kl", type=float, default=0.05, help="weight of KL(actor || N(0, I)) per noise dim")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=256)
    ap.add_argument("--target-kl", type=float, default=0.05, help="stop the epochs once approx KL exceeds this")
    ap.add_argument("--per-episode", action="store_true", help="weight decisions by 1 / episode length")
    ap.add_argument("--gamma", type=float, default=0.99, help="ppo: per decision")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--vf-lr", type=float, default=3e-4)
    ap.add_argument("--vf-epochs", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--shape", type=float, default=0.0,
                    help="dense progress reward (color_env.progress): ppo = potential shaping r + c (gamma phi' - phi); "
                         "grpo = episode score success + c * max phi")
    ap.add_argument("--fixed-start", action="store_true")
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from dsrl import nets
    from pg import value_net
    from pi05_rl import Pi05RL
    from rollout import collect, eval_set, gae, shaped_rewards, transitions

    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    N = a.groups * a.group_size if a.algo == "grpo" else a.envs
    pol = Pi05RL(a.ckpt)
    env = ColoredStackEnv(num_envs=N, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    rng = np.random.default_rng(a.seed)
    key = jax.random.key(a.seed)
    H, A = pol.H, pol.H * 7
    actor, _ = nets(A)
    f0, s0 = jnp.zeros((1, 2048)), jnp.zeros((1, 19))
    params = actor.init(jax.random.key(1), f0, s0)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    vnet = value_net()
    vparams = vnet.init(jax.random.key(2), f0, s0)
    vopt = optax.adam(a.vf_lr)
    start = 0
    if (out / "ckpt" / "latest.pkl").exists():
        blob = pickle.load(open(out / "ckpt" / "latest.pkl", "rb"))
        params = jax.tree.map(jnp.asarray, blob["actor"])
        if blob.get("value") is not None:
            vparams = jax.tree.map(jnp.asarray, blob["value"])
        start = blob["iter"] + 1
        print(f"resumed after iter {blob['iter']}", flush=True)
    vos = vopt.init(vparams)

    update = make_update(actor, opt, A, a.clip, a.beta_kl)
    logp_j = jax.jit(lambda p, f, s, act: gauss_logp(actor, p, f, s, act)[0])
    act_sample = jax.jit(lambda p, f, s, k: jnp.clip(
        (lambda m: m[0] + jnp.exp(m[1]) * jax.random.normal(k, m[0].shape))(actor.apply(p, f, s)), -3.0, 3.0))
    act_mean = jax.jit(lambda p, f, s: jnp.clip(actor.apply(p, f, s)[0], -3.0, 3.0))
    v_apply = jax.jit(vnet.apply)

    @jax.jit
    def v_step(vp, vs, feat, st, ret):
        l, g = jax.value_and_grad(lambda p: jnp.mean(jnp.square(vnet.apply(p, feat, st) - ret)))(vp)
        upd, vs = vopt.update(g, vs, vp)
        return optax.apply_updates(vp, upd), vs, l

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate():
        res = {}
        for name, fn in (("sample", lambda f, s: act_sample(params, f, s, jax.random.key(int(rng.integers(1 << 30))))),
                         ("mean", lambda f, s: act_mean(params, f, s))):
            b = collect(env, pol, pol.state, jax.random.key(777), "noise",
                        noise_fn=lambda f, s, fn=fn: np.asarray(fn(f, s)).reshape(-1, H, 7), **ev)
            res[f"eval_success_{name}"] = float(b.ep_success.mean())
        return res

    def save(it, name):
        pickle.dump(dict(iter=it, actor=jax.tree.map(np.asarray, params),
                         value=jax.tree.map(np.asarray, vparams) if a.algo == "ppo" else None),
                    open(out / "ckpt" / name, "wb"))

    if start == 0:
        log(dict(iter=-1, **evaluate()))
    hist = [json.loads(l) for l in open(out / "metrics.jsonl")]
    best = max([h.get("eval_success_sample", -1.0) for h in hist] + [-1.0])

    for it in range(start, a.iters):
        t0 = time.time()
        if a.algo == "grpo":
            if a.fixed_start:
                gs, gp, gt = np.full(a.groups, 424242), [env.train_pairs[0]] * a.groups, np.zeros(a.groups, int)
            else:
                gs, gp, gt = rng.integers(0, 2**31 - 1, a.groups), env.sample_pairs(a.groups), rng.integers(2, size=a.groups)
            starts = dict(seeds=np.repeat(gs, a.group_size), pairs=[p for p in gp for _ in range(a.group_size)],
                          top_idx=np.repeat(gt, a.group_size))
        elif a.fixed_start:
            starts = dict(seeds=np.full(N, 424242), pairs=[env.train_pairs[0]] * N, top_idx=np.zeros(N, int))
        else:
            starts = {}

        def noise_fn(f, s):
            nonlocal key
            key, k = jax.random.split(key)
            return np.asarray(act_sample(params, f, s, k)).reshape(-1, H, 7)

        b = collect(env, pol, pol.state, jax.random.key(10_000 + it), "noise", noise_fn=noise_fn, **starts)
        act = b.noise.reshape(len(b), -1).astype(np.float32)
        R = b.ep_success.astype(np.float32)
        if a.shape and a.algo == "grpo":
            R = R + a.shape * b.ep_max_phi.astype(np.float32)
        if a.shape and a.algo == "ppo":
            b.reward = shaped_rewards(b, a.gamma, a.shape)
        vf_loss = None
        if a.algo == "grpo":
            Rg = R.reshape(a.groups, a.group_size)
            Ag = (Rg - Rg.mean(1, keepdims=True)) / (Rg.std(1, keepdims=True) + 1e-4)
            Ag[Rg.std(1) == 0] = 0.0
            adv = Ag.reshape(-1)[b.world].astype(np.float32)
        else:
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
                    vparams, vos, l = v_step(vparams, vos, b.feat[j], b.state[j], ret[j])
                    vl.append(float(l))
            vf_loss = float(np.mean(vl))
        w = (1.0 / np.bincount(b.world, minlength=N)[b.world]) if a.per_episode else np.ones(len(b))
        w = w.astype(np.float32)
        old_lp = np.concatenate([np.asarray(logp_j(params, b.feat[i:i + 1024], b.state[i:i + 1024], act[i:i + 1024]))
                                 for i in range(0, len(b), 1024)])

        live = np.where(adv != 0)[0]
        os = opt.init(params)  # fresh Adam moments per batch (on-policy)
        stats, epochs_run = [], 0
        for ep in range(a.epochs if len(live) else 0):
            perm = rng.permutation(live)
            ep_stats = []
            for i in range(0, len(perm), a.mb):
                j = perm[i:i + a.mb]
                params, os, m = update(params, os, b.feat[j], b.state[j], act[j], old_lp[j], adv[j], w[j])
                ep_stats.append({k_: float(v) for k_, v in m.items()})
            stats += ep_stats
            epochs_run = ep + 1
            if np.mean([s_["approx_kl"] for s_ in ep_stats]) > a.target_kl:
                break
        rec = dict(iter=it, success=float(b.ep_success.mean()), max_phi=float(b.ep_max_phi.mean()),
                   score=float(R.mean()), stacked=float(b.ep_stacked.mean()),
                   length=float(b.ep_length.mean()), decisions=len(b), nonzero_adv=float((adv != 0).mean()),
                   epochs=epochs_run, vf_loss=vf_loss, rollout_s=round(b.seconds), total_s=round(time.time() - t0),
                   **{k_: float(np.mean([s_[k_] for s_ in stats])) for k_ in (stats[0] if stats else {})})
        if (it + 1) % a.eval_every == 0:
            rec.update(evaluate())
        log(rec)
        save(it, "latest.pkl")
        if (it + 1) % a.save_every == 0:
            save(it, f"iter_{it}.pkl")
        if rec.get("eval_success_sample", -1) > best:
            best = rec["eval_success_sample"]
            save(it, "best.pkl")


if __name__ == "__main__":
    main()

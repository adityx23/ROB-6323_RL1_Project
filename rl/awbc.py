"""Iterative advantage-weighted behavior cloning (AWBC) on the π0.5 flow-matching expert, v2. See rl/PLAN.md.

v1 (runs/rl/v1gh_awbc) collapsed from 55% to 16% in 20 rounds: it re-fit its own decoded 30-row chunks with
nearly flat weights and nothing anchoring it, so the flow-matching loss kept falling while success fell. v2:
  * demo anchor: a --demo-frac share of the gradient steps are plain flow-matching steps on the original 1k demos
    (openpi's data loader with the expert's own training config and loss)
  * executed rows only: rollout chunks are trained only on the C rows that were executed and judged (per-row
    flow-matching loss, no RTC prefix)
  * sharper weights: advantages are standardized, w = min(exp(A_std / beta), w_max); --success-only keeps only
    decisions from successful episodes (filtered BC, weighted within them)
  * few, small steps: --bc-steps per round (200) at --lr (2e-6); eval every round, best + latest checkpoints;
    resumable (params + optimizer + round; the dataset is re-collected)
Round: collect --episodes-per-round episodes (deterministic decode from random noise) -> keep the last
--keep-rounds rounds -> fit V(feat, proprio) on discounted MC returns -> weights -> bc steps (rollout / demo mix).

    python awbc.py --ckpt <pi05 ckpt> --out <dir> [--rounds 20 ...]
    python awbc.py --ckpt <pi05 ckpt> --out <dir> --demo-check 600     # step 0: demo-only BC, then eval

v4 options:
  --shape c          dense progress reward (color_env.progress, potential shaping r + c (gamma phi' - phi)) in the
                     MC returns, so failed episodes that got the top cube up / over the base still earn credit
  --teacher-dsrl P   distillation: collect with the frozen base + the DSRL actor in P (sampled steering noise), keep
                     only successful episodes, weight them uniformly (no value fit) and fine-tune the action expert
                     on the decoded chunks; the student is evaluated on its own (plain N(0, I) noise, no actor)
    python awbc.py --ckpt <pi05 ckpt> --out <dir> --teacher-dsrl RUN/ckpt/best.pkl --keep-rounds 100 --exec-rows 30
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax


def demo_batches(pol, batch_size, seed):
    """Infinite iterator of (Observation, actions) batches from the expert's own training data pipeline."""
    import openpi.training.data_loader as _dl

    cfg = dataclasses.replace(pol.cfg, batch_size=batch_size, num_workers=4, seed=seed)
    while True:
        for obs, act in _dl.create_data_loader(cfg, shuffle=True, num_batches=10**9):
            yield obs, act


def swap_prompt(p: str) -> str:
    """'stack the X cube on top of the Y cube' -> 'stack the Y cube on top of the X cube'."""
    import re

    m = re.fullmatch(r"stack the (\w+) cube on top of the (\w+) cube", p.strip())
    assert m, p
    return f"stack the {m.group(2)} cube on top of the {m.group(1)} cube"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--episodes-per-round", type=int, default=256)
    ap.add_argument("--keep-rounds", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--beta", type=float, default=1.0, help="temperature on standardized advantages")
    ap.add_argument("--w-max", type=float, default=20.0)
    ap.add_argument("--success-only", action="store_true")
    ap.add_argument("--exec-rows", type=int, default=5, help="rollout rows trained (the executed ones)")
    ap.add_argument("--demo-frac", type=float, default=0.5, help="share of bc steps on the original demos")
    ap.add_argument("--bc-steps", type=int, default=200)
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--vf-lr", type=float, default=3e-4)
    ap.add_argument("--vf-epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--demo-check", type=int, default=0, help="only run this many demo BC steps, then eval")
    ap.add_argument("--fixed-start", action="store_true", help="collect every episode from one start state")
    ap.add_argument("--save-opt", action="store_true", help="also save Adam state (3x larger checkpoints)")
    ap.add_argument("--shape", type=float, default=0.0, help="dense progress reward coefficient (potential shaping)")
    ap.add_argument("--teacher-dsrl", help="distill this dsrl.py actor (+ frozen base) into the action expert")
    ap.add_argument("--pair", help="test-time mode: TOP,BOTTOM colors of one task; each round collects fresh episodes "
                                   "of that task (rollout_success = the adaptation curve), keeps the successes (uniform "
                                   "weights, no value function) and skips the separate eval")
    ap.add_argument("--hindsight", action="store_true",
                    help="with --pair: also keep wrong-order stacks, relabeled with the swapped prompt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from pg import value_net
    from pi05_rl import Pi05RL
    from rollout import collect, discounted_returns, eval_set, shaped_rewards, subset

    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = Pi05RL(a.ckpt)
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    key = jax.random.key(a.seed)
    ev = eval_set(env)

    params = pol.train_params_f32()
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    opt_state = opt.init(params)
    start = 0
    if (out / "ckpt" / "latest.pkl").exists():
        blob = pickle.load(open(out / "ckpt" / "latest.pkl", "rb"))
        params = jax.tree.map(jnp.asarray, blob["params"])
        opt_state = jax.tree.map(jnp.asarray, blob["opt_state"]) if blob.get("opt_state") is not None else opt_state
        start = blob["round"] + 1
        print(f"resumed after round {blob['round']}", flush=True)
    teacher = None
    if a.teacher_dsrl:
        from dsrl import nets

        tblob = pickle.load(open(a.teacher_dsrl, "rb"))
        tactor, _ = nets(pol.H * 7)
        tparams = jax.tree.map(jnp.asarray, tblob["actor"])
        t_sample = jax.jit(lambda f, s, k: jnp.clip(
            (lambda m: m[0] + jnp.exp(m[1]) * jax.random.normal(k, m[0].shape))(tactor.apply(tparams, f, s)), -3., 3.))
        tkey = [jax.random.key(a.seed + 99)]

        def teacher(f, s):
            tkey[0], k = jax.random.split(tkey[0])
            return np.asarray(t_sample(f, s, k)).reshape(-1, pol.H, 7)
        print(f"teacher: DSRL actor {a.teacher_dsrl} (iter {tblob.get('iter')})", flush=True)
    vnet = value_net()
    vopt = optax.adam(a.vf_lr)
    rows = jnp.arange(pol.H) < a.exec_rows

    @jax.jit
    def roll_step(params, frozen, opt_state, obs, actions, rng):
        def f(p):
            l = pol._fm_loss_rows(pol.full_state(p, frozen), obs, actions, rng)  # (b, H)
            return jnp.sum(l * rows) / (l.shape[0] * a.exec_rows)
        l, g = jax.value_and_grad(f)(params)
        upd, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, upd), opt_state, l

    @jax.jit
    def demo_step(params, frozen, opt_state, obs, actions, rng):
        l, g = jax.value_and_grad(lambda p: pol._bc_loss(pol.full_state(p, frozen), obs, actions, rng).mean())(params)
        upd, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, upd), opt_state, l

    @jax.jit
    def v_step(vp, vs, feat, st, ret):
        l, g = jax.value_and_grad(lambda p: jnp.mean(jnp.square(vnet.apply(p, feat, st) - ret)))(vp)
        upd, vs = vopt.update(g, vs, vp)
        return optax.apply_updates(vp, upd), vs, l

    v_apply = jax.jit(vnet.apply)
    demos = demo_batches(pol, a.mb, a.seed) if (a.demo_frac > 0 or a.demo_check) else None

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def evaluate(params):
        b = collect(env, pol, pol.full_state(params), jax.random.key(777), "ode", **ev)
        return float(b.ep_success.mean()), float(b.ep_length.mean())

    def save(params, opt_state, r, name):
        pickle.dump(dict(round=r, params=jax.tree.map(np.asarray, params),
                         opt_state=jax.tree.map(np.asarray, opt_state) if a.save_opt else None),
                    open(out / "ckpt" / name, "wb"))

    if a.demo_check:  # step 0: does plain demo BC through our training path keep the base performance?
        sr0, _ = evaluate(params)
        ls = []
        for s in range(a.demo_check):
            obs, act = next(demos)
            key, k = jax.random.split(key)
            params, opt_state, l = demo_step(params, pol.frozen_state, opt_state, obs, act, k)
            ls.append(float(l))
            if (s + 1) % 100 == 0:
                print(f"demo step {s + 1}: loss {np.mean(ls[-100:]):.4f}", flush=True)
        sr1, ln1 = evaluate(params)
        log(dict(demo_check_steps=a.demo_check, lr=a.lr, eval_before=sr0, eval_after=sr1, eval_length_after=ln1,
                 demo_loss_first100=float(np.mean(ls[:100])), demo_loss_last100=float(np.mean(ls[-100:]))))
        return

    if a.pair:
        a.success_only = True
        evaluate = lambda params: (None, None)  # noqa: E731  (the rollouts are the measurement)
    if start == 0:
        sr, ln = evaluate(params)
        log(dict(round=-1, eval_success=sr, eval_length=ln))
        best = sr if sr is not None else 2.0
    else:
        best = max([json.loads(l).get("eval_success", -1) for l in open(out / "metrics.jsonl")] + [-1])
    fixed = dict(seeds=np.full(a.envs, 424242), pairs=[env.train_pairs[0]] * a.envs,
                 top_idx=np.zeros(a.envs, int)) if a.fixed_start else {}
    drift_obs, drift_noise = None, jax.random.normal(jax.random.key(4321), (a.envs, pol.H, pol.AD))

    def drift(params):
        """Mean |executed action (current) - executed action (base)| over the first exec-rows rows, rad, on a fixed
        observation batch decoded with the same noise: how far training has moved the policy."""
        ob = pol.prepare(drift_obs)
        acts = []
        for stt in (pol.state, pol.full_state(params)):
            x0 = pol.ode(stt, pol.encode(stt, ob), ob, drift_noise)
            acts.append(pol.to_robot(x0, ob)[:, : a.exec_rows])
        return float(np.abs(acts[1] - acts[0]).mean())

    data = []
    for r in range(start, a.rounds):
        t0 = time.time()
        st = pol.full_state(params)
        new, pair_stats, n_hind = [], [], [0]
        for _ in range(max(1, a.episodes_per_round // a.envs)):
            key, k = jax.random.split(key)
            if teacher is not None:  # frozen base + steering noise; store the successful episodes only
                b = collect(env, pol, pol.state, k, "noise", noise_fn=teacher, **fixed)
                b = subset(b, np.where(b.ep_success)[0])
            elif a.pair:  # test-time: this task only, fresh seeds every round
                top, bot = a.pair.split(",")
                tt = dict(seeds=700000 + (r * 64 + len(pair_stats)) * a.envs + np.arange(a.envs),
                          pairs=[(top, bot)] * a.envs, top_idx=rng.integers(2, size=a.envs))
                full = collect(env, pol, st, k, "ode", **tt)
                pair_stats.append((full.ep_success.mean(), full.ep_stacked.mean()))
                b = subset(full, np.where(full.ep_success)[0])
                if a.hindsight:
                    wrong = np.where(np.asarray(full.ep_stacked, bool) & ~np.asarray(full.ep_success, bool))[0]
                    h = subset(full, wrong)
                    if len(h):
                        h.prompt = [swap_prompt(p) for p in h.prompt]
                        n_hind[0] += len(h)
                        new.append((r, h, discounted_returns(h, a.gamma)))
            else:
                b = collect(env, pol, st, k, "ode", **fixed)
            if a.shape:
                b.reward = shaped_rewards(b, a.gamma, a.shape)
            new.append((r, b, discounted_returns(b, a.gamma)))
            if drift_obs is None and len(b):
                pick = np.linspace(0, len(b) - 1, a.envs).astype(int)
                drift_obs = b.obs_list(pick)
        data = [d for d in data if d[0] > r - a.keep_rounds] + new
        roll_sr = (float(np.mean([s for s, _ in pair_stats])) if a.pair
                   else float(np.mean([b.ep_success.mean() for _, b, _ in new])))
        t_roll = time.time() - t0

        if sum(len(b) for _, b, _ in data) == 0:
            log(dict(round=r, rollout_success=roll_sr, skipped="no stored decisions (no teacher successes yet)"))
            continue
        feat = np.concatenate([b.feat for _, b, _ in data])
        state = np.concatenate([b.state for _, b, _ in data])
        G = np.concatenate([g for _, _, g in data])
        succ = np.concatenate([b.ep_success[b.world] for _, b, _ in data])
        if teacher is not None or a.pair:  # every stored decision is from a success (or hindsight), uniform weights
            w, A, vl = np.ones(len(G)), np.zeros(len(G)), 0.0
        else:
            vparams = vnet.init(jax.random.key(r), feat[:1], state[:1])
            vs = vopt.init(vparams)
            for _ in range(a.vf_epochs):
                perm = rng.permutation(len(G))
                for i in range(0, len(perm), 256):
                    j = perm[i:i + 256]
                    vparams, vs, vl = v_step(vparams, vs, feat[j], state[j], G[j])
            V = np.concatenate([np.asarray(v_apply(vparams, feat[i:i + 1024], state[i:i + 1024]))
                                for i in range(0, len(G), 1024)])
            A = G - V
            As = (A - A.mean()) / (A.std() + 1e-6)
            w = np.minimum(np.exp(As / a.beta), a.w_max)
        if a.success_only and teacher is None and not a.pair:
            w = w * succ
        p = w / w.sum()

        offs = np.cumsum([0] + [len(b) for _, b, _ in data])
        rl, dl = [], []
        for s in range(a.bc_steps):
            key, k = jax.random.split(key)
            if demos is not None and rng.random() < a.demo_frac:
                obs, act = next(demos)
                params, opt_state, l = demo_step(params, pol.frozen_state, opt_state, obs, act, k)
                dl.append(float(l))
                continue
            idx = rng.choice(len(G), a.mb, p=p)
            obs_list, acts = [], []
            for i in idx:
                bi = int(np.searchsorted(offs, i, side="right") - 1)
                b = data[bi][1]
                row = i - offs[bi]
                obs_list += b.obs_list([row])
                x = b.x0[row].copy()
                x[..., 7:] = 0.0
                acts.append(x)
            params, opt_state, l = roll_step(params, pol.frozen_state, opt_state, pol.prepare(obs_list),
                                             jnp.asarray(np.stack(acts)), k)
            rl.append(float(l))
        sr, ln = evaluate(params)
        extra = (dict(task=a.pair, rollout_stacked=float(np.mean([s for _, s in pair_stats])),
                      hindsight_decisions=n_hind[0]) if a.pair else {})
        log(dict(round=r, rollout_success=roll_sr, **extra,
                 max_phi=float(np.mean([b.ep_max_phi.mean() for _, b, _ in new])), eval_success=sr, eval_length=ln, dataset=len(G),
                 action_drift_rad=drift(params), w_succ_share=float((w * succ).sum() / w.sum()),
                 vf_loss=float(vl), adv_std=float(A.std()), w_eff_frac=float((w.sum() ** 2 / (w ** 2).sum()) / len(w)),
                 roll_loss=float(np.mean(rl)) if rl else None, demo_loss=float(np.mean(dl)) if dl else None,
                 rollout_s=round(t_roll), total_s=round(time.time() - t0)))
        if not a.pair:  # test-time runs keep no checkpoints (the curve is the result; ~1.7 GB each)
            save(params, opt_state, r, "latest.pkl")
        if sr is not None and sr > best:
            best = sr
            save(params, opt_state, r, "best.pkl")


if __name__ == "__main__":
    main()

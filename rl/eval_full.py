"""Full 816-episode color eval (the diverse/eval_colored.py plan) for the base or any RL result, in-process.

Same episodes (seed, color pair, prompt, which cube is on top), same protocol (replan every 5 rows, each row held 5
control steps, 2500-step limit unless --max-steps, 1.3x start coverage) as diverse/eval_colored.py, but batched
through rl/pi05_rl.py + rl/color_env.py, so it also evaluates a DSRL actor (which is not an openpi checkpoint).
Results append to OUT/results.jsonl in eval_colored's format; SUMMARY.md / summary.json via its summary().

    python eval_full.py --out DIR --policy base                                   # the expert itself
    python eval_full.py --out DIR --policy grpo_v2b --params RUN/ckpt/best.pkl    # PPO / GRPO / AWBC weights
    python eval_full.py --out DIR --policy dsrl_v2 --dsrl RUN/ckpt/best.pkl [--dsrl-mean]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diverse"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--ckpt", default=os.environ.get("RLFT_ROOT", "") +
                    "/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999")
    ap.add_argument("--params", help="pg.py / awbc.py pickle with the trainable action-expert params")
    ap.add_argument("--dsrl", help="dsrl.py pickle with the actor")
    ap.add_argument("--dsrl-mean", action="store_true", help="DSRL: use the actor mean instead of sampling")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N episodes of the plan")
    ap.add_argument("--eval-seed", type=int, default=0, help="0 = original plan; k>0 = fresh env seeds/top draws/sampling")
    ap.add_argument("--groups", default="", help="comma list of plan groups to run (id,swap,never,ood); default all")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="test-time: scale of the initial flow noise")
    ap.add_argument("--replan-rows", type=int, default=5, help="test-time: rows executed per decision")
    ap.add_argument("--hold", type=int, default=5, help="test-time: control steps each row is held")
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from eval_colored import plan, summary
    from pi05_rl import Pi05RL
    from rollout import collect

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol = Pi05RL(a.ckpt)
    state = pol.state
    if a.params:
        blob = pickle.load(open(a.params, "rb"))
        state = pol.full_state(jax.tree.map(jnp.asarray, blob["params"]))
        print(f"loaded RL params from {a.params} (iter/round {blob.get('iter', blob.get('round'))})", flush=True)
    noise_fn = None
    if a.dsrl:
        from dsrl import nets

        blob = pickle.load(open(a.dsrl, "rb"))
        actor, _ = nets(pol.H * 7)
        ap_ = jax.tree.map(jnp.asarray, blob["actor"])
        f_mean = jax.jit(lambda f, s: jnp.clip(actor.apply(ap_, f, s)[0], -3.0, 3.0))

        @jax.jit
        def f_sample(f, s, k):
            mu, ls = actor.apply(ap_, f, s)
            return jnp.clip(mu + jnp.exp(ls) * jax.random.normal(k, mu.shape), -3.0, 3.0)

        kk = [jax.random.key(4242 + 1000 * a.eval_seed)]

        def noise_fn(f, s):
            if a.dsrl_mean:
                return np.asarray(f_mean(f, s)).reshape(-1, pol.H, 7)
            kk[0], k = jax.random.split(kk[0])
            return np.asarray(f_sample(f, s, k)).reshape(-1, pol.H, 7)
        print(f"loaded DSRL actor from {a.dsrl} (iter {blob.get('iter')}), mean={a.dsrl_mean}", flush=True)

    eps = plan(eval_seed=a.eval_seed)
    if a.groups:
        eps = [e for e in eps if e["group"] in a.groups.split(",")]
    if a.limit:
        eps = eps[: a.limit]
    done = set()
    if (out / "results.jsonl").exists():
        done = {json.loads(l)["episode"] for l in open(out / "results.jsonl") if f'"policy": "{a.policy}"' in l}
    eps = [e for e in eps if e["episode"] not in done]
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=0, rows_per_step=a.replan_rows, hold=a.hold)
    t0 = time.time()
    for i in range(0, len(eps), a.envs):
        chunk = eps[i:i + a.envs]
        pad = a.envs - len(chunk)
        batch_eps = chunk + [chunk[-1]] * pad  # the env batch is fixed-size; padded worlds are discarded
        b = collect(env, pol, state, jax.random.key(777 + 1_000_000 * a.eval_seed + i), "noise" if noise_fn else "ode", noise_fn=noise_fn,
                    noise_scale=a.noise_scale,
                    seeds=[e["seed"] for e in batch_eps], pairs=[(e["top_color"], e["bottom_color"]) for e in batch_eps],
                    top_idx=[e["top"] for e in batch_eps])
        with open(out / "results.jsonl", "a") as f:
            for w, e in enumerate(chunk):
                rec = dict(policy=a.policy, **{k: e[k] for k in ("episode", "group", "top_color", "bottom_color",
                                                                 "prompt", "seed", "top")},
                           stacked=bool(b.ep_stacked[w]), order_ok=bool(b.ep_success[w]),
                           success=bool(b.ep_success[w]), steps=int(b.ep_length[w]), max_steps=a.max_steps,
                           params=a.params or a.dsrl, noise_scale=a.noise_scale, replan_rows=a.replan_rows,
                           hold=a.hold)
                f.write(json.dumps(rec) + "\n")
        print(f"{i + len(chunk)}/{len(eps)} episodes, batch success {b.ep_success[:len(chunk)].mean():.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)
    summary(str(out), a.policy)


if __name__ == "__main__":
    main()

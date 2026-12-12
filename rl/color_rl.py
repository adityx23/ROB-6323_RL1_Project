"""Train and evaluate RL methods on the diverse colored cube-stacking pi0.5 (methods: rl/color_methods.py).

    # train (resumes from RUN/resume.pkl); one iteration = one batch of --num-envs full episodes
    python rl/color_rl.py train --method grpo --ckpt $CK --run $RLFT_ROOT/runs/color_rl/grpo [--iters 200 ...]
    # evaluate on diverse/eval_colored.py's plan (816 episodes: id / swap / never / ood), batched in-process
    python rl/color_rl.py eval --ckpt $CK --out $OUT --policy-name base                       # the checkpoint itself
    python rl/color_rl.py eval --ckpt $CK --out $OUT --policy-name grpo --params $RUN/policy_latest.pkl
    python rl/color_rl.py eval --ckpt $CK --out $OUT --policy-name dsrl --agent  $RUN/policy_latest.pkl
    python diverse/eval_colored.py summary $OUT                                               # tables per policy

Training episodes: training color pairs (env.sample_pairs), random cube order, seeds >= 1e6 (never an eval seed;
the eval plan uses 20000 + episode). In-loop eval every --eval-every iterations on rollout.eval_set (fixed
training-pair episodes, seeds 900000+), deterministic policy.
Logs: RUN/train.jsonl, RUN/eval.jsonl; policies: RUN/policy_latest.pkl and RUN/policy_it<k>.pkl at each eval.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
import pathlib
import pickle
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "diverse"))


def load(a):
    from color_env import ColoredStackEnv
    from pi05_rl import Pi05RL

    pol = Pi05RL(a.ckpt, num_steps=a.flow_steps)
    env = ColoredStackEnv(num_envs=a.num_envs, max_steps=a.max_steps, rows_per_step=a.replan, seed=a.seed)
    return pol, env


def run_batch(env, pol, key, kwargs, **episodes):
    import rollout

    kw = dict(kwargs)
    state = kw.pop("state", pol.state)
    return rollout.collect(env, pol, state, key, **kw, **episodes)


# -------------------------------------------------------------------------------------------------------- train
def train(a, pol=None, env=None):
    import jax

    import rollout
    from color_methods import METHODS

    run = pathlib.Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    if pol is None:
        pol, env = load(a)
    m = METHODS[a.method](pol, env, a)
    start, key = 0, jax.random.key(a.seed)
    rng = np.random.default_rng(a.seed)
    if (run / "resume.pkl").exists():
        with open(run / "resume.pkl", "rb") as f:
            d = pickle.load(f)
        m.load_state_dict(d["method"])
        start, rng = d["it"], d["rng"]
        key = jax.random.fold_in(key, start)
        print(f"resumed {a.method} at iteration {start}", flush=True)
    else:
        (run / "config.json").write_text(json.dumps(vars(a), indent=1, default=str))
    ev = rollout.eval_set(env)
    t_start = time.time()
    for it in range(start, a.iters):
        key, k = jax.random.split(key)
        seeds = rng.integers(1_000_000, 2**31 - 1, size=env.n)
        t0 = time.time()
        b = m.collect(k, seeds=seeds, pairs=env.sample_pairs(), top_idx=rng.integers(2, size=env.n))
        t1 = time.time()
        info = m.update(b)
        log = dict(it=it + 1, success=float(b.ep_success.mean()), stacked=float(b.ep_stacked.mean()),
                   length=float(b.ep_length.mean()), max_phi=float(b.ep_max_phi.mean()), decisions=len(b),
                   collect_s=round(t1 - t0), update_s=round(time.time() - t1),
                   elapsed_s=round(time.time() - t_start), **info)
        with open(run / "train.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        print(json.dumps(log), flush=True)
        last = it + 1 == a.iters
        if (it + 1) % a.eval_every == 0 or last:
            key, k = jax.random.split(key)
            eb = run_batch(env, pol, k, m.eval_kwargs(), **ev)
            rec = dict(it=it + 1, success=float(eb.ep_success.mean()), stacked=float(eb.ep_stacked.mean()),
                       episodes=env.n)
            with open(run / "eval.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("eval", json.dumps(rec), flush=True)
            m.export(run / f"policy_it{it + 1}.pkl")
        if (it + 1) % a.save_every == 0 or last:
            m.export(run / "policy_latest.pkl")
            tmp = run / "resume.pkl.tmp"
            with open(tmp, "wb") as f:
                pickle.dump({"it": it + 1, "rng": rng, "method": m.state_dict()}, f)
            os.replace(tmp, run / "resume.pkl")


# --------------------------------------------------------------------------------------------------------- eval
def evaluate(a, pol=None, env=None):
    import jax

    import eval_colored
    from color_methods import DSRL, load_expert_params

    if pol is None:
        pol, env = load(a)
    kwargs = dict(mode="ode")
    if a.params:
        kwargs["state"] = load_expert_params(pol, a.params)
    if a.agent:
        agent = DSRL.load(a.agent, seed=a.seed)
        H = pol.H

        def noise_fn(feat, states):
            s = np.concatenate([feat, states], 1).astype(np.float32)
            return agent.act(s, deterministic=a.agent_mean).reshape(len(s), H, 7)

        kwargs.update(mode="noise", noise_fn=noise_fn)
    groups = set(a.groups.split(","))
    eps = [e for e in eval_colored.plan() if e["group"] in groups and e["episode"] % a.nshards == a.shard]
    if a.limit:
        eps = eps[:: max(1, len(eps) // a.limit)][: a.limit]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "results.jsonl").exists():
        done = {json.loads(l)["episode"] for l in open(out / "results.jsonl")
                if json.loads(l)["policy"] == a.policy_name}
    eps = [e for e in eps if e["episode"] not in done]
    key = jax.random.key(a.seed)
    n = env.n
    t_start = time.time()
    for i in range(0, len(eps), n):
        chunk = eps[i:i + n]
        padded = chunk + [chunk[0]] * (n - len(chunk))
        key, k = jax.random.split(key)
        b = run_batch(env, pol, k, kwargs, seeds=np.array([e["seed"] for e in padded]),
                      pairs=[(e["top_color"], e["bottom_color"]) for e in padded],
                      top_idx=np.array([e["top"] for e in padded]))
        with open(out / "results.jsonl", "a") as f:
            for w, e in enumerate(chunk):
                f.write(json.dumps(dict(
                    policy=a.policy_name, **{x: e[x] for x in ("episode", "group", "top_color", "bottom_color",
                                                                "prompt", "seed", "top")},
                    stacked=bool(b.ep_stacked[w]), order_ok=bool(b.ep_success[w]),  # success = stacked & order
                    success=bool(b.ep_success[w]), steps=int(b.ep_length[w]),
                    coverage=1.3, replan_rows=a.replan, max_steps=a.max_steps)) + "\n")
        print(f"{a.policy_name}: {i + len(chunk)}/{len(eps)} episodes, batch success "
              f"{b.ep_success[:len(chunk)].mean():.3f} ({time.time() - t_start:.0f}s)", flush=True)
    eval_colored.summary(out, a.policy_name)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t, e = sp.add_parser("train"), sp.add_parser("eval")
    for p in (t, e):
        p.add_argument("--ckpt", required=True, help="diverse pi0.5 checkpoint dir, e.g. .../14999")
        p.add_argument("--num-envs", type=int, default=32)
        p.add_argument("--max-steps", type=int, default=2500)
        p.add_argument("--replan", type=int, default=5, help="chunk rows executed per decision")
        p.add_argument("--flow-steps", type=int, default=10)
        p.add_argument("--seed", type=int, default=0)
    t.add_argument("--method", required=True, choices=["dsrl", "awbc", "ppo", "grpo"])
    t.add_argument("--run", required=True)
    t.add_argument("--iters", type=int, default=200)
    t.add_argument("--eval-every", type=int, default=10)
    t.add_argument("--save-every", type=int, default=2)
    t.add_argument("--gamma", type=float, default=0.99, help="per decision (25 control steps)")
    t.add_argument("--shaping", type=float, default=0.0, help="progress-potential shaping coefficient (0 = sparse)")
    t.add_argument("--wrong-penalty", type=float, default=0.0, help="reward -p for a wrong-order stack")
    t.add_argument("--time-penalty", type=float, default=0.0, help="reward -k per decision (25 control steps)")
    t.add_argument("--milestone", type=float, default=0.0, help="reward +m per progress milestone (lift, over)")
    # policy-gradient / BC methods (train the action expert)
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--minibatch", type=int, default=16)
    t.add_argument("--sde-a", type=float, default=0.5, help="Flow-GRPO SDE noise level (ppo, grpo)")
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--steps-per-decision", type=int, default=2, help="denoising steps scored per decision")
    t.add_argument("--pg-samples", type=int, default=2048, help="max (decision, step) samples per iteration")
    t.add_argument("--target-kl", type=float, default=0.05)
    t.add_argument("--lam", type=float, default=0.95, help="GAE lambda (ppo)")
    t.add_argument("--group", type=int, default=8, help="worlds per group (grpo); must divide --num-envs")
    t.add_argument("--beta", type=float, default=1.0, help="AWBC temperature (on standardized advantages)")
    t.add_argument("--w-max", type=float, default=20.0)
    t.add_argument("--bc-steps", type=int, default=100)
    t.add_argument("--keep-iters", type=int, default=2, help="AWBC: iterations of rollouts kept")
    t.add_argument("--sample-by-weight", action="store_true", help="AWBC: resample by weight instead of weighting")
    # dsrl
    t.add_argument("--dsrl-mode", choices=["kl", "sac"], default="kl",
                   help="kl: actor starts as the base + KL to N(0,I) (RL_all_AP's working DSRL); sac: tanh SAC")
    t.add_argument("--warmup-iters", type=int, default=1, help="iterations with base noise and no updates (obs stats)")
    t.add_argument("--actor-warmup", type=int, default=3, help="then iterations of critic-only updates")
    t.add_argument("--beta-kl", type=float, default=0.05, help="kl mode: KL(actor || N(0,I)) weight per noise dim")
    t.add_argument("--actor-lr", type=float, default=1e-4, help="kl mode")
    t.add_argument("--utd", type=float, default=0.5, help="gradient updates per new decision")
    t.add_argument("--buffer", type=int, default=100_000)
    t.add_argument("--noise-scale", type=float, default=1.5)
    t.add_argument("--hidden", type=int, nargs="+", default=[512, 512, 512])
    t.add_argument("--lr-critic", type=float, default=3e-4)
    t.add_argument("--init-alpha", type=float, default=0.01, help="sac mode: entropy weight at start (auto-tuned)")
    t.add_argument("--batch-size", type=int, default=256)
    e.add_argument("--out", required=True)
    e.add_argument("--policy-name", required=True)
    e.add_argument("--params", help="exported action expert (awbc / ppo / grpo policy_*.pkl)")
    e.add_argument("--agent", help="exported DSRL agent (dsrl policy_*.pkl)")
    e.add_argument("--agent-mean", action="store_true", help="DSRL: actor mean instead of sampled noise")
    e.add_argument("--groups", default="id,swap,never,ood")
    e.add_argument("--shard", type=int, default=0)
    e.add_argument("--nshards", type=int, default=1)
    e.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        if a.method == "grpo":
            assert a.num_envs % a.group == 0, "--group must divide --num-envs"
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()

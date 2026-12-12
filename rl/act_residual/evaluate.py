"""Evaluate ACT-120k with and without a PPO residual on the `id` episodes of diverse/eval_colored.py's plan.

ACT knows only its 12 training prompts (one-hot task input), so only the `id` group applies: 12 trained pairs x 20
= 240 episodes, with the same seeds, pairs and cube order as the `id` rows of the pi0.5 / DSRL color eval. Episodes
run batched in rl/act_residual/color_env.py (upstream OCBench adapter, as the residual is trained). Rows go to
OUT/results.jsonl in eval_colored's format, so `diverse/eval_colored.py summary OUT` tables them next to the other
policies. Episodes already in results.jsonl for the same policy name are skipped (a rerun finishes a shard).

    python evaluate.py run --checkpoint ACT_DIR --out OUT --name act120k [--shard k --nshards K]
    python evaluate.py run --checkpoint ACT_DIR --out OUT --name res_base --residual RUN/residual_final.pt
    python evaluate.py compare OUT act120k res_base      # paired: same episodes, exact McNemar test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_residual(path, device):
    import torch

    from act_residual_ppo import PPOConfig, ResidualActorCritic

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    raw_cfg = dict(bundle["ppo_config"])
    raw_cfg["residual_scale"] = tuple(raw_cfg["residual_scale"])
    model = ResidualActorCritic(PPOConfig(**raw_cfg), device)
    model.load_state_dict(bundle["actor_critic"])
    return model.eval(), int(bundle.get("update", -1))


def run_batch(env, base, model, eps):
    """Run one batch of episodes to the end; returns (success, stacked, length) arrays for the batch."""
    import torch

    from act_residual_ppo import apply_residual, make_actor_observation

    n = env.n
    padded = eps + [eps[0]] * (n - len(eps))
    obs = env.reset(seeds=np.array([e["seed"] for e in padded], np.uint32),
                    pairs=[(e["top_color"], e["bottom_color"]) for e in padded],
                    top_idx=np.array([e["top"] for e in padded]))
    info = None
    with torch.inference_mode():
        while obs is not None:
            features, chunks = base.predict(obs)
            if model is not None:
                states = torch.as_tensor(np.stack([o["observation/state"] for o in obs]), device=base.device)
                residual, _raw, _logp, _value = model.act(
                    make_actor_observation(features, states, chunks[:, 0, :7]), deterministic=True)
                chunks = apply_residual(chunks, residual, rows=env.C)
            obs, _reward, _done, info = env.step(chunks.cpu().numpy())
    return info["success"], info["stacked"], info["length"]


def cmd_run(a):
    import torch

    from act_residual_ppo import FrozenACT120k
    from color_env import ColoredStackEnv  # puts diverse/ on sys.path
    import eval_colored

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = [e for e in eval_colored.plan() if e["group"] == "id" and e["episode"] % a.nshards == a.shard]
    if a.limit:
        eps = eps[:: max(1, len(eps) // a.limit)][: a.limit]
    done = set()
    if (out / "results.jsonl").exists():
        for line in open(out / "results.jsonl"):
            r = json.loads(line)
            if r["policy"] == a.name:
                done.add(r["episode"])
    eps = [e for e in eps if e["episode"] not in done]
    print(f"{a.name}: {len(eps)} episodes to run (shard {a.shard}/{a.nshards}, {len(done)} already done)", flush=True)
    if not eps:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = FrozenACT120k(a.checkpoint, device)
    model, upd = (None, None) if not a.residual else load_residual(a.residual, device)
    if model is not None:
        print(f"residual {a.residual} (update {upd})", flush=True)
    env = ColoredStackEnv(num_envs=min(a.num_envs, len(eps)), coverage=1.3, max_steps=a.max_steps,
                          rows_per_step=a.replan, seed=0)
    t0 = time.time()
    for i in range(0, len(eps), env.n):
        batch = eps[i:i + env.n]
        success, stacked, length = run_batch(env, base, model, batch)
        with open(out / "results.jsonl", "a") as f:
            for w, e in enumerate(batch):
                f.write(json.dumps(dict(
                    policy=a.name, **{x: e[x] for x in ("episode", "group", "top_color", "bottom_color", "prompt",
                                                        "seed", "top")},
                    stacked=bool(stacked[w]), order_ok=bool(success[w]), success=bool(success[w]),
                    steps=int(length[w]), coverage=1.3, replan_rows=a.replan, max_steps=a.max_steps,
                    base_checkpoint=str(a.checkpoint), residual=str(a.residual) if a.residual else None,
                    residual_update=upd)) + "\n")
        print(f"{a.name}: {i + len(batch)}/{len(eps)} episodes, batch success {np.mean(success[:len(batch)]):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def cmd_compare(a):
    rows = [json.loads(line) for line in open(pathlib.Path(a.out) / "results.jsonl")]
    res = {name: {r["episode"]: bool(r["success"]) for r in rows if r["policy"] == name} for name in (a.a, a.b)}
    common = sorted(set(res[a.a]) & set(res[a.b]))
    if not common:
        sys.exit(f"no episodes evaluated for both {a.a} and {a.b}")
    sa = np.array([res[a.a][e] for e in common])
    sb = np.array([res[a.b][e] for e in common])
    only_a, only_b = int((sa & ~sb).sum()), int((~sa & sb).sum())
    k, m = min(only_a, only_b), only_a + only_b
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    print(f"{len(common)} paired episodes")
    print(f"  {a.a}: {sa.mean():.1%} success   {a.b}: {sb.mean():.1%} success   difference {sb.mean() - sa.mean():+.1%}")
    print(f"  only {a.a} succeeds: {only_a}   only {a.b} succeeds: {only_b}   both: {int((sa & sb).sum())}")
    print(f"  exact McNemar two-sided p = {p:.3g}" + ("  (significant at 0.05)" if p < 0.05 else ""))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--checkpoint", required=True, help="ACT-120k run dir (meta.json, progress.json, policy/)")
    r.add_argument("--residual", help="residual .pt from train.py (omit to evaluate ACT alone)")
    r.add_argument("--name", required=True, help="policy name in results.jsonl")
    r.add_argument("--out", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--num-envs", type=int, default=30)
    r.add_argument("--max-steps", type=int, default=2500)
    r.add_argument("--replan", type=int, default=5, help="chunk rows executed per decision")
    r.add_argument("--limit", type=int, default=0, help="smoke test: only this many episodes of the shard")
    c = sp.add_parser("compare")
    c.add_argument("out")
    c.add_argument("a", help="policy name, e.g. the ACT-only baseline")
    c.add_argument("b", help="policy name, e.g. a residual")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    main()

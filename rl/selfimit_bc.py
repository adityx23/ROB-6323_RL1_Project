"""Filtered self-imitation (iterated success-only BC; --hindsight adds relabeled wrong-order stacks) on an ACT / Diffusion Policy base: the no-value-function floor.

Each iteration: 64 episodes with the policy as it acts at test time (ACT deterministic z = 0, DP sampled noise);
the decisions of successful episodes (observation, executed chunk) enter a FIFO success buffer; the policy is then
fine-tuned with its own BC loss on that buffer, mixed with --demo-frac original demos. Fine-tuning settings match
critic_rl.py --mode parl (300 steps x 32 per iteration, lr 1e-5, 25% demos), so PA-RL vs this isolates the
critic's choice of targets. Training rollouts are on-policy, so `success` is also the learning curve.

    python selfimit_bc.py --base RUNS/diverse/bc/act_200k --out RUNS/rl/sil_act
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=20000, help="max stored success decisions (FIFO)")
    ap.add_argument("--sl-steps", type=int, default=300)
    ap.add_argument("--sl-lr", type=float, default=1e-5)
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--demo-frac", type=float, default=0.25)
    ap.add_argument("--hindsight", action="store_true",
                    help="also keep wrong-order stacks, relabeled with the swapped prompt (they achieved that one)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--pair", help="test-time mode: TOP,BOTTOM colors of one task; every round collects --envs fresh "
                                   "episodes of that task only (the curve), no separate eval")
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from bc_policy import PROMPT_RE, BCPolicy
    from color_env import ColoredStackEnv
    from critic_rl import demo_iter
    from rollout import eval_set
    from rollout_bc import collect_bc, obs_from_records

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = BCPolicy(a.base)
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    dev = pol.dev
    opt = torch.optim.Adam(pol.policy.parameters(), lr=a.sl_lr)
    demos = demo_iter(pol.T, a.mb, a.seed) if a.demo_frac > 0 else None

    def decide(b, feat):
        return pol.sample(b, 1)[:, 0], {}

    obs_buf, tgt_buf = [], []

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate():
        return float(collect_bc(env, pol, decide, **ev).ep_success.mean())

    def rollout_with_chunks(it):
        """collect_bc records only the executed rows; keep the whole chunk for the BC target."""
        def dec(b, feat):
            c = pol.sample(b, 1)[:, 0]
            return c, {"chunk": c}
        kw = {}
        if a.pair:
            top, bot = a.pair.split(",")
            kw = dict(seeds=700000 + it * a.envs + np.arange(a.envs), pairs=[(top, bot)] * a.envs,
                      top_idx=rng.integers(2, size=a.envs))
        return collect_bc(env, pol, dec, keep_images=True, **kw)

    best = -1.0
    if a.pair:
        a.eval_every = 10 ** 9
    else:
        log(dict(iter=-1, eval_success=evaluate()))
    for it in range(a.iters):
        t0 = time.time()
        bt = rollout_with_chunks(it)
        ok = np.where(bt.ep_success[bt.world])[0]
        obs_buf += obs_from_records(bt, ok)
        tgt_buf += [bt.chunk[i] for i in ok]
        n_hs = 0
        if a.hindsight:  # stacked in the wrong order = the swapped prompt was done correctly
            wrong = np.where((np.asarray(bt.ep_stacked, bool) & ~np.asarray(bt.ep_success, bool))[bt.world])[0]
            for o in obs_from_records(bt, wrong):
                m = PROMPT_RE.fullmatch(str(o["prompt"]).strip())
                o["prompt"] = f"stack the {m.group(2)} cube on top of the {m.group(1)} cube"
                obs_buf.append(o)
            tgt_buf += [bt.chunk[i] for i in wrong]
            n_hs = len(wrong)
        obs_buf, tgt_buf = obs_buf[-a.buffer:], tgt_buf[-a.buffer:]
        rec = dict(iter=it, task=a.pair, success=float(bt.ep_success.mean()), stacked=float(bt.ep_stacked.mean()),
                   max_phi=float(bt.ep_max_phi.mean()), new_success_decisions=len(ok), hindsight_decisions=n_hs,
                   wrong_order=float((np.asarray(bt.ep_stacked, bool) & ~np.asarray(bt.ep_success, bool)).mean()), buffer=len(obs_buf),
                   rollout_s=round(bt.seconds))
        if obs_buf:
            pol.policy.train()
            ls, dls = [], []
            for _ in range(a.sl_steps):
                is_demo = demos is not None and rng.random() < a.demo_frac
                if is_demo:
                    b, tgt = next(demos)
                else:
                    j = rng.choice(len(obs_buf), min(a.mb, len(obs_buf)), replace=False)
                    b = pol.prep([obs_buf[k] for k in j])
                    tgt = torch.as_tensor(np.stack([tgt_buf[k] for k in j]), device=dev)
                loss = pol.sl_loss(b, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.policy.parameters(), 1.0)
                opt.step()
                (dls if is_demo else ls).append(float(loss))
            pol.policy.eval()
            rec.update(sl_loss=float(np.mean(ls)) if ls else None, demo_loss=float(np.mean(dls)) if dls else None)
        rec["total_s"] = round(time.time() - t0)
        if (it + 1) % a.eval_every == 0:
            rec["eval_success"] = evaluate()
        log(rec)
        pol.save(out / "ckpt" / "policy_latest")
        if rec.get("eval_success", -1) > best:
            best = rec["eval_success"]
            pol.save(out / "ckpt" / "policy_best")


if __name__ == "__main__":
    main()

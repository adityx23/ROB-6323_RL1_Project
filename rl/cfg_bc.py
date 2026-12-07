"""Outcome-conditioned guidance (CFGRL, Frans et al. 2025; cf. pi*0.6 RECAP) on an ACT / Diffusion Policy base: the
method that learns from failures as well as successes.

The policy gets an outcome flag as a 7th conditioning input (rl/bc_policy.BCPolicy.enable_outcome_cond: zero-
initialized column, so flag 0 = the base): +1 = from a successful episode, -1 = from a failed one, 0 = unknown.
Each iteration: 64 episodes with the current guided policy; up to --keep-per-iter decisions (all successes up to
half, the rest failures) enter a FIFO buffer labeled with their episode's outcome; the policy is fine-tuned with its
own BC loss on (observation + flag, executed chunk), demos mixed in at --demo-frac with flag +1, and every label
dropped to 0 with prob --drop (learns the unconditional policy too). Fine-tuning settings match PA-RL and filtered
self-imitation (300 x 32 per iteration, lr 1e-5, 25% demos).
Acting: a = a(flag 0) + w * (a(flag +1) - a(flag 0)) (DP: on the predicted noise at every DDIM step, i.e.
classifier-free guidance; ACT: on the output chunk), w = --w. w > 1 extrapolates away from the unconditional
behavior, which mixes in the failures, toward the successful one. Evals report w = --w and w = 1.

    python cfg_bc.py --base RUNS/diverse/bc/act_200k --out RUNS/rl/cfg_act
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
    ap.add_argument("--w", type=float, default=2.0, help="guidance weight used to act and in the main eval")
    ap.add_argument("--drop", type=float, default=0.2, help="label dropout (flag -> 0)")
    ap.add_argument("--keep-per-iter", type=int, default=2000)
    ap.add_argument("--buffer", type=int, default=20000)
    ap.add_argument("--sl-steps", type=int, default=300)
    ap.add_argument("--sl-lr", type=float, default=1e-5)
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--demo-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from bc_policy import BCPolicy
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
    pol.enable_outcome_cond()
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    dev = pol.dev
    opt = torch.optim.Adam(pol.policy.parameters(), lr=a.sl_lr)
    demos = demo_iter(pol.T, a.mb, a.seed) if a.demo_frac > 0 else None

    def make_decide(w, keep=False):
        def decide(b, feat):
            c = pol.sample_guided(b, w)
            return c, ({"chunk": c} if keep else {})
        return decide

    obs_buf, tgt_buf, lab_buf = [], [], []

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate(w):
        return float(collect_bc(env, pol, make_decide(w), **ev).ep_success.mean())

    def save(it, name):
        d = out / "ckpt" / f"policy_{name}"
        pol.save(d)
        json.dump(dict(iter=it, w=a.w), open(d / "cfg.json", "w"))

    best = -1.0
    log(dict(iter=-1, eval_success=evaluate(a.w)))  # flag column untrained: guidance is a no-op, this is the base
    for it in range(a.iters):
        t0 = time.time()
        bt = collect_bc(env, pol, make_decide(a.w, keep=True), keep_images=True)
        succ = np.asarray(bt.ep_success, bool)[bt.world]
        si, fi = np.where(succ)[0], np.where(~succ)[0]
        ns = min(len(si), a.keep_per_iter // 2)
        nf = min(len(fi), a.keep_per_iter - ns)
        pick = np.concatenate([rng.choice(si, ns, replace=False), rng.choice(fi, nf, replace=False)]).astype(int)
        obs_buf += obs_from_records(bt, pick)
        tgt_buf += [bt.chunk[i] for i in pick]
        lab_buf += [1.0 if succ[i] else -1.0 for i in pick]
        obs_buf, tgt_buf, lab_buf = obs_buf[-a.buffer:], tgt_buf[-a.buffer:], lab_buf[-a.buffer:]
        pol.policy.train()
        ls, dls = [], []
        for _ in range(a.sl_steps):
            if demos is not None and rng.random() < a.demo_frac:
                b, tgt = next(demos)
                flag = torch.where(torch.rand(len(tgt), device=dev) < a.drop, 0.0, 1.0)
                b["observation.environment_state"] = torch.cat([b["observation.environment_state"], flag[:, None]], 1)
                is_demo = True
            else:
                j = rng.choice(len(obs_buf), min(a.mb, len(obs_buf)), replace=False)
                lab = np.array([lab_buf[k] for k in j], np.float32)
                lab[rng.random(len(j)) < a.drop] = 0.0
                b = pol.prep([obs_buf[k] for k in j], flags=lab)
                tgt = torch.as_tensor(np.stack([tgt_buf[k] for k in j]), device=dev)
                is_demo = False
            loss = pol.sl_loss(b, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.policy.parameters(), 1.0)
            opt.step()
            (dls if is_demo else ls).append(float(loss))
        pol.policy.eval()
        rec = dict(iter=it, success=float(bt.ep_success.mean()), stacked=float(bt.ep_stacked.mean()),
                   max_phi=float(bt.ep_max_phi.mean()), kept_success=int(ns), kept_fail=int(nf), buffer=len(obs_buf),
                   sl_loss=float(np.mean(ls)) if ls else None, demo_loss=float(np.mean(dls)) if dls else None,
                   rollout_s=round(bt.seconds))
        rec["total_s"] = round(time.time() - t0)
        if (it + 1) % a.eval_every == 0:
            rec["eval_success"] = evaluate(a.w)
            rec["eval_success_w1"] = evaluate(1.0)
        log(rec)
        save(it, "latest")
        if rec.get("eval_success", -1) > best:
            best = rec["eval_success"]
            save(it, "best")


if __name__ == "__main__":
    main()

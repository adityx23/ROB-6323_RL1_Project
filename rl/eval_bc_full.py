"""Full 816-episode color eval (diverse/eval_colored.py plan and protocol) of an ACT / DP base and its RL variants,
batched in-process (rl/bc_policy.py + rl/color_env.py).

    python eval_bc_full.py --out DIR --policy act_base      --base RUNS/diverse/bc/act_200k
    python eval_bc_full.py --out DIR --policy act_parl      --base RUNS/rl/parl_act/ckpt/policy_best   # PA-RL
    python eval_bc_full.py --out DIR --policy act_residual  --base RUN --residual RUNS/rl/res_act/ckpt/best.pt
    python eval_bc_full.py --out DIR --policy dp_vgps       --base RUN --critic RUNS/rl/vgps_dp/ckpt/critic_best.pt
Results append to OUT/results.jsonl (eval_colored format; reruns skip episodes already there); SUMMARY.md via
eval_colored.summary.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diverse"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", required=True, help="name in results.jsonl")
    ap.add_argument("--base", required=True, help="bc_train.py run, or a PA-RL policy_* dir")
    ap.add_argument("--residual", help="residual_rl.py checkpoint")
    ap.add_argument("--critic", help="critic_rl.py critic checkpoint: best-of-N selection")
    ap.add_argument("--dsrl", help="dsrl_bc.py checkpoint (noise actor)")
    ap.add_argument("--rppo", help="ppo_bc.py --algo rppo checkpoint (Gaussian residual, evaluated at its mean)")
    ap.add_argument("--w", type=float, default=None, help="cfg_bc policy: guidance weight (default: its own)")
    ap.add_argument("--n", type=int, default=None, help="best-of-N candidates (default: the critic's n_cand)")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-seed", type=int, default=0, help="0 = original plan; k>0 = fresh env seeds/top draws/sampling")
    ap.add_argument("--groups", default="")
    a = ap.parse_args()

    from bc_policy import BCPolicy
    from color_env import ColoredStackEnv
    from eval_colored import plan, summary
    from rollout_bc import collect_bc
    from torch_nets import Normalizer, QEnsemble, mlp

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = a.critic or a.residual or a.dsrl or a.rppo
    blob = torch.load(ck, map_location="cuda") if ck else None
    pol = BCPolicy(a.base, act_noise=blob.get("act_noise", 0.0) if (blob and a.critic) else 0.0)
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=0)
    C, dev = env.C, pol.dev
    dppo_cfg = pathlib.Path(a.base) / "dppo.json"
    cfg_cfg = pathlib.Path(a.base) / "cfg.json"
    if cfg_cfg.exists():  # outcome-guided policy (cfg_bc.py): act with its guidance weight (or --w)
        w = a.w if a.w is not None else json.load(open(cfg_cfg))["w"]

        def decide(b, feat):
            return pol.sample_guided(b, w), {}
    elif dppo_cfg.exists():  # a DPPO-fine-tuned DP: act with the stochastic chain it was trained with
        sigma = json.load(open(dppo_cfg))["sigma"]

        def decide(b, feat):
            return pol.dp_chain(pol.global_cond(b), sigma)[0], {}
    elif a.dsrl:
        from dsrl_bc import NoiseActor
        norm = Normalizer(blob["F"]).to(dev)
        norm.load_state_dict(blob["norm"])
        actor = NoiseActor(blob["F"], blob["W"]).to(dev)
        actor.load_state_dict(blob["actor"])

        def decide(b, feat):
            with torch.no_grad():
                mu, ls = actor(norm(feat))
                w = mu if blob["eval_mode"] == "mean" else mu + ls.exp() * torch.randn_like(mu)
            return pol.sample_from_noise(b, w.clamp(-3, 3)), {}
    elif a.rppo:
        A, F = blob["A"], blob["F"]
        norm = Normalizer(F).to(dev)
        norm.load_state_dict(blob["norm"])
        rm = mlp(F + A, A).to(dev)
        rm.load_state_dict(blob["res_mean"])

        def decide(b, feat):
            base = pol.sample(b, 1)[:, 0]
            N = len(base)
            base_n = pol.norm_rows(base[:, :C]).reshape(N, A)
            with torch.no_grad():
                res = rm(torch.cat([norm(feat), base_n], -1))
            chunk = base.clone()
            chunk[:, :C] = pol.denorm_rows((base_n + res).reshape(N, C, 7))
            return chunk, {}
    elif a.residual:
        A, F = blob["A"], blob["F"]
        norm = Normalizer(F).to(dev)
        norm.load_state_dict(blob["norm"])
        actor = mlp(F + A, A).to(dev)
        actor.load_state_dict(blob["actor"])

        def decide(b, feat):
            base = pol.sample(b, 1)[:, 0]
            N = len(base)
            base_n = pol.norm_rows(base[:, :C]).reshape(N, A)
            with torch.no_grad():
                res = blob["bound"] * torch.tanh(actor(torch.cat([norm(feat), base_n], -1)))
            chunk = base.clone()
            chunk[:, :C] = pol.denorm_rows((base_n + res).reshape(N, C, 7))
            return chunk, {}
    elif a.critic:
        A, F = blob["A"], blob["F"]
        n = a.n or blob["n_cand"]
        norm = Normalizer(F).to(dev)
        norm.load_state_dict(blob["norm"])
        qnet = QEnsemble(F + A).to(dev)
        qnet.load_state_dict(blob["q"])

        def decide(b, feat):
            cands = pol.sample(b, n)
            N = len(cands)
            rows_n = pol.norm_rows(cands[:, :, :C]).reshape(N * n, A)
            with torch.no_grad():
                q = qnet(torch.cat([norm(feat.repeat_interleave(n, 0)), rows_n], -1)).min(0).values.reshape(N, n)
            return cands[torch.arange(N, device=dev), q.argmax(1)], {}
    else:
        def decide(b, feat):
            return pol.sample(b, 1)[:, 0], {}

    eps = plan(eval_seed=a.eval_seed)
    if a.groups:
        eps = [e for e in eps if e["group"] in a.groups.split(",")]
    if a.limit:
        eps = eps[: a.limit]
    done = set()
    if (out / "results.jsonl").exists():
        done = {json.loads(l)["episode"] for l in open(out / "results.jsonl") if f'"policy": "{a.policy}"' in l}
    eps = [e for e in eps if e["episode"] not in done]
    t0 = time.time()
    torch.manual_seed(a.eval_seed)
    for i in range(0, len(eps), a.envs):
        chunk = eps[i:i + a.envs]
        batch_eps = chunk + [chunk[-1]] * (a.envs - len(chunk))
        bt = collect_bc(env, pol, decide, seeds=[e["seed"] for e in batch_eps],
                        pairs=[(e["top_color"], e["bottom_color"]) for e in batch_eps],
                        top_idx=[e["top"] for e in batch_eps])
        with open(out / "results.jsonl", "a") as f:
            for w, e in enumerate(chunk):
                rec = dict(policy=a.policy, **{k: e[k] for k in ("episode", "group", "top_color", "bottom_color",
                                                                 "prompt", "seed", "top")},
                           stacked=bool(bt.ep_stacked[w]), order_ok=bool(bt.ep_success[w]),
                           success=bool(bt.ep_success[w]), steps=int(bt.ep_length[w]), max_steps=a.max_steps,
                           base=a.base, checkpoint=ck)
                f.write(json.dumps(rec) + "\n")
        print(f"{i + len(chunk)}/{len(eps)} episodes, batch success {bt.ep_success[:len(chunk)].mean():.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)
    summary(str(out), a.policy)


if __name__ == "__main__":
    main()

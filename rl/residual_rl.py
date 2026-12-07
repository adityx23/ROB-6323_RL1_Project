"""Residual off-policy RL on a frozen ACT / Diffusion Policy base (ResFiT / Policy Decorator style), TD3.

The base (diverse/bc_train.py run, rl/bc_policy.py) proposes a chunk at every decision; a small actor adds a bounded
correction to the C = 5 rows that are executed (C x 7, in the base's normalized action units):
    exec = base_rows + residual,  residual = bound * tanh(.)  (zero-initialized, so the untrained actor IS the base)
The observation stays decision-level (ColoredStackEnv observes every 5 rows), so the residual corrects the executed
rows of each chunk (Policy Decorator) rather than every control step (ResFiT).
Critic: twin Q(x, base_rows, exec_rows) with targets; TD3 updates (target smoothing, delayed actor), sparse success
reward (optionally + potential shaping from color_env.progress, --shape). Controlled exploration (Policy Decorator):
--warmup iterations execute base + Gaussian noise only (critic head start), then actor + noise (--explore).
An L2 penalty on the residual (--res-l2) keeps it small where the critic is indifferent.

    python residual_rl.py --base RUNS/diverse/bc/act_200k --out RUNS/rl/res_act [--iters 150 ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="diverse/bc_train.py run dir (ACT or DP)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--bound", type=float, default=0.5, help="max |residual| per dim, normalized action units")
    ap.add_argument("--explore", type=float, default=0.15, help="exploration noise std, normalized units")
    ap.add_argument("--warmup", type=int, default=3, help="iterations of base + noise only (critic head start)")
    ap.add_argument("--res-l2", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--utd", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--policy-delay", type=int, default=2)
    ap.add_argument("--target-noise", type=float, default=0.1)
    ap.add_argument("--shape", type=float, default=0.0)
    ap.add_argument("--capacity", type=int, default=400000)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from bc_policy import BCPolicy
    from color_env import ColoredStackEnv
    from rollout import eval_set, shaped_rewards, transitions
    from rollout_bc import collect_bc
    from torch_nets import Normalizer, QEnsemble, mlp, polyak

    torch.manual_seed(a.seed)
    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = BCPolicy(a.base)
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    rng = np.random.default_rng(a.seed)
    dev, C = pol.dev, env.C
    A = C * 7

    # dimensions from one observation
    b0 = pol.prep(env.reset())
    F = pol.features(b0).shape[1]
    norm = Normalizer(F).to(dev)
    actor = mlp(F + A, A, zero_last=True).to(dev)
    critic = QEnsemble(F + 2 * A).to(dev)
    actor_t, critic_t = copy.deepcopy(actor), copy.deepcopy(critic)
    aopt = torch.optim.Adam(actor.parameters(), lr=a.actor_lr)
    qopt = torch.optim.Adam(critic.parameters(), lr=a.lr)

    def residual(net, x, base):
        return a.bound * torch.tanh(net(torch.cat([norm(x), base], -1)))

    def make_decide(mode):
        def decide(b, feat):
            norm.fit(feat)
            base = pol.sample(b, 1)[:, 0]  # (N, T, 7) raw
            N = len(base)
            base_n = pol.norm_rows(base[:, :C]).reshape(N, A)
            if mode == "warmup":
                res = torch.zeros_like(base_n)
            else:
                with torch.no_grad():
                    res = residual(actor, feat, base_n)
            if mode != "eval":
                res = res + a.explore * torch.randn_like(res)
            res = res.clamp(-a.bound, a.bound)
            chunk = base.clone()
            chunk[:, :C] = pol.denorm_rows((base_n + res).reshape(N, C, 7))
            return chunk, {"base_n": base_n, "exec_n": base_n + res, "res_abs": res.abs().mean(-1)}
        return decide

    keys = ("x", "base", "exec", "r", "term", "x2", "base2")
    buf = {k: None for k in keys}
    size = ptr = 0

    def add(**kw):
        nonlocal size, ptr
        m = len(kw["r"])
        if buf["x"] is None:
            for k, v in kw.items():
                buf[k] = torch.zeros((a.capacity,) + tuple(v.shape[1:]), dtype=torch.float32, device=dev)
        idx = (ptr + torch.arange(m, device=dev)) % a.capacity
        for k, v in kw.items():
            buf[k][idx] = torch.as_tensor(v, dtype=torch.float32, device=dev)
        ptr, size = (ptr + m) % a.capacity, min(size + m, a.capacity)

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def save(it, name):
        torch.save(dict(iter=it, actor=actor.state_dict(), critic=critic.state_dict(), norm=norm.state_dict(),
                        bound=a.bound, A=A, F=F, base=a.base), out / "ckpt" / name)

    def evaluate():
        bt = collect_bc(env, pol, make_decide("eval"), **ev)
        return float(bt.ep_success.mean())

    best = -1.0
    log(dict(iter=-1, eval_success=evaluate()))
    upd = 0
    for it in range(a.iters):
        t0 = time.time()
        mode = "warmup" if it < a.warmup else "train"
        bt = collect_bc(env, pol, make_decide(mode))
        nxt, term, _ = transitions(bt)
        r = shaped_rewards(bt, a.gamma, a.shape) if a.shape else bt.reward.astype(np.float32)
        add(x=bt.feat, base=bt.base_n, exec=bt.exec_n, r=r, term=term.astype(np.float32), x2=bt.feat[nxt],
            base2=bt.base_n[nxt])
        stats = []
        for _ in range(int(a.utd * len(bt))):
            j = torch.randint(0, size, (a.batch,), device=dev)
            x, base, ex, rr, tm, x2, base2 = (buf[k][j] for k in keys)
            with torch.no_grad():
                a2 = residual(actor_t, x2, base2)
                a2 = (a2 + (a.target_noise * torch.randn_like(a2)).clamp(-0.25, 0.25)).clamp(-a.bound, a.bound)
                y = rr + a.gamma * (1 - tm) * critic_t(torch.cat([norm(x2), base2, base2 + a2], -1)).min(0).values
            q = critic(torch.cat([norm(x), base, ex], -1))
            ql = ((q - y[None]) ** 2).mean()
            qopt.zero_grad(set_to_none=True)
            ql.backward()
            qopt.step()
            m = dict(q_loss=float(ql), q_mean=float(q.mean()))
            upd += 1
            if it >= a.warmup and upd % a.policy_delay == 0:
                res = residual(actor, x, base)
                al = -critic(torch.cat([norm(x), base, base + res], -1))[0].mean() + a.res_l2 * (res ** 2).mean()
                aopt.zero_grad(set_to_none=True)
                al.backward()
                aopt.step()
                polyak(actor_t, actor, a.tau)
                m.update(actor_loss=float(al), res_abs=float(res.abs().mean()))
            polyak(critic_t, critic, a.tau)
            stats.append(m)
        rec = dict(iter=it, mode=mode, success=float(bt.ep_success.mean()), stacked=float(bt.ep_stacked.mean()),
                   max_phi=float(bt.ep_max_phi.mean()), decisions=len(bt), replay=size, rollout_s=round(bt.seconds),
                   total_s=round(time.time() - t0),
                   **{k: float(np.mean([s[k] for s in stats if k in s])) for k in
                      ("q_loss", "q_mean", "actor_loss", "res_abs") if any(k in s for s in stats)})
        if (it + 1) % a.eval_every == 0:
            rec["eval_success"] = evaluate()
        log(rec)
        save(it, "latest.pt")
        if (it + 1) % a.save_every == 0:
            save(it, f"iter_{it}.pt")
        if rec.get("eval_success", -1) > best:
            best = rec["eval_success"]
            save(it, "best.pt")


if __name__ == "__main__":
    main()

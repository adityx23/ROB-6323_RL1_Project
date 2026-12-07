"""DSRL (latent-noise steering) on a frozen ACT / Diffusion Policy base: the rl/dsrl.py v2 recipe (pi0.5) ported to
the BC policies, same defaults, so the three policy classes are compared under one algorithm.

Action = the base's input noise w (rl/bc_policy.BCPolicy.noise_dim):
    ACT  the CVAE latent z (32-d); the base's test-time output is z = 0
    DP   the initial DDIM noise x_T (T x 7); the base samples x_T ~ N(0, I), then denoises deterministically
Actor: Gaussian N(mu(x), std(x)) with zero-initialized output layers (untrained actor = N(0, I) = the base prior),
w clipped to [-3, 3]; loss = beta_kl * KL(N(mu, std) || N(0, I)) (summed over dims) - mean_ens Q(x, w).
Critic: twin Q(x, w) + targets, target r + gamma (1 - terminal) min Q_targ(x', w' ~ actor). Sparse success reward
(+ optional --shape), stacks terminal, timeouts truncated. --actor-warmup critic-only iterations first.
In-loop eval: ACT at w = mu (its base convention z = 0), DP at w ~ N(mu, std) (its base convention: sampled noise);
--eval-mode overrides.

    python dsrl_bc.py --base RUNS/diverse/bc/diffusion --out RUNS/rl/dsrl_dp
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch
from torch import nn


class NoiseActor(nn.Module):
    def __init__(self, i, o, hidden=(512, 512, 512)):
        super().__init__()
        from torch_nets import mlp

        self.trunk = mlp(i, hidden[-1], hidden[:-1])
        self.mu, self.ls = nn.Linear(hidden[-1], o), nn.Linear(hidden[-1], o)
        for m in (self.mu, self.ls):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        h = torch.nn.functional.gelu(self.trunk(x))
        return self.mu(h), self.ls(h).clamp(-3.0, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument("--actor-warmup", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--utd", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--shape", type=float, default=0.0)
    ap.add_argument("--capacity", type=int, default=400000)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-mode", choices=["auto", "mean", "sample"], default="auto")
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from bc_policy import BCPolicy
    from color_env import ColoredStackEnv
    from rollout import eval_set, shaped_rewards, transitions
    from rollout_bc import collect_bc
    from torch_nets import Normalizer, QEnsemble, polyak

    torch.manual_seed(a.seed)
    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = BCPolicy(a.base)
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    if hasattr(pol, "bind"):
        pol.bind(env)
    dev, W = pol.dev, pol.noise_dim()
    eval_mode = a.eval_mode if a.eval_mode != "auto" else ("mean" if pol.kind == "act" else "sample")
    F = pol.features(pol.prep(env.reset())).shape[1]
    norm = Normalizer(F).to(dev)
    actor = NoiseActor(F, W).to(dev)
    critic = QEnsemble(F + W).to(dev)
    critic_t = copy.deepcopy(critic)
    aopt = torch.optim.Adam(actor.parameters(), lr=a.actor_lr)
    qopt = torch.optim.Adam(critic.parameters(), lr=a.lr)

    def act(x, mode):
        mu, ls = actor(norm(x))
        w = mu if mode == "mean" else mu + ls.exp() * torch.randn_like(mu)
        return w.clamp(-3.0, 3.0), mu, ls

    def make_decide(mode):
        def decide(b, feat):
            norm.fit(feat)
            with torch.no_grad():
                w, _, _ = act(feat, mode)
            return pol.sample_from_noise(b, w), {"w": w}
        return decide

    keys = ("x", "w", "r", "term", "x2")
    buf, size, ptr = {k: None for k in keys}, 0, 0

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
        torch.save(dict(iter=it, actor=actor.state_dict(), critic=critic.state_dict(), norm=norm.state_dict(), W=W,
                        F=F, base=a.base, eval_mode=eval_mode), out / "ckpt" / name)

    def evaluate():
        return float(collect_bc(env, pol, make_decide(eval_mode), **ev).ep_success.mean())

    best = -1.0
    log(dict(iter=-1, eval_success=evaluate(), eval_mode=eval_mode))
    for it in range(a.iters):
        t0 = time.time()
        bt = collect_bc(env, pol, make_decide("sample"))
        nxt, term, _ = transitions(bt)
        r = shaped_rewards(bt, a.gamma, a.shape) if a.shape else bt.reward.astype(np.float32)
        add(x=bt.feat, w=bt.w, r=r, term=term.astype(np.float32), x2=bt.feat[nxt])
        stats = []
        for _ in range(int(a.utd * len(bt))):
            j = torch.randint(0, size, (a.batch,), device=dev)
            x, w, rr, tm, x2 = (buf[k][j] for k in keys)
            with torch.no_grad():
                w2, _, _ = act(x2, "sample")
                y = rr + a.gamma * (1 - tm) * critic_t(torch.cat([norm(x2), w2], -1)).min(0).values
            ql = ((critic(torch.cat([norm(x), w], -1)) - y[None]) ** 2).mean()
            qopt.zero_grad(set_to_none=True)
            ql.backward()
            qopt.step()
            polyak(critic_t, critic, a.tau)
            m = dict(q_loss=float(ql))
            if it >= a.actor_warmup:
                wn, mu, ls = act(x, "sample")
                kl = 0.5 * (mu ** 2 + (2 * ls).exp() - 1 - 2 * ls).sum(-1)
                al = (a.beta_kl * kl - critic(torch.cat([norm(x), wn], -1)).mean(0)).mean()
                aopt.zero_grad(set_to_none=True)
                al.backward()
                aopt.step()
                m.update(actor_loss=float(al), kl=float(kl.mean() / W), mu_abs=float(mu.abs().mean()),
                         std=float(ls.exp().mean()))
            stats.append(m)
        rec = dict(iter=it, success=float(bt.ep_success.mean()), stacked=float(bt.ep_stacked.mean()),
                   max_phi=float(bt.ep_max_phi.mean()), decisions=len(bt), replay=size, rollout_s=round(bt.seconds),
                   **{k: float(np.mean([s[k] for s in stats if k in s])) for k in
                      ("q_loss", "actor_loss", "kl", "mu_abs", "std") if any(k in s for s in stats)})
        rec["total_s"] = round(time.time() - t0)
        if (it + 1) % a.eval_every == 0:
            rec["eval_success"] = evaluate()
        log(rec)
        save(it, "latest.pt")
        if rec.get("eval_success", -1) > best:
            best = rec["eval_success"]
            save(it, "best.pt")


if __name__ == "__main__":
    main()

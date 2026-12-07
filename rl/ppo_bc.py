"""On-policy PPO on an ACT / Diffusion Policy base: DPPO (DP) and residual PPO (ACT; ResiP-style).

  --algo dppo  (Ren et al. 2024) the DP denoising chain is the policy: x_{k+1} ~ N(DDIM_mean_theta(x_k, k), sigma^2)
               for the K = 10 inference steps (rl/bc_policy.BCPolicy.dp_chain), x_K is the action chunk. PPO with a
               clipped ratio per denoising step (shared decision-level advantage) fine-tunes the U-Net; the vision
               encoder is frozen (its global conditioning is stored per decision). Evaluated with the same chain.
  --algo rppo  (Ankile et al. 2024, ResiP) frozen base + Gaussian residual on the C = 5 executed rows (normalized
               action units): mean zero-initialized (untrained policy = base + noise), state-independent log-std
               initialized to log(--init-std). Evaluated at the residual mean.
Both: value V(x) on the frozen base features, GAE(gamma, lambda) over decisions (stack terminal, timeout
truncated), advantages normalized, --epochs over minibatches with early stop at --target-kl, sparse success reward
(+ optional --shape). Defaults follow rl/pg_noise.py (pi0.5 noise-space PPO): clip 0.2, 4 epochs, target-kl 0.05.

    python ppo_bc.py --algo dppo --base RUNS/diverse/bc/diffusion --out RUNS/rl/dppo_dp
    python ppo_bc.py --algo rppo --base RUNS/diverse/bc/act_200k --out RUNS/rl/rppo_act
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
from torch import nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dppo", "rppo"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=0.1, help="dppo: denoising-step std (normalized units)")
    ap.add_argument("--init-std", type=float, default=0.05, help="rppo: initial residual std (normalized units)")
    ap.add_argument("--lr", type=float, default=None, help="policy lr (dppo U-Net 1e-5, rppo residual 3e-4)")
    ap.add_argument("--vlr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=None, help="minibatch (dppo 256, rppo 1024)")
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--shape", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dppo = a.algo == "dppo"
    a.lr = a.lr or (1e-5 if dppo else 3e-4)
    a.mb = a.mb or (256 if dppo else 1024)

    from bc_policy import BCPolicy
    from color_env import ColoredStackEnv
    from rollout import eval_set, gae, shaped_rewards, transitions
    from rollout_bc import collect_bc
    from torch_nets import Normalizer, mlp

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = BCPolicy(a.base)
    assert not dppo or pol.kind == "diffusion", "dppo needs a Diffusion Policy base"
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    dev, C = pol.dev, env.C
    A = C * 7
    F = pol.features(pol.prep(env.reset())).shape[1]
    norm = Normalizer(F).to(dev)
    vnet = mlp(F, 1).to(dev)
    vopt = torch.optim.Adam(vnet.parameters(), lr=a.vlr)
    if dppo:
        for p in pol.policy.parameters():
            p.requires_grad_(False)
        params = list(pol.policy.diffusion.unet.parameters())
        for p in params:
            p.requires_grad_(True)
    else:
        for p in pol.policy.parameters():
            p.requires_grad_(False)
        res_mean = mlp(F + A, A, zero_last=True).to(dev)
        log_std = nn.Parameter(torch.full((A,), float(np.log(a.init_std)), device=dev))
        params = list(res_mean.parameters()) + [log_std]
    popt = torch.optim.Adam(params, lr=a.lr)

    def make_decide(mode):
        def decide(b, feat):
            norm.fit(feat)
            if dppo:
                gc = pol.global_cond(b)
                chunk, chain, logp = pol.dp_chain(gc, a.sigma)
                return chunk, ({"gc": gc, "chain": chain, "logp": logp} if mode == "train" else {})
            base = pol.sample(b, 1)[:, 0]
            N = len(base)
            base_n = pol.norm_rows(base[:, :C]).reshape(N, A)
            with torch.no_grad():
                mu = res_mean(torch.cat([norm(feat), base_n], -1))
                res = mu if mode == "eval" else mu + log_std.exp() * torch.randn_like(mu)
                logp = torch.distributions.Normal(mu, log_std.exp()).log_prob(res).sum(-1)
            chunk = base.clone()
            chunk[:, :C] = pol.denorm_rows((base_n + res).reshape(N, C, 7))
            return chunk, ({"base_n": base_n, "res": res, "logp": logp} if mode == "train" else {})
        return decide

    def new_logp(j, bt_t):
        """(B, K) per-step (dppo) or (B, 1) log-probs of stored actions under the current policy."""
        if dppo:
            return pol.dp_chain_logp(bt_t["gc"][j], bt_t["chain"][j], a.sigma)
        mu = res_mean(torch.cat([norm(bt_t["feat"][j]), bt_t["base_n"][j]], -1))
        return torch.distributions.Normal(mu, log_std.exp()).log_prob(bt_t["res"][j]).sum(-1, keepdim=True)

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def save(it, name):
        if dppo:
            pol.save(out / "ckpt" / f"policy_{name}")
            json.dump(dict(iter=it, sigma=a.sigma), open(out / "ckpt" / f"policy_{name}" / "dppo.json", "w"))
        else:
            torch.save(dict(iter=it, res_mean=res_mean.state_dict(), log_std=log_std.detach(), norm=norm.state_dict(),
                            A=A, F=F, base=a.base), out / "ckpt" / f"rppo_{name}.pt")

    def evaluate():
        return float(collect_bc(env, pol, make_decide("eval"), **ev).ep_success.mean())

    best = -1.0
    log(dict(iter=-1, eval_success=evaluate()))
    for it in range(a.iters):
        t0 = time.time()
        bt = collect_bc(env, pol, make_decide("train"))
        _, _, trunc = transitions(bt)
        if a.shape:
            bt.reward = shaped_rewards(bt, a.gamma, a.shape)
        feat_t = torch.as_tensor(bt.feat, device=dev)
        with torch.no_grad():
            values = vnet(norm(feat_t))[..., 0].cpu().numpy()
        adv, ret = gae(bt, values, a.gamma, a.lam, trunc=trunc)
        adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), device=dev)
        ret_t = torch.as_tensor(ret, device=dev)
        bt_t = {"feat": feat_t}
        for k in (("gc", "chain", "logp") if dppo else ("base_n", "res", "logp")):
            bt_t[k] = torch.as_tensor(getattr(bt, k), device=dev)
        old = bt_t["logp"] if dppo else bt_t["logp"][:, None]
        n, stop = len(bt), False
        st = dict(pg=[], vl=[], kl=[], cf=[])
        for ep in range(a.epochs):
            perm = torch.as_tensor(rng.permutation(n), device=dev)
            kls = []
            for s in range(0, n, a.mb):
                j = perm[s:s + a.mb]
                lp = new_logp(j, bt_t)
                ratio = (lp - old[j]).exp()
                adv_j = adv_t[j][:, None]
                pg = -torch.min(ratio * adv_j, ratio.clamp(1 - a.clip, 1 + a.clip) * adv_j).mean()
                popt.zero_grad(set_to_none=True)
                pg.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                popt.step()
                vl = ((vnet(norm(feat_t[j]))[..., 0] - ret_t[j]) ** 2).mean()
                vopt.zero_grad(set_to_none=True)
                vl.backward()
                vopt.step()
                with torch.no_grad():
                    lr_ = lp.detach() - old[j]
                    kls.append(float(((lr_.exp() - 1) - lr_).mean()))
                    st["cf"].append(float(((ratio - 1).abs() > a.clip).float().mean()))
                st["pg"].append(float(pg))
                st["vl"].append(float(vl))
            st["kl"].append(float(np.mean(kls)))
            if np.mean(kls) > a.target_kl:
                stop = True
                break
        rec = dict(iter=it, success=float(bt.ep_success.mean()), stacked=float(bt.ep_stacked.mean()),
                   max_phi=float(bt.ep_max_phi.mean()), decisions=n, epochs=ep + 1, kl_stop=stop,
                   approx_kl=st["kl"][-1], clipfrac=float(np.mean(st["cf"])), pg_loss=float(np.mean(st["pg"])),
                   v_loss=float(np.mean(st["vl"])), rollout_s=round(bt.seconds))
        if not dppo:
            rec["res_std"] = float(log_std.exp().mean())
        rec["total_s"] = round(time.time() - t0)
        if (it + 1) % a.eval_every == 0:
            rec["eval_success"] = evaluate()
        log(rec)
        save(it, "latest")
        if rec.get("eval_success", -1) > best:
            best = rec["eval_success"]
            save(it, "best")


if __name__ == "__main__":
    main()

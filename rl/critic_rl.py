"""V-GPS and PA-RL on an ACT / Diffusion Policy base: one chunk-level IQL critic, two ways to use it.

Critic (both modes): Q(x, a) over the C = 5 executed rows (C x 7, the base's normalized action units) and V(x),
trained with IQL (expectile regression for V, TD to r + gamma V(x') for Q; no policy samples in the backup, so the
same critic serves any candidate generator). x = frozen base features (rl/bc_policy.BCPolicy.features).
Each iteration collects 64 episodes choosing among N candidate chunks sampled from the policy: epsilon-greedy
(random candidate with prob eps, decaying from 1 over --eps-iters to --eps-min) else argmax_a min_E Q(x, a).

  --mode vgps   V-GPS (Nakamoto et al. 2024): the policy stays frozen; the method is the test-time selection
                (best-of-N by Q). Evaluated with eps = 0.
  --mode parl   PA-RL (Sobol Mark et al. 2024): additionally, every iteration after --distill-after, improves the
                policy weights by supervised learning on critic-optimized actions: for M stored states sample N
                candidates (global: argmax Q), take --local-steps gradient-ascent steps of Q on the executed rows
                (local, clamped to +-delta around the candidate), and fine-tune the policy with its own BC loss on
                (observation, improved chunk), mixed with --demo-frac original demos. Evaluated alone (n = 1, no
                critic: the standalone policy) and with best-of-N.

    python critic_rl.py --mode vgps --base RUNS/diverse/bc/diffusion --out RUNS/rl/vgps_dp
    python critic_rl.py --mode parl --base RUNS/diverse/bc/act_200k --out RUNS/rl/parl_act
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch


def demo_iter(T, batch, seed):
    """Original demos in the BC training format: (raw input dict, raw target chunk with arm deltas)."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    from bc_train import IMAGES, REPO, color_table, prompt_vec

    ds = LeRobotDataset(REPO, delta_timestamps={"action": [i / 10 for i in range(T)]})
    table = color_table()
    tvec = {int(k): torch.from_numpy(prompt_vec(v, table)) for k, v in ds.meta.tasks.items()}
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=6, drop_last=True,
                                         persistent_workers=True, generator=g)
    while True:
        for bt in loader:
            st = bt["observation.state"]
            act = bt["action"].clone()
            act[..., :6] -= st[:, None, :6]
            b = {k: bt[k].cuda(non_blocking=True) for k in IMAGES}
            b["observation.state"] = st.cuda()
            b["observation.environment_state"] = torch.stack([tvec[int(i)] for i in bt["task_index"]]).cuda()
            yield b, act.cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vgps", "parl"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--n-cand", type=int, default=16)
    ap.add_argument("--act-noise", type=float, default=0.1, help="ACT candidates: action noise (normalized units)")
    ap.add_argument("--eps-iters", type=int, default=5, help="eps decays 1 -> eps-min over these iterations")
    ap.add_argument("--eps-min", type=float, default=0.1)
    ap.add_argument("--expectile", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--utd", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--shape", type=float, default=0.0)
    ap.add_argument("--capacity", type=int, default=400000)
    # PA-RL distillation
    ap.add_argument("--distill-after", type=int, default=5)
    ap.add_argument("--distill-states", type=int, default=2048, help="M stored states per iteration")
    ap.add_argument("--image-iters", type=int, default=3, help="keep images of the last k iterations")
    ap.add_argument("--local-steps", type=int, default=5)
    ap.add_argument("--local-lr", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.3, help="max local change per dim, normalized units")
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
    from rollout import eval_set, shaped_rewards, transitions
    from rollout_bc import collect_bc, obs_from_records
    from torch_nets import Normalizer, QEnsemble, mlp, polyak

    torch.manual_seed(a.seed)
    out = pathlib.Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    pol = BCPolicy(a.base, act_noise=a.act_noise)
    if a.mode == "parl":
        pol.freeze_features()
    env = ColoredStackEnv(num_envs=a.envs, max_steps=a.max_steps, seed=a.seed)
    ev = eval_set(env)
    rng = np.random.default_rng(a.seed)
    dev, C = pol.dev, env.C
    A = C * 7
    F = pol.features(pol.prep(env.reset())).shape[1]
    norm = Normalizer(F).to(dev)
    qnet, vnet = QEnsemble(F + A).to(dev), mlp(F, 1).to(dev)
    qnet_t = copy.deepcopy(qnet)
    qopt, vopt = torch.optim.Adam(qnet.parameters(), lr=a.lr), torch.optim.Adam(vnet.parameters(), lr=a.lr)
    sl_opt = torch.optim.Adam(pol.policy.parameters(), lr=a.sl_lr) if a.mode == "parl" else None
    demos = demo_iter(pol.T, a.mb, a.seed) if (a.mode == "parl" and a.demo_frac > 0) else None

    def q_of(x, rows_n):  # x (B, F) raw features, rows_n (B, A)
        return qnet(torch.cat([norm(x), rows_n], -1)).min(0).values

    def make_decide(eps, n):
        def decide(b, feat):
            norm.fit(feat)
            cands = pol.sample(b, n)  # (N, n, T, 7) raw
            N = len(cands)
            rows_n = pol.norm_rows(cands[:, :, :C]).reshape(N, n, A)
            with torch.no_grad():
                q = q_of(feat.repeat_interleave(n, 0), rows_n.reshape(N * n, A)).reshape(N, n)
            pick = q.argmax(1)
            if eps > 0:
                rnd = torch.rand(N, device=dev) < eps
                pick = torch.where(rnd, torch.randint(0, n, (N,), device=dev), pick)
            ar = torch.arange(N, device=dev)
            return cands[ar, pick], {"exec_n": rows_n[ar, pick], "q_pick": q[ar, pick],
                                     "q_spread": q.max(1).values - q.min(1).values}
        return decide

    keys = ("x", "a", "r", "term", "x2")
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

    def critic_updates(n_upd):
        ql_, vl_ = [], []
        for _ in range(n_upd):
            j = torch.randint(0, size, (a.batch,), device=dev)
            x, act, r, tm, x2 = (buf[k][j] for k in keys)
            xn, x2n = norm(x), norm(x2)
            with torch.no_grad():
                qt = qnet_t(torch.cat([xn, act], -1)).min(0).values
            v = vnet(xn)[..., 0]
            d = qt - v
            vl = (torch.abs(a.expectile - (d < 0).float()) * d ** 2).mean()
            vopt.zero_grad(set_to_none=True)
            vl.backward()
            vopt.step()
            with torch.no_grad():
                y = r + a.gamma * (1 - tm) * vnet(x2n)[..., 0]
            ql = ((qnet(torch.cat([xn, act], -1)) - y[None]) ** 2).mean()
            qopt.zero_grad(set_to_none=True)
            ql.backward()
            qopt.step()
            polyak(qnet_t, qnet, a.tau)
            ql_.append(float(ql))
            vl_.append(float(vl))
        return float(np.mean(ql_)) if ql_ else None, float(np.mean(vl_)) if vl_ else None

    def distill(batches):
        """PA-RL policy improvement: global (argmax Q of N samples) + local (Q gradient steps) -> BC fine-tune."""
        pool = [(bt, i) for bt in batches for i in range(len(bt))]
        sel = [pool[k] for k in rng.choice(len(pool), min(a.distill_states, len(pool)), replace=False)]
        obs_all, tgt_all, gains = [], [], []
        for s in range(0, len(sel), 64):
            part = sel[s:s + 64]
            obs = [obs_from_records(bt, [i])[0] for bt, i in part]
            b = pol.prep(obs)
            feat = pol.features(b)
            cands = pol.sample(b, a.n_cand)
            N = len(cands)
            rows_n = pol.norm_rows(cands[:, :, :C]).reshape(N, a.n_cand, A)
            with torch.no_grad():
                q = q_of(feat.repeat_interleave(a.n_cand, 0), rows_n.reshape(-1, A)).reshape(N, a.n_cand)
            ar = torch.arange(N, device=dev)
            pick = q.argmax(1)
            start = rows_n[ar, pick].clone()
            y = start.clone().requires_grad_(True)
            for _ in range(a.local_steps):
                g, = torch.autograd.grad(q_of(feat, y).sum(), y)
                with torch.no_grad():
                    y += a.local_lr * g / (g.norm(dim=-1, keepdim=True) + 1e-6)
                    y.copy_(torch.max(torch.min(y, start + a.delta), start - a.delta))
            with torch.no_grad():
                gains.append(float((q_of(feat, y) - q[ar, pick]).mean()))
                tgt = cands[ar, pick].clone()
                tgt[:, :C] = pol.denorm_rows(y.reshape(N, C, 7))
            obs_all += obs
            tgt_all.append(tgt)
        tgt_all = torch.cat(tgt_all)
        pol.policy.train()
        ls, dls = [], []
        for _ in range(a.sl_steps):
            is_demo = demos is not None and rng.random() < a.demo_frac
            if is_demo:
                b, tgt = next(demos)
            else:
                j = rng.choice(len(obs_all), a.mb, replace=False)
                b, tgt = pol.prep([obs_all[k] for k in j]), tgt_all[torch.as_tensor(j, device=dev)]
            loss = pol.sl_loss(b, tgt)
            sl_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.policy.parameters(), 1.0)
            sl_opt.step()
            (dls if is_demo else ls).append(float(loss))
        pol.policy.eval()
        return dict(distill_states=len(obs_all), local_q_gain=float(np.mean(gains)), sl_loss=float(np.mean(ls)) if ls
                    else None, demo_loss=float(np.mean(dls)) if dls else None)

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def evaluate():
        res = {"eval_bestofn": float(collect_bc(env, pol, make_decide(0.0, a.n_cand), **ev).ep_success.mean())}
        if a.mode == "parl":  # the standalone policy (no critic, one sample; ACT: deterministic z = 0)
            res["eval_policy"] = float(collect_bc(env, pol, make_decide(0.0, 1), **ev).ep_success.mean())
        return res

    def save(it, name):
        torch.save(dict(iter=it, q=qnet.state_dict(), v=vnet.state_dict(), norm=norm.state_dict(), A=A, F=F,
                        base=a.base, n_cand=a.n_cand, act_noise=a.act_noise), out / "ckpt" / f"critic_{name}.pt")
        if a.mode == "parl":
            pol.save(out / "ckpt" / f"policy_{name}")

    best = -1.0
    log(dict(iter=-1, eval_policy=float(collect_bc(env, pol, make_decide(0.0, 1), **ev).ep_success.mean())))
    recent = []
    for it in range(a.iters):
        t0 = time.time()
        eps = max(a.eps_min, 1.0 - it / max(1, a.eps_iters)) if it < a.eps_iters else a.eps_min
        bt = collect_bc(env, pol, make_decide(eps, a.n_cand), keep_images=(a.mode == "parl"))
        nxt, term, _ = transitions(bt)
        r = shaped_rewards(bt, a.gamma, a.shape) if a.shape else bt.reward.astype(np.float32)
        add(x=bt.feat, a=bt.exec_n, r=r, term=term.astype(np.float32), x2=bt.feat[nxt])
        ql, vl = critic_updates(int(a.utd * len(bt)))
        rec = dict(iter=it, eps=round(eps, 3), success=float(bt.ep_success.mean()), max_phi=float(bt.ep_max_phi.mean()),
                   decisions=len(bt), replay=size, q_loss=ql, v_loss=vl, q_spread=float(bt.q_spread.mean()),
                   rollout_s=round(bt.seconds))
        if a.mode == "parl":
            recent = (recent + [bt])[-a.image_iters:]
            if it >= a.distill_after:
                rec.update(distill(recent))
        rec["total_s"] = round(time.time() - t0)
        if (it + 1) % a.eval_every == 0:
            rec.update(evaluate())
        log(rec)
        save(it, "latest")
        score = rec.get("eval_policy" if a.mode == "parl" else "eval_bestofn", -1)
        if score > best:
            best = score
            save(it, "best")


if __name__ == "__main__":
    main()

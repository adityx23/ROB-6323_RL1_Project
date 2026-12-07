"""Train the state-based flow-matching chunk policy (rl/state_policy.py) on state_data.py's dataset.

    python state_train.py --data $RLFT_ROOT/runs/state/data.npz --out $RLFT_ROOT/runs/state/base [--steps 60000]
Writes model.pt (net + EMA + normalization) and state_policy.json (marks the dir for BCPolicy dispatch), and logs
train / held-out flow loss (3% of demos held out) to metrics.jsonl.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch

from state_policy import AD, H, FlowNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(a.data)
    obs, act, ep = d["obs"], d["act"].reshape(len(d["act"]), H * AD), d["ep"]
    rng = np.random.default_rng(a.seed)
    demos = np.unique(ep)
    val_demos = rng.choice(demos, max(1, int(a.val_frac * len(demos))), replace=False)
    val = np.isin(ep, val_demos)
    o_mean, o_std = obs[~val].mean(0), obs[~val].std(0) + 1e-6
    a7 = act[~val].reshape(-1, AD)
    a_mean, a_std = a7.mean(0), a7.std(0) + 1e-6
    to = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().to(dev)
    O, A = to((obs - o_mean) / o_std), to(((act.reshape(-1, H, AD) - a_mean) / a_std).reshape(-1, H * AD))
    tr_idx, va_idx = torch.from_numpy(np.flatnonzero(~val)).to(dev), torch.from_numpy(np.flatnonzero(val)).to(dev)

    net_cfg = dict(width=a.width, depth=a.depth)
    net = FlowNet(**net_cfg).to(dev)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / a.steps))))

    def loss_on(model, idx):
        o, x1 = O[idx], A[idx]
        x0 = torch.randn_like(x1)
        t = torch.rand(len(idx), device=dev)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        return ((model(o, xt, t) - (x1 - x0)) ** 2).mean()

    log = open(out / "metrics.jsonl", "a")
    t0 = time.time()
    for s in range(a.steps):
        idx = tr_idx[torch.randint(0, len(tr_idx), (a.batch,), device=dev)]
        loss = loss_on(net, idx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - a.ema)
        if (s + 1) % 1000 == 0 or s == 0:
            with torch.no_grad():
                g = torch.Generator(device=dev).manual_seed(0)
                vi = va_idx[torch.randint(0, len(va_idx), (8192,), device=dev, generator=g)]
                vl = float(loss_on(ema, vi))
            rec = dict(step=s + 1, loss=float(loss), val_loss=vl, lr=sched.get_last_lr()[0], s=round(time.time() - t0))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), obs_mean=torch.from_numpy(o_mean),
                    obs_std=torch.from_numpy(o_std), act_mean=torch.from_numpy(a_mean),
                    act_std=torch.from_numpy(a_std)), out / "model.pt")
    json.dump(dict(vars(a), net=net_cfg, H=H, samples=int((~val).sum()), val_demos=val_demos.tolist()),
              open(out / "state_policy.json", "w"), indent=1)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()

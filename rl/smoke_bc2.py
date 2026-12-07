"""GPU sanity checks for the DSRL / DPPO policy paths in bc_policy.py (run by smoke_bc2.sbatch)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from bc_policy import BCPolicy
from color_env import ColoredStackEnv
R = os.environ["RLFT_ROOT"] + "/runs/diverse/bc/"
env = ColoredStackEnv(num_envs=4, max_steps=50, seed=0)
o = env.reset()
for run in ("act_200k", "diffusion"):
    pol = BCPolicy(R + run)
    b = pol.prep(o)
    W = pol.noise_dim()
    if pol.kind == "act":
        z0 = pol.sample_from_noise(b, torch.zeros(4, W, device="cuda"))
        base = pol.sample(b, 1)[:, 0]
        print(run, "W", W, "z=0 vs base max diff", float((z0 - base).abs().max()))
        z1 = pol.sample_from_noise(b, torch.randn(4, W, device="cuda"))
        print(run, "random z changes output by (mean abs, raw units)", float((z1 - base).abs().mean()))
    else:
        torch.manual_seed(1)
        gc = pol.global_cond(b)
        pol._setup_chain()
        x = torch.randn(4, pol.T, 7, device="cuda")
        ref = pol.sample_from_noise(b, x.reshape(4, -1))
        with torch.no_grad():
            y = x.clone()
            for k in range(len(pol._ts)):
                y = pol._ddim_mean(y, k, gc)
        mine = pol.policy.unnormalize_outputs({"action": y})["action"]
        print(run, "W", W, "own DDIM mean chain vs scheduler max diff", float((mine - ref).abs().max()))
        c, chain, lp = pol.dp_chain(gc, 0.1)
        lp2 = pol.dp_chain_logp(gc, chain, 0.1)
        print(run, "chain", tuple(chain.shape), "logp recompute max diff", float((lp - lp2).abs().max()))

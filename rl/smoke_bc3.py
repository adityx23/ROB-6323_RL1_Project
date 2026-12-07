"""GPU sanity: enable_outcome_cond keeps the base exactly (flag column zero-init), and save/reload round-trips."""
import os, sys, tempfile, torch
sys.path.insert(0, os.path.dirname(__file__))
from bc_policy import BCPolicy
from color_env import ColoredStackEnv
R = os.environ["RLFT_ROOT"] + "/runs/diverse/bc/"
o = ColoredStackEnv(num_envs=4, max_steps=50, seed=0).reset()
for run in ("act_200k", "diffusion"):
    pol = BCPolicy(R + run)
    torch.manual_seed(0); ref = pol.sample(pol.prep(o), 1)[:, 0]
    pol.enable_outcome_cond()
    b = pol.prep(o)
    torch.manual_seed(0); g = pol.sample_guided(b, 2.0) if pol.kind == "act" else None
    if pol.kind == "act":
        print(run, "guided(w=2) vs base max diff", float((g - ref).abs().max()))
    else:
        torch.manual_seed(0); x0 = pol.sample(pol.with_flag(b, 0.0), 1)[:, 0]
        torch.manual_seed(0); x1 = pol.sample(pol.with_flag(b, 1.0), 1)[:, 0]
        print(run, "flag 0 vs base", float((x0 - ref).abs().max()), "flag 1 vs flag 0", float((x1 - x0).abs().max()))
    d = tempfile.mkdtemp()
    pol.save(d)
    p2 = BCPolicy(d)
    print(run, "reloaded outcome_cond", p2.outcome_cond)

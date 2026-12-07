"""Episode collection for ACT / DP bases (rl/bc_policy.BCPolicy) on ColoredStackEnv, shared by residual_rl.py and
critic_rl.py (V-GPS, PA-RL) and eval_bc_full.py.

`collect_bc(env, pol, decide, ...)` runs one batch of N episodes to the end. At every decision it calls
    chunk_raw, extra = decide(b, feat)     # b = pol.prep(obs), feat = pol.features(b) (torch, N rows)
where chunk_raw is the (N, T, 7) raw-unit chunk to execute (its first env.C rows run) and extra a dict of (N, ...)
arrays to record. Records (live worlds only) carry world, t, feat, state, env (prompt RGB), exec (C, 7 raw rows),
reward, done, phi0/phi1 (color_env progress), every `extra` key, and optionally the images (for distillation).
The result works with rollout.transitions / shaped_rewards (same field names).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch


class BatchBC(SimpleNamespace):
    def __len__(self):
        return self.n


def collect_bc(env, pol, decide, seeds=None, pairs=None, top_idx=None, keep_images=False):
    t0 = time.time()
    if hasattr(pol, "bind"):  # state policy: reads cube poses from the env
        pol.bind(env)
    o = env.reset(seeds=seeds, pairs=pairs, top_idx=top_idx)
    keys = ["world", "t", "feat", "state", "env", "exec", "reward", "done", "phi0", "phi1"]
    if keep_images:
        keys += ["front", "wrist", "prompt"]
    rec, step = {k: [] for k in keys}, 0
    extra_keys = None
    while o is not None:
        live = np.where(env.live)[0]
        b = pol.prep(o)
        feat = pol.features(b)
        chunk, extra = decide(b, feat)
        state = b["observation.state"]
        phi0 = env.phi.copy()
        o_next, r, d, info = env.step(pol.to_robot(chunk, state))
        chunk = chunk.detach().cpu().numpy() if torch.is_tensor(chunk) else np.asarray(chunk)
        feat_np, st_np = feat.cpu().numpy(), state.cpu().numpy()
        env_np = b["observation.environment_state"].cpu().numpy()
        extra = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in extra.items()}
        if extra_keys is None:
            extra_keys = list(extra)
            rec.update({k: [] for k in extra_keys})
        for i in live:
            rec["world"].append(i)
            rec["t"].append(step)
            rec["feat"].append(feat_np[i])
            rec["state"].append(st_np[i])
            rec["env"].append(env_np[i])
            rec["exec"].append(chunk[i, : env.C])
            rec["reward"].append(r[i])
            rec["done"].append(d[i])
            rec["phi0"].append(phi0[i])
            rec["phi1"].append(info["phi"][i])
            for k in extra_keys:
                rec[k].append(extra[k][i])
            if keep_images:
                rec["front"].append(o[i]["observation/front"])
                rec["wrist"].append(o[i]["observation/wrist"])
                rec["prompt"].append(o[i]["prompt"])
        o = o_next
        step += 1
    out = {k: (v if k == "prompt" else np.stack(v)) for k, v in rec.items() if len(v)}
    return BatchBC(**out, ep_success=info["success"], ep_stacked=info["stacked"], ep_length=info["length"],
                           ep_max_phi=info["max_phi"], seconds=time.time() - t0, n=len(rec["world"]))


def obs_from_records(batch, idx):
    """color_env-style observations of stored decisions (needs keep_images=True)."""
    return [{"observation/front": batch.front[i], "observation/wrist": batch.wrist[i],
             "observation/state": batch.state[i], "prompt": batch.prompt[i]} for i in idx]

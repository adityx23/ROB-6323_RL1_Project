"""ACT and Diffusion Policy (LeRobot 0.1.0) on the diverse colored cube-stacking set (local/ocb_diverse_1k).

Baselines next to pi0.5 for policy diversity. Same data, cameras (front + wrist 128x128), 19-d proprio and action
transform as pi0.5: arm joints trained as deltas from the current joints (state[:6]), gripper absolute.

Prompt conditioning: ACT and DP have no language input. The prompt "stack the {top} cube on top of the {bottom}
cube" is given as the RGB of the two named colors (6 numbers scaled to [-1, 1]) through LeRobot's
observation.environment_state input. That carries exactly the information of the prompt and also covers the eval's
unseen colors (the RGB of orange, cyan, ... is known; diverse/eval_colored.py OOD_COLORS).

Protocol fit (diverse/eval_colored.py): the policy sees one observation per decision and the first 5 returned rows
are executed (each held 5 control steps), so neither model gets an observation history (DP n_obs_steps = 1).
  act        chunk 30 (= pi0.5's horizon), ResNet18 (ImageNet) backbone at lr / 5, AdamW, cosine schedule
  diffusion  1D-UNet DP, horizon 16 (8 returned), random crop 116 of 128, DDIM (100 train / 10 inference
             steps), AdamW betas (0.95, 0.999), EMA 0.999 of the weights (saved policy = EMA)

    python bc_train.py --policy act --out RUN_DIR
    python bc_train.py --policy diffusion --out RUN_DIR [--steps 100000 --batch 64]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import re
import sys
import time

import numpy as np
import torch

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.configs.types import FeatureType, PolicyFeature

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from eval_colored import OOD_COLORS  # noqa: E402
from gen_colored import load_rules  # noqa: E402

REPO = "local/ocb_diverse_1k"
IMAGES = ["observation.images.front", "observation.images.wrist"]
PROMPT_RE = re.compile(r"stack the (\w+) cube on top of the (\w+) cube")


def color_table():
    rules, _ = load_rules()
    return dict(rules["colors"], **OOD_COLORS)


def prompt_vec(prompt: str, table: dict) -> np.ndarray:
    """6-d conditioning: RGB(top) ++ RGB(bottom), scaled from [0, 1] to [-1, 1]."""
    m = PROMPT_RE.fullmatch(prompt.strip())
    assert m, f"unexpected prompt {prompt!r}"
    return np.asarray(table[m.group(1)] + table[m.group(2)], np.float32) * 2.0 - 1.0


def lr_lambda(step, warmup, total, end_frac):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return end_frac + 0.5 * (1 - end_frac) * (1 + math.cos(math.pi * p))


def build(policy: str, a, meta, stats):
    sdim = meta.features["observation.state"]["shape"][0]
    adim = meta.features["action"]["shape"][0]
    h, w, _ = meta.features[IMAGES[0]]["shape"]
    feats = {k: PolicyFeature(FeatureType.VISUAL, (3, h, w)) for k in IMAGES}
    feats["observation.state"] = PolicyFeature(FeatureType.STATE, (sdim,))
    feats["observation.environment_state"] = PolicyFeature(FeatureType.ENV, (6,))
    out = {"action": PolicyFeature(FeatureType.ACTION, (adim,))}
    if policy == "act":
        from lerobot.common.policies.act.configuration_act import ACTConfig
        from lerobot.common.policies.act.modeling_act import ACTPolicy

        cfg = ACTConfig(chunk_size=a.chunk, n_action_steps=a.chunk, input_features=feats, output_features=out,
                        optimizer_lr=a.lr, optimizer_lr_backbone=a.lr / 5, device="cuda")
        return ACTPolicy(cfg, dataset_stats=stats)
    from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy

    cfg = DiffusionConfig(n_obs_steps=1, horizon=a.horizon, n_action_steps=a.horizon // 2, drop_n_last_frames=0,
                          input_features=feats, output_features=out, crop_shape=(116, 116),
                          noise_scheduler_type="DDIM", num_train_timesteps=100, num_inference_steps=10,
                          optimizer_lr=a.lr, device="cuda")
    return DiffusionPolicy(cfg, dataset_stats=stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["act", "diffusion"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None, help="default: act 60k, diffusion 100k")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default: act 5e-5, diffusion 1e-4")
    ap.add_argument("--chunk", type=int, default=30, help="act: chunk size")
    ap.add_argument("--horizon", type=int, default=16, help="diffusion: action horizon (multiple of 8)")
    ap.add_argument("--ema", type=float, default=0.999, help="diffusion only")
    ap.add_argument("--max-hours", type=float, default=22.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=5000)
    a = ap.parse_args()
    act = a.policy == "act"
    a.steps = a.steps or (60000 if act else 100000)
    a.lr = a.lr or (5e-5 if act else 1e-4)
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = LeRobotDatasetMetadata(REPO)
    fps = meta.fps
    T = a.chunk if act else a.horizon
    ds = LeRobotDataset(REPO, delta_timestamps={"action": [i / fps for i in range(T)]})
    print(f"{REPO}: {ds.num_episodes} episodes, {ds.num_frames} frames, fps {fps}; policy {a.policy}", flush=True)
    table = color_table()
    task_vec = {int(k): torch.from_numpy(prompt_vec(v, table)) for k, v in meta.tasks.items()}

    st = meta.stats
    tens = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    stats = {k: {s: tens(st[k][s]) for s in ("mean", "std", "min", "max")} for k in IMAGES + ["observation.state"]}
    rng = np.random.default_rng(0)  # action stats on the arm-delta targets
    samp = [ds[int(i)] for i in rng.choice(len(ds), size=min(4000, len(ds)), replace=False)]
    acts = torch.stack([s["action"] for s in samp])
    acts[..., :6] -= torch.stack([s["observation.state"] for s in samp])[:, None, :6]
    flat = acts.reshape(-1, acts.shape[-1])
    stats["action"] = {"mean": flat.mean(0), "std": flat.std(0).clamp_min(1e-4), "min": flat.min(0).values,
                       "max": flat.max(0).values}

    policy = build(a.policy, a, meta, stats).cuda().train()
    ema = copy.deepcopy(policy).eval() if not act else None
    if act:
        groups = [{"params": [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad],
                   "lr": a.lr},
                  {"params": [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad],
                   "lr": a.lr / 5}]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, 500, a.steps, 0.1))
    n_params = sum(p.numel() for p in policy.parameters())
    json.dump(dict(vars(a), repo=REPO, images=IMAGES, fps=fps, arm_delta=True, n_params=n_params,
                   conditioning="RGB(top)++RGB(bottom) scaled to [-1,1]"), open(out / "meta.json", "w"), indent=1)
    print(f"{a.policy}: {n_params / 1e6:.1f}M params, {a.steps} steps, batch {a.batch}, lr {a.lr}", flush=True)

    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                         pin_memory=True, drop_last=True, persistent_workers=True)

    def save(step):
        (ema or policy).save_pretrained(out / "policy")
        json.dump({"step": step, "hours": (time.time() - t0) / 3600}, open(out / "progress.json", "w"))

    step, log, done = 0, open(out / "train_log.jsonl", "a"), False
    while not done:
        for batch in loader:
            state = batch["observation.state"]
            env = torch.stack([task_vec[int(i)] for i in batch["task_index"]])
            act_t = batch["action"].clone()
            act_t[..., :6] -= state[:, None, :6]
            b = {"action": act_t.cuda(non_blocking=True), "action_is_pad": batch["action_is_pad"].cuda(non_blocking=True)}
            if act:
                b.update({k: batch[k].cuda(non_blocking=True) for k in IMAGES})
                b["observation.state"] = state.cuda(non_blocking=True)
                b["observation.environment_state"] = env.cuda(non_blocking=True)
            else:  # n_obs_steps = 1: add the time axis
                b.update({k: batch[k][:, None].cuda(non_blocking=True) for k in IMAGES})
                b["observation.state"] = state[:, None].cuda(non_blocking=True)
                b["observation.environment_state"] = env[:, None].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, info = policy.forward(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0 if act else 10.0)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), policy.parameters()):
                        pe.lerp_(p, 1.0 - a.ema)
                    for be, bb in zip(ema.buffers(), policy.buffers()):
                        be.copy_(bb)
            step += 1
            if step % 100 == 0:
                rec = {"step": step, "loss": float(loss), "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                       "hours": round((time.time() - t0) / 3600, 3), **{k: float(v) for k, v in (info or {}).items()}}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 1000 == 0:
                    print(rec, flush=True)
            if step % a.save_every == 0:
                save(step)
            if step >= a.steps or (time.time() - t0) / 3600 > a.max_hours:
                done = True
                break
    save(step)
    print("finished at step", step, flush=True)


if __name__ == "__main__":
    main()

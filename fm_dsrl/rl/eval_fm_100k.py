import os
import json
import time
import hashlib
import inspect
from pathlib import Path

import cv2
import numpy as np
import torch

from fm_core import FlowPolicy, HORIZON
from color_env import ColoredStackEnv

WORK = Path(os.environ["WORK"])
CKPT = WORK / "checkpoints/fm_100k/latest.pt"

digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:12]

OUT = Path.home() / "ocb-results" / f"baseline_{digest}"
OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")
ckpt = torch.load(
    CKPT,
    map_location="cpu",
    weights_only=True
)

model = FlowPolicy().to(device)
model.load_state_dict(ckpt["model"])
model.eval()

stats = {
    k: v.to(device)
    for k, v in ckpt["stats"].items()
}

palette = ckpt["config"]["palette"]

print("Checkpoint step:", ckpt["step"])
print("Validation loss:", ckpt["validation_loss"])
print("GPU:", torch.cuda.get_device_name(0))
print("Results:", OUT)

kwargs = {}

if "backend" in inspect.signature(ColoredStackEnv).parameters:
    kwargs["backend"] = "public"

env = ColoredStackEnv(1, **kwargs)

seen = [
    ("yellow", "purple"),
    ("blue", "green"),
    ("red", "blue"),
    ("green", "purple"),
    ("purple", "blue"),
    ("yellow", "red"),
    ("green", "blue"),
    ("purple", "red"),
    ("red", "yellow"),
    ("purple", "green"),
    ("blue", "purple"),
    ("yellow", "green")
]

swap = [
    ("blue", "red"),
    ("red", "purple"),
    ("green", "yellow"),
    ("purple", "yellow")
]

never = [
    ("red", "green"),
    ("green", "red"),
    ("blue", "yellow"),
    ("yellow", "blue")
]

groups = {
    "seen": seen,
    "swap": swap,
    "never": never
}


def positions():
    if hasattr(env, "cube_poses"):
        return np.asarray(
            env.cube_poses()[0]
        )[:, :3].copy()

    top, bottom = env._cubes()
    return np.stack([top[0], bottom[0]]).copy()


@torch.no_grad()
def predict(obs, pair, generator):

    images = np.stack([
        obs["observation/front"],
        obs["observation/wrist"]
    ])

    images = torch.from_numpy(images).to(device)
    images = images.permute(0, 3, 1, 2)[None]

    state = torch.as_tensor(
        obs["observation/state"],
        dtype=torch.float32,
        device=device
    )[None]

    state = (
        state - stats["state_mean"]
    ) / stats["state_std"]

    goal = torch.zeros(1, 18, device=device)

    goal[0, palette.index(pair[0])] = 1
    goal[0, 9 + palette.index(pair[1])] = 1

    context = model.encode(images, state, goal)

    noise = torch.randn(
        1, HORIZON, 7,
        generator=generator,
        device=device
    )

    actions = model.sample(
        context, noise=noise, steps=10
    )

    actions = (
        actions * stats["action_std"]
        + stats["action_mean"]
    )

    actions = actions.cpu().numpy()

    assert actions.shape == (1, 30, 7)
    assert np.isfinite(actions).all()

    return actions


def evaluate(group, pair, rep):

    # Reverse orders share the same physical color placement.
    ordered = sorted(pair)

    pair_id = (
        palette.index(ordered[0]) * 9
        + palette.index(ordered[1])
    )

    seed = 410000 + 10 * pair_id + rep
    top_idx = ordered.index(pair[0]) ^ (rep % 2)

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    obs = env.reset(
        seeds=[seed],
        pairs=[pair],
        top_idx=[top_idx]
    )[0]

    initial = positions()

    lifted = False
    wrong_lift = False
    transported = False
    max_lift = 0.0

    decisions = 0
    inference_time = 0.0
    simulation_time = 0.0

    frames = []

    while True:

        if rep == 0 and decisions % 10 == 0:
            frames.append(
                np.concatenate([
                    obs["observation/front"].copy(),
                    obs["observation/wrist"].copy()
                ], axis=1)
            )

        t = time.perf_counter()

        actions = predict(obs, pair, generator)

        inference_time += time.perf_counter() - t

        t = time.perf_counter()

        nxt, reward, done, info = env.step(actions)

        simulation_time += time.perf_counter() - t

        decisions += 1

        pos = positions()

        rise = float(pos[0, 2] - initial[0, 2])
        other_rise = float(pos[1, 2] - initial[1, 2])

        xy = float(
            np.linalg.norm(pos[0, :2] - pos[1, :2])
        )

        max_lift = max(max_lift, rise)
        lifted |= rise >= 0.03
        wrong_lift |= other_rise >= 0.03
        transported |= rise >= 0.03 and xy < 0.05

        if bool(done[0]):
            break

        obs = nxt[0]

    success = bool(info["success"][0])
    stacked = bool(info["stacked"][0])

    if frames:

        strip = np.concatenate(frames, axis=0)

        cv2.imwrite(
            str(OUT / f"{group}_{pair[0]}_{pair[1]}.jpg"),
            cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)
        )

    return {
        "group": group,
        "top": pair[0],
        "bottom": pair[1],
        "seed": seed,
        "top_idx": top_idx,
        "success": success,
        "wrong_order": stacked and not success,
        "lifted": bool(lifted),
        "wrong_lift": bool(wrong_lift),
        "transported": bool(transported),
        "max_lift_cm": round(max_lift * 100, 2),
        "decisions": decisions,
        "control_steps": int(info["length"][0]),
        "inference_s": round(inference_time, 4),
        "simulation_s": round(simulation_time, 4)
    }


def summary():

    results = [
        json.loads(p.read_text())
        for p in OUT.glob("episode_*.json")
    ]

    report = {}

    for group in groups:

        rows = [
            r for r in results
            if r["group"] == group
        ]

        if not rows:
            continue

        report[group] = {"episodes": len(rows)}

        for key in [
            "success",
            "wrong_order",
            "lifted",
            "wrong_lift",
            "transported"
        ]:
            report[group][key + "_pct"] = round(
                100 * np.mean([r[key] for r in rows]), 2
            )

        report[group]["inference_ms"] = round(
            1000 * sum(r["inference_s"] for r in rows)
            / sum(r["decisions"] for r in rows),
            2
        )

    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(OUT / "summary.json")

    print(json.dumps(report, indent=2), flush=True)


# Interleave groups so partial runs cover all categories.
episodes = []

for rep in range(5):
    for i in range(12):
        for group, pairs in groups.items():
            if i < len(pairs):
                episodes.append((group, pairs[i], rep))

assert len(episodes) == 100

for i, (group, pair, rep) in enumerate(episodes):

    path = OUT / f"episode_{i:03d}.json"

    if path.exists():
        continue

    print(
        f"\nEpisode {i+1}/100: {group}, {pair}",
        flush=True
    )

    result = evaluate(group, pair, rep)

    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)

    print(result, flush=True)

    if i < 3 or (i + 1) % 5 == 0:
        summary()

summary()

if hasattr(env, "_env") and hasattr(env._env, "close"):
    env._env.close()

print("BASELINE EVALUATION COMPLETE")

"""Render selected paired-evaluation puck ACT/residual rollouts as stitched videos."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from sim.puck_residual_env import PuckResidualEnv

ACT_CHECKPOINT = ROOT / "checkpoints/act_puck_launch_3demo_100ep/policy_epoch_060.pt"
RESIDUAL_CHECKPOINT = ROOT / "checkpoints/puck_residual_act60_xy_progress_200ep/residual_episode_000200.zip"
EVAL_DIR = ROOT / "checkpoints/puck_residual_act60_xy_progress_200ep/evaluations/episode_000200"


def stitch(images: dict[str, np.ndarray], title: str) -> np.ndarray:
    pane_w, pane_h, header_h = 128, 128, 24
    canvas = Image.new("RGB", (pane_w * 3, pane_h + header_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    draw.text((5, 5), title, fill=(245, 245, 245), font=font)
    for i, name in enumerate(("front", "side", "wrist")):
        image = Image.fromarray(images[name]).convert("RGB").resize((pane_w, pane_h))
        canvas.paste(image, (i * pane_w, header_h))
        draw.text((i * pane_w + 4, header_h + 3), name, fill=(255, 255, 255), font=font)
    return np.asarray(canvas)


def read_verified_cases(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    found: dict[tuple[str, str], dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            outcome = "success" if row["goal_entry"].lower() == "true" else "failure"
            key = (row["policy"], outcome)
            # Keep the first verified row for each policy/outcome category.
            found.setdefault(key, row)
    required = {
        ("frozen_act", "success"), ("frozen_act", "failure"),
        ("residual", "success"), ("residual", "failure"),
    }
    missing = required - set(found)
    if missing:
        raise RuntimeError(f"Evaluation CSV does not contain required outcomes: {sorted(missing)}")
    return found


def render(output_dir: Path, act_device: str) -> list[dict[str, object]]:
    cases = read_verified_cases(EVAL_DIR / "episodes.csv")
    residual_model = PPO.load(str(RESIDUAL_CHECKPOINT), device="cpu")
    env = PuckResidualEnv(
        act_checkpoint=ACT_CHECKPOINT,
        max_episode_steps=100,
        position_y_range_m=0.22,
        act_device=act_device,
        residual_joint_cap_rad=0.0625,
        residual_joint_multiplier=1.3,
        xy_progress_weight_per_m=20.0,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    # Use the exact seeds and y starts from the paired e200 evaluation.
    for index, key in enumerate((
        ("frozen_act", "success"), ("frozen_act", "failure"),
        ("residual", "success"), ("residual", "failure"),
    )):
        policy, outcome = key
        source = cases[key]
        seed = int(source["seed"])
        puck_y = float(source["puck_start_y_m"])
        label = f"{policy}_{outcome}_y{puck_y:+.2f}"
        video_path = output_dir / f"{label}.mp4"
        obs, _ = env.reset(seed=seed, options={"puck_y": puck_y})
        frames: list[np.ndarray] = []
        done = False
        terminal: dict[str, object] = {}
        while not done:
            frames.append(stitch(env.last_images, f"{policy} | expected {outcome} | step {env.step_count:03d}"))
            if policy == "frozen_act":
                action = np.zeros(6, dtype=np.float32)
            else:
                action, _ = residual_model.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32)
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            if done:
                terminal = info["episode_metrics"]
        frames.append(stitch(env._capture_images(), f"{policy} | actual {'success' if terminal['success'] else 'failure'} | final"))
        imageio.mimsave(video_path, frames, fps=12, codec="libx264", quality=8, macro_block_size=None)
        manifest.append({
            "policy": policy,
            "expected_outcome_from_eval": outcome,
            "actual_outcome_in_render": "success" if terminal["success"] else "failure",
            "seed": seed,
            "puck_start_y_m": puck_y,
            "steps": terminal["steps"],
            "initial_distance_m": terminal["initial_distance_m"],
            "final_distance_m": terminal["final_distance_m"],
            "distance_reduction_m": terminal["distance_reduction_m"],
            "puck_displacement_xy_m": terminal["puck_displacement_xy_m"],
            "video": str(video_path.resolve()),
        })
        print(f"{label}: actual={manifest[-1]['actual_outcome_in_render']} video={video_path}", flush=True)
    env.close()
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR / "selected_rollouts")
    parser.add_argument("--act-device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    render(args.output_dir, args.act_device)


if __name__ == "__main__":
    main()

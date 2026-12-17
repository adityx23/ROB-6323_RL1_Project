"""Render all saved v2 puck residual paired evaluation episodes as videos."""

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
import torch
from stable_baselines3 import PPO

from sim.puck_residual_env_v2 import PuckResidualEnvV2


RUN_DIR = ROOT / "checkpoints/puck_residual_act60_pick_contact_200ep"
ACT_CHECKPOINT = ROOT / "checkpoints/act_puck_launch_3demo_100ep/policy_epoch_060.pt"
CHECKPOINTS = (50, 100, 150, 200)
PUCK_Y_STARTS = (-0.22, -0.11, 0.0, 0.11, 0.22)
EVAL_SEED = 20261209


def stitch(images: dict[str, np.ndarray], label: str) -> np.ndarray:
    pane_w, pane_h, header_h = 128, 128, 22
    canvas = Image.new("RGB", (pane_w * 3, pane_h + header_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    draw.text((5, 4), label, fill=(245, 245, 245), font=font)
    for i, name in enumerate(("front", "side", "wrist")):
        pane = Image.fromarray(images[name]).convert("RGB").resize((pane_w, pane_h))
        canvas.paste(pane, (i * pane_w, header_h))
        draw.text((i * pane_w + 4, header_h + 3), name, fill=(255, 255, 255), font=font)
    return np.asarray(canvas)


def expected_rows(eval_dir: Path) -> dict[tuple[str, int], dict[str, str]]:
    result: dict[tuple[str, int], dict[str, str]] = {}
    with (eval_dir / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            result[(row["policy"], int(row["case"]))] = row
    if len(result) != 10:
        raise RuntimeError(f"Expected 10 paired outcomes in {eval_dir}, got {len(result)}")
    return result


def render(output_dir: Path, act_device: str) -> list[dict[str, object]]:
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    env = PuckResidualEnvV2(
        act_checkpoint=ACT_CHECKPOINT,
        seed=EVAL_SEED,
        max_episode_steps=100,
        position_y_range_m=0.22,
        act_device=act_device,
        residual_joint_cap_rad=0.0625,
        residual_joint_multiplier=1.3,
        xy_progress_weight_per_m=20.0,
        goal_progress_weight_per_m=20.0,
        goal_overlap_bonus=10.0,
        pick_z_progress_weight_per_m=20.0,
        puck_robot_contact_bonus=10.0,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    try:
        for checkpoint_ep in CHECKPOINTS:
            checkpoint_path = RUN_DIR / f"residual_episode_{checkpoint_ep:06d}.zip"
            eval_dir = RUN_DIR / "evaluations" / f"episode_{checkpoint_ep:06d}"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            expected = expected_rows(eval_dir)
            policy_model = PPO.load(str(checkpoint_path), device="cpu")
            cp_dir = output_dir / f"episode_{checkpoint_ep:06d}"
            cp_dir.mkdir(parents=True, exist_ok=True)
            for case_index, puck_y in enumerate(PUCK_Y_STARTS, start=1):
                seed = EVAL_SEED + case_index
                for policy_name in ("frozen_act", "residual"):
                    row = expected[(policy_name, case_index)]
                    video_path = cp_dir / f"case_{case_index:02d}_y{puck_y:+.2f}_{policy_name}.mp4"
                    obs, _ = env.reset(seed=seed, options={"puck_y": puck_y})
                    done = False
                    terminal: dict[str, object] = {}
                    with imageio.get_writer(
                        video_path, fps=12.5, codec="libx264", quality=8,
                        macro_block_size=None,
                    ) as writer:
                        while not done:
                            writer.append_data(stitch(
                                env.last_images,
                                f"e{checkpoint_ep} | {policy_name} | y={puck_y:+.2f} | step {env.step_count:03d}",
                            ))
                            if policy_name == "frozen_act":
                                action = np.zeros(6, dtype=np.float32)
                            else:
                                action, _ = policy_model.predict(obs, deterministic=True)
                                action = np.asarray(action, dtype=np.float32)
                            obs, _, terminated, truncated, info = env.step(action)
                            done = bool(terminated or truncated)
                            if done:
                                terminal = info["episode_metrics"]
                        writer.append_data(stitch(
                            env._capture_images(),
                            f"e{checkpoint_ep} | {policy_name} | actual {'success' if terminal['success'] else 'failure'} | final",
                        ))
                    actual = bool(terminal["success"])
                    logged = row["goal_entry"].lower() == "true"
                    item = {
                        "checkpoint_episode": checkpoint_ep,
                        "case": case_index,
                        "policy": policy_name,
                        "seed": seed,
                        "puck_start_y_m": puck_y,
                        "logged_goal_entry": logged,
                        "rendered_goal_entry": actual,
                        "outcome_reproduced": logged == actual,
                        "puck_displacement_xy_m": terminal["puck_displacement_xy_m"],
                        "video": str(video_path.resolve()),
                    }
                    manifest.append(item)
                    print(
                        f"e{checkpoint_ep} case {case_index} {policy_name}: "
                        f"goal={actual} reproduced={logged == actual} -> {video_path.name}",
                        flush=True,
                    )
            del policy_model
    finally:
        env.close()
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN_DIR / "evaluations" / "all_rollouts")
    parser.add_argument("--act-device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    render(args.output_dir, args.act_device)


if __name__ == "__main__":
    main()

"""Evaluate a residual PPO checkpoint on randomized red-block starts.

Example:
    .venv/Scripts/python sim/evaluate_residual_ppo.py \
        --checkpoint checkpoints/residual_ppo_act_red_center_guarded_200ep/residual_final.zip \
        --episodes 10 --position-noise 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from stable_baselines3 import PPO

from sim.residual_act_ppo_env import ResidualACTPPOEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--act-checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-episode-steps", type=int, default=375)
    parser.add_argument("--position-noise", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluations" / "residual_ppo_red_square_10")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1 or args.max_episode_steps < 1:
        raise SystemExit("episodes and max-episode-steps must be positive")
    if not 0 <= args.position_noise <= 0.18:
        raise SystemExit("position-noise must be in [0, 0.18]")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Residual checkpoint not found: {args.checkpoint}")

    config_path = args.checkpoint.parent / "training_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    act_checkpoint = args.act_checkpoint or Path(config.get("act_checkpoint", ""))
    if not act_checkpoint.is_file():
        raise SystemExit(f"Frozen ACT checkpoint not found: {act_checkpoint}")
    act_device = args.act_device
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    if act_device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested for ACT, but CUDA is unavailable")

    env = ResidualACTPPOEnv(
        checkpoint=act_checkpoint,
        grasp_rewards=config.get("grasp_rewards", False),
        seed=args.seed,
        max_episode_steps=args.max_episode_steps,
        position_noise_m=args.position_noise,
        colors=("red",),
        act_device=act_device,
        residual_joint_scale_rad=float(config.get("residual_joint_scale_rad", 0.015)),
        gripper_override_threshold=float(config.get("gripper_override_threshold", 0.85)),
        gripper_override_steps=int(config.get("gripper_override_steps", 2)),
        joint_residual_penalty=float(config.get("joint_residual_penalty", 0.02)),
        gripper_residual_penalty=float(config.get("gripper_residual_penalty", 0.015)),
    )
    model = PPO.load(str(args.checkpoint), device="cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    episode_rows: list[dict] = []
    step_path = args.output / "step_diagnostics.csv"
    episode_path = args.output / "episodes.csv"
    step_fields = (
        "episode", "step", "sim_time_s", "reward",
        *(f"residual_action_{i}" for i in range(7)),
        *(f"joint_delta_rad_{i}" for i in range(6)),
        "act_gripper_closed", "commanded_gripper_closed",
        "gripper_override_count", "block_x", "block_y", "block_z",
        "pickup_distance_m", "target_distance_xy_m",
        "robot_block_contact", "robot_table_contact", "lifted",
    )
    episode_fields = (
        "episode", "success", "success_area", "episode_steps", "start_xy",
        "final_xy", "lifted", "left_black_area", "entered_target",
        "robot_block_contact", "robot_table_contact", "lift_height_m",
        "block_displacement_m", "final_pickup_distance_m",
        "final_target_distance_xy_m", "gripper_switch_count",
        "gripper_override_count", "gripper_close_override_count",
        "gripper_open_override_count", "pickup_progress_return",
        "target_progress_return", "joint_residual_cost",
        "gripper_residual_cost", "reward", "events",
    )

    try:
        with step_path.open("w", newline="", encoding="utf-8") as step_stream, episode_path.open("w", newline="", encoding="utf-8") as episode_stream:
            step_writer = csv.DictWriter(step_stream, fieldnames=step_fields)
            episode_writer = csv.DictWriter(episode_stream, fieldnames=episode_fields)
            step_writer.writeheader()
            episode_writer.writeheader()
            for episode in range(args.episodes):
                obs, reset_info = env.reset(seed=args.seed + episode)
                events: list[dict] = []
                prev_lift = False
                prev_left = False
                prev_target = False
                for step in range(args.max_episode_steps):
                    action, _ = model.predict(obs, deterministic=True)
                    clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
                    obs, reward, terminated, truncated, info = env.step(clipped_action)
                    now = float(env.data.time)
                    if info["robot_block_contact"] and not any(e["event"] == "block_contact" for e in events):
                        events.append({"event": "block_contact", "time_s": now})
                    if info["lifted"] and not prev_lift:
                        events.append({"event": "block_lifted", "time_s": now, "height_m": info["lift_height_m"]})
                    if info["left_black_area"] and not prev_left:
                        events.append({"event": "left_black_area", "time_s": now})
                    if info["entered_target"] and not prev_target:
                        events.append({"event": "entered_red_target", "time_s": now})
                    if info["success"]:
                        events.append({"event": "success", "time_s": now})
                    prev_lift = bool(info["lifted"])
                    prev_left = bool(info["left_black_area"])
                    prev_target = bool(info["entered_target"])
                    block = env.data.xpos[env.cube_body_id]
                    pickup_distance = float(np.linalg.norm(env._pinch_position() - block))
                    step_writer.writerow({
                        "episode": episode + 1,
                        "step": step + 1,
                        "sim_time_s": round(now, 4),
                        "reward": float(reward),
                        **{f"residual_action_{i}": float(clipped_action[i]) for i in range(7)},
                        **{f"joint_delta_rad_{i}": float(clipped_action[i] * env.residual_joint_scale_rad) for i in range(6)},
                        "act_gripper_closed": int(env.base_gripper_closed),
                        "commanded_gripper_closed": int(env.gripper_state),
                        "gripper_override_count": env.gripper_override_count,
                        "block_x": float(block[0]), "block_y": float(block[1]), "block_z": float(block[2]),
                        "pickup_distance_m": pickup_distance,
                        "target_distance_xy_m": env._target_distance_xy(block[:2], env._cube_center_and_half_extent()[1][:2]),
                        "robot_block_contact": int(info["robot_block_contact"]),
                        "robot_table_contact": int(info["robot_table_contact"]),
                        "lifted": int(info["lifted"]),
                    })
                    if terminated or truncated:
                        break
                terminal = info.get("episode_metrics", info)
                row = {key: terminal.get(key, "") for key in episode_fields}
                row.update({"episode": episode + 1, "start_xy": json.dumps(reset_info["start_xy"]), "final_xy": json.dumps(terminal.get("final_xy", [])), "events": json.dumps(events)})
                episode_writer.writerow(row)
                episode_rows.append({**terminal, "events": events})
                print(
                    f"Eval {episode + 1}/{args.episodes}: success={terminal.get('success')}, "
                    f"lifted={terminal.get('lifted')}, steps={terminal.get('episode_steps')}, "
                    f"start={reset_info['start_xy']}",
                    flush=True,
                )
    finally:
        env.close()

    summary = {
        "episodes": len(episode_rows),
        "deterministic": True,
        "position_noise_m": args.position_noise,
        "start_square_side_m": 2 * args.position_noise,
        "successes": sum(bool(row.get("success")) for row in episode_rows),
        "lifts": sum(bool(row.get("lifted")) for row in episode_rows),
        "left_black_area": sum(bool(row.get("left_black_area")) for row in episode_rows),
        "entered_target": sum(bool(row.get("entered_target")) for row in episode_rows),
        "episodes_csv": str(episode_path),
        "step_diagnostics_csv": str(step_path),
        "checkpoint": str(args.checkpoint.resolve()),
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Paired fixed-y evaluation for the frozen puck ACT and its PPO residual."""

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

from sim.puck_residual_env import PuckResidualEnv


DEFAULT_ACT = ROOT / "checkpoints" / "act_puck_launch_3demo_100ep" / "policy_epoch_060.pt"
DEFAULT_EVAL_Y = (-0.22, -0.11, 0.0, 0.11, 0.22)


def evaluate(
    *,
    residual_model: PPO | None,
    act_checkpoint: Path,
    output_dir: Path,
    eval_y: tuple[float, ...] = DEFAULT_EVAL_Y,
    max_episode_steps: int = 100,
    seed: int = 20261209,
    act_device: str = "auto",
    residual_joint_cap_rad: float = 0.0625,
    residual_joint_multiplier: float = 1.3,
    xy_progress_weight_per_m: float = 20.0,
    goal_progress_weight_per_m: float = 20.0,
    goal_overlap_bonus: float = 10.0,
) -> dict:
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    env = PuckResidualEnv(
        act_checkpoint=act_checkpoint,
        seed=seed,
        max_episode_steps=max_episode_steps,
        position_y_range_m=0.22,
        act_device=act_device,
        residual_joint_cap_rad=residual_joint_cap_rad,
        residual_joint_multiplier=residual_joint_multiplier,
        xy_progress_weight_per_m=xy_progress_weight_per_m,
        goal_progress_weight_per_m=goal_progress_weight_per_m,
        goal_overlap_bonus=goal_overlap_bonus,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_rows: list[dict] = []
    step_rows: list[dict] = []
    try:
        for index, puck_y in enumerate(eval_y, start=1):
            for policy_name in ("frozen_act", "residual"):
                obs, reset_info = env.reset(
                    seed=seed + index,
                    options={"puck_y": float(puck_y)},
                )
                done = False
                while not done:
                    if policy_name == "frozen_act" or residual_model is None:
                        action = np.zeros(6, dtype=np.float32)
                    else:
                        action, _ = residual_model.predict(obs, deterministic=True)
                        action = np.asarray(action, dtype=np.float32)
                    obs, reward, terminated, truncated, info = env.step(action)
                    step_rows.append({
                        "case": index,
                        "policy": policy_name,
                        "puck_start_y_m": float(puck_y),
                        "step": info["step"],
                        "time_s": info["time_s"],
                        "pinch_x_m": info["pinch_xy"][0],
                        "pinch_y_m": info["pinch_xy"][1],
                        "puck_x_m": info["puck_xy"][0],
                        "puck_y_m": info["puck_xy"][1],
                        "pinch_puck_xy_distance_m": info["pinch_puck_xy_distance_m"],
                        "xy_distance_progress_m": info["xy_distance_progress_m"],
                        "xy_progress_reward": info["xy_progress_reward"],
                        "xy_alignment_reward": info["xy_alignment_reward"],
                        "goal_distance_xy_m": info["goal_distance_xy_m"],
                        "goal_distance_progress_m": info["goal_distance_progress_m"],
                        "goal_progress_reward": info["goal_progress_reward"],
                        "goal_overlap_reward": info["goal_overlap_reward"],
                        "puck_goal_overlap": info["puck_goal_overlap"],
                        "puck_goal_overlap_event": info["puck_goal_overlap_event"],
                        "puck_goal_entry": info["puck_goal_entry"],
                        "base_gripper_closed": info["base_gripper_closed"],
                        **{f"residual_action_{j}": float(action[j]) for j in range(6)},
                        **{f"applied_joint_delta_rad_{j}": info["residual_joint_delta_rad"][j] for j in range(6)},
                    })
                    done = bool(terminated or truncated)
                terminal = info["episode_metrics"]
                episode_rows.append({
                    "case": index,
                    "policy": policy_name,
                    "seed": seed + index,
                    "puck_start_y_m": float(reset_info["puck_start_y_m"]),
                    "initial_distance_m": terminal["initial_distance_m"],
                    "final_distance_m": terminal["final_distance_m"],
                    "distance_reduction_m": terminal["distance_reduction_m"],
                    "cumulative_xy_progress_reward": terminal["reward"],
                    "puck_final_x_m": terminal["puck_final_xyz"][0],
                    "puck_final_y_m": terminal["puck_final_xyz"][1],
                    "puck_displacement_xy_m": terminal["puck_displacement_xy_m"],
                    "goal_entry": terminal["success"],
                    "steps": terminal["steps"],
                })
                print(
                    f"{policy_name} y={puck_y:+.3f}: "
                    f"distance {terminal['initial_distance_m']:.3f}->"
                    f"{terminal['final_distance_m']:.3f} m; "
                    f"goal={terminal['success']}",
                    flush=True,
                )
    finally:
        env.close()

    def write_csv(path: Path, rows: list[dict]) -> None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output_dir / "episodes.csv", episode_rows)
    write_csv(output_dir / "steps.csv", step_rows)
    by_policy = {}
    for name in ("frozen_act", "residual"):
        rows = [row for row in episode_rows if row["policy"] == name]
        by_policy[name] = {
            "episodes": len(rows),
            "mean_initial_distance_m": float(np.mean([r["initial_distance_m"] for r in rows])),
            "mean_final_distance_m": float(np.mean([r["final_distance_m"] for r in rows])),
            "mean_distance_reduction_m": float(np.mean([r["distance_reduction_m"] for r in rows])),
            "goal_entries": sum(bool(r["goal_entry"]) for r in rows),
            "mean_puck_displacement_xy_m": float(np.mean([r["puck_displacement_xy_m"] for r in rows])),
        }
    summary = {
        "act_checkpoint": str(act_checkpoint.resolve()),
        "residual_policy_evaluated": residual_model is not None,
        "episodes_per_policy": len(eval_y),
        "paired_puck_y_starts_m": list(eval_y),
        "max_episode_steps": max_episode_steps,
        "distance_reward_formula": "20 * (previous_pinch_puck_xy_distance - current_pinch_puck_xy_distance)",
        "goal_progress_reward_formula": "20 * (previous_distance_to_goal_rectangle_xy - current_distance_to_goal_rectangle_xy)",
        "goal_overlap_bonus": goal_overlap_bonus,
        "results_by_policy": by_policy,
        "episodes_csv": str((output_dir / "episodes.csv").resolve()),
        "steps_csv": str((output_dir / "steps.csv").resolve()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act-checkpoint", type=Path, default=DEFAULT_ACT)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if not args.act_checkpoint.is_file() or not args.residual_checkpoint.is_file():
        parser.error("ACT and residual checkpoints must both exist")
    model = PPO.load(str(args.residual_checkpoint), device="cpu")
    evaluate(
        residual_model=model,
        act_checkpoint=args.act_checkpoint,
        output_dir=args.output_dir,
        seed=args.seed,
        act_device=args.act_device,
    )


if __name__ == "__main__":
    main()

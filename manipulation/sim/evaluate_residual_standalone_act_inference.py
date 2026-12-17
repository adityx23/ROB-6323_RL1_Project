"""Evaluate residual ACT+PPO on the six fixed starts with standalone-ACT inference.

Uses the same frozen ACT checkpoint and residual environment as the prior
paired evaluation, but clears the reset-time ACT ensemble warm-up before each
first action. Joint temporal ensembling remains decay=0.01; gripper inference
uses the old lookahead_any_3 rule over chunk indices 0..3.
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

from sim.paired_residual_eval import _run_episode
from sim.residual_act_ppo_env import ResidualACTPPOEnv


TRAIN_CASES = (
    "red_center",
    "red_plus_y_18cm",
    "red_minus_y_18cm",
    "blue_center",
    "blue_plus_y_18cm",
    "blue_minus_y_18cm",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            encoded = {}
            for key, value in row.items():
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                elif isinstance(value, np.generic):
                    value = value.item()
                encoded[key] = (
                    json.dumps(value)
                    if isinstance(value, (dict, list, tuple)) else value
                )
            writer.writerow(encoded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-evaluation-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    source_dir = args.source_evaluation_dir.resolve()
    output = args.output.resolve()
    checkpoint = run_dir / "residual_episode_000200.zip"
    config_path = run_dir / "training_config.json"
    source_csv = source_dir / "training_starts" / "episodes.csv"
    if not checkpoint.is_file() or not config_path.is_file() or not source_csv.is_file():
        raise FileNotFoundError("Residual checkpoint, training config, or source evaluation is missing")
    existing_artifacts = [
        path for path in output.iterdir()
        if path.name not in {"eval_stdout.log", "eval_stderr.log"}
    ] if output.exists() else []
    if existing_artifacts:
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    act_checkpoint = Path(config["act_checkpoint"])
    if not act_checkpoint.is_file():
        raise FileNotFoundError(f"Frozen ACT checkpoint is missing: {act_checkpoint}")
    with source_csv.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    cases = []
    for case_name in TRAIN_CASES:
        matches = [
            row for row in source_rows
            if row["case_name"] == case_name
            and row["policy"] == "residual"
            and int(row["replicate"]) == 1
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one source row for {case_name}; got {len(matches)}")
        row = matches[0]
        cases.append({
            "case_name": case_name,
            "color": row["color"],
            "start_xy": json.loads(row["start_xy"]),
            "seed": int(row["seed"]),
        })

    torch.set_num_threads(1)
    act_device = config.get("act_device", "auto")
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PPO.load(str(checkpoint), device="cpu")
    reward = config.get("reward", {}).get("pregrasp_alignment", {})
    env = ResidualACTPPOEnv(
        checkpoint=act_checkpoint,
        grasp_rewards=bool(config.get("grasp_rewards", True)),
        pregrasp_rewards=bool(config.get("pregrasp_rewards", True)),
        seed=20261208,
        max_episode_steps=int(config.get("max_episode_steps", 375)),
        position_noise_m=0.0,
        colors=("red", "blue"),
        act_device=act_device,
        residual_joint_scale_rad=float(config.get("residual_joint_scale_rad", 0.0625)),
        residual_joint_multiplier=float(config.get("residual_joint_multiplier", 1.3)),
        gripper_override_threshold=float(config.get("gripper_override_threshold", 0.55)),
        gripper_override_steps=int(config.get("gripper_override_steps", 2)),
        joint_residual_penalty=float(config.get("joint_residual_penalty", 0.01)),
        gripper_residual_penalty=float(config.get("gripper_residual_penalty", 0.015)),
        pregrasp_hover_m=float(reward.get("hover_height_m", 0.05)),
        pregrasp_far_radius_m=float(reward.get("far_radius_m", 1.2)),
        pregrasp_near_radius_m=float(reward.get("near_radius_m", 0.05)),
        pregrasp_far_weight=float(reward.get("far_weight", 0.5)),
        pregrasp_near_weight=float(reward.get("near_weight", 4.0)),
        pregrasp_approach_weight=float(reward.get("approach_weight", 2.0)),
        pregrasp_xy_progress_weight=float(reward.get("xy_progress_weight_per_m", 10.0)),
        pregrasp_xy_10cm_bonus_per_m=float(reward.get("xy_10cm_bonus_per_m", 20.0)),
        pregrasp_xy_5cm_bonus_per_m=float(reward.get("xy_5cm_bonus_per_m", 30.0)),
        pregrasp_xy_reward_mode=reward.get("xy_reward_mode", "piecewise"),
        pregrasp_xy_exp_extra_weight_per_m=float(reward.get("xy_exponential_extra_weight_per_m", 170.0)),
        pregrasp_xy_exp_decay_m=float(reward.get("xy_exponential_decay_m", 0.05)),
        near_block_toggle_penalty=float(reward.get("near_block_toggle_penalty_per_event", 0.25)),
        grasp_loss_penalty=float(reward.get("grasp_loss_penalty_per_event", 5.0)),
        grasp_retention_reward_per_step=float(reward.get("grasp_retention_reward_per_decision", 0.02)),
        regrasp_bonus_per_event=float(reward.get("regrasp_bonus_per_confirmed_event", 0.5)),
        regrasp_bonus_cap=float(reward.get("regrasp_bonus_cap_per_episode", 3.0)),
        alignment_reward_enabled=bool(config.get("alignment_reward_enabled", False)),
        stable_grasp_bonus=float(reward.get("stable_grasp_bonus", 2.0)),
        grasp_attempt_radius_m=float(reward.get("grasp_attempt_radius_m", 0.10)),
        grasp_attempt_timeout_s=float(reward.get("grasp_attempt_timeout_s", 0.60)),
        empty_target_entry_penalty=float(config.get("empty_target_entry_penalty", 100.0)),
        wrong_target_held_entry_penalty=float(config.get("wrong_target_held_entry_penalty", 100.0)),
    )

    episode_rows = []
    step_rows = []
    try:
        for index, case in enumerate(cases, start=1):
            metrics = _run_episode(
                env,
                model,
                color=case["color"],
                seed=case["seed"],
                start_xy=tuple(case["start_xy"]),
                video_path=None,
                reset_ensemble_before_first_action=True,
            )
            diagnostics = metrics.pop("action_diagnostics", [])
            metrics.pop("video_file", None)
            episode = {
                "case_name": case["case_name"],
                "color": case["color"],
                "start_xy": case["start_xy"],
                "seed": case["seed"],
                "policy": "residual",
                **metrics,
            }
            episode_rows.append(episode)
            for row in diagnostics:
                step_rows.append({
                    "case_name": case["case_name"],
                    "color": case["color"],
                    "seed": case["seed"],
                    "policy": "residual",
                    **row,
                })
            print(
                f"[{index}/6] {case['case_name']}: "
                f"lifted={metrics.get('lifted')}, "
                f"entered={metrics.get('entered_target')}, "
                f"placed={metrics.get('success')}",
                flush=True,
            )
    finally:
        env.close()

    write_csv(output / "episodes.csv", episode_rows)
    write_csv(output / "action_diagnostics.csv", step_rows)
    by_case = {
        row["case_name"]: {
            "success": bool(row.get("success")),
            "lifted": bool(row.get("lifted")),
            "entered_target": bool(row.get("entered_target")),
            "left_black_area": bool(row.get("left_black_area")),
            "robot_block_contact": bool(row.get("robot_block_contact")),
            "robot_table_contact": bool(row.get("robot_table_contact")),
            "failed_grasp_attempts": int(row.get("failed_grasp_attempts", 0)),
        }
        for row in episode_rows
    }
    summary = {
        "residual_checkpoint": str(checkpoint),
        "frozen_act_checkpoint": str(act_checkpoint),
        "episodes": len(episode_rows),
        "strict_placement_successes": sum(bool(row.get("success")) for row in episode_rows),
        "lifted": sum(bool(row.get("lifted")) for row in episode_rows),
        "entered_target": sum(bool(row.get("entered_target")) for row in episode_rows),
        "cases": by_case,
        "inference_profile": {
            "joint_temporal_ensemble": True,
            "joint_ensemble_decay": 0.01,
            "gripper_strategy": "lookahead_any_3",
            "gripper_horizon_chunk_indices": [0, 1, 2, 3],
            "ensemble_reset_before_first_action": True,
            "same_replicate_one_starts_and_seeds_as_prior_eval": True,
            "videos_saved": False,
        },
        "episodes_csv": str(output / "episodes.csv"),
        "action_diagnostics_csv": str(output / "action_diagnostics.csv"),
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

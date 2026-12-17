"""Render representative failures for training-start cases with 0/5 success.

Loads replicate 1's exact color, start position, and seed from a prior paired
evaluation, then records one stitched front/side/wrist video per failed
policy/case combination.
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

import torch
from stable_baselines3 import PPO

from sim.paired_residual_eval import _run_episode
from sim.residual_act_ppo_env import ResidualACTPPOEnv


FAILURE_GROUPS = (
    ("red_plus_y_18cm", "residual"),
    ("red_plus_y_18cm", "frozen_act"),
    ("blue_plus_y_18cm", "residual"),
    ("blue_minus_y_18cm", "residual"),
    ("blue_minus_y_18cm", "frozen_act"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    eval_dir = args.evaluation_dir.resolve()
    output = args.output.resolve()
    residual_path = run_dir / "residual_episode_000200.zip"
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    act_path = Path(config["act_checkpoint"])
    source_csv = eval_dir / "training_starts" / "episodes.csv"
    if not residual_path.is_file() or not act_path.is_file() or not source_csv.is_file():
        raise FileNotFoundError("Residual, ACT, or source evaluation file is missing")
    existing_artifacts = [
        path for path in output.iterdir()
        if path.name not in {"render_stdout.log", "render_stderr.log"}
    ] if output.exists() else []
    if existing_artifacts:
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    with source_csv.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    selected = []
    for case_name, policy_name in FAILURE_GROUPS:
        matches = [
            row for row in source_rows
            if row["case_name"] == case_name
            and row["policy"] == policy_name
            and int(row["replicate"]) == 1
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one replicate-1 row for {case_name}/{policy_name}; found {len(matches)}")
        row = matches[0]
        if row["success"].lower() == "true":
            raise ValueError(f"Selected replicate unexpectedly succeeded: {case_name}/{policy_name}")
        selected.append({
            "case_name": case_name,
            "policy": policy_name,
            "color": row["color"],
            "seed": int(row["seed"]),
            "start_xy": json.loads(row["start_xy"]),
            "previous_success": row["success"].lower() == "true",
            "previous_lifted": row["lifted"].lower() == "true",
            "previous_entered_target": row["entered_target"].lower() == "true",
        })

    torch.set_num_threads(1)
    device = config.get("act_device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PPO.load(str(residual_path), device="cpu")
    reward = config.get("reward", {}).get("pregrasp_alignment", {})
    env = ResidualACTPPOEnv(
        checkpoint=act_path,
        grasp_rewards=bool(config.get("grasp_rewards", True)),
        pregrasp_rewards=bool(config.get("pregrasp_rewards", True)),
        seed=20261208,
        max_episode_steps=int(config.get("max_episode_steps", 375)),
        position_noise_m=0.0,
        colors=("red", "blue"),
        act_device=device,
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

    rendered = []
    try:
        for index, item in enumerate(selected, start=1):
            policy = model if item["policy"] == "residual" else None
            video_path = output / (
                f"{index:02d}_{item['case_name']}_rep1_{item['policy']}.mp4"
            )
            result = _run_episode(
                env,
                policy,
                color=item["color"],
                seed=item["seed"],
                video_path=video_path,
                start_xy=tuple(item["start_xy"]),
            )
            result.pop("action_diagnostics", None)
            rendered.append({**item, **result, "video_path": str(video_path)})
            print(
                f"[{index}/5] {item['case_name']} {item['policy']}: "
                f"lifted={result.get('lifted')}, entered={result.get('entered_target')}, "
                f"placed={result.get('success')} -> {video_path}",
                flush=True,
            )
    finally:
        env.close()

    (output / "manifest.json").write_text(json.dumps({
        "source_evaluation": str(eval_dir),
        "residual_checkpoint": str(residual_path),
        "frozen_act_checkpoint": str(act_path),
        "selection": "one replicate-1 rollout for each case/policy group with 0/5 success",
        "videos_are_stitched_front_side_wrist": True,
        "fps": 6.25,
        "results": rendered,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

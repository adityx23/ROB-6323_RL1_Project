"""Paired evaluation of the best no-alignment pick/place residual.

Runs five repeats per six demonstration starts and fifty balanced-color
random XY starts. Each residual and frozen-ACT pair gets the exact same seed
and start. Videos are omitted; episode events and per-step action diagnostics
are retained.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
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
    ("red_center", "red", (0.0, 0.0)),
    ("red_plus_y_18cm", "red", (0.0, 0.18)),
    ("red_minus_y_18cm", "red", (0.0, -0.18)),
    ("blue_center", "blue", (0.0, 0.0)),
    ("blue_plus_y_18cm", "blue", (0.0, 0.18)),
    ("blue_minus_y_18cm", "blue", (0.0, -0.18)),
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
                encoded[key] = json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
            writer.writerow(encoded)


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for case_name in dict.fromkeys(row["case_name"] for row in rows):
        summary[case_name] = {}
        for policy in ("residual", "frozen_act"):
            subset = [row for row in rows if row["case_name"] == case_name and row["policy"] == policy]
            summary[case_name][policy] = {
                "episodes": len(subset),
                "strict_placement_success": sum(bool(row.get("success")) for row in subset),
                "lifted": sum(bool(row.get("lifted")) for row in subset),
                "entered_target": sum(bool(row.get("entered_target")) for row in subset),
                "left_black_area": sum(bool(row.get("left_black_area")) for row in subset),
                "stable_bilateral_grasp_episodes": sum(
                    any(event.get("event") == "stable_bilateral_grasp" for event in row.get("events", []))
                    for row in subset
                ),
                "robot_block_contact_episodes": sum(bool(row.get("robot_block_contact")) for row in subset),
                "robot_table_contact_episodes": sum(bool(row.get("robot_table_contact")) for row in subset),
                "failed_grasp_attempts": sum(int(row.get("failed_grasp_attempts") or 0) for row in subset),
            }
    pair_groups = defaultdict(dict)
    for row in rows:
        pair_groups[(row["case_name"], row["replicate"])][row["policy"]] = bool(row.get("success"))
    residual_only = act_only = both = neither = 0
    for pair in pair_groups.values():
        residual_success = pair.get("residual", False)
        act_success = pair.get("frozen_act", False)
        if residual_success and act_success:
            both += 1
        elif residual_success:
            residual_only += 1
        elif act_success:
            act_only += 1
        else:
            neither += 1
    summary["paired_outcomes"] = {
        "pairs": len(pair_groups),
        "both_success": both,
        "residual_only_success": residual_only,
        "frozen_act_only_success": act_only,
        "both_fail": neither,
    }
    return summary


def run_suite(env, model, cases, *, suite: str, out_dir: Path, seed_base: int,
              max_episode_steps: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict] = []
    steps: list[dict] = []
    total_pairs = len(cases)
    for index, (case_name, color, start_xy, replicate) in enumerate(cases):
        seed = seed_base + index
        for policy_name, policy in (("residual", model), ("frozen_act", None)):
            metrics = _run_episode(
                env,
                policy,
                color=color,
                seed=seed,
                video_path=None,
                start_xy=start_xy,
            )
            action_diagnostics = metrics.pop("action_diagnostics", [])
            metrics.pop("video_file", None)
            episode = {
                "suite": suite,
                "case_name": case_name,
                "case_index": index + 1,
                "replicate": replicate,
                "color": color,
                "seed": seed,
                "policy": policy_name,
                **metrics,
            }
            episodes.append(episode)
            for action_row in action_diagnostics:
                steps.append({
                    "suite": suite,
                    "case_name": case_name,
                    "case_index": index + 1,
                    "replicate": replicate,
                    "color": color,
                    "seed": seed,
                    "policy": policy_name,
                    **action_row,
                })
            print(
                f"{suite} [{index + 1}/{total_pairs}] {case_name} rep {replicate} "
                f"{policy_name}: lifted={metrics.get('lifted')}, "
                f"entered={metrics.get('entered_target')}, placed={metrics.get('success')}",
                flush=True,
            )
    write_csv(out_dir / "episodes.csv", episodes)
    write_csv(out_dir / "action_diagnostics.csv", steps)
    (out_dir / "results.json").write_text(
        json.dumps({
            "suite": suite,
            "pairs": len(cases),
            "episodes_per_policy": len(cases),
            "max_episode_steps": max_episode_steps,
            "same_start_and_seed_for_both_policies": True,
            "rollout_videos_saved": False,
            "results_by_case": summarize(episodes),
        }, indent=2),
        encoding="utf-8",
    )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-repeats", type=int, default=5)
    parser.add_argument("--random-episodes", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.training_repeats < 1 or args.random_episodes < 1:
        raise SystemExit("repeat counts must be positive")
    run_dir = args.run_dir.resolve()
    checkpoint = run_dir / "residual_episode_000200.zip"
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    act_checkpoint = Path(config["act_checkpoint"])
    if not checkpoint.is_file() or not act_checkpoint.is_file():
        raise FileNotFoundError("Requested residual or frozen ACT checkpoint is missing")

    torch.set_num_threads(1)
    act_device = config.get("act_device", "auto")
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PPO.load(str(checkpoint), device="cpu")
    env = ResidualACTPPOEnv(
        checkpoint=act_checkpoint,
        grasp_rewards=bool(config.get("grasp_rewards", True)),
        pregrasp_rewards=bool(config.get("pregrasp_rewards", True)),
        seed=args.random_seed,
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
        pregrasp_hover_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("hover_height_m", 0.05)),
        pregrasp_far_radius_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("far_radius_m", 1.2)),
        pregrasp_near_radius_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("near_radius_m", 0.05)),
        pregrasp_far_weight=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("far_weight", 0.5)),
        pregrasp_near_weight=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("near_weight", 4.0)),
        pregrasp_approach_weight=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("approach_weight", 2.0)),
        pregrasp_xy_progress_weight=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("xy_progress_weight_per_m", 10.0)),
        pregrasp_xy_10cm_bonus_per_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("xy_10cm_bonus_per_m", 20.0)),
        pregrasp_xy_5cm_bonus_per_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("xy_5cm_bonus_per_m", 30.0)),
        pregrasp_xy_reward_mode=config.get("reward", {}).get("pregrasp_alignment", {}).get("xy_reward_mode", "piecewise"),
        pregrasp_xy_exp_extra_weight_per_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("xy_exponential_extra_weight_per_m", 170.0)),
        pregrasp_xy_exp_decay_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("xy_exponential_decay_m", 0.05)),
        near_block_toggle_penalty=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("near_block_toggle_penalty_per_event", 0.25)),
        grasp_loss_penalty=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("grasp_loss_penalty_per_event", 5.0)),
        grasp_retention_reward_per_step=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("grasp_retention_reward_per_decision", 0.02)),
        regrasp_bonus_per_event=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("regrasp_bonus_per_confirmed_event", 0.5)),
        regrasp_bonus_cap=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("regrasp_bonus_cap_per_episode", 3.0)),
        alignment_reward_enabled=bool(config.get("alignment_reward_enabled", False)),
        stable_grasp_bonus=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("stable_grasp_bonus", 2.0)),
        grasp_attempt_radius_m=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("grasp_attempt_radius_m", 0.10)),
        grasp_attempt_timeout_s=float(config.get("reward", {}).get("pregrasp_alignment", {}).get("grasp_attempt_timeout_s", 0.60)),
        empty_target_entry_penalty=float(config.get("empty_target_entry_penalty", 100.0)),
        wrong_target_held_entry_penalty=float(config.get("wrong_target_held_entry_penalty", 100.0)),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    train_cases = [
        (name, color, start_xy, replicate)
        for name, color, start_xy in TRAIN_CASES
        for replicate in range(1, args.training_repeats + 1)
    ]
    rng = np.random.default_rng(args.random_seed)
    random_colors = np.array(["red"] * (args.random_episodes // 2)
                             + ["blue"] * (args.random_episodes - args.random_episodes // 2))
    rng.shuffle(random_colors)
    random_xy = rng.uniform(-0.05, 0.05, size=(args.random_episodes, 2))
    random_cases = [
        (f"random_xy_{index + 1:02d}", str(random_colors[index]),
         (float(random_xy[index, 0]), float(random_xy[index, 1])), index + 1)
        for index in range(args.random_episodes)
    ]
    try:
        train_rows = run_suite(
            env, model, train_cases, suite="training_starts_5_each", 
            out_dir=args.output / "training_starts", seed_base=args.random_seed + 1000,
            max_episode_steps=env.max_episode_steps,
        )
        random_rows = run_suite(
            env, model, random_cases, suite="random_xy_50", 
            out_dir=args.output / "random_xy", seed_base=args.random_seed + 2000,
            max_episode_steps=env.max_episode_steps,
        )
    finally:
        env.close()

    (args.output / "random_starts.json").write_text(json.dumps({
        "distribution": "uniform independent x,y in [-0.05,+0.05] meters",
        "color_allocation": "balanced red/blue, shuffled by random_seed",
        "random_seed": args.random_seed,
        "episodes_per_policy": args.random_episodes,
        "starts": [
            {"case_name": name, "color": color, "start_xy_m": list(start_xy), "replicate": replicate}
            for name, color, start_xy, replicate in random_cases
        ],
    }, indent=2), encoding="utf-8")
    overall = {
        "residual_checkpoint": str(checkpoint),
        "frozen_act_checkpoint": str(act_checkpoint),
        "same_start_seed_per_policy_pair": True,
        "rollout_videos_saved": False,
        "training_start_cases": summarize(train_rows),
        "random_xy_cases": summarize(random_rows),
    }
    (args.output / "results.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == "__main__":
    main()

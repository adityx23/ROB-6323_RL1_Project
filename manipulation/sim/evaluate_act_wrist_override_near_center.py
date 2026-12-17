"""Compare frozen ACT alone with ACT plus near-center wrist RGB-D servo."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from sim.evaluate_residual_wrist_override import (
    ROOT,
    _run_episode,
    _serialize_csv,
)
from sim.residual_act_ppo_env import COLORS, ResidualACTPPOEnv


DEFAULT_ACT = (
    ROOT / "checkpoints" / "backups" / "act_ur5e_bs4_100ep_lossfix_ensemble"
    / "policy_epoch_100.pt"
)
DEFAULT_OUTPUT = (
    ROOT / "checkpoints" / "residual_ppo_pregrasp_1cm_from400_50ep"
    / "act_wrist_override_same_starts"
)


def run_evaluation(args: argparse.Namespace) -> dict:
    act_device = args.act_device
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"

    # Use the exact environment, ACT checkpoint, RGB-D trigger and override
    # settings used in the matched residual-policy evaluation.
    env = ResidualACTPPOEnv(
        checkpoint=args.act_checkpoint,
        grasp_rewards=True,
        pregrasp_rewards=True,
        seed=args.seed,
        max_episode_steps=args.episode_steps,
        position_noise_m=args.position_noise,
        colors=COLORS[:2],
        act_device=act_device,
        residual_joint_scale_rad=0.03,
        residual_joint_multiplier=1.3,
        gripper_override_threshold=0.55,
        gripper_override_steps=2,
        joint_residual_penalty=0.02,
        gripper_residual_penalty=0.015,
        pregrasp_hover_m=0.05,
        pregrasp_far_radius_m=1.2,
        pregrasp_near_radius_m=0.01,
        pregrasp_far_weight=0.5,
        pregrasp_near_weight=4.0,
        grasp_far_radius_m=0.8,
        grasp_near_radius_m=0.04,
        grasp_far_weight=0.25,
        grasp_near_weight=0.75,
        stable_grasp_bonus=2.0,
        grasp_attempt_radius_m=0.10,
        grasp_attempt_timeout_s=0.60,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    video_dir = args.output / "rollout_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict] = []
    events: list[dict] = []
    diagnostics: list[dict] = []

    try:
        case_index = 0
        for color in COLORS[:2]:
            for replicate in range(args.episodes_per_color):
                seed = args.seed + case_index
                case_index += 1
                for use_override in (False, True):
                    label = "act_wrist_override" if use_override else "act_unmodified"
                    video_path = video_dir / (
                        f"case_{case_index:02d}_{color}_seed_{seed}_{label}.mp4"
                    )
                    print(
                        f"Starting {color} case {replicate + 1}/"
                        f"{args.episodes_per_color}: {label}",
                        flush=True,
                    )
                    result, event_log, action_log = _run_episode(
                        env,
                        residual_policy=None,  # ACT only; no PPO residual vector.
                        color=color,
                        seed=seed,
                        output_video=video_path,
                        wrist_override=use_override,
                        episode_steps=args.episode_steps,
                        trigger_center_radius_m=args.trigger_center_radius_m,
                        policy_name="act",
                    )
                    result["case"] = case_index
                    episodes.append(result)
                    events.extend({
                        "case": case_index,
                        "color": color,
                        "seed": seed,
                        "policy_mode": result["policy_mode"],
                        **event,
                    } for event in event_log)
                    diagnostics.extend({
                        "case": case_index,
                        "color": color,
                        "seed": seed,
                        "policy_mode": result["policy_mode"],
                        **row,
                    } for row in action_log)
                    print(
                        f"  {label}: success={result.get('success')}, "
                        f"lifted={result.get('lifted')}, "
                        f"video={video_path.name}",
                        flush=True,
                    )
    finally:
        env.close()

    episodes_path = args.output / "episodes.csv"
    events_path = args.output / "events.csv"
    diagnostics_path = args.output / "action_diagnostics.csv"
    _serialize_csv(episodes_path, episodes)
    _serialize_csv(events_path, events)
    _serialize_csv(diagnostics_path, diagnostics)

    modes = {}
    for mode in ("act_unmodified", "act_wrist_override"):
        group = [row for row in episodes if row["policy_mode"] == mode]
        modes[mode] = {
            "episodes": len(group),
            "successes": sum(bool(row.get("success")) for row in group),
            "lifts": sum(bool(row.get("lifted")) for row in group),
            "left_black_area": sum(bool(row.get("left_black_area")) for row in group),
            "entered_target": sum(bool(row.get("entered_target")) for row in group),
            "robot_table_contact": sum(bool(row.get("robot_table_contact")) for row in group),
        }
    paired = []
    for case in range(1, 2 * args.episodes_per_color + 1):
        case_rows = [row for row in episodes if int(row["case"]) == case]
        raw = next(row for row in case_rows if row["policy_mode"] == "act_unmodified")
        override = next(row for row in case_rows if row["policy_mode"] == "act_wrist_override")
        paired.append((bool(raw.get("success")), bool(override.get("success"))))

    summary = {
        "controller": "frozen ACT only; no PPO residual policy is loaded or applied",
        "episodes_per_color": args.episodes_per_color,
        "matched_starts": len(paired),
        "total_rollouts": len(episodes),
        "seed_base": args.seed,
        "position_noise_m": args.position_noise,
        "trigger_center_radius_m": args.trigger_center_radius_m,
        "xy_align_tolerance_m": 0.008,
        "handoff_tolerance_m": 0.012,
        "act_checkpoint": str(args.act_checkpoint.resolve()),
        "policy_modes": modes,
        "paired_outcomes": {
            "both_success": sum(raw and override for raw, override in paired),
            "act_only_success": sum(raw and not override for raw, override in paired),
            "override_only_success": sum(not raw and override for raw, override in paired),
            "both_fail": sum(not raw and not override for raw, override in paired),
        },
        "episodes_csv": str(episodes_path.resolve()),
        "events_csv": str(events_path.resolve()),
        "action_diagnostics_csv": str(diagnostics_path.resolve()),
        "rollout_video_dir": str(video_dir.resolve()),
        "rollout_videos": len(episodes),
        "episodes": episodes,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act-checkpoint", type=Path, default=DEFAULT_ACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes-per-color", type=int, default=5)
    parser.add_argument("--episode-steps", type=int, default=375)
    parser.add_argument("--position-noise", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261400)
    parser.add_argument("--trigger-center-radius-m", type=float, default=0.05)
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.episodes_per_color < 1 or args.episode_steps < 1
            or args.position_noise < 0 or args.trigger_center_radius_m <= 0):
        raise SystemExit("episodes, position noise and trigger radius must be valid positive values")
    if not args.act_checkpoint.is_file():
        raise SystemExit(f"ACT checkpoint not found: {args.act_checkpoint}")
    results = run_evaluation(args)
    print("\nACT near-center override comparison:")
    for mode, metrics in results["policy_modes"].items():
        print(
            f"  {mode}: {metrics['successes']}/{metrics['episodes']} placements, "
            f"{metrics['lifts']} lifts, {metrics['robot_table_contact']} table contacts"
        )
    print(f"Paired outcomes: {results['paired_outcomes']}")
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()

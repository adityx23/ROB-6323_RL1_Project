"""Paired ACT/residual evaluation on the six fixed demonstration starts.

Runs 20 replicates for each of red/blue x (center, +18 cm Y, -18 cm Y).
Each ACT/residual pair receives the same exact block start and seed. Stitched
front/side/wrist videos and per-episode event data are saved together.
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

from sim.paired_residual_eval import EPISODE_FIELDS, _run_episode
from sim.residual_act_ppo_env import ResidualACTPPOEnv


CASES = (
    ("red_center_to_red", "red", (0.0, 0.0)),
    ("red_plus_y_to_red", "red", (0.0, 0.18)),
    ("red_minus_y_to_red", "red", (0.0, -0.18)),
    ("blue_center_to_blue", "blue", (0.0, 0.0)),
    ("blue_plus_y_to_blue", "blue", (0.0, 0.18)),
    ("blue_minus_y_to_blue", "blue", (0.0, -0.18)),
)

CORNER_CASES = (
    ("red_minus_x_minus_y", "red", (-0.05, -0.05)),
    ("red_minus_x_plus_y", "red", (-0.05, 0.05)),
    ("red_plus_x_minus_y", "red", (0.05, -0.05)),
    ("red_plus_x_plus_y", "red", (0.05, 0.05)),
    ("blue_minus_x_minus_y", "blue", (-0.05, -0.05)),
    ("blue_minus_x_plus_y", "blue", (-0.05, 0.05)),
    ("blue_plus_x_minus_y", "blue", (0.05, -0.05)),
    ("blue_plus_x_plus_y", "blue", (0.05, 0.05)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--act-checkpoint", type=Path)
    parser.add_argument("--episodes-per-case", type=int, default=20)
    parser.add_argument("--case-set", choices=("demo", "corners"), default="demo")
    parser.add_argument("--max-episode-steps", type=int, default=375)
    parser.add_argument("--seed", type=int, default=20261300)
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes_per_case < 1:
        raise SystemExit("episodes-per-case must be positive")
    cases = CASES if args.case_set == "demo" else CORNER_CASES
    config_path = args.checkpoint.parent / "training_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    act_checkpoint = args.act_checkpoint or Path(config["act_checkpoint"])
    if not args.checkpoint.is_file() or not act_checkpoint.is_file():
        raise SystemExit("Could not find the requested PPO or frozen ACT checkpoint")
    act_device = args.act_device
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    if act_device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested for ACT, but CUDA is unavailable")

    args.output.mkdir(parents=True, exist_ok=True)
    video_dir = args.output / "rollout_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(args.checkpoint), device="cpu")
    env = ResidualACTPPOEnv(
        checkpoint=act_checkpoint,
        grasp_rewards=bool(config.get("grasp_rewards", False)),
        seed=args.seed,
        max_episode_steps=args.max_episode_steps,
        position_noise_m=0.0,
        colors=("red", "blue"),
        act_device=act_device,
        residual_joint_scale_rad=float(config.get("residual_joint_scale_rad", 0.015)),
        gripper_override_threshold=float(config.get("gripper_override_threshold", 0.85)),
        gripper_override_steps=int(config.get("gripper_override_steps", 2)),
        joint_residual_penalty=float(config.get("joint_residual_penalty", 0.02)),
        gripper_residual_penalty=float(config.get("gripper_residual_penalty", 0.015)),
    )

    fields = ("demo_case", "replicate", *EPISODE_FIELDS)
    rows: list[dict] = []
    try:
        total = len(cases) * args.episodes_per_case
        done = 0
        for case_index, (case_name, color, start_xy) in enumerate(cases):
            for replicate in range(args.episodes_per_case):
                seed = args.seed + case_index * args.episodes_per_case + replicate
                for policy_name, policy in (("residual", model), ("frozen_act", None)):
                    video_path = video_dir / (
                        f"{case_name}_rep_{replicate + 1:02d}_seed_{seed}_{policy_name}.mp4"
                    )
                    metrics = _run_episode(
                        env,
                        policy,
                        color=color,
                        seed=seed,
                        video_path=video_path,
                        start_xy=start_xy,
                    )
                    rows.append({
                        "demo_case": case_name,
                        "replicate": replicate + 1,
                        "case": case_index + 1,
                        "color": color,
                        "seed": seed,
                        "policy": policy_name,
                        **metrics,
                    })
                    done += 1
                    print(
                        f"[{done}/{2 * total}] {case_name} {replicate + 1}/"
                        f"{args.episodes_per_case} {policy_name}: "
                        f"contact={metrics.get('robot_block_contact')}, "
                        f"lifted={metrics.get('lifted')}, "
                        f"entered_target={metrics.get('entered_target')}, "
                        f"placed={metrics.get('success')}",
                        flush=True,
                    )
    finally:
        env.close()

    with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key, "") for key in fields}
            for key in ("start_xy", "final_xy", "events"):
                out[key] = json.dumps(row.get(key, []))
            writer.writerow(out)

    summary = {
        "episodes_per_case_per_policy": args.episodes_per_case,
        "case_set": args.case_set,
        "case_count": len(cases),
        "episodes_per_policy": len(cases) * args.episodes_per_case,
        "paired_episode_pairs": len(cases) * args.episodes_per_case,
        "max_episode_steps": args.max_episode_steps,
        "fixed_start_offsets_from_black_center_m": {
            name: list(start_xy) for name, _, start_xy in cases
        },
        "same_seed_and_start_for_both_policies": True,
        "policies": {"residual": str(args.checkpoint), "frozen_act": str(act_checkpoint)},
        "cases": {},
        "videos": len(rows),
        "video_dir": str(video_dir),
        "episodes_csv": str(args.output / "episodes.csv"),
    }
    for case_name, _, _ in cases:
        summary["cases"][case_name] = {}
        for policy_name in ("residual", "frozen_act"):
            subset = [r for r in rows if r["demo_case"] == case_name and r["policy"] == policy_name]
            summary["cases"][case_name][policy_name] = {
                "contact_picked": sum(bool(r.get("robot_block_contact")) for r in subset),
                "lifted": sum(bool(r.get("lifted")) for r in subset),
                "entered_target": sum(bool(r.get("entered_target")) for r in subset),
                "strict_placement_success": sum(bool(r.get("success")) for r in subset),
                "episodes": len(subset),
            }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["cases"], indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Evaluate a fine-tuned ACT checkpoint on matched red/blue center and offset starts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = (
    ("center", 0.0, 0.0),
    ("corner_minus_x_minus_y", -0.05, -0.05),
    ("corner_minus_x_plus_y", -0.05, 0.05),
    ("corner_plus_x_minus_y", 0.05, -0.05),
    ("corner_plus_x_plus_y", 0.05, 0.05),
    ("y_plus_18cm", 0.0, 0.18),
    ("y_minus_18cm", 0.0, -0.18),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    position_arg = ";".join(f"{x:.2f},{y:.2f}" for _, x, y in POSITIONS)
    color_runs = (
        ("red", "red_center_to_red"),
        ("blue", "blue_center_to_blue"),
    )
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    combined_episodes: list[dict] = []
    per_color: dict[str, dict] = {}
    for color, case in color_runs:
        color_dir = args.output_dir / color
        command = [
            sys.executable, "-m", "sim.evaluate_act",
            "--checkpoint", str(args.checkpoint.resolve()),
            "--case", case,
            "--episodes", str(len(POSITIONS)),
            "--start-positions", position_arg,
            "--max-seconds", "30",
            "--control-rate", "12.5",
            "--save-rollouts", str(len(POSITIONS)),
            "--device", args.device,
            "--output-dir", str(color_dir),
        ]
        print(f"Running {color}: {len(POSITIONS)} explicit starts with saved videos", flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        summary = json.loads((color_dir / "results.json").read_text(encoding="utf-8"))
        per_color[color] = {
            "episodes": summary["episodes_completed"],
            "successes": summary["successes"],
            "success_rate": summary["success_rate"],
            "lifted": summary["lifted_count"],
            "entered_target": summary["entered_target_area_count"],
            "results_file": str((color_dir / "results.json").resolve()),
            "rollout_video_dir": str((color_dir / "rollout_videos").resolve()),
        }
        for label, x, y in POSITIONS:
            episode = dict(summary["episodes"][len(combined_episodes) % len(POSITIONS)])
            episode["grid_position"] = label
            episode["block_start_world_xy_m"] = [x, y]
            combined_episodes.append(episode)

    total = len(combined_episodes)
    combined = {
        "checkpoint": str(args.checkpoint.resolve()),
        "source_dataset": "datasets/pick_place_corners_v2",
        "episodes": total,
        "episodes_per_color": len(POSITIONS),
        "start_positions_xy_m": [
            {"label": label, "xy": [x, y]} for label, x, y in POSITIONS
        ],
        "successes": sum(bool(row["success"]) for row in combined_episodes),
        "success_rate": sum(bool(row["success"]) for row in combined_episodes) / total,
        "lifted_count": sum(bool(row["block_lifted_from_table"]) for row in combined_episodes),
        "entered_target_area_count": sum(bool(row["block_entered_target_area"]) for row in combined_episodes),
        "gripper_lookahead_steps": 3,
        "colors": per_color,
        "rollouts_saved": sum(bool(row.get("video_file")) for row in combined_episodes),
        "episodes_detail": combined_episodes,
    }
    results_path = args.output_dir / "overall_results.json"
    results_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    csv_path = args.output_dir / "episodes.csv"
    fields = []
    for row in combined_episodes:
        for key in row:
            if key not in fields:
                fields.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in combined_episodes:
            writer.writerow({
                key: json.dumps(value) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })
    print(json.dumps({
        "episodes": total,
        "successes": combined["successes"],
        "success_rate": combined["success_rate"],
        "per_color": per_color,
        "rollouts_saved": combined["rollouts_saved"],
        "results": str(results_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

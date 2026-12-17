"""Paired random-Y puck evaluation of one residual checkpoint vs frozen ACT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO

from sim.evaluate_puck_residual_v2 import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--act-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--train-config", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("count must be positive")
    config = json.loads(args.train_config.read_text(encoding="utf-8"))
    starts = np.random.default_rng(args.seed).uniform(-0.22, 0.22, size=args.count)
    model = PPO.load(str(args.residual_checkpoint), device="cpu")
    summary = evaluate(
        residual_model=model,
        act_checkpoint=args.act_checkpoint,
        output_dir=args.output_dir,
        eval_y=tuple(float(value) for value in starts),
        max_episode_steps=int(config["max_episode_steps"]),
        seed=args.seed,
        act_device=config.get("act_device", "auto"),
        residual_joint_cap_rad=float(config["action"]["joint_correction_cap_rad"]),
        residual_joint_multiplier=float(config["action"]["joint_multiplier"]),
        xy_progress_weight_per_m=float(config["reward"]["weights"]["pinch_puck_progress_per_m"]),
        goal_progress_weight_per_m=float(config["reward"]["weights"]["puck_goal_progress_per_m"]),
        goal_overlap_bonus=float(config["reward"]["weights"]["one_time_goal_overlap_bonus"]),
        pick_z_progress_weight_per_m=float(config["reward"]["weights"]["gated_downward_z_progress_per_m"]),
        puck_robot_contact_bonus=float(config["reward"]["weights"]["one_time_robot_puck_contact_bonus"]),
    )
    rows = {policy: [] for policy in ("residual", "frozen_act")}
    with (args.output_dir / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        import csv
        rows_raw = csv.DictReader(stream)
        for row in rows_raw:
            rows[row["policy"]].append(row)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True)
    for ax, policy, title in (
        (axes[0], "frozen_act", "Frozen puck ACT"),
        (axes[1], "residual", "Residual e100"),
    ):
        data = rows[policy]
        y_cm = np.array([float(row["puck_start_y_m"]) * 100 for row in data])
        success = np.array([row["goal_entry"].lower() == "true" for row in data])
        ax.axhline(0, color="#444444", linewidth=2.0, zorder=1)
        ax.scatter(y_cm[success], np.zeros(success.sum()), color="#2ca02c", s=70,
                   label=f"Goal entry ({success.sum()}/50)", edgecolors="black", linewidths=0.3)
        ax.scatter(y_cm[~success], np.zeros((~success).sum()), color="#d62728", s=70,
                   label=f"No goal entry ({(~success).sum()}/50)", edgecolors="black", linewidths=0.3)
        ax.set_title(title)
        if policy == "residual":
            ax.set_xlabel("Puck start position along the y-axis (cm)")
        ax.set_xlim(-23, 23)
        ax.set_ylim(-0.65, 0.65)
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.22)
        ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Paired random-y puck evaluation (same 50 starts per policy)")
    plot_path = args.output_dir / "scatter_success_by_start_y.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    starts_path = args.output_dir / "random_starts_y_m.json"
    starts_path.write_text(json.dumps({
        "count": args.count,
        "uniform_range_m": [-0.22, 0.22],
        "seed": args.seed,
        "starts_y_m": starts.tolist(),
    }, indent=2), encoding="utf-8")
    summary.update({
        "random_start_distribution": "uniform y in [-0.22, +0.22] meters",
        "random_start_seed": args.seed,
        "episodes_per_policy": args.count,
        "plot": str(plot_path.resolve()),
        "rollouts_saved": False,
    })
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["results_by_policy"], indent=2))
    print(plot_path)


if __name__ == "__main__":
    main()

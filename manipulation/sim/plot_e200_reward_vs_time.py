"""Plot per-step reward totals and terms for each residual e200 test."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "checkpoints" / "residual_ppo_xy_exponential_from_act_200ep_retry1" / "evaluations" / "episode_000200"
OUT_DIR = EVAL_DIR / "reward_vs_time"
CUMULATIVE_DIR = EVAL_DIR / "cumulative_reward_vs_time"
DT = 1.0 / 12.5

DENSE_TERMS = (
    ("pregrasp_xy_base_reward", "XY base"),
    ("pregrasp_xy_exponential_bonus", "XY exponential bonus"),
    ("pickup_progress_reward", "Pickup progress"),
    ("target_progress_reward", "Target progress"),
    ("alignment_progress_reward", "Alignment potential"),
    ("grasp_retention_reward_step", "Grasp retention"),
    ("joint_residual_cost_step", "Joint cost"),
    ("gripper_residual_cost_step", "Gripper cost"),
)
EVENT_TERMS = (
    ("contact_bonus_step", "Contact bonus"),
    ("lift_bonus_step", "Lift bonus"),
    ("target_entry_bonus_step", "Target-entry bonus"),
    ("success_bonus_step", "Success bonus"),
    ("regrasp_bonus_step", "Regrasp bonus"),
    ("grasp_loss_penalty_step", "Grasp-loss penalty"),
    ("near_block_toggle_penalty_step", "Toggle penalty"),
    ("empty_target_entry_penalty_step", "Empty-target penalty"),
    ("wrong_target_held_entry_penalty_step", "Wrong-target penalty"),
)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CUMULATIVE_DIR.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    with (EVAL_DIR / "action_diagnostics.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[(int(row["case"]), row["policy"])].append(row)
    episode_info = {}
    with (EVAL_DIR / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            episode_info[(int(row["case"]), row["policy"])] = row

    all_cases = sorted({case for case, policy in grouped if policy == "residual"})
    fig, axes = plt.subplots(5, 2, figsize=(15, 16), constrained_layout=True)
    for case, ax in zip(all_cases, axes.flat):
        rows = grouped[(case, "residual")]
        time_s = np.array([int(r["step"]) * DT for r in rows])
        reward = np.array([float(r["step_reward"] or 0.0) for r in rows])
        info = episode_info.get((case, "residual"), {})
        success = "success" if info.get("success", "False").lower() == "true" else "fail"
        ax.plot(time_s, reward, color="#1f77b4", linewidth=1.1, alpha=0.9,
                label=f"Residual total reward ({success})")
        color_name = episode_info.get((case, "residual"), {}).get("color", "?")
        start = episode_info.get((case, "residual"), {}).get("start_xy", "")
        ax.set_title(f"Test {case:02d} · {color_name} · start {start}", fontsize=9)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Step reward")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("e200 residual evaluation: total step reward over time", fontsize=14)
    overview_path = OUT_DIR / "residual_total_step_reward_all_10_tests.png"
    fig.savefig(overview_path, dpi=170)
    plt.close(fig)

    for case in all_cases:
        color_name = episode_info.get((case, "residual"), {}).get("color", "unknown")
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
        rows = grouped[(case, "residual")]
        time_s = np.array([int(r["step"]) * DT for r in rows])
        for ax, terms, title in (
            (axes[0], DENSE_TERMS, "Continuous shaping and effort terms"),
            (axes[1], EVENT_TERMS, "Event bonuses and penalties"),
        ):
            for field, label in terms:
                values = np.array([float(r.get(field, 0.0) or 0.0) for r in rows])
                if np.any(np.abs(values) > 1e-10):
                    ax.plot(time_s, values, linewidth=1.05, label=label)
            ax.set_title(title)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Reward per step")
            ax.grid(True, alpha=0.25)
            if ax.lines:
                ax.legend(fontsize=8, loc="best")
        total = np.array([float(r["step_reward"] or 0.0) for r in rows])
        axes[1].plot(time_s, total, color="black", linestyle="--", linewidth=0.9,
                     alpha=0.7, label="Total step reward")
        axes[1].legend(fontsize=8, loc="best")
        fig.suptitle(f"e200 residual reward terms over time · test {case:02d} · {color_name}", fontsize=14)
        fig.savefig(OUT_DIR / f"test_{case:02d}_{color_name}_reward_terms.png", dpi=170)
        plt.close(fig)

    # Cumulative return and cumulative reward contributions, residual only.
    fig, axes = plt.subplots(5, 2, figsize=(15, 16), constrained_layout=True)
    for case, ax in zip(all_cases, axes.flat):
        rows = grouped[(case, "residual")]
        time_s = np.array([int(r["step"]) * DT for r in rows])
        total = np.cumsum([float(r["step_reward"] or 0.0) for r in rows])
        info = episode_info.get((case, "residual"), {})
        success = "success" if info.get("success", "False").lower() == "true" else "fail"
        ax.plot(time_s, total, color="#1f77b4", linewidth=1.4,
                label=f"Cumulative total ({success})")
        color_name = info.get("color", "?")
        ax.set_title(f"Test {case:02d} · {color_name}", fontsize=9)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Accumulated reward")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("e200 residual evaluation: accumulated reward over time", fontsize=14)
    cumulative_overview = CUMULATIVE_DIR / "residual_accumulated_reward_all_10_tests.png"
    fig.savefig(cumulative_overview, dpi=170)
    plt.close(fig)

    for case in all_cases:
        rows = grouped[(case, "residual")]
        info = episode_info.get((case, "residual"), {})
        color_name = info.get("color", "unknown")
        time_s = np.array([int(r["step"]) * DT for r in rows])
        fig, axes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)
        total = np.cumsum([float(r["step_reward"] or 0.0) for r in rows])
        axes[0].plot(time_s, total, color="#1f77b4", linewidth=1.4)
        axes[0].set_title("Accumulated total reward")
        axes[0].set_ylabel("Return so far")
        axes[0].grid(True, alpha=0.25)
        for ax, terms, title in (
            (axes[1], DENSE_TERMS, "Accumulated continuous shaping and effort terms"),
            (axes[2], EVENT_TERMS, "Accumulated event bonuses and penalties"),
        ):
            for field, label in terms:
                values = np.cumsum([float(r.get(field, 0.0) or 0.0) for r in rows])
                if np.any(np.abs(values) > 1e-10):
                    ax.plot(time_s, values, linewidth=1.05, label=label)
            ax.set_title(title)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Accumulated contribution")
            ax.grid(True, alpha=0.25)
            if ax.lines:
                ax.legend(fontsize=8, loc="best")
        fig.suptitle(f"e200 residual accumulated rewards · test {case:02d} · {color_name}", fontsize=14)
        fig.savefig(CUMULATIVE_DIR / f"test_{case:02d}_{color_name}_accumulated_reward.png", dpi=170)
        plt.close(fig)
    print(overview_path)
    print(f"Detailed test plots: {OUT_DIR} ({len(all_cases)} cases)")
    print(cumulative_overview)
    print(f"Cumulative reward plots: {CUMULATIVE_DIR} ({len(all_cases)} cases)")


if __name__ == "__main__":
    main()

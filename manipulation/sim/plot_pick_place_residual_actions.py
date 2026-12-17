"""Plot applied pick-place PPO residual effort/actions for a success and failure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "checkpoints/residual_ppo_xy_progress_no_alignment_from_act_200ep"
EVAL = RUN / "evaluations/episode_000200"
OUT = ROOT / "outputs/plots/pick_place_residual_e200_actions"
CAP_RAD = 0.0625
CONTROL_RATE_HZ = 12.5
CASES = {
    "Failure": 1,
    "Success": 2,
}
JOINTS = (
    "Shoulder pan", "Shoulder lift", "Elbow",
    "Wrist 1", "Wrist 2", "Wrist 3",
)
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def add_held_background(ax, time_s: np.ndarray, held: np.ndarray) -> None:
    """Shade contiguous held/not-held intervals behind the action traces."""
    if not len(time_s):
        return
    dt = 1.0 / CONTROL_RATE_HZ
    start = 0
    for end in range(1, len(held) + 1):
        if end < len(held) and held[end] == held[start]:
            continue
        color = "#2ca02c" if held[start] else "#d62728"
        ax.axvspan(
            float(time_s[start]), float(time_s[end - 1] + dt),
            color=color, alpha=0.10 if held[start] else 0.055,
            linewidth=0, zorder=0,
        )
        start = end


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostics = read_csv(EVAL / "action_diagnostics.csv")
    episodes = read_csv(EVAL / "episodes.csv")
    case_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for label, case_id in CASES.items():
        episode = next(row for row in episodes if row["policy"] == "residual" and int(row["case"]) == case_id)
        success = episode["success"].strip().lower() == "true"
        if success != (label == "Success"):
            raise ValueError(f"Case {case_id} does not match requested {label.lower()} outcome")
        rows = sorted(
            (row for row in diagnostics if row["policy"] == "residual" and int(row["case"]) == case_id),
            key=lambda row: int(row["step"]),
        )
        if len(rows) != int(episode["episode_steps"]):
            raise ValueError(f"Action-diagnostic count mismatch for case {case_id}")
        time_s = np.asarray([int(row["step"]) / CONTROL_RATE_HZ for row in rows])
        delta = np.asarray([
            [float(row[f"applied_delta_rad_{joint}"]) for joint in range(6)]
            for row in rows
        ])
        held = np.asarray([row["held"].strip().lower() == "true" for row in rows], dtype=bool)
        case_data[label] = time_s, delta, held

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    max_l2 = np.sqrt(6.0) * CAP_RAD
    for col, label in enumerate(("Failure", "Success")):
        time_s, delta, held = case_data[label]
        effort = np.linalg.norm(delta, axis=1)
        ax_effort = axes[0, col]
        add_held_background(ax_effort, time_s, held)
        ax_effort.plot(time_s, effort, color="#202020", linewidth=1.6, label="Residual L2 effort")
        ax_effort.axhline(max_l2, color="#c62828", linestyle="--", linewidth=1.2,
                          label=f"Maximum L2 cap = {max_l2:.4f} rad")
        ax_effort.set_title(f"{label}: six-joint residual effort")
        ax_effort.set_ylabel("L2 norm of applied correction (rad)")
        ax_effort.set_xlabel("Episode time (s)")
        ax_effort.grid(True, alpha=0.23)
        state_legend = [
            Patch(facecolor="#2ca02c", alpha=0.18, label="Held"),
            Patch(facecolor="#d62728", alpha=0.12, label="Not held"),
        ]
        handles, labels = ax_effort.get_legend_handles_labels()
        ax_effort.legend(handles + state_legend, labels + ["Held", "Not held"], fontsize=8)

        ax_joint = axes[1, col]
        add_held_background(ax_joint, time_s, held)
        for joint, (name, color) in enumerate(zip(JOINTS, COLORS)):
            ax_joint.plot(time_s, delta[:, joint], color=color, linewidth=1.15, label=name)
        ax_joint.axhline(CAP_RAD, color="#c62828", linestyle="--", linewidth=1.0,
                         label=f"Per-joint cap ±{CAP_RAD:.4f} rad")
        ax_joint.axhline(-CAP_RAD, color="#c62828", linestyle="--", linewidth=1.0)
        ax_joint.axhline(0.0, color="#555555", linewidth=0.6)
        ax_joint.set_title(f"{label}: applied joint corrections")
        ax_joint.set_ylabel("Correction added to ACT target (rad)")
        ax_joint.set_xlabel("Episode time (s)")
        ax_joint.grid(True, alpha=0.23)
        handles, labels = ax_joint.get_legend_handles_labels()
        ax_joint.legend(handles + state_legend, labels + ["Held", "Not held"], fontsize=8, ncol=2)

    fig.suptitle("Pick-and-place residual PPO, episode 200 paired evaluation", fontsize=14)
    path = OUT / "pick_place_residual_effort_and_joint_actions.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)

    summary = []
    for label, (time_s, delta, _held) in case_data.items():
        effort = np.linalg.norm(delta, axis=1)
        summary.append({
            "outcome": label.lower(),
            "case": CASES[label],
            "steps": len(time_s),
            "mean_l2_effort_rad": float(effort.mean()),
            "max_l2_effort_rad": float(effort.max()),
            "fraction_joint_steps_at_cap": float((np.abs(delta) >= CAP_RAD - 1e-7).mean()),
            "per_joint_cap_rad": CAP_RAD,
            "combined_l2_cap_rad": max_l2,
        })
    with (OUT / "effort_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(path)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()

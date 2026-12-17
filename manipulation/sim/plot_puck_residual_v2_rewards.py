"""Plot per-step v2 puck residual reward terms for one success and one failure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "checkpoints/puck_residual_act60_pick_contact_200ep/evaluations/episode_000200"
OUT_DIR = ROOT / "outputs/plots/puck_residual_v2_reward_traces"
CASES = {
    "success": (3, 0.0),
    "failure": (2, -0.11),
}
TERMS = (
    ("xy_alignment_reward", "Pinch–puck XY progress", "#1f77b4"),
    ("goal_progress_reward", "Puck–goal XY progress", "#ff7f0e"),
    ("goal_overlap_reward", "One-time goal overlap", "#2ca02c"),
    ("pick_z_progress_reward", "Gated Z pick-height progress", "#9467bd"),
    ("robot_puck_contact_reward", "One-time robot–puck contact", "#d62728"),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    steps = read_csv(EVAL_DIR / "steps.csv")
    episodes = read_csv(EVAL_DIR / "episodes.csv")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for ax, (outcome, (case, start_y)) in zip(axes, CASES.items()):
        episode = next(row for row in episodes if row["policy"] == "residual" and int(row["case"]) == case)
        actual = episode["goal_entry"].strip().lower() == "true"
        if actual != (outcome == "success"):
            raise ValueError(f"Case {case} was expected to be a {outcome}, but logged goal_entry={actual}")
        rows = [row for row in steps if row["policy"] == "residual" and int(row["case"]) == case]
        rows.sort(key=lambda row: int(row["step"]))
        if len(rows) != int(episode["steps"]):
            raise ValueError(f"Step count mismatch for residual case {case}")
        times = [float(row["time_s"]) for row in rows]
        total = [sum(float(row[key]) for key, _, _ in TERMS) for row in rows]
        for key, label, color in TERMS:
            values = [float(row[key]) for row in rows]
            ax.plot(times, values, linewidth=1.25, alpha=0.88, label=label, color=color)
        ax.plot(times, total, color="black", linewidth=1.8, alpha=0.9, label="Total reward")
        ax.axhline(0.0, color="#555555", linewidth=0.7, alpha=0.6)
        ax.set_ylabel("Reward per control step")
        ax.set_title(
            f"Residual PPO e200 — {outcome} — start y={start_y * 100:+.0f} cm "
            f"({'goal entered' if actual else 'goal not entered'})"
        )
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper left", ncol=2, fontsize=8, frameon=True)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle("Per-step reward components", fontsize=14)
    path = OUT_DIR / "puck_residual_v2_success_failure_rewards_vs_time.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()

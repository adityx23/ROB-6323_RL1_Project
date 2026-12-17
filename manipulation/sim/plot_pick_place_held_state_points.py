"""Plot held/not-held diagnostic points for paired residual success/failure episodes."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "checkpoints/residual_ppo_xy_progress_no_alignment_from_act_200ep/evaluations/episode_000200"
OUT = ROOT / "outputs/plots/pick_place_residual_e200_actions"
CONTROL_RATE_HZ = 12.5
CASES = ((1, "Failure"), (2, "Success"))


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    rows = load(EVAL / "action_diagnostics.csv")
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, constrained_layout=True)
    summary = []
    for ax, (case_id, label) in zip(axes, CASES):
        group = sorted(
            (row for row in rows if row["policy"] == "residual" and int(row["case"]) == case_id),
            key=lambda row: int(row["step"]),
        )
        if not group:
            raise ValueError(f"No residual diagnostics for case {case_id}")
        time_s = [int(row["step"]) / CONTROL_RATE_HZ for row in group]
        held = [row["held"].strip().lower() == "true" for row in group]
        ax.scatter(
            [t for t, state in zip(time_s, held) if not state],
            [0] * sum(not state for state in held),
            s=18, color="#d62728", alpha=0.75, label="Not held", marker="o",
        )
        ax.scatter(
            [t for t, state in zip(time_s, held) if state],
            [1] * sum(held),
            s=20, color="#20a348", alpha=0.85, label="Held", marker="o",
        )
        ax.set_yticks([0, 1], ["Not held", "Held"])
        ax.set_ylim(-0.35, 1.35)
        ax.set_title(f"{label}: red case {case_id}")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="upper right", ncol=2, frameon=False)
        transitions = sum(a != b for a, b in zip(held, held[1:]))
        summary.append({
            "outcome": label.lower(),
            "case": case_id,
            "steps": len(group),
            "held_steps": sum(held),
            "not_held_steps": len(held) - sum(held),
            "held_fraction": sum(held) / len(held),
            "held_state_transitions": transitions,
        })
    axes[-1].set_xlabel("Episode time (s)")
    fig.suptitle("Held state from residual episode 200 action diagnostics", fontsize=14)
    path = OUT / "pick_place_residual_e200_held_state_points.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    with (OUT / "held_state_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(path)
    for item in summary:
        print(item)


if __name__ == "__main__":
    main()

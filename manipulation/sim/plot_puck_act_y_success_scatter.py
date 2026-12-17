"""Plot puck ACT success/failure at the saved random y starts for epochs 60/80/100."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "checkpoints/act_puck_launch_3demo_100ep/evaluations"
OUT_DIR = ROOT / "outputs/plots/puck_act_random_y_scatter"
EVALS = {
    60: EVAL_ROOT / "random_y20_seed20261208",
    80: EVAL_ROOT / "epoch080_random_y20_seed20261208",
    100: EVAL_ROOT / "epoch100_random_y20_seed20261208",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 20:
        raise ValueError(f"Expected 20 evaluation episodes in {path}, found {len(rows)}")
    return rows


def make_plot(epoch: int, rows: list[dict[str, str]]) -> Path:
    starts_cm = [float(row["puck_start_y_m"]) * 100.0 for row in rows]
    success = [row["goal_entry"].strip().lower() == "true" for row in rows]
    fig, ax = plt.subplots(figsize=(10, 2.5), constrained_layout=True)
    ax.axhline(0, color="#444444", linewidth=2.0, zorder=1)
    for is_success, color, label in (
        (True, "#20a348", "Success"),
        (False, "#d62728", "Failure"),
    ):
        xs = [x for x, ok in zip(starts_cm, success) if ok == is_success]
        ax.scatter(xs, [0] * len(xs), s=95, color=color, edgecolors="black",
                   linewidths=0.6, label=f"{label} ({len(xs)}/20)", zorder=3)
    ax.set_xlim(-24, 24)
    ax.set_ylim(-0.65, 0.65)
    ax.set_yticks([])
    ax.set_xticks([-22, -15, -10, -5, 0, 5, 10, 15, 22])
    ax.set_xlabel("Puck start position along the y-axis (cm)")
    ax.set_title(f"Frozen puck ACT — epoch {epoch} — 20 random y starts")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False)
    path = OUT_DIR / f"puck_act_epoch_{epoch:03d}_random_y_scatter.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference_starts = None
    for epoch, folder in EVALS.items():
        rows = read_rows(folder / "episodes.csv")
        starts = [round(float(row["puck_start_y_m"]), 8) for row in rows]
        if reference_starts is None:
            reference_starts = starts
        elif starts != reference_starts:
            raise ValueError(f"Epoch {epoch} does not use the same paired starts")
        successes = sum(row["goal_entry"].strip().lower() == "true" for row in rows)
        path = make_plot(epoch, rows)
        print(f"epoch {epoch}: {successes}/20 successes -> {path}")


if __name__ == "__main__":
    main()

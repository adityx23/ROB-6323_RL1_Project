"""Plot event and placement rates for the three checkpoint-400 comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "checkpoints" / "residual_ppo_lossfix_grasp_rewards_400ep" / "evaluations"
OUTPUT = EVAL_ROOT / "comparison_charts"

METRICS = (
    ("robot_block_contact", "Contact / picked"),
    ("lifted", "Lifted"),
    ("left_black_area", "Left black area"),
    ("entered_target", "Entered target"),
    ("success", "Strict placement"),
    ("robot_table_contact", "Robot-table contact"),
)

STUDIES = (
    {
        "directory": "episode_000400_random10_each_color",
        "filename": "checkpoint400_random_starts.png",
        "title": "Checkpoint 400 vs frozen ACT: randomized center starts",
        "subtitle": "10 paired starts per color; X and Y independently randomized within ±5 cm",
        "cases": (("red", "Red\ncenter ±5 cm"), ("blue", "Blue\ncenter ±5 cm")),
        "case_field": "color",
    },
    {
        "directory": "training_starts_4_each_checkpoint400_restart",
        "filename": "checkpoint400_demo_starts.png",
        "title": "Checkpoint 400 vs frozen ACT: six demonstration starts",
        "subtitle": "4 paired tries per case; center, Y +18 cm, and Y −18 cm for each color",
        "cases": (
            ("red_center_to_red", "Red\ncenter"),
            ("red_plus_y_to_red", "Red\nY +18 cm"),
            ("red_minus_y_to_red", "Red\nY −18 cm"),
            ("blue_center_to_blue", "Blue\ncenter"),
            ("blue_plus_y_to_blue", "Blue\nY +18 cm"),
            ("blue_minus_y_to_blue", "Blue\nY −18 cm"),
        ),
        "case_field": "demo_case",
    },
    {
        "directory": "corner_starts_4_each_checkpoint400",
        "filename": "checkpoint400_corner_starts.png",
        "title": "Checkpoint 400 vs frozen ACT: corner starts",
        "subtitle": "4 paired tries per case; all combinations of X = ±5 cm and Y = ±5 cm",
        "cases": (
            ("red_minus_x_minus_y", "Red\n(−5, −5)"),
            ("red_minus_x_plus_y", "Red\n(−5, +5)"),
            ("red_plus_x_minus_y", "Red\n(+5, −5)"),
            ("red_plus_x_plus_y", "Red\n(+5, +5)"),
            ("blue_minus_x_minus_y", "Blue\n(−5, −5)"),
            ("blue_minus_x_plus_y", "Blue\n(−5, +5)"),
            ("blue_plus_x_minus_y", "Blue\n(+5, −5)"),
            ("blue_plus_x_plus_y", "Blue\n(+5, +5)"),
        ),
        "case_field": "demo_case",
    },
)


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_study(study: dict) -> Path:
    rows = load_rows(EVAL_ROOT / study["directory"] / "episodes.csv")
    cases = study["cases"]
    labels = [label for _, label in cases]
    x = np.arange(len(cases))
    width = 0.36 if len(cases) <= 6 else 0.31
    fig, axes = plt.subplots(2, 3, figsize=(22, 11) if len(cases) >= 6 else (18, 10), sharey=True)
    axes = axes.ravel()
    policies = (
        ("residual", "Residual PPO", "#2675B8", -width / 2),
        ("frozen_act", "Frozen ACT", "#9AA3AD", width / 2),
    )

    for ax, (field, metric_title) in zip(axes, METRICS):
        for policy, legend, color, offset in policies:
            rates, annotations = [], []
            for case_key, _ in cases:
                subset = [
                    row for row in rows
                    if row[study["case_field"]] == case_key and row["policy"] == policy
                ]
                if not subset:
                    raise ValueError(f"No episodes for {case_key} / {policy}")
                successes = sum(as_bool(row[field]) for row in subset)
                rate = successes / len(subset)
                rates.append(rate * 100)
                annotations.append(f"{successes}/{len(subset)}\n{rate:.0%}")
            bars = ax.bar(x + offset, rates, width, color=color, label=legend, zorder=3)
            for bar, annotation in zip(bars, annotations):
                ax.annotate(
                    annotation,
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5,
                )
        ax.set_title(metric_title, fontsize=11, weight="bold")
        ax.set_xticks(
            x,
            labels,
            fontsize=7.5 if len(cases) >= 6 else 9,
            rotation=28 if len(cases) >= 6 else 0,
            ha="right" if len(cases) >= 6 else "center",
        )
        ax.set_ylim(0, 125)
        ax.set_yticks((0, 25, 50, 75, 100))
        ax.grid(axis="y", color="#D9DEE4", linewidth=0.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        if ax in (axes[0], axes[3]):
            ax.set_ylabel("Episodes with event (%)")

    fig.suptitle(study["title"], fontsize=17, weight="bold", y=0.98)
    fig.text(0.5, 0.945, study["subtitle"], ha="center", fontsize=10, color="#424A53")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.text(
        0.5, 0.06,
        "Bars show event rate; labels show count / episodes and percentage. "
        "Entered target is the event-based success criterion; strict placement is the environment success flag.",
        ha="center", fontsize=9, color="#424A53",
    )
    fig.tight_layout(rect=(0.025, 0.15 if len(cases) >= 6 else 0.10, 0.99, 0.92))
    output = OUTPUT / study["filename"]
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for study in STUDIES:
        path = plot_study(study)
        print(path)


if __name__ == "__main__":
    main()

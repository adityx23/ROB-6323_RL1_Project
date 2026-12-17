"""Coarse-to-fine inference-only gain search for a frozen residual PPO policy.

Candidate gains are screened on eight fixed randomized starts. The known 1.3
gain results are reused from the existing paired evaluation. One local
midpoint refinement is then run, followed by a 20-start residual-only check
of the selected gain. ACT is not rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from stable_baselines3 import PPO

from sim.paired_residual_eval import _run_episode
from sim.residual_act_ppo_env import ResidualACTPPOEnv


CAP_RAD = 0.03
SCREEN_SEEDS = {
    "red": list(range(20261400, 20261404)),
    "blue": list(range(20261410, 20261414)),
}
FULL_SEEDS = {
    "red": list(range(20261400, 20261410)),
    "blue": list(range(20261410, 20261420)),
}
COARSE_GAINS = (0.6, 1.0, 1.3, 1.6, 2.0)
EPISODE_FIELDS = (
    "color", "seed", "gain", "success", "success_area", "episode_steps",
    "start_xy", "final_xy", "robot_block_contact", "lifted", "left_black_area",
    "entered_target", "robot_table_contact", "lift_height_m",
    "block_displacement_m", "final_pickup_distance_m",
    "final_target_distance_xy_m", "gripper_switch_count", "gripper_override_count",
    "gripper_close_override_count", "gripper_open_override_count", "reward",
    "events", "video_file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--act-checkpoint", type=Path)
    parser.add_argument("--reference-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--act-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cap-rad", type=float, default=CAP_RAD)
    return parser.parse_args()


def truth(row: dict, key: str) -> bool:
    value = row.get(key, False)
    return str(value).strip().lower() in {"true", "1", "yes"}


def metrics(rows: list[dict], gain: float, cap: float, *, stage: str) -> dict:
    counts = {}
    for color in ("red", "blue"):
        subset = [r for r in rows if r["color"] == color]
        counts[color] = {
            "episodes": len(subset),
            "contact_picked": sum(truth(r, "robot_block_contact") for r in subset),
            "lifted": sum(truth(r, "lifted") for r in subset),
            "left_black_area": sum(truth(r, "left_black_area") for r in subset),
            "entered_target": sum(truth(r, "entered_target") for r in subset),
            "strict_placement_success": sum(truth(r, "success") for r in subset),
            "robot_table_contact": sum(truth(r, "robot_table_contact") for r in subset),
        }
    total = {
        key: sum(counts[color][key] for color in counts)
        for key in (
            "episodes", "contact_picked", "lifted", "left_black_area",
            "entered_target", "strict_placement_success", "robot_table_contact",
        )
    }
    # Prefer actual placements, then target-entry events, lifts, object motion,
    # and contact. Lower table-contact frequency breaks ties.
    score = [
        total["strict_placement_success"],
        total["entered_target"],
        total["left_black_area"],
        total["lifted"],
        total["contact_picked"],
        -total["robot_table_contact"],
    ]
    return {
        "stage": stage,
        "gain": gain,
        "joint_delta_cap_rad": cap,
        "event_counts_by_color": counts,
        "totals": total,
        "selection_score_lexicographic": score,
    }


def save_rows(directory: Path, rows: list[dict], step_rows: list[dict] | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key, "") for key in EPISODE_FIELDS}
            for key in ("start_xy", "final_xy", "events"):
                out[key] = json.dumps(row.get(key, []))
            writer.writerow(out)
    if step_rows is not None:
        with (directory / "action_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = (
                "color", "seed", "gain", "step", "policy_action",
                "clipped_residual_action", "requested_joint_delta_rad",
                "applied_joint_delta_rad", "joint_delta_saturated",
            )
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in step_rows:
                writer.writerow({
                    **{key: row.get(key, "") for key in fields if key not in {
                        "policy_action", "clipped_residual_action", "requested_joint_delta_rad",
                        "applied_joint_delta_rad", "joint_delta_saturated",
                    }},
                    "policy_action": json.dumps(row["policy_action"]),
                    "clipped_residual_action": json.dumps(row["clipped_residual_action"]),
                    "requested_joint_delta_rad": json.dumps(row["requested_joint_delta_rad"]),
                    "applied_joint_delta_rad": json.dumps(row["applied_joint_delta_rad"]),
                    "joint_delta_saturated": json.dumps(row["joint_delta_saturated"]),
                })


def run_gain(
    env: ResidualACTPPOEnv,
    model: PPO,
    *,
    gain: float,
    cap: float,
    seeds: dict[str, list[int]],
    output: Path,
    save_videos: bool,
    stage: str,
) -> dict:
    env.residual_joint_scale_rad = cap
    env.residual_joint_multiplier = gain
    rows, step_rows = [], []
    video_dir = output / "rollout_videos"
    if save_videos:
        video_dir.mkdir(parents=True, exist_ok=True)
    total = sum(len(values) for values in seeds.values())
    done = 0
    for color in ("red", "blue"):
        for seed in seeds[color]:
            done += 1
            video = video_dir / f"{color}_seed_{seed}_residual.mp4" if save_videos else None
            episode = _run_episode(
                env, model, color=color, seed=seed, video_path=video,
            )
            diagnostics = episode.pop("action_diagnostics")
            row = {"color": color, "seed": seed, "gain": gain, **episode}
            rows.append(row)
            for item in diagnostics:
                step_rows.append({"color": color, "seed": seed, "gain": gain, **item})
            print(
                f"gain={gain:.3f} {color} {done}/{total}: "
                f"contact={row.get('robot_block_contact')}, lifted={row.get('lifted')}, "
                f"entered={row.get('entered_target')}, placed={row.get('success')}, "
                f"table_contact={row.get('robot_table_contact')}",
                flush=True,
            )
    save_rows(output, rows, step_rows)
    summary = metrics(rows, gain, cap, stage=stage)
    summary.update({
        "episodes_csv": str(output / "episodes.csv"),
        "action_diagnostics_csv": str(output / "action_diagnostics.csv"),
        "rollout_videos": len(rows) if save_videos else 0,
        "rollout_video_dir": str(video_dir) if save_videos else None,
    })
    (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_cached_screen(reference_dir: Path, output: Path, gain: float, cap: float) -> dict:
    with (reference_dir / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        reference = list(csv.DictReader(stream))
    wanted = {(color, seed) for color, values in SCREEN_SEEDS.items() for seed in values}
    rows = [row for row in reference if row["policy"] == "residual" and (row["color"], int(row["seed"])) in wanted]
    if len(rows) != len(wanted):
        raise RuntimeError(f"Expected {len(wanted)} cached gain-1.3 episodes, found {len(rows)}")
    for row in rows:
        row["gain"] = gain
        row["video_file"] = ""
    save_rows(output, rows)
    summary = metrics(rows, gain, cap, stage="coarse_cached_existing_eval")
    summary["source_evaluation"] = str(reference_dir)
    summary["episodes_csv"] = str(output / "episodes.csv")
    summary["action_diagnostics_csv"] = str(reference_dir / "action_diagnostics.csv")
    summary["rollout_videos"] = 0
    (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    if args.cap_rad <= 0:
        raise SystemExit("cap-rad must be positive")
    run_dir = args.checkpoint.parent
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    act_checkpoint = args.act_checkpoint or Path(config["act_checkpoint"])
    if not args.checkpoint.is_file() or not act_checkpoint.is_file():
        raise SystemExit("Could not find the residual PPO or frozen ACT checkpoint")
    act_device = args.act_device
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"

    args.output.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(args.checkpoint), device="cpu")
    env = ResidualACTPPOEnv(
        checkpoint=act_checkpoint,
        grasp_rewards=bool(config.get("grasp_rewards", True)),
        seed=20261400,
        max_episode_steps=int(config.get("max_episode_steps", 375)),
        position_noise_m=0.05,
        colors=("red", "blue"),
        act_device=act_device,
        residual_joint_scale_rad=args.cap_rad,
        residual_joint_multiplier=1.0,
        gripper_override_threshold=float(config.get("gripper_override_threshold", 0.85)),
        gripper_override_steps=int(config.get("gripper_override_steps", 2)),
        joint_residual_penalty=float(config.get("joint_residual_penalty", 0.02)),
        gripper_residual_penalty=float(config.get("gripper_residual_penalty", 0.015)),
    )
    summaries: dict[float, dict] = {}
    screen_root = args.output / "coarse_screens"
    try:
        for gain in COARSE_GAINS:
            key = f"gain_{gain:.2f}".replace(".", "_")
            directory = screen_root / key
            if abs(gain - 1.3) < 1e-8:
                summary = load_cached_screen(args.reference_evaluation, directory, gain, args.cap_rad)
            else:
                summary = run_gain(
                    env, model, gain=gain, cap=args.cap_rad,
                    seeds=SCREEN_SEEDS, output=directory, save_videos=False,
                    stage="coarse_screen",
                )
            summaries[gain] = summary
            print("SCREEN SUMMARY", json.dumps(summary["totals"]), flush=True)

        # Refine the local interval around the best coarse gain. Ties prefer
        # the smaller gain to avoid needless joint motion.
        ranked = sorted(COARSE_GAINS, key=lambda g: (tuple(summaries[g]["selection_score_lexicographic"]), -g), reverse=True)
        best_gain = ranked[0]
        ordered = sorted(COARSE_GAINS)
        index = ordered.index(best_gain)
        neighbors = []
        if index > 0:
            neighbors.append(ordered[index - 1])
        if index + 1 < len(ordered):
            neighbors.append(ordered[index + 1])
        refine_gains = sorted({round((best_gain + neighbor) / 2.0, 4) for neighbor in neighbors})
        refinement = {}
        for gain in refine_gains:
            key = f"gain_{gain:.4f}".replace(".", "_")
            summary = run_gain(
                env, model, gain=gain, cap=args.cap_rad,
                seeds=SCREEN_SEEDS, output=screen_root / key, save_videos=False,
                stage="midpoint_refinement",
            )
            summaries[gain] = summary
            refinement[gain] = summary
            print("REFINEMENT SUMMARY", json.dumps(summary["totals"]), flush=True)

        selected_gain = sorted(
            summaries,
            key=lambda g: (tuple(summaries[g]["selection_score_lexicographic"]), -g),
            reverse=True,
        )[0]
        screen_decision = {
            "cap_rad": args.cap_rad,
            "coarse_gains": list(COARSE_GAINS),
            "screen_seeds_by_color": SCREEN_SEEDS,
            "refinement_gains": refine_gains,
            "screen_summaries": {str(g): summary for g, summary in summaries.items()},
            "selected_gain": selected_gain,
            "selection_rule": "lexicographically maximize strict placements, target entries, leaving black area, lifts, contacts; minimize robot-table contacts; prefer lower gain on ties",
        }
        (args.output / "sweep_progress.json").write_text(json.dumps(screen_decision, indent=2), encoding="utf-8")

        if abs(selected_gain - 1.3) < 1e-8:
            final_summary = {
                "gain": selected_gain,
                "cap_rad": args.cap_rad,
                "reused_full_evaluation": str(args.reference_evaluation),
                "episodes_csv": str(args.reference_evaluation / "episodes.csv"),
                "rollout_video_dir": str(args.reference_evaluation / "rollout_videos"),
                "note": "The full 20-start gain-1.3 evaluation already exists; ACT was not rerun.",
            }
        else:
            final_summary = run_gain(
                env, model, gain=selected_gain, cap=args.cap_rad,
                seeds=FULL_SEEDS, output=args.output / f"selected_gain_{selected_gain:.4f}".replace(".", "_"),
                save_videos=True, stage="selected_gain_full_20_start_check",
            )
        screen_decision["full_start_confirmation"] = final_summary
        (args.output / "results.json").write_text(json.dumps(screen_decision, indent=2), encoding="utf-8")
        print("SELECTED GAIN", selected_gain, flush=True)
        print("FULL CHECK", json.dumps(final_summary, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

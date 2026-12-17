"""Paired ACT gripper-inference strategy sweep on the six aligned demos.

Each run uses the same epoch-100 aligned ACT checkpoint, start pose, joint
temporal ensemble, simulation settings, and demonstration reference. Only the
inference-time gripper command rule changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.collect_pick_place_dataset import DEMOS


DEFAULT_CHECKPOINT = ROOT / "checkpoints/act_aligned6_100ep_diagnostic_restart/policy_epoch_100.pt"
STRATEGIES = (
    {"name": "raw_current", "lookahead": 0,
     "description": "Use chunk offset 0 at threshold 0.5; no smoothing."},
    {"name": "lookahead_any_3", "lookahead": 3,
     "description": "Working rule: close if any of offsets 0..3 predicts closed; otherwise open."},
    {"name": "lookahead_any_7", "lookahead": 7,
     "description": "Close if any of offsets 0..7 predicts closed; otherwise open."},
    {"name": "lookahead_consecutive_2", "lookahead": 3,
     "description": "Within offsets 0..3, switch only when two consecutive predictions agree; otherwise retain current command."},
    {"name": "lookahead_majority_4", "lookahead": 3,
     "description": "Majority vote across offsets 0..3; ties close."},
    {"name": "hysteresis_current", "lookahead": 0,
     "description": "Use offset 0 with separate thresholds: close >=0.60, open <=0.40, retain state between."},
    {"name": "temporal_ensemble_current", "lookahead": 0,
     "description": "Exponentially blend gripper offset-0 predictions from all overlapping chunks, using the same 0.01 decay as joint ensembling; threshold at 0.5."},
    {"name": "debounce_2_current", "lookahead": 0,
     "description": "Use offset 0 at threshold 0.5; require two consecutive control steps before changing command."},
    {"name": "close_latch_open_2_current", "lookahead": 3,
     "description": "Close on any closed score in offsets 0..3; after closing, require two consecutive current open predictions to reopen."},
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize_run(strategy: dict, case: str, output: Path) -> dict:
    result = json.loads((output / "results.json").read_text(encoding="utf-8"))
    steps = read_csv(output / "step_diagnostics.csv")
    episode = result["episodes"][0]
    events = episode["events"]
    success_time = episode["success_time_s"]
    closes = [event["time_s"] for event in events if event["event"] == "gripper_close_commanded"]
    opens = [event["time_s"] for event in events if event["event"] == "gripper_open_commanded"]
    closes_before_success = [t for t in closes if success_time is not None and t < success_time]
    final_close_before_success = max(closes_before_success) if closes_before_success else None
    released_before_success = bool(
        final_close_before_success is not None
        and success_time is not None
        and any(final_close_before_success < t < success_time for t in opens)
    )
    valid = [row for row in steps if row.get("reference_valid", "").lower() == "true"]
    demo_grips = [int(float(row["demo_gripper_action"])) for row in valid]
    commands = [int(row["gripper_command"]) for row in valid]
    tp = sum(p == 1 and y == 1 for p, y in zip(commands, demo_grips))
    tn = sum(p == 0 and y == 0 for p, y in zip(commands, demo_grips))
    fp = sum(p == 1 and y == 0 for p, y in zip(commands, demo_grips))
    fn = sum(p == 0 and y == 1 for p, y in zip(commands, demo_grips))
    transitions = sum(a != b for a, b in zip(commands, commands[1:]))

    def mean_column(column: str) -> float | None:
        vals = [float(row[column]) for row in valid if row.get(column, "") != ""]
        return sum(vals) / len(vals) if vals else None

    first_close = next((float(row["time_s"]) for row in valid
                        if int(row["gripper_command"]) == 1), None)
    first_demo_close = next((float(row["time_s"]) for row in valid
                             if int(float(row["demo_gripper_action"])) == 1), None)
    first_open_after_close = None
    if first_close is not None:
        first_open_after_close = next((float(row["time_s"]) for row in valid
                                       if float(row["time_s"]) >= first_close
                                       and int(row["gripper_command"]) == 0), None)
    demo_open = None
    if first_demo_close is not None:
        demo_open = next((float(row["time_s"]) for row in valid
                          if float(row["time_s"]) >= first_demo_close
                          and int(float(row["demo_gripper_action"])) == 0), None)
    return {
        "strategy": strategy["name"],
        "case": case,
        "description": strategy["description"],
        "success": episode["success"],
        "released_before_success": released_before_success,
        "lifted": episode["block_lifted_from_table"],
        "left_black": episode["block_left_black_area"],
        "entered_target": episode["block_entered_target_area"],
        "simulation_duration_s": episode["duration_s"],
        "block_max_planar_displacement_m": episode["max_block_planar_displacement_m"],
        "robot_block_contacts": episode["robot_block_contact_instance_count"],
        "robot_table_contacts": episode["robot_table_contact_instance_count"],
        "valid_demo_aligned_steps": len(valid),
        "gripper_accuracy_vs_demo": (tp + tn) / len(valid) if valid else None,
        "gripper_false_close_steps": fp,
        "gripper_missed_close_steps": fn,
        "gripper_true_close_steps": tp,
        "gripper_true_open_steps": tn,
        "gripper_command_transitions": transitions,
        "first_policy_close_s": first_close,
        "first_demo_close_s": first_demo_close,
        "policy_first_close_error_s": first_close - first_demo_close if first_close is not None and first_demo_close is not None else None,
        "policy_first_open_after_close_s": first_open_after_close,
        "demo_first_open_after_close_s": demo_open,
        "policy_first_open_error_s": first_open_after_close - demo_open if first_open_after_close is not None and demo_open is not None else None,
        "mean_joint_chunk0_raw_rmse_rad": mean_column("raw_action_vs_demo_rmse_rad"),
        "mean_joint_chunk0_ensemble_rmse_rad": mean_column("ensembled_action_vs_demo_rmse_rad"),
        "mean_joint_measured_qpos_rmse_rad": mean_column("measured_qpos_vs_demo_rmse_rad"),
        "mean_chunk_action_offset0_rmse_rad": mean_column("action_offset_0_vs_demo_rmse_rad"),
        "mean_chunk_action_all_offsets_rmse_rad": (
            sum(mean_column(f"action_offset_{i}_vs_demo_rmse_rad") or 0.0 for i in range(16)) / 16
        ),
        "events": result["episodes"][0]["events"],
        "output_dir": str(output.resolve()),
        "videos": [str(path.resolve()) for path in (output / "rollout_videos").glob("*.mp4")],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs/evaluations/act_aligned6_gripper_strategy_sweep")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--save-videos", action="store_true",
                        help="Save one red-center video for each strategy.")
    parser.add_argument("--only-strategies", nargs="+", choices=tuple(s["name"] for s in STRATEGIES),
                        help="Optionally run only the named strategy or strategies.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    strategies = [s for s in STRATEGIES if args.only_strategies is None or s["name"] in args.only_strategies]
    plan = {
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str((ROOT / "datasets/act_hdf5_aligned").resolve()),
        "source_demos": [demo[0] for demo in DEMOS],
        "same_start_and_reference": True,
        "non_gripper_policy_component_held_constant": "temporal ensemble of six joint targets, decay=0.01",
        "control_rate_hz": 12.5,
        "max_episode_seconds": args.max_seconds,
        "device": args.device,
        "strategies": strategies,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "comparison_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    evaluator = ROOT / "sim/evaluate_act.py"
    python = sys.executable
    summaries: list[dict] = []
    failures: list[dict] = []
    started = time.perf_counter()
    total = len(strategies) * len(DEMOS)
    for strategy_index, strategy in enumerate(strategies, start=1):
        for case_index, demo in enumerate(DEMOS, start=1):
            case = demo[0]
            tag = f"{strategy['name']}__{case}"
            output = args.output_dir / tag
            command = [
                python, str(evaluator),
                "--checkpoint", str(args.checkpoint.resolve()),
                "--episodes", "1", "--case", case,
                "--max-seconds", str(args.max_seconds),
                "--control-rate", "12.5", "--device", args.device,
                "--gripper-lookahead-steps", str(strategy["lookahead"]),
                "--gripper-strategy", strategy["name"],
                "--output-dir", str(output.resolve()),
            ]
            if args.save_videos and case_index == 1:
                command.extend(("--save-rollouts", "1"))
            else:
                command.extend(("--save-rollouts", "0"))
            print(f"[{len(summaries) + len(failures) + 1}/{total}] {strategy['name']} / {case}", flush=True)
            log_path = args.output_dir / f"{tag}.stdout.log"
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.run(command, cwd=ROOT, stdout=log,
                                      stderr=subprocess.STDOUT, check=False)
            if proc.returncode != 0:
                failures.append({"strategy": strategy["name"], "case": case,
                                 "returncode": proc.returncode, "log": str(log_path.resolve())})
                print(f"  FAILED (exit {proc.returncode}); see {log_path}", flush=True)
                continue
            summaries.append(summarize_run(strategy, case, output))
            print(f"  success={summaries[-1]['success']} lifted={summaries[-1]['lifted']} "
                  f"grip_acc={summaries[-1]['gripper_accuracy_vs_demo']:.3f} "
                  f"joint_rmse={summaries[-1]['mean_joint_chunk0_ensemble_rmse_rad']:.3f}", flush=True)

    elapsed = time.perf_counter() - started
    summary = {
        **plan,
        "runs_completed": len(summaries),
        "runs_failed": failures,
        "wall_time_s": elapsed,
        "results": summaries,
    }
    (args.output_dir / "comparison_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if summaries:
        with (args.output_dir / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[k for k, v in summaries[0].items() if k != "events" and k != "videos"])
            writer.writeheader()
            for row in summaries:
                writer.writerow({k: v for k, v in row.items() if k != "events" and k != "videos"})
    print(f"Completed {len(summaries)}/{total} runs in {elapsed:.1f}s; "
          f"aggregate: {args.output_dir / 'comparison_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

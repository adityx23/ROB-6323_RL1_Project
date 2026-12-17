"""Evaluate ACT on the three puck-start demonstrations and log rollout events."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.act_adapter import CAMERA_NAMES, TemporalActionEnsembler, load_adapter
from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model


CAMERAS = {"front": "puck_top", "side": "observer_side", "wrist": "gripper_robot_rgbd"}
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
GOAL_X_RANGE = (0.755, 0.805)
GOAL_Y_RANGE = (-0.15, 0.15)
PUCK_Y_STARTS = (("puck_center", 0.0), ("puck_plus22cm_y", 0.22), ("puck_minus22cm_y", -0.22))


def inside_goal(position: np.ndarray) -> bool:
    return bool(
        GOAL_X_RANGE[0] <= position[0] <= GOAL_X_RANGE[1]
        and GOAL_Y_RANGE[0] <= position[1] <= GOAL_Y_RANGE[1]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-seconds", type=float, default=8.0)
    parser.add_argument("--control-rate", type=float, default=12.5)
    parser.add_argument(
        "--episodes", type=int, default=len(PUCK_Y_STARTS),
        help="Total episodes, distributed evenly across the three fixed training starts.",
    )
    parser.add_argument(
        "--random-y-range-m", type=float, default=None,
        help="Sample each puck start y uniformly from [-range, +range] meters.",
    )
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.max_seconds <= 0 or args.control_rate <= 0:
        parser.error("max-seconds and control-rate must be positive")
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    if args.random_y_range_m is not None:
        if args.random_y_range_m <= 0:
            parser.error("random-y-range-m must be positive")
        random_starts = np.random.default_rng(args.seed).uniform(
            -args.random_y_range_m, args.random_y_range_m, size=args.episodes
        )
        trial_starts = [
            (f"random_y_{i:02d}", "random_y_uniform", float(y), i)
            for i, y in enumerate(random_starts, start=1)
        ]
        repeats_per_start = None
    else:
        if args.episodes % len(PUCK_Y_STARTS) != 0:
            parser.error(f"episodes must be a positive multiple of {len(PUCK_Y_STARTS)}")
        repeats_per_start = args.episodes // len(PUCK_Y_STARTS)
        trial_starts = [
            (f"{case_name}_rep{repeat:02d}", case_name, start_y, repeat)
            for case_name, start_y in PUCK_Y_STARTS
            for repeat in range(1, repeats_per_start + 1)
        ]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    adapter = load_adapter(args.checkpoint, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episode_rows = []
    step_rows = []
    steps_per_action = max(1, round(1.0 / (args.control_rate * 0.002)))

    for episode_name, case_name, start_y, repeat_index in trial_starts:
        model = build_model(puck=True, puck_y=start_y)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        joint_ids = np.asarray([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
            for name in JOINT_NAMES
        ], dtype=int)
        if np.any(joint_ids < 0):
            raise RuntimeError("Could not find all UR5e arm joints")
        qpos_addresses = model.jnt_qposadr[joint_ids].astype(int)
        puck_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")
        puck_qpos_address = int(model.jnt_qposadr[puck_joint_id])
        controller = UR5ePositionController(model)
        gripper_state = 0.0
        last_command = 0
        controller.apply(data, PositionCommand(data.qpos[qpos_addresses].copy(), GripperCommand.OPEN))
        renderer = mujoco.Renderer(model, height=128, width=128)
        ensemble = TemporalActionEnsembler(adapter.model.num_queries, decay=0.01)
        steps_per_action = max(1, round(1.0 / (args.control_rate * model.opt.timestep)))
        goal_entry_time = None
        puck_contact_motion_time = None
        initial_puck = data.qpos[puck_qpos_address:puck_qpos_address + 3].copy()
        steps = 0

        while data.time < args.max_seconds - model.opt.timestep / 2 and goal_entry_time is None:
            images = {}
            for camera_key, camera_name in CAMERAS.items():
                renderer.update_scene(data, camera=camera_name)
                images[camera_key] = renderer.render().copy()
            joints = data.qpos[qpos_addresses].astype(np.float32).copy()
            predicted = adapter.predict_chunk_continuous(images, joints, gripper_state)
            action, ensemble_stats = ensemble.aggregate(predicted)
            gripper_score = float(predicted[0, 6])
            action[6] = float(gripper_score >= 0.5)
            command = adapter.to_position_command(action)
            controller.apply(data, command)
            last_command = int(command.gripper)
            gripper_state = float(last_command)

            for _ in range(steps_per_action):
                if data.time >= args.max_seconds - model.opt.timestep / 2:
                    break
                mujoco.mj_step(model, data)
                puck_position = data.qpos[puck_qpos_address:puck_qpos_address + 3].copy()
                if puck_contact_motion_time is None and np.linalg.norm(puck_position[:2] - initial_puck[:2]) >= 0.01:
                    puck_contact_motion_time = float(data.time)
                if inside_goal(puck_position):
                    goal_entry_time = float(data.time)

            puck_position = data.qpos[puck_qpos_address:puck_qpos_address + 3].copy()
            step_rows.append({
                "episode": episode_name,
                "training_start": case_name,
                "repeat": repeat_index,
                "checkpoint": str(args.checkpoint.resolve()),
                "step": steps,
                "time_s": float(data.time),
                "puck_x_m": float(puck_position[0]),
                "puck_y_m": float(puck_position[1]),
                "puck_z_m": float(puck_position[2]),
                "goal_entry": inside_goal(puck_position),
                "gripper_command": last_command,
                "gripper_score_t0": gripper_score,
                "ensemble_candidate_count": int(ensemble_stats["candidate_count"]),
                **{f"observed_{name}_rad": float(joints[i]) for i, name in enumerate(JOINT_NAMES)},
                **{f"action_{name}_rad": float(action[i]) for i, name in enumerate(JOINT_NAMES)},
            })
            steps += 1

        renderer.close()
        final_puck = data.qpos[puck_qpos_address:puck_qpos_address + 3].copy()
        episode_rows.append({
            "episode": episode_name,
            "training_start": case_name,
            "repeat": repeat_index,
            "checkpoint": str(args.checkpoint.resolve()),
            "puck_start_x_m": float(initial_puck[0]),
            "puck_start_y_m": float(initial_puck[1]),
            "puck_final_x_m": float(final_puck[0]),
            "puck_final_y_m": float(final_puck[1]),
            "puck_contact_motion_time_s": puck_contact_motion_time,
            "goal_entry_time_s": goal_entry_time,
            "goal_entry": goal_entry_time is not None,
            "steps": steps,
            "duration_s": float(data.time),
        })
        print(
            f"{episode_name}: goal_entry={goal_entry_time is not None}, "
            f"goal_time={goal_entry_time}, puck_final={final_puck.round(3).tolist()}"
        )

    def write_csv(path: Path, rows: list[dict]) -> None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "episodes.csv", episode_rows)
    write_csv(args.output_dir / "steps.csv", step_rows)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "episode_count": len(episode_rows),
        "successes": sum(row["goal_entry"] for row in episode_rows),
        "success_rate": float(np.mean([row["goal_entry"] for row in episode_rows])),
        "success_definition": "puck center enters the 5 cm by 30 cm goal rectangle",
        "max_seconds": args.max_seconds,
        "control_rate_hz": args.control_rate,
        "seed": args.seed,
        "random_y_range_m": args.random_y_range_m,
        "episode_starts_y_m": [start_y for _, _, start_y, _ in trial_starts],
        "repeats_per_training_start": repeats_per_start,
        "results_by_training_start": {
            case_name: {
                "episodes": sum(row["training_start"] == case_name for row in episode_rows),
                "successes": sum(row["training_start"] == case_name and row["goal_entry"] for row in episode_rows),
                "success_rate": float(np.mean([row["goal_entry"] for row in episode_rows if row["training_start"] == case_name])),
            }
            for case_name in sorted({row["training_start"] for row in episode_rows})
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Evaluation summary: {summary['successes']}/{summary['episode_count']} goal entries")


if __name__ == "__main__":
    main()

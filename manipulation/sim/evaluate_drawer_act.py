"""Evaluate ACT on the drawer training starts and log common task events."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.act_adapter import CAMERA_NAMES, TemporalActionEnsembler, load_adapter
from sim.drawer_event_logging import (
    DEFAULT_DRAWER_SUCCESS_FRACTION,
    DEFAULT_DRAWER_TIME_LIMIT_S,
    DEFAULT_DRAWER_TRAVEL_M,
    DrawerEventTracker,
)
from sim.drawer_randomization import sample_handle_offsets
from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model


CAMERAS = {"front": "drawer_top", "side": "observer_side", "wrist": "gripper_robot_rgbd"}
JOINT_NAMES = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets" / "drawer_opening_v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-seconds", type=float, default=DEFAULT_DRAWER_TIME_LIMIT_S)
    parser.add_argument("--control-rate", type=float, default=6.25)
    parser.add_argument("--success-fraction", type=float, default=DEFAULT_DRAWER_SUCCESS_FRACTION)
    parser.add_argument("--repeats-per-case", type=int, default=1, help="Repeat each dataset handle position this many times")
    parser.add_argument("--random-episodes", type=int, default=0, help="Evaluate this many independently sampled valid handle positions")
    parser.add_argument("--seed", type=int, default=20261208, help="Seed for random handle position sampling")
    parser.add_argument("--record-videos", action="store_true", help="Save synchronized front/side/wrist rollout videos")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if (args.max_seconds <= 0 or args.control_rate <= 0
            or not 0 < args.success_fraction <= 1 or args.repeats_per_case < 1
            or args.random_episodes < 0):
        parser.error("max-seconds/control-rate must be positive, success-fraction in (0, 1], and episode counts nonnegative/positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    metadata = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    cases = metadata.get("episode_order", [])
    if args.random_episodes:
        rng = np.random.default_rng(args.seed)
        cases = []
        for index in range(1, args.random_episodes + 1):
            handle_y, handle_z = sample_handle_offsets(rng)
            cases.append({
                "source": f"random_{index:02d}",
                "handle_y_offset_m": handle_y,
                "handle_z_offset_m": handle_z,
            })
    if not cases:
        parser.error(f"no episode starts found in {args.dataset_dir / 'metadata.json'}; pass --random-episodes to sample handle positions")
    adapter = load_adapter(args.checkpoint, args.device)
    lookahead = int(getattr(adapter, "gripper_lookahead_steps", 3))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    event_rows: list[dict] = []
    episode_rows: list[dict] = []
    step_rows: list[dict] = []
    video_dir = args.output_dir / "rollout_videos"
    if args.record_videos:
        video_dir.mkdir(parents=True, exist_ok=True)
    video_paths: list[str] = []
    steps_per_action = max(1, round(1.0 / (args.control_rate * 0.002)))
    threshold_m = DEFAULT_DRAWER_TRAVEL_M * args.success_fraction

    repeated_cases = [
        (case, replicate)
        for case in cases
        for replicate in range(1, args.repeats_per_case + 1)
    ]
    for episode_number, (case, replicate) in enumerate(repeated_cases, start=1):
        handle_y = float(case["handle_y_offset_m"])
        handle_z = float(case.get("handle_z_offset_m", 0.0))
        model = build_model(
            drawer=True,
            drawer_handle_offset_y=handle_y,
            drawer_handle_offset_z=handle_z,
        )
        data = mujoco.MjData(model)
        home_key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(model, data, home_key_id)
        mujoco.mj_forward(model, data)
        joint_ids = np.asarray([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in JOINT_NAMES
        ], dtype=int)
        joint_qpos_addresses = model.jnt_qposadr[joint_ids].astype(int)
        home_joints = data.qpos[joint_qpos_addresses].copy()
        controller = UR5ePositionController(model)
        controller.apply(data, PositionCommand(home_joints, GripperCommand.OPEN))
        renderer = mujoco.Renderer(model, height=128, width=128)
        tracker = DrawerEventTracker(
            model, data, home_joints,
            drawer_travel_m=DEFAULT_DRAWER_TRAVEL_M,
            success_fraction=args.success_fraction,
        )
        ensemble = TemporalActionEnsembler(adapter.model.num_queries, decay=0.01)
        video_path = video_dir / f"{case['source']}_three_views.mp4" if args.record_videos else None
        writer = imageio.get_writer(
            video_path, fps=args.control_rate, codec="libx264", quality=8,
            macro_block_size=1,
        ) if video_path is not None else None
        gripper_state = 0.0
        last_gripper_command = 0
        step_number = 0
        max_seconds = min(args.max_seconds, DEFAULT_DRAWER_TIME_LIMIT_S)

        while data.time < max_seconds - model.opt.timestep / 2:
            images = {}
            for camera_name, model_camera in CAMERAS.items():
                renderer.update_scene(data, camera=model_camera)
                images[camera_name] = renderer.render().copy()
            if writer is not None:
                writer.append_data(np.concatenate(
                    (images["front"], images["side"], images["wrist"]), axis=1
                ))
            joint_angles = data.qpos[joint_qpos_addresses].astype(np.float32).copy()
            predicted = adapter.predict_chunk_continuous(images, joint_angles, gripper_state)
            action, ensemble_stats = ensemble.aggregate(predicted)
            horizon = min(lookahead + 1, len(predicted))
            gripper_scores = predicted[:horizon, 6]
            gripper_command = int(np.any(gripper_scores >= 0.5))
            action[6] = gripper_command
            command = adapter.to_position_command(action)
            controller.apply(data, command)
            gripper_state = float(command.gripper)
            last_gripper_command = int(command.gripper)

            remaining_steps = max(1, int(round((max_seconds - data.time) / model.opt.timestep)))
            physics_steps = min(steps_per_action, remaining_steps)
            for _ in range(physics_steps):
                mujoco.mj_step(model, data)
                tracker.update()

            drawer_open_m = float(data.qpos[tracker.drawer_qpos_address])
            step_rows.append({
                "episode": case["source"],
                "replicate": replicate,
                "checkpoint": str(args.checkpoint),
                "step": step_number,
                "time_s": float(data.time),
                "handle_y_offset_m": handle_y,
                "handle_z_offset_m": handle_z,
                "drawer_open_m": drawer_open_m,
                "drawer_open_fraction": drawer_open_m / DEFAULT_DRAWER_TRAVEL_M,
                "gripper_command": last_gripper_command,
                "gripper_lookahead_steps": lookahead,
                "gripper_score_current": float(predicted[0, 6]),
                "gripper_score_max_lookahead": float(np.max(gripper_scores)),
                "ensemble_candidates": int(ensemble_stats["candidate_count"]),
                **{f"measured_j{i+1}_rad": float(joint_angles[i]) for i in range(6)},
                **{f"action_j{i+1}_rad": float(action[i]) for i in range(6)},
            })
            step_number += 1

        tracker.finish(max_seconds)
        if writer is not None:
            writer.close()
            video_paths.append(str(video_path.resolve()))
        renderer.close()
        summary = tracker.summary()
        summary.update({
            "episode": case["source"],
            "replicate": replicate,
            "episode_index": episode_number,
            "checkpoint": str(args.checkpoint.resolve()),
            "handle_y_offset_m": handle_y,
            "handle_z_offset_m": handle_z,
            "duration_s": float(data.time),
            "success_threshold_m": threshold_m,
            "success_threshold_fraction": args.success_fraction,
            "success_by_time_limit": bool(summary["success"] and summary["success_time_s"] <= max_seconds),
            "event_count": len(tracker.events),
            "video_file": str(video_path.resolve()) if video_path is not None else "",
        })
        episode_rows.append(summary)
        for event in tracker.events:
            event_rows.append({
                "episode": case["source"],
                "replicate": replicate,
                "checkpoint": str(args.checkpoint.resolve()),
                "handle_y_offset_m": handle_y,
                "handle_z_offset_m": handle_z,
                **event,
            })
        print(
            f"{case['source']}: success={summary['success_by_time_limit']}, "
            f"opened={summary['drawer_open_m']:.3f}m, "
            f"contact={summary['handle_contact_time_s']}, "
            f"release={summary['handle_release_time_s']}, "
            f"home={summary['return_to_home_time_s']}"
        )

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "episodes.csv", episode_rows)
    write_csv(args.output_dir / "events.csv", event_rows)
    write_csv(args.output_dir / "steps.csv", step_rows)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "max_seconds": max_seconds,
        "drawer_travel_m": DEFAULT_DRAWER_TRAVEL_M,
        "success_fraction": args.success_fraction,
        "success_threshold_m": threshold_m,
        "episode_count": len(episode_rows),
        "successes": sum(row["success_by_time_limit"] for row in episode_rows),
        "success_rate": float(np.mean([row["success_by_time_limit"] for row in episode_rows])),
        "repeats_per_case": args.repeats_per_case,
        "repeats_randomized": False,
        "random_handle_episodes": args.random_episodes,
        "random_handle_seed": args.seed if args.random_episodes else None,
        "random_handle_y_range_m": [-0.12, 0.12] if args.random_episodes else None,
        "random_handle_z_range_m": [-0.04, 0.04] if args.random_episodes else None,
        "rollout_videos": video_paths,
        "episodes": episode_rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Eval summary: {summary_path}")


if __name__ == "__main__":
    main()

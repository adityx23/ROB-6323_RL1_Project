"""Replay recorded drawer commands and add shared event logs to HDF5 episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from sim.drawer_event_logging import DrawerEventTracker
from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model


ROOT = Path(__file__).resolve().parents[1]
JOINT_NAMES = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets" / "drawer_opening_v1")
    args = parser.parse_args()
    manifest_path = args.dataset_dir / "metadata.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for row in manifest["episode_order"]:
        episode_path = args.dataset_dir / row["file"]
        with h5py.File(episode_path, "r") as root:
            handle_y = float(root.attrs["handle_y_offset_m"])
            handle_z = float(root.attrs["handle_z_offset_m"])
            commands = root["command_action"][:]
            durations = root["action_duration_s"][:]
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
        home_joints = data.qpos[model.jnt_qposadr[joint_ids]].copy()
        controller = UR5ePositionController(model)
        controller.apply(data, PositionCommand(home_joints, GripperCommand.OPEN))
        tracker = DrawerEventTracker(model, data, home_joints)
        for command, duration in zip(commands, durations):
            gripper = GripperCommand.CLOSED if command[6] >= 0.5 else GripperCommand.OPEN
            controller.apply(data, PositionCommand(command[:6], gripper))
            physics_steps = max(1, int(round(float(duration) / model.opt.timestep)))
            for _ in range(physics_steps):
                mujoco.mj_step(model, data)
                tracker.update()
        tracker.finish()
        with h5py.File(episode_path, "r+") as root:
            if "events_json" in root:
                del root["events_json"]
            root.create_dataset("events_json", data=json.dumps(tracker.events), dtype=h5py.string_dtype("utf-8"))
            root.attrs["event_definitions"] = "sim/DRAWER_EVENT_LOGGING.md"
        row["events"] = tracker.summary()
        row["replay_drawer_open_m"] = float(data.qpos[model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        ]])
        print(f"{row['source']}: {json.dumps(row['events'], sort_keys=True)}")

    manifest["event_logging"] = "sim/DRAWER_EVENT_LOGGING.md"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

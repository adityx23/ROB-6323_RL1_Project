"""Collect three synchronized press-push-lift puck demos for ACT training."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.rectangle_waypoint_trajectory import interpolate_segment, solve_pose_ik
from sim.run_mujoco import build_model


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "datasets" / "puck_launch_act_v1"
CAMERAS = {
    "front": "puck_top",
    "side": "observer_side",
    "wrist": "gripper_robot_rgbd",
}
JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3",
)
TABLE_SURFACE_Z = 0.735
PUCK_HALF_HEIGHT = 0.012
PINCH_TO_ATTACHMENT = 0.1558
GOAL_CENTER_X = 0.78
GOAL_CENTER_Y = 0.0
GOAL_START_X = 0.755
GOAL_HALF_WIDTH_Y = 0.15
IMAGE_SIZE = 128
SAMPLE_RATE_HZ = 12.5
DEMO_STARTS = (
    ("puck_center", 0.0),
    ("puck_plus22cm_y", 0.22),
    ("puck_minus22cm_y", -0.22),
)


def plan_demo(model, data, site_id, puck_xy, seed_q):
    """Build the exact Cartesian path used by the recorded puck-launch demos."""
    rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    puck_top_z = TABLE_SURFACE_Z + 2 * PUCK_HALF_HEIGHT
    press_z = puck_top_z + PINCH_TO_ATTACHMENT - 0.003
    approach = np.array([puck_xy[0], puck_xy[1], press_z + 0.12])
    press = np.array([puck_xy[0], puck_xy[1], press_z])
    stroke_end_x = 0.30
    fraction = (stroke_end_x - puck_xy[0]) / (GOAL_CENTER_X - puck_xy[0])
    stroke_end_y = puck_xy[1] + fraction * (GOAL_CENTER_Y - puck_xy[1])
    stroke_end_y += np.sign(puck_xy[1]) * 0.04
    push_end = np.array([stroke_end_x, stroke_end_y, press_z])
    lift_end = push_end + np.array([0.0, 0.0, 0.16])

    waypoints = (
        ("approach", approach, 30.0),
        ("press", press, 30.0),
        ("push", push_end, 100.0),
        ("lift", lift_end, 30.0),
    )
    plan = []
    current = data.site_xpos[site_id].copy()
    q = seed_q.copy()
    max_error = 0.0
    for phase, goal, rate in waypoints:
        for point in interpolate_segment(current, goal, 0.01):
            q, pos_error, rot_error = solve_pose_ik(
                model, data, site_id, point, rotation, q,
                max_iterations=240, position_tolerance=0.001,
            )
            max_error = max(max_error, pos_error)
            if pos_error > 0.004 or rot_error > 0.02:
                raise RuntimeError(
                    f"IK failed in {phase}: position={pos_error:.4f} m, "
                    f"rotation={rot_error:.4f} rad"
                )
            plan.append((phase, q.copy(), rate))
        current = goal.copy()
    return plan, max_error, press_z


def collect_episode(name: str, puck_y: float) -> dict:
    model = build_model(puck=True, puck_y=puck_y)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    puck_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")
    puck_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "puck")
    if min(site_id, puck_joint_id, puck_body_id) < 0:
        raise RuntimeError("Puck scene is missing a required site, joint, or body")
    puck_qpos_address = int(model.jnt_qposadr[puck_joint_id])
    joint_ids = np.asarray([model.actuator_trnid[i, 0] for i in range(6)], dtype=int)
    joint_qpos_addresses = model.jnt_qposadr[joint_ids].astype(int)
    puck_initial = data.qpos[puck_qpos_address:puck_qpos_address + 3].copy()
    plan, max_ik_error, press_z = plan_demo(
        model, data, site_id, puck_initial[:2].copy(), initial_qpos[:6]
    )

    # Planning changes qpos during IK; restore the exact scene home state.
    data.qpos[:] = initial_qpos
    data.qvel[:] = initial_qvel
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    controller.apply(data, PositionCommand(initial_qpos[:6], GripperCommand.OPEN))
    renderer = mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE)
    sample_steps = max(1, round(1.0 / (SAMPLE_RATE_HZ * model.opt.timestep)))

    images = {name: [] for name in CAMERAS}
    states: list[np.ndarray] = []
    timestamps: list[float] = []
    phases: list[str] = []
    puck_positions: list[np.ndarray] = []
    sample_phase = "home_open"
    commanded_gripper = 0
    physics_steps = 0
    goal_entry = False
    max_puck_x = float(puck_initial[0])

    def sample() -> None:
        for camera_key, camera_name in CAMERAS.items():
            renderer.update_scene(data, camera=camera_name)
            images[camera_key].append(renderer.render().copy())
        state = np.concatenate((
            data.qpos[joint_qpos_addresses].astype(np.float32),
            np.asarray([commanded_gripper], dtype=np.float32),
        ))
        states.append(state)
        timestamps.append(float(data.time))
        phases.append(sample_phase)
        puck_positions.append(data.qpos[puck_qpos_address:puck_qpos_address + 3].copy())

    def advance(steps: int) -> None:
        nonlocal physics_steps, goal_entry, max_puck_x
        for _ in range(steps):
            mujoco.mj_step(model, data)
            physics_steps += 1
            puck_pos = data.qpos[puck_qpos_address:puck_qpos_address + 3]
            max_puck_x = max(max_puck_x, float(puck_pos[0]))
            goal_entry |= bool(
                puck_pos[0] >= GOAL_START_X
                and abs(puck_pos[1] - GOAL_CENTER_Y) <= GOAL_HALF_WIDTH_Y
            )
            if physics_steps % sample_steps == 0:
                sample()

    sample()  # t=0: home pose, open gripper.
    close_steps = int(round(0.6 / model.opt.timestep))
    controller.apply(data, PositionCommand(initial_qpos[:6], GripperCommand.CLOSED))
    commanded_gripper = 1
    sample_phase = "close_gripper"
    advance(close_steps)

    last_phase = None
    for phase, target_q, rate in plan:
        sample_phase = phase
        controller.apply(data, PositionCommand(target_q, GripperCommand.CLOSED))
        advance(max(1, round(1.0 / (rate * model.opt.timestep))))
        if phase != last_phase:
            last_phase = phase

    sample_phase = "coast_after_lift"
    advance(int(round(3.0 / model.opt.timestep)))
    if timestamps[-1] < data.time - model.opt.timestep / 2:
        sample()
    renderer.close()

    all_states = np.stack(states).astype(np.float32)
    obs_states = all_states[:-1]
    next_states = all_states[1:]
    obs_images = {camera: np.stack(frames[:-1]).astype(np.uint8) for camera, frames in images.items()}
    obs_times = np.asarray(timestamps[:-1], dtype=np.float32)
    action_times = np.asarray(timestamps[1:], dtype=np.float32)
    action_durations = action_times - obs_times
    final_puck = data.qpos[puck_qpos_address:puck_qpos_address + 3].copy()
    print(
        f"{name}: {len(obs_times)} transitions, puck start Y={puck_y:+.2f} m, "
        f"goal_entry={goal_entry}, max_x={max_puck_x:.3f} m, "
        f"final={final_puck.round(3).tolist()}, max IK error={max_ik_error:.4f} m"
    )
    return {
        "states": obs_states,
        "actions": next_states,
        "images": obs_images,
        "timestamp_s": obs_times,
        "action_timestamp_s": action_times,
        "action_duration_s": action_durations.astype(np.float32),
        "phase": np.asarray(phases[:-1], dtype="S32"),
        "puck_position_world_m": np.stack(puck_positions[:-1]).astype(np.float32),
        "puck_start_world_xy_m": puck_initial[:2].astype(np.float32),
        "puck_final_world_xyz_m": final_puck.astype(np.float32),
        "goal_entry": bool(goal_entry),
        "max_puck_x_m": max_puck_x,
        "max_ik_error_m": max_ik_error,
        "press_attachment_z_m": press_z,
        "duration_s": float(data.time),
    }


def write_episode(path: Path, name: str, episode: dict) -> None:
    with h5py.File(path, "w") as root:
        root.attrs["sim"] = True
        root.attrs["source_episode"] = name
        root.attrs["source_format"] = "puck_launch_synchronized_state_image_v1"
        root.attrs["observation_note"] = "six measured UR5e joint angles plus binary commanded gripper state at time t"
        root.attrs["action_note"] = "six measured UR5e joint angles plus binary commanded gripper state at observation t+1"
        root.attrs["action_alignment"] = "action[t] is the measured joint and gripper state from observation t+1"
        observations = root.create_group("observations")
        observations.create_dataset("qpos", data=episode["states"])
        observations.create_dataset("timestamp_s", data=episode["timestamp_s"])
        observations.create_dataset("action_timestamp_s", data=episode["action_timestamp_s"])
        observations.create_dataset("action_duration_s", data=episode["action_duration_s"])
        observations.create_dataset("phase", data=episode["phase"])
        observations.create_dataset("puck_position_world_m", data=episode["puck_position_world_m"])
        images_group = observations.create_group("images")
        for camera in ("front", "side", "wrist"):
            images_group.create_dataset(
                camera, data=episode["images"][camera],
                chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3),
                compression="gzip", compression_opts=1, shuffle=True,
            )
        root.create_dataset("action", data=episode["actions"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    episodes_meta = []
    summary_rows = []
    for index, (name, puck_y) in enumerate(DEMO_STARTS):
        print(f"Collecting {name}...", flush=True)
        episode = collect_episode(name, puck_y)
        filename = f"episode_{index}.hdf5"
        write_episode(OUTPUT_DIR / filename, name, episode)
        sample_count = int(episode["states"].shape[0])
        episodes_meta.append({
            "source": name,
            "file": filename,
            "puck_start_world_xy_m": episode["puck_start_world_xy_m"].tolist(),
            "sample_count": sample_count,
            "duration_s": episode["duration_s"],
            "goal_entry": episode["goal_entry"],
            "max_puck_x_m": episode["max_puck_x_m"],
            "size_bytes": (OUTPUT_DIR / filename).stat().st_size,
        })
        summary_rows.append({
            "demo": name,
            "puck_start_y_m": puck_y,
            "sample_count": sample_count,
            "duration_s": episode["duration_s"],
            "goal_entry": episode["goal_entry"],
            "max_puck_x_m": episode["max_puck_x_m"],
            "final_puck_x_m": float(episode["puck_final_world_xyz_m"][0]),
            "final_puck_y_m": float(episode["puck_final_world_xyz_m"][1]),
        })

    metadata = {
        "format": "original_ACT_HDF5",
        "dataset": "UR5e puck press-push-lift three-demo dataset",
        "version": 1,
        "episode_count": len(episodes_meta),
        "dataset_dir": str(OUTPUT_DIR.resolve()),
        "episode_order": episodes_meta,
        "action_timing": "source row t+1 drives interval after observation t",
        "observation_state": "six measured joint positions in radians plus binary commanded gripper state at t",
        "action_state": "six measured joint positions in radians plus binary commanded gripper state from observation t+1",
        "camera_names": ["front", "side", "wrist"],
        "camera_mapping": CAMERAS,
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE, 3],
        "state_dim": 7,
        "action_dim": 7,
        "sampling_rate_hz": SAMPLE_RATE_HZ,
        "episode_len_max": max(item["sample_count"] for item in episodes_meta),
        "goal_center_world_xy_m": [GOAL_CENTER_X, GOAL_CENTER_Y],
        "source_runs": ["puck_launch_center_3view", "puck_launch_plus22cm_y_3view", "puck_launch_minus22cm_y_3view"],
        "note": "Images and states were recollected synchronously by replaying the same scripted demos; videos alone do not contain state/action labels.",
    }
    (OUTPUT_DIR / "act_dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (OUTPUT_DIR / "demo_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved {len(episodes_meta)} ACT episodes to {OUTPUT_DIR}")
    print(f"Metadata: {OUTPUT_DIR / 'act_dataset.json'}")


if __name__ == "__main__":
    main()

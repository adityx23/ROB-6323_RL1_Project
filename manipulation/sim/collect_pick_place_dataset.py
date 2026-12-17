"""Collect six synchronized RGB and robot-state pick-and-place demonstrations.

Outputs are compact, per-episode NPZ files suitable for conversion to ACT,
Diffusion Policy, or other imitation-learning formats. The scripted expert
uses known object coordinates, seeded Cartesian IK, and position control.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from sim.known_cube_pick_place import PLACE_AREAS, plan_keypoints
from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "datasets" / "pick_place_v1"
CAMERAS = ("observer_overview", "observer_side", "gripper_robot_rgbd")
IMAGE_SIZE = 128
TARGET_RATE_HZ = 12.5
TABLE_TOP_Z = 0.735
CUBE_HALF = 0.025

DEMOS = (
    ("red_center_to_red", "red", "red", 0.0),
    ("red_plus_y_to_red", "red", "red", 0.18),
    ("red_minus_y_to_red", "red", "red", -0.18),
    ("blue_center_to_blue", "light_blue", "blue", 0.0),
    ("blue_plus_y_to_blue", "light_blue", "blue", 0.18),
    ("blue_minus_y_to_blue", "light_blue", "blue", -0.18),
)


def collect_episode(
    name: str,
    cube_color: str,
    place_area: str,
    pick_y: float,
    pick_x: float = 0.0,
) -> dict[str, np.ndarray | str | float | int]:
    """Run one scripted demonstration while sampling synchronized outputs."""
    cube = ColoredCube(pick_x, pick_y, cube_color, name="dataset_cube")
    model = build_model((cube,))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    home_qpos = data.qpos.copy()
    home_qvel = data.qvel.copy()
    home_q = home_qpos[:6].copy()
    arm_joint_ids = np.asarray(
        [model.actuator_trnid[aid, 0] for aid in range(6)], dtype=int
    )
    qpos_addresses = model.jnt_qposadr[arm_joint_ids].astype(int)
    dof_addresses = model.jnt_dofadr[arm_joint_ids].astype(int)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "dataset_cube_free")
    if site_id < 0 or cube_joint_id < 0:
        raise RuntimeError("Required attachment site or cube free joint is missing")
    cube_qpos_address = int(model.jnt_qposadr[cube_joint_id])
    cube_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dataset_cube")
    if cube_body < 0:
        raise RuntimeError("Could not find dataset cube body")

    rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    pick_xy = np.array([pick_x, pick_y])
    place_xy = PLACE_AREAS[place_area]
    plan, max_pos_residual, max_rot_residual = plan_keypoints(
        model, data, site_id, rotation, home_q, 0.004, pick_xy, place_xy
    )
    # IK planning modifies the arm qpos while evaluating forward kinematics.
    data.qpos[:] = home_qpos
    data.qvel[:] = home_qvel
    mujoco.mj_forward(model, data)

    controller = UR5ePositionController(model)
    initial_gripper = GripperCommand.OPEN
    controller.apply(data, PositionCommand(home_q, initial_gripper))
    steps_per_sample = max(1, round(1 / (TARGET_RATE_HZ * model.opt.timestep)))
    renderer = mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE)

    images: dict[str, list[np.ndarray]] = {camera: [] for camera in CAMERAS}
    joint_angles: list[np.ndarray] = []
    joint_torques: list[np.ndarray] = []
    action_joint_angles: list[np.ndarray] = []
    gripper_states: list[int] = []
    timestamps: list[float] = []
    phases: list[str] = []
    cube_positions: list[np.ndarray] = []

    def sample(action_q: np.ndarray, gripper: GripperCommand, phase: str) -> None:
        for camera in CAMERAS:
            renderer.update_scene(data, camera=camera)
            images[camera].append(renderer.render().copy())
        joint_angles.append(data.qpos[qpos_addresses].copy())
        # Generalized actuator torque in each UR5e joint's positive axis
        # direction. This is actuator effort from position servos, not total
        # inverse-dynamics effort or a directly commanded torque.
        joint_torques.append(data.qfrc_actuator[dof_addresses].copy())
        action_joint_angles.append(action_q.copy())
        gripper_states.append(int(gripper))
        timestamps.append(float(data.time))
        phases.append(phase)
        cube_positions.append(data.xpos[cube_body].copy())

    sample(home_q, initial_gripper, "home")
    last_phase = None
    for phase, target_q, gripper, dwell in plan:
        controller.apply(data, PositionCommand(target_q, gripper))
        total_steps = max(steps_per_sample, round(dwell / model.opt.timestep))
        remaining = total_steps
        while remaining > 0:
            chunk = min(steps_per_sample, remaining)
            for _ in range(chunk):
                mujoco.mj_step(model, data)
            remaining -= chunk
            sample(target_q, gripper, phase)
        if phase != last_phase:
            print(f"  {name}: {phase} at {data.time:.2f}s")
            last_phase = phase

    renderer.close()
    final_cube = data.xpos[cube_body].copy()
    target = np.array([place_xy[0], place_xy[1], TABLE_TOP_Z + CUBE_HALF])
    placement_error = float(np.linalg.norm(final_cube - target))
    result: dict[str, np.ndarray | str | float | int] = {
        **{f"image_{camera}": np.stack(frames).astype(np.uint8) for camera, frames in images.items()},
        "timestamp_s": np.asarray(timestamps, dtype=np.float32),
        "joint_position_rad": np.stack(joint_angles).astype(np.float32),
        "joint_torque_nm": np.stack(joint_torques).astype(np.float32),
        "action_joint_position_rad": np.stack(action_joint_angles).astype(np.float32),
        "gripper_state": np.asarray(gripper_states, dtype=np.uint8),
        "phase": np.asarray(phases, dtype="U24"),
        "cube_position_world_m": np.stack(cube_positions).astype(np.float32),
        "demo_name": name,
        "cube_color": cube_color,
        "place_area": place_area,
        "pick_y_offset_m": float(pick_y),
        "pick_x_offset_m": float(pick_x),
        "placement_error_m": placement_error,
        "max_ik_position_residual_m": max_pos_residual,
        "max_ik_orientation_residual_rad": max_rot_residual,
        "control_rate_hz": TARGET_RATE_HZ,
        "physics_timestep_s": float(model.opt.timestep),
        "image_width": IMAGE_SIZE,
        "image_height": IMAGE_SIZE,
        "camera_names": np.asarray(CAMERAS, dtype="U32"),
        "joint_names": np.asarray(
            ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"),
            dtype="U24",
        ),
    }
    print(
        f"  {name}: {len(timestamps)} synchronized samples, "
        f"placement error {placement_error:.3f} m, duration {data.time:.2f} s"
    )
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, color, place_area, pick_y in DEMOS:
        print(f"Collecting {name}...")
        episode = collect_episode(name, color, place_area, pick_y)
        output_path = OUTPUT_DIR / f"{name}.npz"
        np.savez_compressed(output_path, **episode)
        manifest.append({
            "name": name,
            "file": output_path.name,
            "cube_color": color,
            "pick_world_xy_m": [0.0, pick_y],
            "place_area": place_area,
            "sample_count": int(episode["timestamp_s"].shape[0]),
            "placement_error_m": float(episode["placement_error_m"]),
            "duration_s": float(episode["timestamp_s"][-1]),
            "size_bytes": output_path.stat().st_size,
        })
    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset": "MuJoCo UR5e scripted pick-and-place demonstrations",
        "version": 1,
        "episodes": manifest,
    }, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} episodes under {OUTPUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

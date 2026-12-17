"""Script one UR5e drawer opening pass using a single-finger hook motion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMERA_VIEWS = {
    "front": "drawer_top",
    "side": "observer_side",
    "wrist": "gripper_robot_rgbd",
}
ARM_JOINT_NAMES = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.drawer_randomization import sample_handle_offsets, validate_handle_offsets
from sim.drawer_event_logging import DrawerEventTracker
from sim.rectangle_waypoint_trajectory import interpolate_segment, solve_pose_ik
from sim.run_mujoco import build_model


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without opening the MuJoCo viewer.")
    parser.add_argument("--record", action="store_true", help="Save a video from a fixed camera.")
    parser.add_argument(
        "--camera", choices=("drawer_top", "observer_side", "gripper_robot_rgbd"),
        default="drawer_top", help="Camera used when recording the demo.",
    )
    parser.add_argument("--pull-distance", type=float, default=0.16, help="Drawer pull travel in meters (max 0.18).")
    parser.add_argument("--target-rate", type=float, default=6.25, help="Position target update rate in Hz; defaults to a 20-second pass.")
    parser.add_argument("--spacing", type=float, default=0.01, help="Cartesian waypoint spacing in meters.")
    parser.add_argument("--handle-y-offset", type=float, default=0.0, help="Handle offset from front center in Y, meters.")
    parser.add_argument("--handle-z-offset", type=float, default=0.0, help="Handle offset from centered height in Z, meters.")
    parser.add_argument("--randomize-handle", action="store_true", help="Sample a new safe handle Y/Z offset.")
    parser.add_argument("--max-handle-y-offset", type=float, default=0.12, help="Random Y range is ± this many meters (max 0.13).")
    parser.add_argument("--max-handle-z-offset", type=float, default=0.04, help="Random Z range is ± this many meters (max 0.044).")
    parser.add_argument("--seed", type=int, default=None, help="Seed for repeatable handle randomization.")
    parser.add_argument("--output", type=Path, default=None, help="Optional MP4 output path.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Also save 128x128 three-view observations and ACT-compatible HDF5 data.")
    parser.add_argument("--episode-index", type=int, default=0, help="HDF5 episode number when --dataset-dir is used.")
    parser.add_argument("--demo-name", default="drawer_demo", help="Name recorded in the HDF5 manifest and video filename.")
    parser.add_argument("--overwrite-existing", action="store_true", help="Replace the selected HDF5 episode and stitched video.")
    args = parser.parse_args()
    if not 0.0 < args.pull_distance <= 0.18:
        parser.error("pull distance must be between 0 and 0.18 m")
    if args.target_rate <= 0 or args.spacing <= 0:
        parser.error("target rate and waypoint spacing must be positive")
    if args.randomize_handle and (args.handle_y_offset != 0.0 or args.handle_z_offset != 0.0):
        parser.error("use either --randomize-handle or explicit handle offsets")
    if args.randomize_handle:
        handle_y, handle_z = sample_handle_offsets(
            np.random.default_rng(args.seed), args.max_handle_y_offset, args.max_handle_z_offset
        )
    else:
        try:
            handle_y, handle_z = validate_handle_offsets(args.handle_y_offset, args.handle_z_offset)
        except ValueError as exc:
            parser.error(str(exc))

    model = build_model(
        drawer=True,
        drawer_handle_offset_y=handle_y,
        drawer_handle_offset_z=handle_z,
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    home_qpos, home_qvel = data.qpos.copy(), data.qvel.copy()

    attachment_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    pinch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_pinch")
    handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_handle")
    drawer_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
    gripper_driver_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_right_driver_joint")
    if min(attachment_id, pinch_id, handle_id, drawer_joint_id, gripper_driver_id) < 0:
        raise RuntimeError("Drawer model is missing the attachment, pinch, handle, or slide joint")
    arm_qpos_addresses = np.array([
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in ARM_JOINT_NAMES
    ], dtype=int)
    arm_dof_addresses = np.array([
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in ARM_JOINT_NAMES
    ], dtype=int)
    gripper_qpos_address = int(model.jnt_qposadr[gripper_driver_id])
    event_tracker = DrawerEventTracker(model, data, home_qpos[arm_qpos_addresses])

    attachment_home = data.site_xpos[attachment_id].copy()
    rotation_home = data.site_xmat[attachment_id].reshape(3, 3).copy()
    pinch_home = data.site_xpos[pinch_id].copy()
    pinch_offset_local = rotation_home.T @ (pinch_home - attachment_home)
    handle_start = data.geom_xpos[handle_id].copy()

    # At home the jaws span along the handle. A 90-degree yaw makes the jaw
    # span perpendicular to the crossbar. The +X finger is placed in the 3 cm
    # gap between the red handle and drawer front, ready to hook and pull.
    rotation_hook = rotation_z(np.pi / 2) @ rotation_home
    jaw_half_span = 0.0467
    # Place the pad center just to the drawer-facing side of the 24 mm handle;
    # its 22 mm pad width overlaps the bar by only about 1 mm.
    inner_finger_x = handle_start[0] + 0.022
    pinch_hook = np.array([
        inner_finger_x - jaw_half_span,
        handle_start[1],
        handle_start[2] - 0.005,
    ])
    pinch_align = pinch_hook.copy()
    pinch_align[2] = pinch_home[2]
    pinch_pulled = pinch_hook.copy()
    pinch_pulled[0] -= args.pull_distance
    pinch_home_rotated = pinch_home.copy()

    # Each waypoint is a named pinch-site target and desired attachment frame.
    waypoints: list[tuple[str, np.ndarray, np.ndarray]] = []

    # Rotate the gripper in place at home, sampling the yaw to keep the motion smooth.
    for angle in np.linspace(0.0, np.pi / 2, 19)[1:]:
        target_rotation = rotation_z(angle) @ rotation_home
        waypoints.append(("rotate gripper 90 deg", pinch_home_rotated, target_rotation))

    # Align in XY while holding the original home height, pause to settle, then
    # lower in a separate slow Z-only approach onto the handle gap.
    for point in interpolate_segment(pinch_home, pinch_align, args.spacing):
        point[2] = pinch_home[2]
        waypoints.append(("align above handle", point, rotation_hook))
    waypoints.extend([("pause above handle", pinch_align, rotation_hook)] * 4)
    for point in interpolate_segment(pinch_align, pinch_hook, args.spacing):
        waypoints.append(("lower inner finger into handle gap", point, rotation_hook))

    # Hook the bar with the open inner finger and pull in the drawer's slide direction.
    for point in interpolate_segment(pinch_hook, pinch_pulled, args.spacing):
        waypoints.append(("pull drawer open", point, rotation_hook))
    waypoints.extend([("hold drawer open", pinch_pulled, rotation_hook)] * 6)

    # Reverse the approach in the requested order: lift, return in XY, rotate last.
    lift_target = pinch_pulled.copy()
    lift_target[2] = pinch_home[2]
    for point in interpolate_segment(pinch_pulled, lift_target, args.spacing):
        waypoints.append(("lift to home height", point, rotation_hook))
    home_xy_at_height = pinch_home.copy()
    home_xy_at_height[2] = lift_target[2]
    for point in interpolate_segment(lift_target, home_xy_at_height, args.spacing):
        waypoints.append(("return XY to home", point, rotation_hook))
    for angle in np.linspace(np.pi / 2, 0.0, 19)[1:]:
        target_rotation = rotation_z(angle) @ rotation_home
        waypoints.append(("rotate gripper back to home", pinch_home, target_rotation))

    plan: list[tuple[str, np.ndarray]] = []
    seed = home_qpos[:6].copy()
    max_position_error = 0.0
    max_rotation_error = 0.0
    for label, pinch_target, target_rotation in waypoints:
        attachment_target = pinch_target - target_rotation @ pinch_offset_local
        seed, position_error, rotation_error = solve_pose_ik(
            model, data, attachment_id, attachment_target, target_rotation, seed
        )
        max_position_error = max(max_position_error, position_error)
        max_rotation_error = max(max_rotation_error, rotation_error)
        if position_error > 0.005 or rotation_error > 0.02:
            raise RuntimeError(
                f"IK failed during {label}: {position_error:.4f} m, {rotation_error:.4f} rad "
                f"at pinch target {np.round(pinch_target, 3).tolist()}"
            )
        plan.append((label, seed.copy()))

    # Restore the real initial state after the IK planner's forward-kinematic probes.
    data.qpos[:] = home_qpos
    data.qvel[:] = home_qvel
    mujoco.mj_forward(model, data)
    controller.apply(data, PositionCommand(home_qpos[:6], GripperCommand.OPEN))

    steps_per_target = max(1, round(1.0 / (args.target_rate * model.opt.timestep)))
    dataset_enabled = args.dataset_dir is not None
    if dataset_enabled and args.episode_index < 0:
        parser.error("episode index must be non-negative")
    if dataset_enabled:
        args.dataset_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = args.dataset_dir / f"episode_{args.episode_index}.hdf5"
        if dataset_path.exists() and not args.overwrite_existing:
            parser.error(f"refusing to overwrite existing dataset episode: {dataset_path}")
        video_path = args.output or (args.dataset_dir / "videos" / f"{args.demo_name}_three_views.mp4")
    else:
        dataset_path = None
        video_path = args.output or (
        ROOT / "outputs" / "videos" / (
            f"drawer_opening_demo_y_{handle_y:+.3f}_z_{handle_z:+.3f}_{args.camera}.mp4"
            if handle_y != 0.0 or handle_z != 0.0
            else f"drawer_opening_demo_{args.camera}.mp4"
        )
        )
    renderer = None
    writer = None
    dataset_renderer = None
    dataset_writer = None
    video_fps = 25
    if args.record:
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Recording requires imageio and imageio-ffmpeg in the project venv") from exc
        video_path.parent.mkdir(parents=True, exist_ok=True)
        if dataset_enabled:
            dataset_writer = imageio.get_writer(video_path, fps=video_fps, codec="libx264", quality=8, macro_block_size=1)
        else:
            renderer = mujoco.Renderer(model, height=480, width=640)
            writer = imageio.get_writer(video_path, fps=video_fps, codec="libx264", quality=8, macro_block_size=1)

    sampled: dict[str, list] = {
        "joint_position_rad": [], "joint_velocity_rad_s": [], "joint_torque_nm": [],
        "gripper_position": [], "gripper_state": [], "timestamp_s": [], "phase": [],
        "images": {camera: [] for camera in CAMERA_VIEWS},
    }
    command_actions: list[np.ndarray] = []
    if dataset_enabled:
        dataset_renderer = mujoco.Renderer(model, height=128, width=128)

        def capture_dataset_state(phase: str) -> None:
            rendered: dict[str, np.ndarray] = {}
            for camera, model_camera in CAMERA_VIEWS.items():
                dataset_renderer.update_scene(data, camera=model_camera)
                rendered[camera] = dataset_renderer.render().copy()
                sampled["images"][camera].append(rendered[camera])
            joints = data.qpos[arm_qpos_addresses].astype(np.float32).copy()
            gripper_position = float(data.qpos[gripper_qpos_address])
            gripper_state = int(gripper_position >= 0.4)
            sampled["joint_position_rad"].append(joints)
            sampled["joint_velocity_rad_s"].append(data.qvel[arm_dof_addresses].astype(np.float32).copy())
            sampled["joint_torque_nm"].append(data.qfrc_actuator[arm_dof_addresses].astype(np.float32).copy())
            sampled["gripper_position"].append(gripper_position)
            sampled["gripper_state"].append(gripper_state)
            sampled["timestamp_s"].append(float(data.time))
            sampled["phase"].append(phase)
            if dataset_writer is not None:
                stitched = np.concatenate([rendered[camera] for camera in CAMERA_VIEWS], axis=1)
                for _ in range(max(1, round(video_fps / args.target_rate))):
                    dataset_writer.append_data(stitched)

        capture_dataset_state("home")

    print(
        f"Planned {len(plan)} targets: yaw 90 deg, hook at {pinch_hook.round(3).tolist()}, "
        f"pull {args.pull_distance:.2f} m, lift/return/restore; "
        f"max IK residual {max_position_error:.4f} m / {max_rotation_error:.4f} rad."
    )
    print(f"Handle offset from front center: Y={handle_y:+.3f} m, Z={handle_z:+.3f} m")
    print(f"Planned final joint error from home: {np.linalg.norm(plan[-1][1] - home_qpos[:6]):.4f} rad")
    plan.append(("settle at home", home_qpos[:6].copy()))
    previous_label = None
    next_video_frame = 0.0
    gripper_handle_contact_steps = 0
    first_handle_contact = None
    peak_handle_contact_force = 0.0
    max_drawer_q = 0.0
    first_drawer_obstruction = None
    for label, target_q in plan:
        controller.apply(data, PositionCommand(target_q, GripperCommand.OPEN))
        target_steps = (
            steps_per_target * max(1, round(1.0 / (steps_per_target * model.opt.timestep)))
            if label == "settle at home" else steps_per_target
        )
        for step_index in range(target_steps):
            mujoco.mj_step(model, data)
            event_tracker.update()
            drawer_qpos_addr = int(model.jnt_qposadr[drawer_joint_id])
            max_drawer_q = max(max_drawer_q, float(data.qpos[drawer_qpos_addr]))
            if data.qpos[drawer_qpos_addr] > 0.006 and first_drawer_obstruction is None:
                for contact_index in range(data.ncon):
                    contact = data.contact[contact_index]
                    names = (
                        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "",
                        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "",
                    )
                    if any("drawer_" in name for name in names) and any("cabinet" in name or name == "table_top" for name in names):
                        first_drawer_obstruction = (data.time, names, float(contact.dist))
                        break
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                if handle_id in (contact.geom1, contact.geom2):
                    other_id = contact.geom2 if contact.geom1 == handle_id else contact.geom1
                    other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_id) or "unnamed"
                    if other_name.startswith("gripper_"):
                        gripper_handle_contact_steps += 1
                        contact_force = np.zeros(6)
                        mujoco.mj_contactForce(model, data, contact_index, contact_force)
                        peak_handle_contact_force = max(peak_handle_contact_force, float(np.linalg.norm(contact_force[:3])))
                        if first_handle_contact is None:
                            first_handle_contact = (
                                data.time,
                                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1),
                                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2),
                                float(contact.dist), np.round(contact.frame[:3], 3).tolist(),
                                np.round(contact_force[:3], 2).tolist(),
                                float(data.qvel[model.jnt_dofadr[drawer_joint_id]]),
                            )
            if renderer is not None and writer is not None and data.time + 1e-9 >= next_video_frame:
                renderer.update_scene(data, camera=args.camera)
                writer.append_data(renderer.render())
                next_video_frame += 1.0 / video_fps
            if dataset_enabled and (
                (step_index + 1) % steps_per_target == 0 or step_index + 1 == target_steps
            ):
                capture_dataset_state(label)
                command_actions.append(
                    np.concatenate((target_q.astype(np.float32), np.array([0.0], dtype=np.float32)))
                )
        if label != previous_label:
            drawer_qpos = int(model.jnt_qposadr[drawer_joint_id])
            print(f"{label}: t={data.time:.2f}s, drawer={data.qpos[drawer_qpos]:.3f} m")
            previous_label = label

    if writer is not None:
        writer.close()
    if renderer is not None:
        renderer.close()
    if dataset_writer is not None:
        dataset_writer.close()
    if dataset_renderer is not None:
        dataset_renderer.close()
    event_tracker.finish()

    if dataset_enabled:
        joint_positions = np.stack(sampled["joint_position_rad"]).astype(np.float32)
        gripper_positions = np.asarray(sampled["gripper_position"], dtype=np.float32).reshape(-1, 1)
        gripper_states = np.asarray(sampled["gripper_state"], dtype=np.float32).reshape(-1, 1)
        state_qpos = np.concatenate((joint_positions, gripper_states), axis=1)
        timestamps = np.asarray(sampled["timestamp_s"], dtype=np.float64)
        transition_count = len(command_actions)
        if len(state_qpos) != transition_count + 1:
            raise RuntimeError(
                f"observation/action alignment error: {len(state_qpos)} states for {transition_count} transitions"
            )
        with h5py.File(dataset_path, "w") as root:
            root.attrs["sim"] = True
            root.attrs["source_format"] = "robocup_drawer_demo_v1"
            root.attrs["source_episode"] = args.demo_name
            root.attrs["action_alignment"] = "action[t] is measured joint position and gripper state from observation t+1"
            root.attrs["gripper_position_note"] = "measured Robotiq driver joint position in radians; 0=open"
            root.attrs["action_note"] = "six measured UR5e joint positions at t+1 in radians plus binary gripper state at t+1"
            root.attrs["camera_order"] = "front,side,wrist"
            root.attrs["image_size"] = 128
            root.attrs["handle_y_offset_m"] = handle_y
            root.attrs["handle_z_offset_m"] = handle_z
            root.attrs["control_rate_hz"] = args.target_rate
            root.attrs["physics_timestep_s"] = model.opt.timestep
            observations = root.create_group("observations")
            observations.create_dataset("qpos", data=state_qpos[:-1])
            observations.create_dataset(
                "qvel", data=np.concatenate((np.stack(sampled["joint_velocity_rad_s"][:-1]), np.zeros((transition_count, 1), dtype=np.float32)), axis=1)
            )
            observations.create_dataset("joint_position_rad", data=joint_positions[:-1])
            observations.create_dataset("joint_torque_nm", data=np.stack(sampled["joint_torque_nm"][:-1]).astype(np.float32))
            observations.create_dataset("gripper_position", data=gripper_positions[:-1])
            observations.create_dataset("gripper_state", data=gripper_states[:-1, 0].astype(np.uint8))
            observations.create_dataset("timestamp_s", data=timestamps[:-1].astype(np.float32))
            observations.create_dataset("phase", data=np.asarray(sampled["phase"][:-1], dtype="S40"))
            images = observations.create_group("images")
            for camera in CAMERA_VIEWS:
                image_array = np.stack(sampled["images"][camera]).astype(np.uint8)
                images.create_dataset(
                    camera, data=image_array[:-1], chunks=(1, 128, 128, 3),
                    compression="gzip", compression_opts=1, shuffle=True,
                )
            root.create_dataset("action", data=state_qpos[1:])
            root.create_dataset("action_duration_s", data=np.diff(timestamps).astype(np.float32))
            root.create_dataset("command_action", data=np.stack(command_actions).astype(np.float32))
            terminal = root.create_group("terminal_observation")
            terminal.create_dataset("qpos", data=state_qpos[-1])
            terminal.create_dataset("joint_position_rad", data=joint_positions[-1])
            terminal.create_dataset("gripper_position", data=gripper_positions[-1])
            terminal.create_dataset("gripper_state", data=np.uint8(gripper_states[-1, 0]))
            terminal.create_dataset("timestamp_s", data=np.float32(timestamps[-1]))
            terminal_images = terminal.create_group("images")
            for camera in CAMERA_VIEWS:
                terminal_images.create_dataset(camera, data=sampled["images"][camera][-1])
            root.attrs["event_definitions"] = "sim/DRAWER_EVENT_LOGGING.md"
            root.create_dataset("events_json", data=json.dumps(event_tracker.events), dtype=h5py.string_dtype("utf-8"))
        print(f"Saved {transition_count} aligned transitions to: {dataset_path}")
        print(f"Saved three-view rollout video to: {video_path if args.record else '(recording disabled)'}")
        manifest_path = args.dataset_dir / "metadata.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
            "dataset_name": "drawer_opening_v1",
            "action_alignment": "action[t] is measured joint position and gripper state from observation t+1",
            "episode_order": [],
        }
        manifest["episode_order"] = [
            row for row in manifest.get("episode_order", [])
            if int(row.get("episode_index", -1)) != args.episode_index
        ]
        manifest["episode_order"].append({
            "episode_index": args.episode_index,
            "source": args.demo_name,
            "file": dataset_path.name,
            "handle_y_offset_m": handle_y,
            "handle_z_offset_m": handle_z,
            "sample_count": transition_count,
            "duration_s": float(timestamps[-1] - timestamps[0]),
        })
        manifest["episode_order"].sort(key=lambda row: int(row["episode_index"]))
        manifest["episode_count"] = len(manifest["episode_order"])
        manifest["image_size"] = [128, 128]
        manifest["camera_order"] = list(CAMERA_VIEWS)
        manifest["event_logging"] = "sim/DRAWER_EVENT_LOGGING.md"
        for row in manifest["episode_order"]:
            if int(row["episode_index"]) == args.episode_index:
                row["events"] = event_tracker.summary()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    drawer_qpos = int(model.jnt_qposadr[drawer_joint_id])
    print(f"Final drawer travel: {data.qpos[drawer_qpos]:.3f} m / {args.pull_distance:.3f} m commanded; peak={max_drawer_q:.4f} m")
    print(f"Final arm joint error from home: {np.linalg.norm(data.qpos[:6] - home_qpos[:6]):.4f} rad")
    print(f"Drawer events: {json.dumps(event_tracker.summary(), sort_keys=True)}")
    print(f"Gripper/handle contact samples: {gripper_handle_contact_steps}; first={first_handle_contact}; peak force={peak_handle_contact_force:.2f} N")
    print(f"First drawer/cabinet-or-table contact after moving: {first_drawer_obstruction}")
    if args.record:
        print(f"Saved demo video: {video_path}")
    if not dataset_enabled:
        event_path = video_path.with_suffix(".events.json")
        event_path.parent.mkdir(parents=True, exist_ok=True)
        event_path.write_text(json.dumps({"events": event_tracker.events, "summary": event_tracker.summary()}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

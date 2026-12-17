"""Launch the scene's puck toward its far-end goal with a scripted UR5e push."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.rectangle_waypoint_trajectory import interpolate_segment, solve_pose_ik
from sim.run_mujoco import build_model

TABLE_SURFACE_Z = 0.735
PUCK_HALF_HEIGHT = 0.012
PUCK_GOAL_START_X = 0.755
PUCK_GOAL_HALF_WIDTH_Y = 0.15
PUCK_GOAL_CENTER_X = 0.78
PUCK_GOAL_CENTER_Y = 0.0
PINCH_TO_ATTACHMENT = 0.1558
CAMERAS = (("puck_top", "TOP"), ("observer_side", "SIDE"), ("gripper_robot_rgbd", "WRIST RGB"))


def make_cartesian_path(model, data, site_id, rotation, targets, spacing, seed):
    """Solve sampled Cartesian path targets; each target includes command rate."""
    solved = []
    current = data.site_xpos[site_id].copy()
    q = seed.copy()
    max_error = 0.0
    for label, goal, rate in targets:
        for point in interpolate_segment(current, goal, spacing):
            q, error, orientation_error = solve_pose_ik(
                model, data, site_id, point, rotation, q,
                max_iterations=240, position_tolerance=0.001,
            )
            max_error = max(max_error, error)
            if error > 0.004 or orientation_error > 0.02:
                raise RuntimeError(
                    f"IK failed in {label}: {error:.4f} m, {orientation_error:.4f} rad"
                )
            solved.append((label, q.copy(), rate))
        current = goal.copy()
    return solved, max_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-rate", type=float, default=30.0, help="Approach and lift update rate (Hz).")
    parser.add_argument("--push-rate", type=float, default=100.0, help="Press-and-push update rate (Hz).")
    parser.add_argument("--stroke-end-x", type=float, default=0.30, help="End X for the press-and-push stroke (m).")
    parser.add_argument("--puck-y-offset", type=float, default=0.0, help="Puck start Y offset in meters.")
    parser.add_argument("--center-aim-compensation", type=float, default=0.04, help="Offset the push endpoint away from goal center to compensate for lateral puck drift after release (m).")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "videos" / "puck_launch_center_3view.mp4")
    parser.add_argument("--no-record", action="store_true", help="Run without saving a video.")
    args = parser.parse_args()
    if min(args.target_rate, args.push_rate) <= 0:
        parser.error("target rates must be positive")

    model = build_model(puck=True, puck_y=args.puck_y_offset)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    puck_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")
    if site_id < 0 or puck_joint < 0:
        raise RuntimeError("Puck scene is missing its attachment site or puck free joint")
    puck_qpos = int(model.jnt_qposadr[puck_joint])
    puck_initial = data.qpos[puck_qpos:puck_qpos + 3].copy()

    # Keep the gripper pointing down. Close it, press the fingertips onto the
    # puck top, translate across the table, and lift vertically to release.
    tool_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    puck_xy = puck_initial[:2].copy()
    puck_top_z = TABLE_SURFACE_Z + 2 * PUCK_HALF_HEIGHT
    press_site_z = puck_top_z + PINCH_TO_ATTACHMENT - 0.003
    approach_site = np.array([puck_xy[0], puck_xy[1], press_site_z + 0.12])
    press_site = np.array([puck_xy[0], puck_xy[1], press_site_z])
    path_fraction = (args.stroke_end_x - puck_xy[0]) / (PUCK_GOAL_CENTER_X - puck_xy[0])
    stroke_end_y = puck_xy[1] + path_fraction * (PUCK_GOAL_CENTER_Y - puck_xy[1])
    # The puck keeps its lateral velocity after lift; bias the contact path a
    # little toward its start side so the outgoing trajectory crosses center.
    stroke_end_y += np.sign(puck_xy[1]) * args.center_aim_compensation
    stroke_end = np.array([args.stroke_end_x, stroke_end_y, press_site_z])
    lift_end = stroke_end + np.array([0.0, 0.0, 0.16])
    plan, max_error = make_cartesian_path(
        model, data, site_id, tool_rotation,
        [
            ("approach_above_puck", approach_site, args.target_rate),
            ("press_closed_gripper_onto_puck", press_site, args.target_rate),
            ("push_across_table", stroke_end, args.push_rate),
            ("lift_to_release_puck", lift_end, args.target_rate),
        ], spacing=0.01, seed=initial_qpos[:6].copy(),
    )
    data.qpos[:] = initial_qpos
    data.qvel[:] = initial_qvel
    mujoco.mj_forward(model, data)

    controller = UR5ePositionController(model)
    controller.apply(data, PositionCommand(initial_qpos[:6], GripperCommand.CLOSED))
    renderer = None
    writer = None
    recording = not args.no_record
    video_fps = 30
    if recording:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401

        args.output.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=480, width=640)
        writer = imageio.get_writer(args.output, fps=video_fps, codec="libx264", quality=8, macro_block_size=1)

    print(
        f"Puck start={puck_initial.round(4).tolist()}, goal x>={PUCK_GOAL_START_X:.3f} m, "
        f"pinch contact z={press_site_z - PINCH_TO_ATTACHMENT:.4f} m, "
        f"push [{puck_xy[0]:.3f},{puck_xy[1]:.3f}]->[{stroke_end[0]:.3f},{stroke_end[1]:.3f}] m "
        f"aiming at goal center [{PUCK_GOAL_CENTER_X:.3f},{PUCK_GOAL_CENTER_Y:.3f}], "
        f"max IK error={max_error:.4f} m"
    )
    sim_time = 0.0
    next_frame = 0.0
    last_label = None
    goal_entry = False
    max_puck_x = float(puck_initial[0])

    def step_and_record(steps: int) -> None:
        nonlocal sim_time, next_frame, goal_entry, max_puck_x
        for _ in range(steps):
            mujoco.mj_step(model, data)
            sim_time += model.opt.timestep
            puck_pos = data.qpos[puck_qpos:puck_qpos + 3]
            max_puck_x = max(max_puck_x, float(puck_pos[0]))
            goal_entry |= bool(
                puck_pos[0] >= PUCK_GOAL_START_X
                and abs(puck_pos[1]) <= PUCK_GOAL_HALF_WIDTH_Y
            )
            if writer is not None and renderer is not None and sim_time + 1e-9 >= next_frame:
                stitched = Image.new("RGB", (640 * len(CAMERAS), 512), (26, 28, 31))
                draw = ImageDraw.Draw(stitched)
                for view_index, (camera_name, camera_label) in enumerate(CAMERAS):
                    renderer.update_scene(data, camera=camera_name)
                    draw.text((view_index * 640 + 12, 8), camera_label, fill="white")
                    stitched.paste(Image.fromarray(renderer.render()), (view_index * 640, 32))
                writer.append_data(np.asarray(stitched))
                next_frame += 1.0 / video_fps

    try:
        # Close while still at home, then execute the four simple Cartesian phases.
        step_and_record(round(0.6 / model.opt.timestep))
        for label, q, rate in plan:
            controller.apply(data, PositionCommand(q, GripperCommand.CLOSED))
            steps = max(1, round(1.0 / (rate * model.opt.timestep)))
            step_and_record(steps)
            if label != last_label:
                pos = data.qpos[puck_qpos:puck_qpos + 3]
                print(f"{label}: t={data.time:.2f}s puck={pos.round(3).tolist()}")
                last_label = label

        # The arm is lifted now; record the puck coasting toward the goal.
        step_and_record(round(3.0 / model.opt.timestep))
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    final = data.qpos[puck_qpos:puck_qpos + 3].copy()
    print(f"Final puck={final.round(4).tolist()} max_x={max_puck_x:.4f} goal_entry={goal_entry}")
    if recording:
        print(f"Saved video: {args.output}")


if __name__ == "__main__":
    main()

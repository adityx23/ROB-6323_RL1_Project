"""Pick a known cube from the black work area and place it in a colored area.

This is a small, fully scripted baseline: Cartesian keypoints are solved with
the project's damped-least-squares IK and executed through its joint-position
controller. It intentionally assumes known world coordinates and does not use
camera perception or a learned policy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.rectangle_waypoint_trajectory import interpolate_segment, solve_pose_ik
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube


TABLE_TOP_Z = 0.735
CUBE_SIZE = 0.05
CUBE_HALF = CUBE_SIZE / 2
PICK_XY = np.array([0.0, 0.0])
PLACE_AREAS = {
    "red": np.array([-0.63, -0.48]),
    "blue": np.array([-0.63, 0.48]),
}
APPROACH_HEIGHT = 0.12
LIFT_HEIGHT = 0.14
PATH_SPACING = 0.015
ORIENTATION_LIMIT = 0.02


def build_keypoints(
    pick_xy: np.ndarray, place_xy: np.ndarray
) -> list[tuple[str, np.ndarray, GripperCommand, float]]:
    """Return named Cartesian tool keypoints and gripper dwell durations."""
    # The pinch site is 0.1558 m behind the attachment site in the home pose.
    # With the tool kept vertical, this makes the pinch point reach the cube
    # center while the palm and wrist remain above it.
    pinch_to_attachment_z = 1.223 - 1.0672
    pick_pinch = np.array([pick_xy[0], pick_xy[1], TABLE_TOP_Z + CUBE_HALF])
    place_pinch = np.array([place_xy[0], place_xy[1], TABLE_TOP_Z + CUBE_HALF])
    pick_tool = pick_pinch + np.array([0.0, 0.0, pinch_to_attachment_z])
    place_tool = place_pinch + np.array([0.0, 0.0, pinch_to_attachment_z])
    return [
        ("above_pick", pick_tool + [0.0, 0.0, APPROACH_HEIGHT], GripperCommand.OPEN, 0.25),
        ("grasp", pick_tool, GripperCommand.OPEN, 0.25),
        ("close_gripper", pick_tool, GripperCommand.CLOSED, 0.8),
        ("lift", pick_tool + [0.0, 0.0, LIFT_HEIGHT], GripperCommand.CLOSED, 0.35),
        ("above_place", place_tool + [0.0, 0.0, LIFT_HEIGHT], GripperCommand.CLOSED, 0.3),
        ("place", place_tool, GripperCommand.CLOSED, 0.25),
        ("release", place_tool, GripperCommand.OPEN, 0.8),
        ("retreat", place_tool + [0.0, 0.0, APPROACH_HEIGHT], GripperCommand.OPEN, 0.3),
    ]


def plan_keypoints(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    rotation: np.ndarray,
    home_q: np.ndarray,
    residual_limit: float,
    pick_xy: np.ndarray,
    place_xy: np.ndarray,
) -> tuple[list[tuple[str, np.ndarray, GripperCommand, float]], float, float]:
    """Expand Cartesian keypoints into seeded, fixed-orientation IK targets."""
    keypoints = build_keypoints(pick_xy, place_xy)
    solved: list[tuple[str, np.ndarray, GripperCommand, float]] = []
    seed = home_q.copy()
    max_position_error = 0.0
    max_rotation_error = 0.0
    current_position = data.site_xpos[site_id].copy()

    for label, goal, gripper, dwell in keypoints:
        for point in interpolate_segment(current_position, goal, PATH_SPACING):
            seed, position_error, rotation_error = solve_pose_ik(
                model, data, site_id, point, rotation, seed,
                max_iterations=200, position_tolerance=5e-4,
            )
            max_position_error = max(max_position_error, position_error)
            max_rotation_error = max(max_rotation_error, rotation_error)
            if position_error > residual_limit or rotation_error > ORIENTATION_LIMIT:
                raise RuntimeError(
                    f"IK failed during {label}: position residual {position_error:.4f} m, "
                    f"orientation residual {rotation_error:.4f} rad at {point.round(4).tolist()}"
                )
            solved.append((label, seed.copy(), gripper, 0.0))
        # Attach the gripper dwell to the final target for this keypoint.
        solved[-1] = (label, solved[-1][1], gripper, dwell)
        current_position = goal

    # Return home after the post-release retreat using a simple joint-space
    # blend. The retreat first clears the tabletop, then the arm follows home.
    start_q = seed.copy()
    count = max(1, int(np.ceil(np.max(np.abs(home_q - start_q)) / 0.035)))
    for q in np.linspace(start_q, home_q, count + 1)[1:]:
        solved.append(("return_home", q.copy(), GripperCommand.OPEN, 0.0))
    return solved, max_position_error, max_rotation_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without opening the MuJoCo viewer.")
    parser.add_argument("--target-rate", type=float, default=12.5, help="Joint target update rate in Hz; lower values make the motion slower.")
    parser.add_argument("--residual-limit", type=float, default=0.004, help="Maximum accepted IK position error in meters.")
    parser.add_argument("--record", action="store_true", help="Record the rollout from a fixed observer camera.")
    parser.add_argument(
        "--camera",
        choices=("observer_overview", "observer_side", "gripper_robot_rgbd"),
        default="observer_overview",
        help="Fixed front/side observer or wrist-mounted gripper camera.",
    )
    parser.add_argument("--pick-y", type=float, default=0.0, help="Cube start Y offset in meters from the black area center; keep it between -0.29 and +0.29 m.")
    parser.add_argument("--cube-color", default="red", help="Cube color name or RGB/RGBA values supported by scene_objects.")
    parser.add_argument("--place-area", choices=tuple(PLACE_AREAS), default="red", help="Colored destination outline center.")
    args = parser.parse_args()
    if args.target_rate <= 0 or args.residual_limit <= 0:
        parser.error("target rate and residual limit must be positive")

    cube = ColoredCube(0.0, args.pick_y, args.cube_color, name="pick_cube")
    pick_xy = np.array([0.0, args.pick_y])
    place_xy = PLACE_AREAS[args.place_area]
    model = build_model((cube,))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    home_qpos, home_qvel = data.qpos.copy(), data.qvel.copy()
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0:
        raise RuntimeError("Could not find attachment_site")
    tool_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pick_cube_free")
    if key_id < 0:
        raise RuntimeError("Could not find the pick cube free joint")
    cube_qpos = int(model.jnt_qposadr[key_id])
    cube_initial = data.qpos[cube_qpos:cube_qpos + 3].copy()

    plan, max_position_error, max_rotation_error = plan_keypoints(
        model, data, site_id, tool_rotation, home_qpos[:6], args.residual_limit, pick_xy, place_xy
    )
    # IK planning uses forward kinematics and changes the data; restore the
    # actual home state before execution so the first frame starts at home.
    data.qpos[:] = home_qpos
    data.qvel[:] = home_qvel
    mujoco.mj_forward(model, data)

    controller = UR5ePositionController(model)
    controller.apply(data, PositionCommand(home_qpos[:6], GripperCommand.OPEN))
    steps_per_target = max(1, round(1 / (args.target_rate * model.opt.timestep)))
    y_label = f"{'plus' if args.pick_y >= 0 else 'minus'}_{abs(args.pick_y):.2f}m".replace(".", "p")
    color_label = args.cube_color if isinstance(args.cube_color, str) else "custom"
    output_path = Path(__file__).resolve().parents[1] / "outputs" / "videos" / f"{color_label}_cube_pick_place_to_{args.place_area}_y_{y_label}_{args.camera}.mp4"
    renderer = None
    writer = None
    # The simulation intentionally runs more slowly than real time; recording
    # fewer frames per second preserves the slower motion in the saved clip.
    video_fps = 20
    if args.record:
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401 - imageio FFmpeg backend
        except ImportError as exc:
            raise RuntimeError("Recording requires imageio and imageio-ffmpeg in the project venv") from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=480, width=640)
        writer = imageio.get_writer(
            output_path, fps=video_fps, codec="libx264", quality=8,
            macro_block_size=1,
        )
    print(
        f"Planned {len(plan)} joint targets from home -> pick -> red placement -> home; "
        f"pick={pick_xy.round(3).tolist()}, place={place_xy.round(3).tolist()} ({args.place_area}), "
        f"max IK residual={max_position_error:.5f} m / {max_rotation_error:.5f} rad."
    )

    def execute(viewer=None) -> None:
        last_label = None
        simulation_time = 0.0
        next_video_frame = 0.0
        for label, q, gripper, dwell in plan:
            if viewer is not None and not viewer.is_running():
                break
            controller.apply(data, PositionCommand(q, gripper))
            steps = max(steps_per_target, round(dwell / model.opt.timestep))
            for _ in range(steps):
                mujoco.mj_step(model, data)
                simulation_time += model.opt.timestep
                if renderer is not None and writer is not None:
                    if simulation_time + 1e-9 >= next_video_frame:
                        renderer.update_scene(data, camera=args.camera)
                        writer.append_data(renderer.render())
                        next_video_frame += 1 / video_fps
            if label != last_label:
                print(f"{label}: t={data.time:.2f}s, cube={data.qpos[cube_qpos:cube_qpos + 3].round(3).tolist()}")
                last_label = label
            if viewer is not None:
                viewer.sync()

    try:
        if args.headless:
            execute()
        else:
            from mujoco import viewer
            with viewer.launch_passive(model, data) as handle:
                execute(handle)
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    final_cube = data.qpos[cube_qpos:cube_qpos + 3].copy()
    target_cube = np.array([place_xy[0], place_xy[1], TABLE_TOP_Z + CUBE_HALF])
    position_error = float(np.linalg.norm(final_cube - target_cube))
    print(f"Initial cube center: {cube_initial.round(4).tolist()}")
    print(f"Final cube center:   {final_cube.round(4).tolist()}")
    print(f"Target cube center:  {target_cube.round(4).tolist()}")
    print(f"Final placement error: {position_error:.3f} m; arm returned toward home at t={data.time:.2f}s.")
    if args.record:
        print(f"Saved {args.camera} video to {output_path}")


if __name__ == "__main__":
    main()

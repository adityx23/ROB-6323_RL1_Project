"""Move the UR5e through blue, black, and red rectangle centers."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from sim.position_controller import (
    GripperCommand,
    PositionCommand,
    UR5ePositionController,
)
from sim.run_mujoco import build_model


TABLE_TOP_Z = 0.735
TOOL_HEIGHT_M = 0.25
TABLE_CENTER_XY = np.array([-0.05, 0.0])

# Rectangle centers in the table body's local xy coordinates. Keep these in
# sync with the visual markers in sim/run_mujoco.py.
RECTANGLE_CENTERS = {
    "blue": np.array([-0.58, 0.48]),
    "black": np.array([0.05, 0.0]),
    "red": np.array([-0.58, -0.48]),
}
ORIENTATION_WEIGHT_M = 0.15


def interpolate_segment(start: np.ndarray, end: np.ndarray, spacing: float) -> np.ndarray:
    """Sample a straight Cartesian segment with approximately fixed spacing."""
    count = max(1, int(np.ceil(np.linalg.norm(end - start) / spacing)))
    return np.linspace(start, end, count + 1, endpoint=True)[1:]


def solve_pose_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    seed: np.ndarray,
    max_iterations: int = 160,
    position_tolerance: float = 2e-4,
    orientation_tolerance: float = 2e-3,
    damping: float = 2e-3,
) -> tuple[np.ndarray, float, float]:
    """Damped-least-squares IK for site position and fixed orientation."""
    q = seed.copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    dof_ids = np.array([model.jnt_dofadr[jid] for jid in range(6)], dtype=int)
    target_quat = np.empty(4)
    mujoco.mju_mat2Quat(target_quat, target_rotation.reshape(9))

    for _ in range(max_iterations):
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        position_error = target_position - data.site_xpos[site_id]
        current_quat = np.empty(4)
        mujoco.mju_mat2Quat(current_quat, data.site_xmat[site_id].reshape(9))
        orientation_error_local = np.zeros(3)
        # target = current * delta, so rotate the relative error into world
        # coordinates to match MuJoCo's world-frame rotational Jacobian.
        mujoco.mju_subQuat(orientation_error_local, target_quat, current_quat)
        current_rotation = data.site_xmat[site_id].reshape(3, 3)
        orientation_error = current_rotation @ orientation_error_local

        position_residual = float(np.linalg.norm(position_error))
        orientation_residual = float(np.linalg.norm(orientation_error))
        if position_residual < position_tolerance and orientation_residual < orientation_tolerance:
            return q.copy(), position_residual, orientation_residual

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jacobian = np.vstack((jacp[:, dof_ids], ORIENTATION_WEIGHT_M * jacr[:, dof_ids]))
        error = np.concatenate((position_error, ORIENTATION_WEIGHT_M * orientation_error))
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * np.eye(6), error
        )
        q = np.clip(q + np.clip(delta, -0.12, 0.12),
                    model.jnt_range[:6, 0], model.jnt_range[:6, 1])

    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    position_residual = float(np.linalg.norm(target_position - data.site_xpos[site_id]))
    current_quat = np.empty(4)
    mujoco.mju_mat2Quat(current_quat, data.site_xmat[site_id].reshape(9))
    orientation_error_local = np.zeros(3)
    mujoco.mju_subQuat(orientation_error_local, target_quat, current_quat)
    orientation_residual = float(
        np.linalg.norm(data.site_xmat[site_id].reshape(3, 3) @ orientation_error_local)
    )
    return q.copy(), position_residual, orientation_residual


def solve_waypoint_path(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target_rotation: np.ndarray,
    spacing: float,
    residual_limit: float,
) -> tuple[list[np.ndarray], list[str], float, float]:
    """Build Cartesian paths and solve each sample with seeded pose IK."""
    mujoco.mj_forward(model, data)
    start = data.site_xpos[site_id].copy()
    fixed_height = TABLE_TOP_Z + TOOL_HEIGHT_M
    hover_start = np.array([start[0], start[1], fixed_height])

    named_goals = [
        ("blue", TABLE_CENTER_XY + RECTANGLE_CENTERS["blue"]),
        ("black", TABLE_CENTER_XY + RECTANGLE_CENTERS["black"]),
        ("red", TABLE_CENTER_XY + RECTANGLE_CENTERS["red"]),
    ]
    cartesian_path: list[np.ndarray] = []
    labels: list[str] = []

    # The existing home pose is higher than the requested 15 cm. First lower
    # vertically over the initial xy position, then keep the requested height
    # for all three horizontal waypoint segments.
    for point in interpolate_segment(start, hover_start, spacing):
        cartesian_path.append(point)
        labels.append("lower to hover")

    current = hover_start
    for name, center_xy in named_goals:
        goal = np.array([center_xy[0], center_xy[1], fixed_height])
        for point in interpolate_segment(current, goal, spacing):
            cartesian_path.append(point)
            labels.append(name)
        current = goal

    q = data.qpos[:6].copy()
    joint_targets: list[np.ndarray] = []
    max_residual = 0.0
    max_orientation_residual = 0.0
    for point, label in zip(cartesian_path, labels):
        q, residual, orientation_residual = solve_pose_ik(
            model, data, site_id, point, target_rotation, q
        )
        max_residual = max(max_residual, residual)
        max_orientation_residual = max(max_orientation_residual, orientation_residual)
        if residual > residual_limit or orientation_residual > 0.02:
            raise RuntimeError(
                f"IK failed while moving to {label}: position residual {residual:.4f} m, "
                f"orientation residual {orientation_residual:.4f} rad "
                f"at target {np.round(point, 4).tolist()}"
            )
        joint_targets.append(q.copy())

    return joint_targets, labels, max_residual, max_orientation_residual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run one pass without opening the viewer.")
    parser.add_argument("--spacing", type=float, default=0.005, help="Cartesian IK sample spacing in meters.")
    parser.add_argument("--target-rate", type=float, default=25.0, help="Position-command update rate in Hz.")
    parser.add_argument("--residual-limit", type=float, default=0.003, help="Maximum accepted IK position error in meters.")
    parser.add_argument("--record", action="store_true", help="Record the pass from a fixed observer camera.")
    parser.add_argument("--camera", choices=("observer_overview", "observer_side"), default="observer_overview", help="Fixed camera used for recording.")
    args = parser.parse_args()
    if args.spacing <= 0 or args.target_rate <= 0 or args.residual_limit <= 0:
        parser.error("spacing, target rate, and residual limit must be positive")

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0:
        raise RuntimeError("Could not find the UR5e attachment site")

    initial_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    joint_targets, labels, max_residual, max_orientation_residual = solve_waypoint_path(
        model, data, site_id, initial_rotation, args.spacing, args.residual_limit
    )
    # IK precomputation mutates qpos for forward-kinematics evaluation. Restore
    # the true home state before launching the viewer or capturing frame zero.
    data.qpos[:] = initial_qpos
    data.qvel[:] = initial_qvel
    mujoco.mj_forward(model, data)
    controller.apply(
        data,
        PositionCommand(initial_qpos[:6], GripperCommand.OPEN),
    )
    print(
        f"Solved {len(joint_targets)} IK targets through blue -> black -> red; "
        f"tool height={TOOL_HEIGHT_M:.2f} m above table, "
        f"max position residual={max_residual:.5f} m, "
        f"max orientation residual={max_orientation_residual:.5f} rad."
    )

    steps_per_target = max(1, round(1 / (args.target_rate * model.opt.timestep)))
    output_path = Path(__file__).resolve().parents[1] / "outputs" / "videos" / "rectangle_waypoint_trajectory.mp4"
    renderer = None
    writer = None
    video_fps = 30
    if args.record:
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401 - provides the FFmpeg backend
        except ImportError as exc:
            raise RuntimeError("Recording requires imageio and imageio-ffmpeg in the project venv") from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=480, width=640)
        writer = imageio.get_writer(
            output_path, fps=video_fps, codec="libx264", quality=8,
            macro_block_size=1,
        )

    def execute(viewer=None) -> None:
        previous_label = None
        simulation_time = 0.0
        next_video_frame = 0.0
        for target, label in zip(joint_targets, labels):
            if viewer is not None and not viewer.is_running():
                break
            controller.apply(data, PositionCommand(target, GripperCommand.OPEN))
            for _ in range(steps_per_target):
                mujoco.mj_step(model, data)
                simulation_time += model.opt.timestep
                if renderer is not None and writer is not None:
                    if simulation_time + 1e-9 >= next_video_frame:
                        renderer.update_scene(data, camera=args.camera)
                        writer.append_data(renderer.render())
                        next_video_frame += 1 / video_fps
            if viewer is not None:
                viewer.sync()
            if label != previous_label:
                print(f"Moving through {label} segment")
                previous_label = label

    if args.headless:
        try:
            execute()
        finally:
            if writer is not None:
                writer.close()
            if renderer is not None:
                renderer.close()
        print(f"Completed waypoint pass at t={data.time:.2f}s; gripper remained open.")
        if args.record:
            print(f"Saved {args.camera} video to {output_path}")
    else:
        from mujoco import viewer

        try:
            with viewer.launch_passive(model, data) as handle:
                execute(handle)
        finally:
            if writer is not None:
                writer.close()
            if renderer is not None:
                renderer.close()
        print("Waypoint pass complete; gripper remained open.")
        if args.record:
            print(f"Saved {args.camera} video to {output_path}")


if __name__ == "__main__":
    main()

"""Continuously trace a 10 cm circle above the tabletop using UR5e IK."""

from __future__ import annotations

import argparse
import time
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
DEFAULT_RADIUS_M = 0.10
DEFAULT_CENTER = np.array([-0.68, 0.49, TABLE_TOP_Z + 0.18])


def make_circle_targets(
    center: np.ndarray = DEFAULT_CENTER,
    radius: float = DEFAULT_RADIUS_M,
    samples: int = 200,
) -> np.ndarray:
    """Sample points in a horizontal plane parallel to the table."""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,):
        raise ValueError("center must be an xyz vector")
    if radius <= 0 or samples < 3:
        raise ValueError("radius must be positive and samples must be at least 3")
    angles = np.linspace(0.0, 2 * np.pi, samples, endpoint=False)
    return center + np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.zeros(samples))
    )


def solve_position_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target_position: np.ndarray,
    seed: np.ndarray,
    max_iterations: int = 100,
    tolerance: float = 2e-4,
    damping: float = 2e-3,
) -> tuple[np.ndarray, float]:
    """Damped-least-squares IK for tool position.

    This is iterative Jacobian IK. Each target starts from the preceding
    point's configuration to favor a smooth and consistent elbow branch.
    """
    qpos = seed.copy()
    jacp = np.zeros((3, model.nv))
    arm_dof_ids = np.array(
        [model.jnt_dofadr[joint_id] for joint_id in range(6)], dtype=int
    )

    for _ in range(max_iterations):
        data.qpos[:6] = qpos
        mujoco.mj_forward(model, data)
        position_error = target_position - data.site_xpos[site_id]
        if np.linalg.norm(position_error) < tolerance:
            return qpos.copy(), float(np.linalg.norm(position_error))

        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        jacobian = jacp[:, arm_dof_ids]
        error = position_error
        # J.T (J J.T + lambda^2 I)^-1 error: stable near singularities.
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * np.eye(3), error
        )
        delta = np.clip(delta, -0.12, 0.12)
        qpos = np.clip(qpos + delta, model.jnt_range[:6, 0], model.jnt_range[:6, 1])

    data.qpos[:6] = qpos
    mujoco.mj_forward(model, data)
    position_error = float(np.linalg.norm(target_position - data.site_xpos[site_id]))
    return qpos.copy(), position_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS_M, help="Circle radius in meters (default 0.10).")
    parser.add_argument("--height", type=float, default=0.18, help="Tool-site height above the table, in meters.")
    parser.add_argument("--center-x", type=float, default=-0.68, help="Circle center x in world coordinates.")
    parser.add_argument("--center-y", type=float, default=0.49, help="Circle center y in world coordinates.")
    parser.add_argument("--period", type=float, default=12.0, help="Seconds per circle revolution.")
    parser.add_argument("--samples", type=int, default=200, help="IK targets per revolution.")
    parser.add_argument("--headless", action="store_true", help="Run one headless revolution instead of opening the viewer.")
    parser.add_argument("--record", action="store_true", help="Record one revolution from a fixed observer camera to MP4.")
    parser.add_argument("--camera", choices=("observer_overview", "observer_side"), default="observer_overview", help="Fixed observer camera used when recording.")
    args = parser.parse_args()
    if args.period <= 0:
        parser.error("--period must be positive")

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    # Use the robot-defined gripper mount frame. The inherited arm home
    # keyframe defines this frame consistently; the attached hand has its own
    # internal frame conventions and is not needed for centerline tracing.
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0:
        raise RuntimeError("Could not find the UR5e attachment site")

    center = np.array([args.center_x, args.center_y, TABLE_TOP_Z + args.height])
    targets = make_circle_targets(center, args.radius, args.samples)
    seed = data.qpos[:6].copy()
    solutions: list[np.ndarray] = []
    max_position_error = 0.0

    for point in targets:
        solution, position_error = solve_position_ik(
            model, data, site_id, point, seed
        )
        if position_error > 0.003:
            raise RuntimeError(
                "Circle target is unreachable within tolerance: "
                f"position error={position_error:.4f} m, target={point}"
            )
        solutions.append(solution)
        seed = solution
        max_position_error = max(max_position_error, position_error)

    print(
        f"IK solved {len(solutions)} points: radius={args.radius:.3f} m, "
        f"center={center.tolist()}, max position residual={max_position_error:.5f} m"
    )

    output_path = Path(__file__).resolve().parents[1] / "outputs" / "videos" / "circular_ee_trajectory.mp4"
    writer = None
    renderer = None
    if args.record:
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401 - makes the ffmpeg backend available
        except ImportError as exc:
            raise RuntimeError(
                "Video recording requires imageio and imageio-ffmpeg in the project venv"
            ) from exc
        output_path.parent.mkdir(parents=True, exist_ok=True)
        video_fps = 30
        renderer = mujoco.Renderer(model, height=480, width=640)
        writer = imageio.get_writer(
            output_path, fps=video_fps, codec="libx264", quality=8,
            macro_block_size=1,
        )

    def run(viewer=None) -> None:
        index = 0
        step_period = model.opt.timestep
        steps_per_target = max(1, round(args.period / (args.samples * step_period)))
        step_in_target = 0
        next_step = time.perf_counter()
        next_video_frame = 0.0
        simulation_time = 0.0
        while True:
            if viewer is not None and not viewer.is_running():
                break
            command = PositionCommand(solutions[index], GripperCommand.OPEN)
            controller.apply(data, command)
            mujoco.mj_step(model, data)
            simulation_time += step_period
            if renderer is not None and writer is not None:
                frame_interval = 1.0 / video_fps
                if simulation_time + 1e-9 >= next_video_frame:
                    renderer.update_scene(data, camera=args.camera)
                    writer.append_data(renderer.render())
                    next_video_frame += frame_interval
            step_in_target += 1
            if step_in_target >= steps_per_target:
                index = (index + 1) % len(solutions)
                step_in_target = 0
            if viewer is not None:
                viewer.sync()
                next_step += step_period
                delay = next_step - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            elif index == 0 and step_in_target == 0:
                break

    if args.headless:
        # Run the same point sequence for one revolution without rendering.
        run()
        print(
            f"Completed one headless revolution at t={data.time:.3f}s "
            f"(requested period {args.period:.3f}s) with gripper open."
        )
        if writer is not None:
            writer.close()
            renderer.close()
            print(f"Saved {args.camera} video to {output_path}")
    else:
        from mujoco import viewer

        try:
            with viewer.launch_passive(model, data) as handle:
                run(handle)
        finally:
            if writer is not None:
                writer.close()
            if renderer is not None:
                renderer.close()
        if args.record:
            print(f"Saved {args.camera} video to {output_path}")


if __name__ == "__main__":
    main()

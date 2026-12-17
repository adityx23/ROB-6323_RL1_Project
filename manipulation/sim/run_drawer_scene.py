"""Render or view the standalone UR5e drawer-opening MuJoCo environment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.drawer_randomization import sample_handle_offsets, validate_handle_offsets
from sim.run_mujoco import build_model


CAMERAS = (
    ("drawer_top", "TOP"),
    ("observer_side", "SIDE"),
    ("gripper_robot_rgbd", "WRIST RGB"),
)
RENDER_WIDTH = 640
RENDER_HEIGHT = 480
HEADER_HEIGHT = 32


def render_state(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    state_name: str,
    output_dir: Path,
) -> list[Image.Image]:
    frames = []
    for camera_name, label in CAMERAS:
        renderer.update_scene(data, camera=camera_name)
        frame = Image.fromarray(renderer.render())
        frame.save(output_dir / f"{state_name}_{camera_name}.png")
        frames.append((frame, label))
    canvas = Image.new(
        "RGB",
        (RENDER_WIDTH * len(frames), RENDER_HEIGHT + HEADER_HEIGHT),
        (26, 28, 31),
    )
    draw = ImageDraw.Draw(canvas)
    for index, (frame, label) in enumerate(frames):
        left = index * RENDER_WIDTH
        draw.text((left + 12, 8), f"{state_name.upper()}  |  {label}", fill="white")
        canvas.paste(frame, (left, HEADER_HEIGHT))
    canvas.save(output_dir / f"{state_name}_views.png")
    return [frame for frame, _ in frames]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="Open the live MuJoCo viewer.")
    parser.add_argument("--open-preview", action="store_true", help="Open the drawer before launching the viewer.")
    parser.add_argument("--handle-y-offset", type=float, default=0.0, help="Handle offset from front center in Y, meters.")
    parser.add_argument("--handle-z-offset", type=float, default=0.0, help="Handle offset from centered height in Z, meters.")
    parser.add_argument("--randomize-handle", action="store_true", help="Sample a new safe handle Y/Z offset.")
    parser.add_argument("--max-handle-y-offset", type=float, default=0.12, help="Random Y range is ± this many meters (max 0.13).")
    parser.add_argument("--max-handle-z-offset", type=float, default=0.04, help="Random Z range is ± this many meters (max 0.044).")
    parser.add_argument("--seed", type=int, default=None, help="Seed for repeatable handle randomization.")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "drawer_environment",
        help="Directory for fixed-camera preview images.",
    )
    args = parser.parse_args()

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
    controller.apply(
        data,
        PositionCommand(data.qpos[:6].copy(), gripper=GripperCommand.OPEN),
    )
    mujoco.mj_forward(model, data)

    drawer_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide"
    )
    if drawer_joint_id < 0:
        raise RuntimeError("Drawer slide joint was not compiled into the scene")
    qpos_address = int(model.jnt_qposadr[drawer_joint_id])
    args.output.mkdir(parents=True, exist_ok=True)
    placement = {
        "handle_y_offset_m": handle_y,
        "handle_z_offset_m": handle_z,
        "seed": args.seed if args.randomize_handle else None,
    }
    (args.output / "handle_placement.json").write_text(json.dumps(placement, indent=2) + "\n", encoding="utf-8")
    renderer = mujoco.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
    render_state(renderer, data, "closed", args.output)

    data.qpos[qpos_address] = 0.17
    mujoco.mj_forward(model, data)
    render_state(renderer, data, "open", args.output)
    renderer.close()
    print(f"Saved closed and open top/side/wrist previews to: {args.output}")
    print(f"Scene: {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators")
    print(f"Handle offset from front center: Y={handle_y:+.3f} m, Z={handle_z:+.3f} m")
    print("Drawer: 1 prismatic joint, 0–0.18 m travel toward the robot")

    if args.viewer:
        if args.open_preview:
            data.qpos[qpos_address] = 0.17
            mujoco.mj_forward(model, data)
        from mujoco import viewer

        viewer.launch(model, data)


if __name__ == "__main__":
    main()

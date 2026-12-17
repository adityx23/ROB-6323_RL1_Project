"""Render or open a simple UR5e puck-pushing MuJoCo scene."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model

CAMERAS = (
    ("puck_top", "TOP (RAISED)"),
    ("observer_side", "SIDE"),
    ("gripper_robot_rgbd", "WRIST RGB"),
)
WIDTH, HEIGHT, HEADER = 640, 480, 32


def render_preview(renderer: mujoco.Renderer, data: mujoco.MjData, output: Path) -> None:
    frames = []
    for camera, label in CAMERAS:
        renderer.update_scene(data, camera=camera)
        frames.append((Image.fromarray(renderer.render()), label))
    canvas = Image.new("RGB", (WIDTH * len(frames), HEIGHT + HEADER), (26, 28, 31))
    draw = ImageDraw.Draw(canvas)
    for i, (frame, label) in enumerate(frames):
        x = i * WIDTH
        draw.text((x + 12, 8), f"PUCK SCENE | {label}", fill="white")
        canvas.paste(frame, (x, HEADER))
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="Open the live MuJoCo viewer.")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "puck_environment" / "puck_scene_views.png",
        help="Stitched top, side, and wrist preview image.",
    )
    args = parser.parse_args()

    model = build_model(puck=True)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    controller.apply(data, PositionCommand(data.qpos[:6].copy(), gripper=GripperCommand.OPEN))
    mujoco.mj_forward(model, data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    render_preview(renderer, data, args.output)
    renderer.close()
    print(f"Saved three-camera puck scene preview to: {args.output}")
    print(f"Scene: {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators")
    print("Puck: black 9 cm diameter cylinder, shifted 10 cm toward robot")
    print("Goal: bright green 5 x 30 cm rectangle, resting on tabletop at far edge")
    print("Camera poses: drawer side and wrist unchanged; top raised to z=2.25 m")

    if args.viewer:
        from mujoco import viewer

        viewer.launch(model, data)


if __name__ == "__main__":
    main()

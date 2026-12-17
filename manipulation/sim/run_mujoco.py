"""Run the standalone RoboCup ARM-style MuJoCo sandbox."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.scene_objects import ColoredCube, add_colored_cube


ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = ROOT / "assets" / "mujoco_menagerie"
WOOD_TEXTURE = ROOT / "assets" / "table_oak.png"


def build_model(
    cubes: tuple[ColoredCube, ...] = (), *, drawer: bool = False,
    puck: bool = False,
    puck_y: float = 0.0,
    drawer_handle_offset_y: float = 0.0,
    drawer_handle_offset_z: float = 0.0,
) -> mujoco.MjModel:
    """Assemble a Menagerie UR5e and Robotiq gripper in a simple tabletop scene."""
    arm_path = MENAGERIE / "universal_robots_ur5e" / "ur5e.xml"
    gripper_path = MENAGERIE / "robotiq_2f85" / "2f85.xml"
    arm = mujoco.MjSpec.from_file(str(arm_path))
    table_top_z = 0.735
    arm.body("base").pos = [-0.55, 0.0, table_top_z]
    arm.body("base").quat = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]

    world = arm.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                   rgba=[0.24, 0.26, 0.29, 1], friction=[1, 0.01, 0.001])
    world.add_light(name="key_light", pos=[0.2, -0.4, 1.8], dir=[-0.1, 0.2, -1],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, ambient=[0.10, 0.10, 0.10],
                    diffuse=[0.38, 0.36, 0.32], specular=[0.04, 0.04, 0.04])
    world.add_light(name="fill_light", pos=[0.7, 0.5, 1.8], dir=[-0.2, -0.1, -1],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, ambient=[0.04, 0.04, 0.04],
                    diffuse=[0.16, 0.18, 0.22], specular=[0.02, 0.02, 0.02])
    def add_look_at_camera(name: str, position: np.ndarray,
                           target: np.ndarray, fovy: float) -> None:
        camera_z = position - target
        camera_z /= np.linalg.norm(camera_z)
        camera_x = np.cross([0.0, 0.0, 1.0], camera_z)
        camera_x /= np.linalg.norm(camera_x)
        camera_y = np.cross(camera_z, camera_x)
        world.add_camera(
            name=name, pos=position,
            xyaxes=np.concatenate((camera_x, camera_y)).tolist(), fovy=fovy,
        )

    # Front observer looks straight along the table's x-axis toward the arm.
    # Bring both cameras closer along their sight lines for distance-based zoom
    # while preserving their viewing directions and the original 62-degree FOV.
    add_look_at_camera(
        "observer_overview", np.array([0.91, 0.0, 1.39]),
        np.array([-0.25, 0.0, 0.75]), 62,
    )
    add_look_at_camera(
        "observer_side", np.array([-0.25, -1.07, 1.33]),
        np.array([-0.25, 0.0, 0.75]), 62,
    )
    if drawer:
        # Drawer-only vertical overview camera. Identity xyaxes point its lens
        # down world -Z while keeping world +Y at the top of the image.
        world.add_camera(
            name="drawer_top", pos=[0.16, 0.0, 1.78],
            xyaxes=[1, 0, 0, 0, 1, 0], fovy=52,
        )
    if puck:
        # Match the drawer's vertical overview, raised to cover the robot,
        # puck start, and goal in one frame.
        world.add_camera(
            name="puck_top", pos=[0.16, 0.0, 2.25],
            xyaxes=[1, 0, 0, 0, 1, 0], fovy=52,
        )

    arm.add_texture(name="table_oak", type=mujoco.mjtTexture.mjTEXTURE_2D,
                    file=str(WOOD_TEXTURE))
    arm.add_material(name="table_oak_finish", textures=["table_oak"],
                     texuniform=1, texrepeat=[2.5, 2.0], specular=0.05, shininess=0.08,
                     rgba=[0.88, 0.78, 0.64, 1])

    table = world.add_body(name="table", pos=[-0.05, 0, 0.70])
    table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.90, 0.75, 0.035],
                   material="table_oak_finish",
                   friction=[0.04, 0.005, 0.0001] if drawer else
                   ([0.002, 0.002, 0.0001] if puck else [1.0, 0.005, 0.0001]))
    # Three thin, colored box outlines reproduce the user's top-down layout
    # sketch while remaining non-colliding visual markers on the tabletop.
    marker_z = 0.0359  # Just above the table top's surface.
    marker_thickness = 0.010

    def add_box_outline(name: str, center_x: float, center_y: float,
                        width: float, depth: float, color: list[float],
                        angle: float = 0.0) -> None:
        half_w, half_d = width / 2, depth / 2
        cosine, sine = np.cos(angle), np.sin(angle)

        def rotate(x: float, y: float) -> tuple[float, float]:
            return center_x + cosine * x - sine * y, center_y + sine * x + cosine * y

        bars = (
            ("top", 0.0, -half_d, half_w, marker_thickness / 2),
            ("bottom", 0.0, half_d, half_w, marker_thickness / 2),
            ("left", -half_w, 0.0, marker_thickness / 2, half_d),
            ("right", half_w, 0.0, marker_thickness / 2, half_d),
        )
        for edge, local_x, local_y, half_x, half_y in bars:
            x, y = rotate(local_x, local_y)
            table.add_geom(
                name=f"{name}_{edge}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[x, y, marker_z], size=[half_x, half_y, marker_thickness / 2],
                quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)],
                rgba=color, contype=0, conaffinity=0,
            )

    if not drawer and not puck:
        # Coordinates are local to the table body; preserve the sketch's order:
        # red upper-left, blue lower-left, and a large black rectangle on the right.
        add_box_outline("red_box", -0.58, -0.48, 0.22, 0.27, [0.88, 0.08, 0.10, 1])
        add_box_outline("blue_box", -0.58, 0.48, 0.26, 0.27, [0.12, 0.20, 0.90, 1])
        add_box_outline("black_box", 0.05, 0.0, 0.43, 0.68, [0.025, 0.025, 0.025, 1])
    grain_colors = ([0.52, 0.34, 0.20, 1], [0.60, 0.40, 0.23, 1],
                    [0.73, 0.52, 0.32, 1], [0.57, 0.36, 0.20, 1])
    for index, y in enumerate(np.linspace(-0.67, 0.67, 29)):
        # Fine inlaid grain marks keep the wood character visible at viewer distance.
        length = 0.62 + 0.14 * ((index * 7) % 5) / 4
        offset = 0.10 * (((index * 13) % 7) / 6 - 0.5)
        table.add_geom(name=f"oak_grain_{index:02d}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[offset, float(y), 0.03555],
                       size=[length, 0.0018 + 0.0003 * (index % 3), 0.00035],
                       rgba=grain_colors[index % len(grain_colors)],
                       contype=0, conaffinity=0)
    for name, x, y in (("leg_1", -0.80, -0.65), ("leg_2", -0.80, 0.65),
                       ("leg_3", 0.80, -0.65), ("leg_4", 0.80, 0.65)):
        table.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, -0.23],
                       size=[0.035, 0.035, 0.23], rgba=[0.32, 0.34, 0.37, 1])

    for cube in cubes:
        add_colored_cube(world, cube)

    if puck:
        # Simple planar puck-pushing task in front of the robot.
        # Table surface is world z=0.735; put the cylinder center one half-height up.
        # Shift it 10 cm along -X, toward the robot base at world X=-0.55.
        puck_body = world.add_body(name="puck", pos=[-0.02, puck_y, 0.70 + 0.035 + 0.012])
        puck_body.add_joint(name="puck_free", type=mujoco.mjtJoint.mjJNT_FREE)
        puck_body.add_geom(
            name="puck_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.045, 0.012], rgba=[0.025, 0.03, 0.04, 1],
            density=500, friction=[0.002, 0.002, 0.0001],
        )
        # Goal is a bright-green 5 x 30 cm flat rectangle on the tabletop at
        # the far edge, away from the robot base (positive world X).
        goal = world.add_body(name="puck_goal_marker", pos=[0.0, 0.0, table_top_z])
        goal.add_geom(
            name="puck_goal", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.78, 0.0, 0.001], size=[0.025, 0.15, 0.001],
            rgba=[0.08, 1.0, 0.04, 1], contype=0, conaffinity=0,
        )

    if drawer:
        # A compact open-top cabinet replaces the pick-and-place outline marks.
        # The drawer is a real slide-jointed body: +q moves it toward the robot
        # (negative world X), while the cabinet walls remain fixed to the table.
        cabinet = world.add_body(
            name="drawer_cabinet", pos=[0.0, 0.0, table_top_z]
        )
        cabinet_color = [0.17, 0.19, 0.21, 1]
        cabinet.add_geom(
            name="drawer_cabinet_left_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.21, -0.20, 0.12], size=[0.21, 0.014, 0.12],
            rgba=cabinet_color,
        )
        cabinet.add_geom(
            name="drawer_cabinet_right_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.21, 0.20, 0.12], size=[0.21, 0.014, 0.12],
            rgba=cabinet_color,
        )
        cabinet.add_geom(
            name="drawer_cabinet_back", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.42, 0.0, 0.12], size=[0.014, 0.21, 0.12],
            rgba=cabinet_color,
        )
        drawer_body = world.add_body(
            name="drawer", pos=[0.0, 0.0, table_top_z]
        )
        drawer_body.add_joint(
            name="drawer_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[-1.0, 0.0, 0.0], limited=True, range=[0.0, 0.18],
            damping=0.5, frictionloss=0.03,
        )
        drawer_color = [0.17, 0.19, 0.21, 1]
        drawer_body.add_geom(
            name="drawer_bottom", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.15, 0.0, 0.018], size=[0.15, 0.17, 0.018],
            rgba=drawer_color, density=400, friction=[0.04, 0.005, 0.0001],
        )
        for side, y in (("left", -0.158), ("right", 0.158)):
            drawer_body.add_geom(
                name=f"drawer_{side}_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.15, y, 0.073], size=[0.15, 0.012, 0.055],
                rgba=drawer_color, density=400, friction=[0.04, 0.005, 0.0001],
            )
        drawer_body.add_geom(
            name="drawer_front", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.006, 0.0, 0.072], size=[0.014, 0.18, 0.069],
            rgba=drawer_color, density=400, friction=[0.04, 0.005, 0.0001],
        )
        drawer_body.add_geom(
            name="drawer_back_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.285, 0.0, 0.073], size=[0.012, 0.17, 0.055],
            rgba=drawer_color, density=400, friction=[0.04, 0.005, 0.0001],
        )
        drawer_body.add_geom(
            name="drawer_interior", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.15, 0.0, 0.037], size=[0.13, 0.145, 0.001],
            rgba=drawer_color, contype=0, conaffinity=0,
        )
        drawer_body.add_geom(
            name="drawer_handle", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                -0.062, drawer_handle_offset_y - 0.018, 0.085 + drawer_handle_offset_z,
                -0.062, drawer_handle_offset_y + 0.018, 0.085 + drawer_handle_offset_z,
            ],
            size=[0.012], rgba=[1.0, 0.015, 0.025, 1], density=400,
            friction=[1.0, 0.01, 0.001],
        )

    gripper = mujoco.MjSpec.from_file(str(gripper_path))
    # In the Robotiq palm frame, +Z points through the fingertips and Y
    # spans the jaws. Offset along X to see over the palm. Keep Y horizontal
    # in the image and tilt the lens toward the grasp axis by 10 degrees.
    tilt = np.deg2rad(10)
    gripper.body("base").add_camera(
        name="robot_rgbd", pos=[0.055, 0, 0.045],
        xyaxes=[0, 1, 0, np.cos(tilt), 0, np.sin(tilt)], fovy=72,
    )
    arm.attach(gripper, prefix="gripper_", site=arm.site("attachment_site"))
    return arm.compile()


def capture_robot_rgbd(
    renderer: mujoco.Renderer, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    """Return only the wrist-mounted robot sensor's RGB image and metric depth."""
    renderer.update_scene(data, camera="gripper_robot_rgbd")
    renderer.enable_depth_rendering()
    depth_m = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera="gripper_robot_rgbd")
    rgb = renderer.render().copy()
    return rgb, depth_m


def save_camera_frames(model: mujoco.MjModel, data: mujoco.MjData, output_root: Path) -> None:
    observer_dir = output_root / "observer_views"
    robot_dir = output_root / "robot_sensor"
    observer_dir.mkdir(parents=True, exist_ok=True)
    robot_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=480, width=640)
    from PIL import Image

    # Fixed cameras are for human observation only; they deliberately get RGB
    # outputs only and are never exposed as policy sensor inputs.
    for camera in ("observer_overview", "observer_side"):
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(observer_dir / f"{camera}_rgb.png")

    rgb, depth_m = capture_robot_rgbd(renderer, data)
    np.save(robot_dir / "robot_depth_m.npy", depth_m)
    Image.fromarray(rgb).save(robot_dir / "robot_rgb.png")
    renderer.close()
    print(f"Observer RGB-only frames: {observer_dir}")
    print(f"Robot RGB-D frames: {robot_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run a short physics rollout without opening a window.")
    parser.add_argument("--frames", action="store_true", help="Save RGB and depth frames from both cameras.")
    parser.add_argument("--steps", type=int, default=1000, help="Number of physics steps in headless mode.")
    parser.add_argument(
        "--cube", nargs=3, action="append", metavar=("X", "Y", "COLOR"),
        help="Add a 5 cm cube at x/y offsets (meters) from the black outline center; repeatable.",
    )
    args = parser.parse_args()

    cubes = tuple(
        ColoredCube(float(x), float(y), color, name=f"cube_{index}")
        for index, (x, y, color) in enumerate(args.cube or [], start=1)
    )
    model = build_model(cubes)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    initial_command = PositionCommand(
        joint_positions_rad=data.qpos[:6].copy(), gripper=GripperCommand.OPEN
    )
    controller.apply(data, initial_command)
    print(f"Loaded MuJoCo {mujoco.__version__}: {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators")
    print("Observer-only RGB cameras: observer_overview, observer_side")
    print("Policy sensor: gripper_robot_rgbd (RGB + metric depth)")
    if cubes:
        print(f"Added {len(cubes)} movable cube(s) inside the black outline")

    if args.frames:
        save_camera_frames(model, data, ROOT / "outputs" / "camera_views")

    if args.headless:
        for _ in range(args.steps):
            # A policy can replace ``initial_command`` each control timestep;
            # the actuator layer holds the current joint-position targets.
            controller.apply(data, initial_command)
            mujoco.mj_step(model, data)
        print(f"Headless simulation advanced to t={data.time:.3f}s")
        return

    from mujoco import viewer

    viewer.launch(model, data)


if __name__ == "__main__":
    main()

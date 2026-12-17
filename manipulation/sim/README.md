# UR5e position commands

The challenge interface described in the project guide supplies six joint
positions (radians) and a binary gripper state at each timestep. Use
`UR5ePositionController` to map those commands to the standalone MuJoCo model's
position actuators:

```python
from position_controller import GripperCommand, PositionCommand, UR5ePositionController

controller = UR5ePositionController(model)
command = PositionCommand(
    joint_positions_rad=[-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0],
    gripper=GripperCommand.OPEN,
)
controller.apply(data, command)
mujoco.mj_step(model, data)
```

Call `apply` before each physics step, or whenever the policy emits a new
command. The six UR5e position actuators hold joint-angle targets; the
Menagerie Robotiq 2F-85 actuator maps binary open/closed state to its native
`0`/`255` control range. Joint commands are clamped to each actuator's range.
The controller does not produce torque commands or add another PD loop.

## Circular end-effector path

Run `python -m sim.circular_ee_trajectory` to continuously trace a 10 cm radius
horizontal circle with the UR5e attachment frame, using a lightweight damped
least-squares position IK solver. The default circle is centered near the
UR5e's measured home-pose workspace at `[-0.68, 0.49, 0.915]` m, which places
its target plane 18 cm above the tabletop. Joint solutions are generated in
order and each solve is seeded by the previous one. The gripper stays open.

The default path uses 200 IK targets and takes 12 seconds per revolution.
Use `--headless` to solve and execute one revolution without rendering; for
example, `python -m sim.circular_ee_trajectory --headless`.
Add `--headless --record` to save one pass from `observer_overview` to
`outputs/videos/circular_ee_trajectory.mp4`; select the other fixed view with
`--camera observer_side`.
Adjust `--center-x`, `--center-y`, `--height`, `--radius`, and `--period` to
change the path. The script rejects points whose position IK residual exceeds
3 mm rather than silently sending unreachable targets.

`run_mujoco.py --headless --steps 1000` demonstrates holding the home pose
with the gripper open. Replace `initial_command` in its loop with the command
from a policy or planner to run a sequence.

## Colored cubes in the black outline

The scene builder accepts a list of movable `ColoredCube` objects. Their `x`
and `y` values are meter offsets from the center of the black rectangle; each
cube is initialized with its bottom on the table and a free joint. For example:

```python
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube

model = build_model((
    ColoredCube(-0.10, -0.12, "red"),
    ColoredCube(0.10, 0.12, "blue"),
))
```

You can also add 5 cm cubes from the command line, repeating `--cube X Y COLOR`
for each cube. Coordinates are offsets in meters from the black rectangle
center, and positions too close to or outside its border are rejected:

```powershell
python -m sim.run_mujoco --cube -0.10 -0.12 red --cube 0.10 0.12 blue
```

Common color names are defined in `sim/scene_objects.py`; custom RGB or RGBA
values in the `[0, 1]` range are also supported through the Python API.

## Rectangle-center waypoint path

Run `python -m sim.rectangle_waypoint_trajectory` to lower the end effector
from the current home pose and then move through the blue, black, and red
rectangle centers in order. It uses damped-least-squares pose IK and
the UR5e position actuators; the gripper stays open and its tool orientation
is held at the downward-facing home orientation. The horizontal path holds
the attachment-site target 25 cm above the tabletop. The initial vertical
move lowers from the home pose to that fixed-height plane. IK precomputation
restores the home state before motion and video capture begin.

Use `python -m sim.rectangle_waypoint_trajectory --headless` for one
non-rendered pass. `--spacing` and `--target-rate` adjust Cartesian IK sample
spacing and actuator command rate. Add `--headless --record` to capture one
pass from `observer_overview` to
`outputs/videos/rectangle_waypoint_trajectory.mp4`; use `--camera observer_side`
to select the other fixed camera.

## Reference archive

## Known-coordinate cube pick and place

Run `python -m sim.known_cube_pick_place` to pick a 5 cm cube initially
centered in the black outline, place it at the red outline center, open the
gripper, retreat, and return the arm to its home joint target. The script uses
Cartesian keypoints, fixed downward tool orientation, seeded damped-least-
squares IK, and the existing joint-position controller. It does not use visual
perception; pick and place coordinates are currently fixed in world space.

Use `python -m sim.known_cube_pick_place --headless` to execute without opening
the viewer. The default 12.5 Hz command rate makes the motion slower; set
`--target-rate 25` for the earlier timing. The script reports the cube's final center and its distance from
the red target center so the physical placement can be checked. The current
scene places the black-area center at `[0.0, 0.0]` m, the red-area center at
`[-0.63, -0.48]` m, and the tabletop at `z=0.735` m.
Add `--headless --record` to save a rollout from `observer_overview`; `--camera
observer_side` selects the other fixed camera. Set `--pick-y` to move the cube
along world Y from the black-area center; for example, `--pick-y 0.18` or
`--pick-y -0.18`. Each offset is saved under a distinct video filename.
Select `--place-area blue` to place at the blue outline center instead of red.
The `light_blue` cube color contrasts with the darker blue outline.
Choose `--camera gripper_robot_rgbd` to record from the wrist-mounted camera.

## Saved observer camera placement

The front observer camera (`observer_overview`) is at `[0.91, 0.0, 1.39]` m
looking toward `[-0.25, 0.0, 0.75]` m. The side observer camera
(`observer_side`) is at `[-0.25, -1.07, 1.33]` m looking toward the same target.
Both use a 62-degree vertical field of view. Their positions are defined in
`sim/run_mujoco.py`.

## ACT and diffusion-policy demonstration dataset

Run `python -m sim.collect_pick_place_dataset` to create six scripted
demonstrations under `datasets/pick_place_v1/`. Each compressed NPZ episode
contains synchronized 128x128 RGB arrays for the front observer, side observer,
and wrist camera; timestamps; six actual UR5e joint angles in radians; six
position-servo generalized actuator torques in N m; six commanded joint-angle
targets; gripper state; task phase; and cube world position. Episodes cover red
and light-blue cubes from center and ±18 cm world-Y offsets to their matching
colored target areas. `manifest.json` records episode names, sample counts,
placement errors, durations, and file sizes.

The UR5e is controlled by position actuators. The torque field is the applied
actuator torque (`qfrc_actuator`) at each joint, not a direct torque action or
the total inverse-dynamics torque. Each saved observation/action sample is taken
at 12.5 Hz after physics advances in 2 ms steps. The six trajectories are
deterministic scripted demonstrations rather than a varied dataset; split
episodes by demonstration when evaluating generalization.
Create a synchronized horizontal video from any episode with
`python -m sim.stitch_dataset_views --episode red_center_to_red`. The panels
are ordered front, side, and wrist; the default output is
`outputs/videos/red_center_to_red_three_views.mp4`.

Install the ACT-side Python utilities with `python -m pip install -r
requirements-act.txt`; the existing CUDA PyTorch/torchvision installation is
kept as-is. Convert demonstrations to the original ACT episode layout with
`python -m sim.convert_act_dataset`. It creates `datasets/act_hdf5/episode_0.hdf5`
through `episode_5.hdf5`, with `front`, `side`, and `wrist` cameras, 7D joint
position-plus-gripper observations and actions, and 128x128 images. The ACT
loader's `qvel` field is filled with finite-difference estimates; torque is
retained as an auxiliary observation and is not used as the action.

The adapted upstream ACT model source is in `references/act_vendor/`; the adapter
changes its fixed 14D projections to the dataset's 7D state/action size while
retaining ACT's visual ResNet-18, CVAE, and transformer. The trainer uses all
six episodes and does not create a holdout split. One epoch is one pass over
all 1,188 timestep samples. Run one epoch with
`python -m sim.train_act --epochs 1 --batch-size 1 --chunk-size 16`; this writes
`checkpoints/act_ur5e/policy_epoch_001.pt` and `policy_latest.pt`. One epoch is
the default; the training process has not been launched as part of setup.
`--pretrained-backbone` uses ImageNet ResNet-18 weights; without it, all weights
start from scratch. The chunk L1 loss excludes padded action elements and is
normalized by the count of valid elements. Each run records total loss, masked
chunk L1, first-action L1, and KL loss per epoch in `epoch_losses.csv`.

`sim.act_adapter.load_adapter(...)` loads a checkpoint. Its
`predict_chunk(front_side_wrist_images, joint_angles, gripper_state)` returns
denormalized joint-position/gripper action chunks, and
`to_position_command(chunk[0])` maps one action into the existing
`UR5ePositionController` interface. ACT remains a visual policy with robot
state as an additional input; torque is logged but not used as an action.
Evaluation temporally ensembles overlapping chunks for joint targets and uses
the earliest closed prediction within a short chunk lookahead for the gripper
(default: the current prediction plus three future control steps). Per-step
logs retain the continuous gripper scores and selected chunk offset. With the matching
scripted demonstration available, evaluation writes per-step action and
measured-joint residuals, ensemble disagreement, end-effector pose, and cube
pose to `step_diagnostics.csv`.

Evaluate the 100-epoch checkpoint with
`python -m sim.evaluate_act --episodes 100 --max-seconds 30`. Each episode
starts with a red cube centered in the black area. Success requires the cube's
footprint to overlap the red target area while it is within 1 cm of the table.
Per-episode success/timeout, lift, exit-from-black-area, blue-area entry, event
times, and final cube coordinates are saved to `outputs/evaluations/` as JSON
and CSV.
After evaluation completes, record ten center-start red-cube rollouts with
front, side, and wrist panels stitched horizontally using
`python -m sim.evaluate_act --episodes 10 --max-seconds 30 --save-rollouts 10
--output-dir outputs/evaluations/act_ur5e_bs4_100ep_red_center_rollouts`. Videos
are written in the output directory's `rollout_videos/` subfolder.

## Reference archive

The extracted UR10e notebook is in `references/ProjectFiles/FORFinalProject.ipynb`.
Its `PDController` computes `kp * position_error - kd * joint_velocity` and
writes those torque values into `data.ctrl`; despite the notebook's position
label, that is a torque-control example. Its API pattern of setting six target
angles informed the command interface here. The project controller instead
uses the UR5e model's built-in position servos to match the challenge's
joint-configuration command scheme.

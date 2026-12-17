# Drawer opening scene

`run_drawer_scene.py` is a separate drawer-task entry point built from the
project's UR5e tabletop scene. It keeps the arm, position controller, wood
table, fixed observer cameras, and wrist RGB-D camera. The pick-and-place scene
remains the default when calling `run_mujoco.build_model()` without `drawer=True`.

The drawer has a physical slide joint with 18 cm of travel toward the robot.
The fixed cabinet and sliding drawer use simple box collision geoms; a bright
crossbar handle gives a visible grasp target. The scene starts closed.

From the project root:

```powershell
.venv/Scripts/python.exe sim/run_drawer_scene.py
.venv/Scripts/python.exe sim/run_drawer_scene.py --viewer
.venv/Scripts/python.exe sim/run_drawer_scene.py --viewer --open-preview
.venv/Scripts/python.exe sim/run_drawer_scene.py --randomize-handle --seed 7
.venv/Scripts/python.exe sim/run_drawer_scene.py --handle-y-offset 0.06 --handle-z-offset -0.02
```

The first command saves closed and open top, side, wrist, and combined preview
images under `outputs/drawer_environment/`. The viewer commands open the scene
closed or with the drawer pre-opened for inspection.

Handle offsets are measured from the front-center handle pose: Y=0 is the
center of the front span, and Z=0 is the current centered handle height. The
randomized preview samples Y uniformly within ±12 cm and Z within ±4 cm by
default; `--seed` makes a sample reproducible. Explicit offsets are also
supported, within safe bounds of ±13 cm in Y and ±4.4 cm in Z. The selected
offsets are printed and saved to `outputs/drawer_environment/handle_placement.json`.

## First scripted opening demo

Run `python sim/drawer_opening_demo.py --record` from the project root for a
known-coordinate drawer-opening pass. The open gripper yaws 90 degrees at home,
moves above the handle, lowers one finger into the handle-to-drawer gap, and
pulls the slide 16 cm toward the robot. XY alignment holds the home height,
pauses briefly above the handle, then descends slowly along Z. It then lifts,
returns across XY, restores the home gripper orientation, and settles at the
home joint target. The script
uses pose IK and the UR5e position controller; it leaves the gripper open and
records the pass from the top camera to
`outputs/videos/drawer_opening_demo_drawer_top.mp4`.
The same `--randomize-handle`, `--seed`, and explicit Y/Z offset options are
available on the demo script; it reads the chosen handle pose and plans its
hook approach to that location.

Drawer evaluations and demos share the event definitions in
[`DRAWER_EVENT_LOGGING.md`](DRAWER_EVENT_LOGGING.md): handle contact, confirmed
handle release, return to home, and 75% opening success within 25 seconds.

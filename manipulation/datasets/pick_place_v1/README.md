# Pick and place demonstrations, version 1

Generated with `python -m sim.collect_pick_place_dataset`.

This set contains six scripted MuJoCo UR5e demonstrations: red and light-blue
cubes start at the center and at ±0.18 m along world Y, then move to the center
of their matching red or blue target area. It contains 1,188 synchronized
control samples across all six episodes.

Each `.npz` episode contains:

- `image_observer_overview`, `image_observer_side`, and
  `image_gripper_robot_rgbd`: uint8 RGB images shaped `[T, 128, 128, 3]`.
- `timestamp_s`: simulation timestamps in seconds.
- `joint_position_rad`: measured UR5e joint angles `[T, 6]`, ordered by
  `joint_names`.
- `joint_torque_nm`: generalized actuator torque `[T, 6]` from MuJoCo
  `qfrc_actuator`, in N·m. These are efforts from the position servos, not
  direct torque commands or total inverse-dynamics torques.
- `action_joint_position_rad`: joint-position targets sent to the controller.
- `gripper_state`: 0=open, 1=closed.
- `phase`: scripted task stage for each sample.
- `cube_position_world_m`: cube center in world coordinates.
- Metadata fields describing task, camera, timing, IK residuals, and placement.

Images and state values are sampled together at 12.5 Hz. The simulation physics
step is 2 ms. Camera order and joint order are provided in each archive and in
`manifest.json`.

These six episodes demonstrate the specified cases; they are not enough on
their own to estimate robust generalization. Add randomized object poses,
lighting, camera noise, and repeated trials before treating a trained policy as
robust.

"""Episode layout constants shared by the importer, the adapter and the exporters."""

import numpy as np

# OCBench proprio (the first 19 dims of the state observation, ManipulationEnv.compute_observation):
#   joint_pos (6), joint_vel (6), (effector_pos - [0.425, 0, 0]) * 10 (3), cos/sin effector yaw (2),
#   3 * gripper_opening (1), gripper_contact (1)
PROPRIO_DIM = 19
PROPRIO_NAMES = (
    [f"joint_pos_{i}" for i in range(6)] + [f"joint_vel_{i}" for i in range(6)]
    + ["effector_x", "effector_y", "effector_z", "effector_cos_yaw", "effector_sin_yaw", "gripper_opening_x3",
       "gripper_contact"]
)
XYZ_CENTER = np.array([0.425, 0.0, 0.0])
XYZ_SCALER = 10.0
GRIPPER_SCALER = 3.0

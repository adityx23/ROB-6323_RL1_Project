"""Joint-position command adapter for the UR5e MuJoCo sandbox.

The challenge-facing command is a six-joint configuration plus a binary
gripper state. MuJoCo's UR5e asset already supplies position servos, so this
module clamps and writes position targets to those servos; it does not
calculate motor torques.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import mujoco
import numpy as np


ARM_ACTUATORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
GRIPPER_ACTUATOR = "gripper_fingers_actuator"


class GripperCommand(IntEnum):
    """Binary gripper command, as used by the challenge interface."""

    OPEN = 0
    CLOSED = 1


@dataclass(frozen=True)
class PositionCommand:
    """One challenge-style command: six joint angles and gripper state."""

    joint_positions_rad: Sequence[float]
    gripper: GripperCommand


class UR5ePositionController:
    """Write clamped joint-angle targets to the model's position actuators."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.arm_actuator_ids = np.array(
            [self._actuator_id(name) for name in ARM_ACTUATORS], dtype=int
        )
        self.gripper_actuator_id = self._actuator_id(GRIPPER_ACTUATOR)

        # Reject a torque/velocity actuator mapping: this controller expects
        # targets that have angular units (radians) and uses no torque PD loop.
        for name, actuator_id in zip(ARM_ACTUATORS, self.arm_actuator_ids):
            if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
                raise ValueError(f"{name} is not a joint actuator")
            joint_id = int(model.actuator_trnid[actuator_id, 0])
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"{name} does not control a revolute joint")

        self.arm_ctrlrange = model.actuator_ctrlrange[self.arm_actuator_ids].copy()
        self.gripper_ctrlrange = model.actuator_ctrlrange[self.gripper_actuator_id].copy()

    def _actuator_id(self, name: str) -> int:
        actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
        )
        if actuator_id < 0:
            raise ValueError(f"Required actuator not found: {name}")
        return actuator_id

    def apply(self, data: mujoco.MjData, command: PositionCommand) -> None:
        """Apply a command to ``data.ctrl``; call before each physics step."""
        joint_positions = np.asarray(command.joint_positions_rad, dtype=float)
        if joint_positions.shape != (6,):
            raise ValueError(
                "joint_positions_rad must contain exactly six UR5e angles"
            )
        if not np.all(np.isfinite(joint_positions)):
            raise ValueError("joint_positions_rad must contain only finite values")
        try:
            gripper = GripperCommand(command.gripper)
        except ValueError as exc:
            raise ValueError("gripper must be OPEN (0) or CLOSED (1)") from exc

        targets = np.clip(
            joint_positions, self.arm_ctrlrange[:, 0], self.arm_ctrlrange[:, 1]
        )
        data.ctrl[self.arm_actuator_ids] = targets
        # Menagerie Robotiq 2F-85 actuator is calibrated 0=open, 255=closed.
        lo, hi = self.gripper_ctrlrange
        data.ctrl[self.gripper_actuator_id] = lo if gripper == GripperCommand.OPEN else hi


def home_command(model: mujoco.MjModel) -> PositionCommand:
    """Return the UR5e keyframe's home angles and an open gripper command."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id < 0:
        raise ValueError("The model has no 'home' keyframe")
    return PositionCommand(model.key_qpos[key_id, :6].copy(), GripperCommand.OPEN)

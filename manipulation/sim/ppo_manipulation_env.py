"""State-based block pick-and-place task for PPO with a 7D position command.

The policy sees robot proprioception and exact simulated block geometry only.
Its first six outputs are bounded joint-target increments; the seventh selects
the binary gripper command. All targets go through UR5ePositionController.
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim.position_controller import (
    GripperCommand,
    PositionCommand,
    UR5ePositionController,
)
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube, TABLE_TOP_Z


CUBE_SIZE = 0.05
CUBE_HALF = CUBE_SIZE / 2
TARGETS = {
    "red": (np.array([-0.63, -0.48]), np.array([0.22, 0.27])),
    "blue": (np.array([-0.63, 0.48]), np.array([0.26, 0.27])),
}
COLORS = ("red", "blue", "green")
CONTROL_HZ = 12.5
PHYSICS_SUBSTEPS = 40
MAX_TARGET_DELTA_RAD = 0.10


class PPOManipulationEnv(gym.Env):
    """One randomized cube, joint/gripper commands, and shaped task rewards."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        seed: int | None = None,
        max_episode_steps: int = 125,
        position_noise_m: float = 0.10,
    ) -> None:
        super().__init__()
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if not 0 < position_noise_m <= 0.19:
            raise ValueError("position_noise_m must be in (0, 0.19]")
        self.max_episode_steps = int(max_episode_steps)
        self.position_noise_m = float(position_noise_m)
        self.rng = np.random.default_rng(seed)
        self.model = build_model((ColoredCube(0.0, 0.0, "red", "ppo_cube"),))
        self.data = mujoco.MjData(self.model)
        self.controller = UR5ePositionController(self.model)
        self.home_key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        self.joint_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in (
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                )
            ],
            dtype=int,
        )
        if self.home_key_id < 0 or np.any(self.joint_ids < 0):
            raise RuntimeError("UR5e home keyframe or joint names are missing")
        self.qpos_adr = self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_adr = self.model.jnt_dofadr[self.joint_ids].copy()
        self.cube_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "ppo_cube_free"
        )
        self.cube_qpos_adr = int(self.model.jnt_qposadr[self.cube_joint_id])
        self.cube_dof_adr = int(self.model.jnt_dofadr[self.cube_joint_id])
        self.cube_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "ppo_cube"
        )
        self.cube_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "ppo_cube_geom"
        )
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
        )
        if min(self.cube_joint_id, self.cube_body_id, self.cube_geom_id, self.ee_site_id) < 0:
            raise RuntimeError("PPO environment could not find required MuJoCo names")

        self.home_q = self.model.key_qpos[self.home_key_id, self.qpos_adr].copy()
        self.home_site_pos = np.zeros(3)
        self.home_site_rotation = np.eye(3)
        self.cube_name_to_id = {
            "red": 0,
            "blue": 1,
            "green": 2,
        }
        self.color = "red"
        self.target_centers = np.stack((TARGETS["red"][0], TARGETS["blue"][0]))
        self.target_sizes = np.stack((TARGETS["red"][1], TARGETS["blue"][1]))
        self.step_count = 0
        self.episode_return = 0.0
        self.was_lifted = False
        self.left_black_area = False
        self.entered_red = False
        self.entered_blue = False
        self._previous_tool_distance = 0.0
        self._previous_goal_distance = 0.0

        # Six arm joints, gripper state, block pose/twist, tool position,
        # color/task flags, and both goal offsets. No camera pixels are used.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(37,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self.reset(seed=seed)

    def _pinch_position(self) -> np.ndarray:
        # The demonstrated home grasp places the pinch point 15.58 cm below
        # the UR5e attachment site. Keep this offset in the tool's local frame.
        local_offset = self.home_site_rotation.T @ np.array([0.0, 0.0, -0.1558])
        return self.data.site_xpos[self.ee_site_id] + self.data.site_xmat[
            self.ee_site_id
        ].reshape(3, 3) @ local_offset

    def _goal_distance(self, block_xy: np.ndarray) -> float:
        if self.color == "green":
            centers = self.target_centers
        else:
            goal_index = 0 if self.color == "red" else 1
            centers = self.target_centers[goal_index : goal_index + 1]
        return float(np.min(np.linalg.norm(centers - block_xy, axis=1)))

    def _inside_target(self, block_xy: np.ndarray, color: str) -> bool:
        center, size = TARGETS[color]
        # Cube footprints must lie within the drawn target rectangle.
        return bool(np.all(np.abs(block_xy - center) + CUBE_HALF <= size / 2))

    def _observation(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_adr]
        qvel = self.data.qvel[self.dof_adr]
        block_pos = self.data.xpos[self.cube_body_id].copy()
        block_vel = self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 6].copy()
        pinch = self._pinch_position()
        gripper_ctrl_id = self.controller.gripper_actuator_id
        gripper_open = float(
            self.data.ctrl[gripper_ctrl_id]
            < np.mean(self.controller.gripper_ctrlrange)
        )
        color_onehot = np.zeros(3, dtype=np.float64)
        color_onehot[self.cube_name_to_id[self.color]] = 1.0
        goal_offsets = (self.target_centers - block_pos[:2]) / 0.7
        obs = np.concatenate(
            (
                q / np.pi,
                qvel / 4.0,
                [gripper_open],
                (block_pos - np.array([0.0, 0.0, TABLE_TOP_Z + CUBE_HALF]))
                / np.array([0.5, 0.7, 0.4]),
                self.data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7],
                block_vel[:3] / 1.5,
                block_vel[3:] / 5.0,
                (pinch - np.array([0.0, 0.0, 1.0])) / np.array([0.8, 0.8, 0.8]),
                color_onehot,
                goal_offsets.reshape(-1),
                [float(self.color == "green")],
            )
        ).astype(np.float32)
        return obs

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        self.color = COLORS[int(self.rng.integers(0, len(COLORS)))]
        self.target_centers = np.stack((TARGETS["red"][0], TARGETS["blue"][0]))
        self.target_sizes = np.stack((TARGETS["red"][1], TARGETS["blue"][1]))
        # The black work-area center is world (0, 0); randomize both axes
        # independently within the requested +/-10 cm square.
        start_xy = self.rng.uniform(
            -self.position_noise_m, self.position_noise_m, size=2
        )
        self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = (
            start_xy[0], start_xy[1], TABLE_TOP_Z + CUBE_HALF
        )
        self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 6] = 0.0
        self.controller.apply(
            self.data, PositionCommand(self.home_q, GripperCommand.OPEN)
        )
        mujoco.mj_forward(self.model, self.data)
        self.home_site_pos = self.data.site_xpos[self.ee_site_id].copy()
        self.home_site_rotation = self.data.site_xmat[
            self.ee_site_id
        ].reshape(3, 3).copy()
        self.step_count = 0
        self.episode_return = 0.0
        self.was_lifted = False
        self.left_black_area = False
        self.entered_red = False
        self.entered_blue = False
        block_xy = self.data.xpos[self.cube_body_id, :2].copy()
        self._previous_tool_distance = float(
            np.linalg.norm(self._pinch_position() - self.data.xpos[self.cube_body_id])
        )
        self._previous_goal_distance = self._goal_distance(block_xy)
        return self._observation(), {
            "color": self.color,
            "start_xy": start_xy.astype(float).tolist(),
        }

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError("PPO action must be a finite 7D vector")
        action = np.clip(action, -1.0, 1.0)
        current_q = self.data.qpos[self.qpos_adr].copy()
        joint_target = current_q + action[:6] * MAX_TARGET_DELTA_RAD
        grip = GripperCommand.CLOSED if action[6] >= 0.0 else GripperCommand.OPEN
        command = PositionCommand(joint_target, grip)
        for _ in range(PHYSICS_SUBSTEPS):
            self.controller.apply(self.data, command)
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        block_pos = self.data.xpos[self.cube_body_id].copy()
        block_xy = block_pos[:2]
        bottom_z = block_pos[2] - CUBE_HALF
        lift_height = max(0.0, bottom_z - TABLE_TOP_Z)
        was_lifted_now = lift_height > 0.012
        lifted_event = was_lifted_now and not self.was_lifted
        self.was_lifted = self.was_lifted or was_lifted_now
        self.left_black_area = self.left_black_area or bool(
            np.any(np.abs(block_xy) > np.array([0.19, 0.31]))
        )
        self.entered_red = self.entered_red or self._inside_target(block_xy, "red")
        self.entered_blue = self.entered_blue or self._inside_target(block_xy, "blue")

        tool_distance = float(np.linalg.norm(self._pinch_position() - block_pos))
        goal_distance = self._goal_distance(block_xy)
        reward = -0.01
        reward += 8.0 * (self._previous_tool_distance - tool_distance)
        reward += 6.0 * (self._previous_goal_distance - goal_distance)
        reward += min(lift_height, 0.20) * 12.0
        if lifted_event:
            reward += 2.0
        self._previous_tool_distance = tool_distance
        self._previous_goal_distance = goal_distance

        if self._inside_target(block_xy, "red"):
            reward += 30.0 if self.color in ("red", "green") else 0.0
            success = self.color in ("red", "green")
        elif self._inside_target(block_xy, "blue"):
            reward += 30.0 if self.color in ("blue", "green") else 0.0
            success = self.color in ("blue", "green")
        else:
            success = False
        self.episode_return += reward
        terminated = bool(success)
        truncated = self.step_count >= self.max_episode_steps and not terminated
        info = {
            "color": self.color,
            "success": bool(success),
            "lifted": bool(self.was_lifted),
            "left_black_area": bool(self.left_black_area),
            "entered_red": bool(self.entered_red),
            "entered_blue": bool(self.entered_blue),
            "episode_steps": self.step_count,
            "block_xy": block_xy.astype(float).tolist(),
            "lift_height_m": float(lift_height),
        }
        if terminated or truncated:
            info["episode_metrics"] = info.copy()
            info["episode_metrics"]["reward"] = float(self.episode_return)
        return self._observation(), float(reward), terminated, truncated, info

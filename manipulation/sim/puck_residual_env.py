"""Residual control environment for the visual ACT puck-launch policy.

PPO sees the frozen ACT proposal plus simulator state and emits only six small
joint-position corrections. The gripper command remains the ACT command. The
sole reward is signed XY distance progress from the pinch center to the puck
center.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium import spaces

from sim.act_adapter import TemporalActionEnsembler, load_adapter
from sim.position_controller import (
    GripperCommand,
    PositionCommand,
    UR5ePositionController,
)
from sim.run_mujoco import build_model


JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow",
    "wrist_1", "wrist_2", "wrist_3",
)
CAMERAS = {
    "front": "puck_top",
    "side": "observer_side",
    "wrist": "gripper_robot_rgbd",
}
TABLE_TOP_Z = 0.735
PUCK_HALF_HEIGHT = 0.012
PINCH_TO_ATTACHMENT_M = 0.1558
PUCK_START_X_M = -0.02


class PuckResidualEnv(gym.Env):
    """Frozen ACT plus a learned joint residual for puck approach/alignment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        act_checkpoint: str | Path,
        seed: int | None = None,
        max_episode_steps: int = 100,
        position_y_range_m: float = 0.22,
        act_device: str = "cpu",
        residual_joint_cap_rad: float = 0.0625,
        residual_joint_multiplier: float = 1.3,
        xy_progress_weight_per_m: float = 20.0,
        goal_progress_weight_per_m: float = 20.0,
        goal_overlap_bonus: float = 10.0,
        control_rate_hz: float = 12.5,
    ) -> None:
        super().__init__()
        if max_episode_steps < 1 or position_y_range_m < 0:
            raise ValueError("Episode steps must be positive and y range nonnegative")
        if residual_joint_cap_rad <= 0 or residual_joint_multiplier <= 0:
            raise ValueError("Residual cap and multiplier must be positive")
        if (xy_progress_weight_per_m < 0 or goal_progress_weight_per_m < 0
                or goal_overlap_bonus < 0 or control_rate_hz <= 0):
            raise ValueError("Reward weights must be nonnegative and control rate positive")

        self.max_episode_steps = int(max_episode_steps)
        self.position_y_range_m = float(position_y_range_m)
        self.residual_joint_cap_rad = float(residual_joint_cap_rad)
        self.residual_joint_multiplier = float(residual_joint_multiplier)
        self.xy_progress_weight_per_m = float(xy_progress_weight_per_m)
        self.goal_progress_weight_per_m = float(goal_progress_weight_per_m)
        self.goal_overlap_bonus = float(goal_overlap_bonus)
        self.physics_substeps = max(1, round(1.0 / (control_rate_hz * 0.002)))
        self.rng = np.random.default_rng(seed)

        if act_device == "auto":
            act_device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = build_model(puck=True, puck_y=0.0)
        self.data = mujoco.MjData(self.model)
        self.controller = UR5ePositionController(self.model)
        self.act = load_adapter(Path(act_checkpoint), device=act_device)
        self.act.model.eval()
        self.act.model.requires_grad_(False)
        self.renderer = mujoco.Renderer(self.model, height=128, width=128)
        self.camera_ids = {
            key: mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
            )
            for key, camera_name in CAMERAS.items()
        }
        if any(value < 0 for value in self.camera_ids.values()):
            raise RuntimeError("The puck residual requires all three ACT cameras")

        self.home_key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        self.joint_ids = np.asarray([
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint"
            )
            for name in JOINT_NAMES
        ], dtype=int)
        puck_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free"
        )
        self.attachment_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
        )
        if self.home_key_id < 0 or puck_joint_id < 0 or self.attachment_site_id < 0 or np.any(self.joint_ids < 0):
            raise RuntimeError("The puck scene is missing a required home/joint/site")
        self.qpos_adr = self.model.jnt_qposadr[self.joint_ids].astype(int)
        self.dof_adr = self.model.jnt_dofadr[self.joint_ids].astype(int)
        self.puck_qpos_adr = int(self.model.jnt_qposadr[puck_joint_id])
        self.puck_dof_adr = int(self.model.jnt_dofadr[puck_joint_id])
        self.home_q = self.model.key_qpos[self.home_key_id, self.qpos_adr].copy()

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(37,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.reset(seed=seed)

    def _puck_position(self) -> np.ndarray:
        return self.data.qpos[self.puck_qpos_adr:self.puck_qpos_adr + 3].copy()

    def _pinch_position(self) -> np.ndarray:
        rotation = self.data.site_xmat[self.attachment_site_id].reshape(3, 3)
        return self.data.site_xpos[self.attachment_site_id] + rotation @ self.pinch_local_offset

    def _pinch_puck_xy_distance(self) -> float:
        return float(np.linalg.norm(
            self._pinch_position()[:2] - self._puck_position()[:2]
        ))

    def _capture_images(self) -> dict[str, np.ndarray]:
        images: dict[str, np.ndarray] = {}
        for key, camera_id in self.camera_ids.items():
            self.renderer.update_scene(self.data, camera=camera_id)
            images[key] = self.renderer.render().copy()
        self.last_images = images
        return images

    def _base_action(self) -> tuple[np.ndarray, float]:
        joints = self.data.qpos[self.qpos_adr].astype(np.float32).copy()
        predicted = self.act.predict_chunk_continuous(
            self._capture_images(), joints, self.gripper_state
        )
        action, stats = self.ensemble.aggregate(predicted)
        self.last_ensemble_candidates = int(stats["candidate_count"])
        self.last_base_action = action.astype(np.float32, copy=True)
        self.last_base_gripper_score = float(predicted[0, 6])
        self.base_gripper = int(self.last_base_gripper_score >= 0.5)
        self.gripper_state = float(self.base_gripper)
        return self.last_base_action[:6].copy(), self.last_base_gripper_score

    def _observe(self) -> np.ndarray:
        joints = self.data.qpos[self.qpos_adr]
        joint_vel = self.data.qvel[self.dof_adr]
        puck = self._puck_position()
        puck_velocity = self.data.qvel[self.puck_dof_adr:self.puck_dof_adr + 3]
        pinch = self._pinch_position()
        puck_error = pinch[:2] - puck[:2]
        obs = np.concatenate((
            joints / np.pi,
            joint_vel / 4.0,
            [self.gripper_state],
            (puck - np.array([PUCK_START_X_M, 0.0, TABLE_TOP_Z + PUCK_HALF_HEIGHT]))
            / np.array([0.5, 0.7, 0.1]),
            puck_velocity / 1.5,
            (pinch - np.array([0.0, 0.0, 1.0])) / 0.8,
            puck_error / 0.5,
            self.last_base_action[:6] / np.pi,
            [float(self.base_gripper)],
            self.last_joint_delta / self.residual_joint_cap_rad,
        )).astype(np.float32)
        if obs.shape != self.observation_space.shape:
            raise RuntimeError(f"Expected observation {self.observation_space.shape}, got {obs.shape}")
        return obs

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        puck_y = float(
            options["puck_y"] if "puck_y" in options else
            self.rng.uniform(-self.position_y_range_m, self.position_y_range_m)
        )
        if abs(puck_y) > self.position_y_range_m + 1e-9:
            raise ValueError("Puck y start falls outside configured range")

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        self.data.qpos[self.puck_qpos_adr:self.puck_qpos_adr + 3] = (
            PUCK_START_X_M, puck_y, TABLE_TOP_Z + PUCK_HALF_HEIGHT
        )
        self.data.qvel[self.puck_dof_adr:self.puck_dof_adr + 6] = 0.0
        self.controller.apply(
            self.data, PositionCommand(self.home_q, GripperCommand.OPEN)
        )
        mujoco.mj_forward(self.model, self.data)
        self.home_site_rotation = self.data.site_xmat[
            self.attachment_site_id
        ].reshape(3, 3).copy()
        self.pinch_local_offset = self.home_site_rotation.T @ np.array(
            [0.0, 0.0, -PINCH_TO_ATTACHMENT_M]
        )
        self.ensemble = TemporalActionEnsembler(self.act.model.num_queries, decay=0.01)
        self.step_count = 0
        self.gripper_state = 0.0
        self.base_gripper = 0
        self.last_base_gripper_score = 0.0
        self.last_base_action = np.concatenate((
            self.home_q.astype(np.float32), np.array([0.0], dtype=np.float32)
        ))
        self.last_joint_delta = np.zeros(6, dtype=np.float32)
        self.last_ensemble_candidates = 0
        self.puck_y_start = puck_y
        self.puck_initial = self._puck_position()
        self.previous_xy_distance = self._pinch_puck_xy_distance()
        self.initial_distance = self.previous_xy_distance
        self.episode_return = 0.0
        self.goal_entry = False
        self.goal_overlap_rewarded = False
        self.previous_goal_distance = self._goal_distance_xy(self._puck_position())
        self.max_puck_displacement_m = 0.0
        self._capture_images()
        return self._observe(), {
            "puck_start_y_m": puck_y,
            "initial_pinch_puck_xy_distance_m": self.previous_xy_distance,
        }

    @staticmethod
    def _inside_goal(puck: np.ndarray) -> bool:
        return bool(0.755 <= puck[0] <= 0.805 and -0.15 <= puck[1] <= 0.15)

    @staticmethod
    def _goal_distance_xy(puck: np.ndarray) -> float:
        """Euclidean distance from puck center to the goal rectangle in XY."""
        dx = max(0.755 - float(puck[0]), 0.0, float(puck[0]) - 0.805)
        dy = max(-0.15 - float(puck[1]), 0.0, float(puck[1]) - 0.15)
        return float(np.hypot(dx, dy))

    def step(self, action: np.ndarray):
        residual = np.asarray(action, dtype=np.float64)
        if residual.shape != (6,) or not np.all(np.isfinite(residual)):
            raise ValueError("Puck residual action must be a finite 6D vector")
        residual = np.clip(residual, -1.0, 1.0)
        base_joint_target, _ = self._base_action()
        requested_delta = (
            residual * self.residual_joint_multiplier * self.residual_joint_cap_rad
        )
        joint_delta = np.clip(
            requested_delta,
            -self.residual_joint_cap_rad,
            self.residual_joint_cap_rad,
        )
        self.last_joint_delta = joint_delta.astype(np.float32)
        final_joint_target = base_joint_target + joint_delta
        grip = GripperCommand.CLOSED if self.base_gripper else GripperCommand.OPEN
        command = PositionCommand(final_joint_target, grip)
        for _ in range(self.physics_substeps):
            self.controller.apply(self.data, command)
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        puck = self._puck_position()
        pinch = self._pinch_position()
        distance_now = self._pinch_puck_xy_distance()
        distance_progress = self.previous_xy_distance - distance_now
        goal_distance = self._goal_distance_xy(puck)
        goal_distance_progress = self.previous_goal_distance - goal_distance
        self.previous_goal_distance = goal_distance
        overlap_event = self._inside_goal(puck) and not self.goal_overlap_rewarded
        xy_alignment_reward = self.xy_progress_weight_per_m * distance_progress
        goal_progress_reward = self.goal_progress_weight_per_m * goal_distance_progress
        goal_overlap_reward = self.goal_overlap_bonus if overlap_event else 0.0
        reward = xy_alignment_reward + goal_progress_reward + goal_overlap_reward
        if overlap_event:
            self.goal_overlap_rewarded = True
        self.previous_xy_distance = distance_now
        self.episode_return += reward
        puck_displacement = float(np.linalg.norm(puck[:2] - self.puck_initial[:2]))
        self.max_puck_displacement_m = max(self.max_puck_displacement_m, puck_displacement)
        self.goal_entry = self.goal_entry or self._inside_goal(puck)

        terminated = False
        truncated = self.step_count >= self.max_episode_steps
        info = {
            "puck_start_y_m": self.puck_y_start,
            "step": self.step_count,
            "time_s": float(self.data.time),
            "pinch_xy": pinch[:2].astype(float).tolist(),
            "puck_xy": puck[:2].astype(float).tolist(),
            "pinch_puck_xy_distance_m": distance_now,
            "xy_distance_progress_m": float(distance_progress),
            "xy_progress_reward": float(reward),
            "xy_alignment_reward": float(xy_alignment_reward),
            "goal_distance_xy_m": float(goal_distance),
            "goal_distance_progress_m": float(goal_distance_progress),
            "goal_progress_reward": float(goal_progress_reward),
            "goal_overlap_reward": float(goal_overlap_reward),
            "puck_goal_overlap": bool(self._inside_goal(puck)),
            "puck_goal_overlap_event": bool(overlap_event),
            "puck_displacement_xy_m": puck_displacement,
            "puck_goal_entry": bool(self.goal_entry),
            "puck_final_xyz": puck.astype(float).tolist(),
            "base_action_joints_rad": base_joint_target.astype(float).tolist(),
            "residual_joint_delta_rad": joint_delta.astype(float).tolist(),
            "residual_requested_delta_rad": requested_delta.astype(float).tolist(),
            "residual_action": residual.astype(float).tolist(),
            "residual_saturated": (np.abs(requested_delta) > self.residual_joint_cap_rad).astype(bool).tolist(),
            "base_gripper_closed": bool(self.base_gripper),
            "base_gripper_score": float(self.last_base_gripper_score),
            "ensemble_candidate_count": self.last_ensemble_candidates,
        }
        if terminated or truncated:
            info["episode_metrics"] = {
                **info,
                "success": bool(self.goal_entry),
                "initial_distance_m": float(self.initial_distance),
                "final_distance_m": float(distance_now),
                "distance_reduction_m": float(self.initial_distance - distance_now),
                "reward": float(self.episode_return),
                "steps": self.step_count,
            }
        obs = self._observe()
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        if getattr(self, "renderer", None) is not None:
            self.renderer.close()
            self.renderer = None

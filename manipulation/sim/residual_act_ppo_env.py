"""Residual PPO environment layered over a frozen visual ACT policy.

ACT predicts the base six-joint position target and gripper decision from the
three RGB cameras. PPO emits a normalized 7D residual: six bounded joint-angle
corrections and one gripper bias. The resulting command is sent through the
existing UR5ePositionController.

Rewards combine continuous distance-progress shaping with one-time event
bonuses. Pickup distance is 3D pinch-point-to-cube-center distance. Placement
distance is planar XY distance to the nearest valid target region and ignores Z.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium import spaces

from sim.act_adapter import CAMERA_NAMES, TemporalActionEnsembler, load_adapter
from sim.position_controller import (
    GripperCommand,
    PositionCommand,
    UR5ePositionController,
)
from sim.run_mujoco import build_model
from sim.scene_objects import COLOR_NAMES, ColoredCube, TABLE_TOP_Z, resolve_color


CUBE_HALF = 0.025
TARGETS = {
    "red": (np.array([-0.63, -0.48]), np.array([0.22, 0.27])),
    "blue": (np.array([-0.63, 0.48]), np.array([0.26, 0.27])),
}
BLACK_CENTER = np.array([0.0, 0.0])
BLACK_SIZE = np.array([0.43, 0.68])
CAMERA_MODEL_NAMES = {
    "front": "observer_overview",
    "side": "observer_side",
    "wrist": "gripper_robot_rgbd",
}
COLORS = ("red", "blue", *(name for name in COLOR_NAMES if name not in ("red", "blue")))


class ResidualACTPPOEnv(gym.Env):
    """Known-state residual-control task with frozen three-view ACT inference."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        grasp_rewards: bool = False,
        seed: int | None = None,
        max_episode_steps: int = 375,
        position_noise_m: float = 0.05,
        colors: Sequence[str] = COLORS,
        act_device: str = "cpu",
        alternate_colors: bool = False,
        color_phase: int = 0,
        control_rate_hz: float = 12.5,
        gripper_lookahead_steps: int = 3,
        residual_joint_scale_rad: float = 0.015,
        residual_joint_multiplier: float = 1.0,
        gripper_override_threshold: float = 0.85,
        gripper_override_steps: int = 2,
        joint_residual_penalty: float = 0.02,
        gripper_residual_penalty: float = 0.015,
        pickup_progress_weight: float = 5.0,
        target_progress_weight: float = 5.0,
        first_contact_bonus: float = 0.25,
        lift_bonus: float = 3.0,
        target_entry_bonus: float = 2.0,
        success_bonus: float = 15.0,
        time_penalty: float = 0.01,
        retry_alignment_rewards: bool = False,
        pregrasp_rewards: bool | None = None,
        pregrasp_hover_m: float = 0.05,
        pregrasp_far_radius_m: float = 1.2,
        pregrasp_near_radius_m: float = 0.05,
        pregrasp_far_weight: float = 0.5,
        pregrasp_near_weight: float = 4.0,
        pregrasp_approach_weight: float = 2.0,
        pregrasp_xy_progress_weight: float = 10.0,
        pregrasp_xy_10cm_bonus_per_m: float = 10.0,
        pregrasp_xy_5cm_bonus_per_m: float = 10.0,
        pregrasp_xy_reward_mode: str = "piecewise",
        pregrasp_xy_exp_extra_weight_per_m: float = 170.0,
        pregrasp_xy_exp_decay_m: float = 0.05,
        grasp_far_radius_m: float = 0.8,
        grasp_near_radius_m: float = 0.04,
        grasp_far_weight: float = 0.25,
        grasp_near_weight: float = 0.75,
        alignment_shaping_discount: float = 0.99,
        alignment_reward_enabled: bool = True,
        grasp_attempt_radius_m: float = 0.10,
        grasp_attempt_timeout_s: float = 0.60,
        stable_grasp_bonus: float = 2.0,
        near_block_toggle_penalty: float = 0.25,
        grasp_loss_penalty: float = 5.0,
        grasp_retention_reward_per_step: float = 0.02,
        regrasp_bonus_per_event: float = 0.5,
        regrasp_bonus_cap: float = 3.0,
        empty_target_entry_penalty: float = 100.0,
        wrong_target_held_entry_penalty: float = 100.0,
    ) -> None:
        super().__init__()
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if not 0 <= position_noise_m <= 0.18:
            raise ValueError("position_noise_m must be in [0, 0.18]")
        if not 0 < control_rate_hz:
            raise ValueError("control_rate_hz must be positive")
        if (gripper_lookahead_steps < 0 or residual_joint_scale_rad <= 0
                or residual_joint_multiplier <= 0):
            raise ValueError("lookahead must be nonnegative and residual scale positive")
        if not 0 < gripper_override_threshold <= 1 or gripper_override_steps < 1:
            raise ValueError("gripper override threshold must be in (0, 1] and steps positive")
        if (joint_residual_penalty < 0 or gripper_residual_penalty < 0
                or near_block_toggle_penalty < 0 or grasp_loss_penalty < 0
                or grasp_retention_reward_per_step < 0
                or regrasp_bonus_per_event < 0 or regrasp_bonus_cap < 0
                or empty_target_entry_penalty < 0
                or wrong_target_held_entry_penalty < 0):
            raise ValueError("residual penalties must be nonnegative")
        if not colors or any(color not in COLORS for color in colors):
            raise ValueError(f"colors must be selected from {COLORS}")

        self.grasp_rewards = grasp_rewards
        self.max_episode_steps = int(max_episode_steps)
        self.position_noise_m = float(position_noise_m)
        self.colors = tuple(colors)
        self.alternate_colors = bool(alternate_colors)
        self.color_phase = int(color_phase)
        self.episode_index = 0
        self.rng = np.random.default_rng(seed)
        self.gripper_lookahead_steps = int(gripper_lookahead_steps)
        self.residual_joint_scale_rad = float(residual_joint_scale_rad)
        self.residual_joint_multiplier = float(residual_joint_multiplier)
        self.gripper_override_threshold = float(gripper_override_threshold)
        self.gripper_override_steps = int(gripper_override_steps)
        self.joint_residual_penalty = float(joint_residual_penalty)
        self.gripper_residual_penalty = float(gripper_residual_penalty)
        self.pickup_progress_weight = float(pickup_progress_weight)
        self.target_progress_weight = float(target_progress_weight)
        self.first_contact_bonus = float(first_contact_bonus)
        self.lift_bonus = float(lift_bonus)
        self.target_entry_bonus = float(target_entry_bonus)
        self.success_bonus = float(success_bonus)
        self.time_penalty = float(time_penalty)
        self.pregrasp_rewards = bool(
            retry_alignment_rewards if pregrasp_rewards is None else pregrasp_rewards
        )
        if self.pregrasp_rewards and not self.grasp_rewards:
            raise ValueError("pregrasp_rewards requires grasp_rewards for lift and bilateral-contact state")
        # Keep the legacy attribute as an alias for callers from older scripts.
        self.retry_alignment_rewards = self.pregrasp_rewards
        self.pregrasp_hover_m = float(pregrasp_hover_m)
        self.pregrasp_far_radius_m = float(pregrasp_far_radius_m)
        self.pregrasp_near_radius_m = float(pregrasp_near_radius_m)
        self.pregrasp_far_weight = float(pregrasp_far_weight)
        self.pregrasp_near_weight = float(pregrasp_near_weight)
        self.pregrasp_approach_weight = float(pregrasp_approach_weight)
        self.pregrasp_xy_progress_weight = float(pregrasp_xy_progress_weight)
        self.pregrasp_xy_10cm_bonus_per_m = float(pregrasp_xy_10cm_bonus_per_m)
        self.pregrasp_xy_5cm_bonus_per_m = float(pregrasp_xy_5cm_bonus_per_m)
        if pregrasp_xy_reward_mode not in {"piecewise", "exponential"}:
            raise ValueError("pregrasp_xy_reward_mode must be piecewise or exponential")
        if pregrasp_xy_exp_extra_weight_per_m < 0 or pregrasp_xy_exp_decay_m <= 0:
            raise ValueError("exponential XY reward parameters are invalid")
        self.pregrasp_xy_reward_mode = pregrasp_xy_reward_mode
        self.pregrasp_xy_exp_extra_weight_per_m = float(pregrasp_xy_exp_extra_weight_per_m)
        self.pregrasp_xy_exp_decay_m = float(pregrasp_xy_exp_decay_m)
        self.grasp_far_radius_m = float(grasp_far_radius_m)
        self.grasp_near_radius_m = float(grasp_near_radius_m)
        self.grasp_far_weight = float(grasp_far_weight)
        self.grasp_near_weight = float(grasp_near_weight)
        self.alignment_shaping_discount = float(alignment_shaping_discount)
        self.alignment_reward_enabled = bool(alignment_reward_enabled)
        self.grasp_attempt_radius_m = float(grasp_attempt_radius_m)
        self.grasp_attempt_timeout_s = float(grasp_attempt_timeout_s)
        self.stable_grasp_bonus = float(stable_grasp_bonus)
        self.near_block_toggle_penalty = float(near_block_toggle_penalty)
        self.grasp_loss_penalty = float(grasp_loss_penalty)
        self.grasp_retention_reward_per_step = float(grasp_retention_reward_per_step)
        self.regrasp_bonus_per_event = float(regrasp_bonus_per_event)
        self.regrasp_bonus_cap = float(regrasp_bonus_cap)
        self.empty_target_entry_penalty = float(empty_target_entry_penalty)
        self.wrong_target_held_entry_penalty = float(wrong_target_held_entry_penalty)
        if (self.pregrasp_near_radius_m <= 0
                or self.pregrasp_near_radius_m > 2 * CUBE_HALF
                or self.pregrasp_far_radius_m <= self.pregrasp_near_radius_m
                or self.grasp_near_radius_m <= 0
                or self.grasp_far_radius_m <= self.grasp_near_radius_m
                or min(self.pregrasp_far_weight, self.pregrasp_near_weight,
                       self.pregrasp_approach_weight,
                       self.pregrasp_xy_progress_weight,
                       self.pregrasp_xy_10cm_bonus_per_m,
                       self.pregrasp_xy_5cm_bonus_per_m,
                       self.grasp_far_weight, self.grasp_near_weight) < 0
                or not 0 < self.alignment_shaping_discount <= 1):
            raise ValueError("Alignment radii, weights, or shaping discount are invalid")

        torch.set_num_threads(1)
        self.act = load_adapter(Path(checkpoint), device=act_device)
        self.act.model.eval()
        self.act.model.requires_grad_(False)

        self.model = build_model((ColoredCube(0.0, 0.0, "red", "residual_cube"),))
        self.data = mujoco.MjData(self.model)
        self.controller = UR5ePositionController(self.model)
        self.renderer = mujoco.Renderer(self.model, height=128, width=128)
        self.camera_ids = {
            name: mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, model_name
            )
            for name, model_name in CAMERA_MODEL_NAMES.items()
        }
        if any(camera_id < 0 for camera_id in self.camera_ids.values()):
            raise RuntimeError("The residual environment requires all three ACT cameras")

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
        self.cube_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "residual_cube_free"
        )
        self.cube_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "residual_cube"
        )
        self.cube_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "residual_cube_geom"
        )
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
        )
        self.table_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "table"
        )
        if min(
            self.home_key_id,
            self.cube_joint_id,
            self.cube_body_id,
            self.cube_geom_id,
            self.ee_site_id,
            self.table_body_id,
        ) < 0 or np.any(self.joint_ids < 0):
            raise RuntimeError("Required UR5e, cube, table, or home names are missing")

        self.qpos_adr = self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_adr = self.model.jnt_dofadr[self.joint_ids].copy()
        self.cube_qpos_adr = int(self.model.jnt_qposadr[self.cube_joint_id])
        self.cube_dof_adr = int(self.model.jnt_dofadr[self.cube_joint_id])
        self.home_q = self.model.key_qpos[self.home_key_id, self.qpos_adr].copy()
        self.physics_substeps = max(
            1, round(1.0 / (control_rate_hz * self.model.opt.timestep))
        )
        self.target_centers = np.stack((TARGETS["red"][0], TARGETS["blue"][0]))
        self.target_sizes = np.stack((TARGETS["red"][1], TARGETS["blue"][1]))

        # Observation combines robot/block proprioception, frozen ACT proposal,
        # gripper scores, target offsets, and an explicit signed pickup error.
        if grasp_rewards:
            self.pad_ids = np.array([[self.model.geom(f"gripper_{side}_pad{i}").id
                                      for i in (1, 2)] for side in ("left", "right")])
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(63 if grasp_rewards else 56,), dtype=np.float32
        )
        # Six joint-target residuals plus a signed gripper-command bias.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self.reset(seed=seed)

    def _cube_center_and_half_extent(self) -> tuple[np.ndarray, np.ndarray]:
        center = self.data.xpos[self.cube_body_id].copy()
        rotation = self.data.xmat[self.cube_body_id].reshape(3, 3)
        half_extent = np.abs(rotation) @ np.full(3, CUBE_HALF)
        return center, half_extent

    def _pinch_position(self) -> np.ndarray:
        local_offset = self.home_site_rotation.T @ np.array([0.0, 0.0, -0.1558])
        return self.data.site_xpos[self.ee_site_id] + self.data.site_xmat[
            self.ee_site_id
        ].reshape(3, 3) @ local_offset

    def _target_names(self) -> tuple[str, ...]:
        if self.target_area == "either":
            return ("red", "blue")
        return (self.target_area,)

    def _target_distance_xy(
        self, cube_xy: np.ndarray, cube_half_xy: np.ndarray
    ) -> float:
        """Distance to nearest valid cube-center region, using XY only."""
        distances = []
        for name in self._target_names():
            center, size = TARGETS[name]
            # Expand the outline by the block footprint so distance becomes
            # zero as soon as the block footprint overlaps a valid target.
            valid_half_size = size / 2 + cube_half_xy
            outside = np.maximum(np.abs(cube_xy - center) - valid_half_size, 0.0)
            distances.append(float(np.linalg.norm(outside)))
        return min(distances)

    @staticmethod
    def _overlaps_rectangle(
        center_xy: np.ndarray,
        half_extent_xy: np.ndarray,
        area_center: np.ndarray,
        area_size: np.ndarray,
    ) -> bool:
        return bool(
            np.all(
                np.abs(center_xy - area_center)
                <= area_size / 2 + half_extent_xy
            )
        )

    def _target_hit(
        self, center_xy: np.ndarray, half_extent_xy: np.ndarray
    ) -> str | None:
        for name in self._target_names():
            area_center, area_size = TARGETS[name]
            if self._overlaps_rectangle(
                center_xy, half_extent_xy, area_center, area_size
            ):
                return name
        return None

    def _observe(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_adr]
        qvel = self.data.qvel[self.dof_adr]
        cube_pos, cube_half = self._cube_center_and_half_extent()
        cube_vel = self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 6]
        pinch = self._pickup_point()
        pinch_error = pinch - cube_pos
        # Resolved RGB is in [0, 1]; centering it gives the policy normalized
        # color channels in [-1, 1] and supports colors outside the old
        # one-hot vocabulary.
        color_rgb_normalized = 2.0 * self.color_rgb - 1.0
        goal_offsets = (self.target_centers - cube_pos[:2]) / 0.7
        target_distance = self._target_distance_xy(cube_pos[:2], cube_half[:2])
        observation = np.concatenate(
            (
                q / np.pi,
                qvel / 4.0,
                [self.gripper_state],
                (cube_pos - np.array([0.0, 0.0, TABLE_TOP_Z + CUBE_HALF]))
                / np.array([0.5, 0.7, 0.4]),
                self.data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7],
                cube_vel[:3] / 1.5,
                cube_vel[3:] / 5.0,
                (pinch - np.array([0.0, 0.0, 1.0])) / 0.8,
                pinch_error / 0.2,
                # Dedicated signed XYZ error gives PPO an unambiguous direction
                # for translating the pinch point toward the block center.
                pinch_error / 0.1,
                self.last_base_action[:6] / np.pi,
                [self.base_gripper_closed],
                color_rgb_normalized,
                goal_offsets.reshape(-1),
                [target_distance],
                [self.last_gripper_scores[0], np.max(self.last_gripper_scores)],
                [
                    float(self.robot_block_contact),
                    float(self.lifted),
                ],
                [float(self.gripper_override_direction)],
                [self.gripper_override_streak / self.gripper_override_steps],
            )
        ).astype(np.float32)
        if self.grasp_rewards:
            observation = np.concatenate((observation, self.force_mean / 50,
                                          [self.gap / 0.1, self.gap_velocity],
                                          self.relative_velocity)).astype(np.float32)
        if observation.shape != self.observation_space.shape:
            raise RuntimeError(f"Expected observation shape {self.observation_space.shape}, got {observation.shape}")
        return observation

    def _capture_act_images(self) -> dict[str, np.ndarray]:
        images: dict[str, np.ndarray] = {}
        for camera_name in CAMERA_NAMES:
            self.renderer.update_scene(
                self.data, camera=self.camera_ids[camera_name]
            )
            images[camera_name] = self.renderer.render().copy()
        self.last_camera_images = images
        return images

    def _base_action(self) -> tuple[np.ndarray, np.ndarray]:
        joint_angles = self.data.qpos[self.qpos_adr].copy()
        chunk = self.act.predict_chunk_continuous(
            self._capture_act_images(), joint_angles, self.gripper_state
        )
        ensembled, _ = self.ensemble.aggregate(chunk)
        lookahead_end = min(self.gripper_lookahead_steps + 1, len(chunk))
        self.last_gripper_scores = np.asarray(
            chunk[:lookahead_end, 6], dtype=np.float32
        )
        close_offsets = np.flatnonzero(self.last_gripper_scores >= 0.5)
        self.base_gripper_closed = bool(len(close_offsets))
        ensembled[6] = float(self.base_gripper_closed)
        self.last_base_action = ensembled.astype(np.float32, copy=True)
        return self.last_base_action, self.last_gripper_scores.copy()

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        reset_options = options or {}
        requested_color = reset_options.get("color")
        requested_rgb = reset_options.get("color_rgb")
        if requested_rgb is not None:
            rgba = resolve_color(requested_rgb)
            self.color = str(requested_color or "custom")
            self.color_rgb = np.asarray(rgba[:3], dtype=np.float32)
            self.model.geom_rgba[self.cube_geom_id] = rgba
        elif requested_color is not None:
            if requested_color not in COLORS:
                raise ValueError(f"Unknown requested color: {requested_color}")
            self.color = requested_color
            rgba = resolve_color(self.color)
            self.color_rgb = np.asarray(rgba[:3], dtype=np.float32)
            self.model.geom_rgba[self.cube_geom_id] = rgba
        elif self.alternate_colors:
            self.color = self.colors[
                (self.color_phase + self.episode_index) % len(self.colors)
            ]
            self.episode_index += 1
            rgba = resolve_color(self.color)
            self.color_rgb = np.asarray(rgba[:3], dtype=np.float32)
            self.model.geom_rgba[self.cube_geom_id] = rgba
        else:
            self.color = self.colors[int(self.rng.integers(0, len(self.colors)))]
            rgba = resolve_color(self.color)
            self.color_rgb = np.asarray(rgba[:3], dtype=np.float32)
            self.model.geom_rgba[self.cube_geom_id] = rgba
        requested_target = reset_options.get("target_area")
        if requested_target is None:
            self.target_area = self.color if self.color in TARGETS else "either"
        elif requested_target in (*TARGETS, "either"):
            self.target_area = requested_target
        else:
            raise ValueError("target_area must be 'red', 'blue', or 'either'")
        requested_start_xy = reset_options.get("start_xy")
        if requested_start_xy is None:
            self.start_xy = self.rng.uniform(
                -self.position_noise_m, self.position_noise_m, size=2
            ).astype(np.float64)
        else:
            self.start_xy = np.asarray(requested_start_xy, dtype=np.float64)
            if self.start_xy.shape != (2,) or not np.all(np.isfinite(self.start_xy)):
                raise ValueError("start_xy must be a finite 2D offset from the black-area center")
        self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = (
            self.start_xy[0], self.start_xy[1], TABLE_TOP_Z + CUBE_HALF
        )
        self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 6] = 0.0
        self.controller.apply(
            self.data, PositionCommand(self.home_q, GripperCommand.OPEN)
        )
        mujoco.mj_forward(self.model, self.data)
        self.home_site_rotation = self.data.site_xmat[
            self.ee_site_id
        ].reshape(3, 3).copy()
        self.ensemble = TemporalActionEnsembler(self.act.model.num_queries, decay=0.01)
        self.step_count = 0
        self.episode_return = 0.0
        self.pickup_progress_return = 0.0
        self.target_progress_return = 0.0
        self.lift_bonus_paid = 0.0
        self.target_entry_bonus_paid = 0.0
        self.contact_bonus_paid = 0.0
        self.success_bonus_paid = 0.0
        self.gripper_state = float(GripperCommand.OPEN)
        self.gripper_override_direction = 0
        self.gripper_override_streak = 0
        self.gripper_override_count = 0
        self.gripper_close_override_count = 0
        self.gripper_open_override_count = 0
        self.joint_residual_cost_return = 0.0
        self.gripper_residual_cost_return = 0.0
        self.last_base_action = np.concatenate(
            (self.home_q.astype(np.float32), np.array([0.0], dtype=np.float32))
        )
        self.base_gripper_closed = False
        self.gripper_switch_count = 0
        self.last_gripper_scores = np.zeros(1, dtype=np.float32)
        self.robot_block_contact = False
        self.robot_table_contact = False
        self.lifted = False
        self.left_black_area = False
        self.entered_target = False
        self.success = False
        self.success_area: str | None = None
        self.lift_height_m = 0.0
        self.contact_counts = {"robot_block": 0, "robot_table": 0}
        self._base_action()
        cube_pos, cube_half = self._cube_center_and_half_extent()
        if self.grasp_rewards:
            self.held = False
            self.ever_held = False
            self.contact_duration = self.loss_duration = self.settle_duration = 0.0
            self.grasp_losses = 0
            self.force_mean = np.zeros(2)
            self.relative_velocity = np.zeros(3)
            self.gap_velocity = 0.0
            self.gap = np.linalg.norm(np.diff(self.data.geom_xpos[self.pad_ids].mean(axis=1), axis=0))
        self.failed_grasp_attempts = 0
        self.grasp_attempt_active = False
        self.grasp_attempt_elapsed = 0.0
        self.empty_target_entry_penalty_paid: set[str] = set()
        self.wrong_target_held_entry_penalty_paid: set[str] = set()
        self.empty_target_entry_penalty_return = 0.0
        self.wrong_target_held_entry_penalty_return = 0.0
        self.pregrasp_progress_return = 0.0
        self.pregrasp_xy_progress_return = 0.0
        self.grasp_approach_progress_return = 0.0
        self.stable_grasp_bonus_return = 0.0
        self.toggle_penalty_return = 0.0
        self.stable_grasp_bonus_paid = False
        self.regrasp_bonus_paid = 0.0
        self.grasp_retention_return = 0.0
        self.grasp_loss_penalty_return = 0.0
        self.pregrasp_alignment_events = 0
        self.pregrasp_alignment_active = False
        self.last_alignment_progress_reward = 0.0
        self.last_alignment_potential = 0.0
        self.last_alignment_distance_m = 0.0
        self.last_alignment_mode = "pregrasp"
        self.last_gripper_was_closed = False
        self._previous_pickup_distance = float(
            np.linalg.norm(self._pickup_point() - cube_pos)
        )
        self._previous_pregrasp_xy_distance = float(
            np.linalg.norm(self._pickup_point()[:2] - cube_pos[:2])
        )
        self._previous_target_distance = self._target_distance_xy(
            cube_pos[:2], cube_half[:2]
        )
        self._previous_alignment_mode = bool(self.gripper_state >= 0.5)
        self._previous_alignment_active = not getattr(self, "held", False)
        (self.last_alignment_distance_m,
         self._previous_alignment_potential) = self._alignment_potential(
             self._previous_alignment_mode
         )
        self.last_alignment_potential = self._previous_alignment_potential
        self.last_alignment_mode = (
            "grasp" if self._previous_alignment_mode else "pregrasp"
        )
        return self._observe(), {
            "color": self.color,
            "color_rgb": self.color_rgb.astype(float).tolist(),
            "target_area": self.target_area,
            "start_xy": self.start_xy.astype(float).tolist(),
        }

    def _pickup_point(self):
        if self.grasp_rewards:
            return self.data.geom_xpos[self.pad_ids].mean(axis=(0, 1))
        return self._pinch_position()

    def _alignment_potential(self, gripper_closed: bool) -> tuple[float, float]:
        """Return distance and nonlinear potential for the current grasp phase."""
        cube_pos, cube_half = self._cube_center_and_half_extent()
        target = cube_pos.copy()
        if gripper_closed:
            far_radius = self.grasp_far_radius_m
            near_radius = self.grasp_near_radius_m
            far_weight = self.grasp_far_weight
            near_weight = self.grasp_near_weight
        else:
            target[2] += cube_half[2] + self.pregrasp_hover_m
            far_radius = self.pregrasp_far_radius_m
            near_radius = self.pregrasp_near_radius_m
            far_weight = self.pregrasp_far_weight
            near_weight = self.pregrasp_near_weight
        distance = float(np.linalg.norm(self._pickup_point() - target))
        far_score = float(np.clip(1.0 - distance / far_radius, 0.0, 1.0))
        near_score = float(np.clip(1.0 - distance / near_radius, 0.0, 1.0))
        potential = far_weight * far_score**2 + near_weight * near_score**2
        if not gripper_closed:
            # Smooth exponential approach potential has a nonzero gradient at
            # long range and rises continuously all the way to the hover pose.
            # The separate near term remains the precise final-alignment target.
            approach_score = float(np.exp(-distance / far_radius))
            potential += self.pregrasp_approach_weight * approach_score
        return distance, float(potential)

    def _grasp_sample(self):
        forces = np.zeros(2)
        table_support = False
        robot_contact = False
        for index, contact in enumerate(self.data.contact):
            if self.cube_geom_id not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == self.cube_geom_id else contact.geom1
            if self.model.geom_bodyid[other] == self.table_body_id:
                table_support = True
            elif self.model.geom_bodyid[other] != 0:
                robot_contact = True
            sides = np.where(self.pad_ids == other)[0]
            if sides.size:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                forces[sides[0]] += wrench[0]
        return forces, table_support, robot_contact

    def _contact_state(self) -> None:
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            body1 = int(self.model.geom_bodyid[int(contact.geom1)])
            body2 = int(self.model.geom_bodyid[int(contact.geom2)])
            if self.cube_body_id in (body1, body2):
                other = body2 if body1 == self.cube_body_id else body1
                if other not in (0, self.table_body_id):
                    self.robot_block_contact = True
                    self.contact_counts["robot_block"] += 1
            elif self.table_body_id in (body1, body2):
                other = body2 if body1 == self.table_body_id else body1
                if other not in (0, self.table_body_id):
                    self.robot_table_contact = True
                    self.contact_counts["robot_table"] += 1

    def step(self, action: np.ndarray):
        policy_action = np.asarray(action, dtype=np.float64)
        if policy_action.shape != (7,) or not np.all(np.isfinite(policy_action)):
            raise ValueError("Residual PPO action must be a finite 7D vector")
        residual = np.clip(policy_action, -1.0, 1.0)
        base_action, _ = self._base_action()
        requested_joint_delta = (
            residual[:6]
            * self.residual_joint_multiplier
            * self.residual_joint_scale_rad
        )
        joint_delta = np.clip(
            requested_joint_delta,
            -self.residual_joint_scale_rad,
            self.residual_joint_scale_rad,
        )
        self.last_policy_action = policy_action.astype(np.float32, copy=True)
        self.last_clipped_residual_action = residual.astype(np.float32, copy=True)
        self.last_requested_joint_delta_rad = requested_joint_delta.astype(np.float32, copy=True)
        self.last_joint_delta_rad = joint_delta.astype(np.float32, copy=True)
        self.last_joint_delta_saturated = (
            np.abs(requested_joint_delta) > self.residual_joint_scale_rad
        )
        joint_target = base_action[:6] + joint_delta
        base_gripper = int(base_action[6] >= 0.5)
        # ACT's chunk lookahead is authoritative unless PPO asks to override
        # it strongly and consistently. Positive residual requests close;
        # negative residual requests open. Neutral PPO outputs pass ACT through.
        override_direction = 0
        if residual[6] >= self.gripper_override_threshold:
            override_direction = 1
        elif residual[6] <= -self.gripper_override_threshold:
            override_direction = -1
        if override_direction == 0:
            self.gripper_override_direction = 0
            self.gripper_override_streak = 0
        elif override_direction == self.gripper_override_direction:
            self.gripper_override_streak = min(
                self.gripper_override_steps,
                self.gripper_override_streak + 1,
            )
        else:
            self.gripper_override_direction = override_direction
            self.gripper_override_streak = 1
        override_ready = self.gripper_override_streak >= self.gripper_override_steps
        override_gripper = (
            1 if self.gripper_override_direction > 0 else 0
        ) if override_ready else None
        final_gripper = base_gripper
        if override_gripper is not None and override_gripper != base_gripper:
            final_gripper = override_gripper
            self.gripper_override_count += 1
            if override_gripper:
                self.gripper_close_override_count += 1
            else:
                self.gripper_open_override_count += 1
        gripper = GripperCommand.CLOSED if final_gripper else GripperCommand.OPEN
        if int(gripper) != int(self.gripper_state):
            self.gripper_switch_count += 1
        self.controller.apply(
            self.data, PositionCommand(joint_target, gripper)
        )
        self.gripper_state = float(gripper)

        contact_before = self.robot_block_contact
        pickup_error_before = float(np.linalg.norm(self._pickup_point() - self._cube_center_and_half_extent()[0]))
        alignment_progress_reward = 0.0
        stable_grasp_reward = 0.0
        regrasp_reward = 0.0
        toggle_cost = 0.0
        grasp_attempt_started_this_step = False
        grasp_attempt_failed_this_step = False
        stable_grasp_this_step = False
        pregrasp_aligned_this_step = False
        empty_target_entry_penalty_step = 0.0
        wrong_target_held_entry_penalty_step = 0.0
        empty_target_entry_targets_this_step: list[str] = []
        wrong_target_held_entry_targets_this_step: list[str] = []
        gripper_closed = bool(gripper == GripperCommand.CLOSED)
        if self.pregrasp_rewards:
            if gripper_closed and not self.grasp_attempt_active and pickup_error_before <= self.grasp_attempt_radius_m and not self.held:
                self.grasp_attempt_active = True
                self.grasp_attempt_elapsed = 0.0
                grasp_attempt_started_this_step = True
            if not gripper_closed and self.last_gripper_was_closed and pickup_error_before <= self.grasp_attempt_radius_m and not self.held:
                toggle_cost = self.near_block_toggle_penalty
            self.last_gripper_was_closed = gripper_closed
        first_lift_this_step = False
        first_target_entry_this_step = False
        success = False
        if self.grasp_rewards:
            losses_before = self.grasp_losses
            relative_before = self._pickup_point() - self.data.geom_xpos[self.cube_geom_id]
            force_sum = np.zeros(2)
            dt = self.model.opt.timestep
        for substep in range(self.physics_substeps):
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1
            self._contact_state()
            if self.robot_block_contact and not contact_before:
                contact_before = True

            cube_pos, cube_half = self._cube_center_and_half_extent()
            cube_bottom = cube_pos[2] - cube_half[2]
            lift_height = max(0.0, cube_bottom - TABLE_TOP_Z)
            self.lift_height_m = max(self.lift_height_m, float(lift_height))
            if not self.lifted and lift_height > 0.012:
                self.lifted = True
                first_lift_this_step = True

            if not self._overlaps_rectangle(
                cube_pos[:2], cube_half[:2], BLACK_CENTER, BLACK_SIZE
            ):
                self.left_black_area = True

            target_hit = self._target_hit(cube_pos[:2], cube_half[:2])
            if not self.entered_target and target_hit is not None:
                self.entered_target = True
                first_target_entry_this_step = True

            # Penalize entering a table target with an empty gripper. If a
            # block has just been released in that same target area, do not
            # mistake the now-open gripper for an empty-handed excursion.
            if self.grasp_rewards and not self.held:
                pinch_xy = self._pickup_point()[:2]
                for target_name, (target_center, target_size) in TARGETS.items():
                    pinch_inside = bool(np.all(
                        np.abs(pinch_xy - target_center) <= target_size / 2
                    ))
                    block_in_target = self._overlaps_rectangle(
                        cube_pos[:2], cube_half[:2], target_center, target_size
                    )
                    if (pinch_inside and not block_in_target
                            and target_name not in self.empty_target_entry_penalty_paid):
                        self.empty_target_entry_penalty_paid.add(target_name)
                        empty_target_entry_targets_this_step.append(target_name)
                        empty_target_entry_penalty_step -= self.empty_target_entry_penalty

            # A carried block entering the non-matching color target is a
            # separate violation, measured by block footprint overlap.
            wrong_target = (
                "blue" if self.color == "red" else
                "red" if self.color == "blue" else None
            )
            if (self.grasp_rewards and self.held and wrong_target is not None
                    and wrong_target not in self.wrong_target_held_entry_penalty_paid):
                wrong_center, wrong_size = TARGETS[wrong_target]
                pinch_inside_wrong_target = bool(np.all(
                    np.abs(self._pickup_point()[:2] - wrong_center) <= wrong_size / 2
                ))
                block_inside_wrong_target = self._overlaps_rectangle(
                    cube_pos[:2], cube_half[:2], wrong_center, wrong_size
                )
                if pinch_inside_wrong_target or block_inside_wrong_target:
                    self.wrong_target_held_entry_penalty_paid.add(wrong_target)
                    wrong_target_held_entry_targets_this_step.append(wrong_target)
                    wrong_target_held_entry_penalty_step -= self.wrong_target_held_entry_penalty
            placed = target_hit is not None and cube_bottom <= TABLE_TOP_Z + 0.010
            if self.grasp_rewards:
                forces, supported, touching = self._grasp_sample()
                force_sum += forces
                bilateral = np.min(forces) > 0.05
                self.contact_duration = self.contact_duration + dt if bilateral else 0.0
                self.loss_duration = 0.0 if bilateral else self.loss_duration + dt
                if self.contact_duration >= 0.04 and not self.held:
                    had_held_before = self.ever_held
                    self.held = self.ever_held = True
                    stable_grasp_this_step = True
                    if self.pregrasp_rewards and not self.stable_grasp_bonus_paid:
                        stable_grasp_reward = self.stable_grasp_bonus
                        self.stable_grasp_bonus_paid = True
                    elif (self.pregrasp_rewards and had_held_before
                          and self.grasp_losses > 0
                          and self.regrasp_bonus_paid < self.regrasp_bonus_cap):
                        regrasp_reward = min(
                            self.regrasp_bonus_per_event,
                            self.regrasp_bonus_cap - self.regrasp_bonus_paid,
                        )
                        self.regrasp_bonus_paid += regrasp_reward
                    self.grasp_attempt_active = False
                if self.held and self.loss_duration >= 0.02:
                    self.held = False
                    self.grasp_losses += int(target_hit is None)
                velocity = self.data.qvel[self.cube_dof_adr:self.cube_dof_adr + 6]
                pickup_confirmed = (
                    self.lifted and self.ever_held
                    if self.pregrasp_rewards else self.ever_held
                )
                settled = (pickup_confirmed and target_hit is not None and supported
                           and not touching and gripper == GripperCommand.OPEN
                           and np.linalg.norm(velocity[:3]) < 0.02
                           and np.linalg.norm(velocity[3:]) < 0.25)
                self.settle_duration = self.settle_duration + dt if settled else 0.0
            if self.pregrasp_rewards and self.grasp_attempt_active:
                self.grasp_attempt_elapsed += dt
                current_error = float(np.linalg.norm(self._pickup_point() - self._cube_center_and_half_extent()[0]))
                failed = (not gripper_closed or current_error > self.grasp_attempt_radius_m
                          or self.grasp_attempt_elapsed >= self.grasp_attempt_timeout_s)
                if failed and not self.held:
                    self.failed_grasp_attempts += 1
                    grasp_attempt_failed_this_step = True
                    self.grasp_attempt_active = False
                    self.grasp_attempt_elapsed = 0.0
                placed = self.settle_duration >= 0.2
            if placed:
                success = True
                self.success = True
                self.success_area = target_hit
                break

        cube_pos, cube_half = self._cube_center_and_half_extent()
        if self.grasp_rewards:
            elapsed = (substep + 1) * dt
            gap = np.linalg.norm(np.diff(self.data.geom_xpos[self.pad_ids].mean(axis=1), axis=0))
            self.gap_velocity = (gap - self.gap) / elapsed
            self.gap = gap
            self.relative_velocity = (relative_before - (self._pickup_point() - cube_pos)) / elapsed
            self.force_mean = force_sum / (substep + 1)
        pickup_distance = float(np.linalg.norm(self._pickup_point() - cube_pos))
        # This placement potential is deliberately planar: object height never
        # enters the block-to-target distance term.
        target_distance = self._target_distance_xy(cube_pos[:2], cube_half[:2])
        # The approach potential should guide the gripper into a grasp, then
        # get out of the way once the block is lifted so it cannot oppose the
        # transport/place phase.
        pickup_progress = (
            0.0 if self.pregrasp_rewards else (
                self._previous_pickup_distance - pickup_distance
                if ((not self.held and target_hit is None) if self.grasp_rewards else not self.lifted)
                else 0.0
            )
        )
        target_progress = self._previous_target_distance - target_distance
        if self.pregrasp_rewards and not (self.lifted and self.ever_held and self.held):
            target_progress = 0.0
        self._previous_pickup_distance = pickup_distance
        self._previous_target_distance = target_distance

        alignment_mode_closed = bool(self.gripper_state >= 0.5)
        alignment_distance, alignment_potential = self._alignment_potential(
            alignment_mode_closed
        )
        alignment_mode = "grasp" if alignment_mode_closed else "pregrasp"
        alignment_shaping_active = self.pregrasp_rewards and not self.held
        if alignment_shaping_active:
            if (alignment_mode_closed != self._previous_alignment_mode
                    or not self._previous_alignment_active):
                # Changing phase resets the potential baseline, so closing to
                # descend or opening to retry never incurs an artificial jump.
                alignment_progress_reward = 0.0
            else:
                alignment_progress_reward = (
                    self.alignment_shaping_discount * alignment_potential
                    - self._previous_alignment_potential
                )
        if not self.alignment_reward_enabled:
            alignment_progress_reward = 0.0
        self._previous_alignment_mode = alignment_mode_closed
        self._previous_alignment_active = alignment_shaping_active
        self._previous_alignment_potential = alignment_potential
        self.last_alignment_progress_reward = alignment_progress_reward
        self.last_alignment_potential = alignment_potential
        self.last_alignment_distance_m = alignment_distance
        self.last_alignment_mode = alignment_mode
        alignment_score = (
            alignment_potential
            / max(1e-8, (self.pregrasp_far_weight + self.pregrasp_near_weight
                         if not alignment_mode_closed
                         else self.grasp_far_weight + self.grasp_near_weight))
        )
        if (alignment_shaping_active and not alignment_mode_closed
                and alignment_distance <= self.pregrasp_near_radius_m):
            if not self.pregrasp_alignment_active:
                self.pregrasp_alignment_events += 1
                pregrasp_aligned_this_step = True
            self.pregrasp_alignment_active = True
        else:
            self.pregrasp_alignment_active = False

        contact_bonus = 0.0
        if self.robot_block_contact and self.contact_bonus_paid == 0.0:
            contact_bonus = self.first_contact_bonus
            self.contact_bonus_paid = contact_bonus
        lift_bonus = (
            self.lift_bonus
            if first_lift_this_step and (not self.pregrasp_rewards or self.ever_held)
            else 0.0
        )
        if self.pregrasp_rewards:
            target_hit_now = self._target_hit(cube_pos[:2], cube_half[:2])
            target_entry_bonus = (
                self.target_entry_bonus
                if self.lifted and self.ever_held and target_hit_now is not None
                and self.target_entry_bonus_paid == 0.0
                else 0.0
            )
        else:
            target_entry_bonus = (
                self.target_entry_bonus if first_target_entry_this_step else 0.0
            )
        success_bonus = self.success_bonus if success else 0.0
        pregrasp_xy_distance = float(np.linalg.norm(
            self._pickup_point()[:2] - cube_pos[:2]
        ))
        xy_error_before = self._previous_pregrasp_xy_distance
        xy_progress_active = self.pregrasp_rewards and not self.held
        xy_base_reward = (
            self.pregrasp_xy_progress_weight * (xy_error_before - pregrasp_xy_distance)
            if xy_progress_active else 0.0
        )
        xy_10cm_bonus = (
            self.pregrasp_xy_10cm_bonus_per_m
            * (min(xy_error_before, 0.10) - min(pregrasp_xy_distance, 0.10))
            if xy_progress_active else 0.0
        )
        xy_5cm_bonus = (
            self.pregrasp_xy_5cm_bonus_per_m
            * (min(xy_error_before, 0.05) - min(pregrasp_xy_distance, 0.05))
            if xy_progress_active else 0.0
        )
        xy_exponential_bonus = 0.0
        if xy_progress_active and self.pregrasp_xy_reward_mode == "exponential":
            # Integrate the distance-dependent marginal weight so the signed
            # progress reward remains path-independent in XY distance.
            xy_exponential_bonus = (
                self.pregrasp_xy_exp_extra_weight_per_m * self.pregrasp_xy_exp_decay_m
                * (math.exp(-pregrasp_xy_distance / self.pregrasp_xy_exp_decay_m)
                   - math.exp(-xy_error_before / self.pregrasp_xy_exp_decay_m))
            )
            xy_10cm_bonus = 0.0
            xy_5cm_bonus = 0.0
        self._previous_pregrasp_xy_distance = pregrasp_xy_distance
        reward_pregrasp_xy = xy_base_reward + xy_10cm_bonus + xy_5cm_bonus + xy_exponential_bonus
        reward_pickup = self.pickup_progress_weight * pickup_progress
        reward_target = self.target_progress_weight * target_progress
        held_retention_reward = (
            self.grasp_retention_reward_per_step
            if self.pregrasp_rewards and self.held and self.lifted
            and self._target_hit(cube_pos[:2], cube_half[:2]) is None
            else 0.0
        )
        grasp_loss_penalty_step = (
            self.grasp_loss_penalty * (self.grasp_losses - losses_before)
            if self.grasp_rewards else 0.0
        )
        joint_residual_cost = self.joint_residual_penalty * float(
            np.sum(np.square(residual[:6]))
        )
        gripper_residual_cost = self.gripper_residual_penalty * float(
            residual[6] ** 2
        )
        reward = (
            reward_pickup
            + reward_target
            + contact_bonus
            + lift_bonus
            + target_entry_bonus
            + success_bonus
            + alignment_progress_reward
            + reward_pregrasp_xy
            + stable_grasp_reward
            + regrasp_reward
            + held_retention_reward
            - joint_residual_cost
            - gripper_residual_cost
            - toggle_cost
            - grasp_loss_penalty_step
            + empty_target_entry_penalty_step
            + wrong_target_held_entry_penalty_step
            - self.time_penalty
        )
        self.pickup_progress_return += reward_pickup
        self.target_progress_return += reward_target
        self.lift_bonus_paid += lift_bonus
        self.target_entry_bonus_paid += target_entry_bonus
        self.success_bonus_paid += success_bonus
        self.joint_residual_cost_return += joint_residual_cost
        self.gripper_residual_cost_return += gripper_residual_cost
        self.pregrasp_progress_return += (
            alignment_progress_reward if not alignment_mode_closed else 0.0
        )
        self.pregrasp_xy_progress_return += reward_pregrasp_xy
        self.grasp_approach_progress_return += (
            alignment_progress_reward if alignment_mode_closed else 0.0
        )
        self.stable_grasp_bonus_return += stable_grasp_reward
        self.grasp_retention_return += held_retention_reward
        self.grasp_loss_penalty_return += grasp_loss_penalty_step
        self.empty_target_entry_penalty_return -= empty_target_entry_penalty_step
        self.wrong_target_held_entry_penalty_return -= wrong_target_held_entry_penalty_step
        self.toggle_penalty_return += toggle_cost
        self.episode_return += reward

        terminated = bool(success)
        truncated = self.step_count >= self.max_episode_steps * self.physics_substeps and not terminated
        info = {
            "color": self.color,
            "success": bool(success),
            "success_area": self.success_area,
            "lifted": bool(self.lifted),
            "left_black_area": bool(self.left_black_area),
            "entered_target": bool(self.entered_target),
            "robot_block_contact": bool(self.robot_block_contact),
            "robot_table_contact": bool(self.robot_table_contact),
            "premature_grasp_losses": self.grasp_losses if self.grasp_rewards else None,
            "failed_grasp_attempts": int(self.failed_grasp_attempts),
            "grasp_attempt_started": bool(grasp_attempt_started_this_step),
            "grasp_attempt_failed": bool(grasp_attempt_failed_this_step),
            "grasp_attempt_active": bool(self.grasp_attempt_active),
            "stable_grasp_event": bool(stable_grasp_this_step),
            "pregrasp_aligned_event": bool(pregrasp_aligned_this_step),
            "pregrasp_alignment_events": int(self.pregrasp_alignment_events),
            "pregrasp_alignment_active": bool(self.pregrasp_alignment_active),
            "alignment_mode": alignment_mode,
            "alignment_distance_m": float(alignment_distance),
            "alignment_potential": float(alignment_potential),
            "alignment_score": float(alignment_score),
            "alignment_progress_reward": float(alignment_progress_reward),
            "pregrasp_xy_distance_m": float(pregrasp_xy_distance),
            "pregrasp_xy_progress_reward": float(reward_pregrasp_xy),
            "pregrasp_xy_base_reward": float(xy_base_reward),
            "pregrasp_xy_10cm_bonus": float(xy_10cm_bonus),
            "pregrasp_xy_5cm_bonus": float(xy_5cm_bonus),
            "pregrasp_xy_exponential_bonus": float(xy_exponential_bonus),
            "pickup_progress_reward": float(reward_pickup),
            "target_progress_reward": float(reward_target),
            "contact_bonus_step": float(contact_bonus),
            "lift_bonus_step": float(lift_bonus),
            "target_entry_bonus_step": float(target_entry_bonus),
            "success_bonus_step": float(success_bonus),
            "joint_residual_cost_step": float(joint_residual_cost),
            "gripper_residual_cost_step": float(gripper_residual_cost),
            "pregrasp_progress_return": float(self.pregrasp_progress_return),
            "grasp_approach_progress_return": float(self.grasp_approach_progress_return),
            "failed_attempt_penalty": 0.0,
            "empty_target_entry_penalty_step": float(empty_target_entry_penalty_step),
            "empty_target_entry_penalty_return": float(self.empty_target_entry_penalty_return),
            "empty_target_entry_targets_this_step": empty_target_entry_targets_this_step,
            "wrong_target_held_entry_penalty_step": float(wrong_target_held_entry_penalty_step),
            "wrong_target_held_entry_penalty_return": float(self.wrong_target_held_entry_penalty_return),
            "wrong_target_held_entry_targets_this_step": wrong_target_held_entry_targets_this_step,
            "empty_target_entry_penalty_events": len(self.empty_target_entry_penalty_paid),
            "wrong_target_held_entry_penalty_events": len(self.wrong_target_held_entry_penalty_paid),
            "stable_grasp_bonus": float(self.stable_grasp_bonus_return),
            "regrasp_bonus_step": float(regrasp_reward),
            "regrasp_bonus_paid": float(self.regrasp_bonus_paid),
            "grasp_retention_reward_step": float(held_retention_reward),
            "grasp_retention_reward_return": float(self.grasp_retention_return),
            "grasp_loss_penalty_step": float(grasp_loss_penalty_step),
            "grasp_loss_penalty_return": float(self.grasp_loss_penalty_return),
            "grasp_loss_penalty_per_event": float(self.grasp_loss_penalty),
            "near_block_toggle_penalty_per_event": float(self.near_block_toggle_penalty),
            "near_block_toggle_penalty_step": float(toggle_cost),
            "near_block_toggle_penalty": float(self.toggle_penalty_return),
            "pregrasp_xy_progress_return": float(self.pregrasp_xy_progress_return),
            "held": bool(self.held) if self.grasp_rewards else False,
            "ever_held": bool(self.ever_held) if self.grasp_rewards else False,
            "base_gripper_closed": bool(self.base_gripper_closed),
            "applied_gripper_closed": bool(self.gripper_state >= 0.5),
            "gripper_override_direction": int(self.gripper_override_direction),
            "gripper_override_streak": int(self.gripper_override_streak),
            "held": bool(self.held) if self.grasp_rewards else False,
            "ever_held": bool(self.ever_held) if self.grasp_rewards else False,
            "base_gripper_closed": bool(self.base_gripper_closed),
            "applied_gripper_closed": bool(self.gripper_state >= 0.5),
            "gripper_override_direction": int(self.gripper_override_direction),
            "gripper_override_streak": int(self.gripper_override_streak),
            "episode_steps": int(np.ceil(self.step_count / self.physics_substeps)),
            "start_xy": self.start_xy.astype(float).tolist(),
            "final_xy": cube_pos[:2].astype(float).tolist(),
            "lift_height_m": float(self.lift_height_m),
            "final_pickup_distance_m": pickup_distance,
            "final_target_distance_xy_m": target_distance,
            "block_displacement_m": float(np.linalg.norm(cube_pos[:2] - self.start_xy)),
            "robot_block_contact_count": int(self.contact_counts["robot_block"]),
            "robot_table_contact_count": int(self.contact_counts["robot_table"]),
            "gripper_switch_count": int(self.gripper_switch_count),
            "gripper_override_count": int(self.gripper_override_count),
            "gripper_close_override_count": int(self.gripper_close_override_count),
            "gripper_open_override_count": int(self.gripper_open_override_count),
            "pickup_progress_return": float(self.pickup_progress_return),
            "target_progress_return": float(self.target_progress_return),
            "empty_target_entry_penalty_events": len(self.empty_target_entry_penalty_paid),
            "empty_target_entry_penalty_return": float(self.empty_target_entry_penalty_return),
            "wrong_target_held_entry_penalty_events": len(self.wrong_target_held_entry_penalty_paid),
            "wrong_target_held_entry_penalty_return": float(self.wrong_target_held_entry_penalty_return),
            "contact_bonus": float(self.contact_bonus_paid),
            "lift_bonus": float(self.lift_bonus_paid),
            "target_entry_bonus": float(self.target_entry_bonus_paid),
            "success_bonus": float(self.success_bonus_paid),
            "joint_residual_cost": float(self.joint_residual_cost_return),
            "gripper_residual_cost": float(self.gripper_residual_cost_return),
        }
        if terminated or truncated:
            info["episode_metrics"] = info.copy()
            info["episode_metrics"]["reward"] = float(self.episode_return)
        return self._observe(), float(reward), terminated, truncated, info

    def close(self) -> None:
        if getattr(self, "renderer", None) is not None:
            self.renderer.close()
            self.renderer = None

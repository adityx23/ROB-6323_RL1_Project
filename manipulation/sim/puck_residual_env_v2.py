"""Next-version frozen ACT plus PPO residual environment for puck launching."""

from __future__ import annotations

from pathlib import Path

from sim.puck_residual_env import PuckResidualEnv, PUCK_HALF_HEIGHT
import mujoco
import numpy as np


PUCK_RADIUS_M = 0.045
PICK_Z_PROGRESS_WEIGHT_PER_M = 20.0
PUCK_ROBOT_CONTACT_BONUS = 10.0


class PuckResidualEnvV2(PuckResidualEnv):
    """Adds gated vertical pick progress and one-time puck contact reward."""

    def __init__(
        self,
        *,
        pick_z_progress_weight_per_m: float = PICK_Z_PROGRESS_WEIGHT_PER_M,
        puck_robot_contact_bonus: float = PUCK_ROBOT_CONTACT_BONUS,
        **kwargs,
    ) -> None:
        if pick_z_progress_weight_per_m < 0 or puck_robot_contact_bonus < 0:
            raise ValueError("New reward weights must be nonnegative")
        self.pick_z_progress_weight_per_m = float(pick_z_progress_weight_per_m)
        self.puck_robot_contact_bonus = float(puck_robot_contact_bonus)
        super().__init__(**kwargs)
        self.puck_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "puck_geom"
        )
        if self.puck_geom_id < 0:
            raise RuntimeError("Puck scene is missing puck_geom")
        non_robot_bodies = {"world", "puck", "table", "puck_goal_marker"}
        self.robot_geom_ids = {
            geom_id for geom_id in range(self.model.ngeom)
            if geom_id != self.puck_geom_id
            and (mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY,
                int(self.model.geom_bodyid[geom_id]),
            ) or "") not in non_robot_bodies
        }

    def reset(self, *, seed: int | None = None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        pinch = self._pinch_position()
        puck = self._puck_position()
        target_pick_z = float(puck[2] + PUCK_HALF_HEIGHT)
        self.previous_pick_z_error = abs(float(pinch[2]) - target_pick_z)
        self.puck_robot_contact_seen = False
        self.puck_robot_contact_bonus_paid = False
        self.minimum_pick_z_error_m = float(self.previous_pick_z_error)
        self.episode_pick_z_reward = 0.0
        self.episode_contact_reward = 0.0
        self.episode_xy_alignment_reward = 0.0
        self.episode_goal_progress_reward = 0.0
        self.episode_goal_overlap_reward = 0.0
        # Z progress starts only once the pinch XY point is inside puck bounds.
        self._pinch_inside_puck_xy = bool(
            np.linalg.norm(pinch[:2] - puck[:2]) <= PUCK_RADIUS_M
        )
        return obs, info

    def _robot_puck_contact_now(self) -> bool:
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.puck_geom_id in pair and bool(pair.intersection(self.robot_geom_ids)):
                return True
        return False

    def step(self, action: np.ndarray):
        obs, base_reward, terminated, truncated, info = super().step(action)
        pinch = self._pinch_position()
        puck = self._puck_position()
        inside_xy = bool(np.linalg.norm(pinch[:2] - puck[:2]) <= PUCK_RADIUS_M)
        pick_z_error = abs(float(pinch[2]) - float(puck[2] + PUCK_HALF_HEIGHT))
        # Signed reduction in vertical distance to the puck's top surface,
        # enabled only while the pinch point is in the puck XY footprint.
        z_progress = (
            self.previous_pick_z_error - pick_z_error
            if inside_xy and self._pinch_inside_puck_xy else 0.0
        )
        z_reward = self.pick_z_progress_weight_per_m * z_progress
        self.previous_pick_z_error = pick_z_error
        self._pinch_inside_puck_xy = inside_xy
        if inside_xy:
            self.minimum_pick_z_error_m = min(self.minimum_pick_z_error_m, pick_z_error)
        contact_now = self._robot_puck_contact_now()
        contact_event = contact_now and not self.puck_robot_contact_seen
        self.puck_robot_contact_seen = self.puck_robot_contact_seen or contact_now
        contact_reward = (
            self.puck_robot_contact_bonus
            if contact_event and not self.puck_robot_contact_bonus_paid else 0.0
        )
        if contact_reward:
            self.puck_robot_contact_bonus_paid = True
        self.episode_pick_z_reward += z_reward
        self.episode_contact_reward += contact_reward
        self.episode_xy_alignment_reward += float(info["xy_alignment_reward"])
        self.episode_goal_progress_reward += float(info["goal_progress_reward"])
        self.episode_goal_overlap_reward += float(info["goal_overlap_reward"])
        reward = float(base_reward + z_reward + contact_reward)
        self.episode_return += z_reward + contact_reward
        info.update({
            "pinch_inside_puck_xy_bounds": inside_xy,
            "pinch_z_m": float(pinch[2]),
            "pick_z_error_to_puck_top_m": float(pick_z_error),
            "pick_z_progress_m": float(z_progress),
            "pick_z_progress_reward": float(z_reward),
            "robot_puck_contact": bool(contact_now),
            "robot_puck_contact_event": bool(contact_event),
            "robot_puck_contact_reward": float(contact_reward),
        })
        if terminated or truncated:
            metrics = info["episode_metrics"]
            metrics.update({
                "reward": float(self.episode_return),
                "xy_alignment_reward_total": float(self.episode_xy_alignment_reward),
                "goal_progress_reward_total": float(self.episode_goal_progress_reward),
                "goal_overlap_reward_total": float(self.episode_goal_overlap_reward),
                "pick_z_progress_reward_total": float(self.episode_pick_z_reward),
                "puck_robot_contact_reward_total": float(self.episode_contact_reward),
                "puck_robot_contact_seen": bool(self.puck_robot_contact_seen),
                "minimum_pick_z_error_inside_puck_m": float(self.minimum_pick_z_error_m),
            })
        return obs, reward, terminated, truncated, info

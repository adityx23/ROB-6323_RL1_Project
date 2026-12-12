"""Joint action spaces for OCBench arms (UR5e + Robotiq, 6 arm joints + gripper opening).

OCBench's native action is a *relative* normalized joint action a in [-1, 1]^7:
    arm target      = clip(q_arm + a[:6] * scale[:6], arm_low, arm_high)      (radians, -> actuator ctrl)
    gripper target  = clip(g + a[6] * scale[6], 0, 1)                          (g = gripper opening in [0, 1])
with scale = BlockEnv._joint_action_delta (action_delta_scale = 1 for the non-lite tasks).

The project's policies use *absolute* targets [arm target (6), gripper target (1)]; relabel_episode_abs converts a
recorded relative action sequence to those, given the measured joints q = [q_arm (6), g (1)] before each action.
"""

from __future__ import annotations

import dataclasses

import numpy as np

# ocbench.envs.manipulation_env.ManipulationEnv._joint_action_delta with action_delta_scale = 1.0
OCB_JOINT_SCALE = np.array([0.18, 0.18, 0.18, 0.36, 0.36, 0.36, 0.12], dtype=np.float64)


@dataclasses.dataclass
class JointSpace:
    scale: np.ndarray  # (7,) per-dim scale of the normalized relative action
    arm_low: np.ndarray  # (6,) arm actuator ctrlrange
    arm_high: np.ndarray  # (6,)

    @classmethod
    def from_adapter(cls, adapter) -> "JointSpace":
        env = adapter.env
        cpu = env.cpu_env
        rng = getattr(env, "_arm_ctrlrange", None)
        if rng is None:  # model not built yet
            rng = cpu.model.actuator_ctrlrange[cpu._arm_actuator_ids]
        return cls(scale=np.asarray(cpu._joint_action_delta, np.float64).copy(),
                   arm_low=np.asarray(rng[:, 0], np.float64).copy(), arm_high=np.asarray(rng[:, 1], np.float64).copy())

    def rel_to_abs(self, actions_rel: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, 7) normalized relative actions + (T, 7) measured [q_arm, g] -> (T, 7) absolute targets and a (T,)
        bool mask of rows where a target was clipped (joint limit or gripper range)."""
        a = np.clip(np.asarray(actions_rel, np.float64), -1.0, 1.0) * self.scale
        q = np.asarray(q, np.float64)
        raw_arm = q[:, :6] + a[:, :6]
        arm = np.clip(raw_arm, self.arm_low, self.arm_high)
        raw_g = q[:, 6] + a[:, 6]
        g = np.clip(raw_g, 0.0, 1.0)
        clipped = np.any(arm != raw_arm, axis=1) | (g != raw_g)
        return np.concatenate([arm, g[:, None]], axis=1), clipped

    def abs_to_rel(self, targets: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Inverse of rel_to_abs (up to clipping): absolute targets -> normalized relative actions in [-1, 1]."""
        d = np.asarray(targets, np.float64) - np.asarray(q, np.float64)[:, :7]
        return np.clip(d / self.scale, -1.0, 1.0)


def relabel_episode_abs(js: JointSpace, actions_rel: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relative actions of one episode -> absolute joint targets. q[t] = measured [q_arm, g] before action t."""
    actions_rel = np.asarray(actions_rel)
    q = np.asarray(q)[: len(actions_rel)]
    return js.rel_to_abs(actions_rel, q)

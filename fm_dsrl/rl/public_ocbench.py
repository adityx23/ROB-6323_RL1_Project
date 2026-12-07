"""OCBench 1.0.2 MJWarp interface for the colored stacking rollout loop."""

import time

import numpy as np
import ocbench


def scale_box(box, coverage):
    center = (box[0] + box[1]) / 2
    return center + coverage * (box - center)


class PublicOCBench:
    def __init__(self, task, num_envs):
        # Keep the visual task's camera configuration. Render only at decisions.
        self.env = ocbench.make(f"visual-{task}-v0", nworld=num_envs, ob_type="states")
        self.render_seconds = 0.0

    def reset(self, *, seeds):
        self.render_seconds = 0.0
        self.state, self._last_arrays = self.env.reset(seeds=seeds)

    def observe(self, *, render):
        # OCBench appends privileged cube state after the 19 robot features.
        obs = {"proprio": self.state[:, :19]}
        if render:
            start = time.perf_counter()
            obs["images"] = self.env.get_pixel_observation()
            self.render_seconds += time.perf_counter() - start
        return obs

    def measured_q(self):
        cpu = self.env.cpu_env
        qpos = self._last_arrays["qpos"]
        # Match OCBench's raw reference before clipping the commanded opening.
        opening = qpos[:, [cpu._gripper_opening_joint_id]] / 0.8
        return np.concatenate((qpos[:, cpu._arm_joint_ids], opening), axis=1)

    def step(self, target, *, absolute):
        if not absolute or target.shape != (self.env.nworld, 7) or not np.isfinite(target).all():
            raise ValueError("Expected one finite absolute seven-axis target per world")
        # Recompute the tracking error on every control tick while holding a row.
        action = self.env.cpu_env.normalize_action(target - self.measured_q())
        result = self.env.step(action)
        self.state, self._last_arrays = result[0], result[-1]
        return result

"""Visual block-stacking evaluation using the original OCBench MJWarp backend.

Copied unchanged from branch ma9911 (diverse/upstream_ocbench.py, Mudit, commit 21067ed).
"""
import numpy as np


def scale_box(bounds, factor):
    center = bounds.mean(axis=0)
    return center + (bounds - center) * factor


class BlockAdapter:
    def __init__(self, task, *, num_envs, visual, seed):
        import ocbench

        if task != "block-double-task2" or not visual:
            raise ValueError("The upstream rollout adapter supports visual block-double-task2")
        name = f"visual-{task}-v0"
        self.max_episode_steps = ocbench.parse_env_spec(name)[3]
        # Keep the visual spec's camera order, sizes and appearance. Request state
        # on physics steps and render explicitly only when the policy needs a row.
        self.env = ocbench.make(name, nworld=num_envs, ob_type="states")
        # OCBench's side camera is already part of the block scene. Append it
        # only to the backend's pixel-render list; policy observations below
        # continue to receive the original front/side/wrist image ordering.
        self._perception_side_camera = "side"
        self.steps = 0

    def reset(self, *, seeds):
        self.env.reset(seeds=seeds)
        self.steps = 0
        self._last_arrays = self.env._get_arrays()

    def observe(self, *, render):
        info = self.env.compute_ob_info(self._last_arrays)
        state = self.env.compute_state_observation(info)
        obs = {"proprio": state[:, :19].astype(np.float32)}
        if render:
            obs["images"] = self.env.get_pixel_observation(arrays=self._last_arrays)
        return obs

    def observe_perception_side(self, rgb_by_world=None):
        """Render a dedicated side view for auxiliary perception only."""
        images = []
        for world_id in range(self.env.nworld):
            self.env.copy_world_to_cpu_env(world_id, arrays=self._last_arrays)
            cpu = self.env.cpu_env
            # copy_world_to_cpu_env restores state, not per-episode geom colors.
            # Reapply the same two colors used for the policy's front/wrist view.
            if rgb_by_world is not None:
                for cube_id, color in enumerate(rgb_by_world[world_id]):
                    cpu._cube_colors[cube_id, :3] = color
                    cpu._cube_success_colors[cube_id, :3] = color
                    for geom_id in cpu._cube_geom_ids_list[cube_id]:
                        cpu._model.geom(geom_id).rgba[:3] = color
                    for geom_id in cpu._cube_target_geom_ids_list[cube_id]:
                        cpu._model.geom(geom_id).rgba[:3] = color
            images.append(cpu.render(camera=self._perception_side_camera))
        return np.stack(images)

    def measured_q(self):
        qpos = self._last_arrays["qpos"]
        arm = qpos[:, self.env._arm_joint_ids]
        gripper = qpos[:, [self.env._gripper_opening_joint_id]] / 0.8
        return np.concatenate([arm, gripper], axis=1)

    def step(self, target, *, absolute):
        if not absolute:
            raise ValueError("Expected absolute arm and gripper targets")
        delta = self.env.cpu_env._joint_action_delta
        action = np.clip((target - self.measured_q()) / delta, -1, 1)
        if not np.isfinite(action).all():
            raise ValueError("Policy produced a non-finite action")
        obs, reward, term, trunc, info = self.env.step(action)
        self._last_arrays = self.env._get_arrays()
        self.steps += 1
        return obs, reward, term, trunc | (self.steps >= self.max_episode_steps), info

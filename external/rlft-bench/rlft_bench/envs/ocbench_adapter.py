"""Batched OCBench (MuJoCo Warp) environment with the interface ROB-6323 scripts use.

    ad = OCBenchAdapter("block-double-task2", num_envs=N, visual=True, seed=0)
    ad.reset(seeds=np.arange(N, dtype=np.uint32))
    obs = ad.observe(render=True)          # {"images": (N, 3 cams, H, W, 3) uint8 [front, side, wrist],
                                           #  "proprio": (N, 19), "state": (N, full state obs)}
    q = ad.measured_q()                    # (N, 7): 6 arm joints + gripper opening in [0, 1]
    _, rew, term, trunc, info = ad.step(targets, absolute=True)   # targets (N, 7) absolute joint targets
    ad.env, ad.env.cpu_env                 # the ocbench BlockMjWarpEnv and its CPU BlockEnv (rendering copy)
    ad._last_arrays                        # the latest env._get_arrays() result (refreshed on every call)

One `step` is one OCBench control step (control_timestep 0.02 s = 50 Hz for the non-lite tasks). With
absolute=True the targets go straight to the actuators (arm ctrl = clip(target, ctrlrange), gripper ctrl =
255 * clip(target, 0, 1)), exactly what OCBench's relative action produces for target = q + a * delta, so a demo
relabelled with rlft_bench.actions.spaces.relabel_episode_abs replays bit-for-bit. With absolute=False the action is
OCBench's normalized relative action. Episodes end on success (terminate_at_success), on failure / unhealthy state,
and are truncated after max_episode_steps control steps since the last reset (the task's limit by default).

Images are rendered on the CPU MuJoCo copy, one world at a time (OCBench's own path); the env is built with
ob_type="states" so nothing is rendered unless observe(render=True) asks for it.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from rlft_bench.data.episodes import PROPRIO_DIM


@dataclasses.dataclass
class SimState:
    arrays: dict  # "data.qpos", "data.qvel", "data.ctrl", "data.mocap_pos", "data.mocap_quat": (nworld, ...)
    t: int


def env_name(task: str, visual: bool) -> str:
    task = task.removesuffix("-v0")
    return f"visual-{task}-v0" if visual else f"{task}-v0"


class OCBenchAdapter:
    def __init__(self, task: str, num_envs: int = 1, visual: bool = False, seed: int = 0,
                 max_episode_steps: int | None = None, use_cuda_graph: bool = True):
        import ocbench
        from ocbench.mjwarp import make_env

        self.task, self.num_envs, self.visual, self.seed = task, int(num_envs), bool(visual), int(seed)
        self.name = env_name(task, visual)
        family, backend, kwargs, max_steps = ocbench.parse_env_spec(self.name)
        if backend != "mjwarp":
            raise ValueError(f"{self.name}: OCBenchAdapter needs an MJWarp task (no '-cpu-')")
        kwargs = dict(kwargs, ob_type="states", visualize_info=False, use_cuda_graph=use_cuda_graph)
        self.family = family
        self.env = make_env(family, kwargs, self.num_envs)
        self.max_episode_steps = int(max_episode_steps or max_steps)
        self._last_arrays = None
        self.t = 0

        # Keep a handle on the newest arrays: callers read ad._last_arrays after any env._get_arrays() call.
        orig_get_arrays = self.env._get_arrays

        def _get_arrays():
            arrays = orig_get_arrays()
            self._last_arrays = arrays
            return arrays

        self.env._get_arrays = _get_arrays
        # Build the MJWarp model/data now (JointSpace.from_adapter, get_sim_state need it).
        self.reset(seeds=self._seeds(self.seed))

    # ------------------------------------------------------------------ helpers
    def _seeds(self, seed: int) -> np.ndarray:
        return np.random.SeedSequence(int(seed)).generate_state(self.num_envs, dtype=np.uint32)

    @property
    def _wp(self):
        return self.env._wp

    @property
    def _device(self):
        return self.env.data.qpos.device

    @property
    def cpu_env(self):
        return self.env.cpu_env

    # ------------------------------------------------------------------ episodes
    def reset(self, seeds=None, seed: int | None = None):
        """Reset all worlds. seeds: (num_envs,) uint32 per-world reset seeds (OCBench's reset sampling)."""
        if seeds is None:
            seeds = self._seeds(self.seed if seed is None else seed)
        seeds = np.asarray(seeds, dtype=np.uint32)
        self.env.reset(seeds=seeds)
        self.t = 0
        self.env._get_arrays()
        return self.observe(render=False)

    def observe(self, render: bool = False) -> dict:
        env = self.env
        arrays = env._get_arrays()
        ob_info = env.compute_ob_info(arrays)
        state = env.compute_state_observation(ob_info).astype(np.float32)
        out = {"proprio": state[:, :PROPRIO_DIM].copy(), "state": state}
        if render:
            # attribute lookup on purpose: callers may monkeypatch env.get_pixel_observation (per-world colors)
            out["images"] = np.asarray(env.get_pixel_observation(arrays=arrays))
        return out

    def measured_q(self) -> np.ndarray:
        """(N, 7) measured [arm joints (rad), gripper opening in [0, 1]] (what absolute targets are relative to)."""
        env = self.env
        qpos = (self._last_arrays or env._get_arrays())["qpos"]
        arm = qpos[:, env._arm_joint_ids]
        g = np.clip(qpos[:, env._gripper_opening_joint_id] / 0.8, 0.0, 1.0)
        return np.concatenate([arm, g[:, None]], axis=1).astype(np.float32)

    def _set_absolute_control(self, targets: np.ndarray, arrays: dict):
        env = self.env
        targets = np.asarray(targets, np.float32)
        if targets.shape == (7,):
            targets = np.broadcast_to(targets, (self.num_envs, 7))
        if targets.shape != (self.num_envs, 7):
            raise ValueError(f"expected ({self.num_envs}, 7) absolute targets, got {targets.shape}")
        ctrl = arrays["ctrl"].copy()
        lo, hi = env._arm_ctrlrange[:, 0], env._arm_ctrlrange[:, 1]
        ctrl[:, env._arm_actuator_ids] = np.clip(targets[:, :6], lo, hi)
        ctrl[:, env._gripper_actuator_ids] = 255.0 * np.clip(targets[:, 6], 0.0, 1.0)[:, None]
        wp = self._wp
        wp.copy(env.data.ctrl, wp.array(ctrl.astype(np.float32), dtype=wp.float32, device=self._device))

    def step(self, action, absolute: bool = False):
        """One control step for every world. Returns (None, reward, terminated, truncated, info); observations are
        not computed here (call observe())."""
        env = self.env
        arrays = env._get_arrays()
        env._prev_qpos = arrays["qpos"].copy()
        env._prev_qvel = arrays["qvel"].copy()
        if absolute:
            self._set_absolute_control(action, arrays)
        else:
            env._set_control(action, arrays, ctrl=arrays["ctrl"].copy())
        env._ensure_step_graph()
        env._run_mjwarp_control_step()
        arrays = env._get_arrays()
        env._post_step(arrays)
        self.t += 1

        finite = np.all(np.isfinite(arrays["qpos"]), axis=1) & np.all(np.isfinite(arrays["qvel"]), axis=1)
        failure = env._failure | ~finite
        healthy = env._healthy & finite
        success = env._success & healthy
        reward = (success & ~failure).astype(np.float32)
        terminated = failure | ~healthy | (bool(env._terminate_at_success) & success)
        truncated = np.full(self.num_envs, self.t >= self.max_episode_steps)
        info = {"success": success.copy(), "failure": failure.copy(), "healthy": healthy.copy(), "t": self.t}
        return None, reward, terminated, truncated, info

    # ------------------------------------------------------------------ sim state
    def get_sim_state(self) -> SimState:
        a = self.env._get_arrays()
        return SimState(arrays={f"data.{k}": a[k].copy() for k in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat")},
                        t=self.t)

    def set_sim_state(self, state: SimState, world_ids=None):
        """Write the given worlds' rows of `state` into the simulator (all worlds if world_ids is None)."""
        env, wp = self.env, self._wp
        cur = env._get_arrays()
        ids = np.arange(self.num_envs) if world_ids is None else np.asarray(world_ids)
        for key in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat"):
            full = state.arrays.get(f"data.{key}")
            if full is None:
                continue
            new = cur[key].copy()
            new[ids] = np.asarray(full)[ids]
            dst = getattr(env.data, key)
            wp.copy(dst, wp.array(new.astype(cur[key].dtype), dtype=dst.dtype, device=self._device))
        env._mjw.forward(env._model, env.data)
        env._mjw.rne_postconstraint(env._model, env.data)
        arrays = env._get_arrays()
        env._prev_qpos = arrays["qpos"].copy()
        env._prev_qvel = arrays["qvel"].copy()
        env._post_step(arrays)
        self.t = state.t

    def close(self):
        self.env.close()

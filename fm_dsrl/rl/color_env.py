"""Vectorized colored cube-stacking env for RL (OCBench block-double-task2 through rlft-bench's OCBenchAdapter).

Same scene, colors, prompts and start-state coverage as the diverse demos (diverse/gen_colored.py) and the
color eval (diverse/eval_colored.py). One `reset` starts a batch of N episodes, each with its own (top, bottom)
color pair, prompt and seed. One `step(chunk)` executes the first C rows of an absolute (N, H, 7) joint-target chunk
per world, each row held HOLD=5 control steps (the demo interval), exactly the eval protocol. Worlds that finished
hold their joints. Reward is sparse: 1 on the step the stack succeeds with the prompted cube on top, else 0. An
episode ends on that success (or a wrong-order stack, reward 0) or at max_steps control steps (2500, the standard
limit).
Dense progress (for reward shaping, rl/PLAN.md v4): phi in [0, 1] per world at each decision boundary,
    phi = 0.4 * l + 0.6 * l * n,  l = clip(top-cube rise / 5 cm, 0, 1),  n = clip(1 - xy dist(top, bottom) / 15 cm, 0, 1)
i.e. lifting the prompted top cube, then carrying it over the bottom cube (the stages of diverse/analyze_failures.py);
lifting the wrong cube earns nothing. info["phi"] is phi after the step, env.phi the current value, info["max_phi"]
the episode maximum.

    env = ColoredStackEnv(num_envs=64)
    obs = env.reset(seeds, pairs)           # list of per-world policy inputs (front, wrist, state, prompt)
    obs, rew, done, info = env.step(chunk)  # chunk: (N, H, 7) absolute targets from Pi05RL.to_robot
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np

PROJ = os.environ.get("PROJ", str(pathlib.Path(__file__).resolve().parents[1]))
if sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")
sys.path.insert(0, os.path.join(PROJ, "diverse"))
from gen_colored import load_rules  # noqa: E402
from eval_colored import OOD_COLORS  # noqa: E402

TASK = "block-double-task2"
HOLD = 5
LIFT_FULL, NEAR_FAR = 0.05, 0.15  # m: progress() saturates the lift at 5 cm; "over" fades in from 15 cm xy


class ColoredStackEnv:
    def __init__(self, num_envs: int, coverage: float = 1.3, max_steps: int = 2500, rows_per_step: int = 5,
                 seed: int = 0, hold: int = HOLD, backend: str = "rlft"):
        import cv2

        if backend == "public":
            from public_ocbench import PublicOCBench, scale_box

            self.ad = PublicOCBench(TASK, num_envs)
        elif backend == "rlft":
            from rlft_bench.data.regenerate import _scale_box as scale_box
            from rlft_bench.envs.ocbench_adapter import OCBenchAdapter

            self.ad = OCBenchAdapter(TASK, num_envs=num_envs, visual=True, seed=seed)
            self.ad.max_episode_steps = max_steps
        else:
            raise ValueError(f"Unknown OCBench backend: {backend}")
        self.backend = backend

        self._resize = lambda x: cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA)
        self.n, self.C, self.max_steps, self.hold = num_envs, rows_per_step, max_steps, hold
        self.rules, self.train_pairs = load_rules()
        self.rgb = dict(self.rules["colors"], **OOD_COLORS)
        env, cpu = self.ad.env, self.ad.env.cpu_env
        self._env, self._cpu = env, cpu
        if coverage != 1.0:
            for name in ("_arm_sampling_bounds", "_object_sampling_bounds", "_target_sampling_bounds"):
                if hasattr(cpu, name):
                    box = getattr(cpu, name)
                    ws = cpu._workspace_bounds[:, : box.shape[1]]
                    setattr(cpu, name, np.clip(scale_box(box, coverage), ws[0], ws[1]))
        cpu._cube_colors = cpu._cube_colors.copy()
        cpu._cube_success_colors = cpu._cube_success_colors.copy()
        self.world_rgb = np.zeros((num_envs, 2, 3))
        env.get_pixel_observation = self._pixels
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ rendering with per-world colors
    def _paint(self, colors):
        cpu = self._cpu
        for i, c in enumerate(colors):
            cpu._cube_colors[i, :3] = c
            cpu._cube_success_colors[i, :3] = c
            for gid in cpu._cube_geom_ids_list[i]:
                cpu._model.geom(gid).rgba[:3] = c
            for gid in cpu._cube_target_geom_ids_list[i]:
                cpu._model.geom(gid).rgba[:3] = c

    def _pixels(self, world_ids=None, *, arrays=None):
        env = self._env
        world_ids = range(env._nworld) if world_ids is None else world_ids
        arrays = env._get_arrays() if arrays is None else arrays
        images = []
        for w in world_ids:
            env.copy_world_to_cpu_env(w, arrays=arrays)
            self._paint(self.world_rgb[w])
            images.append(self._cpu.get_pixel_observation())
        return np.stack(images)

    # ------------------------------------------------------------------ episodes
    def sample_pairs(self, n=None):
        n = self.n if n is None else n
        return [self.train_pairs[i] for i in self.rng.integers(len(self.train_pairs), size=n)]

    def reset(self, seeds=None, pairs=None, top_idx=None):
        n = self.n
        seeds = self.rng.integers(0, 2**31 - 1, size=n) if seeds is None else np.asarray(seeds)
        pairs = self.sample_pairs() if pairs is None else pairs
        self.top_idx = self.rng.integers(2, size=n) if top_idx is None else np.asarray(top_idx)
        self.pairs, self.seeds = list(pairs), np.asarray(seeds, np.uint32)
        self.prompts = [self.rules["prompt"].format(top=t, bottom=b) for t, b in pairs]
        for w, (t, b) in enumerate(pairs):
            cols = [self.rgb[t], self.rgb[b]]
            self.world_rgb[w] = cols if self.top_idx[w] == 0 else cols[::-1]
        self.ad.reset(seeds=self.seeds)
        self.live = np.ones(n, bool)
        self.success = np.zeros(n, bool)
        self.stacked = np.zeros(n, bool)
        self.length = np.zeros(n, np.int64)
        self.t = 0
        if self.backend == "rlft":
            self._env._get_arrays()  # refresh ad._last_arrays for the new episodes
        self.addrs = [int(x) for x in self._env._object_qpos_addrs]
        self.z0 = self._cubes()[0][:, 2].copy()
        self.phi = self.progress()
        self.max_phi = self.phi.copy()
        return self.observe()

    def cube_poses(self):
        """Simulator xyz (metres) and wxyz quaternion, ordered by requested top then bottom."""
        qp = np.asarray(self.ad._last_arrays["qpos"])
        poses = np.stack([qp[:, addr:addr + 7] for addr in self.addrs], axis=1)
        roles = np.stack((self.top_idx, 1 - self.top_idx), axis=1)
        return poses[np.arange(self.n)[:, None], roles].astype(np.float32)

    def _cubes(self):
        poses = self.cube_poses()
        return poses[:, 0, :3], poses[:, 1, :3]

    def progress(self):
        top, bot = self._cubes()
        lift = np.clip((top[:, 2] - self.z0) / LIFT_FULL, 0.0, 1.0)
        near = np.clip(1.0 - np.linalg.norm(top[:, :2] - bot[:, :2], axis=1) / NEAR_FAR, 0.0, 1.0)
        return (0.4 * lift + 0.6 * lift * near).astype(np.float32)

    def observe(self):
        obs = self.ad.observe(render=True)
        imgs, prop = obs["images"], obs["proprio"]
        return [{"observation/front": self._resize(imgs[i, 0]), "observation/wrist": self._resize(imgs[i, 2]),
                 "observation/state": prop[i].astype(np.float32), "prompt": self.prompts[i]} for i in range(self.n)]

    def step(self, chunk):
        """Execute the first C rows of each world's (H, 7) chunk. Returns obs, reward (N,), done (N,), info."""
        n = self.n
        reward = np.zeros(n, np.float32)
        was_live = self.live.copy()
        target = np.zeros((n, 7), np.float32)
        for r in range(self.C):
            target[:] = chunk[:, r]
            q = self.ad.measured_q()
            target[~self.live] = q[~self.live, :7]
            for _ in range(self.hold):
                _, _, term, trunc, info = self.ad.step(target, absolute=True)
                succ = np.asarray(info.get("success", np.zeros(n, bool)), bool) & self.live
                if succ.any():
                    z = self.ad._last_arrays["qpos"][:, [a + 2 for a in self.addrs]]
                    for i in np.where(succ)[0]:
                        self.stacked[i] = True
                        ok = int(np.argmax(z[i])) == self.top_idx[i]
                        self.success[i] = ok
                        reward[i] = float(ok)
                self.length += self.live
                self.live &= ~(np.asarray(term, bool) | np.asarray(trunc, bool) | succ)
                self.t += 1
                if not self.live.any() or self.t >= self.max_steps:
                    break
            if not self.live.any() or self.t >= self.max_steps:
                break
        if self.t >= self.max_steps:
            self.live[:] = False
        done = was_live & ~self.live
        self.phi = np.where(was_live, self.progress(), self.phi)
        self.max_phi = np.maximum(self.max_phi, self.phi)
        info = dict(success=self.success.copy(), stacked=self.stacked.copy(), length=self.length.copy(),
                    was_live=was_live, phi=self.phi.copy(), max_phi=self.max_phi.copy())
        return (self.observe() if self.live.any() else None), reward, done, info

"""Vectorized colored cube-stacking env for RL (OCBench block-double-task2 through upstream_ocbench.BlockAdapter).

Copied from branch ma9911 (rl/color_env.py, Mudit, commit 21067ed: upstream OCBench adapter + event logging);
only the PROJ default path changed. rl/color_env.py (rlft-bench adapter) is what the pi0.5 methods use.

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

PROJ = os.environ.get("PROJ", str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.join(PROJ, "diverse"))
from gen_colored import load_rules  # noqa: E402
from eval_colored import OOD_COLORS  # noqa: E402
from upstream_ocbench import BlockAdapter as OCBenchAdapter, scale_box as _scale_box  # noqa: E402

TASK = "block-double-task2"
HOLD = 5
LIFT_FULL, NEAR_FAR = 0.05, 0.15  # m: progress() saturates the lift at 5 cm; "over" fades in from 15 cm xy
# Per-episode grip diagnostics (env.diag, maxima over the live control steps; gripper 0 = open, 1 = closed):
#   grip_cmd_max          largest gripper target sent (after any gripper_filter)
#   grip_cmd_contact_max  largest gripper target sent while the right pad pushes on something (> CONTACT_N)
#   grip_meas_max         largest measured closure (right_driver_joint / 0.8, the proprio scale)
#   pad_force_max         largest right-pad external force norm, N
#   lift_max              largest rise of either cube above its start height, m
#   contact_steps         control steps with right-pad force > CONTACT_N
#   grip_meas_lift        largest measured closure while a cube is lifted >= 2 cm and the pad pushes on something
#                         (the closure of a real grasp; 0 if nothing was lifted)
DIAG_KEYS = ("grip_cmd_max", "grip_cmd_contact_max", "grip_meas_max", "pad_force_max", "lift_max", "contact_steps",
             "grip_meas_lift")
CONTACT_N = 1.0


class ColoredStackEnv:
    def __init__(self, num_envs: int, coverage: float = 1.3, max_steps: int = 2500, rows_per_step: int = 5,
                 seed: int = 0, hold: int = HOLD):
        import cv2

        self._resize = lambda x: cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA)
        self.n, self.C, self.max_steps, self.hold = num_envs, rows_per_step, max_steps, hold
        self.rules, self.train_pairs = load_rules()
        self.rgb = dict(self.rules["colors"], **OOD_COLORS)
        self.ad = OCBenchAdapter(TASK, num_envs=num_envs, visual=True, seed=seed)
        self.ad.max_episode_steps = max_steps
        env, cpu = self.ad.env, self.ad.env.cpu_env
        self._env, self._cpu = env, cpu
        if coverage != 1.0:
            for name in ("_arm_sampling_bounds", "_object_sampling_bounds", "_target_sampling_bounds"):
                if hasattr(cpu, name):
                    box = getattr(cpu, name)
                    ws = cpu._workspace_bounds[:, : box.shape[1]]
                    setattr(cpu, name, np.clip(_scale_box(box, coverage), ws[0], ws[1]))
        cpu._cube_colors = cpu._cube_colors.copy()
        cpu._cube_success_colors = cpu._cube_success_colors.copy()
        self.world_rgb = np.zeros((num_envs, 2, 3))
        env.get_pixel_observation = self._pixels
        # The upstream Warp adapter caches object qpos addresses only on reset,
        # after it compiles the CPU MuJoCo model.
        self.addrs = None
        self.rng = np.random.default_rng(seed)
        self.event_logging = False
        self.last_events = []
        self.episode_id = np.arange(num_envs, dtype=np.int64)
        self._reset_count = 0
        self._lifted = np.zeros((num_envs, 2), dtype=bool)
        self._contact_active = np.zeros((num_envs, 2), dtype=bool)
        # Inference-time gripper control (rl/act_residual/evaluate.py --gripper-close): called once per chunk row as
        # filter(commanded (N,), measured (N,)) -> gripper targets (N,); may keep per-world state (reset(n)).
        self.gripper_filter = None
        # Further per-row filters (rl/act_residual/grasp_help.py --regrasp / --assist), applied in order after
        # gripper_filter: filter(env, target (N, 7), measured (N, 7)) -> target; reset(n) on each episode batch.
        self.row_filters = []
        self.diag = None  # per-episode grip diagnostics, see _update_diag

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
        if self._reset_count:
            self.episode_id += n
        self._reset_count += 1
        seeds = self.rng.integers(0, 2**31 - 1, size=n) if seeds is None else np.asarray(seeds)
        pairs = self.sample_pairs() if pairs is None else pairs
        self.top_idx = self.rng.integers(2, size=n) if top_idx is None else np.asarray(top_idx)
        self.pairs, self.seeds = list(pairs), np.asarray(seeds, np.uint32)
        self.prompts = [self.rules["prompt"].format(top=t, bottom=b) for t, b in pairs]
        for w, (t, b) in enumerate(pairs):
            cols = [self.rgb[t], self.rgb[b]]
            self.world_rgb[w] = cols if self.top_idx[w] == 0 else cols[::-1]
        self.ad.reset(seeds=self.seeds)
        addrs = getattr(self._env, "_object_qpos_addrs", None)
        if addrs is None:
            raise RuntimeError("OCBench did not initialize object qpos addresses during reset")
        self.addrs = [int(x) for x in addrs]
        self.live = np.ones(n, bool)
        self.success = np.zeros(n, bool)
        self.stacked = np.zeros(n, bool)
        self.length = np.zeros(n, np.int64)
        self.t = 0
        self._env._get_arrays()  # refresh ad._last_arrays for the new episodes
        self.z0 = self._cubes()[0][:, 2].copy()
        self._cube_z0 = np.stack([self.ad._last_arrays["qpos"][:, addr + 2] for addr in self.addrs], axis=1).copy()
        self._lifted[:] = False
        self._contact_active[:] = False
        self.diag = {k: np.zeros(n, np.float32) for k in DIAG_KEYS}
        self._cmd = np.zeros(n, np.float32)
        if self.gripper_filter is not None and hasattr(self.gripper_filter, "reset"):
            self.gripper_filter.reset(n)
        for f in self.row_filters:
            f.reset(n)
        self.last_events = []
        if self.event_logging:
            self._prepare_event_geom_ids()
        self.phi = self.progress()
        self.max_phi = self.phi.copy()
        return self.observe()

    def _prepare_event_geom_ids(self):
        """Resolve exact gripper-pad contact ids after OCBench compiles/reset the CPU scene."""
        cpu = self._cpu
        names = ("ur5e/robotiq/right_pad1", "ur5e/robotiq/right_pad2",
                 "ur5e/robotiq/left_pad1", "ur5e/robotiq/left_pad2")
        self._pad_geom_ids = set()
        for name in names:
            try:
                self._pad_geom_ids.add(int(cpu.model.geom(name).id))
            except (KeyError, AttributeError):
                continue

    def _cubes(self):
        """(top xyz, bottom xyz) per world, top = the cube the prompt names as the top one."""
        qp = np.asarray(self.ad._last_arrays["qpos"])
        top = np.stack([qp[i, self.addrs[self.top_idx[i]]:self.addrs[self.top_idx[i]] + 3] for i in range(self.n)])
        bot = np.stack([qp[i, self.addrs[1 - self.top_idx[i]]:self.addrs[1 - self.top_idx[i]] + 3] for i in range(self.n)])
        return top, bot

    def cube_rise(self):
        """(N, 2) current rise of each cube above its start height, m (cube order as self.addrs)."""
        qp = np.asarray(self.ad._last_arrays["qpos"])
        return np.stack([qp[:, a + 2] for a in self.addrs], axis=1) - self._cube_z0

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
        self.last_events = []
        reward = np.zeros(n, np.float32)
        was_live = self.live.copy()
        target = np.zeros((n, 7), np.float32)
        for r in range(self.C):
            target[:] = chunk[:, r]
            q = self.ad.measured_q()
            target[~self.live] = q[~self.live, :7]
            if self.gripper_filter is not None:
                target[:, 6] = np.where(self.live, self.gripper_filter(target[:, 6].copy(), q[:, 6]), target[:, 6])
            for f in self.row_filters:
                target[:] = np.where(self.live[:, None], f(self, target.copy(), q), target)
            self._cmd[:] = target[:, 6]
            for _ in range(self.hold):
                _, _, term, trunc, info = self.ad.step(target, absolute=True)
                self._update_diag()
                if self.event_logging:
                    self._log_physics_events()
                succ = np.asarray(info.get("success", np.zeros(n, bool)), bool) & self.live
                if succ.any():
                    z = self.ad._last_arrays["qpos"][:, [a + 2 for a in self.addrs]]
                    for i in np.where(succ)[0]:
                        self.stacked[i] = True
                        ok = int(np.argmax(z[i])) == self.top_idx[i]
                        self.success[i] = ok
                        reward[i] = float(ok)
                        self.last_events.append({
                            "event": "stack_detected", "episode": int(self.episode_id[i]), "world": int(i),
                            "control_step": int(self.length[i] + 1), "top_color": self.pairs[i][0],
                            "bottom_color": self.pairs[i][1], "success": bool(ok),
                            "cube_z_m": z[i].astype(float).round(5).tolist(),
                        })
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

    def _update_diag(self):
        """Fold the control step just taken into env.diag (vectorized over worlds; live worlds only)."""
        arrays, live, d = self.ad._last_arrays, self.live, self.diag
        qp = arrays["qpos"]
        pad = np.linalg.norm(arrays["cfrc_ext"][:, self._env._right_pad_body_id], axis=1)
        meas = qp[:, self._env._gripper_opening_joint_id] / 0.8
        lift = np.max(np.stack([qp[:, a + 2] for a in self.addrs], axis=1) - self._cube_z0, axis=1)
        touching = live & (pad > CONTACT_N)
        for key, value, mask in (("grip_cmd_max", self._cmd, live), ("grip_cmd_contact_max", self._cmd, touching),
                                 ("grip_meas_max", meas, live), ("pad_force_max", pad, live),
                                 ("lift_max", lift, live), ("grip_meas_lift", meas, touching & (lift >= 0.02))):
            d[key] = np.where(mask, np.maximum(d[key], value), d[key])
        d["contact_steps"] += touching

    def _log_physics_events(self):
        """Record rising-edge pad contacts and first 2 cm cube lifts each control step."""
        arrays = self.ad._last_arrays
        qp = arrays["qpos"]
        xyz = np.stack([qp[:, addr:addr + 3] for addr in self.addrs], axis=1)
        ee_xyz = arrays["site_xpos"][:, self._env._pinch_site_id]
        pad_force = np.linalg.norm(arrays["cfrc_ext"][:, self._env._right_pad_body_id], axis=1)
        for world in np.where(self.live)[0]:
            self._env.copy_world_to_cpu_env(int(world), arrays=arrays)
            data = self._cpu.data
            contact_now = np.zeros(2, dtype=bool)
            for ci in range(data.ncon):
                contact = data.contact[ci]
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 not in self._pad_geom_ids and g2 not in self._pad_geom_ids:
                    continue
                for cube, geom_ids in enumerate(self._cpu._cube_geom_ids_list):
                    if g1 in geom_ids or g2 in geom_ids:
                        contact_now[cube] = True
            for cube in range(2):
                color = self.pairs[world][0] if cube == self.top_idx[world] else self.pairs[world][1]
                if contact_now[cube] and not self._contact_active[world, cube]:
                    self.last_events.append({
                        "event": "gripper_cube_contact", "episode": int(self.episode_id[world]),
                        "world": int(world), "control_step": int(self.length[world] + 1),
                        "cube_index": cube, "color": color,
                        "block_xyz_m": xyz[world, cube].astype(float).round(5).tolist(),
                        "ee_xyz_m": ee_xyz[world].astype(float).round(5).tolist(),
                        "pad_force_norm": float(pad_force[world]),
                    })
                lifted = xyz[world, cube, 2] >= self._cube_z0[world, cube] + 0.02
                if lifted and not self._lifted[world, cube]:
                    self.last_events.append({
                        "event": "block_lifted_2cm", "episode": int(self.episode_id[world]),
                        "world": int(world), "control_step": int(self.length[world] + 1),
                        "cube_index": cube, "color": color,
                        "block_xyz_m": xyz[world, cube].astype(float).round(5).tolist(),
                        "ee_xyz_m": ee_xyz[world].astype(float).round(5).tolist(),
                        "lift_m": round(float(xyz[world, cube, 2] - self._cube_z0[world, cube]), 5),
                    })
                self._lifted[world, cube] |= lifted
            self._contact_active[world] = contact_now

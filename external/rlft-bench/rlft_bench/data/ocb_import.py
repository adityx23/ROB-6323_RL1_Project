"""Load regenerated OCBench parts (scripts/gen_data.py regen / OCBench streaming collector output) per episode.

    ep = load_ocb(["data/ocbench/regen/visual-block-double-task2-v0/i5/train-p000.npz"], "block-double-task2",
                  successful_only=True, max_episodes=200)
    ep.num_episodes, ep.obs_interval, ep.images.shape
    d = ep.episode(0)
        d["length"]       T control steps
        d["actions_rel"]  (T, 7) OCBench normalized relative joint actions (as executed)
        d["q"]            (T + 1, 7) measured [arm joints, gripper opening] before each action (+ the last again)
        d["qpos"], d["qvel"]  (T, nq), (T, nv) sim state before each action
        d["obs_t"]        (n_obs,) control step of every stored image: 0, i, 2i, ..., and T (the final frame)
        d["images"]       (n_obs, n_cams, H, W, 3) uint8, cameras [front, side, wrist]
        d["state"]        (n_obs, 19) proprio at those steps (OCBench's state-observation layout)
        d["success"], d["meta"]   success flag and the generator's per-episode metadata (if the -metadata.pkl exists)

Proprio is recomputed on the CPU MuJoCo model from the stored qpos/qvel (visual parts do not store state
observations): joints, joint velocities, pinch-site pose and gripper opening are exact; the gripper-contact feature
uses the actuator controls rebuilt from the previous action, so it can differ slightly from the value the GPU sim
saw. The final frame (t = T) has no stored state; it reuses the last row (exporters skip t >= T anyway).
"""

from __future__ import annotations

import os
import pickle
import zipfile

import numpy as np

from rlft_bench.data.episodes import GRIPPER_SCALER, PROPRIO_DIM, XYZ_CENTER, XYZ_SCALER


def _cpu_env(task: str):
    import gymnasium
    import ocbench  # noqa: F401  (registers the envs)

    family, rest = task.removesuffix("-v0").split("-", 1)
    env = gymnasium.make(f"{family}-cpu-{rest}-v0", ob_type="states").unwrapped
    env.reset(seed=0)
    return env


class _Proprio:
    """Recompute the 19-d proprio and the [q_arm, g] vector from raw sim state on the CPU model."""

    def __init__(self, task: str):
        import mujoco

        self.mj = mujoco
        self.env = _cpu_env(task)
        e = self.env
        self.model, self.data = e._model, e._data
        self.arm = np.asarray(e._arm_joint_ids)
        self.grip = int(e._gripper_opening_joint_id)
        self.arm_act = np.asarray(e._arm_actuator_ids)
        self.grip_act = np.asarray(e._gripper_actuator_ids)
        self.ctrlrange = self.model.actuator_ctrlrange[self.arm_act]
        self.delta = np.asarray(e._joint_action_delta, np.float64)
        self.pinch = int(e._pinch_site_id)
        self.pad = self.model.body("ur5e/robotiq/right_pad").id

    def q(self, qpos: np.ndarray) -> np.ndarray:
        return np.concatenate([qpos[:, self.arm], np.clip(qpos[:, [self.grip]] / 0.8, 0, 1)], axis=1)

    def ctrl_from_prev(self, qpos_prev, action_prev):
        a = np.clip(action_prev, -1, 1) * self.delta
        ctrl = np.zeros(self.model.nu)
        ctrl[self.arm_act] = np.clip(qpos_prev[self.arm] + a[:6], self.ctrlrange[:, 0], self.ctrlrange[:, 1])
        ctrl[self.grip_act] = 255.0 * np.clip(qpos_prev[self.grip] / 0.8 + a[6], 0, 1)
        return ctrl

    def proprio(self, qpos, qvel, ctrl) -> np.ndarray:
        mj, d = self.mj, self.data
        d.qpos[:] = qpos[: self.model.nq]
        d.qvel[:] = qvel[: self.model.nv]
        d.ctrl[:] = ctrl
        mj.mj_forward(self.model, d)
        mj.mj_rnePostConstraint(self.model, d)
        pos = d.site_xpos[self.pinch]
        xmat = d.site_xmat[self.pinch].reshape(3, 3)
        yaw = np.arctan2(xmat[1, 0], xmat[0, 0])
        g = np.clip(qpos[self.grip] / 0.8, 0, 1)
        contact = np.clip(np.linalg.norm(d.cfrc_ext[self.pad]) / 50, 0, 1)
        return np.concatenate([qpos[self.arm], qvel[self.arm], (pos - XYZ_CENTER) * XYZ_SCALER,
                               [np.cos(yaw), np.sin(yaw), g * GRIPPER_SCALER, contact]]).astype(np.float32)


def _episode_success(meta, rewards, offsets):
    if meta is not None:
        return np.array([bool(e["success"]) for e in meta["episodes"]])
    return np.array([rewards[offsets[i + 1] - 1] > 0 for i in range(len(offsets) - 1)])


class Episodes:
    def __init__(self, task: str):
        self.task = task
        self._parts = []  # (arrays dict, offsets, obs_offsets, meta)
        self._index = []  # (part, episode in part)
        self.obs_interval = None
        self._pp = None

    # ------------------------------------------------------------------ building
    def _add_part(self, path: str, successful_only: bool, max_episodes: int | None):
        from ocbench import get_episode_offsets

        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        interval = int(arrays["observation_interval"])
        if self.obs_interval is None:
            self.obs_interval = interval
        elif interval != self.obs_interval:
            raise ValueError(f"{path}: observation_interval {interval} != {self.obs_interval}")
        offsets, obs_offsets = get_episode_offsets(arrays)
        meta_path = path[: -len(".npz")] + "-metadata.pkl"
        meta = pickle.load(open(meta_path, "rb")) if os.path.exists(meta_path) else None
        success = _episode_success(meta, arrays["rewards"], offsets)
        part = len(self._parts)
        self._parts.append((arrays, offsets, obs_offsets, meta, success))
        for e in range(len(offsets) - 1):
            if max_episodes is not None and len(self._index) >= max_episodes:
                break
            if successful_only and not success[e]:
                continue
            self._index.append((part, e))

    # ------------------------------------------------------------------ access
    @property
    def num_episodes(self) -> int:
        return len(self._index)

    @property
    def images(self) -> np.ndarray:
        """All selected episodes' images concatenated (n_frames, n_cams, H, W, 3). Copies; prefer episode(e)."""
        chunks = []
        for p, e in self._index:
            arrays, _, obs_off, _, _ = self._parts[p]
            chunks.append(arrays["observations"][obs_off[e]: obs_off[e + 1]])
        return np.concatenate(chunks) if chunks else np.zeros((0,), np.uint8)

    def _proprio(self) -> _Proprio:
        if self._pp is None:
            self._pp = _Proprio(self.task)
        return self._pp

    def episode(self, i: int) -> dict:
        p, e = self._index[i]
        arrays, off, obs_off, meta, success = self._parts[p]
        s, t_end = int(off[e]), int(off[e + 1])
        T = t_end - s
        qpos = arrays["qpos"][s:t_end].astype(np.float64)
        qvel = arrays["qvel"][s:t_end].astype(np.float64)
        actions = arrays["actions"][s:t_end].astype(np.float32)
        it = self.obs_interval
        obs_t = np.array(sorted(set(range(0, T + 1, it)) | {T}), dtype=np.int64)
        images = arrays["observations"][obs_off[e]: obs_off[e + 1]]
        if len(images) != len(obs_t):
            raise AssertionError(f"episode {i}: {len(images)} images for {len(obs_t)} scheduled steps")
        pp = self._proprio()
        state = np.zeros((len(obs_t), PROPRIO_DIM), np.float32)
        for j, t in enumerate(obs_t):
            r = min(int(t), T - 1)
            if r == 0:
                ctrl = np.zeros(pp.model.nu)
                ctrl[pp.arm_act] = qpos[0, pp.arm]
                ctrl[pp.grip_act] = 255.0 * np.clip(qpos[0, pp.grip] / 0.8, 0, 1)
            else:
                ctrl = pp.ctrl_from_prev(qpos[r - 1], actions[r - 1])
            state[j] = pp.proprio(qpos[r], qvel[r], ctrl)
        q = pp.q(qpos)
        q = np.concatenate([q, q[-1:]], axis=0).astype(np.float32)
        return {"length": T, "actions_rel": actions, "q": q, "qpos": qpos.astype(np.float32),
                "qvel": qvel.astype(np.float32), "obs_t": obs_t, "images": images, "state": state,
                "success": bool(success[e]), "meta": None if meta is None else meta["episodes"][e],
                "rewards": arrays["rewards"][s:t_end]}


def load_ocb(paths, task: str, successful_only: bool = False, max_episodes: int | None = None) -> Episodes:
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    ep = Episodes(task)
    for path in paths:
        if max_episodes is not None and ep.num_episodes >= max_episodes:
            break
        if not zipfile.is_zipfile(path):
            raise ValueError(f"not an .npz file: {path}")
        ep._add_part(str(path), successful_only, max_episodes)
    return ep

"""Inference-time grasp help for ACT-120k: re-grasp after an empty close, and an assisted-grasp diagnostic.

Both are row filters for rl/act_residual/color_env.py: env.row_filters is a list of callables
filter(env, target (N, 7), measured_q (N, 7)) -> target, applied in order to every executed chunk row (after
env.gripper_filter), live worlds only. `reset(n)` starts a batch; `stats` holds per-world counters that
evaluate.py writes into each results row.

Regrasp (a policy-side trick, no privileged state beyond the gripper's own sensing):
    When the fingers have closed on nothing (measured closure >= `closed` while ACT commands at least `want` and no
    cube is lifted 1 cm, for `settle` rows in a row), force the gripper open for `rows` chunk rows, then hand it back
    to ACT. The env drives the fingers to ACT's target, so a miss leaves them at about ACT's command (~0.5 for
    ACT-120k), while a 6 cm cube stops them earlier: `closed` must sit between the two (env.diag grip_meas_lift
    measures the holding closure). ACT sees an open gripper in its state and image again and can approach a second time. At most `max_tries`
    per episode. ACT's arm targets are untouched.

AssistedGrasp (a DIAGNOSTIC: it reads the simulator's true cube poses, so it is not a fair policy):
    When ACT starts to close (target >= `trigger`; ACT ramps its target up, so `trigger` is low) and a cube resting
    on the table is within `radius` (xy) of the gripper's pinch point, take over the arm: keep the gripper open, move the
    pinch point onto the cube center with the yaw snapped to the cube's nearest face (as OCBench's scripted
    demos grasp: oracles/primitives/cube.py), rising to `hover` above the cube first if the gripper is low and off
    to the side; then close for `close_rows` rows holding the pose, then give the arm back to ACT with the gripper
    held closed until ACT's own target falls below `release`. Arm targets come from OCBench's IK
    (env.cpu_env._ik, the controller behind manipulation_env.joint_position_action), at most `step` m and
    `yaw_step` rad of pinch motion per chunk row.
    stats["close_dist_mm"]: distance from the pinch point to the nearest cube on the table the first time ACT's
    target reaches `trigger` (-1 if it never does), i.e. how far off ACT's grasps are; recorded whether or not an
    assist follows. `cube="nearest"` grasps the cube ACT was going for (tests grasp
    precision only); `cube="top"` grasps the prompted top cube (also fixes the color choice).
    The success rate with this on is a ceiling: what ACT would reach if every grasp it attempted landed.
"""

from __future__ import annotations

import numpy as np

ON_TABLE = 0.01  # m: a cube that rose less than this is still on the table


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Regrasp:
    def __init__(self, closed: float = 0.45, want: float = 0.3, rows: int = 10, max_tries: int = 3, settle: int = 2):
        if not 0.0 < closed <= 1.0 or rows < 1 or max_tries < 0 or settle < 1:
            raise ValueError("need 0 < closed <= 1, rows >= 1, max_tries >= 0, settle >= 1")
        self.closed, self.want, self.rows, self.max_tries, self.settle = closed, want, rows, max_tries, settle
        self.reset(0)

    def reset(self, n):
        self.open_left = np.zeros(n, np.int64)
        self.empty_rows = np.zeros(n, np.int64)
        self.stats = {"regrasps": np.zeros(n, np.int64)}

    def __call__(self, env, target, q):
        lifted = (env.cube_rise() >= ON_TABLE).any(axis=1)
        empty = (q[:, 6] >= self.closed) & (target[:, 6] >= self.want) & ~lifted & (self.open_left == 0)
        self.empty_rows = np.where(empty, self.empty_rows + 1, 0)
        start = (self.empty_rows >= self.settle) & (self.stats["regrasps"] < self.max_tries)
        self.open_left[start] = self.rows
        self.empty_rows[start] = 0
        self.stats["regrasps"] += start
        opening = self.open_left > 0
        target[opening, 6] = 0.0
        self.open_left[opening] -= 1
        return target


class AssistedGrasp:
    IDLE, APPROACH, CLOSE, HOLD = range(4)

    def __init__(self, cube: str = "nearest", trigger: float = 0.25, release: float = 0.1, radius: float = 0.08,
                 max_assists: int = 3, approach_rows: int = 30, close_rows: int = 4, step: float = 0.015,
                 yaw_step: float = 0.3, tol: float = 0.006, yaw_tol: float = 0.08, hover: float = 0.06):
        if cube not in ("nearest", "top"):
            raise ValueError("cube must be 'nearest' or 'top'")
        if not 0.0 <= release <= trigger <= 1.0:
            raise ValueError("need 0 <= release <= trigger <= 1")
        self.cube, self.trigger, self.release, self.radius = cube, trigger, release, radius
        self.max_assists, self.approach_rows, self.close_rows = max_assists, approach_rows, close_rows
        self.step, self.yaw_step, self.tol, self.yaw_tol, self.hover = step, yaw_step, tol, yaw_tol, hover
        self.reset(0)

    def reset(self, n):
        self.phase = np.zeros(n, np.int64)
        self.rows = np.zeros(n, np.int64)
        self.target_cube = np.full(n, -1, np.int64)
        self.stats = {k: np.zeros(n, np.int64) for k in ("assists", "assists_top", "assists_reached")}
        self.stats["close_dist_mm"] = np.full(n, -1, np.int64)

    # ------------------------------------------------------------------ geometry
    def _ik(self, env, pos, yaw, q_arm):
        """Arm joint targets that put the pinch point at pos with the gripper pointing down at this yaw."""
        from ocbench import lie

        cpu = env._cpu
        pos = np.clip(np.asarray(pos, np.float64), *cpu._workspace_bounds)
        rot = lie.SO3.from_z_radians(float(yaw)) @ cpu._effector_down_rotation
        t_wa = lie.SE3.from_rotation_and_translation(rotation=rot, translation=pos) @ cpu._T_pa
        return cpu._ik.solve(pos=t_wa.translation(), quat=t_wa.rotation().wxyz,
                             curr_qpos=np.asarray(q_arm, np.float64).copy())

    def _goal(self, env, w, pinch, eff_yaw, cubes):
        """(grasp position, grasp yaw, waypoint) for world w's chosen cube."""
        pos, quat = cubes[w, self.target_cube[w], :3], cubes[w, self.target_cube[w], 3:7]
        qw, qx, qy, qz = quat
        cube_yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
        # 4-fold symmetric cube: the face yaw nearest the current gripper yaw (oracles/primitives shortest_yaw)
        yaw = eff_yaw[w] + _wrap(cube_yaw - eff_yaw[w] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        p = pinch[w]
        if np.linalg.norm(p[:2] - pos[:2]) > 2 * self.tol:
            above = pos[2] + self.hover
            way = np.array([p[0], p[1], above]) if p[2] < above - 0.01 else np.array([pos[0], pos[1], above])
        else:
            way = pos
        return pos, yaw, way

    # ------------------------------------------------------------------ filter
    def __call__(self, env, target, q):
        arrays = env.ad._last_arrays
        sid = env._env._pinch_site_id
        pinch = np.asarray(arrays["site_xpos"])[:, sid]
        xmat = np.asarray(arrays["site_xmat"])[:, sid].reshape(len(pinch), 9)
        eff_yaw = np.arctan2(xmat[:, 3], xmat[:, 0])  # yaw of Rz(yaw) @ down-rotation is atan2(R10, R00)
        qp = np.asarray(arrays["qpos"])
        cubes = np.stack([qp[:, a:a + 7] for a in env.addrs], axis=1)  # (N, 2, xyz + wxyz)
        on_table = env.cube_rise() < ON_TABLE
        st = self.stats
        for w in np.where(env.live)[0]:
            cmd = float(target[w, 6])
            if self.phase[w] == self.IDLE and cmd >= self.trigger:
                if st["close_dist_mm"][w] < 0 and on_table[w].any():
                    d3 = np.linalg.norm(cubes[w, :, :3] - pinch[w], axis=1)
                    st["close_dist_mm"][w] = int(round(1000 * np.min(np.where(on_table[w], d3, np.inf))))
                if st["assists"][w] < self.max_assists and on_table[w].any():
                    dist = np.linalg.norm(cubes[w, :, :2] - pinch[w, :2], axis=1)
                    if self.cube == "top":
                        c = int(env.top_idx[w])
                    else:
                        c = int(np.argmin(np.where(on_table[w], dist, np.inf)))
                    if on_table[w, c] and dist[c] <= self.radius:
                        self.phase[w], self.rows[w], self.target_cube[w] = self.APPROACH, 0, c
                        st["assists"][w] += 1
                        st["assists_top"][w] += int(c == env.top_idx[w])
            if self.phase[w] == self.APPROACH:
                pos, yaw, way = self._goal(env, w, pinch, eff_yaw, cubes)
                err, yaw_err = np.linalg.norm(pinch[w] - pos), abs(_wrap(yaw - eff_yaw[w]))
                if err < self.tol and yaw_err < self.yaw_tol or self.rows[w] >= self.approach_rows:
                    st["assists_reached"][w] += int(err < self.tol and yaw_err < self.yaw_tol)
                    self.phase[w], self.rows[w] = self.CLOSE, 0
                else:
                    d = way - pinch[w]
                    d *= min(1.0, self.step / max(np.linalg.norm(d), 1e-9))
                    y = eff_yaw[w] + np.clip(_wrap(yaw - eff_yaw[w]), -self.yaw_step, self.yaw_step)
                    target[w, :6] = self._ik(env, pinch[w] + d, y, q[w, :6])
                    target[w, 6] = 0.0
                    self.rows[w] += 1
            if self.phase[w] == self.CLOSE:
                pos, yaw, _ = self._goal(env, w, pinch, eff_yaw, cubes)
                target[w, :6] = self._ik(env, pos, yaw, q[w, :6])
                target[w, 6] = 1.0
                self.rows[w] += 1
                if self.rows[w] >= self.close_rows:
                    self.phase[w] = self.HOLD
            elif self.phase[w] == self.HOLD:
                if cmd < self.release:
                    self.phase[w] = self.IDLE
                else:
                    target[w, 6] = 1.0
        return target

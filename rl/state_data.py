"""Build the state-policy dataset from the raw regen-diverse parts, for exactly the 1000 demos in local/ocb_diverse_1k.

For every control step t of every demo: obs = state_policy.state_features(proprio_t, top cube qpos_t, bottom cube qpos_t)
and an H-row action chunk = absolute joint targets at t, t+5, ..., t+5(H-1) (the demo's 10 fps rows, clipped at the end),
arm as deltas from proprio_t[:6], gripper absolute (the ACT / DP raw units). Proprio is recomputed from qpos/qvel with
OCBench's CPU env (rlft_bench StateFromQpos), as for the LeRobot export.

    python state_data.py --out $RLFT_ROOT/runs/state/data.npz [--workers 16]
"""

import os

os.environ["MUJOCO_GL"] = "glfw"  # CPU node, nothing renders
os.environ.pop("PYOPENGL_PLATFORM", None)

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.environ["RLFT_ROOT"]
sys.path.insert(0, ROOT)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "ladder"))
from state_policy import AD, H, cube_poses, state_features  # noqa: E402

PART_DIR = f"{ROOT}/data/ocbench/regen-diverse/visual-block-double-task2-v0/i5"
META = f"{ROOT}/cache/huggingface/lerobot/local/ocb_diverse_1k/ocb_meta.json"
HOLD = 5


def do_part(args):
    part, eps = args  # eps: list of (global demo id, index in part, top cube index)
    from export_3k import JS, TASK
    from rlft_bench.actions.spaces import relabel_episode_abs
    from rlft_bench.data.ocb_import import StateFromQpos

    conv = StateFromQpos(TASK)
    path = f"{PART_DIR}/{part}"
    addrs = json.load(open(path.replace(".npz", "-colors.json")))["cube_qpos_addrs"]
    with np.load(path) as d:
        term = d["terminals"]
        acts_rel, qpos, qvel = d["actions"], d["qpos"], d["qvel"]
        dyn = d["dynamics_info"] if "dynamics_info" in d.files else None
    off = np.concatenate([[0], np.flatnonzero(term) + 1])
    out = collections.defaultdict(list)
    for gid, i, top in eps:
        a0, a1 = off[i], off[i + 1]
        T = a1 - a0
        qp, qv = qpos[a0:a1], qvel[a0:a1]
        prop = conv(qp, qv, None if dyn is None else dyn[a0:a1])[:, :19]
        q = np.concatenate([conv.q7(qp), conv.q7(qp[-1:])], 0)
        acts, _ = relabel_episode_abs(JS, acts_rel[a0:a1], q[:-1])
        tops, bots = cube_poses(qp, addrs, np.full(T, top))
        assert tops[-1, 2] > bots[-1, 2] + 0.02, (part, i, "prompted top cube is not on top at the end")
        rows = np.minimum(np.arange(T)[:, None] + HOLD * np.arange(H)[None], T - 1)  # (T, H)
        chunk = acts[rows].astype(np.float32)  # (T, H, 7) absolute
        chunk[..., :6] -= prop[:, None, :6]
        out["obs"].append(state_features(prop, tops, bots))
        out["act"].append(chunk)
        out["ep"].append(np.full(T, gid, np.int32))
        out["t"].append(np.arange(T, dtype=np.int32))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N demos")
    a = ap.parse_args()
    meta = json.load(open(META))["per_episode"]
    if a.limit:
        meta = meta[: a.limit]
    by_part = collections.defaultdict(list)
    for gid, e in enumerate(meta):
        by_part[e["part"]].append((gid, e["index"], e["top"]))
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(by_part))) as pool:
        res = pool.map(do_part, sorted(by_part.items()))
    data = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **data)
    print(json.dumps(dict(demos=len(meta), samples=len(data["obs"]), obs=list(data["obs"].shape),
                          act=list(data["act"].shape), seconds=round(time.time() - t0),
                          act_abs_max=np.abs(data["act"]).max(0).max(0).round(3).tolist())), flush=True)


if __name__ == "__main__":
    main()

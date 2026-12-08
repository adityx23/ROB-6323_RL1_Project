import os
import sys
from pathlib import Path
from multiprocessing.connection import Connection

import numpy as np

ROOT = Path.home() / "ocb-burst"
os.environ["PROJ"] = str(ROOT)

sys.path.insert(0, str(ROOT / "rl"))

from color_env import ColoredStackEnv

conn = Connection(int(sys.argv[1]))

print("Initializing OCBench simulator...", flush=True)

env = ColoredStackEnv(
    num_envs=1,
    backend="public"
)

conn.send({"pairs": list(env.train_pairs)})

while True:
    cmd, data = conn.recv()

    if cmd == "close":
        break

    if cmd == "reset":
        seed, pair, top = data

        obs = env.reset(
            seeds=[seed],
            pairs=[pair],
            top_idx=[top]
        )[0]

        conn.send((
            obs,
            env.cube_poses()[0]
        ))

    elif cmd == "step":
        actions = np.asarray(data, dtype=np.float32)

        obs, reward, done, info = env.step(actions)

        terminal = bool(info["stacked"][0])
        finished = bool(done[0])

        if obs is not None:
            raw = obs[0]
        elif not terminal:
            raw = env.observe()[0]
        else:
            raw = None

        conn.send((
            raw,
            env.cube_poses()[0],
            float(reward[0]),
            finished,
            terminal,
            bool(info["success"][0])
        ))

conn.close()

import os
import sys
import json
import socket
import pickle
import subprocess
from pathlib import Path
from multiprocessing.connection import Connection

import numpy as np

VLA = Path(os.environ["VLA"])
PROJ = VLA / "burst_pi05"
OUT = Path.home() / "ocb-results/pi05_overnight"

OUT.mkdir(parents=True, exist_ok=True)

def worker(fd):
    sys.path.insert(0, str(PROJ / "rl"))

    import jax
    import jax.numpy as jnp
    from pi05_rl import Pi05RL
    from dsrl import nets

    conn = Connection(fd)

    assert jax.default_backend() == "gpu"

    print("Loading pi0.5...", flush=True)

    pol = Pi05RL(str(VLA / "weights/14999"))

    path = VLA / "weights/rl/dsrl_v3_b005_s0/iter_149.pkl"

    with path.open("rb") as f:
        blob = pickle.load(f)

    actor, _ = nets(pol.H * 7)
    params = jax.tree.map(jnp.asarray, blob["actor"])
    apply = jax.jit(actor.apply)

    print("VLA and DSRL actor ready", flush=True)
    conn.send("ready")

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break

        if msg is None:
            break

        raw, mode, seed, step = msg

        obs = pol.prepare([raw])
        ctx = pol.encode(pol.state, obs)

        key = jax.random.fold_in(
            jax.random.key(seed), step
        )

        z = jax.random.normal(key, (1, pol.H, pol.AD))

        if mode == "dsrl":
            state = jnp.asarray(
                raw["observation/state"]
            )[None]

            mu, ls = apply(params, ctx.feat, state)

            eps = z[:, :, :7].reshape(1, -1)

            noise = jnp.clip(
                mu + jnp.exp(ls) * eps, -3, 3
            )

            z = z.at[:, :, :7].set(
                noise.reshape(1, pol.H, 7)
            )

        actions = pol.to_robot(
            pol.ode(pol.state, ctx, obs, z), obs
        )

        assert np.isfinite(actions).all()
        conn.send(actions)

if len(sys.argv) > 1:
    worker(int(sys.argv[1]))
    sys.exit(0)

a, b = socket.socketpair()

proc = subprocess.Popen(
    [
        str(VLA / "public-openpi/.venv/bin/python"),
        "-u",
        str(Path(__file__).resolve()),
        str(b.fileno())
    ],
    pass_fds=(b.fileno(),)
)

b.close()
conn = Connection(a.detach())

assert conn.recv() == "ready"

sim_root = Path.home() / "ocb-burst"
os.environ["PROJ"] = str(sim_root)

sys.path.insert(0, str(sim_root / "rl"))

from color_env import ColoredStackEnv

env = ColoredStackEnv(1, backend="public")

seen = list(env.train_pairs)

swap = [
    ("blue", "red"),
    ("red", "purple"),
    ("green", "yellow"),
    ("purple", "yellow")
]

never = [
    ("red", "green"),
    ("green", "red"),
    ("blue", "yellow"),
    ("yellow", "blue")
]

def save(name, result):
    path = OUT / (name + ".json")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)
    print(json.dumps(result), flush=True)

def reset(seed, pair, top):
    return env.reset(
        seeds=[seed],
        pairs=[pair],
        top_idx=[top]
    )[0]

def snapshot(obs):
    return np.concatenate([
        obs["observation/state"].reshape(-1),
        env.cube_poses()[0].reshape(-1)
    ])

def rollout(obs, mode, seed, start=0):

    chunks = []
    states = []

    z0 = env.cube_poses()[0, 0, 2]
    max_lift = 0.0

    for step in range(start, 100):

        states.append(snapshot(obs))

        conn.send((obs, mode, seed, step))
        action = conn.recv()

        chunks.append(action[0].copy())

        nxt, _, done, info = env.step(action)

        rise = float(env.cube_poses()[0, 0, 2] - z0)
        max_lift = max(max_lift, rise)

        if done[0]:
            break

        obs = nxt[0]

    success = bool(info["success"][0])

    result = {
        "success": success,
        "wrong_order": bool(info["stacked"][0]) and not success,
        "lifted": max_lift >= 0.03,
        "max_lift_cm": round(max_lift * 100, 3),
        "decisions": len(chunks)
    }

    return result, np.asarray(chunks), np.asarray(states)

print("\nPHASE 1: MATCHED EVALUATION", flush=True)

cases = (
    [("seen", p) for p in seen]
    + [("swap", p) for p in swap]
    + [("never", p) for p in never]
)

for i, (group, pair) in enumerate(cases):

    seed = 850000 + i
    top = i % 2

    for mode in ["base", "dsrl"]:

        name = f"eval_{i:03d}_{mode}"

        if (OUT / (name + ".json")).exists():
            continue

        print("Evaluating", mode, pair, flush=True)

        obs = reset(seed, pair, top)

        result, _, _ = rollout(obs, mode, seed)

        result.update(
            experiment="evaluation",
            group=group,
            mode=mode,
            pair=pair,
            seed=seed,
            top_idx=top
        )

        save(name, result)

print("\nPHASE 2: TRAJECTORY COLLECTION", flush=True)

for i, pair in enumerate(seen):

    seed = 950000 + i
    top = i % 2

    name = f"collect_{i:03d}"
    path = OUT / f"trajectory_{i:03d}.npz"

    if (OUT / (name + ".json")).exists():
        continue

    obs = reset(seed, pair, top)

    result, actions, states = rollout(
        obs, "dsrl", seed
    )

    if result["success"]:

        np.savez_compressed(
            path,
            actions=actions,
            states=states,
            seed=seed,
            pair=np.asarray(pair),
            top_idx=top
        )

        print("Saved trajectory:", path, flush=True)

    result.update(
        experiment="collection",
        pair=pair,
        seed=seed
    )

    save(name, result)

print("\nPHASE 3: REVERSE CURRICULUM", flush=True)

for path in sorted(OUT.glob("trajectory_*.npz")):

    data = np.load(path)

    seed = int(data["seed"])
    pair = tuple(data["pair"].tolist())
    top = int(data["top_idx"])

    actions = data["actions"]
    states = data["states"]

    for fraction in [0.75, 0.50, 0.25, 0.0]:

        cut = int(len(actions) * fraction)

        name = f"restart_{seed}_{int(fraction*100)}"

        if (OUT / (name + ".json")).exists():
            continue

        obs = reset(seed, pair, top)
        valid = True

        for action in actions[:cut]:

            nxt, _, done, _ = env.step(action[None])

            if done[0]:
                valid = False
                break

            obs = nxt[0]

        error = None

        if valid:
            error = float(
                np.max(np.abs(snapshot(obs) - states[cut]))
            )
            valid = error < 0.001

        result = {
            "experiment": "restart",
            "seed": seed,
            "pair": pair,
            "fraction": fraction,
            "replay_valid": valid,
            "replay_error": error
        }

        if valid:
            metrics, _, _ = rollout(
                obs, "dsrl", seed + 100000, cut
            )
            result.update(metrics)

        save(name, result)

conn.send(None)
conn.close()
proc.wait()

print("\nOVERNIGHT EXPERIMENT COMPLETE")
print("Results:", OUT)

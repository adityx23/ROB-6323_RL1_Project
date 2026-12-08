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
OUT = Path.home() / "ocb-results/pi05_eval100_curriculum"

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

    path = VLA / "curriculum_runs/curriculum_b005_s42/latest.pkl"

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

cases = []

for rep in range(5):
    for group, pairs in [
        ("seen", seen),
        ("swap", swap),
        ("never", never)
    ]:
        for j, pair in enumerate(pairs):
            cases.append(
                (group, pair, (j + rep) % 2)
            )

assert len(cases) == 100

print("Total scenes:", len(cases))
print("Total rollouts:", len(cases) * 2)

for i, (group, pair, top) in enumerate(cases):

    seed = 2600000 + i

    for mode in ["dsrl"]:

        name = f"eval_{i:03d}_{mode}"

        if (OUT / (name + ".json")).exists():
            continue

        print(
            f"Scene {i+1}/100",
            group, pair, mode,
            flush=True
        )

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

conn.send(None)
conn.close()
proc.wait()

rows = [
    json.loads(p.read_text())
    for p in OUT.glob("eval_*.json")
]

summary = {}

for group in ["seen", "swap", "never", "all"]:

    summary[group] = {}

    for mode in ["base", "dsrl"]:

        subset = [
            r for r in rows
            if r["mode"] == mode
            and (group == "all" or r["group"] == group)
        ]

        summary[group][mode] = {
            "episodes": len(subset)
        }

        for key in ["success", "lifted", "wrong_order"]:
            summary[group][mode][key + "_pct"] = round(
                100 * float(np.mean([
                    r[key] for r in subset
                ])), 2
            )

base = {
    r["seed"]: r for r in rows
    if r["mode"] == "base"
}

dsrl = {
    r["seed"]: r for r in rows
    if r["mode"] == "dsrl"
}

assert len(base) == len(dsrl) == 100
assert base.keys() == dsrl.keys()

summary["paired"] = {
    "recovered": sum(
        not base[k]["success"] and dsrl[k]["success"]
        for k in base
    ),
    "lost": sum(
        base[k]["success"] and not dsrl[k]["success"]
        for k in base
    )
}

save("summary", summary)

print(json.dumps(summary, indent=2))
print("EXPANDED EVALUATION COMPLETE")

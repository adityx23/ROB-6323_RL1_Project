import os
import sys
import json
import time
import socket
import pickle
import argparse
import subprocess

from pathlib import Path
from multiprocessing.connection import Connection

import numpy as np

ROOT = Path(__file__).resolve().parent
VLA = Path(os.environ["VLA"])
WORK = Path(os.environ["WORK"])

sys.path.insert(0, str(ROOT / "rl"))

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["standard", "curriculum"],
    required=True
)

parser.add_argument("--beta", type=float, default=0.05)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run", required=True)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--tau", type=float, default=0.005)

args = parser.parse_args()
args.beta_kl = args.beta

OUT = VLA / "curriculum_runs" / args.run
OUT.mkdir(parents=True, exist_ok=True)

if (OUT / "metrics.jsonl").exists():
    raise RuntimeError("Run already exists. Choose a new run name.")

(OUT / "config.json").write_text(
    json.dumps(vars(args), indent=2)
)

a, b = socket.socketpair()

worker = subprocess.Popen(
    [
        str(WORK / "venv/bin/python"),
        "-u",
        str(ROOT / "curriculum_sim.py"),
        str(b.fileno())
    ],
    pass_fds=(b.fileno(),)
)

b.close()
conn = Connection(a.detach())

pairs = conn.recv()["pairs"]

print("Simulator ready")
print("Training pairs:", len(pairs))

import jax
import jax.numpy as jnp
import optax

from pi05_rl import Pi05RL
from dsrl import nets, Replay
from curriculum import Curriculum
from curriculum_updates import make_updates

print("JAX devices:", jax.devices())

assert jax.default_backend() == "gpu"

print("Loading frozen pi0.5...")

pol = Pi05RL(str(VLA / "weights/14999"))

path = (
    VLA / "weights/rl"
    / "dsrl_v3_b005_s0/iter_149.pkl"
)

with path.open("rb") as f:
    ckpt = pickle.load(f)

actor, critic = nets(210, ens=2)

teacher = jax.tree.map(jnp.asarray, ckpt["actor"])

ap = teacher
qp = jax.tree.map(jnp.asarray, ckpt["critic"])
qt = qp

aopt = optax.adam(1e-4)
qopt = optax.adam(3e-4)

aos = aopt.init(ap)
qos = qopt.init(qp)

sample, update = make_updates(
    args, actor, critic, aopt, qopt
)

rb = Replay(args.steps + 100, 210)

rng = np.random.default_rng(args.seed)
key = jax.random.key(args.seed)

steps = 0
teacher_steps = 0
episodes = 0
updates = 0
start = time.time()

print("Teacher and student initialized")
print("Mode:", args.mode)
print("Beta:", args.beta)

def stage_for(progress):
    if args.mode == "standard":
        return "independent"

    if progress < 0.25:
        return "placement"

    if progress < 0.50:
        return "transport"

    if progress < 0.70:
        return "approach"

    return "independent"


def encode(raw):
    obs = pol.prepare([raw])
    ctx = pol.encode(pol.state, obs)

    state = jnp.asarray(
        raw["observation/state"],
        dtype=jnp.float32
    )[None]

    return obs, ctx, ctx.feat, state


def predict(params, encoded, k):
    obs, ctx, feat, state = encoded

    k1, k2 = jax.random.split(k)

    noise = sample(params, feat, state, k1)

    z = jax.random.normal(
        k2, (1, pol.H, pol.AD)
    )

    z = z.at[:, :, :7].set(
        noise.reshape(1, pol.H, 7)
    )

    actions = pol.to_robot(
        pol.ode(pol.state, ctx, obs, z),
        obs
    )

    assert actions.shape == (1, 30, 7)
    assert np.isfinite(actions).all()

    return actions, np.asarray(noise)


def save_checkpoint():
    blob = {
        "iter": steps,
        "actor": jax.device_get(ap),
        "critic": jax.device_get(qp),
        "teacher_steps": teacher_steps,
        "updates": updates,
        "config": vars(args),
    }

    tmp = OUT / "latest.tmp"

    with tmp.open("wb") as f:
        pickle.dump(blob, f)

    tmp.replace(OUT / "latest.pkl")

    print("Checkpoint saved:", steps)


def log(record):
    text = json.dumps(record)

    print(text, flush=True)

    with (OUT / "metrics.jsonl").open("a") as f:
        f.write(text + "\n")


last_save = 0
stats = {}

while steps < args.steps:

    stage = stage_for(steps / args.steps)

    seed = 3100000 + args.seed * 10000 + episodes
    pair = pairs[episodes % len(pairs)]
    top = (episodes // len(pairs)) % 2

    conn.send(("reset", (seed, pair, top)))
    raw, poses = conn.recv()

    curriculum = Curriculum(stage, poses)

    encoded = encode(raw)

    done = False
    success = False

    student_count = 0
    teacher_count = 0

    while not done and steps < args.steps:

        assisted = curriculum.use_teacher(poses)

        key, k = jax.random.split(key)

        params = teacher if assisted else ap

        actions, noise = predict(params, encoded, k)

        conn.send(("step", actions))

        (
            raw, poses, reward,
            done, terminal, success
        ) = conn.recv()

        next_encoded = (
            encode(raw) if raw is not None else None
        )

        if assisted:
            teacher_count += 1
            teacher_steps += 1

        else:
            _, _, feat, state = encoded

            if next_encoded is None:
                f2 = np.zeros_like(np.asarray(feat))
                s2 = np.zeros_like(np.asarray(state))
            else:
                _, _, f2, s2 = next_encoded

            rb.add(
                f=np.asarray(feat),
                s=np.asarray(state),
                a=noise,
                r=np.array([reward], dtype=np.float32),
                term=np.array([terminal], dtype=np.float32),
                f2=np.asarray(f2),
                s2=np.asarray(s2)
            )

            steps += 1
            student_count += 1

            if steps >= 128 and steps % 2 == 0:

                key, k = jax.random.split(key)

                batch = tuple(
                    jnp.asarray(x)
                    for x in rb.sample(rng, 256)
                )

                ap, qp, qt, aos, qos, metrics = update(
                    ap, qp, qt, aos, qos,
                    batch, k,
                    jnp.asarray(steps >= 256)
                )

                updates += 1

                stats = {
                    name: float(value)
                    for name, value in metrics.items()
                }

                assert all(
                    np.isfinite(v)
                    for v in stats.values()
                )

        encoded = next_encoded

    episodes += 1

    log({
        "episode": episodes,
        "seed": seed,
        "pair": list(pair),
        "stage": stage,
        "handoff": curriculum.reason,
        "steps": steps,
        "teacher_steps": teacher_steps,
        "episode_teacher": teacher_count,
        "episode_student": student_count,
        "success": bool(success) if done else None,
        "teacher_only": student_count == 0,
        "updates": updates,
        "elapsed_min": round(
            (time.time() - start) / 60, 2
        ),
        **stats
    })

    if steps - last_save >= 250:
        save_checkpoint()
        last_save = steps

save_checkpoint()

conn.send(("close", None))
conn.close()
worker.wait()

print("TRAINING COMPLETE")
print("Student decisions:", steps)
print("Teacher decisions:", teacher_steps)
print("Gradient updates:", updates)
print("Results:", OUT)

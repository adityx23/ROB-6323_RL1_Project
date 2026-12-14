import os
import socket
import pickle
import subprocess
from pathlib import Path
from multiprocessing.connection import Connection

import numpy as np

VLA = Path(os.environ["VLA"])
WORK = Path(os.environ["WORK"])
ROOT = VLA / "burst_pi05"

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

print("Simulator ready:", len(pairs), "pairs")

import jax
import jax.numpy as jnp
import optax

from pi05_rl import Pi05RL
from curriculum import Curriculum
from dsrl import nets

assert jax.default_backend() == "gpu"

pol = Pi05RL(str(VLA / "weights/14999"))

params = pol.train_params_f32()

opt = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(2e-6)
)

opt_state = opt.init(params)

print("Teacher and student initialized")

actor, _ = nets(210)

path = VLA / "curriculum_runs/standard_b001_s42/latest.pkl"

with path.open("rb") as f:
    actor_params = jax.tree.map(
        jnp.asarray, pickle.load(f)["actor"]
    )

actor_apply = jax.jit(actor.apply)

print("Frozen DSRL actor loaded")

@jax.jit
def update(p, frozen, optimizer, obs, actions, key):

    def loss_fn(trainable):
        state = pol.full_state(trainable, frozen)
        losses = pol._fm_loss_rows(
            state, obs, actions, key
        )
        return losses[:, :5].mean()

    loss, grads = jax.value_and_grad(loss_fn)(p)

    changes, optimizer = opt.update(
        grads, optimizer, p
    )

    return (
        optax.apply_updates(p, changes),
        optimizer,
        loss,
        optax.global_norm(grads)
    )

def predict(raw, weights, key, steer=False):

    obs = pol.prepare([raw])
    ctx = pol.encode(weights, obs)

    z = jax.random.normal(
        key, (1, pol.H, pol.AD)
    )

    if steer:
        state = jnp.asarray(
            raw["observation/state"]
        )[None]

        mu, ls = actor_apply(
            actor_params, ctx.feat, state
        )

        eps = z[:, :, :7].reshape(1, -1)

        noise = jnp.clip(
            mu + jnp.exp(ls) * eps, -3, 3
        )

        z = z.at[:, :, :7].set(
            noise.reshape(1, pol.H, 7)
        )

    actions = pol.to_robot(
        pol.ode(weights, ctx, obs, z), obs
    )

    assert np.isfinite(actions).all()

    return actions

def rollout(seed, pair, top, weights,
            stage="independent", steer=False):

    conn.send(("reset", (seed, pair, top)))
    raw, poses = conn.recv()

    curriculum = Curriculum(stage, poses)

    trajectory = []
    teacher_steps = 0
    student_steps = 0

    for step in range(100):

        assisted = curriculum.use_teacher(poses)

        key = jax.random.fold_in(
            jax.random.key(seed), step
        )

        active = pol.state if assisted else weights

        actions = predict(
            raw, active, key,
            steer=steer and not assisted
        )

        conn.send(("step", actions))

        nxt, poses, reward, done, terminal, success = conn.recv()

        if assisted:
            teacher_steps += 1
        else:
            student_steps += 1

            # Keep complete executed chunks for training.
            if not done:
                trajectory.append((raw, actions.copy()))

        if done:
            break

        raw = nxt

    print(
        "Stage:", stage,
        "Teacher:", teacher_steps,
        "Student:", student_steps,
        "Handoff:", curriculum.reason,
        "Success:", success,
        flush=True
    )

    return success, trajectory


rng = np.random.default_rng(42)
updates = 0

stages = [
    "placement",
    "transport",
    "approach",
    "independent"
]

print("\nSTARTING REVERSE CURRICULUM PILOT")

for i, stage in enumerate(stages):

    for j in range(3):

        episode = i * 3 + j
        seed = 4500000 + episode

        weights = pol.full_state(params)

        success, trajectory = rollout(
            seed,
            pairs[episode % len(pairs)],
            episode % 2,
            weights,
            stage
        )

        if not success or not trajectory:
            continue

        indices = rng.choice(
            len(trajectory),
            size=min(4, len(trajectory)),
            replace=False
        )

        for index in indices:

            raw, actions = trajectory[index]

            obs = pol.prepare([raw])

            targets = jnp.asarray(
                pol.model_actions(actions, [raw]),
                dtype=jnp.float32
            )

            key = jax.random.fold_in(
                jax.random.key(42), updates
            )

            params, opt_state, loss, grad = update(
                params,
                pol.frozen_state,
                opt_state,
                obs,
                targets,
                key
            )

            assert np.isfinite(float(loss))
            assert np.isfinite(float(grad))

            updates += 1

            print(
                "Update:", updates,
                "Loss:", round(float(loss), 6),
                "Gradient:", round(float(grad), 6),
                flush=True
            )

print("\nTotal gradient updates:", updates)

if updates == 0:
    raise RuntimeError("No successful student trajectories")

print("\nTESTING INDEPENDENT EVALUATION")

weights = pol.full_state(params)

evaluation_pairs = [
    ("red", "blue"),
    ("blue", "red"),
    ("red", "green"),
    ("yellow", "blue")
]

for steer in [False, True]:

    successes = 0

    for i, pair in enumerate(evaluation_pairs):

        success, _ = rollout(
            4600000 + i,
            pair,
            i % 2,
            weights,
            steer=steer
        )

        successes += int(success)

    print(
        "Mode:", "Combined" if steer else "Standalone",
        "Success:", successes, "/ 4"
    )

stats = jax.devices()[0].memory_stats() or {}

if "peak_bytes_in_use" in stats:
    print(
        "Peak JAX memory GB:",
        round(stats["peak_bytes_in_use"] / 1e9, 2)
    )

conn.send(("close", None))
conn.close()
worker.wait()

print("REVERSE CURRICULUM PILOT PASSED")

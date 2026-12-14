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

    return success, trajectory, teacher_steps, student_steps, curriculum.reason



import sys
import json
import time

mode, task = sys.argv[1:3]

assert mode in ["standard", "curriculum"]
assert task in ["train", "eval"]

OUT = VLA / "expert_runs" / f"{mode}_100_s42"

OUT.mkdir(parents=True, exist_ok=True)

CKPT = OUT / "expert.pkl"

rng = np.random.default_rng(42)

start = time.time()

stages = [
    "placement",
    "transport",
    "approach",
    "independent"
]

def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)

if task == "train":

    if CKPT.exists():
        raise RuntimeError("Completed checkpoint already exists")

    print("Training mode:", mode)

    updates = 0
    records = []

    for stage_id in range(4):

        stage = (
            stages[stage_id]
            if mode == "curriculum"
            else "independent"
        )

        pool = []

        weights = pol.full_state(params)

        print("\nStarting stage:", stage)

        for j in range(25):

            ep = stage_id * 25 + j

            seed = 4800000 + ep
            pair = pairs[ep % len(pairs)]
            top = (ep // len(pairs)) % 2

            success, trajectory, nt, ns, reason = rollout(
                seed, pair, top, weights, stage
            )

            if success and trajectory:
                pool.extend(trajectory)

            record = {
                "episode": ep + 1,
                "seed": seed,
                "pair": list(pair),
                "stage": stage,
                "success": bool(success),
                "teacher_steps": nt,
                "student_steps": ns,
                "handoff": reason
            }

            records.append(record)

            save_json(OUT / "training.json", records)

            print(
                "Episode:", ep + 1,
                "Successful samples:", len(pool),
                flush=True
            )

        if not pool:
            raise RuntimeError(
                f"No successful student samples in {stage}"
            )

        print("Training samples:", len(pool))

        indices = rng.choice(
            len(pool),
            size=50,
            replace=len(pool) < 50
        )

        for index in indices:

            raw, actions = pool[index]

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

        del pool

        print("STAGE COMPLETE:", stage_id + 1)

    assert updates == 200

    print("Saving action expert...")

    temp = OUT / "expert.tmp"

    with temp.open("wb") as f:
        pickle.dump({
            "params": jax.device_get(params),
            "updates": updates,
            "mode": mode,
            "seed": 42
        }, f, protocol=5)

    temp.replace(CKPT)

    print("TRAINING COMPLETE")
    print("Episodes:", len(records))
    print("Updates:", updates)
    print("Teacher decisions:",
          sum(r["teacher_steps"] for r in records))
    print("Student decisions:",
          sum(r["student_steps"] for r in records))
    print("Checkpoint:", CKPT)
    print("Minutes:", round((time.time()-start)/60, 2))

if task == "eval":

    BASE = Path.home() / "ocb-results/pi05_eval100"

    RESULTS = (
        Path.home() / "ocb-results"
        / f"expert100_{mode}"
    )

    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading trained action expert")

    del params, opt_state

    with CKPT.open("rb") as f:
        saved = pickle.load(f)

    assert saved["updates"] == 200
    assert saved["mode"] == mode

    trained = jax.tree.map(
        jnp.asarray, saved["params"]
    )

    del saved

    weights = pol.full_state(trained)

    rows = []

    for i in range(100):

        ref = json.loads(
            (BASE / f"eval_{i:03d}_base.json").read_text()
        )

        seed = ref["seed"]
        pair = tuple(ref["pair"])
        top = ref["top_idx"]

        for steer in [False, True]:

            label = "combined" if steer else "standalone"

            path = RESULTS / f"eval_{i:03d}_{label}.json"

            if path.exists():
                row = json.loads(path.read_text())
                assert row["seed"] == seed
                rows.append(row)
                continue

            success, _, nt, ns, reason = rollout(
                seed,
                pair,
                top,
                weights,
                stage="independent",
                steer=steer
            )

            assert nt == 0

            row = {
                "seed": seed,
                "pair": list(pair),
                "top_idx": top,
                "group": ref["group"],
                "mode": label,
                "success": bool(success),
                "decisions": ns
            }

            rows.append(row)
            save_json(path, row)

            print(
                "Scene:", i + 1,
                "Mode:", label,
                "Success:", success,
                flush=True
            )

    assert len(rows) == 200

    summary = {}

    for label in ["standalone", "combined"]:

        summary[label] = {}

        for group in ["seen", "swap", "never", "ood", "all"]:

            subset = [
                r for r in rows
                if r["mode"] == label
                and (
                    group == "all"
                    or r["group"] == group
                    or (
                        group == "ood"
                        and r["group"] in ["swap", "never"]
                    )
                )
            ]

            assert len(subset) > 0

            summary[label][group] = {
                "episodes": len(subset),
                "success_pct": round(
                    100 * float(np.mean([
                        r["success"] for r in subset
                    ])), 2
                )
            }

    save_json(RESULTS / "summary.json", summary)

    print(json.dumps(summary, indent=2))
    print("FULL EVALUATION COMPLETE")

conn.send(("close", None))
conn.close()
worker.wait()

print("EXPERIMENT COMPLETE")

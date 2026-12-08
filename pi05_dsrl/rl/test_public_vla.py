import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pi05_rl import Pi05RL
from dsrl import nets

VLA = Path(os.environ["VLA"])

CKPT = VLA / "weights/14999"
ACTOR = VLA / "weights/rl/dsrl_v3_b005_s0/iter_149.pkl"

print("Devices:", jax.devices())
assert jax.default_backend() == "gpu"

print("\nLoading pi0.5 checkpoint...")
pol = Pi05RL(str(CKPT))

print("VLA loaded")
print("Horizon:", pol.H)
print("Action dimension:", pol.AD)

data = np.load("test_observation.npz")

raw = {
    "observation/front": data["front"],
    "observation/wrist": data["wrist"],
    "observation/state": data["state"],
    "prompt": str(data["prompt"])
}

print("Task:", raw["prompt"])

obs = pol.prepare([raw])

print("\nEncoding observation...")
ctx = pol.encode(pol.state, obs)

print("VLA feature shape:", ctx.feat.shape)

noise = jax.random.normal(
    jax.random.key(42),
    (1, pol.H, pol.AD)
)

print("\nRunning baseline inference...")

base = pol.to_robot(
    pol.ode(pol.state, ctx, obs, noise),
    obs
)

assert base.shape == (1, 30, 7)
assert np.isfinite(base).all()

print("Baseline action shape:", base.shape)
print("Baseline first action:", base[0, 0])

print("\nChecking standard OpenPI inference...")

reference = pol.policy.infer(
    dict(raw),
    noise=np.asarray(noise[0])
)["actions"]

assert np.isfinite(reference).all()

error = np.abs(reference - base[0])

print("Mean absolute difference:", error.mean())
print("Maximum absolute difference:", error.max())

print("\nLoading DSRL actor...")

with ACTOR.open("rb") as f:
    blob = pickle.load(f)

actor, _ = nets(pol.H * 7)

params = jax.tree.map(jnp.asarray, blob["actor"])

state = jnp.asarray(raw["observation/state"])[None, :]

mu, log_std = actor.apply(params, ctx.feat, state)

print("Actor iteration:", blob.get("iter"))
print("Actor output shape:", mu.shape)

# Match the random draw between baseline and steering.
epsilon = noise[:, :, :7].reshape(1, -1)

steered = jnp.clip(
    mu + jnp.exp(log_std) * epsilon,
    -3.0,
    3.0
)

z = noise.at[:, :, :7].set(
    steered.reshape(1, pol.H, 7)
)

print("\nRunning steered inference...")

actions = pol.to_robot(
    pol.ode(pol.state, ctx, obs, z),
    obs
)

assert actions.shape == (1, 30, 7)
assert np.isfinite(actions).all()

print("Steered first action:", actions[0, 0])
print("Mean absolute action change:",
      np.abs(actions - base).mean())
print("Maximum absolute action change:",
      np.abs(actions - base).max())

print("\nVLA AND DSRL INFERENCE COMPLETE")

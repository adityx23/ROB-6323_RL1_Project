import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from pi05_rl import Pi05RL
from dsrl import nets

VLA = Path(os.environ["VLA"])

print("Devices:", jax.devices())
assert jax.default_backend() == "gpu"

print("Loading pi0.5...")

pol = Pi05RL(str(VLA / "weights/14999"))

data = np.load("test_observation.npz")

raw = {
    "observation/front": data["front"],
    "observation/wrist": data["wrist"],
    "observation/state": data["state"],
    "prompt": str(data["prompt"])
}

obs = pol.prepare([raw])
ctx = pol.encode(pol.state, obs)

params = pol.train_params_f32()

def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))

print("Trainable parameters:", count(params))
print("Frozen parameters:", count(pol.frozen_state))

assert count(params) > 0
assert count(pol.frozen_state) > 0

key = jax.random.key(42)

z = jax.random.normal(
    key, (1, pol.H, pol.AD)
)

print("Running original inference...")

base = pol.to_robot(
    pol.ode(pol.state, ctx, obs, z), obs
)

assert np.isfinite(base).all()

# Use a model-generated target for this integration test.
targets = jnp.asarray(
    pol.model_actions(base, [raw]),
    dtype=jnp.float32
)

print("Target shape:", targets.shape)

opt = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(2e-6)
)

opt_state = opt.init(params)

@jax.jit
def update(p, frozen, optimizer, obs, actions, rng):

    def loss_fn(trainable):
        state = pol.full_state(trainable, frozen)

        losses = pol._fm_loss_rows(
            state, obs, actions, rng
        )

        return losses[:, :5].mean()

    loss, grads = jax.value_and_grad(loss_fn)(p)

    updates, optimizer = opt.update(
        grads, optimizer, p
    )

    new_params = optax.apply_updates(p, updates)

    delta = jax.tree.map(
        lambda a, b: a - b,
        new_params, p
    )

    return (
        new_params,
        optimizer,
        loss,
        optax.global_norm(grads),
        optax.global_norm(delta)
    )

print("Testing action expert gradient update...")

new_params, opt_state, loss, grad, change = update(
    params,
    pol.frozen_state,
    opt_state,
    obs,
    targets,
    jax.random.key(123)
)

loss = float(loss)
grad = float(grad)
change = float(change)

print("FM loss:", loss)
print("Gradient norm:", grad)
print("Parameter change:", change)

assert np.isfinite([loss, grad, change]).all()
assert grad > 0
assert change > 0

print("ACTION EXPERT UPDATE PASSED")

updated = pol.full_state(new_params)
ctx2 = pol.encode(updated, obs)

standalone = pol.to_robot(
    pol.ode(updated, ctx2, obs, z), obs
)

assert np.isfinite(standalone).all()

print("Standalone inference passed")
print("Action difference:",
      float(np.abs(base - standalone).mean()))

print("Loading beta 0.01 DSRL actor...")

path = (
    VLA / "curriculum_runs"
    / "standard_b001_s42/latest.pkl"
)

with path.open("rb") as f:
    blob = pickle.load(f)

actor, _ = nets(pol.H * 7)

ap = jax.tree.map(
    jnp.asarray, blob["actor"]
)

state = jnp.asarray(
    raw["observation/state"]
)[None]

mu, ls = actor.apply(ap, ctx2.feat, state)

eps = z[:, :, :7].reshape(1, -1)

noise = jnp.clip(
    mu + jnp.exp(ls) * eps, -3, 3
)

z2 = z.at[:, :, :7].set(
    noise.reshape(1, pol.H, 7)
)

combined = pol.to_robot(
    pol.ode(updated, ctx2, obs, z2), obs
)

assert np.isfinite(combined).all()
assert combined.shape == (1, 30, 7)

print("Combined inference passed")

print("Steering difference:",
      float(np.abs(combined - standalone).mean()))

stats = jax.devices()[0].memory_stats() or {}

if "peak_bytes_in_use" in stats:
    print("Peak JAX memory GB:",
          round(stats["peak_bytes_in_use"] / 1e9, 2))

print("EXPERT INTEGRATION TEST PASSED")

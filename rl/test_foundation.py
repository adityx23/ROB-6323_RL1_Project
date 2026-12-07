"""GPU check of the RL foundation (rl/pi05_rl.py + rl/color_env.py) on the diverse pi0.5 checkpoint.

  1. batched ODE decode == stock openpi Policy.infer with the same noise (per world)
  2. SDE: recomputed per-step log-probs == the ones recorded while sampling
  3. gradient of the flow-matching loss and of a PPO-style log-prob w.r.t. the trainable action expert only
  4. one batch of full episodes with the deterministic policy (replan every 5 rows): success rate + timing

    python test_foundation.py <ckpt_dir> [--envs 32]
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--envs", type=int, default=32)
    a = ap.parse_args()

    from color_env import ColoredStackEnv
    from pi05_rl import Pi05RL

    t0 = time.time()
    pol = Pi05RL(a.ckpt)
    env = ColoredStackEnv(num_envs=a.envs, seed=0)
    n_train = sum(x.size for x in jax.tree.leaves(pol.train_state))
    n_all = sum(x.size for x in jax.tree.leaves(pol.state))
    print(f"loaded in {time.time() - t0:.0f}s; trainable {n_train / 1e6:.0f}M of {n_all / 1e6:.0f}M params", flush=True)

    obs_list = env.reset(seeds=np.arange(1000, 1000 + a.envs))
    obs = pol.prepare(obs_list)
    noise = jax.random.normal(jax.random.key(0), (a.envs, pol.H, pol.AD))

    # 1. batched ODE vs stock Policy.infer
    for _ in range(2):
        t1 = time.time()
        ctx = pol.encode(pol.state, obs)
        x0 = pol.ode(pol.state, ctx, obs, noise)
        x0.block_until_ready()
        print(f"encode+ode batch {a.envs}: {time.time() - t1:.3f}s", flush=True)
    ours = pol.to_robot(x0, obs)
    errs = []
    for i in range(min(4, a.envs)):
        ref = pol.policy.infer(dict(obs_list[i]), noise=np.asarray(noise[i]))["actions"]
        errs.append(float(np.abs(ref - ours[i]).max()))
    print(f"[1] max |ours - Policy.infer| per world (rad): {np.round(errs, 4)}", flush=True)

    # 2. SDE log-prob consistency
    sigma = jnp.array([0.1] * (pol.K - 1) + [0.0], jnp.float32)
    x0s, xs, x1s, lps = pol.sde(pol.state, ctx, obs, jax.random.key(1), sigma)
    re = jnp.stack([pol.step_logprob(pol.state, ctx, obs, xs[k], x1s[k], k, sigma[k]) for k in range(pol.K)])
    print(f"[2] SDE logp recorded vs recomputed: max abs diff {float(jnp.abs(re - lps).max()):.4f} "
          f"(per-step logp ~ {float(lps[0].mean()):.1f})", flush=True)

    # 3. gradients w.r.t. the action expert only
    from flax import nnx

    def merged(ts, fr):
        return pol.full_state(ts, fr)

    acts = jnp.asarray(pol.model_actions(ours, obs_list))

    @jax.jit
    def g_bc(ts, fr):
        return jax.value_and_grad(lambda t: pol._bc_loss(merged(t, fr), obs, acts, jax.random.key(2)).mean())(ts)

    @jax.jit
    def g_pg(ts, fr):
        def f(t):
            st = merged(t, fr)
            c = pol._encode(st, obs)
            return -pol._step_logprob(st, c, obs, xs[3], x1s[3], 3, sigma[3]).mean()
        return jax.value_and_grad(f)(ts)

    for name, fn in (("bc", g_bc), ("pg", g_pg)):
        t1 = time.time()
        v, g = fn(pol.train_params_f32(), pol.frozen_state)
        gn = float(jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in jax.tree.leaves(g))))
        print(f"[3] {name}: loss {float(v):.4f} grad-norm {gn:.3f} ({time.time() - t1:.1f}s incl. compile)", flush=True)
    print("    device memory:", {k: f"{v / 2**30:.1f}G" for k, v in jax.devices()[0].memory_stats().items()
                                  if k in ("bytes_in_use", "peak_bytes_in_use")}, flush=True)

    # 4. deterministic rollout of one batch of episodes
    t1, n_calls = time.time(), 0
    key = jax.random.key(3)
    o = env.reset(seeds=np.arange(5000, 5000 + a.envs))
    t_pol = 0.0
    while o is not None:
        tp = time.time()
        ob = pol.prepare(o)
        key, k = jax.random.split(key)
        x0 = pol.ode(pol.state, pol.encode(pol.state, ob), ob, jax.random.normal(k, (a.envs, pol.H, pol.AD)))
        chunk = pol.to_robot(x0, ob)
        t_pol += time.time() - tp
        n_calls += 1
        o, r, d, info = env.step(chunk)
    print(f"[4] {a.envs} episodes: success {info['success'].mean():.3f} stacked {info['stacked'].mean():.3f} "
          f"in {time.time() - t1:.0f}s ({n_calls} decisions, policy {t_pol:.0f}s, env {time.time() - t1 - t_pol:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()

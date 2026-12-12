"""Batched pi0.5 <-> OCBench stacking rollouts where the flow noise is the action (what DSRL steers).

    pol = BatchedPi05(policy)                       # openpi Policy from ladder/pi05_ladder.py:_policy
    env = SteeredStacking(pol, num_envs=32, seed=0, replan=5)
    s = env.reset(seeds)                            # (N, state_dim) privileged OCBench state (actor / critic input)
    s2, r, term, done = env.step(noise)             # noise (N, H, model action_dim), e.g. N(0, I) = base policy

One decision (macro step) = one pi0.5 chunk sampled from the given noise; its first `replan` rows are executed, each
an absolute joint target held `hold` control steps (same protocol as overnight/ocb_eval.py: replan 5, hold 5).
Reward 1 on the macro step in which the world first succeeds, else 0. term: success or failure ended the episode
during this macro step (no bootstrap). done: term or time limit (time limit = OCBench's max_episode_steps, bootstrap).
Worlds that are done hold their measured position until every world is done; reset() restarts all of them.
No RTC prefix at inference: each decision samples a fresh chunk (the policy was trained with RTC but works without).
"""

from __future__ import annotations

import cv2
import jax
import jax.numpy as jnp
import numpy as np

TASK = "block-double-task2"
PROMPT = "stack the two cubes"
HOLD = 5


def small(x):
    return cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA)


class BatchedPi05:
    """An openpi Policy, batched: one sample_actions call for all worlds, with the caller's noise.

    noise: (B, H, model_action_dim) in the model's normalized action space (openpi convention: t=1 is noise).
    Returns (B, H, 7) absolute joint targets (the policy's output transforms applied per world)."""

    def __init__(self, policy, seed: int = 0):
        self.p = policy
        self.horizon = int(policy._model.action_horizon)
        self.model_action_dim = int(policy._model.action_dim)
        self.rng = jax.random.key(seed)

    def __call__(self, elements: list[dict], noise: np.ndarray) -> np.ndarray:
        from openpi.models import model as _model

        ins = [self.p._input_transform(dict(e)) for e in elements]
        batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *ins)
        self.rng, rng = jax.random.split(self.rng)
        acts = self.p._sample_actions(rng, _model.Observation.from_dict(batch),
                                      noise=jnp.asarray(noise, jnp.float32), **self.p._sample_kwargs)
        acts, state = np.asarray(acts), np.asarray(batch["state"])
        return np.stack([np.asarray(self.p._output_transform({"state": state[i], "actions": acts[i]})["actions"])
                         for i in range(len(elements))]).astype(np.float32)


class SteeredStacking:
    def __init__(self, policy, num_envs: int, seed: int = 0, replan: int = 5, hold: int = HOLD,
                 max_episode_steps: int | None = None):
        from rlft_bench.envs.ocbench_adapter import OCBenchAdapter

        self.policy, self.n, self.replan, self.hold = policy, int(num_envs), int(replan), int(hold)
        self.env = OCBenchAdapter(TASK, num_envs=self.n, visual=True, seed=seed, max_episode_steps=max_episode_steps)
        self.max_steps = self.env.max_episode_steps
        self.record = 0  # number of worlds (from 0) whose front|wrist frames are kept in self.frames
        self.frames: list[list[np.ndarray]] = []

    # ----------------------------------------------------------------------------------------------------------
    def reset(self, seeds) -> np.ndarray:
        self.env.reset(seeds=np.asarray(seeds, np.uint32))
        self.t = 0
        self.live = np.ones(self.n, bool)
        self.success = np.zeros(self.n, bool)
        self.length = np.zeros(self.n, np.int64)
        self.frames = [[] for _ in range(self.record)]
        return self._observe()

    @property
    def all_done(self) -> bool:
        return not self.live.any() or self.t >= self.max_steps

    def _observe(self) -> np.ndarray:
        o = self.env.observe(render=True)
        imgs, prop = o["images"], o["proprio"]
        self.elements = []
        for i in range(self.n):
            front, wrist = small(imgs[i, 0]), small(imgs[i, 2])
            if i < self.record and self.live[i]:
                self.frames[i].append(np.concatenate([front, wrist], axis=1))
            self.elements.append({"observation/front": front, "observation/wrist": wrist,
                                  "observation/state": prop[i].astype(np.float32), "prompt": PROMPT})
        return o["state"].astype(np.float32)

    def step(self, noise: np.ndarray):
        """Returns (next_state (N, D), reward (N,), terminated (N,), done (N,)), all for the worlds live before."""
        acts = self.policy(self.elements, noise)  # all worlds: constant batch shape, no recompiles
        live0 = self.live.copy()
        reward = np.zeros(self.n, np.float32)
        for row in range(self.replan):
            target = acts[:, row].copy()
            q = self.env.measured_q()
            target[~self.live] = q[~self.live]  # finished worlds hold position
            for _ in range(self.hold):
                _, _, term, _, info = self.env.step(target, absolute=True)
                succ = np.asarray(info["success"], bool)
                reward[self.live & succ] = 1.0
                self.success |= self.live & succ
                self.length += self.live
                self.live &= ~(np.asarray(term, bool) | succ)
                self.t += 1
                if self.all_done:
                    break
            if self.all_done:
                break
        terminated = live0 & ~self.live
        done = terminated | (live0 & (self.t >= self.max_steps))
        return self._observe(), reward, terminated, done

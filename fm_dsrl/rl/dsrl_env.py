import inspect
import time

import gymnasium as gym
import numpy as np
import torch

from color_env import ColoredStackEnv
from dsrl_policy import (
    FrozenFM,
    RL_OBS_DIM,
    NOISE_DIM
)
from dsrl_sac import NOISE_BOUND
from dsrl_reward import StackReward


TRAIN_PAIRS = [
    ("blue", "red"),
    ("red", "purple"),
    ("green", "yellow"),
    ("purple", "yellow")
]


class DSRLEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        checkpoint,
        device="cuda",
        pairs=None,
        max_steps=2500
    ):

        super().__init__()

        self.pairs = pairs or TRAIN_PAIRS
        self.max_steps = max_steps

        self.policy = FrozenFM(
            checkpoint,
            device=device
        )

        kwargs = {}

        if "backend" in inspect.signature(
            ColoredStackEnv
        ).parameters:
            kwargs["backend"] = "public"

        self.sim = ColoredStackEnv(
            1,
            max_steps=max_steps,
            **kwargs
        )

        self.reward_fn = StackReward()

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(RL_OBS_DIM,),
            dtype=np.float32
        )

        self.action_space = gym.spaces.Box(
            low=-NOISE_BOUND,
            high=NOISE_BOUND,
            shape=(NOISE_DIM,),
            dtype=np.float32
        )

        self.obs = None
        self.finished = True

    def scene(self):

        # Obtain unscaled world coordinates directly
        # from the underlying OCBench simulator.

        raw = self.sim._env.compute_ob_info()

        gripper = np.asarray(
            raw["proprio/effector_pos"][0],
            dtype=np.float32
        )

        contact = float(
            np.asarray(
                raw["proprio/gripper_contact"]
            ).reshape(-1)[0]
        )

        poses = []

        # Preserve requested top/bottom roles.
        for i in [self.top_idx, 1 - self.top_idx]:

            pos = raw[f"privileged/block_{i}_pos"][0]
            quat = raw[f"privileged/block_{i}_quat"][0]

            poses.append(
                np.concatenate([pos, quat])
            )

        poses = np.asarray(
            poses,
            dtype=np.float32
        )

        proprio = np.asarray(
            self.sim._env.compute_state_observation(raw)
        )[0, :19].astype(np.float32)

        return gripper, poses, contact, proprio

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        options = options or {}

        self.pair = tuple(
            options.get(
                "pair",
                self.pairs[
                    self.np_random.integers(len(self.pairs))
                ]
            )
        )

        self.top_idx = int(
            options.get(
                "top_idx",
                self.np_random.integers(2)
            )
        )

        # Reserve separate seeds for RL training.
        self.scene_seed = int(
            options.get(
                "scene_seed",
                self.np_random.integers(
                    1000000, 2000000000
                )
            )
        )

        self.obs = self.sim.reset(
            seeds=[self.scene_seed],
            pairs=[self.pair],
            top_idx=[self.top_idx]
        )[0]

        gripper, poses, contact, proprio = self.scene()

        top = poses[0, :3]
        bottom = poses[1, :3]

        initial = self.reward_fn.reset(
            gripper, top, bottom, contact
        )

        self.decisions = 0
        self.total_reward = 0.0
        self.max_lift_cm = 0.0
        self.min_distance_cm = initial["distance_cm"]
        self.initial_bottom_z = float(bottom[2])
        self.wrong_lift = False
        self.transported = False
        self.inference_s = 0.0
        self.simulation_s = 0.0
        self.finished = False

        features = self.policy.rl_observation(
            self.obs, poses, self.pair
        )

        return features, {
            "pair": self.pair,
            "seed": self.scene_seed
        }

    def step(self, noise):

        if self.finished:
            raise RuntimeError("Call reset before stepping")

        noise = np.asarray(noise, dtype=np.float32)

        if not self.action_space.contains(noise):
            raise ValueError("Invalid SAC noise action")

        return self.execute_noise(noise)

    def execute_noise(self, noise):

        # Separate method also permits Gaussian baseline
        # evaluation without clipping its noise.

        if self.finished:
            raise RuntimeError("Episode has finished")

        t0 = time.perf_counter()

        context = self.policy.encode(
            self.obs, self.pair
        )

        actions = self.policy.decode(
            context, noise
        )

        self.inference_s += time.perf_counter() - t0

        t0 = time.perf_counter()

        nxt, sparse_reward, done, info = self.sim.step(
            actions[None]
        )

        gripper, poses, contact, proprio = self.scene()

        self.simulation_s += time.perf_counter() - t0

        top = poses[0, :3]
        bottom = poses[1, :3]

        success = bool(info["success"][0])
        stacked = bool(info["stacked"][0])
        wrong_order = stacked and not success

        reward, metrics = self.reward_fn.step(
            gripper,
            top,
            bottom,
            contact,
            success=success,
            wrong_order=wrong_order
        )

        self.decisions += 1
        self.total_reward += reward

        self.max_lift_cm = max(
            self.max_lift_cm,
            metrics["height_cm"]
        )

        self.min_distance_cm = min(
            self.min_distance_cm,
            metrics["distance_cm"]
        )

        self.wrong_lift |= bool(
            bottom[2] - self.initial_bottom_z >= 0.03
        )

        self.transported |= bool(
            metrics["height_cm"] >= 3.0
            and metrics["xy_distance_cm"] < 5.0
        )

        length = int(info["length"][0])

        truncated = (
            bool(done[0])
            and not stacked
            and length >= self.max_steps
        )

        terminated = bool(done[0]) and not truncated

        self.finished = terminated or truncated

        if nxt is not None:
            self.obs = nxt[0]
            state_obs = self.obs
        else:
            state_obs = {
                "observation/state": proprio
            }

        features = self.policy.rl_observation(
            state_obs, poses, self.pair
        )

        result = {
            "pair": self.pair,
            "scene_seed": self.scene_seed,
            "top_idx": self.top_idx,
            "success": success,
            "is_success": success,
            "wrong_order": wrong_order,
            "lifted": self.max_lift_cm >= 3.0,
            "wrong_lift": self.wrong_lift,
            "transported": self.transported,
            "max_lift_cm": self.max_lift_cm,
            "min_distance_cm": self.min_distance_cm,
            "episode_reward": self.total_reward,
            "decisions": self.decisions,
            "control_steps": length,
            "inference_s": self.inference_s,
            "simulation_s": self.simulation_s,
            **metrics
        }

        assert np.isfinite(reward)
        assert np.isfinite(features).all()

        return (
            features,
            float(reward),
            terminated,
            truncated,
            result
        )

    def close(self):

        if hasattr(self.sim._env, "close"):
            self.sim._env.close()


if __name__ == "__main__":

    import os
    import json
    from pathlib import Path
    from dsrl_sac import create_agent

    work = Path(os.environ["WORK"])

    checkpoint = (
        work / "checkpoints/fm_main/best.pt"
    )

    torch.set_num_threads(2)

    env = DSRLEnv(
        checkpoint,
        device="cuda",
        max_steps=250
    )

    try:

        obs, info = env.reset(seed=42)

        print("Initial scene:", info)
        print("Observation shape:", obs.shape)
        print("Noise action shape:", env.action_space.shape)

        print("\nTesting environment interaction")

        for i in range(10):

            noise = env.action_space.sample()

            obs, reward, term, trunc, info = env.step(noise)

            print(
                f"Decision {i+1} "
                f"reward={reward:.4f} "
                f"distance={info['distance_cm']:.2f}cm "
                f"lift={info['height_cm']:.2f}cm"
            )

            if term or trunc:
                break

        print(json.dumps(info, indent=2))

        print("\nTesting actual SAC updates")

        agent = create_agent(
            env,
            device="cpu",
            buffer_size=1000,
            batch_size=16,
            learning_starts=16
        )

        t0 = time.perf_counter()

        agent.learn(total_timesteps=40)

        elapsed = time.perf_counter() - t0

        print("Transitions:", agent.replay_buffer.size())
        print("Gradient updates:", agent._n_updates)
        print("Elapsed seconds:", round(elapsed, 2))

        print(
            "Transitions per second:",
            round(40 / elapsed, 3)
        )

        assert agent.replay_buffer.size() == 40
        assert agent._n_updates > 0

        print("DSRL ENVIRONMENT TEST PASSED")

    finally:
        env.close()

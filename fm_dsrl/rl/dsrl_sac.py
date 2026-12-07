import json
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from stable_baselines3 import SAC
from dsrl_policy import RL_OBS_DIM, NOISE_DIM

NOISE_BOUND = 1.5


def create_agent(
    env,
    device="cpu",
    seed=42,
    buffer_size=100000,
    batch_size=256,
    learning_starts=256,
    gradient_steps=1
):

    return SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=gradient_steps,
        ent_coef="auto",
        policy_kwargs={
            "net_arch": [256, 256],
            "n_critics": 2
        },
        device=device,
        seed=seed,
        verbose=0
    )


def save_agent(agent, directory, metadata=None):

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    latest = directory / "latest.json"

    # Alternate save locations so an interrupted save
    # leaves the preceding checkpoint available.
    slot = 0

    if latest.exists():
        previous = json.loads(latest.read_text())
        slot = 1 - previous["slot"]

    agent.save(
        str(directory / f"agent_{slot}.zip")
    )

    agent.save_replay_buffer(
        str(directory / f"buffer_{slot}.pkl")
    )

    record = {
        "slot": slot,
        "timesteps": agent.num_timesteps,
        "updates": agent._n_updates,
        "buffer_size": agent.replay_buffer.size(),
        "metadata": metadata or {}
    }

    temp = directory / "latest.tmp"
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(latest)

    print("Checkpoint saved:", agent.num_timesteps)


def load_agent(env, directory, device="cpu"):

    directory = Path(directory)

    record = json.loads(
        (directory / "latest.json").read_text()
    )

    slot = record["slot"]

    agent = SAC.load(
        str(directory / f"agent_{slot}.zip"),
        env=env,
        device=device
    )

    agent.load_replay_buffer(
        str(directory / f"buffer_{slot}.pkl")
    )

    assert agent.num_timesteps == record["timesteps"]
    assert agent.replay_buffer.size() == record["buffer_size"]

    print("Recovered timesteps:", agent.num_timesteps)
    print("Recovered transitions:", agent.replay_buffer.size())

    return agent


class TestEnv(gym.Env):

    def __init__(self):

        super().__init__()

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

        self.t = 0

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.t = 0

        obs = self.np_random.normal(
            size=RL_OBS_DIM
        ).astype(np.float32)

        return obs, {}

    def step(self, action):

        self.t += 1

        assert self.action_space.contains(action)

        reward = -float(np.mean(action ** 2))

        obs = self.np_random.normal(
            size=RL_OBS_DIM
        ).astype(np.float32)

        terminated = False
        truncated = self.t >= 20

        return obs, reward, terminated, truncated, {}


if __name__ == "__main__":

    torch.set_num_threads(2)

    env = TestEnv()

    directory = (
        Path(os.environ["WORK"])
        / "checkpoints/dsrl_cpu_test"
    )

    agent = create_agent(
        env,
        device="cpu",
        buffer_size=1000,
        batch_size=16,
        learning_starts=16
    )

    print("Observation dimensions:", RL_OBS_DIM)
    print("Noise dimensions:", NOISE_DIM)

    print(
        "Actor parameters:",
        sum(p.numel() for p in agent.actor.parameters())
    )

    print(
        "Critic parameters:",
        sum(p.numel() for p in agent.critic.parameters())
    )

    initial_weights = [
        p.detach().clone()
        for p in agent.actor.parameters()
    ]

    print("\nTesting SAC training...")

    agent.learn(total_timesteps=64)

    print("Transitions:", agent.replay_buffer.size())
    print("Gradient updates:", agent._n_updates)

    assert agent._n_updates > 0

    changed = any(
        not torch.equal(old, new)
        for old, new in zip(
            initial_weights,
            agent.actor.parameters()
        )
    )

    assert changed, "Actor did not update"

    print("Actor update verified")

    obs, _ = env.reset(seed=123)

    action, _ = agent.predict(
        obs,
        deterministic=True
    )

    assert action.shape == (NOISE_DIM,)
    assert np.isfinite(action).all()
    assert np.max(np.abs(action)) <= NOISE_BOUND

    print("Noise output shape:", action.shape)

    save_agent(agent, directory)

    restored = load_agent(
        env,
        directory,
        device="cpu"
    )

    restored_action, _ = restored.predict(
        obs,
        deterministic=True
    )

    np.testing.assert_allclose(
        action,
        restored_action,
        atol=1e-6
    )

    print("Checkpoint equivalence verified")

    restored.learn(
        total_timesteps=16,
        reset_num_timesteps=False
    )

    assert restored.num_timesteps == 80
    assert restored.replay_buffer.size() == 80

    save_agent(restored, directory)

    print("Training continuation verified")
    print("\nDSRL SAC TEST PASSED")

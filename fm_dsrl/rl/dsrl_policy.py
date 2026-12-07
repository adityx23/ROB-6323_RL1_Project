import os
import json
from pathlib import Path

import numpy as np
import torch

from fm_core import FlowPolicy, HORIZON

WORK = Path(os.environ["WORK"])

ACTION_DIM = 7
NOISE_DIM = HORIZON * ACTION_DIM
RL_OBS_DIM = 51


class FrozenFM:

    def __init__(self, checkpoint, device="cuda"):

        self.device = torch.device(device)

        ckpt = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        self.step = ckpt["step"]
        self.palette = ckpt["config"]["palette"]

        self.model = FlowPolicy()

        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        self.stats = {
            k: v.to(self.device)
            for k, v in ckpt["stats"].items()
        }

        print("Loaded checkpoint step:", self.step)
        print("Validation loss:", ckpt["validation_loss"])
        print("Device:", self.device)

    def goal(self, pair):

        g = np.zeros(18, dtype=np.float32)

        g[self.palette.index(pair[0])] = 1
        g[9 + self.palette.index(pair[1])] = 1

        return g

    def normalize_state(self, state):

        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )

        return (
            state - self.stats["state_mean"]
        ) / self.stats["state_std"]

    @torch.no_grad()
    def encode(self, obs, pair):

        images = np.stack([
            obs["observation/front"],
            obs["observation/wrist"]
        ])

        images = torch.from_numpy(images).to(self.device)
        images = images.permute(0, 3, 1, 2)[None]

        state = self.normalize_state(
            obs["observation/state"]
        )[None]

        goal = torch.from_numpy(
            self.goal(pair)
        ).to(self.device)[None]

        return self.model.encode(
            images, state, goal
        )

    @torch.no_grad()
    def decode(self, context, noise):

        noise = torch.as_tensor(
            noise,
            dtype=torch.float32,
            device=self.device
        ).reshape(1, HORIZON, ACTION_DIM)

        actions = self.model.sample(
            context,
            noise=noise,
            steps=10
        )

        actions = (
            actions * self.stats["action_std"]
            + self.stats["action_mean"]
        )

        result = actions[0].cpu().numpy()

        if not np.isfinite(result).all():
            raise ValueError("Nonfinite actions")

        return result

    def baseline(self, obs, pair, generator=None):

        context = self.encode(obs, pair)

        noise = torch.randn(
            1, HORIZON, ACTION_DIM,
            device=self.device,
            generator=generator
        )

        return self.decode(context, noise)

    def rl_observation(self, obs, poses, pair):

        # Poses must be ordered as requested top, bottom.
        # Each pose contains xyz and a quaternion.

        state = self.normalize_state(
            obs["observation/state"]
        ).cpu().numpy()

        poses = np.asarray(
            poses, dtype=np.float32
        ).reshape(14)

        goal = self.goal(pair)

        features = np.concatenate([
            state,
            poses,
            goal
        ]).astype(np.float32)

        assert features.shape == (RL_OBS_DIM,)
        assert np.isfinite(features).all()

        return features


if __name__ == "__main__":

    torch.set_num_threads(2)

    checkpoint = WORK / "checkpoints/fm_main/best.pt"

    policy = FrozenFM(checkpoint, device="cpu")

    split = json.loads(
        (WORK / "data/split.json").read_text()
    )

    episode = split["val"][0]

    data = np.load(
        WORK / f"data/processed/episode_{episode:06d}.npy",
        mmap_mode="r"
    )

    sample = data[0]

    obs = {
        "observation/front": sample["images"][0].copy(),
        "observation/wrist": sample["images"][1].copy(),
        "observation/state": sample["state"].copy()
    }

    pair = (
        policy.palette[np.argmax(sample["goal"][:9])],
        policy.palette[np.argmax(sample["goal"][9:])]
    )

    print("Test goal:", pair)

    context = policy.encode(obs, pair)

    rng = torch.Generator().manual_seed(42)

    noise = torch.randn(
        NOISE_DIM, generator=rng
    )

    actions = policy.decode(context, noise)

    print("Context shape:", context.shape)
    print("Noise dimensions:", NOISE_DIM)
    print("Action shape:", actions.shape)

    baseline_rng = torch.Generator().manual_seed(42)

    baseline = policy.baseline(
        obs, pair, generator=baseline_rng
    )

    np.testing.assert_allclose(
        actions, baseline, atol=1e-6
    )

    print("Baseline equivalence passed")

    different_noise = torch.randn(NOISE_DIM)

    alternative = policy.decode(
        context, different_noise
    )

    difference = np.abs(
        actions[:5] - alternative[:5]
    ).mean(axis=0)

    print("Noise sensitivity by action dimension:")
    print(difference)

    assert np.any(difference > 1e-6)

    dummy_poses = np.zeros((2, 7), dtype=np.float32)

    features = policy.rl_observation(
        obs, dummy_poses, pair
    )

    print("RL observation shape:", features.shape)

    trainable = sum(
        p.numel()
        for p in policy.model.parameters()
        if p.requires_grad
    )

    print("Trainable base policy parameters:", trainable)

    assert trainable == 0

    print("DSRL POLICY INTERFACE TEST PASSED")

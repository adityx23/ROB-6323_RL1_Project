import os
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from fm_core import FlowPolicy, HORIZON

ROOT = Path(os.environ["WORK"]) / "data"
DATA = ROOT / "processed"
STATS = ROOT / "fm_stats.npz"
INDEX = ROOT / "fm_index.npz"


def episode_path(ep):
    return DATA / f"episode_{ep:06d}.npy"


@lru_cache(maxsize=768)
def load_episode(ep):
    return np.load(episode_path(ep), mmap_mode="r")


def prepare_index():

    split = json.loads(
        (ROOT / "split.json").read_text()
    )

    train = set(split["train"])
    val = set(split["val"])

    assert train.isdisjoint(val)

    episodes = sorted(train | val)

    states = []
    actions = []
    lengths = []
    training_mask = []

    for ep in tqdm(episodes, desc="Indexing episodes"):

        data = np.load(
            episode_path(ep),
            mmap_mode="r"
        )

        assert len(data) > 0

        states.append(data["state"].copy())
        actions.append(data["action"].copy())
        lengths.append(len(data))
        training_mask.append(ep in train)

    states = np.concatenate(states)
    actions = np.concatenate(actions)

    lengths = np.asarray(lengths)
    episodes = np.asarray(episodes)

    train_frames = np.repeat(
        training_mask, lengths
    )

    s = states[train_frames].astype(np.float64)
    a = actions[train_frames].astype(np.float64)

    stats = {
        "state_mean": s.mean(0),
        "state_std": np.maximum(s.std(0), 1e-6),
        "action_mean": a.mean(0),
        "action_std": np.maximum(a.std(0), 1e-6)
    }

    stats = {
        k: v.astype(np.float32)
        for k, v in stats.items()
    }

    with open(STATS.with_suffix(".tmp"), "wb") as f:
        np.savez(f, **stats)

    os.replace(STATS.with_suffix(".tmp"), STATS)

    with open(INDEX.with_suffix(".tmp"), "wb") as f:
        np.savez(
            f,
            states=states,
            actions=actions,
            episodes=episodes,
            lengths=lengths,
            train_frames=train_frames
        )

    os.replace(INDEX.with_suffix(".tmp"), INDEX)

    print("\nIndex and normalization saved")
    print("Training frames:", train_frames.sum())
    print("Validation frames:", (~train_frames).sum())
    print("Action mean:", stats["action_mean"])
    print("Action std:", stats["action_std"])


class StackDataset(Dataset):

    def __init__(self, split="train"):

        assert split in ("train", "val")

        with np.load(INDEX) as idx:
            self.states = idx["states"]
            self.actions = idx["actions"]
            self.episodes = idx["episodes"]
            self.lengths = idx["lengths"]
            mask = idx["train_frames"]

        with np.load(STATS) as stats:
            self.sm = stats["state_mean"]
            self.ss = stats["state_std"]
            self.am = stats["action_mean"]
            self.astd = stats["action_std"]

        self.ends = np.cumsum(self.lengths)
        self.starts = self.ends - self.lengths

        self.indices = np.flatnonzero(
            mask if split == "train" else ~mask
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        frame = int(self.indices[idx])

        e = int(np.searchsorted(
            self.ends, frame, side="right"
        ))

        ep = int(self.episodes[e])
        local_frame = frame - self.starts[e]

        data = load_episode(ep)

        images = data["images"][local_frame].copy()
        images = images.transpose(0, 3, 1, 2)

        goal = data["goal"][local_frame].copy()

        state = (
            self.states[frame] - self.sm
        ) / self.ss

        # Repeat the final action near episode boundaries.
        rows = np.minimum(
            frame + np.arange(HORIZON),
            self.ends[e] - 1
        )

        actions = (
            self.actions[rows] - self.am
        ) / self.astd

        return (
            torch.from_numpy(images),
            torch.from_numpy(state),
            torch.from_numpy(goal),
            torch.from_numpy(actions)
        )


if __name__ == "__main__":

    torch.set_num_threads(2)

    if not INDEX.exists() or not STATS.exists():
        prepare_index()

    train = StackDataset("train")
    val = StackDataset("val")

    print("\nTraining samples:", len(train))
    print("Validation samples:", len(val))

    assert len(train) + len(val) == 291872

    loader = DataLoader(
        train,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    images, states, goals, actions = next(iter(loader))

    print("\nImages:", images.shape)
    print("States:", states.shape)
    print("Goals:", goals.shape)
    print("Actions:", actions.shape)

    assert images.shape == (4, 2, 3, 128, 128)
    assert states.shape == (4, 19)
    assert goals.shape == (4, 18)
    assert actions.shape == (4, 30, 7)

    assert torch.all(goals[:, :9].sum(1) == 1)
    assert torch.all(goals[:, 9:].sum(1) == 1)

    assert torch.isfinite(states).all()
    assert torch.isfinite(actions).all()

    model = FlowPolicy()

    loss = model.loss(
        images, states, goals, actions
    )

    assert torch.isfinite(loss)

    loss.backward()

    print("\nReal-data test loss:", loss.item())

    # Verify normalization can be reversed.
    first_action = train[0][3][0].numpy()

    restored = (
        first_action * train.astd + train.am
    )

    original = train.actions[train.indices[0]]

    np.testing.assert_allclose(
        restored, original, atol=1e-5
    )

    # Verify that the last sample repeats its final action.
    last_actions = train[len(train)-1][3]

    assert torch.allclose(
        last_actions,
        last_actions[0].expand_as(last_actions)
    )

    print("Action normalization test passed")
    print("Episode boundary test passed")
    print("REAL DATA TEST PASSED")

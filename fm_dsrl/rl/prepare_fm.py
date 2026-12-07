import os
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = Path(os.environ["WORK"]) / "data"
RAW = ROOT / "raw"
OUT = ROOT / "processed"

OUT.mkdir(parents=True, exist_ok=True)

COLORS = [
    "red", "blue", "green", "yellow", "purple",
    "orange", "cyan", "pink", "brown"
]

split = json.loads((ROOT / "split.json").read_text())
train = set(split["train"])
val = set(split["val"])

assert train.isdisjoint(val)

tasks = {}

for line in (RAW / "meta/tasks.jsonl").read_text().splitlines():
    item = json.loads(line)

    match = re.fullmatch(
        r"stack the (\w+) cube on top of the (\w+) cube",
        item["task"].strip().lower()
    )

    if match is None:
        raise ValueError(item["task"])

    top, bottom = match.groups()

    goal = np.zeros(18, dtype=np.float32)
    goal[COLORS.index(top)] = 1
    goal[9 + COLORS.index(bottom)] = 1

    tasks[item["task_index"]] = goal

dtype = np.dtype([
    ("images", np.uint8, (2, 128, 128, 3)),
    ("state", np.float32, (19,)),
    ("goal", np.float32, (18,)),
    ("action", np.float32, (7,))
])

files = sorted(RAW.glob("data/*/*.parquet"))

print("Episodes:", len(files))
print("Output:", OUT)
print("Starting preprocessing...", flush=True)

total_frames = 0

for path in tqdm(files):
    episode = int(path.stem.split("_")[-1])

    assert episode in train or episode in val

    output = OUT / f"episode_{episode:06d}.npy"

    if output.exists():
        data = np.load(output, mmap_mode="r")
        assert data.dtype == dtype
        total_frames += len(data)
        del data
        continue

    table = pq.read_table(path)
    n = len(table)

    assert np.array_equal(
        table["frame_index"].to_numpy(),
        np.arange(n)
    )

    data = np.empty(n, dtype=dtype)

    data["state"] = np.asarray(
        table["observation.state"].to_pylist(),
        dtype=np.float32
    )

    data["action"] = np.asarray(
        table["action"].to_pylist(),
        dtype=np.float32
    )

    task = table["task_index"][0].as_py()
    data["goal"] = tasks[task]

    assert np.isfinite(data["state"]).all()
    assert np.isfinite(data["action"]).all()

    for cam, name in enumerate(["front", "wrist"]):

        images = table[f"observation.images.{name}"].to_pylist()

        for i, image in enumerate(images):
            encoded = np.frombuffer(
                image["bytes"], dtype=np.uint8
            )

            decoded = cv2.imdecode(
                encoded, cv2.IMREAD_COLOR
            )

            if decoded is None or decoded.shape != (128, 128, 3):
                raise ValueError(
                    f"Invalid image in episode {episode}, frame {i}"
                )

            data["images"][i, cam] = cv2.cvtColor(
                decoded, cv2.COLOR_BGR2RGB
            )

    temp = output.with_suffix(".tmp")

    with open(temp, "wb") as f:
        np.save(f, data)

    os.replace(temp, output)

    total_frames += n

assert total_frames == 291872

print("\nPREPROCESSING COMPLETE")
print("Episodes:", len(files))
print("Frames:", total_frames)
print("Training episodes:", len(train))
print("Validation episodes:", len(val))
print("Saved to:", OUT)

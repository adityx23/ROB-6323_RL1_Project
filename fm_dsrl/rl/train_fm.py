import argparse
import os
import time
import json
import hashlib
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader

from fm_core import FlowPolicy, HORIZON
from fm_data import StackDataset, ROOT, STATS


parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run", default="fm_main")
parser.add_argument("--save-every", type=int, default=100)
parser.add_argument("--log-every", type=int, default=25)
parser.add_argument("--val-batches", type=int, default=10)
parser.add_argument("--cpu", action="store_true")
args = parser.parse_args()

WORK = Path(os.environ["WORK"])
OUT = WORK / "checkpoints" / args.run
OUT.mkdir(parents=True, exist_ok=True)

LATEST = OUT / "latest.pt"
BEST = OUT / "best.pt"
LOG = OUT / "metrics.jsonl"

if not args.cpu and not torch.cuda.is_available():
    raise RuntimeError("GPU unavailable. Use --cpu for testing.")

device = torch.device("cpu" if args.cpu else "cuda")
gpu = device.type == "cuda"

torch.manual_seed(args.seed)
np.random.seed(args.seed)

if gpu:
    print("GPU:", torch.cuda.get_device_name(0))
    torch.set_float32_matmul_precision("high")
else:
    torch.set_num_threads(2)

print("Device:", device)
print("Run directory:", OUT)

train = StackDataset("train")
val = StackDataset("val")

model = FlowPolicy().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.lr,
    weight_decay=1e-4
)

with np.load(STATS) as f:
    stats = {
        k: torch.from_numpy(f[k].copy())
        for k in f.files
    }

config = {
    "horizon": HORIZON,
    "batch": args.batch,
    "lr": args.lr,
    "seed": args.seed,
    "val_batches": args.val_batches,
    "device": device.type,
    "action_representation": "normalized_absolute",
    "palette": [
        "red", "blue", "green", "yellow", "purple",
        "orange", "cyan", "pink", "brown"
    ],
    "split_hash": hashlib.sha256(
        (ROOT / "split.json").read_bytes()
    ).hexdigest()
}

start = 0
best_loss = float("inf")

if LATEST.exists():

    print("Loading previous checkpoint")

    ckpt = torch.load(
        LATEST,
        map_location="cpu",
        weights_only=True
    )

    if ckpt["config"] != config:
        raise ValueError(
            "Training configuration changed. "
            "Use a new --run name."
        )

    for key in stats:
        if not torch.equal(stats[key], ckpt["stats"][key]):
            raise ValueError("Normalization statistics changed")

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    start = ckpt["step"]
    best_loss = ckpt["best_loss"]

    torch.set_rng_state(ckpt["cpu_rng"])

    if gpu:
        torch.cuda.set_rng_state(ckpt["cuda_rng"])

    print("Resuming at step", start + 1)


def atomic_save(obj, path):

    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def log(metrics):

    with LOG.open("a") as f:
        f.write(json.dumps(metrics) + "\n")

    print(json.dumps(metrics), flush=True)


def transfer(batch):

    return tuple(
        x.to(device, non_blocking=gpu)
        for x in batch
    )


class BatchSampler:

    def __iter__(self):

        for step in range(start + 1, args.steps + 1):

            rng = np.random.default_rng(
                [args.seed, step]
            )

            yield rng.integers(
                0, len(train), size=args.batch
            ).tolist()

    def __len__(self):
        return max(0, args.steps - start)


generator = torch.Generator().manual_seed(args.seed)

loader = DataLoader(
    train,
    batch_sampler=BatchSampler(),
    num_workers=args.workers,
    pin_memory=gpu,
    generator=generator
)

# Use identical validation examples at every evaluation.
rng = np.random.default_rng(12345)

val_ids = rng.integers(
    0, len(val),
    size=args.batch * args.val_batches
).tolist()

val_loader = DataLoader(
    val,
    batch_size=args.batch,
    sampler=val_ids,
    num_workers=0,
    generator=generator
)

print("Preparing fixed validation batches...")
val_batches = list(val_loader)


@torch.no_grad()
def validate():

    model.eval()

    losses = []

    devices = [torch.cuda.current_device()] if gpu else []

    with torch.random.fork_rng(devices=devices):

        torch.manual_seed(12345)

        for batch in val_batches:

            images, states, goals, actions = transfer(batch)

            loss = model.loss(
                images, states, goals, actions
            )

            losses.append(loss.item())

    model.train()

    return float(np.mean(losses))


def save_checkpoint(step, validation_loss):

    global best_loss

    improved = validation_loss < best_loss

    if improved:
        best_loss = validation_loss

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_loss": best_loss,
        "validation_loss": validation_loss,
        "config": config,
        "stats": stats,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state() if gpu else None
        )
    }

    if improved:
        atomic_save(checkpoint, BEST)
        print("New best checkpoint saved")

    atomic_save(checkpoint, LATEST)


print("Training samples:", len(train))
print("Validation samples:", len(val))
print("Target steps:", args.steps)
print("Batch size:", args.batch)

model.train()

if gpu:
    torch.cuda.reset_peak_memory_stats()

losses = []
data_wait = 0.0
iterator = iter(loader)
timer = time.perf_counter()

for step in range(start + 1, args.steps + 1):

    t0 = time.perf_counter()

    batch = next(iterator)

    data_wait += time.perf_counter() - t0

    images, states, goals, actions = transfer(batch)

    optimizer.zero_grad(set_to_none=True)

    context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if gpu else nullcontext()
    )

    with context:

        loss = model.loss(
            images, states, goals, actions
        )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True
    )

    optimizer.step()

    losses.append(loss.detach())

    save_now = (
        step % args.save_every == 0
        or step == args.steps
    )

    if step % args.log_every == 0 or save_now:

        mean_loss = torch.stack(losses).mean().item()

        if gpu:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - timer

        metrics = {
            "step": step,
            "train_loss": round(mean_loss, 6),
            "steps_per_sec": round(len(losses) / elapsed, 3),
            "samples_per_sec": round(
                len(losses) * args.batch / elapsed, 2
            ),
            "data_wait_sec": round(data_wait, 3),
            "peak_vram_gb": round(
                torch.cuda.max_memory_allocated() / 1e9, 3
            ) if gpu else 0
        }

        if save_now:

            validation_loss = validate()

            if not np.isfinite(validation_loss):
                raise RuntimeError("Nonfinite validation loss")

            save_checkpoint(step, validation_loss)

            metrics["val_loss"] = round(validation_loss, 6)
            metrics["best_loss"] = round(best_loss, 6)

        log(metrics)

        losses.clear()
        data_wait = 0.0
        timer = time.perf_counter()

print("TRAINING COMPLETE")
print("Best validation loss:", best_loss)
print("Checkpoints:", OUT)

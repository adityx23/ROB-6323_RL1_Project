"""Train RoboVerse's flow-matching DiT policy on the local colored LeRobot dataset."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from roboverse_fm import (
    CAMERA_KEYS,
    LeRobotFlowDataset,
    create_policy,
    load_metadata,
    make_normalizer,
    make_shape_meta,
)


def move_batch(batch, device):
    return {
        "obs": {key: value.to(device, non_blocking=True) for key, value in batch["obs"].items()},
        "action": batch["action"].to(device, non_blocking=True),
    }


def save_checkpoint(path, *, step, policy, optimizer, scheduler, task_prompts, shape_meta, model_config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save({
        "format": "roboverse-fm-dit-lerobot-v1",
        "global_step": step,
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "task_prompts": task_prompts,
        "shape_meta": shape_meta,
        "model_config": model_config,
    }, temp)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--n-action-steps", type=int, default=5)
    parser.add_argument("--n-obs-steps", type=int, default=1)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--validation-episodes", type=float, default=0.05)
    parser.add_argument("--validation-batches", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--archive-every", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("RoboVerse FM-DiT training is configured for a CUDA GPU")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    latest_path = checkpoint_dir / "latest.pt"
    metadata = load_metadata(args.dataset)
    task_prompts = [metadata.tasks[index] for index in sorted(metadata.tasks)]
    task_to_index = {prompt: index for index, prompt in enumerate(task_prompts)}
    episode_ids = np.arange(metadata.total_episodes)
    split_rng = np.random.default_rng(args.seed)
    split_rng.shuffle(episode_ids)
    n_val = max(1, int(round(len(episode_ids) * args.validation_episodes)))
    val_ids = sorted(episode_ids[:n_val].tolist())
    train_ids = sorted(episode_ids[n_val:].tolist())

    train_dataset = LeRobotFlowDataset(args.dataset, train_ids, args.horizon, task_to_index, metadata.fps)
    val_dataset = LeRobotFlowDataset(args.dataset, val_ids, args.horizon, task_to_index, metadata.fps)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
    )
    if len(train_loader) == 0:
        raise RuntimeError("No full training batch could be formed from the selected episodes")

    image_h, image_w, _ = metadata.features[CAMERA_KEYS["front_cam"]]["shape"]
    state_dim = metadata.features["observation.state"]["shape"][0]
    shape_meta = make_shape_meta(state_dim, len(task_prompts), image_h, image_w)
    model_config = {
        "horizon": args.horizon,
        "n_action_steps": args.n_action_steps,
        "n_obs_steps": args.n_obs_steps,
        "num_inference_steps": args.num_inference_steps,
    }
    policy = create_policy(shape_meta, **model_config)
    policy.set_normalizer(make_normalizer(metadata.stats, len(task_prompts)))
    device = torch.device("cuda")
    policy.to(device).train()
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.learning_rate, betas=(0.95, 0.999), weight_decay=1e-6,
    )

    def lr_scale(step):
        if step < args.warmup_steps:
            return max(1, step) / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    start_step = 0
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"No resumable checkpoint at {latest_path}")
        resume = torch.load(latest_path, map_location="cpu", weights_only=False)
        if resume["task_prompts"] != task_prompts:
            raise ValueError("Resume checkpoint task list differs from the current dataset")
        policy.load_state_dict(resume["policy_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        start_step = int(resume["global_step"])

    config_record = {
        "source_repo": "RoboVerseOrg/RoboVerse roboverse_learn/il/policies/fm/fm_dit_image_policy.py",
        "dataset": str(args.dataset), "episodes": metadata.total_episodes, "frames": metadata.total_frames,
        "task_prompts": task_prompts, "camera_keys": list(CAMERA_KEYS.values()),
        "action_representation": "absolute 6-joint targets plus absolute gripper target",
        "conditioning": "one-hot task prompt feature",
        "train_episodes": len(train_ids), "validation_episodes": len(val_ids),
        "steps": args.steps, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        **model_config,
    }
    (output / "config.json").write_text(json.dumps(config_record, indent=2) + "\n")
    log_path = output / "metrics.jsonl"
    mode = "a" if args.resume else "w"
    step = start_step
    train_iterator = iter(train_loader)
    start_time = time.time()
    with log_path.open(mode, buffering=1) as log:
        while step < args.steps:
            try:
                cpu_batch = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                cpu_batch = next(train_iterator)
            batch = move_batch(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = policy.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % 100 == 0 or step == args.steps:
                record = {
                    "step": step, "train_loss": float(loss.detach()),
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_hours": (time.time() - start_time) / 3600,
                }
                if step % args.checkpoint_every == 0 or step == args.steps:
                    policy.eval()
                    val_losses = []
                    with torch.inference_mode():
                        for val_idx, val_cpu_batch in enumerate(val_loader):
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                val_losses.append(float(policy.compute_loss(move_batch(val_cpu_batch, device))))
                            if val_idx + 1 >= args.validation_batches:
                                break
                    policy.train()
                    if val_losses:
                        record["validation_loss"] = float(np.mean(val_losses))
                    log.write(json.dumps(record) + "\n")
                    print(record, flush=True)
                    save_checkpoint(
                        latest_path, step=step, policy=policy, optimizer=optimizer, scheduler=scheduler,
                        task_prompts=task_prompts, shape_meta=shape_meta, model_config=model_config,
                    )
                    if step % args.archive_every == 0 or step == args.steps:
                        save_checkpoint(
                            checkpoint_dir / f"step_{step:05d}.pt", step=step, policy=policy,
                            optimizer=optimizer, scheduler=scheduler, task_prompts=task_prompts,
                            shape_meta=shape_meta, model_config=model_config,
                        )
                else:
                    log.write(json.dumps(record) + "\n")
                    print(record, flush=True)

    print(f"Finished at step {step}; latest checkpoint: {latest_path}", flush=True)


if __name__ == "__main__":
    main()

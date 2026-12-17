"""Measure whether ACT's CVAE latent changes puck-policy action chunks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from sim.act_adapter import CAMERA_NAMES, load_adapter
from sim.train_act import load_episodes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints/act_puck_launch_3demo_100ep/policy_epoch_060.pt"
DEFAULT_DATASET = ROOT / "datasets/puck_launch_act_v1"
DEFAULT_OUTPUT = ROOT / "outputs/diagnostics/act_latent_sensitivity_puck_act60"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--random-latents-per-observation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.random_latents_per_observation < 1:
        parser.error("random-latents-per-observation must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    rng = np.random.default_rng(args.seed)
    adapter = load_adapter(args.checkpoint, device=args.device)
    episodes = load_episodes(args.dataset_dir)
    action_std = np.asarray(adapter.action_std.detach().cpu(), dtype=np.float64)[:6]
    records: list[dict[str, object]] = []
    for episode_index, episode in enumerate(episodes):
        length = int(episode["qpos"].shape[0])
        timesteps = sorted(set((0, length // 3, (2 * length) // 3)))
        for timestep in timesteps:
            images = {name: episode[name][timestep] for name in CAMERA_NAMES}
            qpos = episode["qpos"][timestep]
            baseline = adapter.predict_chunk_continuous(
                images, qpos[:6], float(qpos[6]), latent_sample=np.zeros(32, dtype=np.float32)
            )
            baseline_binary = baseline[:, 6] >= 0.5
            for sample_index in range(args.random_latents_per_observation):
                latent = rng.standard_normal(32).astype(np.float32)
                steered = adapter.predict_chunk_continuous(
                    images, qpos[:6], float(qpos[6]), latent_sample=latent
                )
                joint_delta = steered[:, :6] - baseline[:, :6]
                records.append({
                    "episode_index": episode_index,
                    "timestep": timestep,
                    "latent_sample": sample_index,
                    "latent_norm": float(np.linalg.norm(latent)),
                    "joint_chunk_rms_rad": float(np.sqrt(np.mean(np.square(joint_delta)))),
                    "joint_first_action_rms_rad": float(np.sqrt(np.mean(np.square(joint_delta[0])))),
                    "joint_chunk_rms_normalized": float(
                        np.sqrt(np.mean(np.square(joint_delta / np.maximum(action_std, 1e-6))))
                    ),
                    "gripper_chunk_mean_abs_delta": float(np.mean(np.abs(steered[:, 6] - baseline[:, 6]))),
                    "gripper_binary_change_fraction": float(np.mean((steered[:, 6] >= 0.5) != baseline_binary)),
                    "all_actions_finite": bool(np.isfinite(steered).all()),
                })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "latent_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    joint_rms = np.asarray([row["joint_chunk_rms_rad"] for row in records], dtype=np.float64)
    normalized = np.asarray([row["joint_chunk_rms_normalized"] for row in records], dtype=np.float64)
    grip_delta = np.asarray([row["gripper_chunk_mean_abs_delta"] for row in records], dtype=np.float64)
    grip_changes = np.asarray([row["gripper_binary_change_fraction"] for row in records], dtype=np.float64)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset_dir.resolve()),
        "device": str(adapter.device),
        "latent_dim": int(adapter.model.latent_dim),
        "default_inference_latent": "zero vector",
        "test_latent_distribution": "standard normal N(0,I), matching the ACT CVAE prior regularizer",
        "observations_tested": len(episodes) * 3,
        "random_latents_per_observation": args.random_latents_per_observation,
        "latent_draws": len(records),
        "joint_chunk_rms_delta_rad": {
            "mean": float(joint_rms.mean()),
            "median": float(np.median(joint_rms)),
            "p95": float(np.percentile(joint_rms, 95)),
            "max": float(joint_rms.max()),
        },
        "joint_chunk_rms_delta_normalized_by_dataset_std": {
            "mean": float(normalized.mean()),
            "median": float(np.median(normalized)),
            "p95": float(np.percentile(normalized, 95)),
        },
        "gripper_chunk_mean_absolute_score_delta": float(grip_delta.mean()),
        "fraction_of_chunk_gripper_bits_changed_vs_zero_latent": float(grip_changes.mean()),
        "all_actions_finite": all(bool(row["all_actions_finite"]) for row in records),
        "diagnostic_csv": str(csv_path.resolve()),
        "seed": args.seed,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

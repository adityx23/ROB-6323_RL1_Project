"""Train the official ACT policy on the project's UR5e demonstrations."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Normalize

from sim.act_adapter import CAMERA_NAMES, ROOT, build_act_model, make_model_config


DEFAULT_DATA = ROOT / "datasets" / "act_hdf5_aligned"
DEFAULT_OUTPUT = ROOT / "checkpoints" / "act_ur5e"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def load_episodes(dataset_dir: Path) -> list[dict[str, np.ndarray]]:
    """Load the small demonstration set once, keeping camera arrays as uint8."""
    episodes = []
    for index in range(10000):
        path = dataset_dir / f"episode_{index}.hdf5"
        if not path.exists():
            break
        with h5py.File(path, "r") as root:
            episode = {
                "qpos": root["observations/qpos"][:].astype(np.float32),
                "action": root["action"][:].astype(np.float32),
                **{
                    camera: root[f"observations/images/{camera}"][:]
                    for camera in CAMERA_NAMES
                },
            }
        if episode["qpos"].shape[1] != 7 or episode["action"].shape[1] != 7:
            raise ValueError(f"{path.name} must contain seven-dimensional state and actions")
        if any(episode[camera].shape[1:] != (128, 128, 3) for camera in CAMERA_NAMES):
            raise ValueError(f"{path.name} images must be 128x128 RGB")
        episodes.append(episode)
    if not episodes:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {dataset_dir}")
    return episodes


class ActionChunkDataset(Dataset):
    def __init__(
        self,
        episodes: list[dict[str, np.ndarray]],
        episode_ids: list[int],
        normalization: dict[str, np.ndarray],
        chunk_size: int,
    ) -> None:
        self.episodes = episodes
        self.episode_ids = episode_ids
        self.normalization = normalization
        self.chunk_size = chunk_size
        self.samples = [
            (episode_id, timestep)
            for episode_id in episode_ids
            for timestep in range(episodes[episode_id]["action"].shape[0])
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        episode_id, timestep = self.samples[index]
        episode = self.episodes[episode_id]
        qpos = (episode["qpos"][timestep] - self.normalization["qpos_mean"]) / self.normalization["qpos_std"]

        action = np.zeros((self.chunk_size, 7), dtype=np.float32)
        is_pad = np.ones(self.chunk_size, dtype=np.bool_)
        count = min(self.chunk_size, episode["action"].shape[0] - timestep)
        action[:count] = (
            episode["action"][timestep:timestep + count] - self.normalization["action_mean"]
        ) / self.normalization["action_std"]
        is_pad[:count] = False

        camera_images = np.stack(
            [episode[name][timestep] for name in CAMERA_NAMES], axis=0
        )
        image = torch.from_numpy(camera_images).permute(0, 3, 1, 2).float() / 255.0
        return (
            image,
            torch.from_numpy(qpos.astype(np.float32)),
            torch.from_numpy(action),
            torch.from_numpy(is_pad),
        )


def masked_act_loss(model, image_normalize, batch, kl_weight: float):
    images, qpos, actions, is_pad = batch
    images = image_normalize(images)
    prediction, _, (mu, logvar) = model(qpos, images, None, actions, is_pad)
    per_element_l1 = torch.nn.functional.l1_loss(prediction, actions, reduction="none")
    valid = (~is_pad).unsqueeze(-1).expand_as(per_element_l1)
    l1 = per_element_l1.masked_select(valid).mean()
    first_l1 = per_element_l1[:, 0].mean()
    kld = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()
    return l1 + kl_weight * kld, l1.detach(), first_l1.detach(), kld.detach()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--feedforward-dim", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--decoder-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="0 uses every training sample once per epoch.")
    parser.add_argument("--pretrained-backbone", action="store_true", help="Initialize the ResNet-18 vision trunk with ImageNet weights.")
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize ACT weights and normalization from a saved project checkpoint; optimizer state starts fresh.")
    parser.add_argument("--previous-gripper-observation", action="store_true")
    parser.add_argument("--save-optimizer", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--restore-optimizer", action="store_true", help="Restore AdamW from --init-checkpoint for continuation")
    parser.add_argument("--eval-drawer", action="store_true", help="Evaluate every saved checkpoint on all drawer training handle positions.")
    parser.add_argument("--eval-drawer-time-limit", type=float, default=25.0)
    parser.add_argument("--eval-drawer-control-rate", type=float, default=6.25)
    parser.add_argument("--eval-puck", action="store_true", help="Evaluate every saved checkpoint on the center and ±22 cm puck starts.")
    parser.add_argument("--eval-puck-time-limit", type=float, default=8.0)
    parser.add_argument("--eval-puck-control-rate", type=float, default=12.5)
    args = parser.parse_args()
    if args.restore_optimizer and not args.init_checkpoint:
        parser.error("--restore-optimizer requires --init-checkpoint")
    if args.checkpoint_every < 1:
        parser.error("checkpoint-every must be positive")
    if args.epochs < 1 or args.batch_size < 1 or args.chunk_size < 1:
        parser.error("epochs, batch size, and chunk size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    episodes = load_episodes(args.dataset_dir)
    init_package = None
    if args.init_checkpoint is not None:
        if not args.init_checkpoint.is_file():
            parser.error(f"initialization checkpoint not found: {args.init_checkpoint}")
        init_package = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        source_config = init_package.get("model_config")
        if not isinstance(source_config, dict) or "model_state_dict" not in init_package:
            parser.error("initialization checkpoint is missing ACT model configuration or weights")
        # Match architecture and chunking exactly to the source weights.
        args.chunk_size = int(source_config["chunk_size"])
        args.hidden_dim = int(source_config["hidden_dim"])
        args.feedforward_dim = int(source_config["feedforward_dim"])
        args.heads = int(source_config["heads"])
        args.encoder_layers = int(source_config["encoder_layers"])
        args.decoder_layers = int(source_config["decoder_layers"])
        args.dropout = float(source_config["dropout"])
        args.pretrained_backbone = bool(source_config.get("pretrained_backbone", False))
    metadata_path = next(
        (path for path in (args.dataset_dir / "act_dataset.json", args.dataset_dir / "metadata.json") if path.exists()),
        None,
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path else {}
    aligned = (
        metadata.get("action_timing") == "source row t+1 drives interval after observation t"
        or metadata.get("action_alignment")
        == "action[t] is measured joint position and gripper state from observation t+1"
    )
    if init_package and init_package.get("previous_gripper_observation"):
        args.previous_gripper_observation = True
    if aligned:
        args.previous_gripper_observation = True
    elif args.previous_gripper_observation:
        for episode in episodes:
            episode["qpos"][1:, 6] = episode["action"][:-1, 6]
            episode["qpos"][0, 6] = 0.0
    episode_names = [
        item["source"] for item in metadata.get("episode_order", [])
    ] or [f"episode_{i}" for i in range(len(episodes))]
    if len(episode_names) != len(episodes):
        episode_names = [f"episode_{i}" for i in range(len(episodes))]
    train_ids = list(range(len(episodes)))

    if init_package is not None:
        # Keep the feature/action coordinate frame used to train the source
        # policy. Recomputing statistics from only the corner demos would
        # silently shift both inputs and action targets during fine-tuning.
        normalization = {
            key: np.asarray(init_package["normalization"][key], dtype=np.float32)
            for key in ("qpos_mean", "qpos_std", "action_mean", "action_std")
        }
    else:
        train_qpos = np.concatenate([episodes[i]["qpos"] for i in train_ids])
        train_actions = np.concatenate([episodes[i]["action"] for i in train_ids])
        normalization = {
            "qpos_mean": train_qpos.mean(axis=0).astype(np.float32),
            "qpos_std": np.maximum(train_qpos.std(axis=0), 1e-2).astype(np.float32),
            "action_mean": train_actions.mean(axis=0).astype(np.float32),
            "action_std": np.maximum(train_actions.std(axis=0), 1e-2).astype(np.float32),
        }

    train_data = ActionChunkDataset(episodes, train_ids, normalization, args.chunk_size)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model_config = {
        "chunk_size": args.chunk_size,
        "hidden_dim": args.hidden_dim,
        "feedforward_dim": args.feedforward_dim,
        "heads": args.heads,
        "encoder_layers": args.encoder_layers,
        "decoder_layers": args.decoder_layers,
        "dropout": args.dropout,
        "pretrained_backbone": args.pretrained_backbone,
    }
    model_args = make_model_config(**model_config)
    model = build_act_model(model_args).to(device)
    if init_package is not None:
        model.load_state_dict(init_package["model_state_dict"], strict=True)
    other_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params},
            {"params": backbone_params, "lr": args.backbone_learning_rate},
        ],
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    if args.restore_optimizer:
        optimizer.load_state_dict(init_package["optimizer_state_dict"])
    image_normalize = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD).to(device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_log_path = output_dir / "epoch_losses.csv"
    loss_log = loss_log_path.open("w", newline="", encoding="utf-8")
    loss_writer = csv.DictWriter(
        loss_log,
        fieldnames=("epoch", "total_loss", "masked_chunk_l1", "first_action_l1", "kl", "batches", "learning_rate", "backbone_learning_rate"),
    )
    loss_writer.writeheader()
    print(
        f"ACT visual training: all {len(train_ids)} episodes / {len(train_data)} chunks, "
        f"cameras={CAMERA_NAMES}, "
        f"state/action=7D, device={device}, batch={args.batch_size}, chunk={args.chunk_size}, "
        f"init={args.init_checkpoint or 'random'}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals, chunk_l1s, first_l1s, klds = [], [], [], []
        for step, batch in enumerate(train_loader, start=1):
            if args.steps_per_epoch and step > args.steps_per_epoch:
                break
            batch = tuple(value.to(device) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            loss, chunk_l1, first_l1, kld = masked_act_loss(
                model, image_normalize, batch, args.kl_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals.append(float(loss.detach().cpu()))
            chunk_l1s.append(float(chunk_l1.cpu()))
            first_l1s.append(float(first_l1.cpu()))
            klds.append(float(kld.cpu()))

        train_loss = float(np.mean(totals))
        epoch_metrics = {
            "epoch": epoch,
            "total_loss": train_loss,
            "masked_chunk_l1": float(np.mean(chunk_l1s)),
            "first_action_l1": float(np.mean(first_l1s)),
            "kl": float(np.mean(klds)),
            "batches": len(totals),
            "learning_rate": args.learning_rate,
            "backbone_learning_rate": args.backbone_learning_rate,
        }
        loss_writer.writerow(epoch_metrics)
        loss_log.flush()
        print(
            f"epoch {epoch:04d}/{args.epochs}: total={train_loss:.5f}, "
            f"masked_chunk_l1={epoch_metrics['masked_chunk_l1']:.5f}, "
            f"first_action_l1={epoch_metrics['first_action_l1']:.5f}, "
            f"kl={epoch_metrics['kl']:.5f}"
        )
        package = {
            "model_state_dict": model.state_dict(),
            "normalization": normalization,
            "model_config": model_config,
            "training_config": vars(args) | {"dataset_dir": str(args.dataset_dir)},
            "camera_names": CAMERA_NAMES,
            "state_dim": 7,
            "action_dim": 7,
            "action_semantics": (
                "six measured joint positions at observation t+1 in radians plus binary gripper state at t+1"
                if aligned else "six joint position targets in radians and binary gripper command"
            ),
            "training_loss": train_loss,
            "training_loss_components": epoch_metrics,
            "initialized_from": str(args.init_checkpoint.resolve()) if args.init_checkpoint else None,
            "epoch": epoch,
            "previous_gripper_observation": args.previous_gripper_observation,
            "gripper_lookahead_steps": 0 if args.previous_gripper_observation else 3,
        }
        save_checkpoint = epoch % args.checkpoint_every == 0 or epoch == args.epochs
        if save_checkpoint and args.save_optimizer:
            package["optimizer_state_dict"] = optimizer.state_dict()
        latest_tmp = output_dir / "policy_latest.tmp"
        torch.save(package, latest_tmp)
        latest_tmp.replace(output_dir / "policy_latest.pt")
        if save_checkpoint:
            checkpoint_path = output_dir / f"policy_epoch_{epoch:03d}.pt"
            torch.save(package, checkpoint_path)
            if args.eval_drawer:
                evaluation_dir = output_dir / "evaluations" / f"epoch_{epoch:03d}"
                command = [
                    sys.executable, "-m", "sim.evaluate_drawer_act",
                    "--checkpoint", str(checkpoint_path),
                    "--dataset-dir", str(args.dataset_dir),
                    "--output-dir", str(evaluation_dir),
                    "--device", "cpu",
                    "--max-seconds", str(args.eval_drawer_time_limit),
                    "--control-rate", str(args.eval_drawer_control_rate),
                    "--success-fraction", "0.75",
                ]
                print(f"Evaluating drawer checkpoint epoch {epoch} on all dataset starts.", flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
            if args.eval_puck:
                evaluation_dir = output_dir / "evaluations" / f"epoch_{epoch:03d}"
                command = [
                    sys.executable, "-m", "sim.evaluate_puck_act",
                    "--checkpoint", str(checkpoint_path),
                    "--output-dir", str(evaluation_dir),
                    "--device", "cpu",
                    "--max-seconds", str(args.eval_puck_time_limit),
                    "--control-rate", str(args.eval_puck_control_rate),
                ]
                print(f"Evaluating puck checkpoint epoch {epoch} on center and ±22 cm starts.", flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
        (output_dir / "training_config.json").write_text(
            json.dumps({
                **package["training_config"],
                "camera_names": CAMERA_NAMES,
                "state_dim": 7,
                "action_dim": 7,
                "train_episodes": [episode_names[i] for i in train_ids],
                "model_parameters": sum(p.numel() for p in model.parameters()),
            }, indent=2, default=str),
            encoding="utf-8",
        )
    loss_log.close()


if __name__ == "__main__":
    main()

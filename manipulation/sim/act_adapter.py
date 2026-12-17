"""Run official ACT image+state models as UR5e position-command policies.

The adapted ACT source lives in references/act_upstream. It replaces the
ALOHA-only fixed 14D projections with the task's configurable state dimension.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping

import numpy as np
import torch
from torchvision.transforms import Normalize

from sim.position_controller import GripperCommand, PositionCommand


ROOT = Path(__file__).resolve().parents[1]
ACT_SOURCE = ROOT / "references" / "act_vendor"
for source_path in (ACT_SOURCE, ACT_SOURCE / "detr"):
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

from detr.models.detr_vae import build as build_act_model  # noqa: E402


CAMERA_NAMES = ("front", "side", "wrist")
JOINT_COUNT = 6
STATE_DIM = 7
ACTION_DIM = 7


class TemporalActionEnsembler:
    """Blend overlapping ACT chunks for the action at the current time step."""

    def __init__(self, chunk_size: int, decay: float = 0.01) -> None:
        if chunk_size < 1 or decay < 0:
            raise ValueError("chunk_size must be positive and decay nonnegative")
        self.chunk_size = int(chunk_size)
        self.decay = float(decay)
        self._chunks: list[np.ndarray] = []

    def reset(self) -> None:
        self._chunks.clear()

    def aggregate(self, new_chunk: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Return weighted joint targets and simple ensemble disagreement stats.

        The current chunk contributes index 0, the prior observation's chunk
        contributes index 1, and so on. Gripper state uses the newest chunk's
        first prediction because a discrete command should not be averaged.
        """
        chunk = np.asarray(new_chunk, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != ACTION_DIM:
            raise ValueError(f"new_chunk must have shape [T, {ACTION_DIM}]")
        if chunk.shape[0] < 1:
            raise ValueError("new_chunk must contain at least one action")
        self._chunks.append(chunk.copy())
        self._chunks = self._chunks[-self.chunk_size :]

        candidates = np.stack(
            [past[min(age, len(past) - 1), :JOINT_COUNT]
             for age, past in enumerate(reversed(self._chunks))]
        )
        weights = np.exp(-self.decay * np.arange(len(candidates), dtype=np.float64))
        weights /= weights.sum()
        action = chunk[0].copy()
        action[:JOINT_COUNT] = np.sum(candidates * weights[:, None], axis=0)
        diagnostics = {
            "candidate_count": float(len(candidates)),
            "joint_candidate_spread_rad": float(np.sqrt(np.mean(np.var(candidates, axis=0)))),
            "fresh_vs_ensemble_delta_rad": float(np.sqrt(np.mean((chunk[0, :JOINT_COUNT] - action[:JOINT_COUNT]) ** 2))),
        }
        return action, diagnostics

    def aggregate_gripper_score(self) -> float:
        """Blend overlapping chunk predictions for the current gripper step."""
        if not self._chunks:
            raise RuntimeError("aggregate must be called before gripper aggregation")
        candidates = np.asarray(
            [past[min(age, len(past) - 1), 6]
             for age, past in enumerate(reversed(self._chunks))],
            dtype=np.float64,
        )
        weights = np.exp(-self.decay * np.arange(len(candidates), dtype=np.float64))
        weights /= weights.sum()
        return float(np.sum(candidates * weights))


def make_model_config(
    *,
    chunk_size: int = 16,
    hidden_dim: int = 256,
    feedforward_dim: int = 1024,
    heads: int = 4,
    encoder_layers: int = 2,
    decoder_layers: int = 3,
    dropout: float = 0.1,
    pretrained_backbone: bool = False,
) -> SimpleNamespace:
    """Create model args for three views and seven state/action dimensions."""
    if hidden_dim % heads:
        raise ValueError("hidden_dim must be divisible by heads")
    return SimpleNamespace(
        state_dim=STATE_DIM,
        camera_names=list(CAMERA_NAMES),
        num_queries=chunk_size,
        hidden_dim=hidden_dim,
        dim_feedforward=feedforward_dim,
        nheads=heads,
        enc_layers=encoder_layers,
        dec_layers=decoder_layers,
        dropout=dropout,
        pre_norm=False,
        backbone="resnet18",
        lr_backbone=1e-5,
        dilation=False,
        masks=False,
        position_embedding="sine",
        pretrained_backbone=pretrained_backbone,
    )


class ACTPositionAdapter:
    """Normalize observations and map ACT action chunks to position commands."""

    def __init__(
        self,
        model: torch.nn.Module,
        stats: Mapping[str, np.ndarray],
        device: str | torch.device,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.qpos_mean = torch.as_tensor(stats["qpos_mean"], dtype=torch.float32, device=self.device)
        self.qpos_std = torch.as_tensor(stats["qpos_std"], dtype=torch.float32, device=self.device)
        self.action_mean = torch.as_tensor(stats["action_mean"], dtype=torch.float32, device=self.device)
        self.action_std = torch.as_tensor(stats["action_std"], dtype=torch.float32, device=self.device)
        self.image_normalize = Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        )

    @torch.inference_mode()
    def predict_chunk_continuous(
        self,
        images: Mapping[str, np.ndarray],
        joint_positions_rad: np.ndarray,
        gripper_state: float,
        latent_sample: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Return denormalized `[chunk, 7]` values before gripper thresholding.

        ``latent_sample`` optionally overrides ACT's default all-zero CVAE
        latent at inference. This keeps old callers and checkpoints unchanged.
        """
        qpos = np.concatenate((np.asarray(joint_positions_rad, dtype=np.float32), [gripper_state])).astype(np.float32)
        if qpos.shape != (STATE_DIM,):
            raise ValueError("joint_positions_rad must have six values")
        image_list = []
        for name in CAMERA_NAMES:
            frame = np.asarray(images[name], dtype=np.uint8)
            if frame.shape != (128, 128, 3):
                raise ValueError(f"{name} image must be 128x128 RGB, got {frame.shape}")
            image_list.append(frame)
        image_tensor = torch.from_numpy(np.stack(image_list)).to(self.device)
        image_tensor = image_tensor.permute(0, 3, 1, 2).float() / 255.0
        image_tensor = self.image_normalize(image_tensor).unsqueeze(0)
        qpos_tensor = torch.from_numpy(qpos).to(self.device).unsqueeze(0)
        qpos_tensor = (qpos_tensor - self.qpos_mean) / self.qpos_std
        latent_tensor = latent_sample
        if latent_tensor is not None:
            latent_tensor = torch.as_tensor(latent_tensor, dtype=torch.float32, device=self.device)
            if latent_tensor.ndim == 1:
                latent_tensor = latent_tensor.unsqueeze(0)
            if latent_tensor.shape != (1, self.model.latent_dim):
                raise ValueError(
                    f"latent_sample must have shape ({self.model.latent_dim},) or "
                    f"(1, {self.model.latent_dim}), got {tuple(latent_tensor.shape)}"
                )
        prediction, _, _ = self.model(qpos_tensor, image_tensor, None, latent_sample=latent_tensor)
        action = prediction[0] * self.action_std + self.action_mean
        return action.cpu().numpy()

    @torch.inference_mode()
    def predict_chunk(
        self,
        images: Mapping[str, np.ndarray],
        joint_positions_rad: np.ndarray,
        gripper_state: float,
        latent_sample: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Return joint targets and thresholded binary gripper commands."""
        action = self.predict_chunk_continuous(
            images, joint_positions_rad, gripper_state, latent_sample=latent_sample
        )
        action[:, 6] = (action[:, 6] >= 0.5).astype(np.float32)
        return action

    @staticmethod
    def to_position_command(action: np.ndarray) -> PositionCommand:
        """Map one predicted `[6 joint targets, gripper bit]` action to controller input."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"action must have shape ({ACTION_DIM},)")
        gripper = GripperCommand.CLOSED if action[6] >= 0.5 else GripperCommand.OPEN
        return PositionCommand(action[:JOINT_COUNT].copy(), gripper)


def load_adapter(checkpoint: Path, device: str | torch.device | None = None) -> ACTPositionAdapter:
    """Load an adapter checkpoint produced by ``sim.train_act``."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    package = torch.load(checkpoint, map_location=device, weights_only=False)
    model_config = make_model_config(**package["model_config"])
    model = build_act_model(model_config).to(device)
    model.load_state_dict(package["model_state_dict"])
    model.eval()
    adapter = ACTPositionAdapter(model, package["normalization"], device)
    adapter.gripper_lookahead_steps = package.get("gripper_lookahead_steps", 3)
    return adapter

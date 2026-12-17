"""Train PPO on randomized color-conditioned UR5e block placement episodes.

Example (from the repository root):
    .venv/Scripts/python sim/train_ppo.py --episodes 100000 --n-envs 4

The policy has a 37D state input and 7D normalized joint-target increment plus
gripper output. It uses the project's existing position controller, not torque
commands or camera images.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.ppo_manipulation_env import PPOManipulationEnv


class EpisodeProgressCallback(BaseCallback):
    """Count episodes, write metrics, and checkpoint without rendering."""

    def __init__(
        self,
        output_dir: Path,
        target_episodes: int,
        initial_episodes: int = 0,
        checkpoint_every: int = 1000,
        progress_every: int = 100,
    ) -> None:
        super().__init__(verbose=0)
        self.output_dir = output_dir
        self.target_episodes = target_episodes
        self.initial_episodes = initial_episodes
        self.checkpoint_every = checkpoint_every
        self.progress_every = progress_every
        self.completed_episodes = initial_episodes
        self.started = time.monotonic()
        self.recent_success = deque(maxlen=100)
        self.recent_reward = deque(maxlen=100)
        self.next_progress_episode = (initial_episodes // progress_every + 1) * progress_every
        self.next_checkpoint_episode = (initial_episodes // checkpoint_every + 1) * checkpoint_every
        self.episode_log = output_dir / "episodes.csv"
        self.progress_log = output_dir / "progress.csv"

    def _on_training_start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        episode_mode = "a" if self.initial_episodes else "w"
        if episode_mode == "w" or not self.episode_log.exists():
            with self.episode_log.open(episode_mode, newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    [
                        "episode", "color", "success", "lifted", "left_black_area",
                        "entered_red", "entered_blue", "steps", "reward",
                        "final_x", "final_y", "lift_height_m", "elapsed_seconds",
                    ]
                )
        progress_mode = "a" if self.initial_episodes else "w"
        if progress_mode == "w" or not self.progress_log.exists():
            with self.progress_log.open(progress_mode, newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    [
                        "episodes", "timesteps", "success_rate_last_100",
                        "mean_reward_last_100", "elapsed_seconds",
                    ]
                )
        if self.initial_episodes:
            (self.output_dir / "status.json").write_text(
                json.dumps(
                    {
                        "episodes_completed": self.initial_episodes,
                        "episodes_target": self.target_episodes,
                        "resumed_from_checkpoint": True,
                        "updated_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    def _save_checkpoint(self, label: str) -> None:
        self.model.save(str(self.output_dir / label))

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", ())
        infos = self.locals.get("infos", ())
        new_rows: list[list[object]] = []
        elapsed = time.monotonic() - self.started
        for done, info in zip(dones, infos):
            if not done:
                continue
            metrics = info.get("episode_metrics", info)
            self.completed_episodes += 1
            success = bool(metrics.get("success", False))
            reward = float(metrics.get("reward", 0.0))
            block_xy = metrics.get("block_xy", (float("nan"), float("nan")))
            self.recent_success.append(float(success))
            self.recent_reward.append(reward)
            new_rows.append(
                [
                    self.completed_episodes,
                    metrics.get("color", "unknown"),
                    int(success),
                    int(bool(metrics.get("lifted", False))),
                    int(bool(metrics.get("left_black_area", False))),
                    int(bool(metrics.get("entered_red", False))),
                    int(bool(metrics.get("entered_blue", False))),
                    metrics.get("episode_steps", 0),
                    reward,
                    block_xy[0],
                    block_xy[1],
                    metrics.get("lift_height_m", 0.0),
                    round(elapsed, 2),
                ]
            )
        if new_rows:
            with self.episode_log.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows(new_rows)

        if self.completed_episodes >= self.next_progress_episode:
            success_rate = float(sum(self.recent_success) / len(self.recent_success))
            mean_reward = float(sum(self.recent_reward) / len(self.recent_reward))
            with self.progress_log.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    [self.completed_episodes, self.num_timesteps, success_rate, mean_reward, round(elapsed, 2)]
                )
            status = {
                "episodes_completed": self.completed_episodes,
                "episodes_target": self.target_episodes,
                "timesteps": self.num_timesteps,
                "success_rate_last_100": success_rate,
                "mean_reward_last_100": mean_reward,
                "elapsed_seconds": round(elapsed, 2),
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (self.output_dir / "status.json").write_text(
                json.dumps(status, indent=2), encoding="utf-8"
            )
            while self.next_progress_episode <= self.completed_episodes:
                self.next_progress_episode += self.progress_every

        if self.completed_episodes >= self.next_checkpoint_episode:
            self._save_checkpoint("ppo_latest")
            self._save_checkpoint(f"ppo_episode_{self.completed_episodes:06d}")
            print(
                f"PPO progress: {self.completed_episodes:,}/{self.target_episodes:,} episodes, "
                f"{self.num_timesteps:,} timesteps, recent success={sum(self.recent_success) / len(self.recent_success):.1%}, "
                f"elapsed={elapsed / 3600:.2f} h",
                flush=True,
            )
            while self.next_checkpoint_episode <= self.completed_episodes:
                self.next_checkpoint_episode += self.checkpoint_every
        return self.completed_episodes < self.target_episodes

    def _on_training_end(self) -> None:
        elapsed = time.monotonic() - self.started
        self._save_checkpoint("ppo_final")
        status = {
            "episodes_completed": self.completed_episodes,
            "episodes_target": self.target_episodes,
            "timesteps": self.num_timesteps,
            "success_rate_last_100": float(sum(self.recent_success) / max(1, len(self.recent_success))),
            "mean_reward_last_100": float(sum(self.recent_reward) / max(1, len(self.recent_reward))),
            "elapsed_seconds": round(elapsed, 2),
            "finished": self.completed_episodes >= self.target_episodes,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.output_dir / "status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        print(
            f"PPO ended at {self.completed_episodes:,}/{self.target_episodes:,} episodes "
            f"after {elapsed / 3600:.2f} h.",
            flush=True,
        )


def make_env(rank: int, seed: int, episode_steps: int, position_noise: float):
    def _init():
        return PPOManipulationEnv(
            seed=seed + rank,
            max_episode_steps=episode_steps,
            position_noise_m=position_noise,
        )

    return _init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--max-episode-steps", type=int, default=125)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--position-noise", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", type=Path, help="Resume a Stable-Baselines3 PPO checkpoint")
    parser.add_argument(
        "--resume-episodes",
        type=int,
        help="Completed episode number represented by the resume checkpoint; inferred from ppo_episode_NNNNNN names",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints" / "ppo_position_controller_100k",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1 or args.n_envs < 1:
        raise SystemExit("--episodes and --n-envs must be positive")
    if args.batch_size < 1 or args.n_epochs < 1:
        raise SystemExit("--batch-size and --n-epochs must be positive")
    initial_episodes = 0
    if args.resume:
        initial_episodes = args.resume_episodes or 0
        if not initial_episodes:
            match = re.search(r"ppo_episode_(\d+)", args.resume.stem)
            if not match:
                raise SystemExit("Use --resume-episodes when the checkpoint name does not include its episode count")
            initial_episodes = int(match.group(1))
        if not 0 <= initial_episodes < args.episodes:
            raise SystemExit("Resume episode count must be in [0, --episodes)")
    args.output.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed + initial_episodes)
    # CPU MuJoCo workers dominate this workload; avoid Torch oversubscribing
    # their cores for a small two-layer MLP.
    torch.set_num_threads(1)
    env = SubprocVecEnv(
        [
            make_env(rank, args.seed + initial_episodes, args.max_episode_steps, args.position_noise)
            for rank in range(args.n_envs)
        ],
        start_method="spawn",
    )
    try:
        if args.resume:
            model = PPO.load(str(args.resume), env=env, device=args.device)
            model.batch_size = args.batch_size
            model.n_epochs = args.n_epochs
            print(
                f"Resuming from {args.resume} at episode {initial_episodes:,} "
                f"with {args.n_envs} environments.",
                flush=True,
            )
        else:
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=3e-4,
                n_steps=512,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.005,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
                tensorboard_log=str(args.output / "tensorboard"),
                seed=args.seed,
                device=args.device,
                verbose=1,
            )
            model.save(str(args.output / "ppo_initial"))
        callback = EpisodeProgressCallback(
            args.output,
            args.episodes,
            initial_episodes=initial_episodes,
            checkpoint_every=args.checkpoint_every,
        )
        model.learn(
            total_timesteps=(args.episodes - initial_episodes) * args.max_episode_steps,
            callback=callback,
            progress_bar=False,
            reset_num_timesteps=not bool(args.resume),
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()

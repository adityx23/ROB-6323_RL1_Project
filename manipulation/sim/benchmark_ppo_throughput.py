"""Compare CPU/CUDA PPO throughput with a fixed checkpoint and MuJoCo workers."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.ppo_manipulation_env import PPOManipulationEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--timesteps", type=int, default=12288)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--n-epochs", type=int)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but PyTorch cannot see a CUDA device")
    torch.set_num_threads(1)
    env = SubprocVecEnv(
        [
            (lambda rank=rank: PPOManipulationEnv(seed=85000 + rank, max_episode_steps=375))
            for rank in range(args.n_envs)
        ],
        start_method="spawn",
    )
    try:
        model = PPO.load(str(args.checkpoint), env=env, device=args.device)
        if args.batch_size is not None:
            model.batch_size = args.batch_size
        if args.n_epochs is not None:
            model.n_epochs = args.n_epochs
        model.set_logger(configure(folder=None, format_strings=["stdout"]))
        started = time.perf_counter()
        model.learn(
            total_timesteps=args.timesteps,
            reset_num_timesteps=True,
            progress_bar=False,
            tb_log_name=f"throughput_{args.device}",
        )
        elapsed = time.perf_counter() - started
        print(
            f"BENCHMARK device={args.device} envs={args.n_envs} "
            f"steps={args.timesteps} elapsed_seconds={elapsed:.3f} "
            f"aggregate_fps={args.timesteps / elapsed:.1f}",
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()

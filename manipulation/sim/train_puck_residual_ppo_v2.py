"""Train PPO joint residuals on frozen ACT epoch 60 for the puck scene."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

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

from sim.evaluate_puck_residual_v2 import DEFAULT_EVAL_Y, evaluate
from sim.puck_residual_env_v2 import PuckResidualEnvV2


DEFAULT_ACT = ROOT / "checkpoints" / "act_puck_launch_3demo_100ep" / "policy_epoch_060.pt"
DEFAULT_OUTPUT = ROOT / "checkpoints" / "puck_residual_act60_pick_contact_200ep"


class PuckResidualCallback(BaseCallback):
    def __init__(self, args: argparse.Namespace):
        super().__init__(verbose=0)
        self.args = args
        self.completed_episodes = 0
        self.started = 0.0
        self.successes: deque[float] = deque(maxlen=100)
        self.rewards: deque[float] = deque(maxlen=100)
        self.dist_reduction: deque[float] = deque(maxlen=100)
        self.next_checkpoint = args.checkpoint_every
        self.next_progress = min(25, args.checkpoint_every)

    def _on_training_start(self) -> None:
        self.started = time.monotonic()
        self.args.output.mkdir(parents=True, exist_ok=True)
        with (self.args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=(
                "episode", "elapsed_seconds", "puck_start_y_m", "initial_distance_m",
                "final_distance_m", "distance_reduction_m", "puck_displacement_xy_m",
                "goal_entry", "steps", "reward", "xy_alignment_reward_total",
                "goal_progress_reward_total", "goal_overlap_reward_total",
                "pick_z_progress_reward_total", "puck_robot_contact_reward_total",
                "puck_robot_contact_seen", "minimum_pick_z_error_inside_puck_m",
            )).writeheader()
        with (self.args.output / "progress.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((
                "episodes", "timesteps", "goal_entries_last_100",
                "mean_xy_distance_reduction_last_100_m", "mean_reward_last_100",
                "elapsed_seconds",
            ))
        with (self.args.output / "evaluation_progress.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((
                "episodes", "residual_mean_distance_reduction_m",
                "act_mean_distance_reduction_m", "residual_goal_entries",
                "act_goal_entries", "evaluation_dir",
            ))

    def _save(self, path: Path) -> None:
        self.model.save(str(path))

    def _on_step(self) -> bool:
        elapsed = time.monotonic() - self.started
        infos = self.locals.get("infos", ())
        dones = self.locals.get("dones", ())
        with (self.args.output / "episodes.csv").open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=(
                "episode", "elapsed_seconds", "puck_start_y_m", "initial_distance_m",
                "final_distance_m", "distance_reduction_m", "puck_displacement_xy_m",
                "goal_entry", "steps", "reward", "xy_alignment_reward_total",
                "goal_progress_reward_total", "goal_overlap_reward_total",
                "pick_z_progress_reward_total", "puck_robot_contact_reward_total",
                "puck_robot_contact_seen", "minimum_pick_z_error_inside_puck_m",
            ))
            for done, info in zip(dones, infos):
                if not done:
                    continue
                metrics = info.get("episode_metrics", info)
                self.completed_episodes += 1
                self.successes.append(float(bool(metrics.get("success", False))))
                self.rewards.append(float(metrics.get("reward", 0.0)))
                self.dist_reduction.append(float(metrics.get("distance_reduction_m", 0.0)))
                writer.writerow({
                    "episode": self.completed_episodes,
                    "elapsed_seconds": round(elapsed, 2),
                    "puck_start_y_m": metrics.get("puck_start_y_m", ""),
                    "initial_distance_m": metrics.get("initial_distance_m", ""),
                    "final_distance_m": metrics.get("final_distance_m", ""),
                    "distance_reduction_m": metrics.get("distance_reduction_m", ""),
                    "puck_displacement_xy_m": metrics.get("puck_displacement_xy_m", ""),
                    "goal_entry": int(bool(metrics.get("success", False))),
                    "steps": metrics.get("steps", ""),
                    "reward": metrics.get("reward", 0.0),
                    "xy_alignment_reward_total": metrics.get("xy_alignment_reward_total", ""),
                    "goal_progress_reward_total": metrics.get("goal_progress_reward_total", ""),
                    "goal_overlap_reward_total": metrics.get("goal_overlap_reward_total", ""),
                    "pick_z_progress_reward_total": metrics.get("pick_z_progress_reward_total", ""),
                    "puck_robot_contact_reward_total": metrics.get("puck_robot_contact_reward_total", ""),
                    "puck_robot_contact_seen": int(bool(metrics.get("puck_robot_contact_seen", False))),
                    "minimum_pick_z_error_inside_puck_m": metrics.get("minimum_pick_z_error_inside_puck_m", ""),
                })
                f.flush()
                self._record_progress(elapsed)
                self._checkpoint_eval()
        return self.completed_episodes < self.args.episodes

    def _record_progress(self, elapsed: float) -> None:
        if self.completed_episodes < self.next_progress:
            return
        success_rate = sum(self.successes) / max(1, len(self.successes))
        mean_reward = sum(self.rewards) / max(1, len(self.rewards))
        mean_reduction = sum(self.dist_reduction) / max(1, len(self.dist_reduction))
        with (self.args.output / "progress.csv").open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((
                self.completed_episodes, self.num_timesteps, success_rate,
                mean_reduction, mean_reward, round(elapsed, 2),
            ))
        status = {
            "episodes_completed": self.completed_episodes,
            "episodes_target": self.args.episodes,
            "timesteps": self.num_timesteps,
            "goal_entry_rate_last_100": success_rate,
            "mean_xy_distance_reduction_last_100_m": mean_reduction,
            "mean_reward_last_100": mean_reward,
            "elapsed_seconds": round(elapsed, 2),
            "finished": False,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(
            f"Puck residual PPO: {self.completed_episodes}/{self.args.episodes} episodes; "
            f"mean distance reduction={mean_reduction:.3f} m; elapsed={elapsed / 60:.1f} min",
            flush=True,
        )
        while self.next_progress <= self.completed_episodes:
            self.next_progress += min(25, self.args.checkpoint_every)

    def _checkpoint_eval(self) -> None:
        if self.completed_episodes < self.next_checkpoint:
            return
        self._save(self.args.output / "residual_latest")
        self._save(self.args.output / f"residual_episode_{self.completed_episodes:06d}")
        print(f"Saved puck residual checkpoint at episode {self.completed_episodes}.", flush=True)
        evaluation_dir = self.args.output / "evaluations" / f"episode_{self.completed_episodes:06d}"
        summary = evaluate(
            residual_model=self.model,
            act_checkpoint=self.args.act_checkpoint,
            output_dir=evaluation_dir,
            eval_y=DEFAULT_EVAL_Y,
            max_episode_steps=self.args.max_episode_steps,
            seed=self.args.eval_seed,
            act_device=self.args.act_device,
            residual_joint_cap_rad=self.args.residual_joint_cap,
            residual_joint_multiplier=self.args.residual_joint_multiplier,
            xy_progress_weight_per_m=self.args.xy_progress_weight,
            goal_progress_weight_per_m=self.args.goal_progress_weight,
            goal_overlap_bonus=self.args.goal_overlap_bonus,
            pick_z_progress_weight_per_m=self.args.pick_z_progress_weight,
            puck_robot_contact_bonus=self.args.puck_robot_contact_bonus,
        )
        residual_metrics = summary["results_by_policy"]["residual"]
        act_metrics = summary["results_by_policy"]["frozen_act"]
        with (self.args.output / "evaluation_progress.csv").open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((
                self.completed_episodes,
                residual_metrics["mean_distance_reduction_m"],
                act_metrics["mean_distance_reduction_m"],
                residual_metrics["goal_entries"],
                act_metrics["goal_entries"],
                str(evaluation_dir),
            ))
        print(
            f"Paired eval {self.completed_episodes}: distance reduction residual "
            f"{residual_metrics['mean_distance_reduction_m']:.3f} m vs ACT "
            f"{act_metrics['mean_distance_reduction_m']:.3f} m; goal entries "
            f"{residual_metrics['goal_entries']}/{residual_metrics['episodes']} vs "
            f"{act_metrics['goal_entries']}/{act_metrics['episodes']}.",
            flush=True,
        )
        while self.next_checkpoint <= self.completed_episodes:
            self.next_checkpoint += self.args.checkpoint_every

    def _on_training_end(self) -> None:
        elapsed = time.monotonic() - self.started
        self._save(self.args.output / "residual_final")
        status = {
            "episodes_completed": self.completed_episodes,
            "episodes_target": self.args.episodes,
            "timesteps": self.num_timesteps,
            "goal_entry_rate_last_100": sum(self.successes) / max(1, len(self.successes)),
            "mean_xy_distance_reduction_last_100_m": sum(self.dist_reduction) / max(1, len(self.dist_reduction)),
            "mean_reward_last_100": sum(self.rewards) / max(1, len(self.rewards)),
            "elapsed_seconds": round(elapsed, 2),
            "finished": self.completed_episodes >= self.args.episodes,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def make_env(rank: int, args: argparse.Namespace):
    def initialize():
        torch.set_num_threads(1)
        return PuckResidualEnvV2(
            act_checkpoint=args.act_checkpoint,
            seed=args.seed + rank,
            max_episode_steps=args.max_episode_steps,
            position_y_range_m=args.position_y_range,
            act_device=args.act_device,
            residual_joint_cap_rad=args.residual_joint_cap,
            residual_joint_multiplier=args.residual_joint_multiplier,
            xy_progress_weight_per_m=args.xy_progress_weight,
            goal_progress_weight_per_m=args.goal_progress_weight,
            goal_overlap_bonus=args.goal_overlap_bonus,
            pick_z_progress_weight_per_m=args.pick_z_progress_weight,
            puck_robot_contact_bonus=args.puck_robot_contact_bonus,
        )
    return initialize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--max-episode-steps", type=int, default=100, help="100 steps at 12.5 Hz is 8 simulated seconds")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--position-y-range", type=float, default=0.22)
    parser.add_argument("--xy-progress-weight", type=float, default=20.0, help="Directional reward multiplier per meter of XY distance reduction")
    parser.add_argument("--goal-progress-weight", type=float, default=20.0, help="Directional reward multiplier per meter of puck-to-goal-rectangle XY distance reduction")
    parser.add_argument("--goal-overlap-bonus", type=float, default=10.0, help="One-time bonus on first puck-center overlap with the goal rectangle")
    parser.add_argument("--pick-z-progress-weight", type=float, default=20.0, help="Reward per meter of reduced pinch-to-puck-top Z error while pinch XY lies within puck radius")
    parser.add_argument("--puck-robot-contact-bonus", type=float, default=10.0, help="One-time bonus on first MuJoCo robot-geom to puck-geom contact")
    parser.add_argument("--residual-joint-cap", type=float, default=0.0625)
    parser.add_argument("--residual-joint-multiplier", type=float, default=1.3)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--eval-seed", type=int, default=20261209)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--act-checkpoint", type=Path, default=DEFAULT_ACT)
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.episodes, args.n_envs, args.max_episode_steps, args.batch_size, args.n_epochs, args.checkpoint_every) < 1:
        raise SystemExit("episodes, workers, steps, batch size, epochs, and checkpoint interval must be positive")
    if (args.position_y_range < 0 or args.xy_progress_weight < 0
            or args.goal_progress_weight < 0 or args.goal_overlap_bonus < 0
            or args.pick_z_progress_weight < 0 or args.puck_robot_contact_bonus < 0
            or args.xy_progress_weight + args.goal_progress_weight + args.goal_overlap_bonus
            + args.pick_z_progress_weight + args.puck_robot_contact_bonus <= 0):
        raise SystemExit("y range and reward weights must be nonnegative, with at least one positive reward")
    if args.residual_joint_cap <= 0 or args.residual_joint_multiplier <= 0:
        raise SystemExit("Residual cap and multiplier must be positive")
    if not args.act_checkpoint.is_file():
        raise SystemExit(f"Frozen ACT checkpoint not found: {args.act_checkpoint}")
    if args.act_device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested for ACT, but CUDA is unavailable")
    launcher_files = {
        "launch_record.json", "train_stdout.log", "train_stderr.log",
        "training_config.json",
    }
    if args.output.exists() and any(
        item.name not in launcher_files for item in args.output.iterdir()
    ):
        raise SystemExit(f"Output directory contains existing run data: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)
    torch.set_num_threads(1)
    config = {
        "episodes": args.episodes,
        "fresh_policy": True,
        "resume_from_residual": None,
        "act_checkpoint": str(args.act_checkpoint.resolve()),
        "act_device": args.act_device,
        "ppo_device": args.device,
        "n_envs": args.n_envs,
        "max_episode_steps": args.max_episode_steps,
        "control_rate_hz": 12.5,
        "episode_duration_s": args.max_episode_steps / 12.5,
        "random_puck_start_x_m": -0.02,
        "random_puck_start_y_range_m": [-args.position_y_range, args.position_y_range],
        "seed": args.seed,
        "action": {
            "dimensions": 6,
            "meaning": "joint corrections added to frozen ACT's absolute position targets; ACT gripper command passes through",
            "joint_correction_cap_rad": args.residual_joint_cap,
            "joint_multiplier": args.residual_joint_multiplier,
            "clip_rule": "clip(action * multiplier * cap, -cap, +cap)",
        },
        "reward": {
            "terms": [
                "directional XY pinch-center-to-puck-center distance progress",
                "directional puck-center-to-goal-rectangle XY distance progress",
                "one-time bonus at first puck-center overlap with goal rectangle",
                "downward pinch-point Z progress while pinch XY is inside puck footprint",
                "one-time bonus on first physical robot-puck contact",
            ],
            "formula": "r_t = w_align*(d_pinch_puck_xy(t-1)-d_pinch_puck_xy(t)) + w_goal*(d_puck_goal_rect_xy(t-1)-d_puck_goal_rect_xy(t)) + b_goal*I(first goal overlap) + w_z*(abs(pinch_z(t-1)-puck_top_z(t-1))-abs(pinch_z(t)-puck_top_z(t)))*I(pinch XY inside puck bounds at both states) + b_contact*I(first robot-puck contact)",
            "weights": {
                "pinch_puck_progress_per_m": args.xy_progress_weight,
                "puck_goal_progress_per_m": args.goal_progress_weight,
                "one_time_goal_overlap_bonus": args.goal_overlap_bonus,
                "gated_downward_z_progress_per_m": args.pick_z_progress_weight,
                "one_time_robot_puck_contact_bonus": args.puck_robot_contact_bonus,
            },
            "distance_definitions": {
                "pinch_to_puck": "Euclidean XY distance between gripper pinch center (attachment site offset 15.58 cm along downward tool axis) and puck center",
                "puck_to_goal": "Euclidean XY distance from puck center to nearest point of goal rectangle x=[0.755,0.805], y=[-0.15,0.15]; zero inside",
            },
            "progress_is_signed": True,
            "goal_overlap_bonus_paid_once": True,
            "pick_z_progress_gate": "pinch point XY within puck radius (4.5 cm) in both consecutive states",
            "pick_z_target": "puck top surface: puck center z plus puck half-height",
            "pick_z_progress_is_signed_error_reduction": True,
            "robot_puck_contact_detection": "MuJoCo contact pair between puck_geom and any UR5e/Robotiq robot geom",
            "robot_puck_contact_bonus_paid_once": True,
            "goal_overlap_definition": "puck center inside goal rectangle",
            "goal_entry_terminates_episode": False,
        },
        "ppo": {
            "algorithm": "Stable-Baselines3 PPO",
            "learning_rate": 3e-4,
            "n_steps_per_env": 256,
            "batch_size": args.batch_size,
            "epochs_per_update": args.n_epochs,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "entropy_coefficient": 0.001,
            "value_coefficient": 0.5,
            "network": {"policy": [128, 128], "value": [128, 128]},
        },
        "checkpoint_every_episodes": args.checkpoint_every,
        "paired_eval_every_episodes": args.checkpoint_every,
        "paired_eval_y_starts_m": list(DEFAULT_EVAL_Y),
        "paired_eval_rollouts_per_checkpoint": 2 * len(DEFAULT_EVAL_Y),
    }
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    vec_env = SubprocVecEnv([make_env(rank, args) for rank in range(args.n_envs)], start_method="spawn")
    try:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=min(args.batch_size, 256 * args.n_envs),
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.001,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}, "log_std_init": -2.0},
            tensorboard_log=str(args.output / "tensorboard"),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )
        model.save(str(args.output / "residual_initial"))
        callback = PuckResidualCallback(args)
        model.learn(
            total_timesteps=args.episodes * args.max_episode_steps,
            callback=callback,
            progress_bar=False,
        )
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()

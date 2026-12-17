"""Train a small PPO residual on top of a frozen three-view ACT policy.

From the repository root:
    .venv/Scripts/python sim/train_residual_ppo.py --episodes 100000 --n-envs 2

The trainer is intentionally separate from ``train_ppo.py``: its observation
includes images indirectly through a frozen ACT proposal, and PPO learns only
bounded corrections to ACT's position-controller commands.
"""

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
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from sim.residual_act_ppo_env import COLORS, ResidualACTPPOEnv
from sim.paired_residual_eval import evaluate_paired

DEFAULT_ACT = ROOT / "checkpoints" / "act_ur5e_bs4_100ep_lossfix_ensemble" / "policy_epoch_100.pt"


class ResidualProgressCallback(BaseCallback):
    """Log full terminal metrics and save progress checkpoints by episode."""

    FIELDS = (
        "premature_grasp_losses",
        "failed_grasp_attempts", "pregrasp_alignment_events",
        "pregrasp_progress_return", "grasp_approach_progress_return",
        "alignment_mode", "alignment_distance_m", "alignment_potential",
        "pregrasp_xy_progress_return",
        "stable_grasp_bonus",
        "near_block_toggle_penalty", "regrasp_bonus_paid",
        "grasp_retention_reward_return", "grasp_loss_penalty_return",
        "regrasp_bonus_paid", "grasp_retention_reward_return",
        "grasp_loss_penalty_return",
        "color", "success", "success_area", "lifted", "left_black_area",
        "entered_target", "robot_block_contact", "robot_table_contact",
        "episode_steps", "start_xy", "final_xy", "lift_height_m",
        "final_pickup_distance_m", "final_target_distance_xy_m",
        "block_displacement_m", "robot_block_contact_count",
        "robot_table_contact_count", "gripper_switch_count",
        "gripper_override_count", "gripper_close_override_count",
        "gripper_open_override_count",
        "pickup_progress_return", "target_progress_return", "contact_bonus",
        "lift_bonus", "target_entry_bonus", "success_bonus", "reward",
        "joint_residual_cost", "gripper_residual_cost",
        "empty_target_entry_penalty_events", "empty_target_entry_penalty_return",
        "wrong_target_held_entry_penalty_events", "wrong_target_held_entry_penalty_return",
        "training_schedule_episode", "training_start_type",
    )

    def __init__(
        self,
        output: Path,
        target_episodes: int,
        checkpoint_every: int,
        eval_every: int,
        eval_kwargs: dict,
    ):
        super().__init__(verbose=0)
        self.output = output
        self.target_episodes = target_episodes
        self.checkpoint_every = checkpoint_every
        self.completed = 0
        self.started = 0.0
        self.successes: deque[float] = deque(maxlen=100)
        self.rewards: deque[float] = deque(maxlen=100)
        self.progress_every = min(100, checkpoint_every)
        self.next_progress = self.progress_every
        self.next_checkpoint = checkpoint_every
        self.eval_every = eval_every
        self.next_eval = eval_every
        self.eval_kwargs = eval_kwargs
        self.action_count = 0
        self.action_sum = None
        self.action_sq_sum = None
        self.action_saturated = None
        self.next_action_log = 1000

    def _on_training_start(self) -> None:
        self.started = time.monotonic()
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=("episode", "elapsed_seconds", *self.FIELDS))
            writer.writeheader()
        with (self.output / "progress.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(("episodes", "timesteps", "success_rate_last_100", "mean_reward_last_100", "elapsed_seconds"))
        with (self.output / "action_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(("timesteps", "action_mean", "action_std", "saturation_fraction_abs_ge_0_95"))
        with (self.output / "evaluation_progress.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(("episodes", "residual_successes", "frozen_act_successes", "both_success", "residual_only_success", "act_only_success", "both_fail", "evaluation_dir"))

    def _save(self, name: str) -> None:
        self.model.save(str(self.output / name))

    def _on_step(self) -> bool:
        elapsed = time.monotonic() - self.started
        actions = self.locals.get("actions")
        if actions is not None:
            actions = actions.reshape(-1, 7).astype(float)
            batch_sum = actions.sum(axis=0)
            batch_sq_sum = (actions * actions).sum(axis=0)
            batch_sat = (abs(actions) >= 0.95).sum(axis=0)
            if self.action_sum is None:
                self.action_sum = batch_sum
                self.action_sq_sum = batch_sq_sum
                self.action_saturated = batch_sat
            else:
                self.action_sum += batch_sum
                self.action_sq_sum += batch_sq_sum
                self.action_saturated += batch_sat
            self.action_count += len(actions)
        if self.num_timesteps >= self.next_action_log and self.action_count:
            mean = self.action_sum / self.action_count
            variance = self.action_sq_sum / self.action_count - mean * mean
            std = (variance.clip(min=0.0)) ** 0.5
            saturated = self.action_saturated / self.action_count
            with (self.output / "action_diagnostics.csv").open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow((self.num_timesteps, json.dumps(mean.tolist()), json.dumps(std.tolist()), json.dumps(saturated.tolist())))
            self.action_count = 0
            self.action_sum = self.action_sq_sum = self.action_saturated = None
            while self.next_action_log <= self.num_timesteps:
                self.next_action_log += 1000
        with (self.output / "episodes.csv").open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=("episode", "elapsed_seconds", *self.FIELDS))
            for done, info in zip(self.locals.get("dones", ()), self.locals.get("infos", ())):
                if not done:
                    continue
                metrics = info.get("episode_metrics", info)
                self.completed += 1
                row = {key: metrics.get(key, "") for key in self.FIELDS}
                row["episode"] = self.completed
                row["elapsed_seconds"] = round(elapsed, 2)
                for key in ("start_xy", "final_xy"):
                    row[key] = json.dumps(row[key])
                self.successes.append(float(bool(metrics.get("success", False))))
                self.rewards.append(float(metrics.get("reward", 0.0)))
                writer.writerow(row)
                f.flush()
                self._record_progress(elapsed)
                self._checkpoint_and_evaluate()
        return self.completed < self.target_episodes

    def _record_progress(self, elapsed: float) -> None:
        if self.completed < self.next_progress:
            return
        success_rate = sum(self.successes) / len(self.successes)
        mean_reward = sum(self.rewards) / len(self.rewards)
        with (self.output / "progress.csv").open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((self.completed, self.num_timesteps, success_rate, mean_reward, round(elapsed, 2)))
        status = {
            "episodes_completed": self.completed,
            "episodes_target": self.target_episodes,
            "timesteps": self.num_timesteps,
            "success_rate_last_100": success_rate,
            "mean_reward_last_100": mean_reward,
            "elapsed_seconds": round(elapsed, 2),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(
            f"Residual PPO: {self.completed:,}/{self.target_episodes:,} episodes; "
            f"success(last100)={success_rate:.1%}; elapsed={elapsed / 3600:.2f} h",
            flush=True,
        )
        while self.next_progress <= self.completed:
            self.next_progress += self.progress_every

    def _checkpoint_and_evaluate(self) -> None:
        if self.completed >= self.next_checkpoint:
            self._save("residual_latest")
            self._save(f"residual_episode_{self.completed:06d}")
            while self.next_checkpoint <= self.completed:
                self.next_checkpoint += self.checkpoint_every
        if self.completed < self.next_eval or self.completed % self.eval_every != 0:
            return
        evaluation_dir = self.output / "evaluations" / f"episode_{self.completed:06d}"
        print(
            f"Evaluating checkpoint at episode {self.completed:,}: "
            f"{self.eval_kwargs['episodes_per_color']} red + "
            f"{self.eval_kwargs['episodes_per_color']} blue, paired with frozen ACT.",
            flush=True,
        )
        summary = evaluate_paired(
            residual_policy=self.model,
            output_dir=evaluation_dir,
            **self.eval_kwargs,
        )
        with (self.output / "evaluation_progress.csv").open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((
                self.completed,
                summary["residual_successes"],
                summary["frozen_act_successes"],
                summary["both_success"],
                summary["residual_only_success"],
                summary["act_only_success"],
                summary["both_fail"],
                str(evaluation_dir),
            ))
        print(
            f"Paired eval at {self.completed:,}: residual "
            f"{summary['residual_successes']}/{summary['episodes']}, frozen ACT "
            f"{summary['frozen_act_successes']}/{summary['episodes']}.",
            flush=True,
        )
        while self.next_eval <= self.completed:
            self.next_eval += self.eval_every

    def _on_training_end(self) -> None:
        self._save("residual_final")
        elapsed = time.monotonic() - self.started
        status = {
            "episodes_completed": self.completed,
            "episodes_target": self.target_episodes,
            "timesteps": self.num_timesteps,
            "success_rate_last_100": sum(self.successes) / max(1, len(self.successes)),
            "mean_reward_last_100": sum(self.rewards) / max(1, len(self.rewards)),
            "elapsed_seconds": round(elapsed, 2),
            "finished": self.completed >= self.target_episodes,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def make_env(rank: int, args: argparse.Namespace):
    def initialize():
        torch.set_num_threads(1)
        env = ResidualACTPPOEnv(
            checkpoint=args.act_checkpoint,
            grasp_rewards=args.grasp_rewards,
            pregrasp_rewards=args.pregrasp_rewards,
            seed=args.seed + rank,
            max_episode_steps=args.max_episode_steps,
            position_noise_m=args.position_noise,
            colors=args.colors,
            alternate_colors=args.alternate_colors,
            color_phase=rank % max(1, len(args.colors)),
            act_device=(
                "cuda" if args.act_device == "auto" and torch.cuda.is_available()
                else "cpu" if args.act_device == "auto"
                else args.act_device
            ),
            residual_joint_scale_rad=args.residual_joint_scale,
            residual_joint_multiplier=args.residual_joint_multiplier,
            gripper_override_threshold=args.gripper_override_threshold,
            gripper_override_steps=args.gripper_override_steps,
            joint_residual_penalty=args.joint_residual_penalty,
            gripper_residual_penalty=args.gripper_residual_penalty,
            pregrasp_hover_m=args.pregrasp_hover,
            pregrasp_far_radius_m=args.pregrasp_far_radius,
            pregrasp_near_radius_m=args.pregrasp_near_radius,
            pregrasp_far_weight=args.pregrasp_far_weight,
            pregrasp_near_weight=args.pregrasp_near_weight,
            pregrasp_approach_weight=args.pregrasp_approach_weight,
            pregrasp_xy_progress_weight=args.pregrasp_xy_progress_weight,
            pregrasp_xy_10cm_bonus_per_m=args.pregrasp_xy_10cm_bonus,
            pregrasp_xy_5cm_bonus_per_m=args.pregrasp_xy_5cm_bonus,
            pregrasp_xy_reward_mode=args.pregrasp_xy_reward_mode,
            pregrasp_xy_exp_extra_weight_per_m=args.pregrasp_xy_exp_extra_weight,
            pregrasp_xy_exp_decay_m=args.pregrasp_xy_exp_decay,

            near_block_toggle_penalty=args.near_block_toggle_penalty,
            grasp_loss_penalty=args.grasp_loss_penalty,
            grasp_retention_reward_per_step=args.grasp_retention_reward,
            regrasp_bonus_per_event=args.regrasp_bonus,
            regrasp_bonus_cap=args.regrasp_bonus_cap,
            grasp_far_radius_m=args.grasp_far_radius,
            grasp_near_radius_m=args.grasp_near_radius,
            grasp_far_weight=args.grasp_far_weight,
            grasp_near_weight=args.grasp_near_weight,
            alignment_shaping_discount=args.alignment_shaping_discount,
            alignment_reward_enabled=args.alignment_reward_enabled,
            stable_grasp_bonus=args.stable_grasp_bonus,
            grasp_attempt_radius_m=args.grasp_attempt_radius,
            grasp_attempt_timeout_s=args.grasp_attempt_timeout,
            empty_target_entry_penalty=args.empty_target_entry_penalty,
            wrong_target_held_entry_penalty=args.wrong_target_held_entry_penalty,
        )
        if args.training_start_schedule:
            env = EpisodeStartSchedule(env, args.training_start_schedule)
        return env
    return initialize


class EpisodeStartSchedule(gym.Wrapper):
    """Apply a precomputed per-episode color and XY start schedule."""

    def __init__(self, env, schedule: list[dict]):
        super().__init__(env)
        self.schedule = schedule
        self.next_episode = 0
        self.current_item: dict | None = None

    def reset(self, *, seed=None, options=None):
        reset_options = dict(options or {})
        if self.next_episode < len(self.schedule):
            item = self.schedule[self.next_episode]
            self.next_episode += 1
            self.current_item = item
            reset_options["color"] = item["color"]
            reset_options["start_xy"] = item["start_xy_m"]
            observation, info = self.env.reset(seed=seed, options=reset_options)
            info["training_schedule_episode"] = item["episode"]
            info["training_start_type"] = item["start_type"]
            return observation, info

        # SubprocVecEnv auto-resets once when the final episode ends, before
        # the callback stops training. This extra reset is not a training
        # episode; let it use the environment's normal randomized fallback.
        self.current_item = None
        observation, info = self.env.reset(seed=seed, options=reset_options)
        info["training_schedule_episode"] = ""
        info["training_start_type"] = "post_schedule_autoreset"
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        if self.current_item is not None:
            metadata = {
                "training_schedule_episode": self.current_item["episode"],
                "training_start_type": self.current_item["start_type"],
            }
            info.update(metadata)
            if isinstance(info.get("episode_metrics"), dict):
                info["episode_metrics"].update(metadata)
        return observation, reward, terminated, truncated, info


def build_training_start_schedule(args: argparse.Namespace) -> list[dict]:
    """Create a seeded, exactly interleaved schedule for single-worker runs."""
    fraction = args.fixed_y_episode_fraction
    if fraction <= 0:
        return []
    if args.n_envs != 1:
        raise SystemExit("A fixed episode schedule requires --n-envs 1 for exact episode ordering")
    if set(args.colors) != {"red", "blue"}:
        raise SystemExit("The scheduled start mix requires exactly --colors red blue")
    raw_fixed_count = args.episodes * fraction
    fixed_count = round(raw_fixed_count)
    if abs(raw_fixed_count - fixed_count) > 1e-9:
        raise SystemExit("episodes * fixed-y-episode-fraction must be a whole number")
    if fixed_count <= 0 or fixed_count % 4 != 0 or fixed_count >= args.episodes:
        raise SystemExit("Fixed-start count must be positive, below total episodes, and divisible by four")

    rng = np.random.default_rng(args.seed)
    random_count = args.episodes - fixed_count
    random_colors = np.array(
        ["red"] * (random_count // 2) + ["blue"] * (random_count - random_count // 2)
    )
    rng.shuffle(random_colors)
    random_xy = rng.uniform(
        -args.position_noise,
        args.position_noise,
        size=(random_count, 2),
    )
    # Cycle through all color/side combinations equally. Evenly spaced fixed
    # slots are 5, 10, ..., 200 for the requested 40/200 schedule.
    offset = args.fixed_y_start_offset
    fixed_combinations = (
        ("red", offset), ("blue", -offset),
        ("red", -offset), ("blue", offset),
    )
    fixed_slots = {
        ((index + 1) * args.episodes // fixed_count) - 1
        for index in range(fixed_count)
    }
    schedule: list[dict] = []
    random_index = 0
    fixed_index = 0
    for episode_index in range(args.episodes):
        if episode_index in fixed_slots:
            color, y_offset = fixed_combinations[fixed_index % len(fixed_combinations)]
            fixed_index += 1
            start_xy = [0.0, y_offset]
            side_label = "+18cm" if y_offset > 0 else "-18cm"
            start_type = f"fixed_y_{side_label}"
        else:
            color = str(random_colors[random_index])
            start_xy = [float(value) for value in random_xy[random_index]]
            random_index += 1
            start_type = "random_xy_10cm_square"
        schedule.append({
            "episode": episode_index + 1,
            "color": color,
            "start_type": start_type,
            "start_xy_m": start_xy,
        })
    return schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp-rewards", action="store_true")
    parser.add_argument("--pregrasp-rewards", "--retry-alignment-rewards", dest="pregrasp_rewards", action="store_true", help="Use progressive pregrasp and retry-alignment potentials")
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--max-episode-steps", type=int, default=375, help="12.5 Hz; 375 control steps is 30 simulated seconds")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--position-noise", type=float, default=0.05, help="Independent +/- XY variation in meters (0.05 gives a 10 cm square)")
    parser.add_argument(
        "--fixed-y-episode-fraction", type=float, default=0.0,
        help="Fraction of episodes evenly assigned to balanced red/blue starts at +/- the fixed Y offset; requires one env for exact ordering.",
    )
    parser.add_argument("--fixed-y-start-offset", type=float, default=0.18)
    parser.add_argument("--colors", nargs="+", choices=COLORS, default=list(COLORS))
    parser.add_argument("--alternate-colors", action="store_true", help="Alternate the selected colors on each worker's successive episodes; worker phases are offset")
    parser.add_argument("--residual-joint-scale", type=float, default=0.05, help="Maximum absolute joint correction in radians")
    parser.add_argument("--residual-joint-multiplier", type=float, default=1.3)
    parser.add_argument("--gripper-override-threshold", type=float, default=0.55, help="PPO must exceed this normalized magnitude to request a gripper override")
    parser.add_argument("--gripper-override-steps", type=int, default=2, help="Consecutive decisions required for a PPO gripper override")
    parser.add_argument("--joint-residual-penalty", type=float, default=0.02)
    parser.add_argument("--gripper-residual-penalty", type=float, default=0.015)
    parser.add_argument("--pregrasp-hover", type=float, default=0.05, help="Pinch-point height above the cube top for open-gripper prealignment")
    parser.add_argument("--pregrasp-far-radius", type=float, default=1.2)
    parser.add_argument("--pregrasp-near-radius", type=float, default=0.05, help="Pre-pick alignment radius and event threshold (default 5 cm)")
    parser.add_argument("--pregrasp-far-weight", type=float, default=0.5)
    parser.add_argument("--pregrasp-near-weight", type=float, default=4.0)
    parser.add_argument("--pregrasp-approach-weight", type=float, default=2.0, help="Smooth long-range approach potential weight; preserves the sharp near-alignment term")
    parser.add_argument("--pregrasp-xy-progress-weight", type=float, default=10.0, help="Direct reward multiplier per meter of reduced XY pinch-point error; not discounted")
    parser.add_argument("--pregrasp-xy-10cm-bonus", type=float, default=10.0, help="Additional reward per meter of XY improvement while within 10 cm")
    parser.add_argument("--pregrasp-xy-5cm-bonus", type=float, default=10.0, help="Additional reward per meter of XY improvement while within 5 cm")
    parser.add_argument("--pregrasp-xy-reward-mode", choices=("piecewise", "exponential"), default="piecewise")
    parser.add_argument("--pregrasp-xy-exp-extra-weight", type=float, default=170.0, help="Additional near-field marginal XY reward per meter at zero distance")
    parser.add_argument("--pregrasp-xy-exp-decay", type=float, default=0.05, help="Exponential XY reward decay length in meters")
    parser.add_argument("--near-block-toggle-penalty", type=float, default=0.25, help="Penalty each time the residual opens near the block before a stable hold")
    parser.add_argument("--grasp-loss-penalty", type=float, default=5.0, help="Penalty per confirmed loss of a stable grasp before placement")
    parser.add_argument("--grasp-retention-reward", type=float, default=0.02, help="Per-decision bonus for maintaining a lifted stable hold outside the target area")
    parser.add_argument("--regrasp-bonus", type=float, default=0.5, help="Bonus per confirmed regrasp after a grasp loss")
    parser.add_argument("--regrasp-bonus-cap", type=float, default=3.0, help="Maximum total regrasp bonus per episode")
    parser.add_argument("--grasp-far-radius", type=float, default=0.8)
    parser.add_argument("--grasp-near-radius", type=float, default=0.04)
    parser.add_argument("--grasp-far-weight", type=float, default=0.25)
    parser.add_argument("--grasp-near-weight", type=float, default=0.75)
    parser.add_argument("--alignment-shaping-discount", type=float, default=0.99)
    parser.add_argument(
        "--alignment-reward-enabled", action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the open/closed alignment-potential reward (XY approach reward is controlled separately).",
    )
    parser.add_argument("--grasp-attempt-radius", type=float, default=0.10)
    parser.add_argument("--grasp-attempt-timeout", type=float, default=0.60)
    parser.add_argument("--empty-target-entry-penalty", type=float, default=100.0)
    parser.add_argument("--wrong-target-held-entry-penalty", type=float, default=100.0)
    parser.add_argument("--stable-grasp-bonus", type=float, default=2.0)
    parser.add_argument("--initial-log-std", type=float, default=-2.0, help="Initial PPO action log standard deviation; lower reduces early exploratory residuals")
    parser.add_argument("--initial-gripper-log-std", type=float, default=-0.5, help="Separate initial gripper exploration scale so PPO can still learn sustained overrides")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100, help="Save a paired residual-vs-ACT evaluation at this many completed episodes")
    parser.add_argument("--eval-episodes-per-color", type=int, default=5)
    parser.add_argument("--eval-seed", type=int, default=20261208, help="Fixed seed base reused at every periodic evaluation for paired comparisons")
    parser.add_argument("--act-checkpoint", type=Path, default=DEFAULT_ACT)
    parser.add_argument("--resume", type=Path, help="Continue PPO weights and optimizer state from a residual checkpoint")
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu", help="PPO learner device; CPU is sufficient for the small residual MLP")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "residual_ppo_lossfix_pregrasp_rewards_from400_200ep")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1 or args.n_envs < 1 or args.max_episode_steps < 1:
        raise SystemExit("episodes, n-envs, and max-episode-steps must be positive")
    if args.batch_size < 1 or args.n_epochs < 1 or args.checkpoint_every < 1 or args.eval_every < 1:
        raise SystemExit("batch-size, n-epochs, checkpoint-every, and eval-every must be positive")
    if args.eval_episodes_per_color < 1:
        raise SystemExit("eval-episodes-per-color must be positive")
    if not 0 <= args.fixed_y_episode_fraction < 1:
        raise SystemExit("fixed-y-episode-fraction must be in [0, 1)")
    if args.fixed_y_start_offset <= 0:
        raise SystemExit("fixed-y-start-offset must be positive")
    if args.pregrasp_rewards and not args.grasp_rewards:
        raise SystemExit("--pregrasp-rewards requires --grasp-rewards")
    if args.alternate_colors and len(args.colors) < 2:
        raise SystemExit("--alternate-colors requires at least two --colors")
    if args.residual_joint_scale <= 0 or args.residual_joint_multiplier <= 0 or args.gripper_override_steps < 1:
        raise SystemExit("residual-joint-scale, multiplier, and gripper-override-steps must be positive")
    if (args.joint_residual_penalty < 0 or args.gripper_residual_penalty < 0
            or args.pregrasp_xy_progress_weight < 0
            or args.pregrasp_xy_10cm_bonus < 0 or args.pregrasp_xy_5cm_bonus < 0
            or args.pregrasp_xy_exp_extra_weight < 0 or args.pregrasp_xy_exp_decay <= 0
            or args.near_block_toggle_penalty < 0 or args.grasp_loss_penalty < 0
            or args.grasp_retention_reward < 0 or args.regrasp_bonus < 0
            or args.regrasp_bonus_cap < 0):
        raise SystemExit("residual penalties and reward weights must be nonnegative")
    if not 0 < args.gripper_override_threshold <= 1:
        raise SystemExit("gripper-override-threshold must be in (0, 1]")
    if not args.act_checkpoint.is_file():
        raise SystemExit(f"Frozen ACT checkpoint not found: {args.act_checkpoint}")
    if args.resume is not None and not args.resume.is_file():
        raise SystemExit(f"Residual PPO checkpoint not found: {args.resume}")
    if args.act_device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--act-device cuda requested, but CUDA is unavailable")
    args.training_start_schedule = build_training_start_schedule(args)
    args.output.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)
    torch.set_num_threads(1)
    config = {
        "episodes": args.episodes,
        "grasp_rewards": args.grasp_rewards,
        "pregrasp_rewards": args.pregrasp_rewards,
        "alignment_reward_enabled": args.alignment_reward_enabled,
        "n_envs": args.n_envs,
        "max_episode_steps": args.max_episode_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "position_noise_m": args.position_noise,
        "training_start_schedule": {
            "enabled": bool(args.training_start_schedule),
            "episodes": len(args.training_start_schedule),
            "fixed_y_episode_fraction": args.fixed_y_episode_fraction,
            "fixed_y_start_offset_m": args.fixed_y_start_offset,
            "fixed_start_count": sum(
                row["start_type"].startswith("fixed_y_")
                for row in args.training_start_schedule
            ),
            "random_start_count": sum(
                row["start_type"] == "random_xy_10cm_square"
                for row in args.training_start_schedule
            ),
            "fixed_start_spacing": "evenly spaced across the complete episode sequence",
            "fixed_color_y_combinations": {
                f"{color}_{'plus' if y > 0 else 'minus'}_18cm": sum(
                    row["start_type"].startswith("fixed_y_")
                    and row["color"] == color
                    and row["start_xy_m"][1] == y
                    for row in args.training_start_schedule
                )
                for color, y in (("red", args.fixed_y_start_offset),
                                 ("red", -args.fixed_y_start_offset),
                                 ("blue", args.fixed_y_start_offset),
                                 ("blue", -args.fixed_y_start_offset))
            } if args.training_start_schedule else {},
            "random_xy_distribution": (
                f"independent uniform x,y in [-{args.position_noise}, +{args.position_noise}] meters"
            ) if args.training_start_schedule else None,
            "schedule_file": "start_schedule.json" if args.training_start_schedule else None,
        },
        "color_observation": "resolved RGB channels, each normalized from [0, 1] to [-1, 1]",
        "colors": args.colors,
        "alternate_colors": args.alternate_colors,
        "color_schedule": (
            "explicit balanced episode schedule; fixed starts have 10 episodes per color/Y combination and random starts have 80 episodes per color"
            if args.training_start_schedule else
            "per-worker alternation with worker phases offset" if args.alternate_colors
            else "random choice per episode"
        ),
        "residual_joint_scale_rad": args.residual_joint_scale,
        "joint_correction_hard_cap_rad": args.residual_joint_scale,
        "residual_joint_multiplier": args.residual_joint_multiplier,
        "gripper_override_threshold": args.gripper_override_threshold,
        "gripper_override_steps": args.gripper_override_steps,
        "joint_residual_penalty": args.joint_residual_penalty,
        "gripper_residual_penalty": args.gripper_residual_penalty,
        "empty_target_entry_penalty": args.empty_target_entry_penalty,
        "wrong_target_held_entry_penalty": args.wrong_target_held_entry_penalty,
        "initial_log_std": args.initial_log_std,
        "initial_gripper_log_std": args.initial_gripper_log_std,
        "seed": args.seed,
        "eval_every_episodes": args.eval_every,
        "eval_episodes_per_color": args.eval_episodes_per_color,
        "eval_seed": args.eval_seed,
        "save_paired_rollout_videos": True,
        "paired_rollout_video_format": "front/side/wrist RGB stitched horizontally at 6.25 fps",
        "act_checkpoint": str(args.act_checkpoint.resolve()),
        "resumed_from": str(args.resume.resolve()) if args.resume else None,
        "act_device": args.act_device,
        "ppo_device": args.device,
        "reward": {
            "pregrasp_alignment": {
                "enabled": args.pregrasp_rewards,
                "potential_reward_enabled": args.alignment_reward_enabled,
                "xy_approach_reward_enabled": args.pregrasp_rewards,
                "open_gripper_target": "pinch-pad center directly above cube center, hover height above cube top",
                "hover_height_m": args.pregrasp_hover,
                "far_radius_m": args.pregrasp_far_radius,
                "near_radius_m": args.pregrasp_near_radius,
                "cube_side_m": 0.05,
                "near_radius_equals_cube_side": abs(args.pregrasp_near_radius - 0.05) < 1e-9,
                "far_weight": args.pregrasp_far_weight,
                "near_weight": args.pregrasp_near_weight,
                "approach_weight": args.pregrasp_approach_weight,
                "xy_progress_weight_per_m": args.pregrasp_xy_progress_weight,
                "xy_10cm_bonus_per_m": args.pregrasp_xy_10cm_bonus,
                "xy_5cm_bonus_per_m": args.pregrasp_xy_5cm_bonus,
                "xy_reward_mode": args.pregrasp_xy_reward_mode,
                "xy_exponential_extra_weight_per_m": args.pregrasp_xy_exp_extra_weight,
                "xy_exponential_decay_m": args.pregrasp_xy_exp_decay,
                "xy_progress_reward": (
                    "w0*(d_prev-d_now) + A*L*(exp(-d_now/L)-exp(-d_prev/L)); "
                    "d is XY pinch-center-to-block-center distance in meters; "
                    "signed, so moving closer is positive and farther is negative"
                    if args.pregrasp_xy_reward_mode == "exponential" else
                    "w0*(d_prev-d_now) + w10*(min(d_prev,0.10)-min(d_now,0.10)) + w5*(min(d_prev,0.05)-min(d_now,0.05)); "
                    "d is XY pinch-center-to-block-center distance in meters; "
                    "each term is signed, so moving closer is positive and farther is negative"
                ),
                "xy_progress_marginal_slope_per_m": (
                    {
                        "outside_10cm": args.pregrasp_xy_progress_weight,
                        "within_10cm": args.pregrasp_xy_progress_weight + args.pregrasp_xy_10cm_bonus,
                        "within_5cm": args.pregrasp_xy_progress_weight + args.pregrasp_xy_10cm_bonus + args.pregrasp_xy_5cm_bonus,
                    }
                    if args.pregrasp_xy_reward_mode == "piecewise" else None
                ),
                "xy_exponential_reward": "w0*(d_prev-d_now) + A*L*(exp(-d_now/L)-exp(-d_prev/L)); marginal reward per meter is w0 + A*exp(-d/L), signed and active at every distance while not held",
                "xy_exponential_max_additional_reward_from_far_to_zero": (
                    args.pregrasp_xy_exp_extra_weight * args.pregrasp_xy_exp_decay
                    if args.pregrasp_xy_reward_mode == "exponential" else None
                ),
                "near_block_toggle_penalty_per_event": args.near_block_toggle_penalty,
                "grasp_loss_penalty_per_event": args.grasp_loss_penalty,
                "grasp_retention_reward_per_decision": args.grasp_retention_reward,
                "regrasp_bonus_per_confirmed_event": args.regrasp_bonus,
                "regrasp_bonus_cap_per_episode": args.regrasp_bonus_cap,
                "pregrasp_and_xy_shaping_active_when_not_currently_held": True,
                "target_progress_active_only_when_currently_held_after_lift": True,
                "held_retention_condition": "stable bilateral grasp, lifted, and block not overlapping the target area",
                "regrasp_bonus_condition": "stable grasp after a confirmed grasp loss; capped per episode",
                "closed_gripper_target": "pinch-pad center at cube center",
                "closed_far_radius_m": args.grasp_far_radius,
                "closed_near_radius_m": args.grasp_near_radius,
                "closed_far_weight": args.grasp_far_weight,
                "closed_near_weight": args.grasp_near_weight,
                "potential": "far_weight*clip(1-distance/far_radius,0,1)^2 + near_weight*clip(1-distance/near_radius,0,1)^2 + approach_weight*exp(-distance/far_radius) for open-gripper pregrasp",
                "reward": "optional gamma*next_potential - current_potential while not currently held; signed XY progress reward (selected piecewise or exponential mode) while not held; target XY progress only after lift while currently held; retention reward while held and lifted outside target; grasp loss penalty and capped confirmed-regrasp bonus",
                "gamma": args.alignment_shaping_discount,
                "failed_attempt_penalty": 0.0,
                "stable_grasp_bonus": args.stable_grasp_bonus,
                "grasp_attempt_radius_m": args.grasp_attempt_radius,
                "grasp_attempt_timeout_s": args.grasp_attempt_timeout,
                "target_progress_gated_until_actual_lift_and_current_hold": True,
                "target_entry_bonus_gated_until_actual_lift": True,
                "empty_gripper_target_entry_penalty": args.empty_target_entry_penalty,
                "empty_gripper_target_entry_condition": "pinch center enters either target's XY outline while no block is held; once per target per episode; suppressed while a released block occupies that target",
                "wrong_target_held_entry_penalty": args.wrong_target_held_entry_penalty,
                "wrong_target_held_entry_condition": "held block footprint overlaps the target for the other color; once per episode",
                "observation_semantics_match_400_checkpoint": False,
                "act_gripper_command_gated": False,
            },
        },
    }
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if args.training_start_schedule:
        (args.output / "start_schedule.json").write_text(
            json.dumps({
                "seed": args.seed,
                "episodes": args.training_start_schedule,
            }, indent=2),
            encoding="utf-8",
        )
    env_fns = [make_env(rank, args) for rank in range(args.n_envs)]
    # A single environment does not need multiprocessing. On Windows, spawned
    # workers can select a different Python executable than the venv launcher;
    # keeping the one scheduled env in-process avoids that fragile worker path.
    if args.n_envs == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    try:
        rollout_steps = 256
        buffer_size = rollout_steps * args.n_envs
        batch_size = min(args.batch_size, buffer_size)
        if args.resume:
            model = PPO.load(str(args.resume), env=vec_env, device=args.device)
            model.tensorboard_log = str(args.output / "tensorboard")
            print(f"Continuing residual PPO from {args.resume}", flush=True)
        else:
            model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=3e-4,
                n_steps=rollout_steps,
                batch_size=batch_size,
                n_epochs=args.n_epochs,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.001,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs={
                    "net_arch": {"pi": [128, 128], "vf": [128, 128]},
                    "log_std_init": args.initial_log_std,
                },
                tensorboard_log=str(args.output / "tensorboard"),
                seed=args.seed,
                device=args.device,
                verbose=1,
            )
            # Joint corrections start with restrained exploration. Keep a broader
            # seventh-channel distribution so PPO can discover sustained gripper
            # overrides; the environment's threshold and two-step persistence
            # prevent isolated samples from chattering the Robotiq command.
            if not hasattr(model.policy, "log_std") or model.policy.log_std.numel() != 7:
                raise RuntimeError("Expected a diagonal Gaussian with seven residual actions")
            with torch.no_grad():
                model.policy.log_std[:6].fill_(args.initial_log_std)
                model.policy.log_std[6].fill_(args.initial_gripper_log_std)
            model.save(str(args.output / "residual_initial"))
        eval_kwargs = {
            "act_checkpoint": args.act_checkpoint,
            "grasp_rewards": args.grasp_rewards,
            "pregrasp_rewards": args.pregrasp_rewards,
            "alignment_reward_enabled": args.alignment_reward_enabled,
            "episode_steps": args.max_episode_steps,
            "position_noise_m": args.position_noise,
            "seed": args.eval_seed,
            "episodes_per_color": args.eval_episodes_per_color,
            "act_device": args.act_device,
            "residual_joint_scale_rad": args.residual_joint_scale,
            "residual_joint_multiplier": args.residual_joint_multiplier,
            "gripper_override_threshold": args.gripper_override_threshold,
            "gripper_override_steps": args.gripper_override_steps,
            "joint_residual_penalty": args.joint_residual_penalty,
            "gripper_residual_penalty": args.gripper_residual_penalty,
            "pregrasp_hover_m": args.pregrasp_hover,
            "pregrasp_far_radius_m": args.pregrasp_far_radius,
            "pregrasp_near_radius_m": args.pregrasp_near_radius,
            "pregrasp_far_weight": args.pregrasp_far_weight,
            "pregrasp_near_weight": args.pregrasp_near_weight,
            "pregrasp_approach_weight": args.pregrasp_approach_weight,
            "pregrasp_xy_progress_weight": args.pregrasp_xy_progress_weight,
            "pregrasp_xy_10cm_bonus_per_m": args.pregrasp_xy_10cm_bonus,
            "pregrasp_xy_5cm_bonus_per_m": args.pregrasp_xy_5cm_bonus,
            "pregrasp_xy_reward_mode": args.pregrasp_xy_reward_mode,
            "pregrasp_xy_exp_extra_weight_per_m": args.pregrasp_xy_exp_extra_weight,
            "pregrasp_xy_exp_decay_m": args.pregrasp_xy_exp_decay,
            "near_block_toggle_penalty": args.near_block_toggle_penalty,
            "grasp_loss_penalty": args.grasp_loss_penalty,
            "grasp_retention_reward_per_step": args.grasp_retention_reward,
            "regrasp_bonus_per_event": args.regrasp_bonus,
            "regrasp_bonus_cap": args.regrasp_bonus_cap,
            "grasp_far_radius_m": args.grasp_far_radius,
            "grasp_near_radius_m": args.grasp_near_radius,
            "grasp_far_weight": args.grasp_far_weight,
            "grasp_near_weight": args.grasp_near_weight,
            "alignment_shaping_discount": args.alignment_shaping_discount,
            "stable_grasp_bonus": args.stable_grasp_bonus,
            "grasp_attempt_radius_m": args.grasp_attempt_radius,
            "grasp_attempt_timeout_s": args.grasp_attempt_timeout,
            "empty_target_entry_penalty": args.empty_target_entry_penalty,
            "wrong_target_held_entry_penalty": args.wrong_target_held_entry_penalty,
        }
        callback = ResidualProgressCallback(
            args.output,
            args.episodes,
            args.checkpoint_every,
            args.eval_every,
            eval_kwargs,
        )
        # This yields exactly the intended number of control decisions per
        # worker up to PPO's vectorized rollout boundary; callback stops by
        # completed episodes so episode count is authoritative.
        model.learn(
            total_timesteps=args.episodes * args.max_episode_steps,
            callback=callback,
            progress_bar=False,
            reset_num_timesteps=not bool(args.resume),
        )
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()

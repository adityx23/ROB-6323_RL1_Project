import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dsrl_env import DSRLEnv, TRAIN_PAIRS
from dsrl_sac import create_agent, save_agent, load_agent


parser = argparse.ArgumentParser()

parser.add_argument("--run", required=True)
parser.add_argument("--base", required=True)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--save-every", type=int, default=200)
parser.add_argument("--eval-every", type=int, default=1000)
parser.add_argument("--eval-reps", type=int, default=2)
parser.add_argument("--utd", type=int, default=1)

args = parser.parse_args()

WORK = Path(os.environ["WORK"])

BASE = WORK / "checkpoints" / args.base
OUT = WORK / "checkpoints" / args.run
OUT.mkdir(parents=True, exist_ok=True)

LOG = OUT / "metrics.jsonl"

assert BASE.exists(), BASE
assert args.steps > 0
assert args.save_every > 0
assert args.eval_every > 0
assert args.eval_reps > 0
assert args.utd > 0

torch.set_num_threads(2)

config = {
    "base": str(BASE),
    "base_hash": hashlib.sha256(BASE.read_bytes()).hexdigest(),
    "seed": args.seed,
    "utd": args.utd,
    "pairs": [list(p) for p in TRAIN_PAIRS],
    "eval_reps": args.eval_reps
}

config_path = OUT / "config.json"

if config_path.exists():

    old = json.loads(config_path.read_text())

    if old != config:
        raise ValueError(
            "Experiment configuration changed. "
            "Choose a different run name."
        )

else:
    config_path.write_text(json.dumps(config, indent=2))


def log(record):

    line = json.dumps(
        record,
        default=lambda x: x.item()
    )

    print(line, flush=True)

    with LOG.open("a") as f:
        f.write(line + "\n")


class TrainingWrapper(gym.Wrapper):

    def __init__(self, env, episode=0):

        super().__init__(env)

        self.episode = episode
        self.total_steps = 0
        self.recent = []

    def reset(self, *, seed=None, options=None):

        rng = np.random.default_rng(
            [args.seed, self.episode]
        )

        pair = TRAIN_PAIRS[
            self.episode % len(TRAIN_PAIRS)
        ]

        settings = {
            "pair": pair,
            "scene_seed": int(
                rng.integers(1000000, 2000000000)
            ),
            "top_idx": int(rng.integers(2))
        }

        self.episode += 1

        return self.env.reset(
            seed=seed,
            options=settings
        )

    def step(self, action):

        obs, reward, term, trunc, info = (
            self.env.step(action)
        )

        self.total_steps += 1

        if term or trunc:

            self.recent.append(info)
            self.recent = self.recent[-50:]

            log({
                "type": "train_episode",
                "episode": self.episode,
                "step": self.total_steps,
                "pair": info["pair"],
                "seed": info["scene_seed"],
                "reward": round(
                    info["episode_reward"], 4
                ),
                "success": info["success"],
                "wrong_order": info["wrong_order"],
                "lifted": info["lifted"],
                "transported": info["transported"],
                "max_lift_cm": round(
                    info["max_lift_cm"], 3
                ),
                "min_distance_cm": round(
                    info["min_distance_cm"], 3
                ),
                "decisions": info["decisions"]
            })

        return obs, reward, term, trunc, info


def evaluate(env, agent, mode):

    results = []

    for rep in range(args.eval_reps):

        for i, pair in enumerate(TRAIN_PAIRS):

            seed = 700000 + rep * 100 + i

            obs, _ = env.reset(
                seed=seed,
                options={
                    "pair": pair,
                    "scene_seed": seed,
                    "top_idx": (rep + i) % 2
                }
            )

            rng = np.random.default_rng(seed)

            while True:

                if mode == "baseline":

                    noise = rng.standard_normal(
                        210
                    ).astype(np.float32)

                    obs, _, term, trunc, info = (
                        env.execute_noise(noise)
                    )

                else:

                    action, _ = agent.predict(
                        obs,
                        deterministic=True
                    )

                    obs, _, term, trunc, info = (
                        env.step(action)
                    )

                if term or trunc:
                    break

            results.append(info)

            log({
                "type": "eval_episode",
                "mode": mode,
                "step": agent.num_timesteps,
                "pair": pair,
                "seed": seed,
                "success": info["success"],
                "lifted": info["lifted"],
                "transported": info["transported"],
                "wrong_order": info["wrong_order"],
                "max_lift_cm": info["max_lift_cm"],
                "min_distance_cm": info["min_distance_cm"]
            })

    report = {
        "type": "evaluation",
        "mode": mode,
        "step": agent.num_timesteps,
        "episodes": len(results)
    }

    for key in [
        "success",
        "lifted",
        "wrong_lift",
        "transported",
        "wrong_order"
    ]:

        report[key + "_pct"] = round(
            100 * np.mean(
                [r[key] for r in results]
            ), 2
        )

    for key in [
        "episode_reward",
        "max_lift_cm",
        "min_distance_cm"
    ]:

        report["mean_" + key] = round(
            float(np.mean(
                [r[key] for r in results]
            )), 4
        )

    log(report)

    return report


def main():

    print("Loading frozen policy:", BASE)
    print("Training directory:", OUT)
    print("GPU:", torch.cuda.get_device_name(0))

    latest = OUT / "latest.json"

    metadata = {}

    if latest.exists():
        metadata = json.loads(
            latest.read_text()
        ).get("metadata", {})

    start_episode = metadata.get("episode", 0)

    env = DSRLEnv(
        BASE,
        device="cuda",
        pairs=TRAIN_PAIRS
    )

    train_env = TrainingWrapper(
        env,
        episode=start_episode
    )

    try:

        if latest.exists():

            agent = load_agent(
                train_env,
                OUT,
                device="cpu"
            )

        else:

            agent = create_agent(
                train_env,
                device="cpu",
                seed=args.seed,
                gradient_steps=args.utd
            )

        train_env.total_steps = agent.num_timesteps

        baseline_file = OUT / "baseline.json"

        if not baseline_file.exists():

            print("Evaluating unsteered baseline")

            baseline = evaluate(
                env, agent, "baseline"
            )

            baseline_file.write_text(
                json.dumps(baseline, indent=2)
            )

        print("Starting DSRL training")

        while agent.num_timesteps < args.steps:

            current = agent.num_timesteps

            next_eval = (
                current // args.eval_every + 1
            ) * args.eval_every

            chunk = min(
                args.save_every,
                args.steps - current,
                next_eval - current
            )

            t0 = time.perf_counter()

            agent.learn(
                total_timesteps=chunk,
                reset_num_timesteps=False
            )

            elapsed = time.perf_counter() - t0

            report = {
                "type": "training",
                "step": agent.num_timesteps,
                "updates": agent._n_updates,
                "buffer_size": agent.replay_buffer.size(),
                "transitions_per_sec": round(
                    chunk / elapsed, 3
                )
            }

            for key in [
                "train/actor_loss",
                "train/critic_loss",
                "train/ent_coef"
            ]:

                value = agent.logger.name_to_value.get(key)

                if value is not None:
                    report[key] = float(value)

            if train_env.recent:

                for key in [
                    "success",
                    "lifted",
                    "transported",
                    "episode_reward",
                    "min_distance_cm"
                ]:

                    report["recent_" + key] = round(
                        float(np.mean([
                            r[key]
                            for r in train_env.recent
                        ])), 4
                    )

            log(report)

            save_agent(
                agent,
                OUT,
                metadata={
                    "episode": train_env.episode,
                    "base_hash": config["base_hash"]
                }
            )

            if (
                agent.num_timesteps % args.eval_every == 0
                or agent.num_timesteps == args.steps
            ):

                step = agent.num_timesteps

                agent.save(
                    str(OUT / f"policy_{step}.zip")
                )

                print("Running development evaluation")

                result = evaluate(
                    env, agent, "dsrl"
                )

                (OUT / f"eval_{step}.json").write_text(
                    json.dumps(result, indent=2)
                )

                # Evaluation used the same simulator.
                # Reset before collecting more transitions.
                agent.set_env(
                    train_env,
                    force_reset=True
                )

        print("DSRL TRAINING COMPLETE")

    finally:
        env.close()


if __name__ == "__main__":
    main()

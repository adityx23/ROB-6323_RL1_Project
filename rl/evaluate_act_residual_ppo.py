"""Paired-seed evaluation of ACT-120k with and without a trained PPO residual."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ / "diverse"))
from act_residual_ppo import FrozenACT120k, PPOConfig, ResidualActorCritic
from evaluate_act_60k_trained import make_episodes
import eval_colored as ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="ACT-120k base run directory")
    p.add_argument("--residual", required=True, help="residual_final.pt from PPO training")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-episode-steps", type=int, default=2500)
    p.add_argument("--coverage", type=float, default=1.3)
    p.add_argument("--replan-rows", type=int, default=5)
    p.add_argument("--seed", type=int, default=60000)
    a = p.parse_args()
    output = pathlib.Path(a.out)
    output.mkdir(parents=True, exist_ok=False)
    bundle = torch.load(a.residual, map_location="cpu", weights_only=False)
    raw_cfg = dict(bundle["ppo_config"])
    raw_cfg["residual_scale"] = tuple(raw_cfg["residual_scale"])
    cfg = PPOConfig(**raw_cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    residual = ResidualActorCritic(cfg, device)
    residual.load_state_dict(bundle["actor_critic"])
    base = FrozenACT120k(a.checkpoint, device)
    episodes = make_episodes(a.episodes)
    args = type("EvalArgs", (), {"policy": "act120k_base", "out": output, "coverage": a.coverage,
                                  "max_steps": a.max_episode_steps, "shard": 0, "nshards": 1,
                                  "limit": 0, "replan_rows": a.replan_rows, "videos_all": False,
                                  "log_states": False})()
    for mode in ("base", "residual"):
        args.policy = f"act120k_{mode}"
        for start in range(0, len(episodes), 2):
            batch = episodes[start:start + 2]
            def infer(obs, use_residual=(mode == "residual")):
                return base.infer_one(obs, residual if use_residual else None)
            ev.run(args, episodes=batch, infer=infer, upstream=True)
        ev.summary(output, args.policy)
    summary = {"base_checkpoint": str(a.checkpoint), "residual_checkpoint": str(a.residual),
               "episodes": len(episodes), "seed_start": a.seed,
               "results_file": str(output / "results.jsonl")}
    (output / "paired_eval_config.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

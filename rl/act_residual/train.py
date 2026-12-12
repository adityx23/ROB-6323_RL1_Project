"""Train a bounded PPO action residual over a frozen ACT-120k checkpoint.

Copied from branch ma9911 (rl/train_act_residual_ppo.py, Mudit, commit 21067ed). With the default flags it trains
exactly as the original. Changes:
  * reward options (all 0 = off = the original reward, sparse success + --progress-reward shaping):
      --wrong-penalty p     -p when the episode ends in a wrong-order stack
      --time-penalty k      -k every decision
      --milestone m         +m the first time per episode phi >= 0.4 (prompted cube lifted) and again at phi >= 0.9
                            (carried over the bottom cube); not potential-based
      --bootstrap-timeouts  a 2500-step timeout is a truncation, not a terminal state: keep gamma*phi' in the
                            shaping and bootstrap V(s') instead of 0 (the original treats timeouts as terminal)
  * resumes from OUT/latest.pt when it exists (--no-resume to start over), so a timed-out job can be resubmitted
  * imports resolve from this folder (copied ACT wrapper / env / upstream OCBench adapter)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import signal
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJ = pathlib.Path(os.environ.get("PROJ", HERE.parent))
import sys
sys.path.insert(0, str(HERE))
from act_residual_ppo import (FrozenACT120k, PPOConfig, ResidualActorCritic, apply_residual,
                              make_actor_observation, ppo_update)
from color_env import ColoredStackEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="ACT run directory, e.g. runs/upstream/runs/act_diverse_120k")
    p.add_argument("--out", required=True)
    p.add_argument("--updates", type=int, default=100000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--max-episode-steps", type=int, default=2500)
    p.add_argument("--warmup-steps", type=int, default=0, help="Initial decisions with zero residual")
    p.add_argument("--progress-reward", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=120017)
    p.add_argument("--max-hours", type=float, default=3.8)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=10, help="Run periodic evaluation after this many PPO updates")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=920000,
                   help="Fixed held-out initial conditions reused at each periodic evaluation")
    p.add_argument("--residual-scale", type=float, default=0.05)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--rows-per-step", type=int, default=5)
    p.add_argument("--hold", type=int, default=5)
    p.add_argument("--coverage", type=float, default=1.3)
    p.add_argument("--wrong-penalty", type=float, default=0.0, help="reward -p for a wrong-order stack")
    p.add_argument("--time-penalty", type=float, default=0.0, help="reward -k per decision (25 control steps)")
    p.add_argument("--milestone", type=float, default=0.0, help="reward +m per progress milestone (phi 0.4, 0.9)")
    p.add_argument("--bootstrap-timeouts", action="store_true",
                   help="treat the 2500-step timeout as truncation (bootstrap V, keep phi') instead of terminal")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="ignore an existing OUT/latest.pt")
    p.add_argument("--gripper-close", type=float,
                   help="latch the gripper fully closed once the (ACT + residual) target reaches this (evaluate.py)")
    p.add_argument("--gripper-open", type=float, help="target below which the latch releases (default close / 2)")
    return p.parse_args()


MILESTONES = (0.4, 0.9)  # phi: prompted cube lifted 5 cm / carried nearly over the bottom cube (color_env.progress)


def save_checkpoint(path: pathlib.Path, model: ResidualActorCritic, optimizer, cfg, base, update, counters):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format": "act120k_action_residual_ppo_v1", "update": update,
                "base_checkpoint": str(base), "base_checkpoint_step": 120000,
                "ppo_config": vars(cfg), "actor_critic": model.state_dict(),
                "optimizer": optimizer.state_dict(), "counters": counters}, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def evaluate_residual(base, model, eval_env, seeds, pairs, top_idx, update, eval_log, eval_summary_log):
    """Evaluate the deterministic residual on a fixed randomized 10-episode set."""
    observations = eval_env.reset(seeds=seeds, pairs=pairs, top_idx=top_idx)
    successes, stacked, max_phi = [], [], []
    while eval_env.live.any():
        features, chunks = base.predict(observations)
        states = torch.as_tensor(np.stack([o["observation/state"] for o in observations]),
                                 device=base.device)
        actor_obs = make_actor_observation(features, states, chunks[:, 0, :7])
        residual, _raw, _logp, _value = model.act(actor_obs, deterministic=True)
        corrected = apply_residual(chunks, residual, rows=eval_env.C)
        next_observations, _reward, done, info = eval_env.step(corrected.cpu().numpy())
        for i in np.where(done)[0]:
            rec = {"update": update, "episode": int(eval_env.episode_id[i]),
                   "seed": int(eval_env.seeds[i]), "top_color": eval_env.pairs[i][0],
                   "bottom_color": eval_env.pairs[i][1], "prompted_top_index": int(eval_env.top_idx[i]),
                   "success": bool(info["success"][i]), "stacked": bool(info["stacked"][i]),
                   "length": int(info["length"][i]), "max_phi": float(info["max_phi"][i])}
            eval_log.write(json.dumps(rec) + "\n")
            successes.append(rec["success"])
            stacked.append(rec["stacked"])
            max_phi.append(rec["max_phi"])
        if next_observations is None:
            break
        observations = next_observations
    summary = {"update": update, "episodes": len(successes), "successes": int(sum(successes)),
               "success_rate": float(np.mean(successes)) if successes else 0.0,
               "stacked_rate": float(np.mean(stacked)) if stacked else 0.0,
               "mean_max_phi": float(np.mean(max_phi)) if max_phi else 0.0,
               "seeds": [int(x) for x in seeds]}
    eval_summary_log.write(json.dumps(summary) + "\n")
    print("periodic_eval=" + json.dumps(summary), flush=True)
    return summary


def main():
    a = parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resume_ck = None
    if a.resume and (out / "latest.pt").exists():
        resume_ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
    start_update = int(resume_ck["update"]) + 1 if resume_ck else 1
    seed = a.seed + 1000 * (start_update - 1)  # a resumed run draws new episodes, not the first run's again
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    base = FrozenACT120k(a.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = (a.residual_scale,) * 7
    cfg = PPOConfig(obs_dim=base.feature_dim + 19 + 7, residual_scale=scale,
                    actor_lr=a.learning_rate, critic_lr=a.learning_rate)
    model = ResidualActorCritic(cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.learning_rate, eps=1e-5)
    if resume_ck:
        model.load_state_dict(resume_ck["actor_critic"])
        optimizer.load_state_dict(resume_ck["optimizer"])
    env = ColoredStackEnv(num_envs=a.num_envs, coverage=a.coverage,
                          max_steps=a.max_episode_steps, rows_per_step=a.rows_per_step,
                          hold=a.hold, seed=seed)
    env.event_logging = True
    eval_env = ColoredStackEnv(num_envs=a.eval_episodes, coverage=a.coverage,
                               max_steps=a.max_episode_steps, rows_per_step=a.rows_per_step,
                               hold=a.hold, seed=a.eval_seed)
    eval_env.event_logging = False
    if a.gripper_close is not None:
        from evaluate import GripperLatch

        grip_open = a.gripper_open if a.gripper_open is not None else a.gripper_close / 2
        env.gripper_filter = GripperLatch(a.gripper_close, grip_open)
        eval_env.gripper_filter = GripperLatch(a.gripper_close, grip_open)
        print(f"gripper latch: close >= {a.gripper_close}, open < {grip_open}", flush=True)
    eval_rng = np.random.default_rng(a.eval_seed)
    pair_order = eval_rng.permutation(len(eval_env.train_pairs))
    eval_pairs = [eval_env.train_pairs[i] for i in pair_order[:a.eval_episodes]]
    if len(eval_pairs) < a.eval_episodes:
        eval_pairs.extend(eval_env.sample_pairs(a.eval_episodes - len(eval_pairs)))
    eval_top_idx = eval_rng.integers(2, size=a.eval_episodes)
    eval_seeds = np.arange(a.eval_seed, a.eval_seed + a.eval_episodes, dtype=np.uint32)
    obs_list = env.reset()
    features, base_chunks = base.predict(obs_list)
    actor_obs = make_actor_observation(features, torch.as_tensor(
        np.stack([o["observation/state"] for o in obs_list]), device=base.device), base_chunks[:, 0, :7])
    rng = np.random.default_rng(seed)
    episode_returns = np.zeros(a.num_envs, np.float32)
    episode_decisions = np.zeros(a.num_envs, np.int32)
    completed = successes = total_decisions = 0
    if resume_ck:
        c = resume_ck.get("counters", {})
        completed, successes, total_decisions = (int(c.get(k, 0)) for k in ("episodes", "successes", "decisions"))
        print(f"resumed {out / 'latest.pt'} after update {start_update - 1}: {c}", flush=True)
    start_time = time.time()
    stop_requested = False
    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)

    with open(out / "run_config.json", "w") as f:
        json.dump({"args": vars(a), "ppo_config": vars(cfg), "device": device,
                   "base_checkpoint": str(a.checkpoint), "base_checkpoint_step": 120000,
                   "actor_observation": "mean pooled frozen ACT encoder tokens + 19D proprio + first absolute ACT target",
                   "residual_application": "same 7D offset added to first 5 rows of the 10-row ACT chunk",
                   "periodic_eval": {"every_updates": a.eval_every, "episodes": a.eval_episodes,
                                     "fixed_seeds": eval_seeds.tolist(),
                                     "trained_pairs": eval_pairs, "top_indices": eval_top_idx.tolist()},
                   "log_files": ["train.jsonl", "episodes.jsonl", "decisions.jsonl", "events.jsonl",
                                 "eval_episodes.jsonl", "eval_summary.jsonl"]}, f, indent=2)

    train_log = open(out / "train.jsonl", "a", buffering=1)
    episode_log = open(out / "episodes.jsonl", "a", buffering=1)
    decision_log = open(out / "decisions.jsonl", "a", buffering=1)
    event_log = open(out / "events.jsonl", "a", buffering=1)
    eval_log = open(out / "eval_episodes.jsonl", "a", buffering=1)
    eval_summary_log = open(out / "eval_summary.jsonl", "a", buffering=1)
    counters = {}
    training_seconds = 0.0
    try:
        for update in range(start_update, a.updates + 1):
            update_started = time.time()
            rollout = {k: [] for k in ("obs", "raw", "logp", "value", "reward", "done", "valid", "next_value")}
            for _ in range(a.rollout_steps):
                if stop_requested or training_seconds + time.time() - update_started >= a.max_hours * 3600:
                    break
                live = env.live.copy()
                with torch.no_grad():
                    residual, raw, logp, value = model.act(actor_obs)
                residual_np = residual.cpu().numpy()
                decision_number = total_decisions
                if decision_number < a.warmup_steps:
                    residual_np[:] = 0.0
                corrected = apply_residual(base_chunks, residual_np, rows=a.rows_per_step)
                phi0 = env.phi.copy()
                best_phi0 = env.max_phi.copy()
                next_obs_list, sparse_reward, done, info = env.step(corrected.cpu().numpy())
                if next_obs_list is None:
                    # Every world has ended. Bootstrapping a timeout needs V of the real final state.
                    next_obs_list = env.observe() if a.bootstrap_timeouts else obs_list
                next_features, next_chunks = base.predict(next_obs_list)
                next_states = torch.as_tensor(np.stack([o["observation/state"] for o in next_obs_list]),
                                              device=base.device)
                next_actor_obs = make_actor_observation(next_features, next_states, next_chunks[:, 0, :7])
                with torch.no_grad():
                    next_value = model.critic(next_actor_obs).squeeze(-1)
                done = np.asarray(done, bool)
                stacked_now = np.asarray(info["stacked"], bool)
                timed_out = done & ~stacked_now & (env.t >= a.max_episode_steps)
                terminal = done & ~timed_out if a.bootstrap_timeouts else done
                phi1 = np.asarray(info["phi"], np.float32)
                shaped = np.asarray(sparse_reward, np.float32) + a.progress_reward * (
                    cfg.gamma * np.where(terminal, 0.0, phi1) - phi0)
                wrong = done & stacked_now & ~np.asarray(info["success"], bool)
                milestones = sum(((best_phi0 < th) & (phi1 >= th)).astype(np.float32) for th in MILESTONES)
                shaped = (shaped - a.wrong_penalty * wrong - a.time_penalty
                          + a.milestone * milestones).astype(np.float32)
                for i in np.where(live)[0]:
                    episode_returns[i] += shaped[i]
                    episode_decisions[i] += 1
                    decision_log.write(json.dumps({
                        "update": update, "decision": decision_number, "episode": int(env.episode_id[i]),
                        "world": int(i), "decision_in_episode": int(episode_decisions[i]),
                        "control_steps": int(info["length"][i]), "prompt": env.prompts[i],
                        "top_color": env.pairs[i][0], "bottom_color": env.pairs[i][1],
                        "sparse_reward": float(sparse_reward[i]), "shaped_reward": float(shaped[i]),
                        "phi_before": float(phi0[i]), "phi_after": float(info["phi"][i]),
                        "residual": residual_np[i].round(6).tolist(),
                        "residual_scale": a.residual_scale, "done": bool(done[i]), "terminal": bool(terminal[i]),
                        "timed_out": bool(timed_out[i]), "wrong_order": bool(wrong[i]),
                        "milestones": int(milestones[i]),
                        "success": bool(info["success"][i]), "stacked": bool(info["stacked"][i]),
                    }) + "\n")
                for event in env.last_events:
                    event["update"] = update
                    event["decision"] = decision_number
                    event_log.write(json.dumps(event) + "\n")
                for i in np.where(done)[0]:
                    completed += 1
                    successes += int(info["success"][i])
                    episode_log.write(json.dumps({"update": update, "episode": int(env.episode_id[i]),
                        "episode_count": completed, "world": int(i), "return": float(episode_returns[i]),
                        "success": bool(info["success"][i]), "stacked": bool(info["stacked"][i]),
                        "length": int(info["length"][i]), "max_phi": float(info["max_phi"][i]),
                        "top_color": env.pairs[i][0], "bottom_color": env.pairs[i][1],
                        "seconds": round(time.time() - start_time, 2)}) + "\n")
                    episode_returns[i] = 0.0
                    episode_decisions[i] = 0
                total_decisions += 1
                # Keep a rectangular [time, env] rollout so GAE never links
                # one vector world to a different world's next transition.
                rollout["obs"].append(actor_obs.cpu().numpy())
                rollout["raw"].append(raw.cpu().numpy())
                rollout["logp"].append(logp.cpu().numpy())
                rollout["value"].append(value.cpu().numpy())
                rollout["reward"].append(shaped.copy())
                # "done" cuts GAE at every episode end; next_value is 0 only at a true terminal state.
                rollout["done"].append((done | ~live).copy())
                rollout["valid"].append((live & (decision_number >= a.warmup_steps)).copy())
                nv = next_value.cpu().numpy()
                rollout["next_value"].append(np.where(terminal | ~live, 0.0, nv))
                if env.live.any():
                    obs_list, features, base_chunks, actor_obs = next_obs_list, next_features, next_chunks, next_actor_obs
                else:
                    obs_list = env.reset()
                    features, base_chunks = base.predict(obs_list)
                    states = torch.as_tensor(np.stack([o["observation/state"] for o in obs_list]), device=base.device)
                    actor_obs = make_actor_observation(features, states, base_chunks[:, 0, :7])
            if not rollout["obs"]:
                break

            # Vector worlds finish at different times. Keep [time, env] for GAE,
            # then flatten only live decisions for PPO minibatches.
            values = np.asarray(rollout["value"], np.float32)       # [T, N]
            rewards = np.asarray(rollout["reward"], np.float32)     # [T, N]
            dones = np.asarray(rollout["done"], np.float32)         # [T, N]
            next_values = np.asarray(rollout["next_value"], np.float32)
            valid = np.asarray(rollout["valid"], bool)
            advantages = np.zeros_like(rewards)
            gae = np.zeros(a.num_envs, np.float32)
            for t in range(len(rewards) - 1, -1, -1):
                continuation = 1.0 - dones[t]
                delta = rewards[t] + cfg.gamma * next_values[t] - values[t]
                gae = (delta + cfg.gamma * cfg.gae_lambda * continuation * gae) * valid[t]
                advantages[t] = gae
            returns = advantages + values
            if not valid.any():
                break
            update_batch = {"obs": torch.as_tensor(np.asarray(rollout["obs"])[valid], dtype=torch.float32),
                            "raw": torch.as_tensor(np.asarray(rollout["raw"])[valid], dtype=torch.float32),
                            "logp": torch.as_tensor(np.asarray(rollout["logp"])[valid], dtype=torch.float32),
                            "advantages": torch.as_tensor(advantages[valid], dtype=torch.float32),
                            "returns": torch.as_tensor(returns[valid], dtype=torch.float32)}
            ppo_metrics = ppo_update(model, optimizer, update_batch, cfg, rng)
            training_seconds += time.time() - update_started
            counters = {"episodes": completed, "successes": successes, "decisions": total_decisions}
            rec = {"update": update, "rollout_transitions": int(valid.sum()), "success_rate": successes / max(1, completed),
                   "mean_rollout_reward": float(rewards[valid].mean()), "mean_return_target": float(returns[valid].mean()),
                   "mean_advantage": float(advantages[valid].mean()), "training_seconds": round(training_seconds, 2),
                   "wall_seconds": round(time.time() - start_time, 2),
                   **counters, **ppo_metrics}
            train_log.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            save_checkpoint(out / "latest.pt", model, optimizer, cfg, a.checkpoint, update, counters)
            if update % a.checkpoint_every == 0:
                save_checkpoint(out / f"residual_update{update:06d}.pt", model, optimizer, cfg,
                                a.checkpoint, update, counters)
            if ((a.eval_every > 0 and update % a.eval_every == 0) or stop_requested or
                    training_seconds >= a.max_hours * 3600):
                evaluate_residual(base, model, eval_env, eval_seeds, eval_pairs, eval_top_idx,
                                  update, eval_log, eval_summary_log)
            if stop_requested or training_seconds >= a.max_hours * 3600:
                break
    finally:
        final_update = update if "update" in locals() else start_update - 1
        save_checkpoint(out / "latest.pt", model, optimizer, cfg, a.checkpoint, final_update,
                        {"episodes": completed, "successes": successes, "decisions": total_decisions})
        save_checkpoint(out / "residual_final.pt", model, optimizer, cfg, a.checkpoint, final_update,
                        {"episodes": completed, "successes": successes, "decisions": total_decisions})
        train_log.close()
        episode_log.close()
        decision_log.close()
        event_log.close()
        eval_log.close()
        eval_summary_log.close()


if __name__ == "__main__":
    main()

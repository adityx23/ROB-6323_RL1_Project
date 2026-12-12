"""DSRL on a frozen pi0.5 ladder checkpoint (OCBench cube stacking), plus batched in-process evaluation.

    # base policy (noise ~ N(0, I)): the H=30 ladder eval, 200 seeds 12345..12544, no websocket server
    python rl/run_dsrl.py eval  --ckpt $CK --out $OUT --policy-name pi05_s15000
    # steered policy (deterministic actor mean)
    python rl/run_dsrl.py eval  --ckpt $CK --agent $RUN/agent_latest.pkl --out $OUT --policy-name dsrl_s15000
    # train (resumes from $RUN/state.json if present)
    python rl/run_dsrl.py train --ckpt $CK --run $RUN [--num-envs 32 --rounds 300 --warmup-rounds 10 ...]

Eval rows go to OUT/results.jsonl in the overnight format (policy, episode, success, steps, seed, video).
Train logs: RUN/train.jsonl (one line per round = one batch of episodes), RUN/eval.jsonl, RUN/agent_*.pkl.
Training seeds start at 1_000_000 and never overlap the eval seeds (12345 + k).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from dsrl import DSRL, DSRLConfig, Replay  # noqa: E402
from steer_env import SteeredStacking  # noqa: E402

EVAL_SEED = 12345
TRAIN_SEED = 1_000_000


def load_policy(ckpt: str):
    from steer_env import BatchedPi05

    sys.path.insert(0, os.environ["PROJ"] + "/ladder")
    import pi05_ladder

    return BatchedPi05(pi05_ladder._policy(pi05_ladder.get(), ckpt))


def run_episodes(env: SteeredStacking, choose, seeds) -> tuple[np.ndarray, np.ndarray]:
    """One batch of episodes; choose(states) -> (N, H, model_action_dim) noise. Returns success, length."""
    s = env.reset(seeds)
    while not env.all_done:
        s, *_ = env.step(choose(s))
    return env.success.copy(), env.length.copy()


def write_videos(env, out, policy_name, episode0, success):
    import imageio

    vdir = pathlib.Path(out) / "videos" / policy_name / "ocb_stack"
    vdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frames in enumerate(env.frames):
        tag = "success" if success[i] else "failure"
        p = vdir / f"t0_e{episode0 + i}_{tag}.mp4"
        imageio.mimwrite(p, frames, fps=10, quality=7, macro_block_size=8)
        paths.append(str(p.relative_to(out)))
    return paths


def evaluate(env, choose, episodes, out, policy_name, videos=0, seed0=EVAL_SEED):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = env.n
    assert episodes % n == 0, f"--episodes ({episodes}) must be a multiple of --num-envs ({n})"
    allsucc = []
    for b in range(episodes // n):
        env.record = min(videos, n) if b == 0 else 0
        seeds = np.arange(seed0 + b * n, seed0 + (b + 1) * n, dtype=np.uint32)
        t0 = time.time()
        succ, length = run_episodes(env, choose, seeds)
        vids = write_videos(env, out, policy_name, b * n, succ) if env.record else []
        with open(out / "results.jsonl", "a") as f:
            for i in range(n):
                f.write(json.dumps({"policy": policy_name, "bench": "ocb", "suite": "ocb_stack", "task_id": 0,
                                    "task": "stack the two cubes", "episode": int(b * n + i),
                                    "success": bool(succ[i]), "steps": int(length[i]), "seed": int(seeds[i]),
                                    "video": vids[i] if i < len(vids) else None}) + "\n")
        allsucc.append(succ)
        print(f"{policy_name}: batch {b} success {succ.sum()}/{n} ({time.time() - t0:.0f}s)", flush=True)
    rate = float(np.concatenate(allsucc).mean())
    print(f"{policy_name}: success {rate:.3f} over {episodes} episodes", flush=True)
    return rate


def base_chooser(policy, rng):
    return lambda s: rng.standard_normal((len(s), policy.horizon, policy.model_action_dim)).astype(np.float32)


def agent_chooser(agent, deterministic=True):
    return lambda s: agent.to_noise(agent.act(s, deterministic=deterministic))


# ------------------------------------------------------------------------------------------------------- train
def train(a, policy):
    run = pathlib.Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    env = SteeredStacking(policy, a.num_envs, seed=a.seed, replan=a.replan, hold=a.hold)
    state_dim = env.reset(np.arange(a.num_envs, dtype=np.uint32)).shape[1]
    cfg = DSRLConfig(horizon=policy.horizon, model_action_dim=policy.model_action_dim, steer_dims=a.steer_dims,
                     noise_scale=a.noise_scale, hidden=tuple(a.hidden), lr=a.lr, gamma=a.gamma,
                     batch_size=a.batch_size)
    state_file, buf_file = run / "state.json", run / "replay.npz"
    replay = Replay(a.buffer, state_dim, cfg.latent_dim)
    start, env_steps, decisions = 0, 0, 0
    if state_file.exists():
        st = json.loads(state_file.read_text())
        agent = DSRL.load(run / "agent_latest.pkl", seed=a.seed + st["round"])
        z = np.load(buf_file)
        for k in replay.d:
            replay.d[k][: len(z[k])] = z[k]
        replay.n, replay.i = int(z["n"]), int(z["i"])
        start, env_steps, decisions = st["round"], st["env_steps"], st["decisions"]
        print(f"resumed at round {start} (buffer {replay.n})", flush=True)
    else:
        agent = DSRL(cfg, state_dim, seed=a.seed)
        (run / "config.json").write_text(json.dumps({**vars(a), "state_dim": state_dim,
                                                      "latent_dim": cfg.latent_dim}, indent=1))

    def checkpoint(r):
        agent.save(run / "agent_latest.pkl")
        np.savez(buf_file, n=replay.n, i=replay.i, **{k: v[: replay.n] for k, v in replay.d.items()})
        state_file.write_text(json.dumps({"round": r, "env_steps": env_steps, "decisions": decisions}))

    t_start = time.time()
    for r in range(start, a.rounds):
        warm = r < a.warmup_rounds
        if r == a.warmup_rounds:
            agent.set_obs_stats(replay.states())
        seeds = np.arange(TRAIN_SEED + r * a.num_envs, TRAIN_SEED + (r + 1) * a.num_envs, dtype=np.uint32)
        s = env.reset(seeds)
        infos = []
        while not env.all_done:
            live = env.live.copy()
            z = agent.random_latent(env.n) if warm else agent.act(s)
            t0 = env.t
            s2, rew, term, _ = env.step(agent.to_noise(z))
            env_steps += (env.t - t0) * int(live.sum())  # approx: worlds that finish mid-step count fully
            decisions += 1
            replay.add(s[live], z[live], rew[live], s2[live], term[live])
            s = s2
            if not warm:
                for _ in range(max(1, round(a.utd * int(live.sum())))):
                    infos.append(agent.update(replay))
        log = {"round": r, "warmup": warm, "success": float(env.success.mean()), "env_steps": env_steps,
               "decisions": decisions, "buffer": replay.n, "elapsed_s": round(time.time() - t_start)}
        if infos:
            log.update({k: float(np.mean([i[k] for i in infos])) for k in infos[0]})
        with open(run / "train.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        print(json.dumps(log), flush=True)
        last = r == a.rounds - 1
        if not warm and ((r + 1) % a.eval_every == 0 or last):
            rate = evaluate(env, agent_chooser(agent), a.eval_episodes, run / "eval", f"dsrl_r{r + 1}",
                            videos=a.videos)
            with open(run / "eval.jsonl", "a") as f:
                f.write(json.dumps({"round": r + 1, "env_steps": env_steps, "success": rate}) + "\n")
            agent.save(run / f"agent_r{r + 1}.pkl")
        if (r + 1) % a.save_every == 0 or last or r == a.warmup_rounds - 1:
            checkpoint(r + 1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for p in (e := sp.add_parser("eval"), t := sp.add_parser("train")):
        p.add_argument("--ckpt", required=True, help="pi0.5 ladder checkpoint dir (.../run/<step>)")
        p.add_argument("--num-envs", type=int, default=50)
        p.add_argument("--replan", type=int, default=5, help="chunk rows executed per decision")
        p.add_argument("--hold", type=int, default=5, help="control steps per row")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--videos", type=int, default=0, help="record this many worlds of the first eval batch")
    e.add_argument("--out", required=True)
    e.add_argument("--policy-name", required=True)
    e.add_argument("--agent", default=None, help="DSRL agent .pkl (omit: base policy, noise ~ N(0, I))")
    e.add_argument("--episodes", type=int, default=200)
    e.add_argument("--stochastic", action="store_true", help="sample the actor instead of its mean")
    t.add_argument("--run", required=True)
    t.add_argument("--rounds", type=int, default=300, help="batches of num-envs episodes")
    t.add_argument("--warmup-rounds", type=int, default=10)
    t.add_argument("--utd", type=float, default=1.0, help="gradient updates per collected transition")
    t.add_argument("--buffer", type=int, default=500_000)
    t.add_argument("--steer-dims", type=int, default=7)
    t.add_argument("--noise-scale", type=float, default=1.5)
    t.add_argument("--hidden", type=int, nargs="+", default=[512, 512, 512])
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--gamma", type=float, default=0.99)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--eval-every", type=int, default=25)
    t.add_argument("--eval-episodes", type=int, default=100)
    t.add_argument("--save-every", type=int, default=5)
    a = ap.parse_args()
    policy = load_policy(a.ckpt)
    if a.cmd == "eval":
        env = SteeredStacking(policy, a.num_envs, seed=a.seed, replan=a.replan, hold=a.hold)
        if a.agent:
            choose = agent_chooser(DSRL.load(a.agent, seed=a.seed), deterministic=not a.stochastic)
        else:
            choose = base_chooser(policy, np.random.default_rng(a.seed))
        evaluate(env, choose, a.episodes, a.out, a.policy_name, videos=a.videos)
    else:
        train(a, policy)


if __name__ == "__main__":
    main()

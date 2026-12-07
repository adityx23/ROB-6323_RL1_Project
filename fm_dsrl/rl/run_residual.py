"""One-world PPO pilot and matched evaluation on the published color plan."""

import argparse
import collections
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from baseline import MODEL_REV, check_observation, check_transforms, load_policy, proposal
from color_env import ColoredStackEnv
from eval_colored import plan
from gen_colored import load_rules
from residual import GAMMA, PALETTE, Controller, correct, features, update


def episode(env, policy, model, seed, pair, top, mode):
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    obs = env.reset([seed], [pair], [top])[0]
    check_observation(env, obs)
    reset_s = time.perf_counter() - started
    inference_s = step_s = 0.0
    rows = []
    while True:
        start = time.perf_counter()
        chunk = proposal(policy, obs, rng)
        inference_s += time.perf_counter() - start
        if mode != "base":
            x = features(obs, env.cube_poses()[0], pair, chunk)
            with torch.no_grad():
                dist, value = model(torch.from_numpy(x))
                sample = dist.sample() if mode == "train" else dist.mean
                if mode == "zero":
                    sample = torch.zeros_like(sample)
                adjusted = correct(chunk, sample.numpy(), env._cpu._joint_action_delta)
                if mode == "zero":
                    np.testing.assert_array_equal(adjusted, chunk)
                chunk = adjusted
        phi = float(env.phi[0])
        start = time.perf_counter()
        next_obs, reward, done, info = env.step(chunk[None])
        step_s += time.perf_counter() - start
        if mode == "train":
            next_phi = 0.0 if done[0] else float(info["phi"][0])
            shaped = float(reward[0]) + 0.25 * (GAMMA * next_phi - phi)
            rows.append((x, sample, dist.log_prob(sample).item(), value.item(), shaped))
        if done[0]:
            break
        obs = next_obs[0]
    result = dict(seed=int(seed), pair=pair, top=int(top), mode=mode, success=bool(info["success"][0]),
                  stacked=bool(info["stacked"][0]), ticks=int(info["length"][0]), reset_s=reset_s,
                  inference_s=inference_s, render_s=env.ad.render_seconds,
                  simulation_and_render_s=step_s, total_s=time.perf_counter() - started)
    print(json.dumps(result))
    return rows, result


def save(path, state):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(state, stream)
    os.replace(tmp, path)


def train(args, env, policy, model, path, state):
    rules, _ = load_rules()
    # Pilot: learn reversed orders only. Reserve never-together pairs for transfer.
    pairs = [(bottom, top) for top, bottom in rules["fixed"]]
    config = dict(seed=args.seed, batch=args.episodes, pairs=pairs, palette=PALETTE, checkpoint=MODEL_REV)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    completed = 0
    seen = set()
    if state is not None:
        if state["config"] != config:
            raise ValueError("Resume requires the same seed, batch size, palette, pairs and checkpoint")
        completed = state["updates"]
        print(f"Resuming {path} after update {completed}, target {args.updates}")
        seen.update(state["seen"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
    for index in range(completed, args.updates):
        episodes, outcomes = [], []
        for offset in range(args.episodes):
            number = index * args.episodes + offset
            seed = 1_000_000 + number
            pair = pairs[number % len(pairs)]
            top = int(np.random.default_rng([args.seed, number]).integers(2))
            rows, outcome = episode(env, policy, model, seed, pair, top, "train")
            episodes.append(rows)
            outcomes.append(outcome)
            seen.add(pair)
        start = time.perf_counter()
        count = update(model, optimizer, episodes)
        metrics = dict(update=index + 1, transitions=count, update_s=time.perf_counter() - start,
                       successes=sum(x["success"] for x in outcomes), episodes=len(episodes))
        save(path, dict(config=config, updates=index + 1, seen=sorted(seen), model=model.state_dict(),
                        optimizer=optimizer.state_dict(), rng=torch.get_rng_state(), metrics=metrics))
        print(json.dumps(metrics))


def evaluate(args, env, policy, model, directory, state):
    if not args.zero and state is None:
        raise ValueError("A trained checkpoint is required for evaluation. Use --zero for the equivalence test.")
    entries = [e for e in plan() if e["group"] == args.group]
    # Interleave pairs before adding repeat seeds for a balanced small pilot.
    entries.sort(key=lambda e: e["rep"])
    if args.limit:
        entries = entries[:args.limit]
    seen = set() if args.zero else set(state["seen"])
    mode = "zero" if args.zero else "residual"
    tag = "zero" if args.zero else f"update-{state['updates']}"
    output = directory / tag
    output.mkdir(exist_ok=True)
    totals = collections.defaultdict(list)
    for e in entries:
        path = output / f"episode-{e['episode']}.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            pair = (e["top_color"], e["bottom_color"])
            runs = [episode(env, policy, model, e["seed"], pair, e["top"], m)[1] for m in ("base", mode)]
            if args.zero and any(runs[0][k] != runs[1][k] for k in ("success", "stacked", "ticks")):
                raise RuntimeError("Zero residual changed the episode outcome")
            record = dict(group=e["group"], vla_seen=e["group"] == "id", rl_seen=pair in seen, runs=runs)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2))
            os.replace(tmp, path)
        totals[record["vla_seen"], record["rl_seen"]].append([r["success"] for r in record["runs"]])
    for (vla_seen, rl_seen), values in totals.items():
        base, corrected = np.mean(values, axis=0)
        print(json.dumps(dict(group=args.group, vla_seen=vla_seen, rl_seen=rl_seen, episodes=len(values),
                              base=float(base), **{mode: float(corrected)})))


def main():
    import fcntl  # Linux job lock on Burst

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "eval"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1, help="Target total updates, including previously saved updates")
    parser.add_argument("--episodes", type=int, default=4, help="Complete episodes per update")
    parser.add_argument("--zero", action="store_true", help="Compare baseline against zero corrections")
    parser.add_argument("--group", choices=["id", "swap", "never", "ood"], default="swap")
    parser.add_argument("--limit", type=int, default=1, help="Matched pairs to evaluate, 0 for the full group")
    args = parser.parse_args()
    if min(args.updates, args.episodes) < 1 or min(args.seed, args.limit) < 0 or (args.zero and args.mode == "train"):
        parser.error("Check update count, episode count, seed, evaluation limit and mode")
    directory = Path(os.environ["RLFT_ROOT"]) / "runs" / f"residual-{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    print("Run directory", directory)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        model = Controller()
        path = directory / "latest.pt"
        state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
        if state is not None:
            if state["config"]["palette"] != PALETTE or state["config"]["checkpoint"] != MODEL_REV:
                raise ValueError("Incompatible palette or VLA checkpoint")
            model.load_state_dict(state["model"])
        policy = load_policy()
        env = ColoredStackEnv(1, backend="public")
        first = env.reset([999999], [("red", "blue")], [0])[0]
        check_transforms(policy, first)
        if args.mode == "train":
            train(args, env, policy, model, path, state)
        else:
            evaluate(args, env, policy, model, directory, state)
        env._env.close()


if __name__ == "__main__":
    main()

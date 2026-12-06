"""Evaluate ACT on 100 fresh episodes sampled from all trained color/order pairs."""
import random
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

# `act_serve.py` lives alongside the ACT training code in overnight/ rather
# than in this evaluation package. Add that directory before importing it.
OVERNIGHT_DIR = Path(__file__).resolve().parents[1] / "overnight"
if str(OVERNIGHT_DIR) not in sys.path:
    sys.path.insert(0, str(OVERNIGHT_DIR))

import eval_colored as ev


def make_episodes(count=100):
    pairs = defaultdict(list)
    for episode in ev.plan():
        if episode["group"] == "id":
            pairs[(episode["top_color"], episode["bottom_color"])].append(episode)
    pair_names = sorted(pairs)
    rng = random.Random(15000)
    selected = []
    for pair in pair_names:
        selected.extend(rng.sample(pairs[pair], count // len(pair_names)))
    remaining = count - len(selected)
    extra_pairs = rng.sample(pair_names, remaining)
    selected.extend(rng.choice(pairs[pair]) for pair in extra_pairs)
    rng.shuffle(selected)
    for i, episode in enumerate(selected):
        episode = episode.copy()
        episode["episode"] = i
        episode["seed"] = 300000 + i
        selected[i] = episode
    return selected


def main(out):
    from act_serve import ActServer

    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    run_dir = Path(__file__).parents[1] / "runs" / "upstream" / "runs" / "act_diverse_15k"
    policy = ActServer(str(run_dir))
    episodes = make_episodes(100)
    args = Namespace(policy="act_diverse_15k", out=output, coverage=1.3, max_steps=2500,
                     shard=0, nshards=1, limit=0, replan_rows=5, videos_all=True, log_states=False)
    for start in range(0, len(episodes), 2):
        batch = episodes[start:start + 2]
        print(f"Evaluating episodes {batch[0]['episode']}–{batch[-1]['episode']}", flush=True)
        ev.run(args, episodes=batch, infer=policy.infer, upstream=True)
    ev.summary(output, args.policy)


if __name__ == "__main__":
    main(sys.argv[1])

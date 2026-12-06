"""Evaluate the 60k ACT checkpoint on 100 randomized trained-order episodes."""
import random
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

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
    if len(pair_names) != 12 or count < len(pair_names):
        raise ValueError(f"Expected 12 trained ordered pairs and at least 12 episodes, got {len(pair_names)} and {count}")

    # Allocate the remainder across pairs deterministically: 8 episodes per pair,
    # with 4 pairs receiving one additional episode for a total of 100.
    rng = random.Random(60000)
    quotas = {pair: count // len(pair_names) for pair in pair_names}
    for pair in rng.sample(pair_names, count % len(pair_names)):
        quotas[pair] += 1

    selected = []
    for pair in pair_names:
        selected.extend(rng.sample(pairs[pair], quotas[pair]))
    rng.shuffle(selected)
    for i, source in enumerate(selected):
        episode = source.copy()
        episode.update(episode=i, seed=600000 + i)
        selected[i] = episode

    counts = defaultdict(int)
    for episode in selected:
        counts[(episode["top_color"], episode["bottom_color"])] += 1
    if len(selected) != count or max(counts.values()) - min(counts.values()) > 1:
        raise AssertionError("Episode allocation is not even")
    return selected


def main(out):
    from act_serve import ActServer

    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    run_dir = Path(__file__).parents[1] / "runs" / "upstream" / "runs" / "act_diverse_60k"
    policy = ActServer(str(run_dir))
    episodes = make_episodes(100)
    args = Namespace(policy="act_diverse_60k", out=output, coverage=1.3, max_steps=2500,
                     shard=0, nshards=1, limit=0, replan_rows=5, videos_all=True, log_states=False)
    for start in range(0, len(episodes), 2):
        batch = episodes[start:start + 2]
        print(f"Evaluating episodes {batch[0]['episode']}–{batch[-1]['episode']}", flush=True)
        ev.run(args, episodes=batch, infer=policy.infer, upstream=True)
    ev.summary(output, args.policy)


if __name__ == "__main__":
    main(sys.argv[1])

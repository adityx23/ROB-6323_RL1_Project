"""Evaluate ACT-60k for 20 trained-order episodes with extended horizon and event logs."""
import random
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

from evaluate_act_60k_trained import make_episodes as _make_episodes
import eval_colored as ev


def make_episodes(count=20):
    episodes = _make_episodes(count)
    for i, episode in enumerate(episodes):
        episode["episode"] = i
        episode["seed"] = 800000 + i
    return episodes


def main(out):
    from act_serve import ActServer

    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    run_dir = Path(__file__).parents[1] / "runs" / "upstream" / "runs" / "act_diverse_60k"
    policy = ActServer(str(run_dir))
    episodes = make_episodes(20)
    args = Namespace(policy="act_diverse_60k_10k", out=output, coverage=1.3, max_steps=10000,
                     shard=0, nshards=1, limit=0, replan_rows=5, videos_all=True, log_states=False)
    events_path = output / "events.jsonl"
    with events_path.open("w", buffering=1) as event_log:
        for start in range(0, len(episodes), 2):
            batch = episodes[start:start + 2]
            print(f"Evaluating episodes {batch[0]['episode']}–{batch[-1]['episode']}", flush=True)
            ev.run(args, episodes=batch, infer=policy.infer, upstream=True, event_log=event_log)
    ev.summary(output, args.policy)


if __name__ == "__main__":
    main(sys.argv[1])

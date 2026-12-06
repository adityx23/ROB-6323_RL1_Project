"""Evaluate the 120k ACT checkpoint on 100 randomized trained-order episodes."""
import sys
from argparse import Namespace
from pathlib import Path

from evaluate_act_60k_trained import make_episodes
import eval_colored as ev


def main(out):
    from act_serve import ActServer

    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    run_dir = Path(__file__).parents[1] / "runs" / "upstream" / "runs" / "act_diverse_120k"
    policy = ActServer(str(run_dir))
    episodes = make_episodes(100)
    args = Namespace(policy="act_diverse_120k", out=output, coverage=1.3, max_steps=2500,
                     shard=0, nshards=1, limit=0, replan_rows=5, videos_all=True, log_states=False)
    for start in range(0, len(episodes), 2):
        batch = episodes[start:start + 2]
        print(f"Evaluating episodes {batch[0]['episode']}–{batch[-1]['episode']}", flush=True)
        ev.run(args, episodes=batch, infer=policy.infer, upstream=True)
    ev.summary(output, args.policy)


if __name__ == "__main__":
    main(sys.argv[1])

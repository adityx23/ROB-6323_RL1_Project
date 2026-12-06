"""Evaluate the trained RoboVerse FM-DiT checkpoint on 100 trained-order episodes."""
import sys
from argparse import Namespace
from pathlib import Path

import eval_colored as ev
from evaluate_act_60k_trained import make_episodes
from roboverse_fm import RoboVerseFMPolicy


def main(out: str) -> None:
    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(__file__).parents[1] / "runs" / "upstream" / "runs" / \
        "roboverse_fm_dit_ocbdiv1k" / "checkpoints" / "step_15000.pt"
    policy = RoboVerseFMPolicy(checkpoint, device="cuda")
    episodes = make_episodes(100)

    def infer(observation):
        actions = policy.infer(
            observation["observation/front"],
            observation["observation/wrist"],
            observation["observation/state"],
            observation["prompt"],
        )
        return {"actions": actions}

    args = Namespace(policy="fm_dit_15k", out=output, coverage=1.3, max_steps=2500,
                     shard=0, nshards=1, limit=0, replan_rows=5, videos_all=True, log_states=False)
    for start in range(0, len(episodes), 2):
        batch = episodes[start:start + 2]
        print(f"Evaluating episodes {batch[0]['episode']}–{batch[-1]['episode']}", flush=True)
        ev.run(args, episodes=batch, infer=infer, upstream=True)
    ev.summary(output, args.policy)


if __name__ == "__main__":
    main(sys.argv[1])

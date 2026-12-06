"""Extend the checkpoint 14999 evaluation with thirty fresh layouts per condition."""
import csv
import json
import math
import random
import re
import sys
from argparse import Namespace
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import eval_colored as ev


def schedule():
    rules, trained = ev.load_rules()
    fixed = [tuple(pair) for pair in rules["fixed"]]
    rng = random.Random(14999)
    novel = list(ev.OOD_COLORS)
    mixed = [("yellow", c) for c in novel] + [(c, b) for c in novel for b in ("blue", "green")]

    def sample(pairs):
        return rng.sample(pairs, min(10, len(pairs)))

    seen = fixed + sample([p for p in trained if p not in fixed])[:6]
    swapped = [fixed[i % len(fixed)][::-1] for i in range(10)]
    mixed = sample(mixed)
    cases = {
        "trained": seen, "trained_reversed": swapped,
        "new_pair_usual": [("yellow", "blue")] * 10,
        "new_pair_reversed": [("blue", "yellow")] * 10,
        "one_unseen_usual": mixed, "one_unseen_reversed": [p[::-1] for p in mixed],
        "both_unseen": sample(list(permutations(novel, 2))),
    }
    colors = {**rules["colors"], **ev.OOD_COLORS}
    episodes = []
    for group, pairs in cases.items():
        for i, (top, bottom) in enumerate(pairs):
            # Keep color-to-physical-cube assignment constant for reversed prompts.
            physical_top = int(top > bottom)
            episodes.append(dict(episode=len(episodes), group=group, seed=900000 + len(episodes),
                                 top_color=top, bottom_color=bottom, top=physical_top,
                                 rgb=[colors[c] for c in sorted((top, bottom))],
                                 prompt=rules["prompt"].format(top=top, bottom=bottom)))
    return episodes


def summarize(out):
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    for filename, fields in [("summary.csv", ["group"]), ("per_prompt.csv", ["group", "prompt"])]:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[k] for k in fields)].append(row["success"])
        with (out / filename).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields + ["successes", "episodes", "rate", "wilson95_low", "wilson95_high"])
            for key, values in groups.items():
                n, k = len(values), sum(values)
                p, z = k/n, 1.96
                denom = 1 + z*z/n
                center = (p + z*z/(2*n))/denom
                radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
                writer.writerow([*key, k, n, p, max(0, center-radius), min(1, center+radius)])



def summarize_perception(directory, episodes):
    by_color = defaultdict(list)
    observations_by_color = Counter()
    total_rows = 0
    for episode in episodes:
        path = directory / f"episode_{episode['episode']:04d}.csv"
        with path.open() as stream:
            for row in csv.DictReader(stream):
                total_rows += 1
                observations_by_color[row["color"]] += 1
                if row["detected"] != "1":
                    continue
                residual = [float(row[f"residual_{axis}_m"]) for axis in "xyz"]
                by_color[row["color"]].append(sum(value * value for value in residual))
    with (directory / "rmse_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["color", "observations", "detections", "detection_rate", "xyz_rmse_m", "xyz_rmse_mm"])
        for color, observations in sorted(observations_by_color.items()):
            squared_errors = by_color[color]
            detections = len(squared_errors)
            rmse = math.sqrt(sum(squared_errors) / detections) if detections else ""
            writer.writerow([color, observations, detections, detections / observations,
                             rmse, rmse * 1000 if detections else ""])
        total_detections = sum(map(len, by_color.values()))
        total_rmse = (math.sqrt(sum(sum(v) for v in by_color.values()) / total_detections)
                      if total_detections else "")
        total_observations = sum(observations_by_color.values())
        writer.writerow(["all", total_observations, total_detections,
                         total_detections / total_observations if total_observations else 0,
                         total_rmse, total_rmse * 1000 if total_detections else ""])
    print(f"Perception logged {total_rows} block observations across {len(episodes)} episodes", flush=True)

def main(out, additional=10, perception=False, perception_dir=None):
    from record_red_blue import load_policy

    out.mkdir(parents=True, exist_ok=True)
    previous = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    planned_ids = [int(value) for value in re.findall(
        r'"episode"\s*:\s*(\d+)', (out / "plan.json").read_text()
    )]
    next_episode_id = max(
        max(row["episode"] for row in previous), max(planned_ids, default=-1)
    ) + 1
    groups = sorted({row["group"] for row in previous})
    import random

    fresh = schedule()
    template = {group: [e for e in fresh if e["group"] == group] for group in groups}
    fresh = []
    for group, rows in template.items():
        for i in range(additional):
            source = rows[i % len(rows)]
            episode = dict(source)
            episode["episode"] = next_episode_id
            next_episode_id += 1
            episode["seed"] = 900000 + episode["episode"] * 31 + len(group)
            # Each repeated prompt receives a new simulator reset seed and random layout.
            fresh.append(episode)
    with (out / "plan.json").open("a") as f:
        f.write("\n" + json.dumps(fresh, indent=2) + "\n")
    perception_dir = Path(perception_dir) if perception_dir else out / "perception"
    if perception:
        perception_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading pi05_14999 checkpoint for {len(fresh)} episodes", flush=True)
    policy = load_policy()
    print("Checkpoint loaded; starting simulation rollouts", flush=True)
    args = Namespace(policy="pi05_14999", out=out, coverage=1.3, max_steps=2500,
                     shard=0, nshards=1, limit=0, replan_rows=5, videos_all=True, log_states=True)

    for start in range(0, len(fresh), 2):
        batch = fresh[start:start+2]
        writers = {}
        streams = []
        observe_row = None
        if perception:
            for episode in batch:
                path = perception_dir / f"episode_{episode['episode']:04d}.csv"
                stream = path.open("w", newline="", buffering=1)
                streams.append(stream)
                writer = csv.writer(stream)
                writer.writerow(["control_step", "time_s", "color", "detected",
                                 "actual_x_m", "actual_y_m", "actual_z_m",
                                 "perceived_x_m", "perceived_y_m", "perceived_z_m",
                                 "residual_x_m", "residual_y_m", "residual_z_m"])
                writers[episode["episode"]] = writer

            from perception import locate_block

            def observe_row(adapter, world, episode, step, front, side):
                env = adapter.env
                cpu = env.cpu_env
                base = cpu.data.body("ur5e/base")
                qpos = adapter._last_arrays["qpos"][world]
                writer = writers[episode["episode"]]
                blocks = ((episode["top_color"], episode["top"]),
                          (episode["bottom_color"], 1 - episode["top"]))
                for color, block_index in blocks:
                    address = env._object_qpos_addrs[block_index]
                    actual = base.xmat.reshape(3, 3).T @ (qpos[address:address+3] - base.xpos)
                    perceived = locate_block(env, front, color, side_rgb=side)
                    if perceived is None:
                        values = [""] * 6
                    else:
                        residual = perceived - actual
                        values = [*perceived.tolist(), *residual.tolist()]
                    writer.writerow([step, step / 50, color, int(perceived is not None),
                                     *actual.tolist(), *values])

        try:
            ev.run(args, episodes=batch, infer=policy.infer, upstream=True, observe_row=observe_row)
        finally:
            for stream in streams:
                stream.close()
        summarize(out)

    if perception:
        summarize_perception(perception_dir, fresh)


if __name__ == "__main__":
    if sys.argv[1:] == ["--plan"]:
        print(Counter(e["group"] for e in schedule()))
    else:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("output", type=Path)
        parser.add_argument("--additional", type=int, default=10)
        parser.add_argument("--perception", action="store_true")
        parser.add_argument("--perception-dir", type=Path,
                            help="write perception logs and RMSE summary to a separate directory")
        args = parser.parse_args()
        main(args.output, args.additional, args.perception, args.perception_dir)

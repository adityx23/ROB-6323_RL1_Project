"""Break down where a checkpoint's episodes fail, from the per-row states eval_colored.py --log-states saves.

Each states/<policy>/e<episode>.npy row (one per policy row = 5 control steps) holds the prompted top cube xyz, the
bottom cube xyz and the 7 measured joint/gripper values. Per episode it finds:
  lift(c)   cube c raised more than LIFT above its start height
  over      the top cube lifted AND within NEAR (xy) of the bottom cube, i.e. carried over it
  pushed    a cube moved more than PUSH in xy without being lifted
and assigns each failed (not stacked) episode to the first stage it never reached:
  no_lift        no cube was ever lifted (approach / grasp failure)
  wrong_cube     only the bottom cube was lifted (picked the cube the prompt names as the base)
  no_transport   the top cube was lifted but never carried over the bottom cube (dropped / wandered)
  no_place       the top cube got over the bottom cube but no stack resulted (release / balance failure)
Episodes stacked after the normal 2500-step limit count as "late" (they fail the standard eval).

    python analyze_failures.py RUN_DIR [--policy NAME] [--limit-steps 2500]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

import numpy as np

LIFT, NEAR, PUSH = 0.03, 0.03, 0.03  # m
HOLD = 5


def episode_stats(s: np.ndarray) -> dict:
    top, bot = s[:, 0:3], s[:, 3:6]
    lift_t = top[:, 2] > top[0, 2] + LIFT
    lift_b = bot[:, 2] > bot[0, 2] + LIFT
    dxy = np.linalg.norm(top[:, :2] - bot[:, :2], axis=1)
    over = lift_t & (dxy < NEAR)
    first = lambda m: int(np.argmax(m)) * HOLD if m.any() else None  # noqa: E731
    lifts_t = int(np.sum(np.diff(lift_t.astype(int)) == 1) + lift_t[0])
    moved = lambda c, lifted: bool((np.linalg.norm(c[:, :2] - c[0, :2], axis=1)[~lifted] > PUSH).any())  # noqa: E731
    return dict(rows=len(s), lift_top=bool(lift_t.any()), lift_bottom=bool(lift_b.any()), over=bool(over.any()),
                t_lift_top=first(lift_t), t_lift_bottom=first(lift_b), t_over=first(over), top_lifts=lifts_t,
                bottom_first=bool(lift_b.any() and (not lift_t.any() or np.argmax(lift_b) < np.argmax(lift_t))),
                pushed=moved(top, lift_t) or moved(bot, lift_b), init_dist=float(dxy[0]),
                frac_time_holding_top=float(lift_t.mean()))


def stage(st: dict) -> str:
    if not st["lift_top"] and not st["lift_bottom"]:
        return "no_lift"
    if not st["lift_top"]:
        return "wrong_cube"
    if not st["over"]:
        return "no_transport"
    return "no_place"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--policy", default="pi05div_s14999")
    ap.add_argument("--limit-steps", type=int, default=2500)
    a = ap.parse_args()
    d = pathlib.Path(a.run_dir)
    rows = [json.loads(l) for l in open(d / "results.jsonl")]
    rows = [r for r in rows if r["policy"] == a.policy]
    seen, eps = set(), []
    for r in rows:
        if r["episode"] not in seen:
            seen.add(r["episode"])
            eps.append(r)
    out, cnt, by_group = [], collections.Counter(), collections.defaultdict(collections.Counter)
    for r in eps:
        f = d / "states" / a.policy / f"e{r['episode']}.npy"
        if not f.exists():
            continue
        st = episode_stats(np.load(f))
        ok = r["success"] and r["steps"] <= a.limit_steps
        if ok:
            cat = "success"
        elif r["success"]:
            cat = "late_success"
        elif r["stacked"]:
            cat = "wrong_order"
        else:
            cat = stage(st)
        cnt[cat] += 1
        by_group[r["group"]][cat] += 1
        out.append(dict(r, **st, category=cat))
    n = sum(cnt.values())
    order = ["success", "late_success", "wrong_order", "no_lift", "wrong_cube", "no_transport", "no_place"]
    lines = [f"# Failure breakdown: {a.policy}, {n} episodes (success = stacked right within {a.limit_steps} steps)\n",
             "| outcome | all | " + " | ".join(sorted(by_group)) + " |", "|---" * (len(by_group) + 2) + "|"]
    for c in order:
        cells = [f"{by_group[g][c] / max(1, sum(by_group[g].values())):.1%}" for g in sorted(by_group)]
        lines.append(f"| {c} | {cnt[c]} ({cnt[c] / max(1, n):.1%}) | " + " | ".join(cells) + " |")
    fails = [o for o in out if o["category"] not in ("success", "late_success")]
    succ = [o for o in out if o["category"] == "success"]
    lines.append("")
    for name, grp in (("successes", succ), ("failures", fails)):
        if not grp:
            continue
        lines.append(f"{name}: picked the bottom cube first {np.mean([o['bottom_first'] for o in grp]):.1%}, "
                     f"pushed a cube {np.mean([o['pushed'] for o in grp]):.1%}, "
                     f"top-cube lifts (regrasps) mean {np.mean([o['top_lifts'] for o in grp]):.2f}, "
                     f"initial cube distance mean {np.mean([o['init_dist'] for o in grp]) * 100:.1f} cm")
    tl = [o["t_lift_top"] for o in succ if o["t_lift_top"] is not None]
    if tl:
        lines.append(f"successes: first lift of the top cube at median {np.median(tl):.0f} steps, "
                     f"stack at median {np.median([o['steps'] for o in succ]):.0f} steps")
    text = "\n".join(lines)
    print(text)
    (d / f"FAILURES-{a.policy}.md").write_text(text + "\n")
    with open(d / f"failures-{a.policy}.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")


if __name__ == "__main__":
    main()

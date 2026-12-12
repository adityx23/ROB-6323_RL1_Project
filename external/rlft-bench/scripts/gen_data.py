"""OCBench data CLI (public stand-in for rlft-bench's scripts/gen_data.py).

Regenerate scripted demos on the GPU (MJWarp streaming collector):
    python scripts/gen_data.py regen --task block-double-task2 --visual --episodes 110 --interval 5 \
        --max-parallel 55 --seed 1 --name train-p000 --root data/ocbench
    -> <root>/regen/visual-block-double-task2-v0/i5/train-p000.npz (+ -metadata.pkl)
    optional knobs: --coverage 1.3 --speed 0.5 2.0 --dart 0.05 --val 10

Download released OCBench shards (Hugging Face dataset seohongpark/ocbench):
    python scripts/gen_data.py download --task block-single-task1 [--visual] --shards 1 --root data/ocbench
    -> <root>/{visual,full}/<env>/...
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")


def regen(a):
    from rlft_bench.data.regenerate import GenKnobs, generate
    from rlft_bench.envs.ocbench_adapter import env_name

    name = env_name(a.task, a.visual)
    out = pathlib.Path(a.root) / "regen" / name / f"i{a.interval}" / f"{a.name}.npz"
    if out.exists() and not a.overwrite:
        print(f"exists, skipping: {out}", flush=True)
        return
    knobs = GenKnobs(observation_interval=a.interval, coverage=a.coverage,
                     speed=tuple(a.speed) if a.speed else None, dart=a.dart)
    generate(a.task, a.visual, a.episodes, str(out), knobs, seed=a.seed, max_parallel=a.max_parallel,
             num_val=a.val)


def download(a):
    import shutil

    import ocbench
    from rlft_bench.envs.ocbench_adapter import env_name

    name = env_name(a.task, a.visual)
    sub = "visual" if a.visual else "full"
    root = pathlib.Path(a.root) / sub
    train, val = ocbench.download_datasets(name, dataset_root=str(root / ".hf"), num_shards=a.shards)
    dst = root / name
    dst.mkdir(parents=True, exist_ok=True)
    for p in [*train, *val]:
        p = pathlib.Path(p)
        target = dst / p.name
        if not target.exists():
            try:
                os.link(p, target)
            except OSError:
                shutil.copy2(p, target)
        print(target, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("regen")
    r.add_argument("--task", required=True)
    r.add_argument("--visual", action="store_true")
    r.add_argument("--episodes", type=int, required=True)
    r.add_argument("--interval", type=int, default=1)
    r.add_argument("--max-parallel", type=int, default=None)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--name", required=True)
    r.add_argument("--root", default=os.environ.get("RLFT_DATA", "data/ocbench"))
    r.add_argument("--val", type=int, default=0)
    r.add_argument("--coverage", type=float, default=1.0)
    r.add_argument("--speed", type=float, nargs=2, default=None)
    r.add_argument("--dart", type=float, default=0.0)
    r.add_argument("--overwrite", action="store_true")
    d = sp.add_parser("download")
    d.add_argument("--task", required=True)
    d.add_argument("--visual", action="store_true")
    d.add_argument("--shards", type=int, default=1)
    d.add_argument("--root", default=os.environ.get("RLFT_DATA", "data/ocbench"))
    a = ap.parse_args()
    {"regen": regen, "download": download}[a.cmd](a)


if __name__ == "__main__":
    main()

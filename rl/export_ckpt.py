"""Export RL-trained action-expert weights (pg.py / awbc.py pickle) as a regular openpi checkpoint.

The base checkpoint's params are restored with openpi, every trainable leaf from the RL pickle replaces its
counterpart (paths and shapes must match exactly; cast to the base dtype), and the result is saved with orbax as
OUT/params plus a copy of the base's assets/ (norm stats), so `diverse/pi05_diverse.py serve OUT` and
`diverse/eval_colored.py` use it like any trained checkpoint. Read back and compared after saving.

    python export_ckpt.py --params RUN/ckpt/best.pkl --out RUN/export_best [--ckpt <base ckpt>]
"""

from __future__ import annotations

import argparse
import os
import pathlib
import pickle
import shutil

import jax
import numpy as np


def flat(d, pre=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, pre + (k,))
        else:
            yield pre + (k,), v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.environ.get("RLFT_ROOT", "") +
                    "/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999")
    a = ap.parse_args()

    import orbax.checkpoint as ocp
    import openpi.models.model as _model

    base = pathlib.Path(a.ckpt)
    out = pathlib.Path(a.out)
    params = _model.restore_params(base / "params", restore_type=np.ndarray)
    rl_state = pickle.load(open(a.params, "rb"))["params"]
    rl = rl_state.to_pure_dict() if hasattr(rl_state, "to_pure_dict") else rl_state
    rl_flat = dict(flat(rl))
    n = 0
    for path, v in rl_flat.items():
        node = params
        for k in path[:-1]:
            node = node[k]
        ref = node[path[-1]]
        assert ref.shape == np.shape(v), (path, ref.shape, np.shape(v))
        node[path[-1]] = np.asarray(v).astype(ref.dtype)
        n += 1
    print(f"replaced {n} leaves ({sum(np.size(v) for v in rl_flat.values()) / 1e6:.0f}M params)", flush=True)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ck:
        ck.save((out / "params").resolve(), {"params": params})
    shutil.copytree(base / "assets", out / "assets")
    back = _model.restore_params(out / "params", restore_type=np.ndarray)
    err = 0.0
    for path, v in rl_flat.items():
        node = back
        for k in path:
            node = node[k]
        err = max(err, float(np.abs(node.astype(np.float32) - np.asarray(v).astype(node.dtype).astype(np.float32)).max()))
    print(f"saved {out}; read-back max |diff| over replaced leaves = {err:.2e}", flush=True)
    assert err == 0.0


if __name__ == "__main__":
    main()

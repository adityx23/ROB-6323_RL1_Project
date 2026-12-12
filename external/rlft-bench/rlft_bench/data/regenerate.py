"""Regenerate OCBench scripted-policy demos with the MJWarp streaming collector (GPU), optionally with knobs.

    result = generate("block-double-task2", visual=True, episodes=110, output="…/train-p000.npz",
                      knobs=GenKnobs(observation_interval=5), seed=1, max_parallel=55, num_val=0)

Writes <output>, <output stem>-metadata.pkl (per-episode success/length/segments from OCBench) and, with
num_val > 0, <stem>-val.npz + <stem>-val-metadata.pkl. Seeds follow OCBench's collection scheme
(root_seed = seed, collection_idx = 0), so (task, seed, episodes) reproduces a part exactly.

Knobs (all default to plain OCBench):
    observation_interval  store images every k control steps (+ each episode's first and last frame)
    coverage              scale the arm / object / target start-state sampling boxes about their centers
                          (clipped to the workspace); 1.0 = OCBench default
    speed                 (lo, hi): per-episode scripted-policy speed multiplier, uniform in [lo, hi]
    dart                  std of Gaussian noise added to the normalized joint action (DART-style), 0 = off
"""

from __future__ import annotations

import dataclasses
import json
import os
import pickle
import time

import numpy as np


def _scale_box(box: np.ndarray, scale: float) -> np.ndarray:
    """Scale a (2, d) [low; high] box about its center by `scale`."""
    box = np.asarray(box, dtype=np.float64)
    center = (box[0] + box[1]) / 2
    half = (box[1] - box[0]) / 2 * float(scale)
    return np.stack([center - half, center + half])


@dataclasses.dataclass
class GenKnobs:
    observation_interval: int = 1
    coverage: float = 1.0
    speed: tuple[float, float] | None = None
    dart: float = 0.0


def _install_hooks(sd, knobs: GenKnobs, seed: int):
    rng = np.random.default_rng(int(seed) + 7919)
    hooks = {}
    if knobs.coverage != 1.0:
        def post_make_env(env):
            cpu = env.cpu_env
            for name in ("_arm_sampling_bounds", "_object_sampling_bounds", "_target_sampling_bounds"):
                if hasattr(cpu, name):
                    box = getattr(cpu, name)
                    ws = cpu._workspace_bounds[:, : box.shape[1]]
                    setattr(cpu, name, np.clip(_scale_box(box, knobs.coverage), ws[0], ws[1]))
        hooks["post_make_env"] = post_make_env
    if knobs.speed is not None:
        lo, hi = knobs.speed

        def post_controller_reset(env, ctl):
            scale = getattr(ctl, "segment_dt_scale", 1.0)
            vals = rng.uniform(lo, hi, ctl.nworld).astype(np.float32) * scale
            ctl.wp.copy(ctl.speed_dt, ctl.wp.array(vals, dtype=ctl.wp.float32, device=ctl.device))
            ctl.wp.synchronize()
        hooks["post_controller_reset"] = post_controller_reset
    if knobs.dart > 0:
        def action_noise(action, step):
            return np.clip(action + rng.normal(0, knobs.dart, action.shape), -1, 1)
        hooks["action_noise"] = action_noise
    sd.HOOKS.update(hooks)
    return list(hooks)


def generate(task: str, visual: bool, episodes: int, output: str, knobs: GenKnobs | None = None, seed: int = 0,
             max_parallel: int | None = None, num_val: int = 0) -> dict:
    from rlft_bench.envs.ocbench_adapter import env_name
    from rlft_bench.third_party import ocbench_streaming_data as sd

    knobs = knobs or GenKnobs()
    name = env_name(task, visual)
    if knobs.observation_interval > 1 and not visual:
        raise ValueError("observation_interval > 1 needs visual=True (sparse image storage)")
    output = str(output)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    t0 = time.time()
    installed = _install_hooks(sd, knobs, seed)
    try:
        train, val, metrics, train_meta, val_meta = sd.generate_mjwarp_datasets(
            name, collection_episodes=episodes, collection_val_episodes=num_val, root_seed=seed, collection_idx=0,
            max_parallel_episodes=max_parallel, return_metadata=True, observation_interval=knobs.observation_interval)
    finally:
        sd.HOOKS.update({k: None for k in installed})
    knob_dict = dict(dataclasses.asdict(knobs), seed=seed, task=task, visual=visual)
    stem = output[: -len(".npz")] if output.endswith(".npz") else output
    np.savez_compressed(stem + ".npz", **train)
    with open(stem + "-metadata.pkl", "wb") as f:
        pickle.dump(dict(train_meta, rlft_knobs=knob_dict, metrics=metrics), f)
    if val is not None:
        np.savez_compressed(stem + "-val.npz", **val)
        with open(stem + "-val-metadata.pkl", "wb") as f:
            pickle.dump(dict(val_meta, rlft_knobs=knob_dict, metrics=metrics), f)
    succ = [bool(e["success"]) for e in train_meta["episodes"]]
    result = {"path": stem + ".npz", "env": name, "episodes": len(succ), "successes": int(sum(succ)),
              "success_rate": float(np.mean(succ)), "val_episodes": int(num_val), "seconds": round(time.time() - t0),
              "knobs": knob_dict, "MB": round(os.path.getsize(stem + ".npz") / 1e6, 1)}
    print(json.dumps(result), flush=True)
    return result

"""Stage the diverse checkpoint and run a reproducible frozen-policy rollout."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from color_env import ColoredStackEnv
from eval_colored import plan
from gen_colored import load_rules

MODEL_REV = "bedadc01bb2997ce7fb124039a5854e7f96416f3"
DATA_REV = "aecfa023fb68cb0643229ebbb7bb559f76508e8f"


def checkpoint():
    return Path(os.environ["RLFT_ROOT"]) / "cache" / MODEL_REV / "14999"


def stage():
    from huggingface_hub import snapshot_download
    from openpi.shared import download

    meta_dir = Path(os.environ["RLFT_ROOT"]) / "cache" / DATA_REV
    snapshot_download("adityx23/ocb-stack-diverse-1k", repo_type="dataset", revision=DATA_REV,
                      allow_patterns=["color_rules.json", "ocb_meta.json"], local_dir=meta_dir)
    meta = json.loads((meta_dir / "ocb_meta.json").read_text())
    rules, pairs = load_rules()
    expected = {f"{top} on {bottom}" for top, bottom in pairs}
    counts = meta["pair_counts"]
    if set(counts) != expected or sum(counts.values()) != 1000 or meta["fps"] != 10:
        raise ValueError("Training split or action rate differs from the pinned dataset")
    if json.loads((meta_dir / "color_rules.json").read_text())["colors"] != rules["colors"]:
        raise ValueError("Color palette differs from training")
    print("Training counts", counts)
    snapshot_download("adityx23/pi05-ocb-stack-diverse", revision=MODEL_REV,
                      allow_patterns=["14999/*"], local_dir=checkpoint().parent, max_workers=4)
    download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
    print("Staged", checkpoint())


def load_policy():
    import jax
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diverse"))
    import pi05_diverse

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected GPU JAX, found {jax.devices()}")
    cfg = pi05_diverse.get(inference_only=True)
    if cfg.model.action_horizon != 30 or cfg.model.discrete_state_input:
        raise ValueError("Unexpected diverse model configuration")
    return pi05_diverse.ladder._policy(cfg, str(checkpoint()))


def check_transforms(policy, obs):
    """Independently reconstruct output joints from the stored quantile endpoints."""
    path = checkpoint() / "assets/local/ocb_diverse_1k/norm_stats.json"
    stats = json.loads(path.read_text())["norm_stats"]
    state = obs["observation/state"]
    prepared = policy._input_transform(dict(obs))
    lo, hi = (np.asarray(stats["state"][q]) for q in ("q01", "q99"))
    np.testing.assert_allclose(prepared["state"][:19], 2 * (state - lo) / (hi - lo + 1e-6) - 1, atol=1e-5)
    probe = np.zeros((30, 32), np.float32)
    probe[:, :7] = np.linspace(-1, 1, 30)[:, None]
    lo, hi = (np.asarray(stats["actions"][q]) for q in ("q01", "q99"))
    expected = (probe[:, :7] + 1) * (hi - lo + 1e-6) / 2 + lo
    expected[:, :6] += state[:6]
    actual = policy._output_transform({"state": prepared["state"], "actions": probe})["actions"]
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    print("PASS: quantile transforms, six arm targets relative to initial joints, absolute gripper")


def proposal(policy, obs, rng):
    noise = rng.standard_normal((30, 32), dtype=np.float32)
    actions = np.asarray(policy.infer(obs, noise=noise)["actions"], np.float32)
    if actions.shape != (30, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid policy action chunk")
    return actions


def check_observation(env, obs):
    for key in ("observation/front", "observation/wrist"):
        image = obs[key]
        if image.shape != (128, 128, 3) or image.dtype != np.uint8 or not np.ptp(image):
            raise ValueError(f"Invalid camera image: {key}")
    state = obs["observation/state"]
    if state.shape != (19,) or not np.isfinite(state).all():
        raise ValueError("Invalid proprioception")
    np.testing.assert_allclose(state[:6], env.ad.measured_q()[0, :6], atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(env.cube_poses()[..., 3:], axis=-1), 1, atol=1e-4)
    np.testing.assert_allclose(env._cpu.control_timestep(), 0.02)


def run(episode, decisions, sim_only):
    env = ColoredStackEnv(1, backend="public")
    policy = None if sim_only else load_policy()
    rng = np.random.default_rng(episode["seed"])
    pair = (episode["top_color"], episode["bottom_color"])
    start = time.perf_counter()
    obs = env.reset([episode["seed"]], [pair], [episode["top"]])[0]
    print(f"Reset and first render {time.perf_counter() - start:.3f}s", obs["prompt"], episode["seed"])
    print(f"First render {env.ad.render_seconds:.3f}s")
    check_observation(env, obs)
    if policy is not None:
        check_transforms(policy, obs)
    inference, rollout = [], []
    while True:
        start = time.perf_counter()
        if sim_only:
            chunk = np.repeat(env.ad.measured_q()[0:1], 30, axis=0)
        else:
            chunk = proposal(policy, obs, rng)
        inference.append(time.perf_counter() - start)
        before = env.ad._last_arrays["time"].item()
        ticks = env.t
        render_start = env.ad.render_seconds
        start = time.perf_counter()
        next_obs, reward, done, info = env.step(chunk[None])
        rollout.append(time.perf_counter() - start)
        elapsed = env.ad._last_arrays["time"].item() - before
        np.testing.assert_allclose(elapsed, (env.t - ticks) * 0.02, atol=3e-4)
        if not done[0] and env.t - ticks != 25:
            raise RuntimeError("Expected five rows held for five control ticks each")
        print(f"decision={len(inference)} ticks={env.t} inference={inference[-1]:.3f}s "
              f"render={env.ad.render_seconds - render_start:.3f}s "
              f"simulation_and_render={rollout[-1]:.3f}s reward={reward[0]:.0f}")
        if done[0] or (decisions and len(inference) >= decisions):
            break
        obs = next_obs[0]
        check_observation(env, obs)
    env._env.close()
    print(json.dumps(dict(mode="hold" if sim_only else "frozen", episode=episode["episode"],
                          group=episode["group"], finished=bool(done[0]), steps=env.t,
                          success=bool(info["success"][0]) if done[0] else None,
                          stacked=bool(info["stacked"][0]), first_s=inference[0],
                          warm_mean_s=float(np.mean(inference[1:])) if len(inference) > 1 else None,
                          step_mean_s=float(np.mean(rollout)))))
    print("PASS: closed-loop interface and simulation timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--sim-only", action="store_true")
    parser.add_argument("--episode", type=int, help="Index in the published plan. Default uses a separate pilot seed.")
    parser.add_argument("--decisions", type=int, default=3, help="Stop after this many chunks, or 0 for a full episode")
    args = parser.parse_args()
    if args.stage:
        stage()
    else:
        episodes = plan()
        if (args.episode is not None and not 0 <= args.episode < len(episodes)) or args.decisions < 0:
            parser.error("Invalid episode or decision count")
        pilot = dict(episode=None, seed=800000, top=0, top_color="blue", bottom_color="red", group="swap")
        run(pilot if args.episode is None else episodes[args.episode], args.decisions, args.sim_only)

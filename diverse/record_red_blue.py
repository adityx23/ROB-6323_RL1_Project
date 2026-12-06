"""Record one freshly seeded red-on-blue rollout with the diverse 14999 policy."""
import csv
import dataclasses
import json
import secrets
from argparse import ArgumentParser, Namespace
from pathlib import Path

from huggingface_hub import snapshot_download

from perception import locate_block
import eval_colored
import ovn_pi05
from openpi.policies import policy_config


def rollout_config():
    base = ovn_pi05.C.get_config("pi05_libero")
    model = ovn_pi05.pi0_config.Pi0Config(pi05=True, action_horizon=30, discrete_state_input=False)
    data = ovn_pi05.OcbDataConfig(repo_id="local/ocb_diverse_1k",
                                  base_config=ovn_pi05.C.DataConfig(prompt_from_task=True))
    return dataclasses.replace(base, name="pi05_ocbdiv1k", model=model, data=data, fsdp_devices=1)


def load_policy():
    snapshot = snapshot_download(
        "adityx23/pi05-ocb-stack-diverse",
        revision="bedadc01bb2997ce7fb124039a5854e7f96416f3",
        allow_patterns=["14999/**"],
    )
    cfg = rollout_config()
    return policy_config.create_trained_policy(cfg, Path(snapshot) / "14999")


def main(out, smoke=False):
    seed = secrets.randbits(32)
    episode = next(e for e in eval_colored.plan() if
                   (e["top_color"], e["bottom_color"]) == ("red", "blue"))
    episode["seed"] = seed
    print(f"Recording red on blue with reset seed {seed}", flush=True)
    policy = load_policy()
    args = Namespace(policy="pi05_14999", out=out, shard=0, nshards=1, limit=1,
                     coverage=1.3, max_steps=10 if smoke else 2500, replan_rows=5, videos_all=True, log_states=False)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "perception_residuals.csv").open("x", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(["control_step", "time_s", "color", "detected"] +
                        [f"{kind}_{axis}_m" for kind in ("actual", "perceived", "residual") for axis in "xyz"])

        def log_positions(adapter, world, ep, step, front):
            env = adapter.env
            base = env.cpu_env.data.body("ur5e/base")
            qpos = adapter._last_arrays["qpos"][world]
            for color, index in ((ep["top_color"], ep["top"]), (ep["bottom_color"], 1 - ep["top"])):
                addr = env._object_qpos_addrs[index]
                actual = base.xmat.reshape(3, 3).T @ (qpos[addr:addr + 3] - base.xpos)
                estimate = locate_block(env, front, color)
                values = [None] * 6 if estimate is None else [*estimate, *(estimate - actual)]
                writer.writerow([step, step / 50, color, int(estimate is not None), *actual, *values])

        eval_colored.run(args, episodes=[episode], infer=policy.infer, upstream=True, observe_row=log_positions)
    result = json.loads((out / "results.jsonl").read_text())
    video = out / result["video"]
    if result["seed"] != seed or not video.stat().st_size:
        raise RuntimeError("Rollout output verification failed")
    print(f"Video: {video} (success={result['success']})", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run ten control steps and record two camera frames")
    args = parser.parse_args()
    main(args.output, smoke=args.smoke)

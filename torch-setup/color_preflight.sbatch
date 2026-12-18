#!/usr/bin/env bash
# Submit with the project's submit.sh. Use "stage" on CPU, then "check" with --gres=gpu:1.
#SBATCH --job-name=color-preflight
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}" "${PROJ:?Use the project submit.sh}"
source "$PROJ/overnight/env.sh"
export MODEL_REV=bedadc01bb2997ce7fb124039a5854e7f96416f3
export DATA_REV=aecfa023fb68cb0643229ebbb7bb559f76508e8f
export MODEL_DIR="$RLFT_ROOT/cache/color-stack/$MODEL_REV"
echo "job=$SLURM_JOB_ID host=$(hostname) code=$(git -C "$PROJ" rev-parse HEAD) model=$MODEL_REV data=$DATA_REV"

case "${1:-}" in
  stage)
    export HF_HUB_OFFLINE=0 JAX_PLATFORMS=cpu
    "$PY" - <<'PY'
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from openpi.shared import download

root = Path(os.environ["MODEL_DIR"])
snapshot_download("adityx23/pi05-ocb-stack-diverse", revision=os.environ["MODEL_REV"],
                  allow_patterns=["14999/*"], local_dir=root, max_workers=4)
data = Path(os.environ["RLFT_ROOT"]) / "cache/color-stack" / os.environ["DATA_REV"]
snapshot_download("adityx23/ocb-stack-diverse-1k", repo_type="dataset", revision=os.environ["DATA_REV"],
                  allow_patterns=["color_rules.json", "ocb_meta.json"], local_dir=data)
with (data / "ocb_meta.json").open() as f:
    meta = json.load(f)
print("Training demos per order:", meta["pair_counts"], flush=True)
with (root / "14999/assets/local/ocb_diverse_1k/norm_stats.json").open() as f:
    stats = json.load(f)["norm_stats"]
for key, width in (("state", 19), ("actions", 7)):
    assert all(len(stats[key][q]) == width for q in ("q01", "q99")), key
print("Tokenizer:", download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}))
print("Staged checkpoint:", root / "14999", flush=True)
PY
    ;;
  check)
    unset JAX_PLATFORMS
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    "$PY" - <<'PY'
import os
import sys
import time
from pathlib import Path

import cv2
import jax
import numpy as np
from rlft_bench.envs.ocbench_adapter import OCBenchAdapter

sys.path.insert(0, str(Path(os.environ["PROJ"]) / "diverse"))
import pi05_diverse

assert jax.default_backend() == "gpu", jax.devices()
env = OCBenchAdapter("block-double-task2", num_envs=1, visual=True, seed=0)
env.reset(seeds=np.array([0], dtype=np.uint32))
t0 = time.perf_counter()
obs = env.observe(render=True)
images = np.asarray(obs["images"])[0]
state = np.asarray(obs["proprio"][0], dtype=np.float32)
assert state.shape == (19,) and np.isfinite(state).all(), state.shape
policy_input = {"observation/state": state, "prompt": "stack the red cube on top of the blue cube"}
for name, index in (("front", 0), ("wrist", 2)):
    rgb = cv2.resize(images[index], (128, 128), interpolation=cv2.INTER_AREA)
    assert rgb.shape == (128, 128, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0, name
    policy_input[f"observation/{name}"] = rgb
print(f"First two-view observation: {time.perf_counter() - t0:.3f} s", flush=True)
checkpoint = str(Path(os.environ["MODEL_DIR"]) / "14999")
policy = pi05_diverse.ladder._policy(pi05_diverse.get(), checkpoint)
for index in range(4):
    start = time.perf_counter()
    actions = np.asarray(policy.infer(policy_input)["actions"])
    assert actions.shape == (30, 7) and np.isfinite(actions).all(), actions.shape
    print(f"Inference {index + 1}: {time.perf_counter() - start:.3f} s", flush=True)
print("PASS: rendered front/wrist, 19-D proprio, finite 30 x 7 action chunk", flush=True)
PY
    ;;
  *)
    echo "Pass stage or check after the script path." >&2
    exit 2
    ;;
esac

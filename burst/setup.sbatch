#!/usr/bin/env bash
# One-time setup on NYU Burst for the colored-prompt RL methods (rl/color_rl.py). It mirrors torch-setup/setup.sbatch
# + prefetch_weights.sbatch without Torch's modules: uv 0.9.5 -> CPython 3.11 -> `uv sync --frozen`, then the
# PaliGemma tokenizer and the diverse pi0.5 checkpoint (HF adityx23/pi05-ocb-stack-diverse, step 14999; public as of
# 2026-12-08; if it is private again, export HF_TOKEN=<read token> first). The 12 GB pi05_base weights are not needed.
# Each step is skipped when its output exists, so rerunning is safe.
#   source config.sh && export ACCOUNT=<course account> && burst/submit.sh burst/setup.sbatch
#SBATCH --job-name=burst-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with burst/submit.sh (or source config.sh first)}"
set -euo pipefail
cd "$RLFT_ROOT"
echo "start=$(date -Is) host=$(hostname) RLFT_ROOT=$RLFT_ROOT"
bash "$PROJ/torch-setup/prepare_deps.sh"   # openpi/ocbench commits + openpi compat patch

export XDG_CACHE_HOME=$RLFT_ROOT/cache UV_CACHE_DIR=$RLFT_ROOT/cache/uv
export UV_PYTHON_INSTALL_DIR=$RLFT_ROOT/environments/python UV_PROJECT_ENVIRONMENT=$RLFT_ROOT/.venv
export PIP_CACHE_DIR=$RLFT_ROOT/cache/pip TMPDIR=$RLFT_ROOT/tmp GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= UV_CONCURRENT_DOWNLOADS=4
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$PIP_CACHE_DIR" "$TMPDIR" logs

# 1. uv 0.9.5 (pip if the node's python3 has it, otherwise astral's standalone installer), then the frozen venv
bootstrap=$RLFT_ROOT/environments/uv-0.9.5
if [ ! -x "$bootstrap/bin/uv" ]; then
  if python3 -m pip --version >/dev/null 2>&1; then
    python3 -m pip --isolated install --index-url https://pypi.org/simple --cache-dir "$PIP_CACHE_DIR" \
      --target "$bootstrap" 'uv==0.9.5'
  else
    mkdir -p "$bootstrap/bin"
    curl -LsSf https://astral.sh/uv/0.9.5/install.sh | env UV_UNMANAGED_INSTALL="$bootstrap/bin" sh
  fi
fi
export PATH=$bootstrap/bin:$PATH
uv --version
if [ ! -e .venv ]; then
  lock_before=$(sha256sum uv.lock)
  uv sync --frozen --python 3.11
  test "$(sha256sum uv.lock)" = "$lock_before"
fi
bash "$PROJ/torch-setup/check_env.sh" || true   # IDENTICAL if torch-setup/rlft_venv_freeze.public.txt exists

# 2. tokenizer + checkpoint
source "$PROJ/overnight/env.sh"
export HF_HUB_OFFLINE=0
$PY - <<'E'
import os
from openpi.shared import download
print(download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}))
from huggingface_hub import snapshot_download
d = os.environ["RLFT_ROOT"] + "/runs/diverse/hf"
if not os.path.isdir(d + "/14999/params"):
    snapshot_download("adityx23/pi05-ocb-stack-diverse", revision="bedadc01bb2997ce7fb124039a5854e7f96416f3",
                      allow_patterns=["14999/**"], local_dir=d)
print("checkpoint:", sorted(os.listdir(d + "/14999")))
E

# 3. imports the RL code needs (CPU)
$PY - <<'E'
import jax, mujoco, mujoco_warp, ocbench, openpi, optax
import rlft_bench.envs.ocbench_adapter
import openpi.models.pi0_config as c
assert "rtc_train_enabled" in c.Pi0Config.__dataclass_fields__, "openpi compat patch missing"
print("jax", jax.__version__, "mujoco", mujoco.__version__, "devices", jax.devices())
print("PASS: imports")
E
du -sh .venv cache runs/diverse/hf
echo "end=$(date -Is)"

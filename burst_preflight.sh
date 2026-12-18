#!/usr/bin/env bash
# Run from the extracted project with bash burst_preflight.sh or sbatch burst_preflight.sh.
#SBATCH --job-name=ocb-public
#SBATCH --account=rob_gy6203-a-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
set -euo pipefail

project=$(cd "$(dirname "$0")" && pwd)
if [[ ! -f "$project/rl/baseline.py" ]]; then
    project=${SLURM_SUBMIT_DIR:-$PWD}
fi
[[ -f "$project/rl/baseline.py" ]] || { echo "Run from the extracted Burst project."; exit 1; }
export PROJ="$project"
scratch=${BURST_SCRATCH:-${SCRATCH:-/scratch/$USER}}
[[ -w "$scratch" ]] || { echo "Set BURST_SCRATCH to a writable scratch directory."; exit 1; }
work="$scratch/ocb-public"
mkdir -p "$work" "$HOME/ocb-logs"
log="$HOME/ocb-logs/public-${SLURM_JOB_ID:-local}.log"
echo "Logging to $log"
exec > >(tee -a "$log") 2>&1
echo "Start $(date -Is) on $(hostname), project based on 323c015"
export RLFT_ROOT="$work" LAIR_OPENPI="$work/openpi"
export XDG_CACHE_HOME="$work/cache" TMPDIR="$work/tmp" HF_HOME="$work/cache/huggingface"
export UV_CACHE_DIR="$work/cache/uv" UV_PYTHON_INSTALL_DIR="$work/python"
export OPENPI_DATA_HOME="$work/cache/openpi" JAX_COMPILATION_CACHE_DIR="$work/cache/jax"
export WARP_CACHE_PATH="$work/cache/warp" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec 9>"$work/.setup.lock"
flock 9
revision=215abfb217dbac7d5f1273282331b9b1866c0479
if [[ ! -d "$LAIR_OPENPI" ]]; then
    pending=$(mktemp -d "$work/openpi.XXXXXX")
    git -C "$pending" init -q
    git -C "$pending" fetch --depth=1 https://github.com/Physical-Intelligence/openpi.git "$revision"
    git -C "$pending" checkout -q --detach FETCH_HEAD
    mv "$pending" "$LAIR_OPENPI"
fi
[[ $(git -C "$LAIR_OPENPI" rev-parse HEAD) == "$revision" ]] || { echo "Unexpected OpenPI revision"; exit 1; }
uv="$work/bootstrap/bin/uv"
if [[ ! -x "$uv" ]]; then
    python3 -m pip --isolated install --target "$work/bootstrap" --upgrade 'uv==0.9.5'
fi
py="$work/venv/bin/python"
if [[ ! -x "$py" ]]; then
    "$uv" venv --python 3.11.14 "$work/venv"
fi
# Use the project's complete Linux freeze, replacing its three local editable paths.
# The CUDA wheels live on PyTorch's index. The remaining pinned packages use PyPI.
freeze="$project/torch-setup/rlft_venv_freeze.txt"
grep -Ev '^(-e |torch==|torchvision==)' "$freeze" > "$work/requirements.txt"
"$uv" pip install --python "$py" --no-deps -r "$work/requirements.txt"
"$uv" pip install --python "$py" --no-deps --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128'
export PYTHONPATH="$LAIR_OPENPI/src:$LAIR_OPENPI/packages/openpi-client/src:$project/rl"
if [[ ${1:-} != --sim-only ]]; then
    "$py" "$project/rl/baseline.py" --stage
fi
flock -u 9
if [[ ${1:-} == --stage ]]; then exit 0; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case ${1:-} in
    train|eval) "$py" "$project/rl/run_residual.py" "$@" ;;
    *) "$py" "$project/rl/baseline.py" "$@" ;;
esac

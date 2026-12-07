#!/bin/bash

#SBATCH --job-name=ocb-fm
#SBATCH --account=rob_gy6203-a-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/ocb-logs/fm-%j.log
#SBATCH --open-mode=append

set -euo pipefail

export WORK=/scratch/$USER/ocb-fm
export PROJ="${SLURM_SUBMIT_DIR:-$PWD}"

export PATH="$WORK/bootstrap/bin:$PATH"
export HF_HOME="$WORK/cache/huggingface"
export XDG_CACHE_HOME="$WORK/cache"
export TMPDIR="$WORK/tmp"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WARP_CACHE_PATH="$WORK/cache/warp"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source "$WORK/venv/bin/activate"

cd "$PROJ"

echo "================================"
echo "Job ID: ${SLURM_JOB_ID:-interactive}"
echo "Hostname: $(hostname)"
echo "Started: $(date)"
echo "Python: $(which python)"
echo "================================"

nvidia-smi -L

STEPS=${1:-500}
RUN=${2:-fm_main}

echo "Target steps: $STEPS"
echo "Run name: $RUN"

python -u rl/train_fm.py \
    --run "$RUN" \
    --steps "$STEPS" \
    --batch 64 \
    --workers 4 \
    --save-every 100 \
    --log-every 25 \
    --val-batches 10

echo "Finished: $(date)"

#!/bin/bash
#SBATCH --job-name=vla-eval100
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/dnk6830/ocb-logs/eval-curriculum-%j.log

set -euo pipefail

export USER=dnk6830
export HOME=/home/dnk6830
export PATH=/usr/local/bin:/usr/bin:/bin
export SLURM_EXPORT_ENV=ALL

export WORK=/scratch/$USER/ocb-fm
export VLA=/scratch/$USER/ocb-vla
export PROJ="$VLA/burst_pi05"
export RLFT_ROOT="$VLA/runtime"
export LAIR_OPENPI="$VLA/public-openpi"

export OPENPI_DATA_HOME="$VLA/cache/openpi"
export XDG_CACHE_HOME="$VLA/cache"
export WARP_CACHE_PATH="$WORK/cache/warp"
export TMPDIR="$VLA/tmp"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$PROJ"

mkdir -p "$TMPDIR" "$HOME/ocb-results/pi05_overnight"

echo "Started: $(date)"
echo "Job: $SLURM_JOB_ID"
nvidia-smi -L


BASE="$HOME/ocb-results/pi05_eval100"
OUT="$HOME/ocb-results/pi05_eval100_curriculum"

mkdir -p "$OUT"

for i in $(seq 0 99); do
    file=$(printf "eval_%03d_base.json" "$i")
    test -s "$BASE/$file"
    cp "$BASE/$file" "$OUT/$file"
done

echo "Copied 100 frozen VLA baseline results"

"$WORK/venv/bin/python" -u eval_curriculum.py


echo "Finished: $(date)"

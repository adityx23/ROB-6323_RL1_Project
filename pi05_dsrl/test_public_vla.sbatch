#!/bin/bash
#SBATCH --job-name=vla-dsrl-test
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/home/dnk6830/ocb-logs/vla-test-%j.log

set -euo pipefail

export VLA=/scratch/$USER/ocb-vla
export PROJ="$VLA/burst_pi05"
export RLFT_ROOT="$VLA/runtime"
export LAIR_OPENPI="$VLA/public-openpi"

export OPENPI_DATA_HOME="$VLA/cache/openpi"
export XDG_CACHE_HOME="$VLA/cache"
export TMPDIR="$VLA/tmp"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "$RLFT_ROOT" "$OPENPI_DATA_HOME" "$TMPDIR"

source "$LAIR_OPENPI/.venv/bin/activate"

cd "$PROJ"

echo "Started: $(date)"
nvidia-smi -L

python -u rl/test_public_vla.py

echo "Finished: $(date)"

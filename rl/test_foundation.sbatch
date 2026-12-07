#!/usr/bin/env bash
# GPU check of the RL foundation (rl/test_foundation.py) on the diverse pi0.5 checkpoint 14999.
#   export RLFT_ROOT=/scratch/aap9348/rlft-bench; ./submit.sh rl/test_foundation.sbatch
#SBATCH --job-name=rl-found
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $PROJ/rl
$PY -X faulthandler test_foundation.py $RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999 --envs ${ENVS:-32}
echo "end=$(date -Is) rc=$?"

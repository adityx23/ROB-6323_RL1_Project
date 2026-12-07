#!/usr/bin/env bash
# GRPO diagnostic (rl/grpo_debug.py): one fixed-start batch, updates with 3 weightings, held-out log-prob + success.
#SBATCH --job-name=rl-grpo-debug
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh}"
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
cd $PROJ/rl
$PY -X faulthandler grpo_debug.py --ckpt $RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999 \
    --out $RLFT_ROOT/runs/rl/grpo_debug_$SLURM_JOB_ID ${ARGS:-}
echo "end=$(date -Is) rc=$?"

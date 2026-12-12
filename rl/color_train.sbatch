#!/usr/bin/env bash
# Train one RL method on the diverse colored pi0.5 (rl/color_rl.py train), 1 GPU (pi0.5 + MJWarp + EGL rendering).
#   ./submit.sh --export=ALL,METHOD=grpo rl/color_train.sbatch            # RUN = runs/color_rl/<METHOD>[-<TAG>]
#   ./submit.sh --export=ALL,METHOD=ppo,TAG=a03,ARGS="--sde-a 0.3" rl/color_train.sbatch
# METHOD: dsrl | awbc | ppo | grpo. CK defaults to the 14999 diverse checkpoint (see rl/README.md for the download).
# Resubmitting the same METHOD/TAG resumes from RUN/resume.pkl.
#SBATCH --job-name=color-rl
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${METHOD:?export METHOD=dsrl|awbc|ppo|grpo}"
set -euo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7   # leave room for MJWarp in the same process
CK=${CK:-$RLFT_ROOT/runs/diverse/hf/14999}
RUN=${RUN:-$RLFT_ROOT/runs/color_rl/$METHOD${TAG:+-$TAG}}
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID method=$METHOD ckpt=$CK run=$RUN args=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -d $CK/params ] || { echo "missing $CK/params"; exit 1; }
cd $RLFT_ROOT
$PY $PROJ/rl/color_rl.py train --method $METHOD --ckpt $CK --run $RUN ${ARGS:-}
echo "end=$(date -Is)"

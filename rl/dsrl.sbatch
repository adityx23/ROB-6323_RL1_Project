#!/usr/bin/env bash
# DSRL on a frozen pi0.5 ladder checkpoint (rl/run_dsrl.py train), 1 GPU: pi0.5 inference + MJWarp + EGL rendering.
#   ./submit.sh --export=ALL,STEP=15000 rl/dsrl.sbatch                 # RUN defaults to runs/dsrl/s<STEP>[-<TAG>]
#   ./submit.sh --export=ALL,STEP=15000,TAG=ns2,ARGS="--noise-scale 2.0" rl/dsrl.sbatch
# Resubmitting the same STEP/TAG resumes from RUN/state.json (time limit 24 h).
#SBATCH --job-name=dsrl
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${STEP:?export STEP=<ladder step, e.g. 15000>}"
set -euo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6   # leave room for MJWarp in the same process
CK=${CK:-$RLFT_ROOT/runs/ladder/checkpoints/pi05_ocbs3k/run/$STEP}
RUN=${RUN:-$RLFT_ROOT/runs/dsrl/s$STEP${TAG:+-$TAG}}
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID step=$STEP ckpt=$CK run=$RUN args=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -d $CK/params ] || { echo "missing $CK/params"; exit 1; }
cd $RLFT_ROOT
$PY $PROJ/rl/run_dsrl.py train --ckpt $CK --run $RUN ${ARGS:-}
echo "end=$(date -Is)"

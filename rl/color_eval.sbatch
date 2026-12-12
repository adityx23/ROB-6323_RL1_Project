#!/usr/bin/env bash
# Evaluate a policy on diverse/eval_colored.py's 816-episode plan (id / swap / never / ood), in-process and batched.
#   ./submit.sh --array=0-3 --export=ALL,NAME=base rl/color_eval.sbatch                      # the checkpoint itself
#   ./submit.sh --array=0-3 --export=ALL,NAME=grpo,PARAMS=$RLFT_ROOT/runs/color_rl/grpo/policy_latest.pkl rl/color_eval.sbatch
#   ./submit.sh --array=0-3 --export=ALL,NAME=dsrl,AGENT=$RLFT_ROOT/runs/color_rl/dsrl/policy_latest.pkl rl/color_eval.sbatch
# Array index = shard of 4 (episode % 4). Results: runs/color_eval/results.jsonl; tables:
#   $RLFT_ROOT/.venv/bin/python $PROJ/diverse/eval_colored.py summary $RLFT_ROOT/runs/color_eval
# Episodes already in results.jsonl for NAME are skipped, so a rerun finishes an interrupted shard.
#SBATCH --job-name=color-eval
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${NAME:?export NAME=<policy name for results.jsonl>}"
set -euo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7
CK=${CK:-$RLFT_ROOT/runs/diverse/hf/14999}
OUT=${OUT:-$RLFT_ROOT/runs/color_eval}; mkdir -p $OUT
SHARD=${SLURM_ARRAY_TASK_ID:-0}; NSHARDS=${NSHARDS:-4}
echo "start=$(date -Is) host=$(hostname) name=$NAME shard=$SHARD/$NSHARDS ckpt=$CK params=${PARAMS:-} agent=${AGENT:-}"
[ -d $CK/params ] || { echo "missing $CK/params"; exit 1; }
cd $RLFT_ROOT
$PY $PROJ/rl/color_rl.py eval --ckpt $CK --out $OUT --policy-name $NAME --shard $SHARD --nshards $NSHARDS \
  ${PARAMS:+--params $PARAMS} ${AGENT:+--agent $AGENT} ${ARGS:-}
echo "end=$(date -Is)"

#!/usr/bin/env bash
# In-process batched eval of a pi0.5 ladder checkpoint, base (noise ~ N(0, I)) or DSRL-steered, on the overnight
# protocol (200 seeds 12345..12544, replan 5 rows, each held 5 control steps). Works for the H=30 RTC ladder.
#   ./submit.sh --array=0-5 rl/eval.sbatch                                  # base, index -> ladder/ladder_steps.txt
#   ./submit.sh --export=ALL,STEP=15000,AGENT=$RLFT_ROOT/runs/dsrl/s15000/agent_latest.pkl,NAME=dsrl_s15000 rl/eval.sbatch
# Results: runs/rl_eval/results.jsonl (+ RESULTS.txt); skips a policy name that is already there.
#SBATCH --job-name=rl-eval
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
set -euo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
STEPS=($(cat $PROJ/ladder/ladder_steps.txt)); STEP=${STEP:-${STEPS[${SLURM_ARRAY_TASK_ID:-0}]}}
CK=${CK:-$RLFT_ROOT/runs/ladder/checkpoints/pi05_ocbs3k/run/$STEP}
OUT=${OUT:-$RLFT_ROOT/runs/rl_eval}; mkdir -p $OUT
NAME=${NAME:-pi05h30_s$STEP}
echo "start=$(date -Is) host=$(hostname) step=$STEP ckpt=$CK agent=${AGENT:-none} name=$NAME"
[ -d $CK/params ] || { echo "missing $CK/params"; exit 1; }
if grep -q "\"policy\": \"$NAME\"" $OUT/results.jsonl 2>/dev/null; then echo "$NAME already evaluated"; exit 0; fi
cd $RLFT_ROOT
$PY $PROJ/rl/run_dsrl.py eval --ckpt $CK --out $OUT --policy-name $NAME --episodes 200 --num-envs 50 \
  --videos ${VIDEOS:-8} ${AGENT:+--agent $AGENT} ${ARGS:-}
grep "\"policy\": \"$NAME\"" $OUT/results.jsonl | python3 -c "import sys,json; r=[json.loads(l) for l in sys.stdin]; s=sum(x['success'] for x in r); print(f'$NAME: {len(r)} episodes, success {s}/{len(r)} = {s/max(1,len(r)):.3f}')" | tee -a $OUT/RESULTS.txt
echo "end=$(date -Is)"

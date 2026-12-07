#!/usr/bin/env bash
# Color-aware eval of one diverse-set pi0.5 checkpoint (diverse/eval_colored.py: 816 episodes = 12 training pairs,
# 4 swapped fixed-order pairs, 4 never-together pairs, 52 pairs with unseen colors). One policy server + NCLI clients.
#   ./submit.sh --array=0-2 diverse/eval_diverse.sbatch                           # index -> DV_EVAL_STEPS
#   ./submit.sh --export=ALL,STEP=14999,LIMIT=4,NCLI=2 diverse/eval_diverse.sbatch  # smoke test (8 episodes)
#   ./submit.sh --export=ALL,BC_RUN=$RLFT_ROOT/runs/diverse/bc/act,POL=act diverse/eval_diverse.sbatch   # ACT / DP
# Rerunning skips the episodes already in results.jsonl. Results: $RLFT_ROOT/runs/diverse/eval/{results.jsonl,SUMMARY.md}
#SBATCH --job-name=dv-eval
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100|h200
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
[ -d $RLFT_ROOT/runs/diverse/checkpoints ] || { echo "RLFT_ROOT=$RLFT_ROOT has no runs/diverse: export RLFT_ROOT=/scratch/aap9348/rlft-bench before ./submit.sh"; exit 1; }
set -uo pipefail
source $PROJ/overnight/env.sh
# The policy server needs ~10 GB; env.sh lets XLA take 92% of the GPU, which starves the MJWarp clients (OOM, Nov 26).
export XLA_PYTHON_CLIENT_MEM_FRACTION=${DV_SERVER_MEM:-0.3}
STEPS=(${DV_EVAL_STEPS:-5000 10000 14999}); STEP=${STEP:-${STEPS[${SLURM_ARRAY_TASK_ID:-2}]}}
CK=$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/${DV_EXP:-run}/$STEP
OUT=${OUT:-$RLFT_ROOT/runs/diverse/eval}; mkdir -p $OUT/logs
if [ -n "${BC_RUN:-}" ]; then POL=${POL:-$(basename $BC_RUN)}; else POL=${POL:-pi05div_s$STEP}; fi; JID=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
NCLI=${NCLI:-8}
echo "start=$(date -Is) host=$(hostname) job=$JID step=$STEP ckpt=$CK"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -n "${BC_RUN:-}" ]; then  # ACT / DP run from diverse/train_bc.sbatch instead of a pi0.5 checkpoint
  [ -f $BC_RUN/policy/config.json ] || { echo "missing $BC_RUN/policy"; exit 1; }
  SERVE=(bc_serve.py $BC_RUN)
else
  [ -d $CK/params ] || { echo "missing $CK/params"; exit 1; }
  SERVE=(pi05_diverse.py serve $CK)
fi
PORT=$((8100 + SLURM_JOB_ID % 800))
cd $PROJ/diverse
XLA_PYTHON_CLIENT_PREALLOCATE=false $PY "${SERVE[@]}" $PORT > $OUT/logs/server-$POL-$JID.log 2>&1 &
SP=$!
for i in $(seq 1 360); do $PY -c "import socket;socket.create_connection(('127.0.0.1',$PORT),1)" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -30 $OUT/logs/server-$POL-$JID.log; exit 1; }; sleep 5; done
echo "server up $(date -Is)"
CP=()
for k in $(seq 0 $((NCLI - 1))); do
  (cd $RLFT_ROOT && $PY $PROJ/diverse/eval_colored.py run --policy $POL --port $PORT --shard $k --nshards $NCLI \
     --out $OUT ${LIMIT:+--limit $LIMIT} ${LOG_STATES:+--log-states} ${MAX_STEPS:+--max-steps $MAX_STEPS}) > $OUT/logs/client-$POL-$k-$JID.log 2>&1 &
  CP+=($!)
done
RC=0; for pid in "${CP[@]}"; do wait $pid || RC=1; done
kill $SP 2>/dev/null
[ $RC = 0 ] || { echo "a client failed:"; tail -20 $OUT/logs/client-$POL-*-$JID.log; }
$PY eval_colored.py summary $OUT --policy $POL
echo "end=$(date -Is) rc=$RC"
exit $RC

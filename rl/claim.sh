# Sourced by rl/*.sbatch: lets a run be queued twice (regular queue + gh133 reservation backup) without running twice.
# Both copies share a job name. The first to start claims $1 (atomic mkdir), records its job id and cancels the
# pending copies with its name; a copy that starts while the claim's job is still running exits at once. A finished
# run (claim/done) is not rerun unless FORCE=1. A stale claim (its job gone, run not done) is taken over.
#   source $PROJ/rl/claim.sh <claim dir>; ... ; claim_done   (after a successful run)
CLAIM=$1
claim_take() { mkdir -p $CLAIM; echo $SLURM_JOB_ID > $CLAIM/job
  scancel --user=$USER --name=$SLURM_JOB_NAME --state=PENDING 2>/dev/null || true; }
if [ -f $CLAIM/done ] && [ -z "${FORCE:-}" ]; then echo "already done ($CLAIM/done); exiting"; exit 0; fi
if mkdir $CLAIM 2>/dev/null; then claim_take
else
  sleep 15  # let a copy that won the mkdir at the same moment write its job id
  other=$(cat $CLAIM/job 2>/dev/null || true)
  if [ -n "$other" ] && [ "$other" != "$SLURM_JOB_ID" ] && squeue -h -j "$other" 2>/dev/null | grep -q .; then
    echo "claimed by running job $other; exiting"; exit 0
  fi
  claim_take
fi
echo "claim: job $SLURM_JOB_ID owns $CLAIM"
claim_done() { touch $CLAIM/done; }

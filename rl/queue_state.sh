#!/usr/bin/env bash
# State-based policy from scratch + DSRL on it, fully chained (detached):
#   data (CPU) + smoke (GPU) -> train base -> { full eval of base (seeds 0, 1) ; DSRL (matched ACT/DP settings) ->
#   full eval of DSRL (seeds 0, 1) }. Results: runs/rl/eval_bc_full (seed 0), runs/rl/eval_ext/seed1 (seed 1).
set -euo pipefail
cd "$(dirname "$0")/.."
export RLFT_ROOT=/scratch/aap9348/rlft-bench
R=$RLFT_ROOT/runs/rl; BC=$RLFT_ROOT/runs/diverse/bc
id(){ awk '{print $4}'; }
GPU=(--gres=gpu:1 --constraint=l40s)
jd=$(./submit.sh --partition=cs --cpus-per-task=32 --job-name=st-data "--export=ALL,STAGE=data" rl/state.sbatch | id)
js=$(./submit.sh "${GPU[@]}" --time=01:30:00 --job-name=st-smoke "--export=ALL,STAGE=smoke" rl/state.sbatch | id)
jt=$(./submit.sh "${GPU[@]}" --dependency=afterok:$jd:$js --job-name=st-train "--export=ALL,STAGE=train" rl/state.sbatch | id)
ev(){ local name=$1 dep=$2 out=$3 eargs=$4
  ./submit.sh --constraint=l40s --dependency=afterok:$dep --job-name=rl-st-ev-$name --time=06:00:00 \
    "--export=ALL,ALGO=eval,POLICY=$name,OUT=$out,EVAL_ARGS=$eargs" rl/train_bc_rl.sbatch | id; }
e0=$(ev state_base $jt $R/eval_bc_full "--base $BC/state")
e1=$(ev state_base_s1 $jt $R/eval_ext/seed1 "--base $BC/state --eval-seed 1")
jr=$(./submit.sh --constraint=l40s --dependency=afterok:$jt --job-name=rl-st-dsrl \
  "--export=ALL,ALGO=dsrl,BASE=state,NAME=dsrl_state" rl/train_bc_rl.sbatch | id)
f0=$(ev state_dsrl $jr $R/eval_bc_full "--base $BC/state --dsrl $R/dsrl_state/ckpt/best.pt")
f1=$(ev state_dsrl_s1 $jr $R/eval_ext/seed1 "--base $BC/state --dsrl $R/dsrl_state/ckpt/best.pt --eval-seed 1")
echo "data $jd smoke $js train $jt | base evals $e0 $e1 | dsrl $jr | dsrl evals $f0 $f1"

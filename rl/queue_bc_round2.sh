#!/usr/bin/env bash
# Round 2 of the ACT / DP RL analysis: DSRL, filtered self-imitation (+ hindsight), PPO (DPPO / residual PPO),
# outcome guidance (CFGRL). Each training job gets a chained 816-episode eval of its best checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
export RLFT_ROOT=/scratch/aap9348/rlft-bench
R=$RLFT_ROOT/runs/rl; BC=$RLFT_ROOT/runs/diverse/bc
declare -A BASE=([act]=act_200k [dp]=diffusion)
sub(){ ./submit.sh --constraint=l40s "$@" | awk '{print $4}'; }
q(){ # name algo pol extra-train-args eval-args
  local name=$1 algo=$2 p=$3 args=$4 eargs=$5
  local j; j=$(sub ${DEP:+--dependency=afterok:$DEP} --job-name=rl-$name "--export=ALL,ALGO=$algo,BASE=${BASE[$p]},NAME=$name,ARGS=$args" rl/train_bc_rl.sbatch)
  local e; e=$(sub --dependency=afterok:$j --job-name=rl-bceval-$name --time=08:00:00 \
    "--export=ALL,ALGO=eval,POLICY=${p}_${name%_*},EVAL_ARGS=$eargs" rl/train_bc_rl.sbatch)
  echo "$name train $j eval $e"
}
for p in act dp; do
  B=$BC/${BASE[$p]}
  q dsrl_$p dsrl $p "" "--base $B --dsrl $R/dsrl_$p/ckpt/best.pt"
  q sil_$p sil $p "" "--base $R/sil_$p/ckpt/policy_best"
  q hsil_$p sil $p "--hindsight" "--base $R/hsil_$p/ckpt/policy_best"
  q cfg_$p cfg $p "" "--base $R/cfg_$p/ckpt/policy_best"
done
q rppo_act rppo act "" "--base $BC/act_200k --rppo $R/rppo_act/ckpt/rppo_best.pt"
q dppo_dp dppo dp "" "--base $R/dppo_dp/ckpt/policy_best"

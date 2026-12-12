#!/usr/bin/env bash
# Inference-time variants of ACT-120k (no retraining) on the 240 `id` episodes, each paired with the act120k
# baseline already in runs/color_eval (same seeds). Options: see rl/act_residual/evaluate.py's docstring.
#   source config.sh && export ACCOUNT=<course account> && bash rl/act_residual/inference_sweep.sh   # submit
#   source config.sh && bash rl/act_residual/inference_sweep.sh report                             # tables
# Each variant runs as 2 shards (burst/submit.sh, 1 A100 each). A rerun skips finished episodes, so resubmitting
# finishes a shard that died. Add RESIDUAL=... to the --export line to apply the options on top of a residual.
set -euo pipefail
: "${PROJ:?source config.sh first}"
cd "$PROJ"
VARIANTS=(
  "act120k_diag|"                                  # same settings as act120k + grip diagnostics (sanity check)
  "act120k_r1|--replan 1"
  "act120k_r2|--replan 2"
  "act120k_r10|--replan 10"
  "act120k_ens|--ensemble"
  "act120k_g03|--gripper-close 0.3"
  "act120k_g05|--gripper-close 0.5"
  "act120k_g07|--gripper-close 0.7"
  "act120k_ens_g05|--ensemble --gripper-close 0.5"
)
if [ "${1:-}" = report ]; then
  PY=$RLFT_ROOT/.venv/bin/python OUT=$RLFT_ROOT/runs/color_eval
  names=(act120k)
  for v in "${VARIANTS[@]}"; do names+=("${v%%|*}"); done
  $PY rl/act_residual/evaluate.py grip "$OUT" "${names[@]}"
  for n in "${names[@]:1}"; do
    echo "== act120k vs $n"
    $PY rl/act_residual/evaluate.py compare "$OUT" act120k "$n" || true
  done
  exit 0
fi
: "${ACCOUNT:?export ACCOUNT=<course account>}"
for v in "${VARIANTS[@]}"; do
  name=${v%%|*} args=${v#*|}
  echo "$name: ${args:-(defaults)}"
  burst/submit.sh --requeue --array=0-1 "--export=ALL,NSHARDS=2,NAME=$name,ARGS=$args" rl/act_residual/eval.sbatch
done

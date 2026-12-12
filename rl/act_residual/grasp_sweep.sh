#!/usr/bin/env bash
# Grasp help for ACT-120k (rl/act_residual/grasp_help.py, no retraining) on the 240 `id` episodes, each paired with
# act120k_diag (ACT alone with grip diagnostics, from inference_sweep.sh; same seeds).
#   act120k_regrasp      reopen the gripper after it closes on nothing, so ACT can try again
#   act120k_assist       DIAGNOSTIC: IK-assisted grasp of the cube ACT went for (true cube pose): ceiling if grasps landed
#   act120k_assist_top   DIAGNOSTIC: same, but always the prompted top cube (also fixes the color choice)
#   source config.sh && export ACCOUNT=<course account> && bash rl/act_residual/grasp_sweep.sh   # submit
#   source config.sh && bash rl/act_residual/grasp_sweep.sh report                             # tables
# 2 shards per variant (1 A100 each); resubmitting finishes a shard that died.
set -euo pipefail
: "${PROJ:?source config.sh first}"
cd "$PROJ"
VARIANTS=(
  "act120k_regrasp|--regrasp"
  "act120k_assist|--assist"
  "act120k_assist_top|--assist --assist-cube top"
)
if [ "${1:-}" = report ]; then
  PY=$RLFT_ROOT/.venv/bin/python OUT=$RLFT_ROOT/runs/color_eval
  names=(act120k_diag)
  for v in "${VARIANTS[@]}"; do names+=("${v%%|*}"); done
  $PY rl/act_residual/evaluate.py grip "$OUT" "${names[@]}"
  for n in "${names[@]:1}"; do
    echo "== act120k_diag vs $n"
    $PY rl/act_residual/evaluate.py compare "$OUT" act120k_diag "$n" || true
  done
  exit 0
fi
: "${ACCOUNT:?export ACCOUNT=<course account>}"
for v in "${VARIANTS[@]}"; do
  name=${v%%|*} args=${v#*|}
  echo "$name: $args"
  burst/submit.sh --requeue --array=0-1 "--export=ALL,NSHARDS=2,NAME=$name,ARGS=$args" rl/act_residual/eval.sbatch
done

#!/usr/bin/env bash
# All four RL methods on one 4-GPU node, one method per GPU, started one after another (STAGGER s apart).
# Each GPU first runs that method's tiny smoke test; the real run starts only if the smoke passes.
#   export RLFT_ROOT=/scratch/aap9348/rlft-bench; ./submit.sh rl/run_all.sbatch
#   METHODS="grpo awbc" ./submit.sh --gres=gpu:2 rl/run_all.sbatch     (subset; GPUs follow the list order)
# Runs: $RLFT_ROOT/runs/rl/<TAG>_<method>/ (metrics.jsonl, ckpt/); logs: $RLFT_ROOT/runs/rl/<TAG>_<method>/train.log
#SBATCH --job-name=rl-all
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --gres=gpu:4
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
[ -d $RLFT_ROOT/runs/diverse/checkpoints ] || { echo "export RLFT_ROOT=/scratch/aap9348/rlft-bench before ./submit.sh"; exit 1; }
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=4
CK=${CKPT:-$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999}
TAG=${TAG:-v1}
METHODS=(${METHODS:-grpo ppo awbc dsrl})
STAGGER=${STAGGER:-120}
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES methods=${METHODS[*]}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 120 \
  > $RLFT_ROOT/logs/rl-all-gpu-$SLURM_JOB_ID.csv &
cd $PROJ/rl

smoke_args() {
  case $1 in
    grpo) echo "pg.py --algo grpo --groups 2 --group-size 4 --iters 2 --max-steps 250 --samples-per-iter 64 --mb 8 --eval-every 2 --save-every 2" ;;
    ppo)  echo "pg.py --algo ppo --envs 8 --iters 2 --max-steps 250 --samples-per-iter 64 --mb 8 --eval-every 2 --save-every 2" ;;
    awbc) echo "awbc.py --envs 8 --rounds 2 --episodes-per-round 8 --bc-steps 8 --mb 8 --max-steps 250" ;;
    dsrl) echo "dsrl.py --envs 8 --iters 2 --eval-every 2 --max-steps 250 --batch 64" ;;
  esac
}
real_args() {  # first real runs: ~20 h each on an A100 (see rl/PLAN.md for the knobs)
  case $1 in
    grpo) echo "pg.py --algo grpo --groups 8 --group-size 8 --iters 150 --eval-every 5 --save-every 5 ${GRPO_ARGS:-}" ;;
    ppo)  echo "pg.py --algo ppo --envs 64 --iters 150 --eval-every 5 --save-every 5 ${PPO_ARGS:-}" ;;
    awbc) echo "awbc.py --envs 64 --rounds 30 --episodes-per-round 256 --beta 0.1 --bc-steps 1000 ${AWBC_ARGS:-}" ;;
    dsrl) echo "dsrl.py --envs 64 --iters 150 --eval-every 5 ${DSRL_ARGS:-}" ;;
  esac
}

run_method() {
  local m=$1 gpu=$2
  local out=$RLFT_ROOT/runs/rl/${TAG}_$m smoke=$RLFT_ROOT/runs/rl/${TAG}_smoke/$m
  mkdir -p $out
  export CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu
  echo "[$m] gpu $gpu smoke $(date -Is)"
  rm -rf $smoke
  if ! $PY $(smoke_args $m) --ckpt $CK --out $smoke > $out/smoke.log 2>&1; then
    echo "[$m] SMOKE FAILED $(date -Is):"; grep -vE "EGL|egl|OpenGL|Module .* load on device" $out/smoke.log | tail -15
    return 1
  fi
  echo "[$m] smoke ok, real run $(date -Is)"
  $PY -X faulthandler $(real_args $m) --ckpt $CK --out $out >> $out/train.log 2>&1
  local r=$?; echo "[$m] real run exit=$r $(date -Is)"; return $r
}

P=()
for i in "${!METHODS[@]}"; do
  [ $i -gt 0 ] && sleep $STAGGER
  run_method ${METHODS[$i]} ${GPUS[$i]} &
  P+=($!)
done
RC=0; for p in "${P[@]}"; do wait $p || RC=1; done
echo "end=$(date -Is) rc=$RC"; exit $RC

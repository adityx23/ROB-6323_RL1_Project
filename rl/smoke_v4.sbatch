#!/usr/bin/env bash
# Smoke test of the v4b paths (dense progress reward in pg_noise ppo/grpo + awbc, DSRL distillation in awbc): tiny
# settings, checks that each runs end to end and that the progress potential is sane. Real runs depend afterok on it.
#SBATCH --job-name=rl-smoke-v4
#SBATCH --account=torch_pr_50_tandon_advanced
#SBATCH --reservation=ka3658-h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh}"
set -o pipefail
run() { for t in 1 2 3; do "$@" && return 0; echo "attempt $t failed rc=$?; retrying"; done; return 1; }
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CK=$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999
T=$RLFT_ROOT/runs/rl/v3_dsrl_b005_s0/ckpt/iter_119.pkl
S=$RLFT_ROOT/runs/rl/smoke_v4-$SLURM_JOB_ID; mkdir -p $S
cd $PROJ/rl
echo "== ppo shape"; run $PY -X faulthandler pg_noise.py --algo ppo --shape 1 --envs 8 --iters 2 --max-steps 600 --eval-every 100 --ckpt $CK --out $S/ppo || exit 1
echo "== grpo shape"; run $PY -X faulthandler pg_noise.py --algo grpo --shape 0.5 --groups 2 --group-size 4 --iters 2 --max-steps 600 --eval-every 100 --ckpt $CK --out $S/grpo || exit 1
echo "== awbc shape"; run $PY -X faulthandler awbc.py --shape 1 --envs 8 --episodes-per-round 8 --rounds 1 --bc-steps 5 --demo-frac 0.25 --max-steps 600 --ckpt $CK --out $S/awbc || exit 1
echo "== distill"; run $PY -X faulthandler awbc.py --teacher-dsrl $T --envs 16 --episodes-per-round 16 --rounds 1 --bc-steps 5 --demo-frac 0.25 --exec-rows 30 --keep-rounds 100 --max-steps 2500 --ckpt $CK --out $S/distill || exit 1
$PY - <<PY || exit 1
import json
for d in ("ppo", "grpo", "awbc", "distill"):
    rs = [json.loads(l) for l in open("$S/" + d + "/metrics.jsonl")]
    last = rs[-1]
    print(d, {k: last[k] for k in last if k in ("iter", "round", "success", "rollout_success", "max_phi", "score", "dataset", "eval_success", "action_drift_rad", "skipped")})
    mp = last.get("max_phi")
    assert mp is not None and 0.0 <= mp <= 1.0, f"{d}: bad max_phi {mp}"
    if d == "distill":
        assert "dataset" in last and last["dataset"] > 0, "distill stored no teacher decisions"
print("SMOKE OK")
PY
rm -rf $S/*/ckpt

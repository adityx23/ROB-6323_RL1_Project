#!/usr/bin/env bash
# Test-time hindsight self-improvement: 3 policies x 8 held-out tasks (2 per eval group, picked with seed 0).
set -euo pipefail
cd "$(dirname "$0")/.."
export RLFT_ROOT=/scratch/aap9348/rlft-bench
TASKS="id:green,blue id:green,purple swap:red,purple swap:blue,red never:yellow,blue never:red,green ood:pink,orange ood:cyan,orange"
for pol in pi05 act dp; do
  for t in $TASKS; do
    g=${t%%:*}; p=${t#*:}
    ./submit.sh ${SMOKE:+--time=01:00:00} --job-name=rl-tt-$pol-$g-${p/,/-} "--export=ALL,POLICY=$pol,PAIR=${p/,/:},GROUP=$g${SMOKE:+,SMOKE=1}" rl/tt_hsi.sbatch
    [ -n "${SMOKE:-}" ] && break   # smoke: one task per policy
  done
done

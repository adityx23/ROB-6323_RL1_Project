#!/usr/bin/env bash
# CPU job: one SUMMARY.md / summary.json over every policy in runs/diverse/eval/results.jsonl (eval_diverse.sbatch
# writes the summary of its own checkpoint only). Submit with --dependency=afterany:<eval jobs>.
#SBATCH --job-name=dv-evalsum
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --partition=cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
set -euo pipefail
OUT=${OUT:-$RLFT_ROOT/runs/diverse/eval}
$RLFT_ROOT/.venv/bin/python - "$OUT" <<'PY'
import collections, json, sys
n = collections.Counter(json.loads(l)["policy"] for l in open(sys.argv[1] + "/results.jsonl"))
print("episodes per policy (816 = complete):", dict(n))
PY
cd $PROJ/diverse && $RLFT_ROOT/.venv/bin/python eval_colored.py summary $OUT

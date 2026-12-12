#!/usr/bin/env bash
# Check the public dependency checkouts and apply the openpi compatibility patch (idempotent; safe to rerun).
#   source config.sh && bash torch-setup/prepare_deps.sh
#   LAIR_OPENPI = Physical-Intelligence/openpi @ LAIR_COMMIT  + external/patches/openpi-lair-compat.patch
#   OCBENCH     = seohongpark/ocbench          @ OCBENCH_COMMIT
#   RLFT_ROOT   = external/rlft-bench (in this repo; public stand-in for the private rlft-bench)
: "${PROJ:?source config.sh first}"
set -euo pipefail
patch=$PROJ/external/patches/openpi-lair-compat.patch
for v in LAIR_OPENPI OCBENCH; do
  d=${!v}
  [ -d "$d/.git" ] || [ -f "$d/.git" ] || { echo "$v=$d is not a git checkout: run" \
    "'GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/lair-openpi external/ocbench'" >&2; exit 1; }
done
test "$(git -C "$LAIR_OPENPI" rev-parse HEAD)" = "$LAIR_COMMIT" || { echo "openpi is not at $LAIR_COMMIT" >&2; exit 1; }
test "$(git -C "$OCBENCH" rev-parse HEAD)" = "$OCBENCH_COMMIT" || { echo "ocbench is not at $OCBENCH_COMMIT" >&2; exit 1; }
# rlft-bench's pyproject installs ../lair-openpi and ../ocbench: both must be siblings of RLFT_ROOT
test "$(cd "$LAIR_OPENPI" && pwd)" = "$(cd "$RLFT_ROOT/../lair-openpi" && pwd)" || { echo "openpi must be \$RLFT_ROOT/../lair-openpi" >&2; exit 1; }
test "$(cd "$OCBENCH" && pwd)" = "$(cd "$RLFT_ROOT/../ocbench" && pwd)" || { echo "ocbench must be \$RLFT_ROOT/../ocbench" >&2; exit 1; }
if git -C "$LAIR_OPENPI" apply --reverse --check "$patch" 2>/dev/null; then
  echo "openpi patch: already applied"
elif git -C "$LAIR_OPENPI" apply --check "$patch"; then
  git -C "$LAIR_OPENPI" apply "$patch"
  echo "openpi patch: applied"
else
  echo "openpi patch does not apply cleanly to $LAIR_OPENPI (local edits?): inspect 'git -C $LAIR_OPENPI status'" >&2
  exit 1
fi
echo "deps OK: openpi $LAIR_COMMIT (+patch), ocbench $OCBENCH_COMMIT, rlft-bench = $RLFT_ROOT"

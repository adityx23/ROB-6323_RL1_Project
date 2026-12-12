#!/usr/bin/env bash
# Compare the installed venv against its frozen reference and check the dependency checkouts (run after
# `source config.sh`).
#   bash torch-setup/check_env.sh   -> "IDENTICAL" or a diff, plus commits / patch state; exit 1 on any difference
# The original reference (torch-setup/rlft_venv_freeze.txt) was taken from the private rlft-bench + lair-openpi venv
# and is kept for the record. The public-deps venv is compared against torch-setup/rlft_venv_freeze.public.txt,
# which the first run writes (commit it, so every later install is checked against it).
set -uo pipefail
: "${PROJ:?source config.sh first}"
UV=$RLFT_ROOT/environments/uv-0.9.5/bin/uv
REF=$PROJ/torch-setup/rlft_venv_freeze.public.txt
rc=0
norm() { grep -v '^#' | sed "s|file://$LAIR_OPENPI|file://\$LAIR_OPENPI|; s|file://$OCBENCH|file://\$OCBENCH|; s|file://$RLFT_ROOT|file://\$RLFT_ROOT|" | sort; }
got=$($UV pip freeze --python "$RLFT_ROOT/.venv/bin/python" 2>/dev/null | norm)
if [ -z "$got" ]; then echo "rlft-bench-venv: MISSING ($RLFT_ROOT/.venv)"; rc=1
elif [ ! -f "$REF" ]; then echo "$got" > "$REF"; echo "rlft-bench-venv: reference recorded -> $REF ($(echo "$got" | wc -l) packages)"
else
  want=$(norm < "$REF")
  if [ "$got" = "$want" ]; then echo "rlft-bench-venv: IDENTICAL ($(echo "$want" | wc -l) packages)"
  else echo "rlft-bench-venv: DIFFERS"; diff <(echo "$want") <(echo "$got") | sed 's/^/  /'; rc=1; fi
fi
echo "openpi  $(git -C "$LAIR_OPENPI" rev-parse HEAD)  expected $LAIR_COMMIT"
echo "ocbench $(git -C "$OCBENCH" rev-parse HEAD)  expected $OCBENCH_COMMIT"
[ "$(git -C "$LAIR_OPENPI" rev-parse HEAD)" = "$LAIR_COMMIT" ] && [ "$(git -C "$OCBENCH" rev-parse HEAD)" = "$OCBENCH_COMMIT" ] || rc=1
if git -C "$LAIR_OPENPI" apply --reverse --check "$PROJ/external/patches/openpi-lair-compat.patch" 2>/dev/null; then
  echo "openpi compat patch: applied"
else echo "openpi compat patch: NOT applied (bash torch-setup/prepare_deps.sh)"; rc=1; fi
exit $rc

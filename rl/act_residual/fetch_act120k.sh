#!/usr/bin/env bash
# Download Mudit's ACT-120k checkpoint (github.com/mudit-adityaja/rob-gy-6323-policy-checkpoints, public) to
# $RLFT_ROOT/runs/act/act_diverse_120k, check its sha256, cache the ResNet-18 ImageNet weights ACT's constructor
# downloads, and load it once on the CPU. Run on a login node after burst/setup.sbatch (needs the venv):
#   source config.sh && bash rl/act_residual/fetch_act120k.sh
# The weights are Git LFS objects: a plain `git clone` without git-lfs gets 134-byte pointer files, so this
# downloads them from GitHub's LFS media URL instead. Safe to rerun (skips a verified file).
: "${PROJ:?source config.sh first}"
set -euo pipefail
D=${ACT_DIR:-$RLFT_ROOT/runs/act/act_diverse_120k}
R=mudit-adityaja/rob-gy-6323-policy-checkpoints/main/runs/upstream/runs/act_diverse_120k
SHA=0ff79ef7ff386ba797a5c1666af0db07c740e14457e5d28e053d63e5f0c67bfd
mkdir -p "$D/policy"
for f in meta.json progress.json train_log.jsonl policy/config.json; do
  curl -fsSL "https://raw.githubusercontent.com/$R/$f" -o "$D/$f"
done
W=$D/policy/model.safetensors
if ! echo "$SHA  $W" | sha256sum -c --quiet 2>/dev/null; then
  curl -fL "https://media.githubusercontent.com/media/$R/policy/model.safetensors" -o "$W.part"
  echo "$SHA  $W.part" | sha256sum -c --quiet
  mv "$W.part" "$W"
fi
echo "weights OK: $W ($(du -h "$W" | cut -f1))"
export TORCH_HOME=$RLFT_ROOT/cache/torch HF_HOME=$RLFT_ROOT/cache/huggingface
"$RLFT_ROOT/.venv/bin/python" - "$D" <<'EOF'
import sys, torchvision
torchvision.models.resnet18(weights="IMAGENET1K_V1")          # cached under TORCH_HOME for the compute jobs
sys.path.insert(0, __import__("os").environ["PROJ"] + "/rl/act_residual")
from act_residual_ppo import FrozenACT120k
b = FrozenACT120k(sys.argv[1], "cpu")
print(f"ACT loaded: step 120000, {len(b.tasks)} prompts, chunk {b.action_horizon}, encoder dim {b.feature_dim}")
EOF

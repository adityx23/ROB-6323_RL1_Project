# RL results on NYU Burst, Dec 8–11 2026

Two RL fine-tuning methods, each compared with the policy it starts from, evaluated on the colored cube-stacking
plan of `diverse/eval_colored.py`. The code is the commit before this one on branch `RL_burst_results_MC`.

- **DSRL on π0.5.** Diverse π0.5 checkpoint 14999, frozen; DSRL learns the noise fed to it. Two rewards:
  sparse success + 0.5 × progress shaping (`dense05`), and sparse success only (`sparse`).
- **Residual PPO on ACT-120k.** Mudit's ACT-120k, frozen; a PPO actor adds a bounded offset to the first 5 rows of
  each action chunk. Three variants: the original reward (`orig`), `--bootstrap-timeouts` (`boot`) and
  `--wrong-penalty 1` (`wrong1`).

## Results

Success rate. Groups: `id` = training pairs; `swap` = training pairs with the cubes reversed; `never` = pairs of
training colors never seen together; `ood` = at least one new color. p-values are exact two-sided McNemar tests on
the same episodes (same seeds) as the starting policy.

### DSRL on π0.5 (816 episodes per policy)

| group | episodes | base π0.5 | DSRL dense05 | p | DSRL sparse | p |
|---|---|---|---|---|---|---|
| id | 240 | 53.3% | 57.1% | 0.36 | 52.9% | 1.00 |
| swap | 80 | 40.0% | 51.2% | 0.12 | 42.5% | 0.86 |
| never | 80 | 53.8% | 50.0% | 0.72 | 56.2% | 0.86 |
| ood | 416 | 53.4% | 54.6% | 0.73 | 54.6% | 0.75 |
| **all** | 816 | **52.1%** | **54.5%** | 0.24 | **53.1%** | 0.69 |

- **Dense reward:** small gains on the training colors (`id` +3.8, `swap` +11.2), none of them significant.
- **Sparse reward:** no change from the base policy.
- **New colors:** under "ood: both new", dense DSRL stacks more often (59.4% vs 54.2%) but in the right order less
  often (87.7% vs 94.2% of stacks). See `eval/SUMMARY.md`.

### Residual PPO on ACT-120k (240 `id` episodes per policy, `--replan 5`)

| policy | success | change | only ACT succeeds / only residual succeeds | McNemar p |
|---|---|---|---|---|
| ACT-120k alone | 5.0% | | | |
| + residual `orig` | 1.2% | −3.8 | 10 / 1 | 0.012 |
| + residual `boot` | 0.8% | −4.2 | 12 / 2 | 0.013 |
| + residual `wrong1` | 0.0% | −5.0 | 12 / 0 | 0.0005 |

All three residuals make ACT significantly worse. ACT alone succeeds in 12 of 240 episodes, so PPO sees almost no
successful episodes to learn from. The periodic evaluations during training were 0/10 at the end of all three runs.
The training logs show gripper–cube contacts with zero pad force: ACT reaches the cube without closing on it.

## Setup and caveats

- **Hardware:** 1× A100 40 GB per job (`c12m85-a100-1`), course account `rob_gy_6323-2026fa`.
- **DSRL:** 100 iterations (the plan was 150) × 32 episodes; about 5.3 h each.
- **Residual PPO:** 7 h of PPO each (about 510 updates, 8 envs × 128 steps).
- **Lost first round:** the Dec 8 runs died within 20 minutes on cloud nodes that failed (ResumeTimeout during an
  A100 shortage). The runs reported here are the Dec 8–9 resubmissions with automatic requeue and retry.
- **Stale rows in `eval/SUMMARY.md` and `eval/results.jsonl`:**
  - **`dsrl_dense05`:** the policy after about 2 iterations, from the lost first round. Use `dsrl_dense05b` and
    `dsrl_sparseb`.
- **Not included:** policy files (DSRL `policy_latest.pkl`, ACT `residual_final.pt`). They are on Burst under
  `$RLFT_ROOT/runs/` until `/scratch` is cleared.

## Files

- **`eval/SUMMARY.md`:** per-group and per-color-pair tables for every policy.
- **`eval/results.jsonl`:** one row per episode, with policy, group, colors, seed, success, stacked and order.
- **`training/dsrl-*/`:** `train.jsonl` (one row per iteration) and `eval.jsonl` (32-episode check every 10
  iterations).
- **`training/act_residual-*/`:** `train.jsonl` (per update), `eval_summary.jsonl` (periodic 10-episode checks) and
  `run_config.json`.

## Reproduce

On Burst, after `source config.sh` and `export ACCOUNT=rob_gy_6323-2026fa`:

```bash
burst/submit.sh burst/setup.sbatch && bash rl/act_residual/fetch_act120k.sh
burst/submit.sh --requeue --time=10:00:00 --export=ALL,METHOD=dsrl,TAG=dense05,ARGS="--shaping 0.5 --iters 100" rl/color_train.sbatch
burst/submit.sh --requeue --time=10:00:00 --export=ALL,METHOD=dsrl,TAG=sparse,ARGS="--shaping 0 --iters 100" rl/color_train.sbatch
burst/submit.sh --requeue --time=08:30:00 --export=ALL,TAG=orig,HOURS=7 rl/act_residual/train.sbatch      # also wrong1, boot
burst/submit.sh --requeue --array=0-3 --export=ALL,NAME=base rl/color_eval.sbatch
burst/submit.sh --requeue --array=0-3 --export=ALL,NAME=dsrl_dense05b,AGENT=$RLFT_ROOT/runs/color_rl/dsrl-dense05/policy_latest.pkl rl/color_eval.sbatch
burst/submit.sh --requeue --array=0-3 --export=ALL,NAME=act120k rl/act_residual/eval.sbatch
burst/submit.sh --requeue --array=0-3 --export=ALL,NAME=act120k_orig,RESIDUAL=$RLFT_ROOT/runs/act_residual/orig/residual_final.pt rl/act_residual/eval.sbatch
$RLFT_ROOT/.venv/bin/python $PROJ/diverse/eval_colored.py summary $RLFT_ROOT/runs/color_eval
$RLFT_ROOT/.venv/bin/python $PROJ/rl/act_residual/evaluate.py compare $RLFT_ROOT/runs/color_eval act120k act120k_orig
```

# Residual PPO over frozen ACT-120k (NYU Burst)

Mudit's method from branch `ma9911` (`rl/ACT_RESIDUAL_PPO.md`, commit 21067ed), copied here so it runs from any
checkout with this repo's venv and `burst/submit.sh`. Nothing on `ma9911` is changed.

**Method.** ACT-120k stays frozen. At each decision it predicts a 10-row chunk of absolute joint targets, and a
small PPO actor adds one bounded 7-D offset (±0.05 per joint and gripper) to the first 5 rows, the rows that get
executed. The actor sees ACT's mean-pooled 512-D encoder output (front and wrist cameras, state, prompt), the 19-D
proprio state and ACT's first target. The default reward is sparse success plus potential-based progress shaping:
`r = success + 2.0 (γ φ' − φ)`.

| File | What it is |
|---|---|
| `act_residual_ppo.py` | `FrozenACT120k` (batched ACT, encoder hook), `ResidualActorCritic`, `ppo_update` (from `ma9911`) |
| `color_env.py`, `upstream_ocbench.py` | `ColoredStackEnv` on the upstream OCBench adapter, with event logging (from `ma9911`). Targets go through OCBench's own per-step joint-delta limit. |
| `train.py` | Mudit's trainer, plus reward options, `--bootstrap-timeouts` and resume (see its docstring) |
| `evaluate.py` | ACT alone or with a residual, batched, on the 240 `id` episodes of the 816-episode color eval plan; `compare` = paired McNemar test |
| `fetch_act120k.sh` | Downloads the checkpoint, checks its sha256 and does a load test |
| `train.sbatch`, `eval.sbatch` | Slurm jobs (submit with `burst/submit.sh`) |

## Steps on Burst

Run these after `burst/setup.sbatch` (the venv already has the LeRobot version ACT needs).

**1. Checkpoint.** Run once, on a login node, about 1 min:
```bash
source config.sh
bash rl/act_residual/fetch_act120k.sh   # -> $RLFT_ROOT/runs/act/act_diverse_120k, ends with "ACT loaded: ..."
```

**2. Baseline: ACT alone**, 4 shards of 60 episodes:
```bash
burst/submit.sh --array=0-3 --export=ALL,NAME=act120k rl/act_residual/eval.sbatch
```

**3. Smoke test**, about 20 min. It runs 2 updates with 2 worlds, then stops. Check `logs/act-res-ppo-<job>.out`
for `{"update": 1, ...}` lines and a `periodic_eval=` line:
```bash
burst/submit.sh --time=01:00:00 --export=ALL,TAG=smoke,HOURS=0.3,ARGS="--num-envs 2 --rollout-steps 16 --updates 2 --eval-every 1 --eval-episodes 2" rl/act_residual/train.sbatch
```

**4. Train.** Each run gets its own `TAG`. A job stops cleanly after `HOURS` (default 10.5) of training.
Resubmitting the same `TAG` continues from `latest.pt`.
```bash
burst/submit.sh --export=ALL,TAG=orig rl/act_residual/train.sbatch                                  # Mudit's reward
burst/submit.sh --export=ALL,TAG=boot,ARGS="--bootstrap-timeouts" rl/act_residual/train.sbatch
burst/submit.sh --export=ALL,TAG=wrong1,ARGS="--wrong-penalty 1" rl/act_residual/train.sbatch
```
Output goes to `$RLFT_ROOT/runs/act_residual/<TAG>/`:
* `train.jsonl`: one line per PPO update.
* `eval_summary.jsonl`: the same 10 episodes every 10 updates.
* `episodes.jsonl`, `decisions.jsonl`, `events.jsonl`.
* `latest.pt`, `residual_update*.pt`, `residual_final.pt`.

**5. Evaluate each residual on the same 240 episodes, then compare:**
```bash
burst/submit.sh --array=0-3 --export=ALL,NAME=act120k_orig,RESIDUAL=$RLFT_ROOT/runs/act_residual/orig/residual_final.pt rl/act_residual/eval.sbatch
$RLFT_ROOT/.venv/bin/python $PROJ/rl/act_residual/evaluate.py compare $RLFT_ROOT/runs/color_eval act120k act120k_orig
$RLFT_ROOT/.venv/bin/python $PROJ/diverse/eval_colored.py summary $RLFT_ROOT/runs/color_eval   # SUMMARY.md, all policies
```
`compare` uses only the episodes both policies ran. It prints both success rates, how many episodes only one of
them solved, and an exact McNemar p-value. With 240 paired episodes, differences of a few points are usually not
significant.

## Reward options (`train.py`, all off by default = Mudit's reward)

| Flag | Term |
|---|---|
| `--progress-reward c` | shaping weight c in c (γ φ' − φ), default 2.0 (0 = sparse) |
| `--wrong-penalty p` | − p when the episode ends in a wrong-order stack |
| `--time-penalty k` | − k every decision |
| `--milestone m` | + m when φ first reaches 0.4 (prompted cube lifted) and again at 0.9 (carried over the bottom cube); not potential-based |
| `--bootstrap-timeouts` | the 2500-step timeout counts as a truncation: keep γ φ' and bootstrap V(s′). The original sets both to 0, as if the timeout were a real end state. |

Compare runs on success (step 5), not on reward: each reward option changes the reward scale.

## Inference-time options (`evaluate.py run`, no retraining)

ACT-120k alone stacks 5% of the `id` episodes. In the training logs, the pads reach the cube with almost no force.
The likely cause: this env executes the gripper target as at most 0.12 per control step past the measured closure
(0 = open, 1 = closed). A target near the closure the fingers stalled at, which an L1-trained ACT tends to predict,
therefore squeezes with almost no force. These options change only how the frozen checkpoint is executed:

| Flag | Effect |
|---|---|
| `--replan R` | execute R chunk rows per ACT call (default 5; the chunk has 10) |
| `--ensemble [--ensemble-m m]` | temporal ensembling (ACT paper): call ACT every row, execute the exp(−m·i)-weighted mean of every stored chunk's prediction for that row, i = 0 oldest; m = 0.01; implies `--replan 1` |
| `--gripper-close T [--gripper-open U]` | latch the gripper fully closed (1.0) once ACT's target reaches T, release when it drops below U (default T/2) |

Every result row now also records per-episode grip diagnostics (`color_env.DIAG_KEYS`): the largest gripper target
sent, the largest target sent while the pad pushes on something, measured closure, pad force, cube lift and contact
steps. `evaluate.py grip OUT names...` tables them with success, stacked and lifted ≥ 2 cm.

```bash
bash rl/act_residual/inference_sweep.sh           # 9 variants x 2 shards (diag, replan 1/2/10, ensemble, gripper latch 0.3/0.5/0.7, ensemble + latch)
bash rl/act_residual/inference_sweep.sh report    # grip table + paired McNemar of each variant vs act120k
```

`act120k_diag` uses the same settings as `act120k`, so its success should match closely: same seeds, and
deterministic ACT inference. Simulation on the GPU can still flip a few episodes, because the shards group the
episodes differently. A large gap would mean the new code changed behavior.

## Notes

* This env executes targets through OCBench's own per-step joint-delta limit (the upstream adapter, as on
  `ma9911`). The π0.5 runs use `rl/color_env.py`, which sends targets to the actuators directly. Keep this in mind
  before comparing the ACT and π0.5 `id` rows directly.
* Tested locally on the real MJWarp env with a stand-in for ACT: training, resume, reward terms, evaluation and
  compare. Not tested: the real checkpoint (`fetch_act120k.sh` does the load test on Burst) and throughput on an
  A100.

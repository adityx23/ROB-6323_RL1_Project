# π0.5 + RL (branch Pi0.5_AP)

π0.5 fine-tuned on the 1k diverse colored-stacking demos (`diverse/pi05_diverse.py`, `diverse/train_diverse.sbatch`), then RL on top of it.
All numbers: 816-episode color eval (`diverse/eval_colored.py` plan, run in-process by `rl/eval_full.py`).

| Method | Script | Success |
|---|---|---|
| base π0.5 (ckpt 14999) | `rl/eval_full.sbatch` | 50.2% |
| DSRL (RL on the flow-noise input; base weights frozen) | `rl/dsrl.py` | 64.5-70.6% (5 ckpts) |
| DSRL distilled into the weights | `rl/awbc.py --teacher-dsrl` | 63.0% |
| Flow-GRPO / PPO | `rl/pg.py` | 52.8% |
| AWBC (success / advantage-weighted fine-tuning) | `rl/awbc.py` | 49.1% |
| GRPO / PPO on the DSRL noise actor | `rl/pg_noise.py` | flat (~53-58% in training) |
| test-time hindsight self-improvement (per task) | `rl/awbc.py --pair --hindsight`, `rl/tt_hsi.sbatch` | ~+10 pts over the base's per-task rate, below DSRL |

- Training jobs: `rl/train_rl.sbatch` (`ALGO=grpo|ppo|awbc|dsrl|ngrpo|nppo`), smoke tests `rl/smoke*.sbatch`, `rl/test_foundation.*`.
- Evals: `rl/eval_full.sbatch` (`POLICY=`, `DSRL=` or `PARAMS=`; `EXTRA="--eval-seed k"` for fresh seed sets, `--noise-scale`).
- Final eval batch: `rl/queue_final.sh`. `rl/claim.sh` lets duplicate submissions run once, so give every job a unique `--job-name`.
- Checkpoints + DSRL actors: private HF repo `adityx23/pi05-ocb-stack-diverse` (`diverse/upload_ckpts*.py`).
# ACT + RL (branch ACT_AP)

ACT trained from scratch on the 1k diverse demos with LeRobot (`diverse/bc_train.py`, `diverse/train_bc.sbatch`; `bc_serve.py` serves it to the websocket eval), then the same RL methods as on π0.5 with matched settings.
`rl/bc_policy.BCPolicy` wraps both ACT and Diffusion Policy for RL (batched sampling, features, noise-input sampling for DSRL, DDIM chain log-probs for DPPO, outcome conditioning for CFGRL).

| Method | Script (`rl/train_bc_rl.sbatch ALGO=`) |
|---|---|
| residual off-policy RL (TD3 residual on the executed rows) | `residual_rl.py` (`residual`) |
| V-GPS (IQL chunk critic, best-of-N) / PA-RL (critic-guided distillation) | `critic_rl.py` (`vgps`, `parl`) |
| DSRL (actor over the base's input noise / CVAE latent) | `dsrl_bc.py` (`dsrl`) |
| filtered self-imitation (+ hindsight relabeling of wrong-order stacks) | `selfimit_bc.py` (`sil`, `ARGS=--hindsight`) |
| DPPO (DP) / residual PPO (ACT) | `ppo_bc.py` (`dppo`, `rppo`) |
| outcome-conditioned guidance (CFGRL) | `cfg_bc.py` (`cfg`) |
| full 816-episode eval | `eval_bc_full.py` (`eval`, `EVAL_ARGS="--base ... [--dsrl/--critic/--residual/--rppo ...] [--eval-seed k]"`) |

Results (816 episodes): base ACT (175k steps) 9.6%; residual RL 1.1%, V-GPS 7.2%, PA-RL 9.1%; outcome guidance falls from 16% to ~5% in training (64-episode checks); DSRL on ACT queued.

Queue scripts: `rl/queue_bc_round2.sh`, `rl/queue_final.sh`; smoke tests `rl/smoke_bc2.*`, `rl/smoke_bc3.*`; open-loop check `diverse/diag/openloop.*`.
# Diffusion Policy + RL (branch DP_AP)

Diffusion Policy trained from scratch on the 1k diverse demos with LeRobot (`diverse/bc_train.py`, `diverse/train_bc.sbatch`; `bc_serve.py` serves it to the websocket eval), then the same RL methods as on π0.5 with matched settings.
`rl/bc_policy.BCPolicy` wraps both ACT and Diffusion Policy for RL (batched sampling, features, noise-input sampling for DSRL, DDIM chain log-probs for DPPO, outcome conditioning for CFGRL).

| Method | Script (`rl/train_bc_rl.sbatch ALGO=`) |
|---|---|
| residual off-policy RL (TD3 residual on the executed rows) | `residual_rl.py` (`residual`) |
| V-GPS (IQL chunk critic, best-of-N) / PA-RL (critic-guided distillation) | `critic_rl.py` (`vgps`, `parl`) |
| DSRL (actor over the base's input noise / CVAE latent) | `dsrl_bc.py` (`dsrl`) |
| filtered self-imitation (+ hindsight relabeling of wrong-order stacks) | `selfimit_bc.py` (`sil`, `ARGS=--hindsight`) |
| DPPO (DP) / residual PPO (ACT) | `ppo_bc.py` (`dppo`, `rppo`) |
| outcome-conditioned guidance (CFGRL) | `cfg_bc.py` (`cfg`) |
| full 816-episode eval | `eval_bc_full.py` (`eval`, `EVAL_ARGS="--base ... [--dsrl/--critic/--residual/--rppo ...] [--eval-seed k]"`) |

Results (816 episodes): base DP 2.3%; residual RL, V-GPS, PA-RL, DSRL and self-imitation all stay at 0-5% in 64-episode training checks (the base succeeds too rarely to learn from); full DSRL eval queued.

Queue scripts: `rl/queue_bc_round2.sh`, `rl/queue_final.sh`; smoke tests `rl/smoke_bc2.*`, `rl/smoke_bc3.*`; open-loop check `diverse/diag/openloop.*`.
# State-based flow policy from scratch + DSRL (branch StatePolicy_AP)

A policy trained from scratch on the same 1k demos, without images: 19-d proprio + poses of the prompted top / bottom cubes
(the prompt resolves which cube is which, so there is no visual / color grounding) -> 10-row action chunk by flow matching
(5 rows executed, arm as deltas, gripper absolute, the ACT/DP action units). Purpose: a competent from-scratch base, to
test whether DSRL's gain on π0.5 comes from base competence or from pretraining. Privileged state: report separately from
the vision policies.

| File | What |
|---|---|
| `rl/state_data.py` | dataset from the raw regen-diverse parts (every control step of the 1000 exported demos; checked equal to the LeRobot export at the 10 fps frames) |
| `rl/state_train.py` | flow-matching training (MLP 4x1024, EMA, 3% demos held out) |
| `rl/state_policy.py` | `StatePolicy` with the `BCPolicy` interface (`BCPolicy(run_dir)` dispatches on `state_policy.json`), so `dsrl_bc.py` and `eval_bc_full.py` run unchanged |
| `rl/state.sbatch`, `rl/queue_state.sh` | data -> smoke -> train -> evals + DSRL -> evals, chained with Slurm dependencies |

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

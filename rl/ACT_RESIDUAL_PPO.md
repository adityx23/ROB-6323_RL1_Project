# PPO residual over ACT-120k

This setup keeps `runs/upstream/runs/act_diverse_120k` frozen and learns a small PPO policy that adds bounded offsets to ACT's absolute joint-target actions. The residual actor sees the pooled 512D output of ACT's frozen observation encoder, the 19D proprioceptive state, and the first 7D target in the ACT action chunk. Thus it receives both front and wrist camera information through ACT's own representation, as well as state and the base action.

At each policy decision, ACT predicts a 10-row chunk. The same 7D residual is added to the first five rows, matching the environment's five-row replanning interval. The default limits are ±0.05 for each of the six arm targets and gripper target. The simulator progress potential shapes the reward alongside sparse correct-stack success. The actor receives no simulator ground-truth block coordinates.

## Files

- `act_residual_ppo.py`: frozen ACT inference wrapper, PPO actor-critic and update helper.
- `train_act_residual_ppo.py`: online PPO rollouts, event/reward logging, periodic checkpoints, and periodic residual evaluation.
- `train_act_residual_ppo.sbatch`: three hours of PPO updates on one A100, with regular evaluation overhead covered by a four-hour allocation; it is prepared but not submitted.
- `evaluate_act_residual_ppo.py`: paired-seed base versus residual evaluation on trained ordered pairs.
- `evaluate_act_residual_ppo.sbatch`: evaluation job template.

Training writes to `runs/rl/act120k_residual_ppo/JOB_ID/`: `latest.pt` after each PPO update, `residual_final.pt`, numbered snapshots every five updates, `train.jsonl`, `episodes.jsonl`, `decisions.jsonl`, and `events.jsonl`. Every ten PPO updates it evaluates the deterministic residual on the same ten randomly initialized trained-pair episodes and appends per-episode results to `eval_episodes.jsonl` and success/stacking/progress summaries to `eval_summary.jsonl`. Reusing the seeds and pair assignments makes success-rate changes easier to compare across checkpoints. These in-training evaluations do not generate videos. The separate 100-episode paired evaluation writes results and videos under `runs/rl/act120k_residual_eval/JOB_ID/`.

## Commands

From the project root, submit training only when ready:

```bash
sbatch rl/train_act_residual_ppo.sbatch
```

Then evaluate a checkpoint:

```bash
sbatch rl/evaluate_act_residual_ppo.sbatch /scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/runs/rl/act120k_residual_ppo/JOB_ID/residual_final.pt
```

The evaluation uses 100 randomized initial conditions, evenly sampled from the trained ordered color pairs, and runs the base and residual policies on the same seeds and pair assignments.

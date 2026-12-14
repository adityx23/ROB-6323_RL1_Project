# Diffusion Steering and Reverse Curriculum on pi0.5

Experiments on reinforcement learning-based adaptation of a
vision-language-action policy for OCBench cube stacking.

## Implementation

- Public OpenPI integration
- Diffusion Steering via Reinforcement Learning (DSRL)
- Paired evaluation across seen and OOD instructions
- Trajectory collection and restart feasibility experiments
- Teacher-assisted reverse curriculum training
- Matched standard DSRL continuation training
- Slurm batch execution

## Baseline evaluation

100 matched evaluation scenes using the team's pretrained
pi0.5 and DSRL checkpoints.

| Split | Episodes | Frozen pi0.5 | DSRL | Gain |
|---|---:|---:|---:|---:|
| Seen | 60 | 61.67% | 80% | +18.33 pp |
| Swapped | 20 | 60% | 70% | +10 pp |
| Never seen | 20 | 45% | 65% | +20 pp |
| Overall | 100 | 58% | 75% | +17 pp |

DSRL recovered 24 baseline failures and lost 7 baseline
successes, yielding a 29.3% relative improvement.

## Reverse curriculum for DSRL continuation

Both training conditions initialize from the same pretrained
DSRL actor and critic with a frozen pi0.5 backbone.

The curriculum progressively reduces teacher assistance.

1. Placement
2. Transport
3. Approach
4. Independent execution

Only student transitions enter the replay buffer.
Evaluation is performed without teacher assistance.

## DSRL hyperparameter sweep

We evaluated the effect of KL regularization during continued
DSRL training using 5,000 student decisions per configuration.

| Configuration | Overall | OOD |
|---|---:|---:|
| Frozen pi0.5 | 58% | 52.5% |
| Original DSRL | 75% | 67.5% |
| DSRL beta = 0.01 | 78% | 75% |
| DSRL beta = 0.05 | 64% | 62.5% |
| DSRL beta = 0.10 | 63% | 60% |
| DSRL + curriculum beta = 0.05 | 65% | 60% |

## Action expert fine-tuning and reverse curriculum

We independently fine-tuned the pi0.5 flow-matching action
expert while keeping the vision-language backbone frozen.

The reverse curriculum progressively reduces teacher assistance
across placement, transport, approach and independent execution.

Both training conditions use 100 episodes and 200 gradient
updates. Fine-tuning uses successful student trajectories.
The optimized DSRL actor is applied separately during combined
evaluation.

### Results

| Method | Seen | OOD | Overall |
|---|---:|---:|---:|
| Frozen pi0.5 | 61.67% | 52.5% | 58% |
| Optimized DSRL | 80.00% | 75% | 78% |
| Standard fine-tuning | 51.67% | 47.5% | 50% |
| Reverse curriculum | 58.33% | 40% | 51% |
| Standard + DSRL | 78.33% | 72.5% | 76% |
| **Reverse curriculum + DSRL** | **83.33%** | **77.5%** | **81%** |

All methods were evaluated on 100 matched scenes comprising
60 seen, 20 swapped-order and 20 never-seen configurations.

### Statistical analysis

Paired comparisons use the two-sided exact McNemar test.

| Comparison | Gain (pp) | p-value |
|---|---:|---:|
| Frozen VLA to RC + DSRL | +23 | 0.000294 |
| Optimized DSRL to RC + DSRL | +3 | 0.677639 |
| Standard to RC | +1 | 1.000000 |
| Standard + DSRL to RC + DSRL | +5 | 0.424356 |

The combined approach achieved the highest observed success
rate. The incremental benefit of reverse curriculum over
optimized DSRL remains statistically inconclusive.

These experiments use a single training seed and a shared
evaluation set used during hyperparameter selection.

## Additional implementation files

| File | Purpose |
|---|---|
| `rl/expert_full.py` | Action expert training and evaluation |
| `rl/expert_pilot.py` | Curriculum pilot experiments |
| `rl/test_expert_update.py` | Gradient and inference tests |
| `eval_b001.py` | Beta 0.01 evaluation |
| `eval_b010.py` | Beta 0.10 evaluation |
| `results/` | Training metrics and evaluation summaries |
| `results/matched_100_scenes.json` | Paired episode outcomes |


## Dependencies

This implementation extends the Pi0.5_AP branch and reuses
the team's DSRL and pi0.5 policy implementations.

Public OpenPI and OCBench run in separate Python environments.

Slurm scripts contain NYU HPC-specific paths and account
settings. Model weights and environments are excluded.

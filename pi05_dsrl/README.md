# Diffusion Steering and Reverse Curriculum on pi0.5

Experiments on reinforcement learning-based adaptation of a
frozen vision-language-action policy for OCBench cube stacking.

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

## Reverse curriculum

Both training conditions initialize from the same pretrained
DSRL actor and critic with a frozen pi0.5 backbone.

The curriculum progressively reduces teacher assistance.

1. Placement
2. Transport
3. Approach
4. Independent execution

Only student transitions enter the replay buffer.
Evaluation is performed without teacher assistance.

Curriculum training and evaluation are currently experimental.

## Dependencies

This implementation extends the Pi0.5_AP branch and reuses
the team's DSRL and pi0.5 policy implementations.

Public OpenPI and OCBench run in separate Python environments.

Slurm scripts contain NYU HPC-specific paths and account
settings. Model weights and environments are excluded.

# Flow Matching and Diffusion Steering

## Objective

Train a lightweight transformer flow-matching policy for
goal-conditioned OCBench cube stacking and investigate
reinforcement learning over its initial noise distribution.

## Dataset

- Hugging Face dataset `adityx23/ocb-stack-diverse-1k`
- Revision `aecfa023fb68cb0643229ebbb7bb559f76508e8f`
- 1,000 demonstrations and 291,872 frames
- 898 training episodes and 102 validation episodes
- Front and wrist RGB observations
- 19-dimensional robot state
- 30-step action chunks with seven action dimensions

## Base policy

Approximately 2.09 million trainable parameters.
Trained on one NVIDIA A100 40 GB GPU.

| Training budget | Best validation loss | Evaluated stacking success |
|---|---:|---:|
| 20k steps | 0.1478 | 0/100 |
| 100k steps | 0.1330 | 0/100 |

The 20k evaluation used the best checkpoint at step 18,900.
The 100k evaluation used the final checkpoint.
Both recorded zero correct cube lifts.

## Diffusion steering

The base policy is frozen. A SAC agent controls its
210-dimensional initial noise vector.

The steering agent uses privileged simulator information.
Dense rewards measure approach, contact, lifting, transport
and correctly ordered stacking.

Policy, reward, SAC and simulator integration tests passed.
End-to-end steering performance remains under evaluation.

## Setup

Python 3.11.14. See environment.txt for installed versions.
PyTorch was installed from the CUDA 12.8 wheel index.

Run scripts from this directory. Set PROJ to this directory
and WORK to /scratch/$USER/ocb-fm.

Place the raw dataset under $WORK/data/raw and copy
split.json to $WORK/data/split.json before preprocessing.

Create ~/ocb-logs before submitting Slurm jobs.
Override the Slurm account with -A as appropriate.
Review machine-specific paths before running elsewhere.

Model weights and datasets are distributed separately.

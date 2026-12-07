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

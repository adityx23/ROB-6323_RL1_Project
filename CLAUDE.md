# CLAUDE.md

Notes for coding agents working in this repo.
- Setup and run steps on the clusters: [AGENTS.md](AGENTS.md).
- How the pieces fit together: [ARCHITECTURE.md](ARCHITECTURE.md).
- RL steps: [rl/README.md](rl/README.md) and [rl/act_residual/README.md](rl/act_residual/README.md).

## Rules

- **Don't merge other branches.** Other branches (e.g. `origin/ma9911`, `origin/main`) are for comparison only. Code
  taken from them is copied in with a provenance note, as `rl/act_residual/` does.
- **Commit and push only when asked.** Work happens on the local branch `public-deps`.
- **No heavy installs on the Windows laptop** (LeRobot, the full uv venv) without asking first. Real runs go on NYU
  Burst / Torch through Slurm.
- **Line endings.** The laptop has `core.autocrlf=true`, so many working-tree files (including `*.sbatch`, `*.sh`
  and the files in the `external/lair-openpi` and `external/ocbench` submodules) are CRLF on disk. Never copy the
  working tree to Linux as it is: CRLF breaks bash scripts and makes `git apply` of
  `external/patches/openpi-lair-compat.patch` fail in `torch-setup/prepare_deps.sh`. Export LF copies instead:
  - this repo: `git -c core.autocrlf=false checkout-index -a --prefix=<dir>/`;
  - each submodule: the same command, and keep its `.git`.
  Keep the exec bits: `burst/submit.sh`, `submit.sh` and `torch-setup/*.sh` are mode 100755 in git.
- **Nothing heavy on login nodes**, and never hold a GPU for CPU-only work.
- **Edit the `rlft-bench` venv only through the lockfile:** `uv sync --frozen`. No `uv lock`, no `pip install`.

## Testing locally (Windows)

- No GPU cluster here. The env code (MJWarp on CPU) was tested with a throwaway venv:
  `C:/Users/MEGANC~1/AppData/Local/Temp/claude/s/<session>/scratchpad/simenv` (session scratchpad, may be gone).
  If it is gone, ask before rebuilding it.
- Policies were replaced by stand-ins (dummy π0.5, fake ACT), so real-checkpoint throughput is untested.
- Windows has no `signal.SIGUSR1`. Tests patch `signal.SIGUSR1 = signal.SIGTERM`; don't change the code for this.
- In Git Bash, `grep` may hide `\r`. To count CR bytes use `tr -dc '\r' < f | wc -c`.

## Running on NYU Burst

Reach Burst from the Torch login: `ssh <netid>@torch.hpc.nyu.edu`, then `ssh burst`.

1. `source config.sh`, then `export ACCOUNT=<course account from sacctmgr>`.
2. Submit every job with `burst/submit.sh [sbatch opts] <script.sbatch>`. It strips Torch's
   account/partition/gres lines and uses:
   - GPU partition `c12m85-a100-1` (1x A100 40 GB);
   - CPU partition `n2c48m24`.
3. Run the one-time setup `burst/setup.sbatch`. Its log must end with `PASS: imports`.
4. Fetch the ACT checkpoint: `bash rl/act_residual/fetch_act120k.sh`.
5. Training jobs resume when you resubmit the same command. Evaluation shards (`--array=0-3`) skip episodes
   that are already done.
6. `/scratch` on Burst is temporary. Copy `runs/color_eval`, `runs/color_rl` and `runs/act_residual` off it.

## Status (2026-12-08)

- **Deadline:** the project is due Wed 2026-12-09. The user wants results by 8 PM.
- **Uncommitted work:** all of it is staged on `public-deps`. That covers:
  - public-deps stand-ins;
  - `burst/`;
  - the color RL methods (`rl/color_*`, DSRL `kl` mode, reward options);
  - `rl/act_residual/` (Mudit's residual PPO on ACT-120k, ported from `origin/ma9911`, with resume and reward
    options).
- **Target is Burst only.** The earlier idea of a zip for another computer is dropped.
- **Transfer:** use an LF bundle built as in "Line endings" above (`checkout-index`, submodule `.git` kept,
  100755 modes). It is not built yet. Don't tar or zip the working tree.
- **Time-boxed plan.** With the 8 PM deadline, skip the separate smoke tests: submit the main runs right after
  setup, then check their logs after about 30 minutes.

  | Stage | Hours |
  |---|---|
  | Setup | ~1 |
  | Training: DSRL `--time ~9h`; ACT residual `HOURS≈7.5`, `--time ~9h` | ~9 |
  | Evals (4 shards) | ~2–4 |
  | Buffer | ~4 |

  - Chain the stages with `burst/submit.sh --parsable --dependency=afterany:<id>`. `burst/submit.sh` passes
    sbatch options through.
  - Submit the training runs first: the course's GPU quota is unknown, and earlier submissions start first.
  - Core runs: DSRL `dense05` and `sparse`; ACT residual `orig` and `wrong1`. Optional: ACT `boot`, DSRL `wrong1`.
- **Being stopped by the time limit is safe:**
  - DSRL `color_rl.py train` writes `policy_latest.pkl` and `resume.pkl` every `--save-every 2` iterations.
  - ACT `train.py` stops cleanly on USR1, 15 min before the limit, and writes `residual_final.pt`.
  - Evals skip finished episodes. The color eval has an 8 h limit and the ACT eval 4 h.
- **Open issue on `ma9911`:** `overnight/act_serve.py` `CLIENT_KEYS` has only `ocbs`, so Mudit's own ACT eval fails
  for bench `diverse`. Our `rl/act_residual/evaluate.py` doesn't use it.

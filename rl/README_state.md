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

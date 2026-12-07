"""Upload the diverse-set pi0.5 checkpoints (weights only) and the DSRL noise actors to one private HF model repo.

Layout: <step>/params (orbax, EMA weights) + <step>/assets (quantile norm stats) for each pi0.5 step, and
rl/<run>/<file>.pkl for the DSRL actors (dsrl.py pickles: iter, actor, critic; load with rl/eval_full.py --dsrl).
Hard-link staging + upload_large_folder (resumable: rerun to continue). Token: HF_TOKEN (set by the sbatch).

    python upload_ckpts_hf.py [--repo adityx23/pi05-ocb-stack-diverse] [--dry-run]
"""

import argparse
import os
import pathlib
import shutil

R = pathlib.Path(os.environ["RLFT_ROOT"])
CK = R / "runs/diverse/checkpoints/pi05_ocbdiv1k/run"
RL = R / "runs/rl"
STAGE = R / "runs/diverse/hf_ckpt_stage"
STEPS = ["5000", "10000", "14999"]
ACTORS = {  # repo path -> local file
    "rl/dsrl_v2/iter_59_final.pkl": "v2_dsrl/ckpt/latest.pkl",
    "rl/dsrl_v2/iter_44_best.pkl": "v2_dsrl/ckpt/best.pkl",
    "rl/dsrl_v3_b005_s0/iter_149.pkl": "v3_dsrl_b005_s0/ckpt/iter_149.pkl",
    "rl/dsrl_v3_b005_s0/iter_119_best.pkl": "v3_dsrl_b005_s0/ckpt/iter_119.pkl",
    "rl/dsrl_v3_b005_s1/iter_149.pkl": "v3_dsrl_b005_s1/ckpt/iter_149.pkl",
    "rl/dsrl_v3_b005_s1/iter_99_best.pkl": "v3_dsrl_b005_s1/ckpt/iter_99_best.pkl",
}

README = """---
license: gemma
base_model: physical-intelligence/pi05_base
tags: [robotics, pi0.5, openpi, ocbench, manipulation, reinforcement-learning]
---
# pi0.5 OCBench colored cube stacking (diverse 1k set) + DSRL actors

pi0.5 (openpi / lair-openpi, JAX) fully fine-tuned from `pi05_base` on the 1000-demo diverse colored set
[adityx23/ocb-stack-diverse-1k](https://huggingface.co/datasets/adityx23/ocb-stack-diverse-1k): OCBench
`block-double-task2`, 5 cube colors with stacking rules, prompts "stack the {{top}} cube on top of the {{bottom}} cube".

| | |
|---|---|
| Model | pi0.5, action horizon 30, train-time RTC (delay ~ U[0, 15)), continuous state, front + wrist 128x128 |
| Training | 1x H200, batch 64, 15k steps, AdamW peak 5e-5 cosine to 5e-6, grad clip 1.0, EMA 0.999 |
| Steps | {steps} (folders `<step>/params` = EMA weights, `<step>/assets` = norm stats; no optimizer state) |
| Color eval (816 episodes, 2500-step limit) | 5000: 32.1%, 10000: 48.4%, 14999: 51.8% |

## DSRL actors (`rl/`)

Diffusion-steering RL on the frozen step-14999 policy: a small Gaussian actor over the (30 x 7) initial flow
noise, KL-regularized to N(0, I). Pickles from `rl/dsrl.py` (keys iter, actor, critic). `dsrl_v2`: 60
iterations, 816-episode eval 65.3% (final) vs 50.2% base. `dsrl_v3_*`: 150 iterations, beta_kl 0.05, two seeds.
"""


def stage():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for s in STEPS:
        for sub in ("params", "assets"):
            src = CK / s / sub
            assert src.is_dir(), f"missing {src}"
            shutil.copytree(src, STAGE / s / sub, copy_function=os.link)
    for dst, src in ACTORS.items():
        assert (RL / src).is_file(), f"missing {RL / src}"
        (STAGE / dst).parent.mkdir(parents=True, exist_ok=True)
        os.link(RL / src, STAGE / dst)
    (STAGE / "README.md").write_text(README.format(steps=", ".join(STEPS)))
    n = sum(1 for p in STAGE.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file())
    print(f"staged {n} files, {size / 1e9:.1f} GB in {STAGE}", flush=True)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="adityx23/pi05-ocb-stack-diverse")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    n = stage()
    if a.dry_run:
        raise SystemExit(0)
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
    api.upload_large_folder(repo_id=a.repo, repo_type="model", folder_path=str(STAGE), num_workers=8)
    files = [f for f in api.list_repo_files(a.repo) if f != ".gitattributes"]
    print(f"remote {len(files)} files (staged {n}) in https://huggingface.co/{a.repo}", flush=True)
    assert len(files) >= n, "remote is missing files: rerun to resume"
    shutil.rmtree(STAGE)

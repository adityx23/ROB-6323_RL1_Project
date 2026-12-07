import sys, numpy as np, torch
sys.path.insert(0, "/home/aap9348/ROB-6323_RL1_Project/rl"); sys.path.insert(0, "/home/aap9348/ROB-6323_RL1_Project/diverse")
from bc_policy import BCPolicy
from bc_train import REPO, IMAGES
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
run = sys.argv[1]
pol = BCPolicy(run, device="cuda")
ds = LeRobotDataset(REPO, delta_timestamps={"action": [i / 10 for i in range(pol.T)]})
print("fps", ds.fps, "n", len(ds), "img", ds[0][IMAGES[0]].shape, ds.meta.features[IMAGES[0]].get("shape"))
idx = np.random.default_rng(0).choice(len(ds), 256, replace=False)
errs, zero = [], []
for i in idx:
    s = ds[int(i)]
    obs = {"observation/front": (s[IMAGES[0]].permute(1,2,0).numpy()*255).round().astype(np.uint8),
           "observation/wrist": (s[IMAGES[1]].permute(1,2,0).numpy()*255).round().astype(np.uint8),
           "observation/state": s["observation.state"].numpy(), "prompt": s["task"]}
    b = pol.prep([obs])
    pred = pol.sample(b, 1)[0, 0].cpu().numpy()
    gt = s["action"].numpy().copy(); gt[:, :6] -= s["observation.state"].numpy()[:6]
    errs.append(np.abs(pred[:5] - gt[:5]).mean(0)); zero.append(np.abs(gt[:5]).mean(0))
print("pred L1 first5 rows per dim", np.round(np.mean(errs, 0), 4))
print("|gt| (zero-predictor)       ", np.round(np.mean(zero, 0), 4))

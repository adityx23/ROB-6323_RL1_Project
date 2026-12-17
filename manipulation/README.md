# UR5e manipulation with ACT and residual PPO

This project contains MuJoCo pick-and-place and puck-launch experiments. ACT predicts seven-dimensional position commands from three RGB views and robot state. Residual PPO adds joint corrections to a frozen ACT policy. The simulator uses a UR5e and Robotiq 2F-85 gripper from MuJoCo Menagerie.

## Layout

- `sim/` contains scene construction, position control, demonstration collection, ACT and PPO training, evaluation, and diagnostics.
- `assets/` contains robot definitions, meshes, licenses, and the table texture.
- `references/act_vendor/` contains the adapted ACT source and upstream licenses.
- `datasets/act_hdf5_aligned/` contains the six pick-and-place demonstrations. `act_hdf5_corners_v2/` contains the eight corner demonstrations and `act_hdf5_v3/` combines both sets.
- `datasets/puck_launch_act_v1/` contains the three puck demonstrations at center and ±22 cm.
- `datasets/pick_place_v1/` and `pick_place_corners_v2/` contain source recordings for conversion and reference diagnostics. `act_hdf5/` is the historical six-demo format used by the original loss-fix baseline.
- `configs/` records selected training settings. `tools/render_dataset_videos.py` exports synchronized front, side and wrist views from the HDF5 files.

## Setup

Run commands from this directory. Python 3.10 was used for the experiments.

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows CMD or `source .venv/bin/activate` on Linux/macOS. Install a PyTorch build appropriate for your machine. For the CUDA 12.1 build used in the Windows experiments, run the following before installing the remaining requirements.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For CPU use, install the corresponding CPU PyTorch wheels and use `--device cpu` where supported. Rendering requires a working MuJoCo graphics backend.

## Train ACT

```bash
python -m sim.train_act --dataset-dir datasets/act_hdf5_aligned --output-dir checkpoints/pick_place_act --epochs 100 --batch-size 4 --checkpoint-every 20 --previous-gripper-observation --save-optimizer
python -m sim.train_act --dataset-dir datasets/puck_launch_act_v1 --output-dir checkpoints/puck_act --epochs 100 --batch-size 4 --checkpoint-every 20 --previous-gripper-observation --save-optimizer --eval-puck
```

The aligned loader uses three 128×128 RGB images and seven state values. Actions contain six joint position targets and a binary gripper command. The gripper observation can use the previous command. Consult the dataset manifests for timing and the recorded configurations for historical runs. Each full epoch visits all training frames once in shuffled order when `--steps-per-epoch 0` is used.

## Evaluate and train residuals

```bash
python -m sim.evaluate_act --checkpoint checkpoints/pick_place_act/policy_epoch_100.pt --case red_center_to_red --episodes 5 --device cpu
python -m sim.evaluate_puck_act --checkpoint checkpoints/puck_act/policy_epoch_100.pt --device cpu
python -m sim.train_residual_ppo --help
python -m sim.train_puck_residual_ppo_v2 --help
```

Pass a locally trained ACT checkpoint to the residual trainer using its `--help` options. Model checkpoints and rollout videos are intentionally excluded. The training scripts save checkpoints and evaluation outputs to local directories. Some inference variants use temporal ensembling for joints and gripper lookahead; the strategy is configurable in the evaluation scripts.

## Demonstration videos

The dataset video folders contain synchronized front, side and wrist views. To regenerate the aligned pick-and-place or puck videos from the stored frames, run the following.

```bash
python tools/render_dataset_videos.py --dataset act_hdf5_aligned
python tools/render_dataset_videos.py --dataset puck_launch_act_v1
```

The robot asset attribution is in `assets/mujoco_menagerie/ATTRIBUTION.md`. The ACT license and adaptation notes are in `references/act_vendor/`.

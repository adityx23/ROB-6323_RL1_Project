# ACT source and UR5e adaptation

This directory vendors the ACT implementation by Tony Z. Zhao et al. from
`https://github.com/tonyzhaozh/act`, upstream revision
`742c753c0d4a5d87076c8f69e5628c79a8cc5488`. The upstream MIT license is
included as `LICENSE`.

The original ACT model used several fixed 14-dimensional projections for the
ALOHA bimanual robot. `detr/models/detr_vae.py` uses `args.state_dim` instead,
allowing this project to train with seven-dimensional state and action vectors
(six UR5e joint angles/targets plus one gripper value). The visual ACT
architecture is otherwise preserved. `detr/models/backbone.py` uses the
current torchvision `weights` argument and can start from scratch or load
ImageNet ResNet-18 weights.

The project-specific HDF5 loader, training loop, and position-controller
adapter live in `sim/train_act.py` and `sim/act_adapter.py`; the upstream
ALOHA evaluation environments are not used.

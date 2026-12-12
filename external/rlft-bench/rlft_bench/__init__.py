"""rlft_bench: public stand-in for the private adityx23/rlft-bench, built on OCBench (seohongpark/ocbench).

Only the API that ROB-6323_RL1_Project imports is provided:

    rlft_bench.envs.ocbench_adapter   OCBenchAdapter (batched MJWarp env, absolute joint-target stepping, rendering)
    rlft_bench.data.ocb_import        load_ocb (regenerated OCBench .npz parts -> per-episode dicts)
    rlft_bench.data.episodes          PROPRIO_DIM
    rlft_bench.data.regenerate        GenKnobs, generate, _scale_box
    rlft_bench.actions.spaces         OCB_JOINT_SCALE, JointSpace, relabel_episode_abs
    rlft_bench.third_party.ocbench_streaming_data   OCBench's streaming collector + HOOKS
    scripts/gen_data.py               `regen` and `download` sub-commands

rlft-bench's own Hydra training stack (scripts/train_base.py, scripts/train_rl.py, tests/) is NOT reproduced.
"""

__version__ = "0.1.0+public"

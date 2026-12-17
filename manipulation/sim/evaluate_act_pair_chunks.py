"""Evaluate old and aligned ACT epoch-60 checkpoints with full chunk logs."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("red_center_to_red", 0.0, 0.0),
    ("red_plus_y_to_red", 0.0, 0.18),
    ("red_minus_y_to_red", 0.0, -0.18),
    ("blue_center_to_blue", 0.0, 0.0),
    ("blue_plus_y_to_blue", 0.0, 0.18),
    ("blue_minus_y_to_blue", 0.0, -0.18),
)
CHECKPOINTS = {
    "working_lossfix_epoch060": ROOT / "checkpoints/act_ur5e_bs4_100ep_lossfix_ensemble/policy_epoch_060.pt",
    "aligned_epoch060": ROOT / "checkpoints/act_aligned6_100ep_diagnostic_restart/policy_epoch_060.pt",
}

def main():
    base = ROOT / "outputs/evaluations/gripper_chunk_comparison_epoch060"
    for label, checkpoint in CHECKPOINTS.items():
        for case, x, y in CASES:
            out = base / label / case
            subprocess.run([
                sys.executable, "-m", "sim.evaluate_act",
                "--checkpoint", str(checkpoint), "--case", case,
                "--episodes", "1", "--start-positions", f"{x},{y}",
                "--max-seconds", "30", "--device", "cuda",
                "--save-rollouts", "1", "--output-dir", str(out),
            ], cwd=ROOT, check=True)

if __name__ == "__main__":
    main()

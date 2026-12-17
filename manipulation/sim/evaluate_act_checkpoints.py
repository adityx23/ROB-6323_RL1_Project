"""Watch an ACT run and save one rollout for each of its six demonstrations."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "checkpoints" / "act_aligned6_100ep_diagnostic_restart"
OUT = ROOT / "outputs" / "evaluations" / "act_aligned6_100ep_diagnostic_restart"
CASES = (
    ("red_center_to_red", 0.0, 0.0),
    ("red_plus_y_to_red", 0.0, 0.18),
    ("red_minus_y_to_red", 0.0, -0.18),
    ("blue_center_to_blue", 0.0, 0.0),
    ("blue_plus_y_to_blue", 0.0, 0.18),
    ("blue_minus_y_to_blue", 0.0, -0.18),
)

def main():
    finished = set()
    while len(finished) < 5:
        for epoch in (20, 40, 60, 80, 100):
            if epoch in finished:
                continue
            checkpoint = RUN / f"policy_epoch_{epoch:03d}.pt"
            if not checkpoint.is_file():
                continue
            size = checkpoint.stat().st_size
            if size < 1000000:
                continue
            epoch_out = OUT / f"epoch_{epoch:03d}"
            epoch_out.mkdir(parents=True, exist_ok=True)
            for case, x, y in CASES:
                case_out = epoch_out / case
                subprocess.run([
                    sys.executable, "-m", "sim.evaluate_act",
                    "--checkpoint", str(checkpoint), "--case", case,
                    "--episodes", "1", "--start-positions", f"{x},{y}",
                    "--max-seconds", "30", "--device", "cuda",
                    "--save-rollouts", "1", "--output-dir", str(case_out),
                ], cwd=ROOT, check=True)
            finished.add(epoch)
            (OUT / "completed_epochs.json").write_text(json.dumps(sorted(finished), indent=2))
            print(f"Saved six rollouts for epoch {epoch}", flush=True)
        time.sleep(10)

if __name__ == "__main__":
    main()

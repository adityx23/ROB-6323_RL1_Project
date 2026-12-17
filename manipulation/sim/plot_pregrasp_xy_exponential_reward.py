"""Plot the existing piecewise and proposed exponential XY shaping weights."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "plots" / "pick_place_exponential_xy_reward"


def main() -> None:
    distance = np.linspace(0.0, 1.2, 1201)
    old = np.where(distance < 0.05, 60.0, np.where(distance < 0.10, 30.0, 10.0))
    new = 10.0 + 170.0 * np.exp(-distance / 0.05)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    ax.plot(distance * 100, old, label="Current piecewise marginal reward", linewidth=2.5)
    ax.plot(distance * 100, new, label="Exponential marginal reward", linewidth=2.5)
    ax.set(xlabel="XY distance from pinch center to block center (cm)",
           ylabel="Reward per meter of XY improvement",
           title="XY alignment incentive grows continuously near the block")
    ax.set_xlim(0, 60)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    for d in (0.10, 0.05, 0.01, 0.0):
        ax.scatter([d * 100], [10 + 170 * np.exp(-d / 0.05)], color="tab:orange", s=25)
    path = OUTPUT / "xy_reward_marginal_vs_distance.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)
    print("New marginal weight: 10 + 170 * exp(-distance_m / 0.05)")
    print("Distance cm | old reward/m | new reward/m")
    for d in (100, 10, 5, 1, 0):
        old_value = 10 if d >= 10 else 30 if d >= 5 else 60
        new_value = 10 + 170 * np.exp(-(d / 100) / 0.05)
        print(f"{d:>11} | {old_value:>13.2f} | {new_value:>13.2f}")


if __name__ == "__main__":
    main()

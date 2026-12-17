"""Run the wrist override only after the residual policy reaches near-center."""

from pathlib import Path

from sim.evaluate_residual_wrist_override import ROOT, parse_args, run_evaluation


def main() -> None:
    default_output = (
        ROOT / "checkpoints" / "residual_ppo_pregrasp_1cm_from400_50ep"
        / "wrist_override_near_center_eval"
    )
    args = parse_args(
        default_trigger_center_radius_m=0.05,
        default_episodes_per_color=5,
        default_output=default_output,
    )
    if (args.episodes_per_color < 1 or args.episode_steps < 1
            or args.trigger_center_radius_m <= 0):
        raise SystemExit(
            "episodes-per-color, episode-steps, and trigger-center-radius-m must be positive"
        )
    if not args.residual_checkpoint.is_file():
        raise SystemExit(f"Residual checkpoint not found: {args.residual_checkpoint}")
    if not args.act_checkpoint.is_file():
        raise SystemExit(f"Frozen ACT checkpoint not found: {args.act_checkpoint}")

    results = run_evaluation(args)
    print("\nNear-center trigger evaluation:")
    print(f"  RGB-D center trigger radius: {args.trigger_center_radius_m:.3f} m")
    print(f"  Matched starts: {args.episodes_per_color * 2}")
    for mode, metrics in results["policy_modes"].items():
        print(
            f"  {mode}: {metrics['successes']}/{metrics['episodes']} placements, "
            f"{metrics['lifts']} lifts, {metrics['robot_table_contact']} table contacts"
        )
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()

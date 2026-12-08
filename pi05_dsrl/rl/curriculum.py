import numpy as np

LIFT_THRESHOLD = 0.03
NEAR_THRESHOLD = 0.08
MAX_TEACHER_DECISIONS = 40

def get_stage(progress):

    if progress < 0.25:
        return "placement"

    if progress < 0.50:
        return "transport"

    if progress < 0.70:
        return "approach"

    return "independent"


class Curriculum:

    def __init__(self, stage, initial_poses):

        self.stage = stage
        self.initial_z = float(initial_poses[0, 2])
        self.decisions = 0
        self.active = stage != "independent"
        self.reason = "independent" if not self.active else None

    def use_teacher(self, poses):

        if not self.active:
            return False

        top = poses[0, :3]
        bottom = poses[1, :3]

        lift = float(top[2] - self.initial_z)

        distance = float(
            np.linalg.norm(top[:2] - bottom[:2])
        )

        if self.stage == "placement":
            if lift >= LIFT_THRESHOLD and distance <= NEAR_THRESHOLD:
                self.reason = "near_destination"

        elif self.stage == "transport":
            if lift >= LIFT_THRESHOLD:
                self.reason = "lifted"

        elif self.stage == "approach":
            if self.decisions >= 5:
                self.reason = "approach_complete"

        if self.decisions >= MAX_TEACHER_DECISIONS:
            if self.reason is None:
                self.reason = "teacher_timeout"

        if self.reason is not None:
            self.active = False
            return False

        self.decisions += 1

        return True

if __name__ == "__main__":

    from pathlib import Path
    from collections import Counter

    root = Path.home() / "ocb-results/pi05_overnight"

    files = sorted(root.glob("trajectory_*.npz"))

    print("Successful trajectories:", len(files))

    for stage in [
        "placement",
        "transport",
        "approach",
        "independent"
    ]:

        reasons = Counter()
        handoffs = []

        for path in files:

            data = np.load(path)

            poses = data["states"][:, -14:].reshape(-1, 2, 7)

            curriculum = Curriculum(stage, poses[0])

            for i, pose in enumerate(poses):

                if not curriculum.use_teacher(pose):
                    handoffs.append(i)
                    break

            reasons[curriculum.reason or "no_handoff"] += 1

        print("\nStage:", stage)
        print("Handoff reasons:", dict(reasons))

        if handoffs:
            print(
                "Mean teacher decisions:",
                round(float(np.mean(handoffs)), 2)
            )

    print("\nCURRICULUM DIAGNOSTIC COMPLETE")

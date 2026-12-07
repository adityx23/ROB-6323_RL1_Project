import numpy as np


class StackReward:

    def __init__(self):

        self.initial_z = None
        self.previous = None

    def potential(self, gripper, top, bottom, contact):

        gripper = np.asarray(gripper, dtype=float)
        top = np.asarray(top, dtype=float)
        bottom = np.asarray(bottom, dtype=float)

        distance = np.linalg.norm(gripper - top)

        xy_distance = np.linalg.norm(
            top[:2] - bottom[:2]
        )

        height = max(
            0.0,
            top[2] - self.initial_z
        )

        # Approach the requested top cube.
        reach = np.exp(-distance / 0.08)

        # Contact only counts near the requested cube.
        proximity = np.clip(
            1.0 - distance / 0.07,
            0.0, 1.0
        )

        contact_score = (
            proximity
            * np.clip(contact * 10.0, 0.0, 1.0)
        )

        # Full lift credit at 5 cm.
        lift = np.clip(
            height / 0.05,
            0.0, 1.0
        )

        # Encourage transport only after lifting.
        alignment = np.exp(-xy_distance / 0.08)

        transport = lift * alignment

        phi = (
            1.0 * reach
            + 1.0 * contact_score
            + 2.0 * lift
            + 2.0 * transport
        )

        metrics = {
            "potential": float(phi),
            "distance_cm": float(distance * 100),
            "height_cm": float(height * 100),
            "xy_distance_cm": float(xy_distance * 100),
            "reach": float(reach),
            "contact_score": float(contact_score),
            "lift": float(lift),
            "transport": float(transport)
        }

        return float(phi), metrics

    def reset(self, gripper, top, bottom, contact):

        self.initial_z = float(top[2])

        self.previous, metrics = self.potential(
            gripper, top, bottom, contact
        )

        return metrics

    def step(
        self,
        gripper,
        top,
        bottom,
        contact,
        success=False,
        wrong_order=False
    ):

        if self.previous is None:
            raise RuntimeError("Call reset first")

        if success and wrong_order:
            raise ValueError("Conflicting terminal outcomes")

        current, metrics = self.potential(
            gripper, top, bottom, contact
        )

        progress_reward = current - self.previous

        self.previous = current

        terminal_reward = 0.0

        if success:
            terminal_reward = 10.0

        elif wrong_order:
            terminal_reward = -10.0

        reward = progress_reward + terminal_reward

        metrics["progress_reward"] = float(progress_reward)
        metrics["terminal_reward"] = terminal_reward
        metrics["reward"] = float(reward)

        return float(reward), metrics


if __name__ == "__main__":

    reward_fn = StackReward()

    top = np.array([0.40, 0.00, 0.03])
    bottom = np.array([0.60, 0.00, 0.03])

    start = np.array([0.20, 0.00, 0.20])

    reward_fn.reset(start, top, bottom, 0.0)

    r1, _ = reward_fn.step(
        top, top, bottom, 0.0
    )

    print("Approach reward:", round(r1, 4))
    assert r1 > 0

    r2, _ = reward_fn.step(
        top, top, bottom, 0.2
    )

    print("Contact reward:", round(r2, 4))
    assert r2 > 0

    lifted = np.array([0.40, 0.00, 0.10])

    r3, _ = reward_fn.step(
        lifted, lifted, bottom, 0.2
    )

    print("Lift reward:", round(r3, 4))
    assert r3 > 0

    aligned = np.array([0.60, 0.00, 0.10])

    r4, _ = reward_fn.step(
        aligned, aligned, bottom, 0.2
    )

    print("Transport reward:", round(r4, 4))
    assert r4 > 0

    r5, _ = reward_fn.step(
        aligned, aligned, bottom, 0.2
    )

    print("Stationary reward:", round(r5, 4))
    assert abs(r5) < 1e-8

    r6, _ = reward_fn.step(
        aligned, aligned, bottom, 0.2,
        success=True
    )

    print("Correct stack reward:", round(r6, 4))
    assert r6 == 10.0

    reward_fn.reset(start, top, bottom, 0.0)

    r7, _ = reward_fn.step(
        start, top, bottom, 0.0,
        wrong_order=True
    )

    print("Wrong stack reward:", round(r7, 4))
    assert r7 == -10.0

    reward_fn.reset(start, top, bottom, 0.0)

    forward, _ = reward_fn.step(
        top, top, bottom, 0.0
    )

    backward, _ = reward_fn.step(
        start, top, bottom, 0.0
    )

    assert backward < 0
    assert abs(forward + backward) < 1e-6

    print("Reverse movement test passed")
    print("DSRL REWARD TEST PASSED")

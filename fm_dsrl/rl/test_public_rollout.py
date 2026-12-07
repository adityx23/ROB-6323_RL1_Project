"""Run with python rl/test_public_rollout.py in the simulator environment."""

import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from baseline import check_observation
from color_env import ColoredStackEnv
from eval_colored import plan
from residual import Controller, PALETTE, correct, features
from run_residual import episode, train


class HoldPolicy:
    """Deterministic stand-in to test collection and resume without VLA weights."""

    def infer(self, obs, *, noise):
        state = obs["observation/state"]
        target = np.r_[state[:6], state[17] / 3]
        return {"actions": np.tile(target, (30, 1))}


class PublicRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.env = ColoredStackEnv(1, backend="public", max_steps=50)

    @classmethod
    def tearDownClass(cls):
        cls.env._env.close()

    def test_plan(self):
        episodes = plan()
        self.assertEqual(len({e["seed"] for e in episodes}), 816)
        self.assertEqual(tuple(self.env.rgb), PALETTE)
        for e in episodes:
            pair = (e["top_color"], e["bottom_color"])
            self.assertEqual(pair in self.env.train_pairs, e["group"] == "id")

    def test_observation_and_control(self):
        env = self.env
        pair = ("blue", "red")
        obs = env.reset([800000], [pair], [1])[0]
        check_observation(env, obs)
        self.assertEqual(obs["prompt"], "stack the blue cube on top of the red cube")
        np.testing.assert_allclose(env.world_rgb[0, 1], env.rgb["blue"])
        chunk = HoldPolicy().infer(obs, noise=None)["actions"]
        vector = features(obs, env.cube_poses()[0], pair, chunk)
        np.testing.assert_array_equal(vector[33:51].reshape(2, 9).argmax(1), [1, 0])
        bounds = env._cpu._joint_action_delta
        np.testing.assert_array_equal(correct(chunk, np.zeros(7), bounds), chunk)
        corrected = correct(chunk, np.full(7, 100), bounds)
        np.testing.assert_allclose(corrected[:5] - chunk[:5], np.tile(bounds / 4, (5, 1)), atol=1e-6)
        np.testing.assert_array_equal(corrected[5:], chunk[5:])
        # A small reachable absolute request must reach the actuator in one tick.
        target = env.ad.measured_q() + 0.01
        env.ad.step(target, absolute=True)
        ctrl = env.ad._last_arrays["control"][0]
        np.testing.assert_allclose(ctrl[env._cpu._arm_actuator_ids], target[0, :6], atol=1e-5)
        np.testing.assert_allclose(ctrl[env._cpu._gripper_actuator_ids], 255 * target[0, 6], atol=1e-4)
        before = env.ad._last_arrays["time"].item()
        next_obs, _, done, _ = env.step(chunk[None])
        self.assertFalse(done[0])
        check_observation(env, next_obs[0])
        self.assertEqual(env.t, 25)
        self.assertAlmostEqual(env.ad._last_arrays["time"].item() - before, 0.5, places=4)

    def test_both_stack_orders(self):
        import warp as wp

        env = self.env
        for requested_top in (0, 1):
            env.reset([800001], [("blue", "red")], [requested_top])
            # Place cube 1 over cube 0, then let the real simulator score the stack.
            data = env._env.data
            qpos = data.qpos.numpy().copy()
            for i, addr in enumerate(env.addrs):
                qpos[0, addr:addr + 7] = [0.4, 0, (2 * i + 1) * env._cpu._cube_size, 1, 0, 0, 0]
            wp.copy(data.qpos, wp.array(qpos, dtype=data.qpos.dtype, device=data.qpos.device))
            chunk = np.repeat(env.ad.measured_q()[:, None], 30, axis=1)
            _, reward, done, info = env.step(chunk)
            self.assertTrue(done[0] and info["stacked"][0])
            self.assertEqual(bool(info["success"][0]), requested_top == 1)
            self.assertEqual(reward[0], float(requested_top == 1))

    def test_resume_and_zero(self):
        model = Controller()
        policy = HoldPolicy()
        args = argparse.Namespace(seed=0, episodes=1, updates=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            train(args, self.env, policy, model, path, None)
            saved = torch.load(path, weights_only=True)
            args.updates = 2
            restored = Controller()
            restored.load_state_dict(saved["model"])
            train(args, self.env, policy, restored, path, saved)
            resumed = torch.load(path, weights_only=True)
            self.assertEqual(resumed["updates"], 2)
            self.assertEqual(len(resumed["seen"]), 2)
            self.assertTrue(torch.any(restored.actor.weight != 0))
            outcomes = []
            for mode in ("base", "zero"):
                _, result = episode(self.env, policy, restored, 800002, ("blue", "red"), 0, mode)
                self.assertEqual(result["ticks"], 50)
                outcomes.append(self.env.ad._last_arrays["qpos"].copy())
            np.testing.assert_allclose(*outcomes, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

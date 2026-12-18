"""Tests for the opt-in worker-relative observation wrapper."""

import math
import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from baselines import new_rule_based_policy
from forklift_env import MAX_STEPS, WAREHOUSE_DIAGONAL, WORKER_SPEED, ForkliftEnv
from worker_relative_env import WorkerRelativeEnv


class WorkerRelativeEnvTests(unittest.TestCase):
    def test_cardinal_headings_and_both_patrol_directions(self):
        cases = [
            (0, (3, 4), (1, 0)),
            (math.pi / 2, (4, -3), (0, -1)),
            (math.pi, (-3, -4), (-1, 0)),
            (-math.pi / 2, (-4, 3), (0, 1)),
        ]
        with WorkerRelativeEnv(scenario="C") as env:
            env.reset(seed=42)
            base = env.unwrapped
            base.position = (7, 2.4)
            base.worker_x = 10
            for heading, offsets, velocity in cases:
                for sign in (-1, 1):
                    with self.subTest(heading=heading, direction=sign):
                        base.heading = heading
                        base.worker_vx = sign * WORKER_SPEED
                        original = base._observation()
                        result = env.observation(original)
                        np.testing.assert_array_equal(result[:16], original)
                        np.testing.assert_allclose(
                            result[16:],
                            [offsets[0] / WAREHOUSE_DIAGONAL, offsets[1] / WAREHOUSE_DIAGONAL,
                             sign * velocity[0], sign * velocity[1]], atol=1e-7,
                        )

    def test_diagonal_heading_with_offsets_on_either_side(self):
        with WorkerRelativeEnv(scenario="A") as env:
            env.reset(seed=42)
            base = env.unwrapped
            base.position = (9, 8.8)
            base.worker_x = 6
            base.heading = math.pi / 4
            base.worker_vx = WORKER_SPEED
            result = env.observation(base._observation())
            root = math.sqrt(0.5)
            np.testing.assert_allclose(
                result[16:], [-3.3 * root / WAREHOUSE_DIAGONAL,
                              2.7 * root / WAREHOUSE_DIAGONAL, root, -root], atol=1e-7,
            )
            # A second displacement exercises a negative lateral offset.
            base.position = (6, 9.5)
            base.worker_x = 5
            result = env.observation(base._observation())
            np.testing.assert_allclose(result[16:18], [-2 * root / WAREHOUSE_DIAGONAL, 0], atol=1e-7)
            base.worker_x = 6.5
            result = env.observation(base._observation())
            self.assertLess(result[16], 0)
            self.assertLess(result[17], 0)

    def test_spaces_and_gymnasium_checker(self):
        with ForkliftEnv() as original, WorkerRelativeEnv() as env:
            observation, _ = env.reset(seed=42)
            self.assertEqual(observation.shape, (20,))
            self.assertEqual(observation.dtype, np.float32)
            self.assertTrue(env.observation_space.contains(observation))
            self.assertEqual(env.action_space, original.action_space)
            for bound in ("low", "high"):
                np.testing.assert_array_equal(
                    getattr(env.observation_space, bound)[:16],
                    getattr(original.observation_space, bound),
                )
            np.testing.assert_array_equal(env.observation_space.low[16:], [-1] * 4)
            np.testing.assert_array_equal(env.observation_space.high[16:], [1] * 4)
            check_env(env, skip_render_check=True)

    def test_same_actions_preserve_physics_rewards_and_outcomes(self):
        endings = set()
        modes = ("rule", "wait", "reverse")
        for scenario in (None, "A", "B", "C"):
            for seed in (42, 123):
                for mode in modes:
                    with self.subTest(scenario=scenario, seed=seed, policy=mode), \
                            ForkliftEnv(scenario=scenario) as original, WorkerRelativeEnv(scenario) as env:
                        expected, expected_info = original.reset(seed=seed)
                        actual, actual_info = env.reset(seed=seed)
                        np.testing.assert_array_equal(actual[:16], expected)
                        self.assertEqual(actual_info, expected_info)
                        policy = new_rule_based_policy()
                        for _ in range(MAX_STEPS):
                            action = policy(expected) if mode == "rule" else (3 if mode == "wait" else 4)
                            expected, *expected_step = original.step(action)
                            actual, *actual_step = env.step(action)
                            self.assertEqual(actual_step, expected_step)
                            np.testing.assert_array_equal(actual[:16], expected)
                            self.assertTrue(env.observation_space.contains(actual))
                            for field in ("position", "heading", "worker_x", "worker_vx", "carrying"):
                                self.assertEqual(getattr(env.unwrapped, field), getattr(original, field))
                            if any(expected_step[1:3]):
                                endings.add(expected_step[-1]["end_reason"])
                                break
                        else:
                            self.fail("Episode exceeded its limit")
        self.assertEqual(endings, {"delivered", "collision", "timeout"})


if __name__ == "__main__":
    unittest.main(verbosity=2)

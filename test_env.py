"""Run the environment checks with python -B test_env.py."""

import math
import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env as check_gymnasium

import forklift_env as sim


class ForkliftEnvTests(unittest.TestCase):
    def setUp(self):
        self.env = sim.ForkliftEnv(scenario="A")
        self.addCleanup(self.env.close)
        self.env.reset(seed=42)

    def assert_observation(self, observation):
        self.assertEqual(observation.shape, (16,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertTrue(self.env.observation_space.contains(observation))

    def test_gymnasium_checker(self):
        with sim.ForkliftEnv() as env:
            check_gymnasium(env, skip_render_check=True)

    def test_stable_baselines_checker(self):
        from stable_baselines3.common.env_checker import check_env

        with sim.ForkliftEnv() as env:
            check_env(env)

    def test_observations_and_rays(self):
        observation, info = self.env.reset(seed=42)
        self.assert_observation(observation)
        self.assertEqual(info["end_reason"], "running")
        self.env.position = (6.0, 2.0)
        observation, *_ = self.env.step(3)
        # Facing east, the left ray hits the shelf and the right ray hits a wall.
        np.testing.assert_allclose(observation[7:11], [1, 1 / 6, 2 / 6, 1])

    def test_actions(self):
        start_x, start_y = self.env.position
        self.env.step(0)
        np.testing.assert_allclose(self.env.position, (start_x + 0.2, start_y))
        position = self.env.position
        self.env.step(1)
        self.assertAlmostEqual(self.env.heading, math.pi / 4)
        self.assertEqual(self.env.position, position)
        self.env.step(2)
        self.assertAlmostEqual(self.env.heading, 0.0)
        self.assertEqual(self.env.position, position)
        self.env.step(3)
        self.assertEqual(self.env.position, position)
        self.env.step(4)
        np.testing.assert_allclose(self.env.position, (start_x + 0.05, start_y))

    def assert_collision(self, action, kind):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.assert_observation(observation)
        self.assertTrue(terminated and not truncated)
        self.assertTrue(info["collision"])
        self.assertEqual(info["end_reason"], "collision")
        self.assertEqual(info["collision_kind"], kind)
        self.assertAlmostEqual(reward, sim.COLLISION_REWARD + sim.STEP_PENALTY)

    def test_wall_and_shelf_collisions(self):
        self.env.position = (0.4, 2.0)
        self.assert_collision(4, "wall")
        self.assertGreater(self.env.position[0], sim.FORKLIFT_RADIUS)
        self.env.reset(seed=42)
        self.env.position = (4.6, 4.0)
        self.assert_collision(0, "shelf")
        self.assertLess(self.env.position[0], sim.SHELVES[0][0] - sim.FORKLIFT_RADIUS)

    def test_worker_moves_bounces_and_collides_during_wait(self):
        self.env.worker_x = self.env.worker_right - 0.03
        self.env.worker_vx = sim.WORKER_SPEED
        self.env.step(3)
        self.assertAlmostEqual(self.env.worker_x, self.env.worker_right - 0.09)
        self.assertEqual(self.env.worker_vx, -sim.WORKER_SPEED)

        self.env.worker_x = 5.0
        self.env.worker_vx = sim.WORKER_SPEED
        self.env.position = (5.6, self.env.worker_y)
        self.assert_collision(3, "worker")

    def test_pickup_requires_proximity_and_alignment(self):
        _, _, _, _, info = self.env.step(3)
        self.assertFalse(info["picked_up"])
        self.env.position = (3.8, 2.0)
        self.env.heading = math.pi / 4
        _, _, _, _, info = self.env.step(3)
        self.assertFalse(info["picked_up"])
        observation, reward, _, _, info = self.env.step(2)
        self.assertTrue(info["picked_up"])
        self.assertEqual(observation[-1], 1)
        self.assertAlmostEqual(
            observation[4], math.dist(self.env.position, self.env.delivery_zone) / sim.WAREHOUSE_DIAGONAL
        )
        self.assertAlmostEqual(reward, sim.PICKUP_REWARD + sim.STEP_PENALTY)
        self.assertAlmostEqual(self.env.step(3)[1], sim.STEP_PENALTY)
        previous_distance = math.dist(self.env.position, self.env.delivery_zone)
        _, reward, *_ = self.env.step(0)
        distance = math.dist(self.env.position, self.env.delivery_zone)
        self.assertAlmostEqual(
            reward, sim.STEP_PENALTY + sim.PROGRESS_SCALE * (previous_distance - distance)
        )

    def test_delivery_requires_pickup_proximity_and_alignment(self):
        self.env.position = self.env.delivery_zone
        self.env.heading = sim.DELIVERY_HEADING
        _, _, terminated, _, info = self.env.step(3)
        self.assertFalse(terminated or info["success"])

        self.env.reset(seed=42)
        self.env.position = (3.8, 2.0)
        self.env.step(3)
        self.env.position = (10.0, 7.5)
        self.env.heading = sim.DELIVERY_HEADING
        self.assertFalse(self.env.step(3)[2])
        self.env.position = self.env.delivery_zone
        self.env.heading = math.pi / 4
        self.assertFalse(self.env.step(3)[2])
        observation, reward, terminated, truncated, info = self.env.step(1)
        self.assertTrue(terminated and not truncated)
        self.assertTrue(info["success"] and info["picked_up"])
        self.assertEqual(info["end_reason"], "delivered")
        self.assertEqual(observation[-1], 0)
        self.assertGreater(reward, sim.DELIVERY_REWARD - 0.02)

    def test_progress_reward_tracks_signed_distance_change(self):
        forward_reward = sim.STEP_PENALTY + 0.2 * sim.PROGRESS_SCALE
        reverse_reward = sim.STEP_PENALTY - 0.15 * sim.PROGRESS_SCALE
        self.assertAlmostEqual(self.env.step(0)[1], forward_reward)
        self.assertAlmostEqual(self.env.step(4)[1], reverse_reward)
        self.assertAlmostEqual(self.env.step(4)[1], reverse_reward)
        self.assertAlmostEqual(self.env.step(0)[1], forward_reward)
        self.assertAlmostEqual(self.env.step(3)[1], sim.STEP_PENALTY)

    def test_timeout(self):
        for _ in range(sim.MAX_STEPS - 1):
            _, _, terminated, truncated, _ = self.env.step(3)
            self.assertFalse(terminated or truncated)
        _, reward, terminated, truncated, info = self.env.step(3)
        self.assertTrue(truncated and not terminated)
        self.assertEqual(info["steps"], sim.MAX_STEPS)
        self.assertEqual(info["end_reason"], "timeout")
        self.assertAlmostEqual(reward, sim.TIMEOUT_REWARD + sim.STEP_PENALTY)

    def test_seed_reproduces_full_trajectory(self):
        other = sim.ForkliftEnv(scenario="A")
        self.addCleanup(other.close)
        observation, info = self.env.reset(seed=7)
        other_observation, other_info = other.reset(seed=7)
        np.testing.assert_array_equal(observation, other_observation)
        self.assertEqual(info, other_info)
        for action in [0] * 10 + [1, 2, 4] + [3] * 60:
            observation, *result = self.env.step(action)
            other_observation, *other_result = other.step(action)
            np.testing.assert_array_equal(observation, other_observation)
            self.assertEqual(result, other_result)

    def test_successful_mission_using_only_actions(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                observation, _ = self.env.reset(seed=seed)
                start_x = float(observation[0]) * sim.WIDTH
                east_moves = round((10.0 - start_x) / 0.2)
                for _ in range(east_moves):
                    _, _, terminated, truncated, info = self.env.step(0)
                    self.assertFalse(terminated or truncated)
                self.assertTrue(info["picked_up"])
                self.env.step(1)
                self.env.step(1)
                for _ in range(30):
                    observation, _, terminated, truncated, info = self.env.step(0)
                    self.assert_observation(observation)
                    if terminated or truncated:
                        break
                self.assertTrue(terminated and not truncated)
                self.assertTrue(info["success"])
                self.assertEqual(info["end_reason"], "delivered")

    def test_default_reset_reproduces_scenario_and_samples_all_three(self):
        seen = set()
        with sim.ForkliftEnv() as env:
            for seed in range(30):
                observation, info = env.reset(seed=seed)
                repeat, repeat_info = env.reset(seed=seed)
                np.testing.assert_array_equal(observation, repeat)
                self.assertEqual(info, repeat_info)
                self.assert_observation(observation)
                self.assertEqual(env.action_space.n, 5)
                seen.add(info["scenario"])
        self.assertEqual(seen, {"A", "B", "C"})

    def test_scenario_starts_and_worker_patrols(self):
        for name in ("A", "B", "C"):
            with self.subTest(scenario=name), sim.ForkliftEnv(scenario=name) as env:
                observation, info = env.reset(seed=42)
                self.assertEqual(info["scenario"], name)
                self.assert_observation(observation)
                for position in (env.position, env.pallet, env.delivery_zone):
                    self.assertIsNone(env._collision_at(position))
                self.assertGreater(env.worker_left, sim.WORKER_RADIUS)
                self.assertLess(env.worker_right, sim.WIDTH - sim.WORKER_RADIUS)
                self.assertGreater(env.worker_y, sim.WORKER_RADIUS)
                self.assertLess(env.worker_y, sim.HEIGHT - sim.WORKER_RADIUS)
                for left, bottom, right, top in sim.SHELVES:
                    dx = max(left - env.worker_right, env.worker_left - right, 0)
                    dy = max(bottom - env.worker_y, env.worker_y - top, 0)
                    self.assertGreater(math.hypot(dx, dy), sim.WORKER_RADIUS)
                directions = set()
                for _ in range(80):
                    previous_x = env.worker_x
                    observation, _, terminated, truncated, _ = env.step(3)
                    self.assertFalse(terminated or truncated)
                    self.assert_observation(observation)
                    self.assertNotEqual(env.worker_x, previous_x)
                    self.assertLessEqual(env.worker_left, env.worker_x)
                    self.assertLessEqual(env.worker_x, env.worker_right)
                    directions.add(env.worker_vx)
                self.assertEqual(directions, {-sim.WORKER_SPEED, sim.WORKER_SPEED})

    def test_alternative_missions_using_only_actions(self):
        for name in ("B", "C"):
            with self.subTest(scenario=name), sim.ForkliftEnv(scenario=name) as env:
                env.reset(seed=43 if name == "C" else 42)
                if name == "B":
                    # Face east to collect, then return to the open south corridor.
                    approach = [2] * 2 + [0] * 13 + [2] * 2 + [0] * 10 + [1] * 2 + [0] * 30
                else:
                    east_moves = round((10.0 - env.position[0]) / (sim.FORWARD_SPEED * sim.TIME_STEP))
                    approach = [0] * east_moves
                # At (10, 2), face north and advance to (10, 5.4).
                for action in approach + [1] * 2 + [0] * 17:
                    _, _, terminated, truncated, info = env.step(action)
                    self.assertFalse(terminated or truncated)
                self.assertTrue(info["picked_up"])
                if name == "C":
                    # Cross just after the worker passes, with room for it to turn.
                    for waits in range(50):
                        if env.worker_x >= 10.8 and env.worker_vx > 0:
                            break
                        _, _, terminated, truncated, _ = env.step(3)
                        self.assertFalse(terminated or truncated)
                    else:
                        self.fail("No safe gap opened in the worker patrol")
                    self.assertGreater(waits, 0)
                for _ in range(13):
                    observation, _, terminated, truncated, info = env.step(0)
                    self.assert_observation(observation)
                    if terminated or truncated:
                        break
                self.assertTrue(terminated and not truncated)
                self.assertTrue(info["success"])
                self.assertEqual(info["scenario"], name)

    def test_300_random_episodes(self):
        with sim.ForkliftEnv() as env:
            env.action_space.seed(123)
            for seed in range(300):
                observation, _ = env.reset(seed=seed)
                self.assert_observation(observation)
                for step in range(1, sim.MAX_STEPS + 1):
                    observation, reward, terminated, truncated, info = env.step(
                        env.action_space.sample()
                    )
                    self.assert_observation(observation)
                    self.assertTrue(math.isfinite(reward))
                    if terminated or truncated:
                        self.assertEqual(info["steps"], step)
                        break
                else:
                    self.fail(f"Episode with seed {seed} exceeded the step limit")


if __name__ == "__main__":
    unittest.main(verbosity=2)

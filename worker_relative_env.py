"""Opt-in observation variant for the worker-crossing experiment."""

import math

import gymnasium as gym
import numpy as np

from forklift_env import HEIGHT, WAREHOUSE_DIAGONAL, WIDTH, ForkliftEnv


class WorkerRelativeEnv(gym.ObservationWrapper):
    """Append worker position and velocity projected onto the forklift's axes."""

    def __init__(self, scenario=None):
        super().__init__(ForkliftEnv(scenario=scenario))
        original = self.env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.append(original.low, [-1.0] * 4).astype(np.float32),
            high=np.append(original.high, [1.0] * 4).astype(np.float32),
            dtype=np.float32,
        )

    def observation(self, observation):
        # Use the public 16-feature vector, including its normalized worker velocity.
        sin_heading, cos_heading = map(float, observation[2:4])
        dx = float(observation[11]) * WIDTH
        dy = float(observation[12]) * HEIGHT
        vx, vy = map(float, observation[13:15])

        projected = np.array([
            (cos_heading * dx + sin_heading * dy) / WAREHOUSE_DIAGONAL,
            (-sin_heading * dx + cos_heading * dy) / WAREHOUSE_DIAGONAL,
            cos_heading * vx + sin_heading * vy,
            -sin_heading * vx + cos_heading * vy,
        ], dtype=np.float32)
        # Float32 rounding at a boundary can exceed the theoretical bound.
        return np.concatenate((observation, np.clip(projected, -1.0, 1.0)))

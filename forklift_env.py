"""A headless, continuous 2D warehouse with discrete forklift controls."""

import math

import gymnasium as gym
import numpy as np


WIDTH, HEIGHT = 12.0, 10.0
WAREHOUSE = (0.0, 0.0, WIDTH, HEIGHT)
# Rectangles are (min_x, min_y, max_x, max_y).
SHELVES = ((5.0, 3.0, 7.0, 7.0), (2.0, 5.0, 3.5, 7.0))
START_X_POSITIONS = (1.6, 1.8, 2.0)
# Each template contains start x choices, start y and heading, pallet, dock,
# and a horizontal worker patrol (left endpoint, right endpoint, y).
SCENARIOS = {
    "A": (START_X_POSITIONS, 2.0, 0.0, (4.0, 2.0), (10.0, 8.0), (4.5, 8.5, 8.5)),
    "B": ((1.4,), 4.0, math.pi / 2, (4.0, 4.0), (10.0, 8.0), (4.5, 8.5, 8.5)),
    "C": (START_X_POSITIONS, 2.0, 0.0, (4.0, 2.0), (10.0, 8.0), (8.5, 11.4, 6.4)),
}
PICKUP_HEADING, DELIVERY_HEADING = 0.0, math.pi / 2
PICKUP_RADIUS, DELIVERY_RADIUS = 0.45, 0.35
ALIGNMENT_TOLERANCE = math.radians(22.5)

TIME_STEP = 0.1
COLLISION_SUBSTEPS = 4
FORKLIFT_RADIUS, WORKER_RADIUS = 0.3, 0.25
FORWARD_SPEED, REVERSE_SPEED = 2.0, 1.5
TURN_SPEED = (math.pi / 4) / TIME_STEP
WORKER_SPEED = 1.2
MAX_STEPS = 500
RAY_RANGE = 6.0
WAREHOUSE_DIAGONAL = math.hypot(WIDTH, HEIGHT)

PICKUP_REWARD, DELIVERY_REWARD = 20.0, 100.0
COLLISION_REWARD, TIMEOUT_REWARD = -50.0, -10.0
STEP_PENALTY, PROGRESS_SCALE = -0.01, 0.25


def _wrap_angle(angle):
    return (angle + math.pi) % math.tau - math.pi


def _ray_box(position, direction, box):
    """Return the ray's entry and exit distances through an axis-aligned box."""
    entry, exit_distance = -math.inf, math.inf
    for origin, component, low, high in zip(position, direction, box[:2], box[2:]):
        if abs(component) < 1e-12:
            if not low <= origin <= high:
                return None
            continue
        first = (low - origin) / component
        second = (high - origin) / component
        entry = max(entry, min(first, second))
        exit_distance = min(exit_distance, max(first, second))
    if exit_distance < max(0.0, entry):
        return None
    return entry, exit_distance


class ForkliftEnv(gym.Env):
    """Collect an east-facing pallet and deliver it at the north-facing dock."""

    metadata = {"render_modes": []}

    def __init__(self, scenario=None):
        super().__init__()
        if scenario is not None and scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}. Choose A, B, or C.")
        self.fixed_scenario = scenario
        self.action_space = gym.spaces.Discrete(5)
        low = np.array(
            [0, 0, -1, -1, 0, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1, 0],
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(low=low, high=1.0, dtype=np.float32)
        self.end_reason = "reset_required"

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.scenario = self.fixed_scenario
        if self.scenario is None:
            self.scenario = str(self.np_random.choice(tuple(SCENARIOS)))
        start_x, start_y, self.heading, self.pallet, self.delivery_zone, patrol = SCENARIOS[self.scenario]
        self.worker_left, self.worker_right, self.worker_y = patrol
        self.position = (float(self.np_random.choice(start_x)), start_y)
        self.worker_x = float(self.np_random.uniform(self.worker_left, self.worker_right))
        self.worker_vx = float(self.np_random.choice((-WORKER_SPEED, WORKER_SPEED)))
        self.carrying = False
        self.picked_up = False
        self.steps = 0
        self.end_reason = "running"
        return self._observation(), self._info()

    def step(self, action):
        if self.end_reason != "running":
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid forklift action: {action}")

        target = self.delivery_zone if self.carrying else self.pallet
        previous_distance = math.dist(self.position, target)
        self.steps += 1
        speed = 0.0
        if action == 0:
            speed = FORWARD_SPEED
        elif action == 1:
            self.heading = _wrap_angle(self.heading + TURN_SPEED * TIME_STEP)
        elif action == 2:
            self.heading = _wrap_angle(self.heading - TURN_SPEED * TIME_STEP)
        elif action == 4:
            speed = -REVERSE_SPEED

        collision_kind = self._advance(speed)
        reward = self._reward_and_outcome(collision_kind, target, previous_distance)
        terminated = self.end_reason in ("delivered", "collision")
        truncated = self.end_reason == "timeout"
        return self._observation(), reward, terminated, truncated, self._info(collision_kind)

    def _advance(self, speed):
        dt = TIME_STEP / COLLISION_SUBSTEPS
        dx = math.cos(self.heading) * speed * dt
        dy = math.sin(self.heading) * speed * dt
        for _ in range(COLLISION_SUBSTEPS):
            self.worker_x += self.worker_vx * dt
            # Reflect leftover movement at an endpoint to keep worker speed fixed.
            if self.worker_x <= self.worker_left:
                self.worker_x = 2 * self.worker_left - self.worker_x
                self.worker_vx = WORKER_SPEED
            elif self.worker_x >= self.worker_right:
                self.worker_x = 2 * self.worker_right - self.worker_x
                self.worker_vx = -WORKER_SPEED

            x, y = self.position
            candidate = (x + dx, y + dy)
            collision_kind = self._collision_at(candidate)
            if collision_kind:
                return collision_kind
            self.position = candidate
        return None

    def _collision_at(self, position):
        x, y = position
        if not (FORKLIFT_RADIUS < x < WIDTH - FORKLIFT_RADIUS
                and FORKLIFT_RADIUS < y < HEIGHT - FORKLIFT_RADIUS):
            return "wall"
        for left, bottom, right, top in SHELVES:
            nearest = (min(max(x, left), right), min(max(y, bottom), top))
            if math.dist(position, nearest) <= FORKLIFT_RADIUS:
                return "shelf"
        if math.dist(position, (self.worker_x, self.worker_y)) <= FORKLIFT_RADIUS + WORKER_RADIUS:
            return "worker"
        return None

    def _reward_and_outcome(self, collision_kind, target, previous_distance):
        if collision_kind:
            self.end_reason = "collision"
            return STEP_PENALTY + COLLISION_REWARD

        distance = math.dist(self.position, target)
        # Measure progress against the target from before the action.
        progress_reward = PROGRESS_SCALE * (previous_distance - distance)
        reward = STEP_PENALTY + progress_reward

        if self.carrying:
            aligned = abs(_wrap_angle(self.heading - DELIVERY_HEADING)) <= ALIGNMENT_TOLERANCE
            if distance <= DELIVERY_RADIUS and aligned:
                self.carrying = False
                self.end_reason = "delivered"
                return reward + DELIVERY_REWARD
        else:
            aligned = abs(_wrap_angle(self.heading - PICKUP_HEADING)) <= ALIGNMENT_TOLERANCE
            if distance <= PICKUP_RADIUS and aligned:
                self.carrying = self.picked_up = True
                reward += PICKUP_REWARD

        if self.steps >= MAX_STEPS:
            self.end_reason = "timeout"
            reward += TIMEOUT_REWARD
        return reward

    def _ray_distance(self, angle):
        direction = (math.cos(angle), math.sin(angle))
        _, wall_distance = _ray_box(self.position, direction, WAREHOUSE)
        distance = min(RAY_RANGE, wall_distance)
        for shelf in SHELVES:
            hit = _ray_box(self.position, direction, shelf)
            if hit is not None:
                distance = min(distance, hit[0])
        return distance / RAY_RANGE

    def _observation(self):
        x, y = self.position
        # Keep the delivery target in the terminal success observation.
        target_x, target_y = self.delivery_zone if self.picked_up else self.pallet
        dx, dy = target_x - x, target_y - y
        distance = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx) - self.heading if distance else 0.0
        ray_offsets = (0.0, math.pi / 2, -math.pi / 2, math.pi)
        ray_distances = [self._ray_distance(self.heading + offset) for offset in ray_offsets]
        return np.array([
            x / WIDTH, y / HEIGHT,
            math.sin(self.heading), math.cos(self.heading),
            distance / WAREHOUSE_DIAGONAL, math.sin(bearing), math.cos(bearing),
            *ray_distances,
            (self.worker_x - x) / WIDTH, (self.worker_y - y) / HEIGHT,
            self.worker_vx / WORKER_SPEED, 0.0,
            float(self.carrying),
        ], dtype=np.float32)

    def _info(self, collision_kind=None):
        return {
            "scenario": self.scenario,
            "success": self.end_reason == "delivered",
            "picked_up": self.picked_up,
            "collision": self.end_reason == "collision",
            "steps": self.steps,
            "end_reason": self.end_reason,
            "collision_kind": collision_kind,
        }

    def close(self):
        """The headless environment owns no external resources."""

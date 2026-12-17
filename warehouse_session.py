"""Live episode controls and read-only snapshots for the warehouse viewer."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from baselines import new_rule_based_policy, random_policy
from forklift_env import ForkliftEnv


CONTROLLERS = ("Random", "Rule-based", "DQN")
ACTIONS = ("Forward", "Turn left", "Turn right", "Wait", "Reverse")
MODEL_PATH = Path(__file__).with_name("models") / "dqn_buffer200k_300k_best.zip"
OUTCOMES = {"running": "Running", "delivered": "Delivered",
            "collision": "Collision", "timeout": "Timeout"}


@dataclass(frozen=True)
class WarehouseState:
    position: tuple
    heading: float
    pallet: tuple
    delivery: tuple
    worker: tuple
    worker_vx: float
    patrol: tuple
    carrying: bool
    picked_up: bool
    steps: int
    status: str
    collision_kind: str | None


class WarehouseSession:
    def __init__(self):
        self.env = None
        self.model = None
        self.running = False
        self.reset("DQN", "A", 42)

    def reset(self, controller, scenario, seed):
        if controller not in CONTROLLERS or seed < 0:
            raise ValueError("Choose a controller and enter a nonnegative seed.")
        env = ForkliftEnv(scenario=scenario)
        observation, info = env.reset(seed=seed)
        self.close()
        self.env, self.observation, self.info = env, observation, info
        self.controller, self.scenario, self.seed = controller, scenario, seed
        self.running = self.finished = False
        self.action = None
        self.reward = self.total_reward = 0.0
        if controller == "Random":
            self.policy = partial(random_policy, rng=np.random.default_rng(seed))
        elif controller == "Rule-based":
            self.policy = new_rule_based_policy()
        else:
            self.policy = self._dqn_action

    def prepare(self):
        if self.controller == "DQN" and self.model is None:
            import torch
            from stable_baselines3 import DQN

            torch.set_num_threads(1)
            self.model = DQN.load(MODEL_PATH, device="cpu")

    def _dqn_action(self, observation):
        self.prepare()
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action.item())

    def start(self):
        if not self.finished:
            self.prepare()
            self.running = True

    def pause(self):
        self.running = False

    def step(self):
        if self.finished:
            return
        self.action = self.policy(self.observation)
        self.observation, self.reward, terminated, truncated, self.info = self.env.step(self.action)
        self.total_reward += self.reward
        self.finished = terminated or truncated
        if self.finished:
            self.pause()

    @property
    def state(self):
        env = self.env
        return WarehouseState(
            env.position, env.heading, env.pallet, env.delivery_zone,
            (env.worker_x, env.worker_y), env.worker_vx, (env.worker_left, env.worker_right),
            env.carrying, self.info["picked_up"], self.info["steps"],
            OUTCOMES[self.info["end_reason"]], self.info["collision_kind"],
        )

    def close(self):
        if self.env is not None:
            self.env.close()

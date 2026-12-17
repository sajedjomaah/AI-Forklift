"""Compare the saved DQN and rule-based policy on identical held-out seeds."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN

from baselines import evaluate_policy, new_rule_based_policy, print_results
from forklift_env import ForkliftEnv


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "dqn_pilot.zip"
VALIDATION_SEEDS = range(20_000, 20_090)


def evaluate_validation(model):
    """Evaluate the fixed validation set with batched, deterministic inference."""
    results = [None] * len(VALIDATION_SEEDS)
    with ExitStack() as stack:
        environments = [stack.enter_context(ForkliftEnv()) for _ in VALIDATION_SEEDS]
        active = []
        for index, (env, seed) in enumerate(zip(environments, VALIDATION_SEEDS)):
            observation, _ = env.reset(seed=seed)
            active.append((index, observation, 0.0))
        while active:
            observations = np.stack([observation for _, observation, _ in active])
            actions, _ = model.predict(observations, deterministic=True)
            next_active = []
            for (index, _, total), action in zip(active, actions):
                env = environments[index]
                observation, reward, terminated, truncated, info = env.step(int(action))
                total += reward
                if terminated or truncated:
                    results[index] = {
                        "scenario": info["scenario"],
                        "picked_up": info["picked_up"],
                        "success": info["success"],
                        "collision": info["collision"],
                        "timeout": info["end_reason"] == "timeout",
                        "total_reward": total,
                        "steps": info["steps"],
                    }
                else:
                    next_active.append((index, observation, total))
            active = next_active
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--validation", action="store_true", help="Use only seeds 20000–20089.")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed must be nonnegative")

    torch.set_num_threads(1)
    model = DQN.load(args.model, device="cpu")
    if args.validation:
        print_results([("DQN", evaluate_validation(model))])
        return

    def dqn_policy(observation):
        action, _ = model.predict(observation, deterministic=True)
        return int(action.item())

    seeds = range(args.seed, args.seed + args.episodes)
    results = [
        ("Rule-based", evaluate_policy(None, seeds, policy_factory=new_rule_based_policy)),
        ("DQN", evaluate_policy(dqn_policy, seeds)),
    ]
    print_results(results)
    for name, episodes in results:
        pickups = sum(episode["picked_up"] for episode in episodes)
        print(f"{name} overall pickup rate: {pickups / len(episodes):.2%}")


if __name__ == "__main__":
    main()

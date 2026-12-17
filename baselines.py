"""Evaluate random and reactive policies on seeded forklift missions."""

import argparse
import math
from functools import partial

import numpy as np

from forklift_env import (
    HEIGHT,
    WIDTH,
    ForkliftEnv,
    FORKLIFT_RADIUS,
    FORWARD_SPEED,
    RAY_RANGE,
    REVERSE_SPEED,
    SCENARIOS,
    TIME_STEP,
    TURN_SPEED,
    WORKER_RADIUS,
    WORKER_SPEED,
)


FORWARD, LEFT, RIGHT, WAIT, REVERSE = range(5)
TURN_THRESHOLD = TURN_SPEED * TIME_STEP / 2
# Rays measure from the forklift center, so leave room for its radius and one move.
FRONT_CLEARANCE = FORKLIFT_RADIUS + FORWARD_SPEED * TIME_STEP + 0.1
BACK_CLEARANCE = FORKLIFT_RADIUS + REVERSE_SPEED * TIME_STEP + 0.1
WORKER_CLEARANCE = FORKLIFT_RADIUS + WORKER_RADIUS + WORKER_SPEED * TIME_STEP
DETOUR_STEPS = 5
REJOIN_CLEARANCE = 1.2


def random_policy(observation, *, rng):
    """Sample uniformly from the five actions."""
    return int(rng.integers(5))


def rule_based_policy(observation, *, avoidance):
    """Steer using the observation and keep a short commitment to a detour."""
    (
        _, _, sin_heading, cos_heading, _, sin_bearing, cos_bearing,
        front_ray, left_ray, right_ray, back_ray,
        worker_dx, worker_dy, _, _, _,
    ) = map(float, observation)
    bearing = math.atan2(sin_bearing, cos_bearing)
    # Project the worker's relative position onto the forklift's forward and side axes.
    dx, dy = worker_dx * WIDTH, worker_dy * HEIGHT
    worker_ahead = dx * cos_heading + dy * sin_heading
    worker_side = -dx * sin_heading + dy * cos_heading
    worker_blocks = (
        0 <= worker_ahead <= WORKER_CLEARANCE + FORWARD_SPEED * TIME_STEP
        and abs(worker_side) <= WORKER_CLEARANCE
    )
    front, left, right, back = (
        ray * RAY_RANGE for ray in (front_ray, left_ray, right_ray, back_ray)
    )
    if avoidance["turns_left"]:
        avoidance["turns_left"] -= 1
        return avoidance["turn"]

    if avoidance["turn"] is not None:
        # After turning away, the obstacle is on the opposite side.
        obstacle_side = right if avoidance["turn"] == LEFT else left
        if avoidance["moves"] >= DETOUR_STEPS and obstacle_side >= REJOIN_CLEARANCE:
            # Turn toward the target and recheck the front ray in that direction.
            avoidance["turn"] = None
            avoidance["rejoining"] = True
        elif obstacle_side < FRONT_CLEARANCE and front > FRONT_CLEARANCE:
            # A clear center ray can still leave too little room at a shelf corner.
            return avoidance["turn"]
        elif front > FRONT_CLEARANCE:
            if worker_blocks:
                return WAIT
            avoidance["moves"] += 1
            return FORWARD

    if avoidance["turn"] is None and abs(bearing) > TURN_THRESHOLD:
        return LEFT if bearing > 0 else RIGHT

    required_clearance = REJOIN_CLEARANCE if avoidance["rejoining"] else FRONT_CLEARANCE
    if avoidance["turn"] is None and front > required_clearance:
        if worker_blocks:
            return WAIT
        avoidance["rejoining"] = False
        return FORWARD

    # Side rays are at 90 degrees, so turn twice to face the chosen clearance.
    if max(left, right) > FRONT_CLEARANCE:
        turn = LEFT if left >= right else RIGHT
        avoidance.update(turn=turn, turns_left=1, moves=0, rejoining=False)
        return turn

    worker_clear = math.hypot(dx, dy) > WORKER_CLEARANCE + REVERSE_SPEED * TIME_STEP
    if back > BACK_CLEARANCE and worker_clear:
        return REVERSE
    return WAIT


def new_rule_based_policy():
    """Start each mission in normal mode with no active detour."""
    avoidance = {"turn": None, "turns_left": 0, "moves": 0, "rejoining": False}
    return partial(rule_based_policy, avoidance=avoidance)


def evaluate_policy(policy, episode_seeds, *, policy_factory=None):
    """Return one record per mission for a policy that accepts an observation."""
    results = []
    with ForkliftEnv() as env:
        for episode_seed in episode_seeds:
            observation, info = env.reset(seed=episode_seed)
            episode_policy = policy_factory() if policy_factory is not None else policy
            total_reward = 0.0
            while True:
                if not env.observation_space.contains(observation):
                    raise ValueError(f"Invalid observation in mission {episode_seed}")
                action = episode_policy(observation)
                if not env.action_space.contains(action):
                    raise ValueError(f"Invalid action {action} in mission {episode_seed}")
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break

            if not env.observation_space.contains(observation):
                raise ValueError(f"Invalid final observation in mission {episode_seed}")
            if info["end_reason"] not in ("delivered", "collision", "timeout"):
                raise ValueError(f"Unexpected outcome in mission {episode_seed}: {info}")
            results.append({
                "scenario": info["scenario"],
                "picked_up": info["picked_up"],
                "success": info["success"],
                "collision": info["collision"],
                "timeout": info["end_reason"] == "timeout",
                "total_reward": total_reward,
                "steps": info["steps"],
            })
    return results


def print_results(results_by_policy):
    headings = (
        f"{'Policy':<12} {'Scenario':<8} {'Missions':>8} {'Pickups':>8} {'Deliveries':>11}"
        f" {'Collisions':>11} {'Timeouts':>8} {'Success Rate':>12}"
        f" {'Avg Reward':>11} {'Avg Steps':>10}"
    )
    print(headings)
    for name, results in results_by_policy:
        print_result_row(name, "Overall", results)
        for scenario in SCENARIOS:
            subset = [episode for episode in results if episode["scenario"] == scenario]
            print_result_row(name, scenario, subset)


def print_result_row(name, scenario, results):
    missions = len(results)
    if not missions:
        print(f"{name:<12} {scenario:<8} {0:>8}  (no missions sampled)")
        return
    pickups = sum(episode["picked_up"] for episode in results)
    deliveries = sum(episode["success"] for episode in results)
    collisions = sum(episode["collision"] for episode in results)
    timeouts = sum(episode["timeout"] for episode in results)
    success_rate = 100 * deliveries / missions
    avg_reward = sum(episode["total_reward"] for episode in results) / missions
    avg_steps = sum(episode["steps"] for episode in results) / missions
    print(
        f"{name:<12} {scenario:<8} {missions:>8} {pickups:>8} {deliveries:>11} {collisions:>11}"
        f" {timeouts:>8} {success_rate:>11.2f}% {avg_reward:>11.2f} {avg_steps:>10.2f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("both", "random", "rule"), default="both")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    episode_seeds = range(args.seed, args.seed + args.episodes)
    results = []
    if args.policy in ("both", "random"):
        policy = partial(random_policy, rng=np.random.default_rng(args.seed))
        results.append(("Random", evaluate_policy(policy, episode_seeds)))
    if args.policy in ("both", "rule"):
        records = evaluate_policy(None, episode_seeds, policy_factory=new_rule_based_policy)
        results.append(("Rule-based", records))
    print_results(results)


if __name__ == "__main__":
    main()

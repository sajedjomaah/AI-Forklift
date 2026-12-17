"""Train DQN and select a checkpoint on fixed deterministic validation missions."""

import argparse
import csv
from collections import Counter
from decimal import Decimal
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from evaluate_dqn import evaluate_validation
from forklift_env import ForkliftEnv, SCENARIOS


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
OUTCOMES = ("picked_up", "success", "collision", "timeout")
VALIDATION_INTERVAL = 25_000
CURRICULUM_BOUNDARIES = (50_000, 100_000)


class ScenarioCurriculum(gym.Wrapper):
    """Schedule training missions by transition count."""

    def __init__(self, env, seed):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)
        self.training_steps = 0
        self.starts = [Counter() for _ in range(3)]
        self.transitions = [Counter() for _ in range(3)]
        self.cutoffs = Counter()

    def reset(self, *, seed=None, options=None):
        if self.training_steps < CURRICULUM_BOUNDARIES[0]:
            self.stage = 0
            self.env.fixed_scenario = "A"
        elif self.training_steps < CURRICULUM_BOUNDARIES[1]:
            self.stage = 1
            self.env.fixed_scenario = str(self.rng.choice(("A", "B")))
        else:
            self.stage = 2
            self.env.fixed_scenario = None
        self.episode_started = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        scenario = info["scenario"]
        if not self.episode_started:
            self.starts[self.stage][scenario] += 1
            self.episode_started = True
        self.transitions[self.stage][scenario] += 1
        self.training_steps += 1

        # Reset an unfinished mission at a stage boundary. Keep its real reward
        # and mark the transition as truncated so SB3 can bootstrap from it.
        cutoff = self.training_steps in CURRICULUM_BOUNDARIES and not (terminated or truncated)
        if cutoff:
            self.cutoffs[self.training_steps] += 1
        info["curriculum_stage"] = self.stage + 1
        info["curriculum_cutoff"] = int(cutoff)
        return observation, reward, terminated, truncated or cutoff, info


class TrainingMetrics(BaseCallback):
    """Log completed episodes and summarize the episodes in each progress interval."""

    def __init__(self, env, episodes_csv, progress_csv, validation_csv, total_timesteps, run_name):
        super().__init__()
        self.env = env
        self.episodes_csv = episodes_csv
        self.progress_csv = progress_csv
        self.validation_csv = validation_csv
        self.total_timesteps = total_timesteps
        self.run_name = run_name
        self.scenario_counts = Counter()
        self.interval = []
        self.best_score = None
        self.best_step = None
        self.last_validation = 0
        self.validation_seconds = 0.0

    def _on_step(self):
        action = self.locals["actions"][0]
        observation = self.locals["new_obs"][0]
        info = self.locals["infos"][0]
        if not self.env.action_space.contains(action):
            raise ValueError(f"Invalid training action at timestep {self.num_timesteps}")
        if not self.env.observation_space.contains(observation):
            raise ValueError(f"Invalid training observation at timestep {self.num_timesteps}")

        if self.locals["dones"][0]:
            if not self.env.observation_space.contains(info["terminal_observation"]):
                raise ValueError(f"Invalid terminal observation at timestep {self.num_timesteps}")
            episode = info["episode"]
            record = {
                "timesteps": self.num_timesteps,
                "scenario": info["scenario"],
                "reward": episode["r"],
                "steps": episode["l"],
                "picked_up": int(info["picked_up"]),
                "success": int(info["success"]),
                "collision": int(info["collision"]),
                "timeout": int(info["end_reason"] == "timeout"),
            }
            for field in ("curriculum_stage", "curriculum_cutoff"):
                if field in info:
                    record[field] = info[field]
            self.episodes_csv.writerow(record)
            if not info.get("curriculum_cutoff"):
                self.interval.append(record)
                self.scenario_counts[info["scenario"]] += 1

        step = self.num_timesteps
        if step % VALIDATION_INTERVAL == 0 or step == self.total_timesteps:
            self.report_progress()
        return True

    def _on_rollout_start(self):
        # At this point SB3 has applied the gradient update for the previous rollout.
        step = self.model.num_timesteps
        if step and step % VALIDATION_INTERVAL == 0:
            self.validate()

    def _on_training_end(self):
        if self.model.num_timesteps != self.last_validation:
            self.validate()

    def validate(self):
        started = perf_counter()
        step = self.model.num_timesteps
        records = evaluate_validation(self.model)
        row = {"timesteps": step, "episodes": len(records)}
        for field in OUTCOMES:
            row[f"{field}_rate"] = sum(record[field] for record in records) / len(records)
        row["mean_reward"] = sum(record["total_reward"] for record in records) / len(records)
        row["mean_steps"] = sum(record["steps"] for record in records) / len(records)
        for scenario in SCENARIOS:
            missions = [record for record in records if record["scenario"] == scenario]
            row[f"success_{scenario}"] = sum(record["success"] for record in missions) / len(missions)

        checkpoint = MODEL_DIR / f"{self.run_name}_step{step}.zip"
        self.model.save(checkpoint)
        score = (row["success_rate"], row["mean_reward"])
        row["new_best"] = int(self.best_score is None or score > self.best_score)
        if row["new_best"]:
            self.best_score = score
            self.best_step = step
            self.model.save(MODEL_DIR / f"{self.run_name}_best.zip")
        self.validation_csv.writerow(row)
        self.last_validation = step
        self.validation_seconds += perf_counter() - started
        scenarios = " | ".join(f"{s} {row[f'success_{s}']:.1%}" for s in SCENARIOS)
        print(
            f"Validation {step:,} | delivery {row['success_rate']:.1%} | {scenarios}"
            f" | pickup {row['picked_up_rate']:.1%} | collision {row['collision_rate']:.1%}"
            f" | timeout {row['timeout_rate']:.1%} | reward {row['mean_reward']:.2f}"
            + (" | new best" if row["new_best"] else ""),
            flush=True,
        )

    def report_progress(self):
        count = len(self.interval)
        row = {"timesteps": self.num_timesteps, "episodes": count}
        for key, column in (("reward", "mean_reward"), ("steps", "mean_steps")):
            row[column] = sum(record[key] for record in self.interval) / count if count else ""
        for key in OUTCOMES:
            row[f"{key}_rate"] = (
                sum(record[key] for record in self.interval) / count if count else ""
            )
        self.progress_csv.writerow(row)
        message = f"{self.num_timesteps:,} timesteps | {count} completed episodes"
        if count:
            message += (
                f" | reward {row['mean_reward']:.2f} | steps {row['mean_steps']:.1f}"
                f" | pickup {row['picked_up_rate']:.1%} | delivery {row['success_rate']:.1%}"
                f" | collision {row['collision_rate']:.1%} | timeout {row['timeout_rate']:.1%}"
            )
        print(message, flush=True)
        self.interval.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--target-update-interval", type=int, default=1_000)
    parser.add_argument("--exploration-fraction", type=float, default=0.3)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--network-width", type=int, default=128)
    parser.add_argument("--curriculum", action="store_true")
    args = parser.parse_args()
    if args.timesteps < 1 or args.seed < 0:
        parser.error("--timesteps must be positive and --seed must be nonnegative")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.target_update_interval < 1:
        parser.error("--target-update-interval must be positive")
    if not 0.0 <= args.exploration_fraction <= 1.0:
        parser.error("--exploration-fraction must be between 0 and 1")
    if args.buffer_size < 1:
        parser.error("--buffer-size must be positive")
    if args.network_width < 1:
        parser.error("--network-width must be positive")

    LOG_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    run_name = "dqn_300k" if args.timesteps == 300_000 else f"dqn_{args.timesteps}"
    if args.learning_rate != 1e-4:
        rate_label = format(Decimal(str(args.learning_rate)).normalize(), "e").replace("e-", "e")
        run_name = f"dqn_lr{rate_label}_seed{args.seed}"
        if args.timesteps != 300_000:
            run_name += f"_{args.timesteps}"
    elif args.seed != 42:
        run_name += f"_seed{args.seed}"
    if args.target_update_interval != 1_000:
        run_name += f"_target{args.target_update_interval}"
    if args.exploration_fraction != 0.3:
        fraction_label = str(args.exploration_fraction).replace(".", "")
        run_name += f"_explore{fraction_label}"
    if args.buffer_size != 100_000:
        thousands, remainder = divmod(args.buffer_size, 1_000)
        capacity_label = str(args.buffer_size) if remainder else f"{thousands}k"
        run_name = f"dqn_buffer{capacity_label}_{run_name.removeprefix('dqn_')}"
    if args.network_width != 128:
        run_name = f"dqn_net{args.network_width}_{run_name.removeprefix('dqn_')}"
    if args.curriculum:
        run_name = f"dqn_curriculum_{run_name.removeprefix('dqn_')}"
    final_path = MODEL_DIR / f"{run_name}_final.zip"
    best_path = MODEL_DIR / f"{run_name}_best.zip"
    if final_path.exists() or best_path.exists() or any(MODEL_DIR.glob(f"{run_name}_step*.zip")) or any(
        (LOG_DIR / f"{run_name}_{kind}.csv").exists()
        for kind in ("episodes", "progress", "validation")
    ):
        parser.error(f"Artifacts already exist for {run_name}")
    torch.set_num_threads(1)
    training_env = ForkliftEnv()
    if args.curriculum:
        training_env = ScenarioCurriculum(training_env, args.seed)
    with (
        Monitor(training_env) as env,
        (LOG_DIR / f"{run_name}_episodes.csv").open("w", newline="", buffering=1) as episode_file,
        (LOG_DIR / f"{run_name}_progress.csv").open("w", newline="", buffering=1) as progress_file,
        (LOG_DIR / f"{run_name}_validation.csv").open("w", newline="", buffering=1) as validation_file,
    ):
        episode_fields = ["timesteps", "scenario", "reward", "steps", *OUTCOMES]
        if args.curriculum:
            episode_fields.extend(("curriculum_stage", "curriculum_cutoff"))
        episodes = csv.DictWriter(episode_file, episode_fields)
        progress = csv.DictWriter(
            progress_file,
            ["timesteps", "episodes", "mean_reward", "mean_steps",
             *(f"{key}_rate" for key in OUTCOMES)],
        )
        episodes.writeheader()
        progress.writeheader()
        validation = csv.DictWriter(
            validation_file,
            [*progress.fieldnames, *(f"success_{scenario}" for scenario in SCENARIOS), "new_best"],
        )
        validation.writeheader()
        metrics = TrainingMetrics(env, episodes, progress, validation, args.timesteps, run_name)
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=5_000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=args.target_update_interval,
            exploration_fraction=args.exploration_fraction,
            exploration_final_eps=0.05,
            policy_kwargs=dict(net_arch=[args.network_width] * 2),
            verbose=1,
            seed=args.seed,
            device="cpu",
        )
        started = perf_counter()
        model.learn(total_timesteps=args.timesteps, callback=metrics, log_interval=None)
        duration = perf_counter() - started
        model.save(final_path)
        print(
            f"Completed {model.num_timesteps:,} timesteps in {duration:.2f} seconds "
            f"including {metrics.validation_seconds:.2f} seconds for validation and checkpoints."
        )
        print(f"Best validation checkpoint: {metrics.best_step:,} timesteps.")
        print("Completed episodes by scenario:", dict.fromkeys(SCENARIOS, 0) | metrics.scenario_counts)
        if args.curriculum:
            for stage, (starts, transitions) in enumerate(
                zip(training_env.starts, training_env.transitions), start=1
            ):
                print(f"Stage {stage} episode starts:", dict.fromkeys(SCENARIOS, 0) | starts)
                print(f"Stage {stage} transitions:", dict.fromkeys(SCENARIOS, 0) | transitions)
            print("Curriculum boundary truncations:", dict(training_env.cutoffs))
        print(f"Saved final model to {final_path}")
        print(f"Saved training metrics to {LOG_DIR}")


if __name__ == "__main__":
    main()

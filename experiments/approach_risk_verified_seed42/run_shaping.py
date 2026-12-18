"""Run the isolated seed-42 approach-risk experiment."""
import csv
from pathlib import Path
from time import perf_counter
import math
import os
import sys
import unittest

SOURCE = Path(os.environ["AI_FORKLIFT_SOURCE"])
PRIOR = SOURCE / "experiments/worker_relative_seed42"
sys.path.insert(0, str(PRIOR))
from run_experiment import (
    CONFIG, MODEL, SHA, STAGES, MonitorRun, digest, read_csv, saved, verify, write_csv,
)
import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from forklift_env import ForkliftEnv, MAX_STEPS, FORKLIFT_RADIUS, WORKER_RADIUS

ROOT = Path(__file__).parent
HORIZON = .5
CONTACT = .55
THRESHOLD = 1.15
COEFFICIENT = .10
GAMMA = .99

def worker_segment(x, vx, left, right):
    projected = x + HORIZON * vx
    edge = min(max(projected, left), right)
    reflected = 2 * edge - projected
    return min(x, edge, reflected), max(x, edge, reflected)

def potential(env):
    lo, hi = worker_segment(env.worker_x, env.worker_vx, env.worker_left, env.worker_right)
    x, y = env.position
    d = math.hypot(x - min(max(x, lo), hi), y - env.worker_y)
    return -COEFFICIENT * min(max((THRESHOLD - d) / .60, 0.), 1.)

class ApproachRiskReward(gym.Wrapper):
    """Opt-in reward transformation. State and action forwarding are unchanged."""
    def step(self, action):
        before = potential(self.env.unwrapped)
        obs, reward, terminated, truncated, info = self.env.step(action)
        after = 0. if terminated else potential(self.env.unwrapped)
        adjustment = GAMMA * after - before
        info.update(original_reward=reward, shaping_reward=adjustment)
        return obs, reward + adjustment, terminated, truncated, info

class Behavior(gym.Wrapper):
    """Record the established Scenario C crossing proxy and near-worker actions."""
    def __init__(self, env, outcomes=None):
        super().__init__(env)
        self.outcomes = outcomes

    def reset(self, *, seed=None, options=None):
        self.seed_value = seed
        self.metrics = dict(near_waits=0, near_reverses=0, crossings=0, approached=0)
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        e = self.env.unwrapped
        carrying_c = e.scenario == "C" and e.carrying
        if carrying_c and not self.metrics["crossings"]:
            x, y = e.position
            if (e.worker_left - CONTACT <= x <= e.worker_right + CONTACT
                    and e.worker_y - 1. <= y <= e.worker_y - CONTACT):
                self.metrics["approached"] = 1
            if y <= e.worker_y and (x - e.worker_x)**2 + (y - e.worker_y)**2 <= 1.:
                self.metrics["near_waits"] += int(action == 3)
                self.metrics["near_reverses"] += int(action == 4)
        obs, r, t, tr, info = self.env.step(action)
        if carrying_c and self.metrics["approached"] and not self.metrics["crossings"] and not info["collision"]:
            x, y = e.position
            if y >= e.worker_y + CONTACT and e.worker_left - CONTACT <= x <= e.worker_right + CONTACT:
                self.metrics["crossings"] = 1
        if t or tr:
            info["behavior"] = dict(self.metrics)
            if self.outcomes is not None:
                self.outcomes[self.seed_value] = info["behavior"]
        return obs, r, t, tr, info

class ShapingRun(MonitorRun):
    def __init__(self, folder):
        self.behavior = {}
        super().__init__(folder, lambda: Behavior(ForkliftEnv(), self.behavior))
        self.episode_base = self.episode_shaping = 0.
        self.interval_base = self.interval_shaping = 0.

    def _on_step(self):
        info = self.locals["infos"][0]
        self.episode_base += info["original_reward"]
        self.episode_shaping += info["shaping_reward"]
        self.interval_base += info["original_reward"]
        self.interval_shaping += info["shaping_reward"]
        if "episode" in info:
            self.episodes.append(dict(timesteps=self.num_timesteps, scenario=info["scenario"],
                steps=info["steps"], original_reward=self.episode_base,
                shaping_reward=self.episode_shaping, shaped_reward=self.episode_base + self.episode_shaping,
                end_reason=info["end_reason"], collision_kind=info["collision_kind"], **info["behavior"]))
            self.episode_base = self.episode_shaping = 0.
        return True

    def validate(self):
        super().validate()
        step = self.num_timesteps
        rows = read_csv(self.folder / f"step{step}_episodes.csv")
        assert len(rows) == len(self.behavior) == 600
        write_csv(self.folder / f"step{step}_behavior.csv",
                  [dict(seed=r["seed"], scenario=r["scenario"], **self.behavior[int(r["seed"])]) for r in rows])
        self.behavior.clear()
        path = self.folder / "training_rewards.csv"
        row = dict(timesteps=step, original_reward=self.interval_base,
                   shaping_reward=self.interval_shaping, shaped_reward=self.interval_base + self.interval_shaping)
        header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(row))
            if header:
                writer.writeheader()
            writer.writerow(row)
        self.interval_base = self.interval_shaping = 0.

class ShapingTests(unittest.TestCase):
    def test_geometry(self):
        for values, expected in [
            ((9., 1.2, 8.5, 11.4), (9., 9.6)),
            ((9., -1.2, 8.5, 11.4), (8.5, 9.)),
            ((11.3, 1.2, 8.5, 11.4), (10.9, 11.4)),
            ((11.4, 1.2, 8.5, 11.4), (10.8, 11.4)),
            ((8.6, -1.2, 8.5, 11.4), (8.5, 9.)),
        ]:
            np.testing.assert_allclose(worker_segment(*values), expected)

    def test_potential_bounds(self):
        with ForkliftEnv("C") as e:
            e.reset(seed=42)
            e.worker_x, e.worker_vx = 9., 1.2
            for offset, p in ((0., -.10), (.55, -.10), (.85, -.05), (1.15, 0.), (3., 0.)):
                e.position = (9.3, e.worker_y + offset)
                self.assertAlmostEqual(potential(e), p)

    def test_terminal_and_telescope(self):
        with ApproachRiskReward(ForkliftEnv("C")) as w:
            w.reset(seed=42)
            e = w.unwrapped
            e.position, e.heading = (9.,5.45), math.pi/2
            e.worker_x, e.worker_vx = 9., 1.2
            p0 = potential(e)
            terms = []
            for _ in range(8):
                _, r, term, trunc, info = w.step(0)
                terms.append(info["shaping_reward"])
                if term:
                    break
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertEqual(info["collision_kind"], "worker")
            self.assertEqual(info["original_reward"], -50.01)
            self.assertAlmostEqual(sum(GAMMA**k*f for k,f in enumerate(terms)), -p0)
            self.assertAlmostEqual(r, -50.01 + terms[-1])

    def test_delivery_terminal_and_timeout_final_observation(self):
        with ApproachRiskReward(ForkliftEnv("C")) as w:
            w.reset(seed=42)
            e = w.unwrapped
            e.position, e.heading = (10.,8.), math.pi/2
            e.carrying = True
            _, _, term, trunc, info = w.step(3)
            self.assertTrue(term and not trunc)
            self.assertEqual(info["end_reason"], "delivered")
        v = DummyVecEnv([lambda: ApproachRiskReward(ForkliftEnv("C"))])
        try:
            v.seed(42)
            v.reset()
            e = v.envs[0].unwrapped
            e.position, e.worker_x, e.worker_vx = (9.,5.60), 8.8, 1.2
            e.steps = MAX_STEPS-1
            p0 = potential(e)
            obs, rewards, done, infos = v.step(np.array([3]))
            info = infos[0]
            self.assertTrue(done[0] and info["TimeLimit.truncated"])
            self.assertAlmostEqual(info["shaping_reward"], GAMMA*p0-p0)
            self.assertNotEqual(info["terminal_observation"].tobytes(), obs[0].tobytes())
            self.assertAlmostEqual(info["terminal_observation"][0], .75)
            model = sb3.DQN("MlpPolicy", v, buffer_size=5, device="cpu", seed=42)
            model._last_obs = obs.copy()
            model._store_transition(model.replay_buffer, np.array([[3]]), obs, rewards, done, infos)
            np.testing.assert_array_equal(model.replay_buffer.next_observations[0,0], info["terminal_observation"])
            self.assertEqual(model.replay_buffer.timeouts[0,0], 1.)
            timeout_sample = model.replay_buffer._get_samples(np.array([0]))
            self.assertEqual(timeout_sample.dones.item(), 0.)
            np.testing.assert_array_equal(timeout_sample.next_observations.cpu().numpy()[0],
                                          info["terminal_observation"])

            e.position, e.worker_x, e.worker_vx = (9.,6.4), 9., 1.2
            before = potential(e)
            previous_obs = e._observation()[None, :]
            obs, rewards, done, infos = v.step(np.array([3]))
            info = infos[0]
            self.assertTrue(done[0])
            self.assertFalse(info["TimeLimit.truncated"])
            self.assertEqual(info["collision_kind"], "worker")
            self.assertAlmostEqual(info["shaping_reward"], -before)
            model._last_obs = previous_obs
            model._store_transition(model.replay_buffer, np.array([[3]]), obs, rewards, done, infos)
            terminal_sample = model.replay_buffer._get_samples(np.array([1]))
            self.assertEqual(model.replay_buffer.timeouts[1,0], 0.)
            self.assertEqual(terminal_sample.dones.item(), 1.)
            np.testing.assert_array_equal(terminal_sample.next_observations.cpu().numpy()[0],
                                          info["terminal_observation"])
        finally:
            v.close()

    def test_seeded_trajectory_parity(self):
        rng = np.random.default_rng(8)
        with ForkliftEnv() as a, Behavior(ApproachRiskReward(ForkliftEnv())) as b:
            self.assertEqual(a.observation_space, b.observation_space)
            self.assertEqual(a.action_space, b.action_space)
            for seed in range(30):
                oa, ia = a.reset(seed=seed)
                ob, ib = b.reset(seed=seed)
                np.testing.assert_array_equal(oa, ob)
                self.assertEqual(ia, ib)
                p0 = potential(a)
                discounted = 0.
                for k in range(MAX_STEPS):
                    action = int(rng.integers(5))
                    oa, r, t, tr, ia = a.step(action)
                    ob, s, tt, trr, ib = b.step(action)
                    np.testing.assert_array_equal(oa, ob)
                    self.assertEqual((t,tr), (tt,trr))
                    self.assertEqual(ia, {key:ib[key] for key in ia})
                    self.assertEqual(a.__dict__, {**b.unwrapped.__dict__, "_np_random":a.np_random})
                    self.assertEqual(a.np_random.bit_generator.state, b.unwrapped.np_random.bit_generator.state)
                    self.assertEqual(r, ib["original_reward"])
                    self.assertAlmostEqual(s, r + ib["shaping_reward"])
                    discounted += GAMMA**k * ib["shaping_reward"]
                    if t or tr:
                        self.assertAlmostEqual(discounted, -p0 + (GAMMA**(k+1)*potential(a) if tr else 0.))
                        break

def main():
    torch.set_num_threads(1)
    assert sb3.__version__ == "2.9.2"
    assert CONFIG["gamma"] == GAMMA and FORKLIFT_RADIUS + WORKER_RADIUS == CONTACT
    assert digest(MODEL) == SHA
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
        ["test_env", "test_worker_relative_env", "__main__.ShapingTests"]))
    if not result.wasSuccessful():
        raise SystemExit("Verification failed. Training was not started.")
    frozen = sb3.DQN.load(MODEL, device="cpu")
    verify(frozen,16)
    with ForkliftEnv() as env:
        obs, _ = env.reset(seed=60001)
        for _ in range(53):
            obs, _, t, tr, info = env.step(int(frozen.predict(obs, deterministic=True)[0].item()))
            if t or tr:
                break
        assert info["scenario"] == "C" and info["steps"] == 53 and info["collision_kind"] == "worker"
    del frozen
    saved(ROOT/"configuration.json", {**CONFIG, "width":16, "timesteps":300000, "policy":"MlpPolicy",
          "scenario_probabilities":{"A":1/3,"B":1/3,"C":1/3}, "torch_threads":1, "sb3":sb3.__version__,
          "eval_interval":25000, "eval_seeds":[60000,60599], "frozen_sha256":SHA, "tests_passed":result.testsRun,
          "horizon":HORIZON, "contact_radius":CONTACT, "risk_threshold":THRESHOLD, "coefficient":COEFFICIENT,
          "forecast":"Point-to-segment clearance with exact patrol reflection",
          "behavior":"While carrying in C before counted crossing, wait/reverse within 1 unit of worker and at or south of patrol. Approach within the expanded patrol x bounds and 0.55 to 1 units south. First collision-free completion inside those x bounds and at least 0.55 north."})
    print("Verification passed. Starting the single shaped run.", flush=True)
    folder = ROOT/"shaped16"
    folder.mkdir()
    with Monitor(Behavior(ApproachRiskReward(ForkliftEnv()))) as env:
        model = sb3.DQN("MlpPolicy",env,**CONFIG)
        verify(model,16)
        callback = ShapingRun(folder)
        model.learn(total_timesteps=300000,callback=callback,log_interval=None)
        assert [m["timesteps"] for m in callback.metrics] == list(STAGES)
        write_csv(folder/"training_episodes.csv",callback.episodes)
        saved(folder/"duration.json",dict(wall_seconds=perf_counter()-callback.started,
              eval_save_seconds=callback.eval_seconds,num_timesteps=model.num_timesteps))
    assert digest(MODEL)==SHA
    print("Completed shaped16.", flush=True)

if __name__ == "__main__":
    main()


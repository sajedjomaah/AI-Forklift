"""Seed-42 experiment with C-heavy sampling and observational telemetry."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import csv
import hashlib
import json
import os
import sys
import unittest

SOURCE=Path(os.environ["AI_FORKLIFT_SOURCE"])
PRIOR=SOURCE/"experiments/worker_relative_seed42"
sys.path[:0]=[str(SOURCE),str(PRIOR)]
from run_experiment import CONFIG, MODEL, SHA, STAGES, MonitorRun, digest, saved, write_csv
import gymnasium as gym
import numpy as np
import torch
import stable_baselines3 as sb3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.monitor import Monitor
from forklift_env import ForkliftEnv,FORKLIFT_RADIUS,WORKER_RADIUS,MAX_STEPS
from baselines import new_rule_based_policy

ROOT=Path(__file__).parent
SCENARIOS=("A","B","C")
WEIGHTS=(.25,.25,.50)
INDEX={s:i for i,s in enumerate(SCENARIOS)}
CLEARANCE=FORKLIFT_RADIUS+WORKER_RADIUS
NEAR_WORKER=1.0
APPROACH_DEPTH=1.0

class WeightedScenarioEnv(ForkliftEnv):
    """Sample a template per reset only when weights were explicitly supplied."""
    def __init__(self,scenario=None,weights=None):
        super().__init__(scenario=scenario)
        self.weights=weights
        if weights is not None:
            p=np.asarray(weights,dtype=float)
            if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(sum(p),1):
                raise ValueError("Expected three nonnegative probabilities summing to one.")
            self.weights=tuple(p/sum(p))
    def reset(self,seed=None,options=None):
        if self.fixed_scenario is not None or self.weights is None:
            return super().reset(seed=seed,options=options)
        # Seed with the existing Gymnasium RNG, then make exactly one template draw.
        gym.Env.reset(self,seed=seed)
        self.fixed_scenario=str(self.np_random.choice(SCENARIOS,p=self.weights))
        try:
            return super().reset(seed=None,options=options)
        finally:
            self.fixed_scenario=None

class CrossingTelemetry(gym.Wrapper):
    """Count behavior without changing actions, observations, rewards or RNG."""
    def __init__(self,env):
        super().__init__(env)
        self.counts=Counter()
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        self.started=False
        self.approached=self.waited=self.crossed=False
        return obs,info
    def step(self,action):
        base=self.env
        case=base.scenario
        if not self.started:
            self.counts[f"{case}_episode_starts"]+=1
            self.started=True
        carrying=base.carrying
        if case=="C" and carrying and not self.crossed:
            x,y=base.position
            in_lane=base.worker_left-CLEARANCE<=x<=base.worker_right+CLEARANCE
            # An approach starts on the south side, between 0.55 and 1.0 units from the patrol line.
            if in_lane and base.worker_y-APPROACH_DEPTH<=y<=base.worker_y-CLEARANCE:
                if not self.approached:
                    self.counts["C_approach_episodes"]+=1
                self.approached=True
            near=action==3 and y<=base.worker_y and (x-base.worker_x)**2+(y-base.worker_y)**2<=NEAR_WORKER**2
            if near:
                self.counts["C_near_worker_wait_actions"]+=1
                if self.approached:
                    self.waited=True
        out=base.step(action)
        _,_,terminated,truncated,info=out
        self.counts[f"{case}_transitions"]+=1
        if terminated or truncated:
            self.counts[f"{case}_episodes_completed"]+=1
        if case=="C":
            self.counts["C_worker_collisions"]+=int(info["collision_kind"]=="worker")
            x,y=base.position
            if (carrying and self.approached and not self.crossed and not info["collision"]
                    and y>=base.worker_y+CLEARANCE
                    and base.worker_left-CLEARANCE<=x<=base.worker_right+CLEARANCE):
                self.crossed=True
                self.counts["C_crossings"]+=1
                self.counts["C_approach_wait_cross_sequences"]+=int(self.waited)
        return out

class ReplayTelemetry(ReplayBuffer):
    """Capture tags for the slots SB3 writes and the indices SB3 already drew."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.n_envs!=1: raise ValueError("Replay telemetry expects one environment.")
        self.tags=np.empty(self.buffer_size,dtype=np.int8)
        self.sampled=np.zeros(3,dtype=np.int64)
    def add(self,obs,next_obs,action,reward,done,infos):
        slot=self.pos
        super().add(obs,next_obs,action,reward,done,infos)
        self.tags[slot]=INDEX[infos[0]["scenario"]]
    def _get_samples(self,batch_inds,env=None):
        samples=super()._get_samples(batch_inds,env)
        self.sampled+=np.bincount(self.tags[batch_inds],minlength=3)
        return samples
    def resident(self):
        return np.bincount(self.tags[:self.size()],minlength=3)

class WeightedRun(MonitorRun):
    def __init__(self,folder,telemetry):
        super().__init__(folder,ForkliftEnv)
        self.telemetry=telemetry
        self.previous=Counter()
    def validate(self):
        super().validate()
        step=self.num_timesteps
        replay=self.model.replay_buffer
        counts=Counter(self.telemetry.counts)
        assert sum(counts[f"{s}_transitions"] for s in SCENARIOS)==step
        assert replay.sampled.sum()==self.model._n_updates*64
        resident=replay.resident()
        assert resident.sum()==min(step,200000)
        for i,scenario in enumerate(SCENARIOS):
            counts[f"replay_resident_{scenario}"]=int(resident[i])
            counts[f"minibatch_draws_{scenario}"]=int(replay.sampled[i])
        keys=[f"{s}_{kind}" for s in SCENARIOS for kind in ("episode_starts","episodes_completed","transitions")]
        keys+=["C_worker_collisions","C_near_worker_wait_actions","C_approach_episodes","C_crossings",
               "C_approach_wait_cross_sequences"]
        keys += [f"{kind}_{s}" for kind in ("replay_resident","minibatch_draws") for s in SCENARIOS]
        row={"timesteps":step,**{k:counts[k] for k in keys}}
        row.update({k+"_interval":counts[k]-self.previous[k] for k in keys if not k.startswith("replay_resident")})
        path=self.folder/"telemetry.csv"
        header=not path.exists()
        with path.open("a",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,list(row))
            if header:writer.writeheader()
            writer.writerow(row)
        self.previous=counts

class SamplerTests(unittest.TestCase):
    def test_sampling_reproducibility_and_frequencies(self):
        with WeightedScenarioEnv(weights=WEIGHTS) as a,WeightedScenarioEnv(weights=WEIGHTS) as b:
            counts=Counter()
            for i in range(3000):
                oa,ia=a.reset(seed=42 if i==0 else None)
                ob,ib=b.reset(seed=42 if i==0 else None)
                self.assertEqual(ia,ib)
                np.testing.assert_array_equal(oa,ob)
                counts[ia["scenario"]]+=1
            for scenario,p in zip(SCENARIOS,WEIGHTS):
                self.assertLess(abs(counts[scenario]/3000-p),.035)
            print("Weighted reset sample",counts,flush=True)
    def test_default_uniform_and_pinned(self):
        for scenario in (None,*SCENARIOS):
            with self.subTest(scenario=scenario), ForkliftEnv(scenario) as a, \
                    WeightedScenarioEnv(scenario,weights=WEIGHTS if scenario else None) as b:
                for seed in range(12):
                    oa,ia=a.reset(seed=seed);ob,ib=b.reset(seed=seed)
                    np.testing.assert_array_equal(oa,ob);self.assertEqual(ia,ib)
    def test_telemetry_and_weighted_transition_parity(self):
        for seed in range(12):
            with CrossingTelemetry(WeightedScenarioEnv(weights=WEIGHTS)) as a,ForkliftEnv() as b:
                oa,ia=a.reset(seed=seed)
                # Compare precisely the same physical reset by copying its seeded state for this test.
                b.reset(seed=seed)
                b.__dict__.update(a.unwrapped.__dict__)
                np.testing.assert_array_equal(oa,b._observation())
                p=new_rule_based_policy()
                for _ in range(MAX_STEPS):
                    action=p(oa)
                    oa,*ta=a.step(action);ob,*tb=b.step(action)
                    np.testing.assert_array_equal(oa,ob);self.assertEqual(ta,tb)
                    for name in ("position","heading","worker_x","worker_vx","carrying"):
                        self.assertEqual(getattr(a.unwrapped,name),getattr(b,name))
                    if any(ta[1:3]):break
                else:self.fail("Episode exceeded its limit")
                self.assertEqual(a.counts[ia["scenario"]+"_transitions"],b.steps)
    def test_behavior_event_thresholds(self):
        with CrossingTelemetry(WeightedScenarioEnv("C",WEIGHTS)) as e:
            e.reset(seed=42)
            b=e.unwrapped
            b.position=(9.,5.65);b.heading=np.pi/2;b.worker_x=9.;b.worker_vx=1.2
            b.carrying=b.picked_up=True
            e.step(3)
            self.assertEqual(e.counts["C_near_worker_wait_actions"],1)
            for _ in range(17):e.step(3)
            for _ in range(7):e.step(0)
            self.assertEqual(e.counts["C_crossings"],1)
            self.assertEqual(e.counts["C_approach_wait_cross_sequences"],1)
            self.assertEqual(e.counts["C_worker_collisions"],0)
    def test_replay_slots_and_unchanged_sampling(self):
        with ForkliftEnv() as env:
            a=ReplayBuffer(5,env.observation_space,env.action_space,device="cpu",n_envs=1)
            b=ReplayTelemetry(5,env.observation_space,env.action_space,device="cpu",n_envs=1)
            for i,scenario in enumerate("ABCABCC"):
                o=np.full((1,16),i/10,dtype=np.float32)
                for r in (a,b):r.add(o,o+.01,np.array([[i%5]]),np.array([i]),np.array([i%2]),[{"scenario":scenario}])
            self.assertEqual(b.resident().tolist(),[1,1,3])
            rng=np.random.get_state()
            first=a.sample(64);final_rng=np.random.get_state()
            np.random.set_state(rng)
            second=b.sample(64)
            self.assertTrue(all((x is y) if x is None or y is None else torch.equal(x,y) for x,y in zip(first,second)))
            self.assertTrue(all(np.array_equal(x,y) for x,y in zip(final_rng,np.random.get_state())))
            self.assertEqual(int(b.sampled.sum()),64)

def main():
    assert digest(MODEL)==SHA and sb3.__version__=="2.9.2"
    torch.set_num_threads(1)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
        ["test_env","test_worker_relative_env","__main__.SamplerTests"]))
    assert result.wasSuccessful()
    frozen=sb3.DQN.load(MODEL,device="cpu")
    assert frozen.observation_space.shape==(16,) and frozen.target_update_interval==1000
    with ForkliftEnv() as env:
        obs,_=env.reset(seed=50002)
        for _ in range(51):
            obs,_,t,tr,info=env.step(int(frozen.predict(obs,deterministic=True)[0].item()))
            if t or tr:break
        assert info["scenario"]=="C" and info["steps"]==51 and info["collision_kind"]=="worker"
    del frozen
    saved(ROOT/"configuration.json",{**CONFIG,"replay_buffer_class":"ReplayTelemetry with unchanged SB3 sampling",
        "width":16,"scenario_weights":dict(zip(SCENARIOS,WEIGHTS)),"timesteps":300000,
        "eval_seeds":[60000,60599],"eval_interval":25000,"frozen_checkpoint_sha256":SHA,
        "tested":result.testsRun,"thresholds":{
            "approach":"Carrying in C, x within patrol x bounds expanded by 0.55, y 0.55 to 1.0 units south of patrol.",
            "near_wait":"Action 3 before first counted crossing, carrying, at or south of patrol, worker within 1.0 unit at action start.",
            "crossing":"After approach, reach 0.55 units north of patrol while carrying at action start and within expanded patrol x bounds, on a collision-free step. Count once per episode.",
            "sequence":"Counted crossing after a near-worker wait recorded on or after approach."}})
    print("Tests and frozen replay verified. Starting the single weighted training run.",flush=True)
    folder=ROOT/"weighted16"
    folder.mkdir()
    telemetry=CrossingTelemetry(WeightedScenarioEnv(weights=WEIGHTS))
    with Monitor(telemetry) as env:
        config=dict(CONFIG, replay_buffer_class=ReplayTelemetry)
        model=sb3.DQN("MlpPolicy",env,**config)
        assert model.num_timesteps==0 and model.observation_space.shape==(16,) and model.action_space.n==5
        callback=WeightedRun(folder,telemetry)
        model.learn(total_timesteps=300000,callback=callback,log_interval=None)
        assert [m["timesteps"] for m in callback.metrics]==list(STAGES)
        write_csv(folder/"training_episodes.csv",callback.episodes)
        saved(folder/"duration.json",dict(wall_seconds=perf_counter()-callback.started,
              eval_save_seconds=callback.eval_seconds,num_timesteps=model.num_timesteps))
        print("Completed weighted16",perf_counter()-callback.started,flush=True)
    assert digest(MODEL)==SHA

if __name__=="__main__":main()


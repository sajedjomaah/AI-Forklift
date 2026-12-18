import csv
import hashlib
import inspect
import json
from pathlib import Path
from contextlib import ExitStack
from functools import partial
from time import perf_counter
import os
import sys

SOURCE=Path(os.environ["AI_FORKLIFT_SOURCE"])
sys.path.insert(0,str(SOURCE))
sys.modules["tensorflow"]=None  # TensorBoard is not used in the original training configuration.
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
import torch
import stable_baselines3 as sb3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from baselines import new_rule_based_policy
from forklift_env import ForkliftEnv, MAX_STEPS
from worker_relative_env import WorkerRelativeEnv

ROOT=Path(__file__).parent
SEEDS=range(60000,60600)
STAGES=range(25000,300001,25000)
MODEL=SOURCE/"models/dqn_buffer200k_300k_best.zip"
SHA="77e56741190026941391084df3b68fe348625418372c8e76dc8e5f8368441ef2"
CONFIG=dict(learning_rate=1e-4,buffer_size=200000,learning_starts=5000,batch_size=64,
    tau=1.0,gamma=.99,train_freq=4,gradient_steps=1,target_update_interval=1000,
    exploration_fraction=.3,exploration_initial_eps=1.0,exploration_final_eps=.05,
    optimize_memory_usage=False,n_steps=1,max_grad_norm=10,stats_window_size=100,
    replay_buffer_class=None,replay_buffer_kwargs=None,policy_kwargs=dict(net_arch=[128,128]),
    verbose=1,seed=42,device="cpu",tensorboard_log=None)
FIELDS="seed scenario success worker_collision collision timeout pickup reward steps end_reason collision_kind".split()
REF={}
episode_keys={}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def saved(p,data):
    with p.open("x",encoding="utf8") as stream: json.dump(data,stream,indent=2,default=str)
def write_csv(path, rows, fields=None):
    with path.open("x",newline="",encoding="utf8") as f:
        out=csv.DictWriter(f,fields or list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def verify(model,w):
    assert model.observation_space.shape==(w,) and model.action_space.n==5
    for k in CONFIG:
        if k in ("device","replay_buffer_class","replay_buffer_kwargs","stats_window_size","train_freq"):
            continue
        assert getattr(model,k)==CONFIG[k],(k,getattr(model,k))
    assert model.train_freq.frequency==4 and model.train_freq.unit.value=="step"
    assert model._stats_window_size==100 and str(model.device)=="cpu"
    assert model.replay_buffer.handle_timeout_termination
    assert not model.use_sde and model.action_noise is None
    assert type(model.replay_buffer).__name__=="ReplayBuffer" and not model.replay_buffer_kwargs

def evaluate(model,env_type=ForkliftEnv):
    rows=[None]*len(SEEDS)
    with ExitStack() as stack:
        envs=[stack.enter_context(env_type()) for _ in SEEDS]
        active=[]
        for k,(seed,env) in enumerate(zip(SEEDS,envs)):
            o,info=env.reset(seed=seed)
            original=(info["scenario"],o[:16].tobytes())
            assert episode_keys.setdefault(seed,original)==original
            active.append((k,o,0.0))
        rule=[new_rule_based_policy() for _ in SEEDS] if model is None else None
        for _ in range(MAX_STEPS):
            if not active: break
            obs=np.stack([o for _,o,_ in active])
            actions=model.predict(obs,deterministic=True)[0] if model is not None else [
                rule[k](o) for k,o,_ in active]
            next_active=[]
            for (k,_,total),a in zip(active,actions):
                o,r,t,tr,i=envs[k].step(int(a))
                total+=r
                if t or tr:
                    rows[k]=dict(seed=SEEDS[k],scenario=i["scenario"],success=int(i["success"]),
                        worker_collision=int(i["collision_kind"]=="worker"),collision=int(i["collision"]),
                        timeout=int(i["end_reason"]=="timeout"),pickup=int(i["picked_up"]),reward=total,
                        steps=i["steps"],end_reason=i["end_reason"],collision_kind=i["collision_kind"] or "")
                else:
                    next_active.append((k,o,total))
            active=next_active
    assert all(rows) and all(sum(r[key] for key in ("success","collision","timeout"))==1 for r in rows)
    return rows

def rates(rows):
    result={}
    for sc in ("overall","A","B","C"):
        rs=rows if sc=="overall" else [r for r in rows if r["scenario"]==sc]
        result[sc+"_n"]=len(rs)
        for key in ("success","worker_collision","timeout","reward","steps"):
            result[sc+"_"+key]=sum(r[key] for r in rs)/len(rs)
    return result

class MonitorRun(BaseCallback):
    def __init__(self,folder,env_type):
        super().__init__()
        self.folder=folder
        self.env_type=env_type
        self.losses=[]
        self.last_update=0
        self.eval_seconds=0.
        self.started=perf_counter()
        self.metrics=[]
        self.episodes=[]
    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append(dict(timesteps=self.num_timesteps,scenario=info["scenario"],
                    reward=info["episode"]["r"],steps=info["episode"]["l"],success=int(info["success"]),
                    worker_collision=int(info["collision_kind"]=="worker"),end_reason=info["end_reason"]))
        return True
    def collect_loss(self):
        if self.model._n_updates!=self.last_update:
            assert self.model._n_updates==self.last_update+1
            self.losses.append(self.model.logger.name_to_value["train/loss"])
            self.last_update=self.model._n_updates
    def _on_rollout_start(self):
        self.collect_loss()
        if self.num_timesteps in STAGES: self.validate()
    def _on_training_end(self):
        self.collect_loss()
        if not self.metrics or self.metrics[-1]["timesteps"]!=self.num_timesteps:
            self.validate()
    def validate(self):
        start=perf_counter()
        step=self.num_timesteps
        rng=np.random.get_state()
        torch_rng=torch.random.get_rng_state()
        rows=evaluate(self.model,self.env_type)
        assert all(np.array_equal(a,b) for a,b in zip(rng,np.random.get_state()))
        assert torch.equal(torch_rng,torch.random.get_rng_state())
        self.model.save(self.folder/f"step{step}.zip")
        write_csv(self.folder/f"step{step}_episodes.csv",rows,FIELDS)
        self.eval_seconds+=perf_counter()-start
        metrics=dict(timesteps=step,optimizer_updates=self.last_update,
            mean_td_loss=float(np.mean(self.losses)),last_td_loss=self.losses[-1],
            exploration_rate=self.model.exploration_rate,
            elapsed_seconds=perf_counter()-self.started,eval_save_seconds=self.eval_seconds,**rates(rows))
        self.losses.clear()
        self.metrics.append(metrics)
        p=self.folder/"learning_curve.csv"
        header=not p.exists()
        with p.open("a",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,list(metrics))
            if header:writer.writeheader()
            writer.writerow(metrics)
        print(self.folder.name,step,"overall",round(metrics["overall_success"],4),"C",
              round(metrics["C_success"],4),"worker",round(metrics["C_worker_collision"],4),flush=True)

def main():
    torch.set_num_threads(1)
    assert sb3.__version__=="2.9.2"
    assert digest(MODEL)==SHA
    frozen=sb3.DQN.load(MODEL,device="cpu")
    verify(frozen,16)
    metadata={**CONFIG,"policy":"MlpPolicy","sb3":sb3.__version__,"torch":torch.__version__,
        "numpy":np.__version__,"n_envs":1,"torch_threads":1,"action_noise":None,"use_sde":False,
        "sde_sample_freq":-1,"use_sde_at_warmup":False,"replay_timeout_handling":True,
        "optimizer":type(frozen.policy.optimizer).__name__,
        "optimizer_defaults":{k:v for k,v in frozen.policy.optimizer.defaults.items()},
        "activation":frozen.policy.activation_fn.__name__,
        "loss":"SB3 smooth L1 (Huber)","validation_interval":25000,"timesteps":300000,
        "seed_audit":"Saved seed-bearing logs, code references and documented prior ranges checked. No recorded use of 60000?60599.",
        "frozen_checkpoint_sha256":SHA,"development_seeds":[60000,60599]}
    metadata["optimizer_defaults"]["lr"]=CONFIG["learning_rate"]
    saved(ROOT/"configuration.json",metadata)
    refs=ROOT/"references"
    refs.mkdir()
    for label,m in (("frozen_dqn",frozen),("rule_based",None)):
        rows=evaluate(m)
        write_csv(refs/f"{label}_episodes.csv",rows,FIELDS)
        saved(refs/f"{label}_summary.json",rates(rows))
        print(label,rates(rows),flush=True)
    del frozen
    for label,env_type,width in (("control16",ForkliftEnv,16),("treatment20",WorkerRelativeEnv,20)):
        folder=ROOT/label
        folder.mkdir()
        with Monitor(env_type()) as env:
            model=sb3.DQN("MlpPolicy",env,**CONFIG)
            verify(model,width)
            assert model.num_timesteps==0
            callback=MonitorRun(folder,env_type)
            model.learn(total_timesteps=300000,callback=callback,log_interval=None)
            assert [m["timesteps"] for m in callback.metrics]==list(STAGES)
            write_csv(folder/"training_episodes.csv",callback.episodes)
            saved(folder/"duration.json",dict(wall_seconds=perf_counter()-callback.started,
                  eval_save_seconds=callback.eval_seconds,num_timesteps=model.num_timesteps))
            print("Completed",label,perf_counter()-callback.started,flush=True)
    assert digest(MODEL)==SHA

if __name__=="__main__": main()

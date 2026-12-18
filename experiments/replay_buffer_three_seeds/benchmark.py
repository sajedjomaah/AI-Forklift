import os, sys, time, json, importlib.metadata
from pathlib import Path
from contextlib import ExitStack
sys.modules["tensorflow"]=None
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from forklift_env import ForkliftEnv
from evaluate_dqn import evaluate_validation
print("runtime",sys.version,torch.__version__,{p:importlib.metadata.version(p) for p in ("stable-baselines3","numpy","gymnasium","cloudpickle")},flush=True)
print("threads before",torch.get_num_threads(),torch.get_num_interop_threads(),"CUDA",torch.cuda.is_available(),"logical CPUs",os.cpu_count(),"TORCH CUDA build",torch.version.cuda,flush=True)
torch.set_num_threads(1)
if len(sys.argv)>1:torch.set_num_interop_threads(int(sys.argv[1]))
print("threads benchmark",torch.get_num_threads(),torch.get_num_interop_threads(),flush=True)
with Monitor(ForkliftEnv()) as env:
    m=DQN("MlpPolicy",env,learning_rate=.0001,buffer_size=100000,learning_starts=5000,
        batch_size=64,gamma=.99,train_freq=4,gradient_steps=1,target_update_interval=1000,
        exploration_fraction=.3,exploration_final_eps=.05,policy_kwargs=dict(net_arch=[128,128]),seed=456,device="cpu")
    w=time.perf_counter();c=time.process_time()
    m.learn(total_timesteps=8000,log_interval=None)
    print("8000 steps, 750 updates; wall/process CPU seconds",time.perf_counter()-w,time.process_time()-c,flush=True)
    w=time.perf_counter();c=time.process_time()
    rows=evaluate_validation(m)
    print("90 missions, wall/process CPU seconds",time.perf_counter()-w,time.process_time()-c,"total eval steps",sum(r["steps"] for r in rows),flush=True)
    print("policy fingerprint",__import__("hashlib").sha256(b"".join(x.detach().numpy().tobytes() for x in m.policy.state_dict().values())).hexdigest(),flush=True)


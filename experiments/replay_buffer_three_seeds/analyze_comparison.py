"""Verify and compare the six original-configuration replay-buffer runs."""
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
source = Path(os.environ["AI_FORKLIFT_SOURCE"])
steps = list(range(25000, 300001, 25000))
seeds = (42, 123, 456)
sizes = (100, 200)

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def write(name, rows):
    with (root / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def stem(seed, size):
    prefix = "dqn_" if size == 100 else "dqn_buffer200k_"
    return prefix + "300k" + ("" if seed == 42 else f"_seed{seed}")

def directory(seed):
    return root if seed == 456 else source

def model(seed, size, label):
    return directory(seed) / "models" / f"{stem(seed, size)}_{label}.zip"

def metadata(path):
    with ZipFile(path) as z:
        return json.loads(z.read("data")), z.read("system_info.txt").decode().strip()

def policy_hash(path):
    with ZipFile(path) as z:
        return hashlib.sha256(z.read("policy.pth")).hexdigest()

def duration(seed, size):
    path = directory(seed) / "logs" / f"{stem(seed,size)}_run.txt"
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    match = re.search(r"Completed 300,000 timesteps in ([0-9.]+) seconds including ([0-9.]+)", raw.decode(encoding,errors="replace"))
    assert match, path
    return tuple(float(x) for x in match.groups())

keys = ("learning_rate", "tau", "gamma", "train_freq", "gradient_steps", "batch_size",
        "target_update_interval", "learning_starts", "exploration_fraction", "exploration_initial_eps",
        "exploration_final_eps", "max_grad_norm", "n_steps", "optimize_memory_usage", "n_envs",
        "policy_kwargs", "replay_buffer_kwargs", "observation_space")
original, original_system = metadata(model(42,100,"final"))
runs, matrix, verification = {}, [], []
for seed in seeds:
    for size in sizes:
        prefix = stem(seed,size)
        data = read(directory(seed)/"logs"/f"{prefix}_validation.csv")
        assert [int(r["timesteps"]) for r in data] == steps
        assert all(int(r["episodes"]) == 90 for r in data)
        runs[seed,size] = {int(r["timesteps"]):r for r in data}
        best = max(data,key=lambda r:(float(r["success_rate"]),float(r["mean_reward"])))
        best_step = int(best["timesteps"])
        for label,t in [("best",best_step),("final",300000)]+[(f"step{s}",s) for s in steps]:
            path = model(seed,size,label)
            saved, system = metadata(path)
            assert saved["seed"] == seed and saved["buffer_size"] == size*1000 and saved["num_timesteps"] == t
            assert saved["_total_timesteps"] == 300000 and saved["action_space"]["n"] == "5"
            assert all(saved[k]==original[k] for k in keys)
            assert system.splitlines()[1:] == original_system.splitlines()[1:]
            if seed == 456:
                assert system.splitlines()[0] == "- OS: Windows-10-10.0.26300-SP0 10.0.26300"
        assert policy_hash(model(seed,size,"best")) == policy_hash(model(seed,size,f"step{best_step}"))
        assert policy_hash(model(seed,size,"final")) == policy_hash(model(seed,size,"step300000"))
        wall, validation = duration(seed,size)
        matrix.append(dict(seed=seed,buffer_capacity=size*1000,best_timestep=best_step,
            best_success=float(best["success_rate"]),step275000_success=float(data[-2]["success_rate"]),
            final_success=float(data[-1]["success_rate"]),wall_seconds=wall,validation_seconds=validation))

for seed in seeds:
    a,b = [read(directory(seed)/"logs"/f"{stem(seed,size)}_episodes.csv") for size in sizes]
    for step in steps[:4]:
        left,right = [policy_hash(model(seed,size,f"step{step}")) for size in sizes]
        episodes_a = [r for r in a if int(r["timesteps"])<=step]
        episodes_b = [r for r in b if int(r["timesteps"])<=step]
        validations_match = runs[seed,100][step] == runs[seed,200][step]
        assert left==right and episodes_a==episodes_b and validations_match, (seed,step)
        verification.append(dict(seed=seed,timesteps=step,matching_completed_episodes=len(episodes_a),
            policy_sha256=left,policy_match=True,episode_records_match=True,validation_match=True))
frozen = hashlib.sha256((source/"models/dqn_buffer200k_300k_best.zip").read_bytes()).hexdigest()
assert frozen == "77e56741190026941391084df3b68fe348625418372c8e76dc8e5f8368441ef2"
write("six_run_matrix.csv",matrix)
write("reproducibility.csv",verification)

fields = ("success_rate","success_A","success_B","success_C","picked_up_rate","collision_rate",
          "timeout_rate","mean_reward","mean_steps")
curve, aggregate = [], []
for t in steps:
    for seed in seeds:
        a,b = (runs[seed,size][t] for size in sizes)
        row = dict(timesteps=t,seed=seed)
        for k in fields:
            row[f"100k_{k}"],row[f"200k_{k}"] = float(a[k]),float(b[k])
            row[f"delta_{k}"] = float(b[k])-float(a[k])
        curve.append(row)
    block = [r for r in curve if r["timesteps"]==t]
    for field in fields:
        aggregate.append(dict(timesteps=t,metric=field,**{
            f"{key}_{stat.__name__}":stat(r[f"{key}_{field}"] for r in block)
            for key in ("100k","200k","delta") for stat in (mean,stdev)}))
write("matched_learning_curves.csv",curve)
write("three_seed_curve_statistics.csv",aggregate)

summary = []
for key in ("best_success","step275000_success","final_success"):
    a,b = [[r[key] for r in matrix if r["buffer_capacity"]==size*1000] for size in sizes]
    delta = [y-x for x,y in zip(a,b)]
    row = dict(metric=key,mean_100k=mean(a),sd_100k=stdev(a),mean_200k=mean(b),sd_200k=stdev(b),
        mean_delta=mean(delta),sd_delta=stdev(delta),**{f"seed_{s}_delta":d for s,d in zip(seeds,delta)})
    summary.append(row)
write("three_seed_summary.csv",summary)
print(json.dumps(dict(matrix=matrix,summary=summary,frozen_sha256=frozen),indent=2))

fig,axes = plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,layout="constrained")
x = [s/1000 for s in steps]
for ax,field,title in zip(axes.flat,fields[:4],("Overall","Scenario A","Scenario B","Scenario C")):
    rows = [r for r in aggregate if r["metric"]==field]
    for size,color in ((100,"#6754a5"),(200,"#007b70")):
        for seed in seeds:
            ax.plot(x,[100*float(runs[seed,size][t][field]) for t in steps],color=color,alpha=.22,lw=.9)
        ax.plot(x,[100*r[f"{size}k_mean"] for r in rows],"o-",ms=4,color=color,label=f"{size}k mean")
    ax.set(title=title,xlabel="Training steps (thousands)",ylabel="Delivery success (%)",ylim=(-3,103))
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
axes[0,0].legend(frameon=False)
fig.suptitle("Replay capacity | greedy validation over three training seeds",fontweight="bold")
fig.savefig(root/"three_seed_learning_curves.png",dpi=175)



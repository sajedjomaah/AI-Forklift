"""Check complete shaping outputs and summarize failure and behavior counts."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
source = Path(os.environ["AI_FORKLIFT_SOURCE"])
prior = source/"experiments/worker_relative_seed42"
arm = root/"shaped16"
stages = list(range(25000,300001,25000))
seeds = list(range(60000,60600))

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(p,rows):
    with p.open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def check_seeds(rows):
    assert [int(r["seed"]) for r in rows] == seeds
    return [r["scenario"] for r in rows]

summaries, behaviors = [], []
for step in stages:
    trial = read(arm/f"step{step}_episodes.csv")
    baseline = read(prior/"control16"/f"step{step}_episodes.csv")
    behavior = read(arm/f"step{step}_behavior.csv")
    assert check_seeds(trial) == check_seeds(baseline) == check_seeds(behavior)
    assert len(trial) == len(baseline) == len(behavior) == 600
    assert (arm/f"step{step}.zip").stat().st_size > 0
    for policy,data in (("uniform",baseline),("shaping",trial)):
        for sc in ("overall","A","B","C"):
            rr = [r for r in data if sc=="overall" or r["scenario"]==sc]
            outcomes = Counter(r["collision_kind"] or r["end_reason"] for r in rr)
            assert set(outcomes) <= {"delivered","worker","shelf","wall","timeout"}
            assert all(sum(int(r[k]) for k in ("success","collision","timeout"))==1 for r in rr)
            summaries.append(dict(timesteps=step,policy=policy,scenario=sc,episodes=len(rr),
                **{key:outcomes[key] for key in ("delivered","worker","shelf","wall","timeout")}))
    c = [r for r in behavior if r["scenario"]=="C"]
    behaviors.append(dict(timesteps=step,episodes=len(c),**{k:sum(int(r[k]) for r in c)
                 for k in ("near_waits","near_reverses","crossings","approached")}))
write(root/"failure_counts.csv",summaries)
write(root/"checkpoint_behavior.csv",behaviors)
training = read(arm/"training_episodes.csv")
rewards = read(arm/"training_rewards.csv")
assert [int(r["timesteps"]) for r in rewards] == stages
assert all(abs(float(x["original_reward"])+float(x["shaping_reward"])-float(x["shaped_reward"]))<1e-8
           for x in training+rewards)
hash_now = hashlib.sha256((source/"models/dqn_buffer200k_300k_best.zip").read_bytes()).hexdigest()
conf = json.loads((root/"configuration.json").read_text())
assert conf["frozen_sha256"] == hash_now
result = dict(frozen_sha256=hash_now,total_evaluations=7200,developments_seeds=[seeds[0],seeds[-1]],
              scenario_counts=dict(Counter(check_seeds(trial))),tests_passed=conf["tests_passed"],
              training_rewards={k:sum(float(x[k]) for x in rewards) for k in
                                ("original_reward","shaping_reward","shaped_reward")},
              C_training_behavior={k:sum(int(r[k]) for r in training if r["scenario"]=="C")
                                   for k in ("near_waits","near_reverses","crossings","approached")},
              duration=json.loads((arm/"duration.json").read_text()))
with (root/"verification.json").open("x",encoding="utf-8") as f:
    json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
print("Scenario C behavioral counts by checkpoint",behaviors)
for row in summaries:
    if row["timesteps"] in (275000,300000) and row["scenario"] in ("overall","C"):
        print(row)

fig, axes = plt.subplots(2,2,figsize=(11,7),sharex=True,layout="constrained")
x = [s/1000 for s in stages]
for ax,key,title in zip(axes.flat,("original_reward","shaping_reward","near_waits","crossings"),
                     ("Original training reward per 25k steps","Shaping reward per 25k steps",
                      "C development episodes: near-worker actions","C development episodes: successful crossings")):
    data = rewards if key.endswith("_reward") else behaviors
    ax.plot(x,[float(r[key]) for r in data],"o-",color="#007b70",label="Wait" if key=="near_waits" else None)
    if key=="near_waits":
        ax.plot(x,[r["near_reverses"] for r in data],"o-",color="#6754a5",label="Reverse")
        ax.legend(frameon=False)
    ax.set(title=title,xlabel="Training steps (thousands)")
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(root/"reward_and_behavior.png",dpi=170)
plt.close(fig)


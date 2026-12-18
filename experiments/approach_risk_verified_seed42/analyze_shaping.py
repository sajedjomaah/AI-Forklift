import csv, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).parent
prior=Path(os.environ["AI_FORKLIFT_SOURCE"])/"experiments/worker_relative_seed42"
steps=list(range(25000,300001,25000))
def read(path):
    with path.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
runs={arm:read((prior if arm=="control16" else root)/arm/"learning_curve.csv") for arm in ("control16","shaped16")}
assert all([int(r["timesteps"]) for r in rows]==steps for rows in runs.values())
refs={name:json.loads((prior/"references"/(name+"_summary.json")).read_text()) for name in ("frozen_dqn","rule_based")}
rng=np.random.default_rng(162042)
def paired(diff):
    v,n=np.unique(diff,return_counts=True)
    draw=rng.multinomial(len(diff),n/len(diff),size=50000)@v/len(diff)
    lo,hi=np.percentile(draw,[2.5,97.5])
    return [100*diff.mean(),100*lo,100*hi]
def extract(rows,key,sc):
    return np.array([int(r["collision_kind"]==key.removesuffix("_collision")) if key in ("shelf_collision","wall_collision") else int(r[key]) for r in rows if sc=="overall" or r["scenario"]==sc])
def compare(a,b,key,sc):
    assert [(r["seed"],r["scenario"]) for r in a]==[(r["seed"],r["scenario"]) for r in b]
    return extract(a,key,sc)-extract(b,key,sc)
pairs=[]
for step in steps:
    a=read(prior/"control16"/f"step{step}_episodes.csv")
    b=read(root/"shaped16"/f"step{step}_episodes.csv")
    for sc,key in [(s,"success") for s in ("overall","A","B","C")]+[(s,k) for s in ("overall","A","B","C") for k in ("worker_collision","shelf_collision","wall_collision","timeout")]:
        diff=compare(b,a,key,sc)
        delta,lo,hi=paired(diff)
        pairs.append(dict(checkpoint=step,comparison="shaped16 minus control16",scenario=sc,metric=key,n=len(diff),
                          gain=int((diff>0).sum()),loss=int((diff<0).sum()),difference_pp=delta,low95_pp=lo,high95_pp=hi))
        if step in (275000,300000):
            for arm,rr in (("control16",a),("shaped16",b)):
                for ref in refs:
                    rd=read(prior/"references"/(ref+"_episodes.csv"))
                    diff=compare(rr,rd,key,sc)
                    delta,lo,hi=paired(diff)
                    pairs.append(dict(checkpoint=step,comparison=f"{arm} minus {ref}",scenario=sc,metric=key,n=len(diff),
                                      gain=int((diff>0).sum()),loss=int((diff<0).sum()),difference_pp=delta,low95_pp=lo,high95_pp=hi))
for sc,key in [(s,"success") for s in ("overall","A","B","C")]+[(s,k) for s in ("overall","A","B","C") for k in ("worker_collision","shelf_collision","wall_collision","timeout")]:
    ds=np.stack([compare(read(root/"shaped16"/f"step{s}_episodes.csv"),
                         read(prior/"control16"/f"step{s}_episodes.csv"),key,sc) for s in steps])
    diff=ds.mean(axis=0)
    delta,lo,hi=paired(diff)
    pairs.append(dict(checkpoint="curve_mean",comparison="shaped16 minus control16",scenario=sc,metric=key,n=len(diff),
                      gain=int((diff>0).sum()),loss=int((diff<0).sum()),difference_pp=delta,low95_pp=lo,high95_pp=hi))

def write(name,rows):
    if (root/name).exists():
        expected=[{k:str(v) for k,v in row.items()} for row in rows]
        assert read(root/name)==expected
        return
    with (root/name).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
write("paired_differences.csv",pairs)
matched=[]
for i,step in enumerate(steps):
    row={"timesteps":step}
    for key in runs["control16"][i]:
        if key=="timesteps":continue
        for arm,r in runs.items(): row[f"{arm}_{key}"]=r[i][key]
    matched.append(row)
write("matched_checkpoints.csv",matched)

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.edgecolor":"#90a4b3","text.color":"#1e344a"})
panels=[("C_success","C - Delivery success"),("C_worker_collision","C - Worker collision"),
        ("C_timeout","C - Timeout"),("A_success","A - Delivery success"),
        ("B_success","B - Delivery success"),("overall_success","Overall - Delivery success")]
colors={"control16":"#6754a5","shaped16":"#007b70","frozen_dqn":"#4f697d","rule_based":"#b35c16"}
labels={"control16":"Uniform - 16 features","shaped16":"Approach-risk shaping - 16 features","frozen_dqn":"Frozen DQN","rule_based":"Rule-based"}
fig,axes=plt.subplots(2,3,figsize=(13,7.1),sharex=True,layout="constrained")
for ax,(key,title) in zip(axes.flat,panels):
    for arm,rows in runs.items():
        ax.plot(np.array(steps)/1000,[100*float(r[key]) for r in rows],marker="o",ms=3,
                lw=1.9,label=labels[arm],color=colors[arm])
    for ref,stats in refs.items():
        ax.axhline(100*stats[key],lw=1.1,ls="--" if ref=="frozen_dqn" else ":",
                   label=labels[ref],color=colors[ref])
    ax.set(title=title,ylabel="Missions (%)",xlabel="Training steps (thousands)",ylim=(-3,103),xticks=[25,100,175,250,300])
    ax.grid(axis="y",alpha=.18)
axes[0,0].legend(fontsize=8,frameon=False,loc="lower right")
fig.suptitle("Greedy development evaluation  |  seeds 60000-60599",fontsize=15,fontweight="bold")
fig.savefig(root/"greedy_learning_curves.png",dpi=170);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(10,6.3),sharex=True,layout="constrained")
for ax,(key,title) in zip(axes.flat,[("overall_reward","Greedy mean episode reward"),("overall_steps","Greedy mean episode length"),
                                   ("mean_td_loss","Mean training Huber TD loss"),("exploration_rate","Training exploration rate")]):
    for arm,rows in runs.items():
        ax.plot(np.array(steps)/1000,[float(r[key]) for r in rows],marker="o",ms=3,lw=1.9,label=labels[arm],
                color=colors[arm])
    ax.set(title=title,xlabel="Training steps (thousands)",xticks=[25,100,175,250,300])
    ax.grid(axis="y",alpha=.18)
axes[0,0].legend(frameon=False)
fig.suptitle("Policy behavior and optimization diagnostics",fontsize=15,fontweight="bold")
fig.savefig(root/"training_diagnostics.png",dpi=170);plt.close(fig)

metrics=["A_success","B_success","C_success","C_worker_collision","C_timeout","overall_success"]
def line(label,r):
    return "| "+" | ".join([label,*[f"{100*float(r[k]):.2f}%" for k in metrics],
                               f"{float(r['overall_reward']):.2f}",f"{float(r['overall_steps']):.2f}"])+" |"
print("Scenario counts",{k:refs["frozen_dqn"][k+"_n"] for k in ("A","B","C")})
print("| Model | A delivery | B delivery | C delivery | C worker collision | C timeout | Overall delivery | Mean reward | Mean steps |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for ref,r in refs.items(): print(line(ref,r))
for s in (275000,300000):
    for arm,rr in runs.items(): print(line(f"{arm} {s}",rr[steps.index(s)]))
print("Matched curve success and rates in order A B C C-worker C-timeout overall")
for i,step in enumerate(steps):
    print(step,[[round(100*float(rr[i][k]),2) for k in metrics] for rr in runs.values()])
print("Paired comparisons at anchors and curve means")
for r in pairs:
    if r["checkpoint"] in (275000,300000,"curve_mean") and r["comparison"]=="shaped16 minus control16":
        print(r["checkpoint"],r["scenario"],r["metric"],*[round(r[k],2) for k in ("difference_pp","low95_pp","high95_pp")])
for arm,rr in runs.items():
    print(arm,"duration", ((prior if arm=="control16" else root)/arm/"duration.json").read_text(),
          "mean curve", [round(np.mean([100*float(r[k]) for r in rr]),2) for k in metrics],
          "TD loss and epsilon at 275k / 300k",[(r["mean_td_loss"],r["exploration_rate"]) for r in rr[-2:]])


print("Scenario C terminal outcome counts")
for step in (275000,300000):
    for arm in runs:
        base = prior if arm == "control16" else root
        rows = [r for r in read(base/arm/f"step{step}_episodes.csv") if r["scenario"]=="C"]
        from collections import Counter
        outcomes = Counter(r["collision_kind"] or r["end_reason"] for r in rows)
        print(step,arm,dict(outcomes))
weighted = runs["shaped16"]
print("Objective attainment by checkpoint")
targets = dict(A_success=.95,B_success=.90,C_success=.75,overall_success=.87)
for key,target in targets.items():
    print(key, [int(r["timesteps"]) for r in weighted if float(r[key]) >= target])
print("C_worker_collision", [int(r["timesteps"]) for r in weighted if float(r["C_worker_collision"]) <= .25])
print("Curve mean reward, length, TD loss, epsilon")
for arm,rr in runs.items():
    print(arm,{k:round(np.mean([float(r[k]) for r in rr]),4) for k in
               ("overall_reward","overall_steps","mean_td_loss","exploration_rate")})


"""Plot diagnostics and join training archives without fabricating loss records."""
import csv, json, math, os
from pathlib import Path
from time import perf_counter
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

started=perf_counter()
root=Path(__file__).parent
source=Path(os.environ["AI_FORKLIFT_SOURCE"])
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name, rows):
    with (root/name).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
tra=read(root/"trajectory_transitions.csv")
dec=read(root/"q_value_decisions.csv")
ep=read(root/"episode_reward_decomposition.csv")
matched=read(root/"matched_checkpoint_preferences.csv")
cases={int(r["seed"]):r["case"] for r in ep if r["checkpoint"]=="275000"}
seeds=list(cases)
actions=["Forward","Left","Right","Wait","Reverse"]
qcolors=["#00695f","#6955a3","#b36124","#41688f","#a04564"]
train=[]
for seed in (42,123,456):
    for cap in (100,200):
        arc=source if seed!=456 else source/"experiments/replay_buffer_three_seeds"
        stem=("dqn_300k" if cap==100 else "dqn_buffer200k_300k")+("" if seed==42 else f"_seed{seed}")
        v=read(arc/"logs"/f"{stem}_validation.csv")
        p=read(arc/"logs"/f"{stem}_progress.csv")
        assert [r["timesteps"] for r in v]==[r["timesteps"] for r in p]
        train.extend(dict(seed=seed,buffer=cap,timesteps=int(a["timesteps"]),validation_success=float(a["success_rate"]),
                          **{f"validation_{s}":float(a[f"success_{s}"]) for s in "ABC"},
                          validation_reward=float(a["mean_reward"]),validation_mean_steps=float(a["mean_steps"]),
                          training_reward=float(b["mean_reward"]),training_success=float(b["success_rate"]),
                          training_mean_steps=float(b["mean_steps"]),training_completed=int(b["episodes"]))
                     for a,b in zip(v,p))
write("training_performance_aligned.csv",train)
control=read(source/"experiments/worker_relative_seed42/control16/learning_curve.csv")
sched=[]
for t in sorted(set(range(0,300001,5000))|{25000,275000,300000}):
    sched.append(dict(timesteps=t,epsilon=max(.05,1-.95*t/90000),replay_100k=min(t,100000),
        replay_200k=min(t,200000),optimizer_updates=max(0,(t-5000)//4),target_syncs=t//1000))
write("epsilon_replay_schedule.csv",sched)
for r in control:
    t=int(r["timesteps"])
    assert math.isclose(float(r["exploration_rate"]),max(.05,1-.95*t/90000),abs_tol=1e-8)
    assert int(r["optimizer_updates"])==max(0,(t-5000)//4)
write("recorded_control16_loss.csv",[dict(timesteps=r["timesteps"],mean_huber_td_loss=r["mean_td_loss"],
        last_minibatch_huber_td_loss=r["last_td_loss"],optimizer_updates=r["optimizer_updates"],
        epsilon=r["exploration_rate"],development_success=r["overall_success"]) for r in control])
comparisons=[]
for seed in seeds:
    r=[z for z in matched if int(z["seed"])==seed]
    for ck in (250000,300000):
        other=[z for z in r if int(z["checkpoint"])==ck]
        disagreement=[z for z in other if not int(z["agrees"])]
        first=disagreement[0] if disagreement else {}
        comparisons.append(dict(seed=seed,against_checkpoint=ck,states=len(other),disagreements=len(disagreement),
            first_step=first.get("step",""),frozen_action=first.get("frozen_action",""),other_action=first.get("greedy_action","")))
write("matched_preferences_summary.csv",comparisons)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"bold"})
with PdfPages(root/"drl_figures.pdf") as pdf:
    def save(fig,name):
        fig.savefig(root/(name+".png"),dpi=210,bbox_inches="tight")
        pdf.savefig(fig,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7.7),layout="constrained")
    for ax,seed in zip(axes.flat,seeds):
        rr=[r for r in dec if int(r["seed"])==seed]
        z=next((r for r in rr if "patrol line" in r["landmark"]),rr[-1])
        q=[float(z[f"Q_{a}"]) for a in range(5)]
        bars=ax.bar(actions,q,color=["#008376" if j==int(z["action_id"]) else "#a0adbc" for j in range(5)])
        ax.bar_label(bars,fmt="%.1f",padding=2,fontsize=8)
        ax.set(title=f"{cases[seed]} | {seed}, step {z['step']}",ylabel="Online Q (reward units)")
        ax.axhline(0,color="#555",lw=.7)
        ax.margins(y=.2)
        ax.tick_params(axis="x",labelrotation=20)
    fig.suptitle("Frozen DQN action preferences | Green marks the greedy action",fontsize=14)
    save(fig,"01_action_preferences")

    fig,axes=plt.subplots(2,2,figsize=(11.5,7.8),layout="constrained")
    for ax,seed in zip(axes.flat,(60000,60009,60001,60088)):
        rr=[r for r in tra if int(r["seed"])==seed and r["checkpoint"]=="275000"]
        x=[int(r["step"]) for r in rr]
        for key,label,c in (("q_selected","Online Q of chosen action","#6154a4"),
                            ("realized_return","Realized discounted return","#008376"),
                            ("bellman_target","One-step target","#ce8a37")):
            ax.plot(x,[float(r[key]) for r in rr],label=label,lw=1.45,color=c)
        ax.set(title=f"{cases[seed]} | seed {seed}",xlabel="Mission step",ylabel="Reward units")
        ax.grid(axis="y",alpha=.17)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("Predictions, realized returns, and reconstructed one-step targets",fontsize=14)
    save(fig,"02_returns_and_targets")

    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,layout="constrained")
    for j,seed in enumerate((42,123,456)):
        for cap,c in ((100,"#6154a4"),(200,"#008376")):
            rr=[r for r in train if r["seed"]==seed and r["buffer"]==cap]
            x=[r["timesteps"]/1000 for r in rr]
            axes[0,j].plot(x,[100*r["validation_success"] for r in rr],"o-",color=c,ms=3,label=f"{cap}k buffer")
            axes[1,j].plot(x,[r["training_reward"] for r in rr],"o-",color=c,ms=3)
        axes[0,j].set(title=f"Training seed {seed}",ylabel="Greedy validation delivery (%)",ylim=(0,100))
        axes[1,j].set(ylabel="Mean training episode reward",xlabel="Training steps (thousands)")
        for ax in axes[:,j]:ax.grid(axis="y",alpha=.18)
    axes[0,0].legend(frameon=False)
    fig.suptitle("Six original DQN runs | Recorded training reward and 90-mission validation",fontsize=14)
    save(fig,"03_training_and_validation")

    fig,ax=plt.subplots(figsize=(9,4.4),layout="constrained")
    x=[int(r["timesteps"])/1000 for r in control]
    ax.plot(x,[float(r["mean_td_loss"]) for r in control],"o-",color="#6154a4",label="Mean minibatch Huber loss since last checkpoint")
    ax.plot(x,[float(r["last_td_loss"]) for r in control],".:",color="#9b7445",label="Last minibatch")
    ax.set(xlabel="Training steps (thousands)",ylabel="Smooth L1 loss",
           title="Recorded training loss | Exact seed-42 200k policy reproduction")
    ax.grid(axis="y",alpha=.18);ax.legend(frameon=False)
    save(fig,"04_recorded_loss")

    fig,axes=plt.subplots(2,1,figsize=(10,6.6),sharex=True,layout="constrained")
    x=np.array([r["timesteps"] for r in sched])/1000
    axes[0].plot(x,[r["epsilon"] for r in sched],color="#6154a4",lw=2)
    axes[0].axvspan(0,5,color="#d7d7d7",alpha=.7,label="Random warm-up")
    axes[0].axvline(90,ls=":",color="#666",label="Epsilon floor at 90k")
    axes[0].set(ylabel="Training epsilon",ylim=(0,1.06))
    axes[0].legend(frameon=False)
    for size,c in ((100,"#6154a4"),(200,"#008376")):
        axes[1].plot(x,[r[f"replay_{size}k"]/1000 for r in sched],color=c,lw=2,label=f"{size}k capacity")
    for ax in axes:
        for t in range(25,301,25):ax.axvline(t,color="#8e9eac",alpha=.22,lw=.8)
        ax.grid(axis="y",alpha=.16)
    axes[1].set(xlabel="Training steps (thousands)",ylabel="Resident transitions (thousands)")
    axes[1].legend(frameon=False)
    fig.suptitle("Exploration and replay occupancy | Vertical grid marks greedy validation")
    save(fig,"05_epsilon_and_replay")

    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True,layout="constrained")
    rows=[r for r in ep if r["checkpoint"]=="275000"]
    keys=("step_cost","progress","pickup_bonus","delivery_bonus","collision_penalty","timeout_penalty")
    rl=["Step cost","Progress","Pickup","Delivery","Collision","Timeout"]
    cs=["#8e9cac","#6c75a7","#6a9bb1","#008376","#ae4c4b","#c7883a"]
    for ax,prefix,title in zip(axes,("","discounted_"),("Undiscounted reward","Discounted return (gamma = 0.99)")):
        pos=np.zeros(len(rows));neg=pos.copy()
        for k,label,c in zip(keys,rl,cs):
            values=np.array([float(r[prefix+k]) for r in rows])
            ax.barh([r["case"] for r in rows],values,left=np.where(values>=0,pos,neg),color=c,label=label)
            pos+=np.maximum(values,0);neg+=np.minimum(values,0)
        ax.axvline(0,color="#555",lw=.7)
        ax.set(title=title,xlabel="Reward units")
    axes[0].invert_yaxis()
    handles, legend=axes[1].get_legend_handles_labels()
    axes[1].legend(handles,legend,ncols=3,fontsize=8,loc="lower center",bbox_to_anchor=(.5,-.24),frameon=False)
    save(fig,"06_reward_decomposition")
summary={"analysis_and_figure_seconds":perf_counter()-started,
         "replay":json.loads((root/"replay_verification.json").read_text()),"figure_count":6}
(root/"execution_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
for r in ep:
    if r["checkpoint"]=="275000":
        print(r["seed"],r["original_return"],r["discounted_return"],r["initial_q"],
              [round(float(r[k]),4) for k in keys])
for r in comparisons:
    if r["against_checkpoint"]==300000:
        print(r)
print(json.dumps(summary,indent=2))


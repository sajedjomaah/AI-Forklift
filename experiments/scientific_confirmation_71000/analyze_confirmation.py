"""Summarize independent confirmation and generate the six publication figures."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

root=Path(__file__).parent
source=Path(os.environ["AI_FORKLIFT_SOURCE"])
started=perf_counter()
roles=("best","fixed275k","final300k")
scopes=("overall","A","B","C")
seeds=(42,123,456)
sizes=(100000,200000)
metrics=("success","pickup","worker","shelf","wall","timeout","reward","steps")
labels=("Validation-selected best","Fixed 275k","Final 300k")
rng=np.random.default_rng(7100456)

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def write(name, data):
    with (root/name).open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,list(data[0]))
        writer.writeheader()
        writer.writerows(data)

manifest=read(root/"checkpoint_manifest.csv")
mission=read(root/"mission_fingerprints.csv")
assert [int(r["seed"]) for r in mission]==list(range(71000,71600))
scope_values=np.array([r["scenario"] for r in mission])
masks={s:np.ones(len(mission),dtype=bool) if s=="overall" else scope_values==s for s in scopes}
data={}
episode_rows=[]
for path in sorted((root/"episodes").glob("*.csv")):
    rr=read(path)
    assert [(r["seed"],r["scenario"]) for r in rr]==[(r["seed"],r["scenario"]) for r in mission]
    assert all(sum(int(r[k]) for k in ("success","worker","shelf","wall","timeout"))==1 for r in rr)
    data[path.stem]={k:np.array([float(r[k]) for r in rr]) for k in metrics}
    episode_rows.extend(rr)
assert len(data)==17 and len(episode_rows)==10200
write("episode_results.csv",episode_rows)
ref=("random","rule_based","seed42_buffer200k_step275000")
role_key={(int(r["train_seed"]),int(r["buffer_size"]),r["role"]):r["policy"] for r in manifest}
role_step={(int(r["train_seed"]),int(r["buffer_size"]),r["role"]):int(r["timestep"]) for r in manifest}
def val(policy,scope,key):
    return data[policy][key][masks[scope]]
def mean_results(policy,scope):
    return {k:float(val(policy,scope,k).mean()) for k in metrics}
per_policy=[dict(policy=p,scope=s,missions=int(masks[s].sum()),**mean_results(p,s)) for p in data for s in scopes]
write("policy_metrics.csv",per_policy)

group=[]
for role in roles:
    for size in sizes:
        for s in scopes:
            cm=[mean_results(role_key[seed,size,role],s) for seed in seeds]
            group.append(dict(role=role,buffer_size=size,scope=s,missions_per_seed=int(masks[s].sum()),
                       **{f"{k}_{n}":float(f([v[k] for v in cm])) for k in metrics
                          for n,f in (("mean",np.mean),("sample_sd",lambda x:np.std(x,ddof=1)))}))
write("buffer_group_statistics.csv",group)
pairs=[]
def paired_row(role,training_seed,comparison,scope,metric,delta):
    vals, counts=np.unique(delta,return_counts=True)
    probs=counts/len(delta)
    draws=rng.multinomial(len(delta),probs,50000)@vals/len(delta)
    lo,hi=np.percentile(draws,[2.5,97.5])
    return dict(role=role,training_seed=training_seed,comparison=comparison,scope=scope,metric=metric,
                missions=len(delta),difference=float(delta.mean()),low95=float(lo),high95=float(hi))
for role in roles:
    for s in scopes:
        for k in ("success","worker","shelf","wall","timeout"):
            deltas=[]
            for seed in seeds:
                a,b=[val(role_key[seed,size,role],s,k) for size in sizes]
                delta=b-a
                deltas.append(delta)
                pairs.append(paired_row(role,seed,"200k minus 100k",s,k,delta))
            pairs.append(paired_row(role,"average","200k minus 100k",s,k,np.mean(deltas,axis=0)))
for s in scopes:
    for k in ("success","worker","shelf","wall","timeout"):
        for b in ref[:2]:
            pairs.append(paired_row("official",42,f"official minus {b}",s,k,val(ref[2],s,k)-val(b,s,k)))
write("paired_bootstrap.csv",pairs)
paired_seed_stats=[]
for role in roles:
    for s in scopes:
        for k in metrics:
            differences=[float((val(role_key[seed,200000,role],s,k)-
                                val(role_key[seed,100000,role],s,k)).mean()) for seed in seeds]
            paired_seed_stats.append(dict(role=role,scope=s,metric=k,delta_mean=float(np.mean(differences)),
                delta_sample_sd=float(np.std(differences,ddof=1)),
                **{f"delta_seed_{seed}":d for seed,d in zip(seeds,differences)}))
write("paired_training_seed_statistics.csv",paired_seed_stats)

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
purple,green,navy="#6154a4","#008376","#213850"
size_colors={100000:purple,200000:green}
def gr(role,size,scope):
    return next(r for r in group if (r["role"],r["buffer_size"],r["scope"])==(role,size,scope))

with PdfPages(root/"scientific_figures.pdf") as pdf:
    def save(fig,filename):
        fig.savefig(root/(filename+".png"),dpi=220,bbox_inches="tight")
        pdf.savefig(fig,bbox_inches="tight")
        plt.close(fig)

    archived=read(source/"experiments/replay_buffer_three_seeds/three_seed_curve_statistics.csv")
    fig,axes=plt.subplots(2,2,figsize=(10.5,7),sharex=True,sharey=True,layout="constrained")
    for ax,scope in zip(axes.flat,scopes):
        metric="success_rate" if scope=="overall" else "success_"+scope
        rr=[r for r in archived if r["metric"]==metric]
        x=np.array([int(r["timesteps"])/1000 for r in rr])
        for size in sizes:
            key=f"{size//1000}k"
            mean=np.array([100*float(r[f"{key}_mean"]) for r in rr])
            sd=np.array([100*float(r[f"{key}_stdev"]) for r in rr])
            ax.plot(x,mean,"o-",ms=3,color=size_colors[size],label=f"{size//1000}k replay")
            ax.fill_between(x,np.maximum(0,mean-sd),np.minimum(100,mean+sd),color=size_colors[size],alpha=.18)
        ax.set(title=scope if scope=="overall" else f"Scenario {scope}",xlabel="Training steps (thousands)",
               ylabel="Validation delivery (%)",ylim=(0,104))
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(frameon=False)
    fig.suptitle("Greedy validation learning curves | Mean and sample SD across training seeds")
    save(fig,"01_validation_learning_curves")

    x=np.arange(3)
    fig,ax=plt.subplots(figsize=(8.8,4.4),layout="constrained")
    for size,dx in zip(sizes,(-.18,.18)):
        rr=[gr(r,size,"overall") for r in roles]
        ax.bar(x+dx,[100*z["success_mean"] for z in rr],width=.32,color=size_colors[size],
               yerr=[100*z["success_sample_sd"] for z in rr],capsize=4,label=f"{size//1000}k replay",
               error_kw={"elinewidth":1.2})
        for j,role in enumerate(roles):
            vals=[100*val(role_key[s,size,role],"overall","success").mean() for s in seeds]
            ax.scatter(j+dx+np.array([-.06,0,.06]),vals,color="white",edgecolor=navy,s=23,zorder=4)
    ax.set(xticks=x,xticklabels=labels,ylabel="Delivery success (%)",ylim=(0,106),title="Independent confirmation | Buffer capacity")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.18)
    save(fig,"02_buffer_confirmation")

    fig,ax=plt.subplots(figsize=(7.7,4.1),layout="constrained")
    h=[100*val(p,"overall","success").mean() for p in ref]
    bars=ax.bar(range(3),h,color=("#8d9bab",purple,green),width=.58)
    ax.bar_label(bars,labels=[f"{v:.2f}%" for v in h],padding=4)
    ax.set(xticks=range(3),xticklabels=("Random","Rule-based","Official DQN"),ylim=(0,106),
           ylabel="Delivery success (%)",title="Official DQN and reference controllers")
    ax.grid(axis="y",alpha=.18)
    save(fig,"03_dqn_vs_reference")

    fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True,layout="constrained")
    for ax,role,label in zip(axes,roles,labels):
        for size,dx in zip(sizes,(-.18,.18)):
            y=[100*gr(role,size,s)["success_mean"] for s in scopes[1:]]
            ax.bar(x+dx,y,width=.32,color=size_colors[size],label=f"{size//1000}k replay")
        ax.plot(x,[100*val(ref[1],s,"success").mean() for s in scopes[1:]],"o:",color=navy,label="Rule-based")
        ax.set(xticks=x,xticklabels=scopes[1:],title=label,xlabel="Scenario",ylim=(0,105))
        ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Delivery success (%)")
    axes[0].legend(loc="lower left",frameon=False,fontsize=8)
    fig.suptitle("Independent confirmation | Scenario performance by checkpoint role")
    save(fig,"04_scenario_performance")

    fig,ax=plt.subplots(figsize=(9.4,4.5),layout="constrained")
    rows=[mean_results(p,"overall") for p in ref]+[gr(role,size,"overall") for role in roles for size in sizes]
    names=["Random","Rule-based","Official DQN"]+[f"{size//1000}k | {n}" for n in ("best","275k","300k") for size in sizes]
    left=np.zeros(len(rows))
    for k,c,title in (("success",green,"Delivery"),("worker","#ae4c4b","Worker collision"),
                      ("shelf","#c7883a","Shelf collision"),("wall","#6c548d","Wall collision"),
                      ("timeout","#aab7c3","Timeout")):
        y=np.array([100*r.get(k,r.get(k+"_mean")) for r in rows])
        ax.barh(names,y,left=left,color=c,label=title)
        left+=y
    ax.invert_yaxis()
    ax.set(xlim=(0,100),xlabel="Share of missions (%)",title="Independent confirmation | Delivery and terminal failure types")
    ax.legend(ncols=3,fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14))
    save(fig,"05_failure_distribution")

    fig,axes=plt.subplots(1,2,figsize=(8.5,4.2),sharey=True,layout="constrained")
    for ax,size in zip(axes,sizes):
        for seed,marker in zip(seeds,("o","s","^")):
            y=[100*val(role_key[seed,size,role],"overall","success").mean() for role in ("best","final300k")]
            ax.plot([0,1],y,marker=marker,label=f"Seed {seed}",lw=1.8)
        ax.set(xticks=[0,1],xticklabels=["Validation best","Final 300k"],title=f"{size//1000}k replay",ylim=(0,104))
        ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Confirmation delivery (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("Independent confirmation | Best versus final checkpoint")
    save(fig,"06_best_vs_final")

def pct(x):
    return f"{100*x:.2f}%"
def pp(x):
    return f"{100*x:+.2f}"
def header(c):
    return "| "+" | ".join(c)+" |\n|"+"|".join("---" for _ in c)+"|"
def row(c):
    return "| "+" | ".join(map(str,c))+" |"
def policy_line(name,p):
    overall=mean_results(p,"overall")
    return row([name,*[pct(mean_results(p,s)["success"]) for s in scopes],
        *[pct(overall[k]) for k in ("worker","shelf","wall","timeout")],
        f'{overall["reward"]:.2f}',f'{overall["steps"]:.2f}'])
verify=json.loads((root/"verification.json").read_text())
scenarios=Counter(scope_values)
lines=["# Independent replay-buffer confirmation","",
    f"600 identical missions, seeds 71000–71599. Scenario counts were A {scenarios['A']}, B {scenarios['B']}, C {scenarios['C']}.",
    "All checkpoints were declared using the original validation records before evaluating these missions.",
    "Mean ± SD measures variation across the three training seeds. Paired percentile intervals resample missions within the stated scope. The across-seed average uses one paired draw per mission shared across all training-seed pairs, and conditions on the three observed seeds.",
    "", "## Checkpoint and controller results","",
    header(["Policy","Overall","A","B","C","Worker","Shelf","Wall","Timeout","Mean reward","Mean steps"])]
for p,name in zip(ref,("Random","Rule-based","Official DQN")):
    lines.append(policy_line(name,p))
for role,label in zip(roles,labels):
    for seed in seeds:
        for size in sizes:
            lines.append(policy_line(f"{label} | seed {seed}, {size//1000}k, {role_step[seed,size,role]//1000}k step".replace(" | "," / "),role_key[seed,size,role]))
lines.extend(["","## Buffer comparison","",header(["Checkpoint role","Scope","100k mean ± SD","200k mean ± SD",
                  "Seed 42 Δ pp","Seed 123 Δ pp","Seed 456 Δ pp","Mean Δ pp [95% mission CI]"])])
for role,label in zip(roles,labels):
    for s in scopes:
        a,b=[gr(role,size,s) for size in sizes]
        rr=[p for p in pairs if p["role"]==role and p["scope"]==s and p["metric"]=="success"]
        d=rr[-1]
        lines.append(row([label,s,f'{pct(a["success_mean"])} ± {100*a["success_sample_sd"]:.2f}',
            f'{pct(b["success_mean"])} ± {100*b["success_sample_sd"]:.2f}',*[pp(z["difference"]) for z in rr[:3]],
            f'{pp(d["difference"])} [{pp(d["low95"])}, {pp(d["high95"])}]']))
lines.extend(["","## Official DQN paired comparisons","",
              header(["Comparison","Scope","Delivery difference pp [95% mission CI]"])])
for p in pairs:
    if p["role"]=="official" and p["metric"]=="success":
        lines.append(row([p["comparison"],p["scope"],f'{pp(p["difference"])} [{pp(p["low95"])}, {pp(p["high95"])}]']))
lines.extend(["","## Verification and limitations","",
    f'{verify["policy_evaluations"]} unique policy evaluations and {verify["episodes"]:,} episode records. Evaluation wall time was {verify["evaluation_seconds"]:.2f} seconds.',
    "Checkpoints and the official model were preserved. The reward-shaped 250k and worker-relative 300k checkpoints are a separate development record.",
    "There are three paired training seeds. The mission bootstrap does not measure uncertainty for unseen training seeds. Checkpoint roles overlap when the original validation-selected best was 275k. The comparison concerns the original simulator and this mission distribution.",
    "", "See the CSVs for per-scenario terminal outcomes, original returns, episode lengths, seed-level differences, and paired intervals."])
with (root/"scientific_report.md").open("x",encoding="utf8") as f:
    f.write("\n".join(lines)+"\n")
print("\n".join(lines),flush=True)
print(f"Analysis and figure generation seconds: {perf_counter()-started:.2f}",flush=True)


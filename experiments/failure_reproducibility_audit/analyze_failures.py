"""Summarize archived outcomes and trajectories without running the simulator."""
from pathlib import Path
from collections import Counter
import csv,json,os
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t0=perf_counter()
source=Path(os.environ["AI_FORKLIFT_SOURCE"])
root=Path(__file__).parent
conf=source/"experiments/scientific_confirmation_71000"
prior=source/"experiments/worker_relative_seed42"
drl=source/"experiments/deep_rl_analysis_seed42"
outcomes=("success","worker","shelf","wall","timeout")
scopes=("overall","A","B","C")
roles=("best","fixed275k","final300k")
role_names={"best":"Validation best","fixed275k":"Fixed 275k","final300k":"Final 300k"}

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def md(head, rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|",
        *["| "+" | ".join(map(str,r))+" |" for r in rows]])
def pct(v):
    return f"{100*v:.2f}%"

data={}
for r in read(conf/"episode_results.csv"):
    assert sum(int(r[k]) for k in outcomes)==1
    data.setdefault(r["policy"],[]).append(r)
assert len(data)==17
mission=[(r["seed"],r["scenario"]) for r in read(conf/"mission_fingerprints.csv")]
assert [int(s) for s,c in mission]==list(range(71000,71600))
assert all([(r["seed"],r["scenario"]) for r in rr]==mission for rr in data.values())
manifest=read(conf/"checkpoint_manifest.csv")
lookup={(int(r["train_seed"]),r["role"]):r for r in manifest if r["buffer_size"]=="200000"}
refs=(("Random","random"),("Rule-based","rule_based"),("Official DQN","seed42_buffer200k_step275000"))

def classify(label,policy,seed="",role="",timestep=""):
    records=[]
    for scope in scopes:
        rr=[r for r in data[policy] if scope=="overall" or r["scenario"]==scope]
        n=len(rr)
        counts={k:sum(int(r[k]) for r in rr) for k in outcomes}
        assert sum(counts.values())==n
        records.append(dict(label=label,policy=policy,training_seed=seed,role=role,timestep=timestep,scope=scope,n=n,
            **{f"{k}_count":v for k,v in counts.items()},**{f"{k}_rate":v/n for k,v in counts.items()},
            pickup_count=sum(int(r["pickup"]) for r in rr),mean_steps=float(np.mean([int(r["steps"]) for r in rr]))))
    return records

ref_rows=[r for label,p in refs for r in classify(label,p)]
buffer_rows=[r for seed in (42,123,456) for role in roles
             for entry in [lookup[seed,role]]
             for r in classify(f"Seed {seed} / {role_names[role]}",entry["policy"],seed,role,entry["timestep"])]
write("reference_failure_classification.csv",ref_rows)
write("buffer200k_failure_classification.csv",buffer_rows)
pairs=[]
def event(r):
    return next(k for k in outcomes if int(r[k]))
for seed in (42,123,456):
    for source_role in ("best","fixed275k"):
        a=data[lookup[seed,source_role]["policy"]]
        b=data[lookup[seed,"final300k"]["policy"]]
        for scope in scopes:
            rr=[(event(x),event(y)) for x,y in zip(a,b) if scope=="overall" or x["scenario"]==scope]
            c=Counter(rr)
            for x in outcomes:
                for y in outcomes:
                    pairs.append(dict(training_seed=seed,source_role=source_role,target_role="final300k",scope=scope,
                         n=len(rr),source_outcome=x,final_outcome=y,count=c[x,y],rate=c[x,y]/len(rr)))
write("paired_outcome_transitions.csv",pairs)

def counts_table(rows):
    return md(["Policy","Scope","N","Delivery","Worker","Shelf","Wall","Timeout"],
        [[r["label"],r["scope"],r["n"],*[f'{r[k+"_count"]} ({pct(r[k+"_rate"])})' for k in outcomes]] for r in rows])
traces={}
for r in read(drl/"trajectory_transitions.csv"):
    traces.setdefault((int(r["seed"]),int(r["checkpoint"])),[]).append(r)
behavior=[]
for (seed,ck), rr in traces.items():
    tail=rr[-1]
    actions=[r["action"] for r in rr]
    close=[r for r in rr if float(r["worker_distance"])<=1.0]
    stalled=0
    for r in reversed(rr):
        if (float(r["x"]),float(r["y"]))!=(float(r["next_x"]),float(r["next_y"])):break
        stalled+=1
    alternating=0
    for a in reversed(actions):
        if a not in ("Turn left","Turn right"):break
        if alternating and a==actions[-alternating]:break
        alternating+=1
    behavior.append(dict(seed=seed,checkpoint=ck,scenario=tail["scenario"],outcome=tail["outcome"],collision_kind=tail["collision_kind"],
         steps=len(rr),wait_actions=actions.count("Wait"),pre_action_within_1= len(close),
         waits_within_1=sum(r["action"]=="Wait" for r in close),
         forwards_within_1=sum(r["action"]=="Forward" for r in close),
         last_5_actions=" / ".join(actions[-5:]),terminal_position_stall_steps=stalled,
         trailing_alternating_turns=alternating,terminal_pre_action_worker_distance=tail["worker_distance"]))
write("development_trace_behavior.csv",behavior)
report=["# Failure and behavior analysis","",
 "The confirmation set contains 600 missions per policy: 197 A, 204 B and 199 C. Outcomes were mutually exclusive. Counts are followed by percentages using the row's mission count, including successful missions in the denominator.",
 "", "## Reference controllers", "",counts_table(ref_rows),"",
 "Random picked up 0 or more pallets depending on the mission, so pickup is also reported in the CSV. The policy registered no worker contacts in this set, but delivered no missions. Its high shelf, wall and timeout shares show why overall worker contact alone is an exposure-dependent measure. Exposure to the worker's crossing was not recorded in these episode-level files.",
 "", "## Original 200k runs and checkpoint roles", "",
 "Best checkpoints were selected using earlier validation. When best equals fixed 275k, the rows refer to the same evaluation and should not be counted twice.",
 "", counts_table(buffer_rows),"",
 "The paired outcome table compares the same mission between a checkpoint role and final 300k. It records all outcome transitions, including recovered deliveries and changes in failure type, without scoring the same mission as independent observations.",
 "", "## Observed behavior in the development traces", "",
 "These purposively selected traces are diagnostic examples. The counts below describe those traces, with no prevalence estimate for the complete confirmation set.",
 "",md(["Seed","Checkpoint","Outcome","Steps","Near-worker forward","Near-worker wait","Stationary suffix","Alternating-turn suffix"],
     [[r["seed"],r["checkpoint"],r["collision_kind"] or r["outcome"],r["steps"],r["forwards_within_1"],r["waits_within_1"],
       r["terminal_position_stall_steps"],r["trailing_alternating_turns"]] for r in behavior]),
 "", "Near-worker means center separation of at most 1 simulator unit at action start. A stationary suffix counts trailing actions that did not move the forklift center. The alternating-turn suffix counts trailing alternating Left/Right actions.",
 "",
 "- **Continued forward motion and no timely wait.** Frozen seed 60001 chose Forward toward the worker and kept doing so before impact. The earlier paired rule-based replay on the same seed paused while the worker moved away and eventually delivered. The frozen replay shows omitted waiting before the collision. It does not show that the DQN waited too late, or that inserting one particular wait would suffice.",
 "- **Oscillation.** Frozen seed 60088 alternated left and right near the shelf and reached the 500-step time limit. This is distinct from a stationary WAIT action. The action sequence and state are in the original transition CSV.",
 "- **Shelf contact and timeouts.** Frozen seed 60068 ended in shelf contact. In the separate 300k checkpoint replays, development seeds 60000 and 60009 changed from delivery to timeout. Episode outcome logs alone cannot identify the maneuver that caused a shelf contact or a timeout.",
 "",
 "A learned worker-timing weakness, small action-value margins, or shifts in the states visited by later checkpoints are possible explanations for some trajectories. The logs do not establish a causal mechanism or population frequency.",
 "",
 "[Archived confirmation episodes](../scientific_confirmation_71000/episode_results.csv) · [Archived trajectories](../deep_rl_analysis_seed42/trajectory_transitions.csv) · [Matched outcome data](paired_outcome_transitions.csv)"]
report=[p.replace("Random picked up 0 or more pallets depending on the mission, so pickup is also reported in the CSV.",
    f"Random picked up {ref_rows[0]['pickup_count']} of 600 pallets.") for p in report]
(root/"failure_analysis.md").write_text("\n".join(report)+"\n",encoding="utf8")

arms=[
 ("Worker-relative features",prior,"treatment20","Disentangle worker approach geometry",
  "Add four normalized forklift-frame worker offset and velocity features. Observations increase from 16 to 20.",
  "Uses a more explicit representation of the same worker quantities. Late overall gains do not establish persistent worker-crossing gains."),
 ("Increased C exposure",source/"experiments/weighted_C_seed42","weighted16","Give replay more worker-crossing experience",
  "Sample A/B/C once per episode at 25%/25%/50% during training.",
  "Increased C exposure as intended. Lower worker contacts coexisted with more C timeouts on average and severe B regression."),
 ("Approach-risk shaping",source/"experiments/approach_risk_verified_seed42","shaped16","Give earlier training feedback near a predicted worker approach",
  "Training-only r + 0.99 Phi(next) - Phi(current), Phi = -0.10 clip((1.15 - d)/0.60,0,1). d is distance to the reflected 0.5 s worker sweep. True terminal successor potential is zero. The actual final potential is retained at bootstrapped truncation.",
  "Improved mean delivery across the curve, with weaker late results and a B shelf-collision regression at matched 275k.")]
metrics=("overall_success","A_success","B_success","C_success","C_worker_collision","C_timeout")
ctrl=read(prior/"control16/learning_curve.csv")
assert len(ctrl)==12
summary=[]
comparative=[]
for name,folder,arm,motivation,change,interpretation in arms:
    trial=read(folder/arm/"learning_curve.csv")
    assert [r["timesteps"] for r in ctrl]==[r["timesteps"] for r in trial]
    pairs_saved=read(folder/"paired_differences.csv")
    for i,(a,b) in enumerate(zip(ctrl,trial)):
        timestep=int(a["timesteps"])
        # Verify actual seed and scenario pairing in prior episode files.
        ix=lambda rr:[(r["seed"],r["scenario"]) for r in rr]
        ca=read(prior/"control16"/f"step{timestep}_episodes.csv")
        ta=read(folder/arm/f"step{timestep}_episodes.csv")
        assert ix(ca)==ix(ta) and [int(r["seed"]) for r in ca]==list(range(60000,60600))
        comparative.append(dict(experiment=name,timestep=timestep,
           **{f"control_{k}":float(a[k]) for k in metrics},
           **{f"treatment_{k}":float(b[k]) for k in metrics}))
    for label,i in (("12-checkpoint mean",None),("275k",-2),("300k",-1)):
        key="curve_mean" if i is None else ctrl[i]["timesteps"]
        rr=lambda data,k:float(np.mean([float(r[k]) for r in data])) if i is None else float(data[i][k])
        p=next(r for r in pairs_saved if r["checkpoint"]==key and r["scenario"]=="C" and
               r["metric"]=="success" and r["comparison"]==f"{arm} minus control16")
        summary.append(dict(experiment=name,window=label,
             **{f"control_{k}":rr(ctrl,k) for k in metrics},**{f"treatment_{k}":rr(trial,k) for k in metrics},
             C_delivery_delta_pp=p["difference_pp"],C_delivery_low95_pp=p["low95_pp"],C_delivery_high95_pp=p["high95_pp"]))
write("scenario_c_matched_comparison.csv",summary)
write("scenario_c_learning_differences.csv",comparative)
text=["# Scenario C experiments | Consolidated development comparison","",
      "Every treatment used seed 42, 300k environment steps, a 200k replay buffer, the original DQN learning settings, and the same matched uniform original control. Dynamics and action space were held fixed. The unmodified reward was used for all evaluation. The features and exposure trials also retained the original training reward. The feature and shaping trials retained the original uniform training distribution. Development evaluation used 600 shared seeds 60000–60599 at each of 12 checkpoints. Comparisons here use development data only.",
      "",md(["Experiment","Window","Overall","A","B","C","C worker","C timeout","C paired delta pp [95% mission CI]"],
        [[r["experiment"],r["window"],*[pct(r["control_"+k])+" → "+pct(r["treatment_"+k]) for k in metrics],
          f'{float(r["C_delivery_delta_pp"]):+.2f} [{float(r["C_delivery_low95_pp"]):+.2f}, {float(r["C_delivery_high95_pp"]):+.2f}]']
         for r in summary]),""]
for name,folder,arm,motivation,change,interpretation in arms:
    text.extend(["## "+name,"",motivation+". "+change+" "+interpretation,""])
text.extend(["The official model remains the original seed-42 275k DQN. The shaped 250k candidate reached 86.17% overall and 57.22% in C on these development missions. Its later regression and single training seed limit the evidence for replacing the official model. The 20-feature 300k candidate is preserved as a separate experimental artifact.","",
 "The confidence intervals resample development missions conditional on one training seed. No comparison in this report pools or treats development and confirmation percentages as interchangeable."])
(root/"scenario_c_consolidation.md").write_text("\n".join(text)+"\n",encoding="utf8")
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,3,figsize=(12,4.35),layout="constrained",sharey=True)
order=["success","worker","shelf","wall","timeout"]
lab=["Delivery","Worker","Shelf","Wall","Timeout"]
for ax,seed in zip(axes,(42,123,456)):
    rr=[r for r in pairs if r["training_seed"]==seed and r["source_role"]=="fixed275k" and r["scope"]=="overall"]
    matrix=np.array([[next(r["count"] for r in rr if r["source_outcome"]==a and r["final_outcome"]==b)
                      for b in order] for a in order])
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=600)
    for i in range(5):
        for j in range(5):
            if matrix[i,j]:ax.text(j,i,str(matrix[i,j]),ha="center",va="center",
                                     color="white" if matrix[i,j]>300 else "#173449")
    ax.set(xticks=range(5),xticklabels=lab,yticks=range(5),yticklabels=lab,
           title=f"Training seed {seed}",xlabel="Final 300k outcome")
    ax.tick_params(axis="x",labelrotation=35)
axes[0].set_ylabel("Fixed 275k outcome")
fig.suptitle("Matched mission outcome changes | 200k replay, 600 confirmation missions per seed")
fig.savefig(root/"paired_outcome_changes.png",dpi=210,bbox_inches="tight")
fig.savefig(root/"paired_outcome_changes.pdf",bbox_inches="tight")
plt.close(fig)
for r in ref_rows+buffer_rows:
    if r["scope"] in ("overall","C"):print(r["label"],r["scope"],[r[k+"_count"] for k in outcomes],r["pickup_count"])
for r in summary:
    print(r["experiment"],r["window"],r["control_C_success"],r["treatment_C_success"],r["C_delivery_delta_pp"],
          r["C_delivery_low95_pp"],r["C_delivery_high95_pp"])
print("Behavior",behavior)
(root/"failure_analysis_timing.json").write_text(json.dumps({"analysis_seconds":perf_counter()-t0},indent=2),encoding="utf8")


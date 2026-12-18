"""Read-only Q-value and reward diagnostics for saved DQN policies."""
import csv, hashlib, json, os, sys, math
from pathlib import Path
from time import perf_counter
import numpy as np

SOURCE=Path(os.environ["AI_FORKLIFT_SOURCE"])
ROOT=Path(__file__).parent
sys.path.insert(0,str(SOURCE/"experiments/worker_relative_seed42"))
from run_experiment import MODEL,SHA,digest,read_csv,write_csv,saved
import stable_baselines3 as sb3
import torch
from forklift_env import ForkliftEnv, STEP_PENALTY,PROGRESS_SCALE,PICKUP_REWARD,DELIVERY_REWARD,COLLISION_REWARD,TIMEOUT_REWARD

started=perf_counter()
torch.set_num_threads(1)
assert sb3.__version__=="2.9.2"
paths={250000:SOURCE/"models/dqn_buffer200k_300k_step250000.zip",275000:MODEL,
       300000:SOURCE/"models/dqn_buffer200k_300k_final.zip"}
hashes={k:digest(p) for k,p in paths.items()}
assert hashes[275000]==SHA
models={k:sb3.DQN.load(p,device="cpu") for k,p in paths.items()}
gamma=.99
assert all(m.gamma==gamma and m.n_steps==1 and m.replay_buffer.handle_timeout_termination and
           m.num_timesteps==k for k,m in models.items())
actions=("Forward","Turn left","Turn right","Wait","Reverse")
names=("x_norm","y_norm","sin_heading","cos_heading","target_distance_norm","sin_bearing","cos_bearing",
       "ray_front","ray_left","ray_right","ray_back","worker_dx_norm","worker_dy_norm","worker_vx_norm",
       "worker_vy_norm","carrying")
cases={60000:"A delivery",60004:"B delivery",60009:"C delivery",60001:"C worker collision",
       60068:"B shelf collision",60088:"B timeout"}
base=SOURCE/"experiments/worker_relative_seed42"
references={int(r["seed"]):r for r in read_csv(base/"references/frozen_dqn_episodes.csv")}
final_refs={int(r["seed"]):r for r in read_csv(base/"control16/step300000_episodes.csv")}
reward_fields=("step_cost","progress","pickup_bonus","delivery_bonus","collision_penalty","timeout_penalty")

def values(net, states):
    with torch.inference_mode():
        return net(torch.as_tensor(np.array(states,dtype=np.float32))).cpu().numpy()

def replay(model,seed):
    env=ForkliftEnv()
    obs,info=env.reset(seed=seed)
    trajectory=[]
    while True:
        before=tuple(env.position)
        worker=(env.worker_x,env.worker_y)
        heading=math.degrees(env.heading)
        target=env.delivery_zone if env.carrying else env.pallet
        had_pickup=env.picked_up
        q=values(model.q_net,[obs])[0]
        action=int(q.argmax())
        predicted=int(model.predict(obs,deterministic=True)[0].item())
        assert action==predicted
        nxt,reward,terminated,truncated,info=env.step(action)
        progress=0. if info["collision"] else PROGRESS_SCALE*(math.dist(before,target)-math.dist(env.position,target))
        components=dict(zip(reward_fields,(STEP_PENALTY,progress,PICKUP_REWARD*int(env.picked_up and not had_pickup),
            DELIVERY_REWARD*int(info["success"]),COLLISION_REWARD*int(info["collision"]),
            TIMEOUT_REWARD*int(truncated))))
        assert abs(sum(components.values())-reward)<1e-10
        trajectory.append(dict(seed=seed,scenario=info["scenario"],step=info["steps"],
            action=actions[action],action_id=action,reward=reward,terminated=int(terminated),truncated=int(truncated),
            outcome=info["end_reason"],collision_kind=info["collision_kind"] or "",x=before[0],y=before[1],
            heading_deg=heading,worker_x=worker[0],worker_y=worker[1],next_x=env.position[0],next_y=env.position[1],
            next_heading_deg=math.degrees(env.heading),next_worker_x=env.worker_x,next_worker_y=env.worker_y,
            worker_distance=math.dist(before,worker),**components,
            **{k:float(v) for k,v in zip(names,obs)},**{"next_"+k:float(v) for k,v in zip(names,nxt)},
            **{f"Q_{j}":float(v) for j,v in enumerate(q)}))
        obs=nxt
        if terminated or truncated:
            break
    env.close()
    target_q=values(model.q_net_target,[[r["next_"+k] for k in names] for r in trajectory])
    realized=0.
    for r,qn in zip(reversed(trajectory),reversed(target_q)):
        realized=r["reward"]+gamma*realized
        chosen_q=r[f"Q_{r['action_id']}"]
        next_max=float(qn.max())
        y=r["reward"]+gamma*(1-r["terminated"])*next_max
        err=y-chosen_q
        r.update(q_selected=chosen_q,q_gap=chosen_q-sorted(r[f"Q_{j}"] for j in range(5))[-2],
                 realized_return=realized,max_target_q_next=next_max,target_argmax=actions[int(qn.argmax())],
                 bootstrap_mask=1-r["terminated"],bellman_target=y,td_error=err,
                 diagnostic_huber=.5*err**2 if abs(err)<=1 else abs(err)-.5)
    return trajectory

def validate(tr,ref):
    last=tr[-1]
    assert last["step"]==int(ref["steps"]) and last["outcome"]==ref["end_reason"]
    assert last["scenario"]==ref["scenario"] and last["collision_kind"]==ref["collision_kind"]
    assert math.isclose(sum(r["reward"] for r in tr),float(ref["reward"]),abs_tol=1e-8)

frozen={}
all_traces=[]
episode=[]
for seed,label in cases.items():
    for ck in (275000,300000):
        tr=replay(models[ck],seed)
        validate(tr,(references if ck==275000 else final_refs)[seed])
        for r in tr:
            r["checkpoint"]=ck
            r["case"]=label
        all_traces.extend(tr)
        if ck==275000:
            frozen[seed]=tr
        original=sum(r["reward"] for r in tr)
        discounted=tr[0]["realized_return"]
        terms={k:sum(r[k] for r in tr) for k in reward_fields}
        disc={f"discounted_{k}":sum(gamma**j*r[k] for j,r in enumerate(tr)) for k in reward_fields}
        assert abs(sum(terms.values())-original)<1e-8 and abs(sum(disc.values())-discounted)<1e-8
        episode.append(dict(seed=seed,checkpoint=ck,scenario=tr[-1]["scenario"],case=label,
                     outcome=tr[-1]["outcome"],collision_kind=tr[-1]["collision_kind"],steps=len(tr),
                     original_return=original,discounted_return=discounted,initial_q=tr[0]["q_selected"],**terms,**disc))

all_matched=[]
decisions=[]
for seed,tr in frozen.items():
    m={ck:values(model.q_net,[[r[k] for k in names] for r in tr]) for ck,model in models.items()}
    landmarks={}
    def mark(r,label):
        landmarks.setdefault(r["step"],[]).append(label)
    mark(tr[0],"Initial action")
    pickup=next((r for r in tr if r["pickup_bonus"]),None)
    if pickup:mark(pickup,"Pickup")
    turn=next((r for r in tr if r["carrying"] and r["action_id"] in (1,2)),None)
    if turn:mark(turn,"First turn while carrying")
    if tr[0]["scenario"]=="C":
        if tr[-1]["collision_kind"]=="worker":
            mark(tr[-4],"Three actions before worker contact")
            mark(tr[-2],"One action before worker contact")
        else:
            crossing=next((r for r in tr if r["y"]<r["worker_y"]<=r["next_y"] and r["carrying"]),None)
            if crossing:mark(crossing,"Crosses worker patrol line")
    if tr[-1]["outcome"]=="timeout":
        mark(tr[249],"Mid-episode stall")
    mark(tr[-1],"Final transition")
    for i,r in enumerate(tr):
        for ck,qs in m.items():
            q=qs[i]
            if ck==275000:
                np.testing.assert_allclose(q,[r[f"Q_{j}"] for j in range(5)],rtol=2e-5,atol=1e-4)
            all_matched.append(dict(seed=seed,scenario=r["scenario"],step=i+1,checkpoint=ck,
                greedy_action=actions[int(q.argmax())],frozen_action=r["action"],
                agrees=int(q.argmax()==r["action_id"]),**{f"Q_{j}":float(v) for j,v in enumerate(q)}))
        if r["step"] in landmarks:
            decisions.append({**r,"landmark":"; ".join(landmarks[r["step"]])})

write_csv(ROOT/"trajectory_transitions.csv",all_traces)
write_csv(ROOT/"q_value_decisions.csv",decisions)
write_csv(ROOT/"matched_checkpoint_preferences.csv",all_matched)
write_csv(ROOT/"episode_reward_decomposition.csv",episode)
assert all(digest(p)==hashes[k] for k,p in paths.items())
saved(ROOT/"replay_verification.json",dict(seconds=perf_counter()-started,checkpoint_sha256=hashes,
    audited_seeds=list(cases),recorded_transitions=len(all_traces),recorded_decisions=len(decisions),
    saved_reference_episodes_matched=len(episode),online_argmax_verified=True,
    reward_reconstruction_exact_within_tolerance=True,training=False,changed_checkpoints=False,
    observation_fields=names,action_names=actions))
for r in decisions:
    if r["step"]==1 or r["outcome"]!="running" or "patrol" in r["landmark"] or "before worker" in r["landmark"]:
        print(r["seed"],r["step"],r["landmark"],[round(r[f"Q_{j}"],3) for j in range(5)],
            r["action"],*[round(r[k],3) for k in ("reward","realized_return","max_target_q_next","bellman_target","td_error")],flush=True)
print("Episode outcomes:",[(r["seed"],r["checkpoint"],r["steps"],r["outcome"],round(r["discounted_return"],3)) for r in episode],flush=True)


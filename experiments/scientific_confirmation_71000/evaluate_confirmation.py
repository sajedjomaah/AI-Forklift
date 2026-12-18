"""Evaluate predeclared checkpoints on one independent mission set."""
import csv, json, os, sys, hashlib
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from contextlib import ExitStack

source = Path(os.environ["AI_FORKLIFT_SOURCE"])
root = Path(__file__).parent
sys.path.insert(0,str(source/"experiments/worker_relative_seed42"))
from run_experiment import MODEL, SHA, digest, read_csv, saved, write_csv
from forklift_env import ForkliftEnv, MAX_STEPS
from baselines import random_policy, new_rule_based_policy
import numpy as np
import stable_baselines3 as sb3
import torch

torch.set_num_threads(1)
start = perf_counter()
audit = json.loads((root/"seed_audit.json").read_text())
assert not audit["conflicts"] and not audit["unresolved_text_hits"]
seeds = list(range(71000,71600))
assert audit["confirmation_range_inclusive"] == [seeds[0], seeds[-1]]
assert sb3.__version__ == "2.9.2"
candidates = [source/"experiments/approach_risk_verified_seed42/shaped16/step250000.zip",
              source/"experiments/worker_relative_seed42/treatment20/step300000.zip"]
frozen = {p:digest(p) for p in [MODEL,*candidates]}
assert frozen[MODEL] == SHA
matrix = read_csv(source/"experiments/replay_buffer_three_seeds/six_run_matrix.csv")
jobs, roles = {}, []
for row in matrix:
    train_seed, size = int(row["seed"]), int(row["buffer_capacity"])
    prefix = "dqn_" if size == 100000 else "dqn_buffer200k_"
    stem = prefix+"300k"+("" if train_seed==42 else f"_seed{train_seed}")
    archive = source if train_seed!=456 else source/"experiments/replay_buffer_three_seeds"
    seen = {}
    for role,step,tag in (("best",int(row["best_timestep"]),"best"),
                          ("fixed275k",275000,"step275000"),("final300k",300000,"final")):
        path = archive/"models"/f"{stem}_{tag}.zip"
        with ZipFile(path) as z:
            d = json.loads(z.read("data"))
            assert (d["seed"],d["buffer_size"],d["num_timesteps"],d["observation_space"]["_shape"]) == (train_seed,size,step,[16])
            weight_hash = hashlib.sha256(z.read("policy.pth")).hexdigest()
        identifier = seen.setdefault(weight_hash,f"seed{train_seed}_buffer{size//1000}k_step{step}")
        if identifier not in jobs:
            jobs[identifier] = path
        roles.append(dict(train_seed=train_seed,buffer_size=size,role=role,timestep=step,
                          policy=identifier,checkpoint=str(path.relative_to(source)),
                          policy_sha256=weight_hash,archive_sha256=digest(path)))
assert len(roles)==18 and len(jobs)==15
write_csv(root/"checkpoint_manifest.csv",roles)
saved(root/"evaluation_protocol.json",dict(seeds=[seeds[0],seeds[-1]],unique_dqn_policies=len(jobs),
     random_action_rng="NumPy default_rng(SeedSequence([71000456, episode_seed])) per mission",
     deterministic_dqn=True,environment="Original ForkliftEnv, unmodified reward",training=False))

initial_states = {}
def evaluate(identifier,path):
    model = sb3.DQN.load(path,device="cpu") if path else None
    if model is not None:
        assert model.observation_space.shape==(16,) and model.action_space.n==5
    rngs = [np.random.default_rng(np.random.SeedSequence([71000456,s])) for s in seeds] if identifier=="random" else None
    rules = [new_rule_based_policy() for _ in seeds] if identifier=="rule_based" else None
    results = [None]*len(seeds)
    with ExitStack() as stack:
        envs = [stack.enter_context(ForkliftEnv()) for _ in seeds]
        active = []
        for k,(env,s) in enumerate(zip(envs,seeds)):
            obs,info = env.reset(seed=s)
            key = (info["scenario"],obs.tobytes())
            assert initial_states.setdefault(s,key)==key
            active.append((k,obs,0.))
        for _ in range(MAX_STEPS):
            if not active:
                break
            if model is not None:
                actions = model.predict(np.stack([o for _,o,_ in active]),deterministic=True)[0]
            elif rules is not None:
                actions = [rules[k](o) for k,o,_ in active]
            else:
                actions = [random_policy(o,rng=rngs[k]) for k,o,_ in active]
            upcoming = []
            for (k,_,total),action in zip(active,actions):
                obs,r,t,tr,i = envs[k].step(int(action))
                total += r
                if t or tr:
                    assert int(i["success"])+int(i["collision"])+int(tr)==1
                    results[k] = dict(policy=identifier,seed=seeds[k],scenario=i["scenario"],
                        success=int(i["success"]),pickup=int(i["picked_up"]),timeout=int(tr),
                        worker=int(i["collision_kind"]=="worker"),shelf=int(i["collision_kind"]=="shelf"),
                        wall=int(i["collision_kind"]=="wall"),reward=total,steps=i["steps"])
                else:
                    upcoming.append((k,obs,total))
            active = upcoming
        assert all(results) and not active
    return results

out = root/"episodes"
out.mkdir()
timings = []
for identifier,path in [*jobs.items(),("random",None),("rule_based",None)]:
    tick=perf_counter()
    rows=evaluate(identifier,path)
    write_csv(out/f"{identifier}.csv",rows)
    entry=dict(policy=identifier,seconds=perf_counter()-tick,episodes=len(rows),
               deliveries=sum(r["success"] for r in rows))
    timings.append(entry)
    print(entry,flush=True)
for r in roles:
    assert digest(source/r["checkpoint"])==r["archive_sha256"]
assert all(digest(p)==v for p,v in frozen.items())
write_csv(root/"mission_fingerprints.csv",[dict(seed=s,scenario=k,observation_sha256=hashlib.sha256(b).hexdigest())
           for s,(k,b) in initial_states.items()])
write_csv(root/"evaluation_timing.csv",timings)
saved(root/"verification.json",dict(evaluation_seconds=perf_counter()-start,policy_evaluations=len(timings),
    episodes=sum(r["episodes"] for r in timings),matched_initial_states=len(initial_states),
    frozen_and_candidate_sha256={str(p.relative_to(source)):v for p,v in frozen.items()},
    all_selected_archives_unchanged=True,deterministic_dqn=True,training=False))


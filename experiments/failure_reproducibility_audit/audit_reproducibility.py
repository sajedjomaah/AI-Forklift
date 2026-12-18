"""Verify six-run provenance, checkpoint identity, dependencies, and archived protocols."""
from pathlib import Path
from collections import Counter
from importlib import metadata
from time import perf_counter
from zipfile import ZipFile
import csv,hashlib,json,os,platform,re,sys

t0=perf_counter()
root=Path(__file__).parent
src=Path(os.environ["AI_FORKLIFT_SOURCE"])
rep=src/"experiments/replay_buffer_three_seeds"
conf=src/"experiments/scientific_confirmation_71000"
prior=src/"experiments/worker_relative_seed42"
frozen_hash="77e56741190026941391084df3b68fe348625418372c8e76dc8e5f8368441ef2"

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

configuration=load(prior/"configuration.json")
recipe_fields=("learning_rate","learning_starts","batch_size","tau","gamma","gradient_steps",
 "target_update_interval","exploration_fraction","exploration_initial_eps","exploration_final_eps",
 "optimize_memory_usage","n_steps","max_grad_norm","action_noise","use_sde","sde_sample_freq","use_sde_at_warmup",
 "replay_buffer_kwargs","policy_kwargs","tensorboard_log","verbose","n_envs")
expected={k:configuration[k] for k in recipe_fields}
expected["replay_buffer_kwargs"] = {}  # SB3 stores the default None as an empty mapping.
registries={}
artifacts=[]
early=[]
stage_steps=list(range(25000,300001,25000))
for seed in (42,123,456):
    for size in (100000,200000):
        base=rep if seed==456 else src
        pref=("dqn_300k" if size==100000 else "dqn_buffer200k_300k")+("" if seed==42 else f"_seed{seed}")
        v=read(base/"logs"/f"{pref}_validation.csv")
        train=read(base/"logs"/f"{pref}_episodes.csv")
        assert [int(r["timesteps"]) for r in v]==stage_steps
        assert all(int(r["episodes"])==90 for r in v)
        assert all((base/"logs"/f"{pref}_{kind}").is_file() for kind in
                   ("episodes.csv","progress.csv","validation.csv","run.txt"))
        best=int(max(v,key=lambda r:(float(r["success_rate"]),float(r["mean_reward"])))["timesteps"])
        assert v[stage_steps.index(best)]["new_best"]=="1"
        hashes={}
        systems=set()
        for label,step in [("best",best),("final",300000)]+[(f"step{t}",t) for t in stage_steps]:
            p=base/"models"/f"{pref}_{label}.zip"
            zhash=sha(p)
            with ZipFile(p) as z:
                d=json.loads(z.read("data"))
                system=z.read("system_info.txt").decode().strip()
                stack=z.read("_stable_baselines3_version").decode().strip()
                phash=hashlib.sha256(z.read("policy.pth")).hexdigest()
            assert (d["seed"],d["buffer_size"],d["num_timesteps"],d["_total_timesteps"])==(seed,size,step,300000)
            assert d["observation_space"]["_shape"]==[16] and d["action_space"]["n"]=="5"
            assert stack=="2.9.2" and all(d[k]==value for k,value in expected.items()), (p,[k for k in expected if d.get(k)!=expected[k]])
            assert d["_stats_window_size"]==100
            assert d["replay_buffer_class"]["__module__"]=="stable_baselines3.common.buffers"
            assert d["policy_class"]["__module__"]=="stable_baselines3.dqn.policies"
            sig=d["train_freq"][":serialized:"]
            if not artifacts:
                train_freq_serialized=sig
            assert sig==train_freq_serialized
            systems.add(system)
            hashes[label]=phash
            artifacts.append(dict(path=p.relative_to(src).as_posix(),training_seed=seed,buffer_size=size,
                 role=label,step=step,archive_sha256=zhash,policy_sha256=phash,sb3=stack))
        assert len(systems)==1
        assert hashes["best"]==hashes[f"step{best}"] and hashes["final"]==hashes["step300000"]
        registries[seed,size]=(train,v,hashes,systems.pop())
    a,b=(registries[seed,size] for size in (100000,200000))
    for ti,step in enumerate(stage_steps[:4]):
        subset=lambda r:[x for x in r if int(x["timesteps"])<=step]
        assert subset(a[0])==subset(b[0]) and a[1][ti]==b[1][ti] and a[2][f"step{step}"]==b[2][f"step{step}"]
        early.append(dict(seed=seed,timesteps=step,matching_episode_rows=len(subset(a[0])),
                          policy_match=True,episode_rows_match=True,validation_rows_match=True,
                          policy_sha256=a[2][f"step{step}"]))
write("checkpoint_inventory.csv",artifacts)
write("reproducibility_exact_matches.csv",early)
systems={str(seed):registries[seed,100000][3] for seed in (42,123,456)}
assert all(registries[s,100000][3]==registries[s,200000][3] for s in (42,123,456))
assert len({v.splitlines()[0] for v in systems.values()})==2
assert len({tuple(v.splitlines()[1:]) for v in systems.values()})==1

verification=load(conf/"verification.json")
for path,hashcode in verification["frozen_and_candidate_sha256"].items():
    assert sha(src/path.replace("\\","/"))==hashcode
assert sha(src/"models/dqn_buffer200k_300k_best.zip")==frozen_hash
by_path={a["path"]:a for a in artifacts}
for r in read(conf/"checkpoint_manifest.csv"):
    match=by_path[r["checkpoint"].replace("\\","/")]
    assert (match["archive_sha256"],match["policy_sha256"]) == (r["archive_sha256"],r["policy_sha256"])

source_match=[]
for item in load(rep/"source_hashes.json"):
    name=item["Path"].replace("\\","/").split("/")[-1]
    assert sha(src/name)==item["Hash"].lower()
    source_match.append(name)

protocol=load(conf/"evaluation_protocol.json")
assert protocol["seeds"]==[71000,71599] and protocol["deterministic_dqn"] and not protocol["training"]
assert protocol["random_action_rng"]=="NumPy default_rng(SeedSequence([71000456, episode_seed])) per mission"
assert "deterministic=True" in (conf/"evaluate_confirmation.py").read_text(encoding="utf-8-sig")
assert "deterministic=True" in (src/"evaluate_dqn.py").read_text()
assert "range(20_000, 20_090)" in (src/"evaluate_dqn.py").read_text()
assert "SEEDS=range(60000,60600)" in (prior/"run_experiment.py").read_text(encoding="utf-8-sig")
assert "deterministic=True" in (prior/"run_experiment.py").read_text(encoding="utf-8-sig")
assert read(conf/"episode_results.csv") and verification["episodes"]==10200
for p,start,end in ((prior/"references/frozen_dqn_episodes.csv",60000,60599),
                    (conf/"mission_fingerprints.csv",71000,71599),
                    (src/"logs/final_evaluation_episodes.csv",50000,50599)):
    assert {int(r["seed"]) for r in read(p)}==set(range(start,end+1))

common=src/"experiments"
core=["forklift_env.py","train_dqn.py","evaluate_dqn.py","baselines.py","requirements.txt","test_env.py",
      "test_worker_relative_env.py","worker_relative_env.py","logs/final_evaluation_report.md","logs/final_evaluation_episodes.csv"]
groups={
 "replay_buffer_three_seeds":["source_hashes.json","run_original_trainer.py","analyze_comparison.py","six_run_matrix.csv",
     "three_seed_learning_curves.png","reproducibility.csv","matched_learning_curves.csv"],
 "scientific_confirmation_71000":["audit_seeds.py","evaluate_confirmation.py","analyze_confirmation.py","seed_audit.json",
     "evaluation_protocol.json","checkpoint_manifest.csv","episode_results.csv","scientific_report.md","scientific_figures.pdf"],
 "deep_rl_analysis_seed42":["replay_analysis.py","plot_and_summarize.py","write_report.py","technical_analysis.md",
     "trajectory_transitions.csv","drl_figures.pdf"],
 "worker_relative_seed42":["run_experiment.py","run_treatment.py","analyze_experiment.py","configuration.json",
     "control16/learning_curve.csv","treatment20/learning_curve.csv","paired_differences.csv"],
 "weighted_C_seed42":["run_weighted_experiment.py","analyze_weighted.py","plot_telemetry.py","verify_outputs.py",
     "configuration.json","weighted16/telemetry.csv","paired_differences.csv"],
 "approach_risk_verified_seed42":["run_shaping.py","analyze_shaping.py","verify_shaping_outputs.py",
     "configuration.json","shaped16/training_rewards.csv","paired_differences.csv"]}
inventory=[]
for family,items in [("project",core)]+list(groups.items()):
    for name in items:
        p=(src if family=="project" else common/family)/name
        inventory.append(dict(group=family,path=p.relative_to(src).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
for key in verification["frozen_and_candidate_sha256"]:
    p=src/key.replace("\\","/")
    inventory.append(dict(group="preserved_models",path=p.relative_to(src).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
write("artifact_inventory.csv",inventory)
versions={}
for p in ("numpy","gymnasium","stable-baselines3","torch","cloudpickle","matplotlib","pillow","panda3d","pandas"):
    try:versions[p]=metadata.version(p)
    except metadata.PackageNotFoundError:versions[p]="missing"
result=dict(audit_seconds=perf_counter()-t0,checkpoints_verified=len(artifacts),confirmation_roles_verified=18,
 training_runs_verified=6,paired_early_checks=len(early),source_hash_matches=source_match,
 recorded_training_systems=systems,current_python=sys.version.split()[0],current_os=platform.platform(),
 current_packages=versions,official_model_sha256=frozen_hash,confirmation_protocol=protocol,
 training_configuration={**expected,"replay_capacity":[100000,200000],"seeds":[42,123,456],
     "total_timesteps":300000,"train_freq":"4 environment steps","adam":configuration["optimizer_defaults"],
     "torch_intraop_threads":1,"torch_interop_threads_for_new_runs":4,"replay_timeout_handling":True,
     "device":"cpu","policy":"MlpPolicy","stats_window_size":100,"activation":"ReLU",
     "n_observations":16,"actions":5})
(root/"audit_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(json.dumps(result,indent=2))



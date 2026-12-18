from run_experiment import *

torch.set_num_threads(1)
assert sb3.__version__=="2.9.2" and digest(MODEL)==SHA
folder=ROOT/"treatment20"
folder.mkdir()
with Monitor(WorkerRelativeEnv()) as env:
    model=sb3.DQN("MlpPolicy",env,**CONFIG)
    verify(model,20)
    assert model.num_timesteps==0
    callback=MonitorRun(folder,WorkerRelativeEnv)
    model.learn(total_timesteps=300000,callback=callback,log_interval=None)
    assert [m["timesteps"] for m in callback.metrics]==list(STAGES)
    write_csv(folder/"training_episodes.csv",callback.episodes)
    saved(folder/"duration.json",dict(wall_seconds=perf_counter()-callback.started,
          eval_save_seconds=callback.eval_seconds,num_timesteps=model.num_timesteps))
    print("Completed treatment20",perf_counter()-callback.started,flush=True)
assert digest(MODEL)==SHA

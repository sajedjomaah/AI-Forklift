"""Replay and verify archived missions before drawing the actual Panda3D scene."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from panda3d.core import Point2, Point3, loadPrcFileData
from stable_baselines3 import DQN

parser = argparse.ArgumentParser()
parser.add_argument("project", type=Path)
parser.add_argument("work", type=Path)
args = parser.parse_args()
project = args.project.resolve()
sys.path.insert(0, str(project))
from baselines import new_rule_based_policy, random_policy
from forklift_env import ForkliftEnv
from warehouse_session import ACTIONS, MODEL_PATH, OUTCOMES, WarehouseState
from warehouse_scene import WarehouseScene
from direct.showbase.ShowBase import ShowBase

assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == "77e56741190026941391084df3b68fe348625418372c8e76dc8e5f8368441ef2"
torch.set_num_threads(1)
model = DQN.load(MODEL_PATH, device="cpu")
def rows(path):
    with (project / "experiments" / path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

confirmation = rows("scientific_confirmation_71000/episode_results.csv")
development = rows("worker_relative_seed42/references/frozen_dqn_episodes.csv")
diagnostic = next(x for x in rows("deep_rl_analysis_seed42/q_value_decisions.csv")
                  if x["seed"] == "60001" and x["step"] == "53" and x["checkpoint"] == "275000")
policies = ("random", "rule_based", "seed42_buffer200k_step275000")
plans = [(scene, seed, index, policy) for scene, seed in (("A",71001),("B",71005))
         for index, policy in enumerate(policies)]
plans += [("C",60009,2,policies[2]), ("C",60001,2,policies[2])]
def replay(scene, seed, index, policy):
    env = ForkliftEnv()
    rng = np.random.default_rng(np.random.SeedSequence([71000456,seed]))
    rule = new_rule_based_policy()
    records = []
    states = []
    total = 0.
    try:
        obs, info = env.reset(seed=seed)
        action = None
        reward = 0.
        while True:
            state = WarehouseState(tuple(env.position), env.heading, tuple(env.pallet), tuple(env.delivery_zone),
                (env.worker_x, env.worker_y), env.worker_vx, (env.worker_left,env.worker_right),
                env.carrying, info["picked_up"], info["steps"], OUTCOMES[info["end_reason"]], info["collision_kind"])
            states.append(state)
            records.append(dict(action=None if action is None else ACTIONS[action], reward=reward, total=total,
                    step=state.steps, carrying=bool(state.carrying), status=state.status,
                    collision=state.collision_kind, position=state.position, worker=state.worker))
            if info["end_reason"] != "running":
                break
            if index == 0:
                action = random_policy(obs, rng=rng)
            elif index == 1:
                action = rule(obs)
            else:
                action = int(model.predict(obs, deterministic=True)[0].item())
            if seed == 60001 and state.steps == 52:
                with torch.no_grad():
                    q = model.q_net(torch.as_tensor(obs[None, :]))[0].tolist()
                assert np.allclose(q, [float(diagnostic[f"Q_{i}"]) for i in range(5)], atol=0.0001)
                assert action == int(diagnostic["action_id"])
                records[-1]["q_values_for_next_action"] = q
            obs, reward, _, _, info = env.step(action)
            total += reward
        reference = next(x for x in (development if scene == "C" else confirmation)
                         if int(x["seed"]) == seed and (scene == "C" or x["policy"] == policy))
        assert info["scenario"] == reference["scenario"] == scene, info
        assert len(states) - 1 == int(reference["steps"]), reference
        assert abs(total - float(reference["reward"])) < 1e-7, reference
        assert (state.status == "Delivered") == bool(int(reference["success"]))
        if scene == "C":
            assert (state.collision_kind or "") == reference["collision_kind"]
        else:
            assert all((state.collision_kind == kind) == bool(int(reference[kind]))
                       for kind in ("worker", "wall", "shelf"))
        if seed == 60001:
            assert abs(reward - float(diagnostic["reward"])) < 1e-7
        print(scene, seed, index, state.status, state.collision_kind, state.steps, total, flush=True)
        return states, records
    finally:
        env.close()

missions = {}
for scene,seed,index,policy in plans:
    key = f"{seed}_{index}"
    missions[key] = replay(scene, seed, index, policy)
for seed in (71001, 71005):
    assert missions[f"{seed}_0"][0][0] == missions[f"{seed}_1"][0][0] == missions[f"{seed}_2"][0][0]

loadPrcFileData("", "win-size 960 640\naudio-library-name null\nsync-video false\nnotify-level warning")
app = ShowBase(windowType="offscreen")
app.disableMouse()
app.setBackgroundColor(.035,.065,.10,1)
app.camLens.setFov(45)
view = WarehouseScene(app)
for key,(states,records) in missions.items():
    directory = args.work / "frames" / key
    directory.mkdir(parents=True, exist_ok=True)
    for state,row in zip(states, records):
        view.sync(state)
        if key.startswith("600"):
            app.camera.setPos(9, -5, 13)
            app.camera.lookAt(7.7, 4.7, 0)
        else:
            app.camera.setPos(10, -11, 19)
            app.camera.lookAt(6, 5, 0)
        app.graphicsEngine.renderFrame()
        if state.steps == 0:
            app.graphicsEngine.renderFrame()
        tex = app.win.getScreenshot()
        img = Image.frombytes("RGB",(tex.getXSize(),tex.getYSize()),bytes(tex.getRamImageAs("RGB")))
        img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(directory / f"{state.steps:03}.jpg", quality=92)
        if key == "71001_2":
            row["screen_points"] = {}
            for label, point in (("Forklift", state.position), ("Pallet", state.pallet),
                                ("Dock", state.delivery), ("Shelf",(6,5)), ("Worker",state.worker)):
                projected = Point2()
                if app.camLens.project(app.camera.getRelativePoint(app.render, Point3(*point[:2],.5)),projected):
                    row["screen_points"][label] = [(projected.x+1)/2,(1-projected.y)/2]
    print("Rendered", key, len(states), flush=True)
    (directory / "trace.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
app.destroy()


"""Check the completed outputs and summarize training exposure."""
import csv
import hashlib
import json
import os
from pathlib import Path

root = Path(__file__).parent
source = Path(os.environ["AI_FORKLIFT_SOURCE"])
run = root / "weighted16"

def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

steps = list(range(25000, 300001, 25000))
rows = read(run / "telemetry.csv")
assert [int(r["timesteps"]) for r in rows] == steps
assert [int(r["timesteps"]) for r in read(run / "learning_curve.csv")] == steps
for step in steps:
    episodes = read(run / f"step{step}_episodes.csv")
    assert [int(r["seed"]) for r in episodes] == list(range(60000,60600))
    for r in episodes:
        assert sum(int(r[k]) for k in ("success","collision","timeout")) == 1
    assert (run / f"step{step}.zip").stat().st_size > 0

end = {k: int(v) for k,v in rows[-1].items()}
counts = {}
for scenario in "ABC":
    counts[scenario] = {
        "episode_starts": end[f"{scenario}_episode_starts"],
        "episodes_completed": end[f"{scenario}_episodes_completed"],
        "transitions": end[f"{scenario}_transitions"],
        "replay_resident": end[f"replay_resident_{scenario}"],
        "minibatch_draws": end[f"minibatch_draws_{scenario}"],
        "last_interval_minibatch_draws": end[f"minibatch_draws_{scenario}_interval"],
    }
episodes = read(run / "training_episodes.csv")
for scenario, values in counts.items():
    actual = [r for r in episodes if r["scenario"] == scenario]
    assert len(actual) == values["episodes_completed"]
assert sum(v["transitions"] for v in counts.values()) == 300000
assert sum(v["replay_resident"] for v in counts.values()) == 200000
assert sum(v["minibatch_draws"] for v in counts.values()) == int(read(run / "learning_curve.csv")[-1]["optimizer_updates"]) * 64
events = {k: end[k] for k in ("C_worker_collisions","C_near_worker_wait_actions",
          "C_approach_episodes","C_crossings","C_approach_wait_cross_sequences")}
assert events["C_approach_wait_cross_sequences"] <= events["C_crossings"] <= events["C_approach_episodes"]
model = source / "models/dqn_buffer200k_300k_best.zip"
digest = hashlib.sha256(model.read_bytes()).hexdigest()
configuration = json.loads((root/"configuration.json").read_text())
assert digest == configuration["frozen_checkpoint_sha256"]
result = dict(counts=counts, events=events, frozen_sha256=digest,
              duration=json.loads((run/"duration.json").read_text()),
              episode_evaluations=600*len(steps), seeds=[60000,60599])
with (root/"verification.json").open("x",encoding="utf-8") as f:
    json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))



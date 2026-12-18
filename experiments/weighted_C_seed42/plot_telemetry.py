"""Plot measured scenario exposure and observed training behavior."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
with (root / "weighted16/telemetry.csv").open(newline="",encoding="utf-8") as f:
    rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
steps = [r["timesteps"]/1000 for r in rows]
fig, axs = plt.subplots(2,2,figsize=(12,7),sharex=True,layout="constrained")
def shares(columns):
    counts = np.array([[r[k] for k in columns] for r in rows],dtype=float)
    return 100*counts/counts.sum(axis=1,keepdims=True)

for ax,keys,title in zip(axs.flat,(
    [f"{s}_episode_starts_interval" for s in "ABC"],
    [f"{s}_transitions_interval" for s in "ABC"],
    [f"replay_resident_{s}" for s in "ABC"],
    [f"minibatch_draws_{s}_interval" for s in "ABC"]),
    ("Episode starts per interval","Transitions per interval","Resident replay at checkpoint",
     "Sampled batch rows per interval")):
    for s,values,color in zip("ABC", shares(keys).T, ("#6754a5","#326397","#007b70")):
        ax.plot(steps,values,marker="o",ms=4,label=f"Scenario {s}",color=color)
    ax.set(title=title,ylabel="Composition (%)",xlabel="Training steps (thousands)",ylim=(0,85))
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
axs[0,0].legend(frameon=False)
fig.suptitle("Measured training exposure | seed 42",fontweight="bold")
fig.savefig(root/"scenario_exposure.png",dpi=170)
plt.close(fig)


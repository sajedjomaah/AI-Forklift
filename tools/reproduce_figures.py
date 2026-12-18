"""Regenerate archived figures in a fresh directory without replay or training."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
PRESETS = {
    "confirmation": (
        "scientific_confirmation_71000",
        "analyze_confirmation.py",
        ("checkpoint_manifest.csv", "mission_fingerprints.csv", "verification.json", "episodes"),
    ),
    "deep-rl": (
        "deep_rl_analysis_seed42",
        "plot_and_summarize.py",
        ("trajectory_transitions.csv", "q_value_decisions.csv", "episode_reward_decomposition.csv",
         "matched_checkpoint_preferences.csv", "replay_verification.json"),
    ),
    "failure": ("failure_reproducibility_audit", "analyze_failures.py", ()),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=PRESETS)
    parser.add_argument("--output", required=True, type=Path,
                        help="New directory for the regenerated figures and tables.")
    args = parser.parse_args()
    destination = args.output.expanduser().resolve()
    if destination.exists():
        parser.error(f"Choose a new output directory: {destination}")
    family, script, inputs = PRESETS[args.analysis]
    source = PROJECT / "experiments" / family
    missing = [str(source / name) for name in (script, *inputs) if not (source / name).exists()]
    if missing:
        parser.error("Archived inputs are missing: " + ", ".join(missing))
    destination.mkdir(parents=True)
    # Archived scripts resolve their output next to the script. Copy inputs into
    # the new directory and point their existing source lookup at this checkout.
    for name in (script, *inputs):
        original = source / name
        output = destination / name
        if original.is_dir():
            shutil.copytree(original, output)
        else:
            shutil.copy2(original, output)
    env = {**os.environ, "AI_FORKLIFT_SOURCE": str(PROJECT), "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run([sys.executable, "-B", str(destination / script)],
                               cwd=destination, env=env)
    if completed.returncode:
        raise SystemExit(completed.returncode)
    print(f"Figures and tables saved in {destination}")

if __name__ == "__main__":
    main()


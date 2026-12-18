# AI Forklift

A custom Gymnasium warehouse where a forklift learns to pick up a pallet and deliver it to a dock. The project compares Random, Rule-based, and Stable-Baselines3 Deep Q-Network (DQN) controllers in the same Panda3D simulator.

![Actual Panda3D warehouse viewer](docs/images/warehouse-viewer.png)

**[Download the three-minute demonstration (MP4)](https://raw.githubusercontent.com/sajedjomaah/AI-Forklift/main/docs/demonstration/AI_Forklift_Demonstration.mp4)** · [Scientific report](docs/final/Scientific_Report.pdf) · [Eight-slide presentation](docs/final/Presentation.pdf) · [English subtitles](docs/demonstration/Subtitles.srt)

## Independent confirmation

Each controller faced the same **600 missions** from seeds 71000–71599. The official model is the seed-42 DQN selected at **275,000 training steps** with a 200,000-transition replay buffer.

| Controller | Deliveries | Overall | Scenario A | Scenario B | Scenario C |
|---|---:|---:|---:|---:|---:|
| Random | 0/600 | 0.00% | 0.00% | 0.00% | 0.00% |
| Rule-based | 348/600 | 58.00% | 100.00% | 0.00% | 75.88% |
| Official DQN | 499/600 | 83.17% | 100.00% | 92.16% | 57.29% |

The official DQN led our Rule-based controller by **25.17 percentage points** overall (95% paired mission bootstrap interval **+19.67 to +30.67**). Rule-based performed better in Scenario C, where the worker patrol crosses the delivery route. [Independent confirmation report](experiments/scientific_confirmation_71000/scientific_report.md)

### Replay buffer comparison across three training seeds

These are means and sample standard deviations across training seeds 42, 123, and 456. Each policy was evaluated at a fixed **275,000 training steps** on the same independent confirmation missions.

| Replay buffer | Mean success | Sample standard deviation |
|---|---:|---:|
| 100,000 | 66.06% | 14.17 percentage points |
| 200,000 | 83.94% | 1.35 percentage points |

The larger buffer improved mean success by **17.89 percentage points**, calculated before rounding the group means. This comparison aggregates three training runs per buffer. The official DQN score above comes from one frozen checkpoint. [Six-run matrix](experiments/replay_buffer_three_seeds/six_run_matrix.csv) · [Independent statistics](experiments/scientific_confirmation_71000/buffer_group_statistics.csv)

The [published final evaluation](logs/final_evaluation_report.md) used seeds 50000–50599. Checkpoint selection used validation seeds 20000–20089; exploratory Scenario C experiments used development seeds 60000–60599.

## Install and run

The audited environment used **64-bit Python 3.11.4 on Windows**, PyTorch **2.15.0+cpu**, and Stable-Baselines3 **2.9.2**. Training and evaluation use CPU and one PyTorch intra-op thread. The seed-456 runs used four inter-op threads, the installed runtime default. Install in a new virtual environment.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements-lock.txt
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -B -m unittest discover -v
```

The CPU build reports `2.15.0+cpu` and `None` for the CUDA build. The lock pins the installed distribution versions. Use a compatible CPU wheel source if the exact build is unavailable for your platform. For a general setup, use `python -m pip install -r requirements.txt`. Cross-platform bitwise reproduction has not been verified. [Dependency lock](requirements-lock.txt)

```powershell
# Interactive viewer
python -B visualize_warehouse.py

# Quick comparison on two missions outside the published final set
python -B evaluate_dqn.py --model models/dqn_buffer200k_300k_best.zip --seed 42 --episodes 2

# Original 90-mission checkpoint validation
python -B evaluate_dqn.py --model models/dqn_buffer200k_300k_best.zip --validation
```

The viewer supports all three controllers, scenario and seed selection, camera controls, pause, reset, and single-step execution. Select Reset to apply the controller, scenario, and seed. It needs a graphical display for normal interactive use. Run the commands above from the repository root.

## Warehouse and DQN

The continuous **12 × 10** warehouse has two shelves and a horizontal worker patrol. Episodes end on delivery, collision, or the 500-step limit.

| Scenario | Mission |
|---|---|
| A | East-facing start and basic pallet pickup route. |
| B | North-facing start and relocated pallet, requiring different shelf navigation. |
| C | A-style pickup geometry with a worker patrol across the delivery route. |

The 16 observations describe pose, target distance and bearing, four obstacle rays, relative worker position and velocity, and carrying status. The five actions are Forward, Turn Left, Turn Right, Wait, and Reverse. Rewards include signed progress, the step cost, pickup and delivery bonuses, and collision and timeout penalties.

Random samples the five actions uniformly. Rule-based reacts to bearing, clearance, and worker position. The Stable-Baselines3 DQN uses two 128-unit ReLU layers to estimate one value per action. It learns from replay minibatches with a separate target network and uses greedy inference during evaluation.

## Training and reproduction

Training is optional for using the bundled model. The original trainer refuses to overwrite an existing run. Run these examples in a **fresh writable copy** of the source tree without archived outputs at the requested names.

```powershell
python -B train_dqn.py --seed 456 --buffer-size 100000 --timesteps 300000
python -B train_dqn.py --seed 456 --buffer-size 200000 --timesteps 300000
```

All six original runs use uniform A/B/C sampling, the original 16 features and reward, 128×128 hidden layers, batch 64, Adam at `1e-4`, gamma `0.99`, and target updates every 1,000 steps. For isolated training outputs, the full command guide also documents the archived trainer launcher. The figure runner regenerates results from archived CSVs without loading a policy or performing inference. Each output directory must be new.

```powershell
python -B tools/reproduce_figures.py confirmation --output scratch/confirmation
python -B tools/reproduce_figures.py deep-rl --output scratch/deep-rl
python -B tools/reproduce_figures.py failure --output scratch/failure
```

[Reproduction command guide](experiments/failure_reproducibility_audit/reproduction_commands.md) · [Verification and limitations](experiments/failure_reproducibility_audit/reproducibility_audit.md)

## Project structure

| Path | Contents |
|---|---|
| `forklift_env.py`, `baselines.py` | Gymnasium environment and baseline controllers |
| `train_dqn.py`, `evaluate_dqn.py` | DQN training and evaluation |
| `visualize_warehouse.py`, `warehouse_scene.py`, `warehouse_session.py` | Panda3D viewer, scene, and controls |
| [models](models/) | Official checkpoint and selected experimental checkpoints |
| [experiments](experiments/README.md), [logs](logs/) | Configurations, evidence, figures, and evaluation records |
| `tools/` | Figure regeneration |
| [docs/final](docs/final/), [docs/demonstration](docs/demonstration/) | University PDFs and demonstration assets |

## Limitations

The evaluation used unseen missions within three existing scenario families on one warehouse layout. Moving-worker avoidance remains the main weakness. Some 300k checkpoints performed worse than their 275k counterparts. Worker-relative observations, increased Scenario C exposure, and approach-risk reward shaping were exploratory single-training-seed experiments. The original seed-42 checkpoint remains the official model. [Failure analysis](experiments/failure_reproducibility_audit/failure_analysis.md) · [Scenario C experiments](experiments/failure_reproducibility_audit/scenario_c_consolidation.md)

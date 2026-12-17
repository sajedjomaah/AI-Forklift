# AI Forklift

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Environment-Gymnasium-007B70)
![Stable-Baselines3](https://img.shields.io/badge/Agent-Stable--Baselines3-5553A5)
![Panda3D](https://img.shields.io/badge/Viewer-Panda3D-13253B)

Autonomous warehouse navigation using a Deep Q-Network (DQN). The forklift must collect an aligned pallet, avoid shelves and a moving worker, then deliver the pallet to the dock. This project compares a learned controller with Random and Rule-based baselines in the same simulator.

![Actual Panda3D viewer showing the forklift, shelves, worker patrol, and dock](docs/images/warehouse-viewer.png)

## Results

Each frozen controller faced the same **600 previously unseen missions**, using seeds **50000?50599**. DQN inference was deterministic.

| Controller | Deliveries | Overall success | A ? 200 | B ? 203 | C ? 197 | Collision rate | Timeout rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 0 / 600 | 0.00% | 0.00% | 0.00% | 0.00% | 75.83% | 24.17% |
| Rule-based | 344 / 600 | 57.33% | 100.00% | 0.00% | 73.10% | 42.67% | 0.00% |
| DQN | 493 / 600 | **82.17%** | 100.00% | **86.70%** | 59.39% | 16.00% | 1.83% |

DQN led rule-based by **24.83 percentage points** overall (95% paired bootstrap interval **+19.50 to +30.17 pp**). Scenario B drove the advantage. Rule-based led in Scenario C, where all 80 DQN failures were worker collisions. [Final evaluation report](logs/final_evaluation_report.md) ? [Episode data](logs/final_evaluation_episodes.csv) ? [Paired intervals](logs/final_evaluation_bootstrap.csv)

## Run the viewer

From the repository root with Python 3.11:

```
python -m pip install -r requirements.txt
python -B visualize_warehouse.py
```

Select Random, Rule-based, or DQN, then choose a scenario and seed. Use Start, Pause, Reset, or Step to control playback. The three camera modes are Isometric, Top-down, and Follow forklift.

Run the test suite with `python -B test_env.py`. Training and evaluation entry points are `train_dqn.py` and `evaluate_dqn.py`.

## Environment and controllers

The 12 ? 10 Gymnasium warehouse contains two static shelves, a pallet, a delivery dock, and a worker on a horizontal patrol. A mission ends at delivery, collision, or the 500-step limit.

| Scenario | Navigation challenge |
|---|---|
| A | Start facing east with the pallet on the basic pickup route. |
| B | Start facing north at a different position and reach a relocated pallet. |
| C | Reuse A's pickup geometry while the worker patrol intersects the delivery route. |

The 16-value observation encodes forklift pose, target distance and bearing, four obstacle rays, relative worker position and velocity, and carrying status. The five actions are forward, left, right, wait, and reverse. Rewards combine progress toward the active target, a step cost, pickup and delivery bonuses, and collision and timeout penalties.

- **Random** samples the five actions uniformly.
- **Rule-based** reacts to target bearing, clearance, and worker position. It can detour, wait, or reverse.
- **DQN** estimates the return for each action and chooses the highest-valued action during evaluation.

## DQN training and optimization

```mermaid
flowchart LR
    O["16 observations"] --> M["128 ReLU ? 128 ReLU"]
    M --> Q["5 action values"]
    Q --> E["Gymnasium warehouse"]
    E --> R["Replay buffer ? 200,000 transitions"]
    R --> M
```

Stable-Baselines3 supplies DQN, including minibatch replay, epsilon-greedy exploration, and a separate target network. Optimization tested learning rate, target update interval, exploration duration, replay capacity, network width, and curriculum. The larger replay buffer improved both training seeds' validation-selected checkpoints on a separate development set. The retained configuration uses learning rate `1e-4`, target synchronization every 1,000 steps, exploration fraction `0.3`, and uniform scenario sampling.

The bundled [checkpoint](models/dqn_buffer200k_300k_best.zip) uses seed 42 and was selected at **275,000 training timesteps**. Checkpoint selection used seeds **20000?20089**, and buffer confirmation used **40000?40599**. Episode length in the final evaluation measures steps within a single mission.

## Project files

| Path | Purpose |
|---|---|
| `forklift_env.py` | Scenario definitions, dynamics, collisions, and rewards |
| `baselines.py` | Random and Rule-based policies |
| `train_dqn.py`, `evaluate_dqn.py` | DQN training and evaluation |
| `visualize_warehouse.py`, `warehouse_scene.py`, `warehouse_session.py` | Panda3D application, rendering, and simulation adapter |
| `test_env.py`, `requirements.txt` | Test suite and Python dependencies |
| `models/` | Frozen selected DQN checkpoint |
| `logs/` | Checkpoint validation summaries and final evaluation data |
| `docs/` | Report, slide deck, and simulator screenshot |

**Technology stack** ? Python, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Panda3D.

## Report and presentation

| Deliverable | Files |
|---|---|
| Technical report | [PDF](docs/AI_Forklift_Final_Report.pdf) ? [DOCX](docs/AI_Forklift_Final_Report.docx) |
| University presentation | [PowerPoint with speaker notes](docs/AI_Forklift_Final_Presentation.pptx) ? [PDF](docs/AI_Forklift_Final_Presentation.pdf) |

## Limitations and future work

The test measures three mission templates on one simulated floor plan. Worker avoidance remains the main weakness of the selected DQN. Future experiments can isolate crossing decisions, track worker collision rates alongside deliveries, and test more layouts, patrols, and training seeds.

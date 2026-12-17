# AI Forklift final evaluation

The three frozen controllers each faced the same 600 seeds, 50000?50599. The available experiment history and saved records showed no prior use of this range. Training used seeds 42 and 123, checkpoint selection used 20000?20089, and replay-buffer confirmation used 40000?40599.

The DQN checkpoint was models/dqn_buffer200k_300k_best.zip, trained with seed 42 and selected at **275,000 training timesteps**. Mean steps measure steps per evaluation episode. DQN used deterministic predictions. Random used one independent NumPy RNG seeded with 50000. All controllers received identical initial observations and scenario assignments.

## Results

| Controller | Episodes | Deliveries | Success | Pickup | Collision | Timeout | Mean reward | Mean steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 600 | 0 | 0.00% | 8.50% | 75.83% | 24.17% | -41.56 | 283.38 |
| Rule-based | 600 | 344 | 57.33% | 100.00% | 42.67% | 0.00% | 57.00 | 92.36 |
| DQN | 600 | 493 | 82.17% | 100.00% | 16.00% | 1.83% | 95.60 | 75.40 |

| Controller | A (200) | B (203) | C (197) |
| --- | --- | --- | --- |
| Random | 0/200 (0.00%) | 0/203 (0.00%) | 0/197 (0.00%) |
| Rule-based | 200/200 (100.00%) | 0/203 (0.00%) | 144/197 (73.10%) |
| DQN | 200/200 (100.00%) | 176/203 (86.70%) | 117/197 (59.39%) |

**DQN** achieved the most deliveries overall. Scenario A ? **Rule-based and DQN**. Scenario B ? **DQN**. Scenario C ? **Rule-based**.

## Paired delivery differences

Differences are DQN minus baseline in percentage points. We used 50,000 paired episode bootstrap resamples with NumPy seed 1414 and report 95% percentile intervals. Scenario intervals resample within each scenario. The intervals describe the fixed controllers on this mission distribution.

| Comparison | Scenario | Pairs | DQN only | Same | Baseline only | Difference (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQN vs Random | Overall | 600 | 493 | 107 | 0 | +82.17 | +79.00 to +85.17 |
| DQN vs Random | A | 200 | 200 | 0 | 0 | +100.00 | +100.00 to +100.00 |
| DQN vs Random | B | 203 | 176 | 27 | 0 | +86.70 | +81.77 to +91.13 |
| DQN vs Random | C | 197 | 117 | 80 | 0 | +59.39 | +52.79 to +65.99 |
| DQN vs Rule-based | Overall | 600 | 227 | 295 | 78 | +24.83 | +19.50 to +30.17 |
| DQN vs Rule-based | A | 200 | 0 | 200 | 0 | +0.00 | +0.00 to +0.00 |
| DQN vs Rule-based | B | 203 | 176 | 27 | 0 | +86.70 | +81.77 to +91.13 |
| DQN vs Rule-based | C | 197 | 51 | 68 | 78 | -13.71 | -24.87 to -2.54 |

## Failure analysis

Collisions and timeouts partition failures by outcome. The pickup columns partition the same failures by mission stage.

| Controller | Collisions | Timeouts | Failed before pickup | Failed after pickup | Wall | Shelf | Worker |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 455 | 145 | 549 | 51 | 323 | 132 | 0 |
| Rule-based | 256 | 0 | 0 | 256 | 0 | 203 | 53 |
| DQN | 96 | 11 | 0 | 107 | 0 | 16 | 80 |

DQN failures by scenario.

| Scenario | Failures | Timeouts | Wall | Shelf | Worker |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 0 | 0 |
| B | 27 | 11 | 0 | 16 | 0 |
| C | 80 | 0 | 0 | 0 | 80 |

## Verification

All 16 environment tests passed, including both checkers. Each controller completed 600 episodes. All actions and observations passed their Gymnasium space checks. The run performed inference only. DQN weights and training timestep count stayed fixed in memory. SHA-256 checks matched all existing source files, model archives, and logs before and after the run.

Selected checkpoint SHA-256 ? 77e56741190026941391084df3b68fe348625418372c8e76dc8e5f8368441ef2

The companion CSV files contain the episode records, overall summary, per-scenario summary, and bootstrap comparisons.

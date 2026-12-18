# Experimental candidates | Existing development results

These checkpoints were preserved and were excluded from the independent replay-buffer comparison. Results below are from the existing greedy evaluations on development seeds 60000–60599, with the original evaluation reward.

| Checkpoint | Overall | A | B | C | C worker collision | C timeout | Mean reward | Mean episode steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reward-shaped 250k | 86.17% | 100.00% | 100.00% | 57.22% | 42.78% | 0.00% | 101.00 | 68.34 |
| Worker-relative 300k | 84.17% | 100.00% | 100.00% | 51.03% | 48.97% | 0.00% | 98.00 | 69.37 |

- [Reward-shaped model](../approach_risk_verified_seed42/shaped16/step250000.zip) and [learning curve](../approach_risk_verified_seed42/shaped16/learning_curve.csv).
- [Worker-relative model](../worker_relative_seed42/treatment20/step300000.zip) and [learning curve](../worker_relative_seed42/treatment20/learning_curve.csv).
- [Verification](verification.json) records both preserved hashes.

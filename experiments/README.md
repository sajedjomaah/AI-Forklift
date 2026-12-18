# Scientific experiment index

Training seed, evaluation mission seed, and checkpoint timestep are distinct. Paths below refer to the complete local archive. The proposed publication manifest separates primary evidence from the bulk checkpoint archive.

## Original optimization runs

The original trainer and evaluator use the 16-feature simulator and greedy validation on seeds 20000–20089 every 25k steps. In the table, the two listed seeds have their own validation CSV, episode and progress logs, and periodic, best, and final checkpoints. Stems link to the seed-42 validation CSV, with the seed-123 run named separately where useful.

| Question | Training change | Artifacts |
|---|---|---|
| 100k-step pilot | Seed 42, 100k replay | Final checkpoint (archived as `../models/dqn_pilot.zip`), [pilot diagnostics](../logs/dqn_pilot_diagnostics.csv) |
| Original 300k | Seeds 42 and 123, 100k replay | [Seed 42 validation](../logs/dqn_300k_validation.csv), [seed 123 validation](../logs/dqn_300k_seed123_validation.csv) |
| Learning rate | 3e-5, seeds 42 and 123 | [Seed 42](../logs/dqn_lr3e5_seed42_validation.csv), [seed 123](../logs/dqn_lr3e5_seed123_validation.csv) |
| Target interval | 5,000 steps, seeds 42 and 123 | [Seed 42](../logs/dqn_300k_target5000_validation.csv), [seed 123](../logs/dqn_300k_seed123_target5000_validation.csv) |
| Exploration | Decay fraction 0.6, seeds 42 and 123 | [Seed 42](../logs/dqn_300k_explore06_validation.csv), [seed 123](../logs/dqn_300k_seed123_explore06_validation.csv) |
| Replay capacity | 200k, seeds 42 and 123, 128×128 | [Seed 42](../logs/dqn_buffer200k_300k_validation.csv), [seed 123](../logs/dqn_buffer200k_300k_seed123_validation.csv), [official 275k model](../models/dqn_buffer200k_300k_best.zip) |
| Network width | 256×256, 200k replay, seeds 42 and 123 | [Seed 42](../logs/dqn_net256_buffer200k_300k_validation.csv), [seed 123](../logs/dqn_net256_buffer200k_300k_seed123_validation.csv) |
| Curriculum | A → A/B → A/B/C, 200k replay, seeds 42 and 123 | [Seed 42](../logs/dqn_curriculum_buffer200k_300k_validation.csv), [seed 123](../logs/dqn_curriculum_buffer200k_300k_seed123_validation.csv) |

The earlier confirmation protocol used seeds 40000–40599. The available tree contains the protocol reference but lacks the standalone episode files. The separately preserved [published final evaluation](../logs/final_evaluation_report.md) uses 50000–50599.

## Reproducible study and targeted development experiments

| Experiment | Purpose and configuration | Results and checkpoints |
|---|---|---|
| Six-run replay-buffer comparison | 100k versus 200k replay, seeds 42, 123, and 456, original 300k setup | [Run matrix](replay_buffer_three_seeds/six_run_matrix.csv), [figure](replay_buffer_three_seeds/three_seed_learning_curves.png), [early equality](replay_buffer_three_seeds/reproducibility.csv), [seed-456 checkpoint archive](replay_buffer_three_seeds/models/) |
| Worker-relative observations | Seed 42, 200k replay, 16-feature control versus 20-feature treatment | [Configuration](worker_relative_seed42/configuration.json), [matched data](worker_relative_seed42/matched_checkpoints.csv), [figure](worker_relative_seed42/greedy_learning_curves.png), [candidate](worker_relative_seed42/treatment20/step300000.zip) |
| Weighted Scenario C exposure | Seed 42, original features and reward, train with A/B/C probabilities 25/25/50 | [Configuration](weighted_C_seed42/configuration.json), [matched data](weighted_C_seed42/matched_checkpoints.csv), [figure](weighted_C_seed42/greedy_learning_curves.png), [checkpoints](weighted_C_seed42/weighted16/) |
| Approach-risk shaping | Seed 42, original features and scenario distribution, bounded potential-based training reward | [Configuration](approach_risk_verified_seed42/configuration.json), [matched data](approach_risk_verified_seed42/matched_checkpoints.csv), [figure](approach_risk_verified_seed42/greedy_learning_curves.png), [250k candidate](approach_risk_verified_seed42/shaped16/step250000.zip) |
| Independent scientific confirmation | Original frozen controllers and six DQN runs on shared seeds 71000–71599, fixed role assignments | [Report](scientific_confirmation_71000/scientific_report.md), [seed audit](scientific_confirmation_71000/seed_audit.json), [checkpoint manifest](scientific_confirmation_71000/checkpoint_manifest.csv), [figures](scientific_confirmation_71000/scientific_figures.pdf) |
| Deep RL analysis | Read-only replay of the official 275k policy and late checkpoint comparisons on saved development seeds | [Report](deep_rl_analysis_seed42/technical_analysis.md), [Q tables](deep_rl_analysis_seed42/q_value_decisions.csv), [figures](deep_rl_analysis_seed42/drl_figures.pdf) |
| Failure and reproducibility audit | Confirmation failure classes, matched checkpoint transitions, Scenario C consolidation and provenance | [Failure report](failure_reproducibility_audit/failure_analysis.md), [Scenario C summary](failure_reproducibility_audit/scenario_c_consolidation.md), [reproducibility audit](failure_reproducibility_audit/reproducibility_audit.md), [verification and inventory](failure_reproducibility_audit/audit_verification.json), [figure](failure_reproducibility_audit/paired_outcome_changes.pdf) |

The initial shaping attempt (archived as `approach_risk_seed42/verified_run.txt`) stopped at verification and is provenance for the corrected run. It contains no training results. See the [command guide](failure_reproducibility_audit/reproduction_commands.md) and the root README for portable regeneration.

[Final university deliverables](../docs/final/) · [Document generation and organization](../docs/REPOSITORY_ORGANIZATION.md)

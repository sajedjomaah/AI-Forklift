# Experiment 3 | Potential-based approach-risk reward shaping

The opt-in training wrapper computes point-to-segment clearance to the exact reflected worker patrol over 0.5 seconds. Its potential is bounded between -0.10 and zero. The training adjustment is 0.99 times the successor potential minus the current potential. True terminals have zero successor potential. Truncations retain the real final-state potential and the verified SB3 timeout bootstrap.

Training uses seed 42, the original uniform 16-feature simulator, 300,000 steps, and the original DQN configuration. The saved unshaped seed-42 control, frozen DQN, and rule-based evaluation records are reused. Every new checkpoint uses the original reward and greedy predictions on seeds 60000-60599.

- configuration.json records the fixed settings.
- verification_and_training.txt records all tests and checkpoint progress.
- shaped16 contains checkpoint ZIPs, original-reward episode records, behavioral counts, training rewards and timings.
- matched_checkpoints.csv and paired_differences.csv contain the comparisons and paired 95% bootstrap intervals. Curve-mean intervals preserve the 12-checkpoint cluster for each evaluation seed.
- failure_counts.csv includes all terminal outcomes by scenario and checkpoint.
- checkpoint_behavior.csv summarizes the observed crossing proxy and near-worker actions in C. These actions are recorded while carrying and at or south of the patrol, within 1 unit of the worker, before the first counted crossing. The crossing proxy can miss valid detours outside the patrol corridor. Existing reference and control records lack this behavioral telemetry.

The original test failure is preserved separately in the prior approach_risk_seed42 folder.

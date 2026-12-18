# Replay-buffer comparison | seeds 42, 123, and 456

This archive adds the two missing seed-456 runs to the four saved original runs. Each run trains a 16-feature DQN from scratch for 300,000 environment steps. Replay capacity is the only hyperparameter varied within a training seed. The original trainer uses uniform scenario selection, the original environment and reward, and validation on the same 90 seeds (20000-20089) every 25,000 steps.

- models and logs contain the two seed-456 runs, with all periodic, best, and final checkpoints.
- six_run_matrix.csv lists the original and new run scores and durations.
- matched_learning_curves.csv lists each seed's paired metrics and differences at all 12 checkpoints.
- three_seed_curve_statistics.csv lists the mean and sample standard deviation across training seeds for each matched checkpoint.
- three_seed_summary.csv summarizes best, fixed 275k, and final results.
- reproducibility.csv records the exact policy payload, episode record, and validation comparisons through 100k.
- benchmark files record short in-memory performance probes. Their models were not saved or included in the experiment.
- tests.txt records the pre-training test run.

The 90 validation missions have been used for checkpoint selection. These comparisons describe validation performance. The published final evaluation set was not used.

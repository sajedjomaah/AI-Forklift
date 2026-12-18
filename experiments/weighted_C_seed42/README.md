# Experiment 2 | Increased Scenario C exposure

This isolated experiment compares two 16-feature DQNs trained from scratch with seed 42. The weighted run samples one scenario per episode with probabilities A 25%, B 25%, C 50%. The saved control sampled uniformly. Both use 300,000 environment steps and the original 200,000-entry replay buffer, 128 x 128 MLP and 1,000-step target update interval. Both use deterministic evaluation on the same 600 development seeds every 25,000 steps.

- configuration.json records DQN options, the frozen model hash and the behavioral thresholds established before the run.
- weighted16 contains every checkpoint, its episode outcomes, training logs, timing and cumulative and interval telemetry.
- matched_checkpoints.csv holds the full control and weighted evaluation and optimization series.
- paired_differences.csv reports weighted minus control at every checkpoint and comparisons against the frozen DQN and rule-based references at 275k and 300k.
- verification.json records evaluated seeds, event counts, model digest and duration.

The paired interval is a percentile bootstrap with 50,000 draws at a fixed RNG seed. The curve-mean interval resamples evaluation missions and keeps their 12 checkpoint outcomes together. These intervals measure uncertainty over missions conditional on the two policies' single training seed.

Episode starts count scenarios that received at least one training action. Residency counts transitions in the actual replay ring at the checkpoint, after any eviction. Batch counts include repeated draws and are measured from the indices SB3 already sampled. The crossing proxy counts only carrying approaches and completions near the horizontal worker patrol. It can omit valid detours or approaches that skip the qualifying band.

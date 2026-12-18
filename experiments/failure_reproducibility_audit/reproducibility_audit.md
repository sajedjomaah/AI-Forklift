# Reproducibility audit

## Verified records

The audit verified all 84 checkpoints across six original 300k runs. Each run has 12 periodic checkpoints, a validation-selected best alias and a final alias. The checkpoint metadata matches its seed and replay capacity, the saved policy hashes match their checkpoint aliases, and all 18 roles match the independent confirmation manifest. Across the three capacity pairs, policy payloads, completed episode rows and all validation fields matched at 25k, 50k, 75k, and 100k. These are 12 exact matched checks across the three training seeds.

The 16-feature environment and 5-action space, 128 × 128 ReLU MLP, Adam at 1e-4, gamma 0.99, hard target synchronization every 1,000 steps, batch 64, 5,000 warm-up steps, one update every four environment steps, and epsilon 1.0 to 0.05 over 30% of training were verified. The CPU runs use one environment, one PyTorch intra-op thread, one-step returns, standard replay with timeout bootstrapping, clipping at 10, tau 1 and the original uniform scenario sampling and reward. Replay capacity is 100k or 200k. The six archives, trainer and validated configuration are the evidence. The saved configuration's null replay kwargs become an empty mapping in SB3 archive metadata. See audit_verification.json for the full settings, including optimizer defaults.

The checkpoints record Python 3.11.4, SB3 2.9.2, PyTorch 2.15.0+cpu, NumPy 2.1.3, Gymnasium 1.2.3 and cloudpickle 3.1.3. Seeds 42 and 123 record Windows build 26200; seed 456 records build 26300. The local audit environment records its own package versions. The trainer, environment and deterministic evaluator source hashes matched the seed-456 source manifest. The official checkpoint and both experimental candidates matched their recorded hashes.

## Seed namespaces and evaluation

| Purpose | Seeds | Procedure |
|---|---|---|
| Original DQN training | 42, 123, 456 | SB3 seed for a single CPU environment and its training RNGs. Reset samples A/B/C uniformly per mission. |
| Original checkpoint validation | 20000–20089 | Fixed 90 missions, greedy predictions every 25k. Best selected by deliveries with mean reward as tie-breaker. |
| Pilot evaluation | 10000–10299 | Historical pilot range. Separate pinned-scenario pilot diagnostics also used 20000–20009. |
| Earlier replay confirmation | 40000–40599 | Historical report records the range. Standalone confirmation episode CSVs were not found. |
| Published final evaluation | 50000–50599 | Preserved. Greedy DQN, matching mission starts, one separate NumPy RNG seeded 50000 for Random. |
| Scenario C development | 60000–60599 | Saved greedy records using the original reward. Checkpoint-matched treatment comparisons. |
| Independent confirmation | 71000–71599 | Original environment, greedy DQN, initial-state fingerprints, 15 distinct DQN policies, two baselines. Random uses NumPy default_rng(SeedSequence([71000456, episode_seed])) separately for each mission. |

The record for 71000–71599 documents what was known before evaluation. Its audit detects seed use in saved material; unlogged historical trials cannot be ruled out. These seeds now have a recorded use. The original no-prior-use audit is preserved.

## Reproduction blockers and limits

- **Dependency lock missing.** requirements.txt lists broad lower-level dependencies without a complete version lock. Explicit CPU PyTorch provenance is absent from that file. Plotting uses Matplotlib and PNG verification uses Pillow, both installed here and absent as explicit direct requirements. SB3 may install plotting packages transitively. The command guide lists the versions used. The old machine's complete package and OS state is not recoverable from archive metadata.
- **Artifact prerequisites are implicit.** The inherited scripts expect AI_FORKLIFT_SOURCE to point to a complete archived tree with the exact checkpoint/log filenames. The scientific evaluation and figure scripts depend on the earlier worker-relative helper and the six-run archive. A code-only checkout can lack these inputs. The guide uses fresh scratch output locations because the scripts create output files exclusively or refuse to overwrite existing run artifacts.
- **Historical replay gaps.** The on-disk checkout did not contain the standalone Phase 11 confirmation episodes or a dedicated runner for the published three-controller evaluation. The published tables and episode CSVs survive. The six original progress logs contain episode metrics but no historical TD-loss stream or replay sampler trace. Those quantities cannot be reconstructed as historical observations.
- **Portability.** A few archived console logs and source-hash manifests contain absolute Windows paths; those are provenance rather than input paths. Several historical runners require an explicit project-root environment variable and use filename conventions. There is no Git metadata in this relocated directory, so the audit identifies software by checkpoint and source hashes rather than commit IDs.
- **Scope.** This audit verified archived artifacts and ran the existing tests. It did not reproduce full training or rerun confirmation policies. Cross-platform bitwise training equality and the behavior frequency outside the small diagnostic trace set remain unverified.

For a reproducible handoff, preserve this archive with its manifest, pin the CPU environment, and keep reruns in separate output directories. If additional failure telemetry is ever authorized, record pre-action worker clearance, action, pickup status and route progress to distinguish reduced exposure from improved crossing safety.


## Test and execution record

The existing suite passed all 20 tests in 321.639 seconds. The failure analysis and figure generation took 14.802 seconds and the archive audit took 5.987 seconds. Analysis ran while the test process was active, so the durations should not be added as elapsed wall time. No simulator replays or model training were needed for the failure analysis.

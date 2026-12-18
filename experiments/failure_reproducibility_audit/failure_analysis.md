# Failure and behavior analysis

The confirmation set contains 600 missions per policy: 197 A, 204 B and 199 C. Outcomes were mutually exclusive. Counts are followed by percentages using the row's mission count, including successful missions in the denominator.

## Reference controllers

| Policy | Scope | N | Delivery | Worker | Shelf | Wall | Timeout |
|---|---|---|---|---|---|---|---|
| Random | overall | 600 | 0 (0.00%) | 0 (0.00%) | 131 (21.83%) | 316 (52.67%) | 153 (25.50%) |
| Random | A | 197 | 0 (0.00%) | 0 (0.00%) | 17 (8.63%) | 110 (55.84%) | 70 (35.53%) |
| Random | B | 204 | 0 (0.00%) | 0 (0.00%) | 90 (44.12%) | 88 (43.14%) | 26 (12.75%) |
| Random | C | 199 | 0 (0.00%) | 0 (0.00%) | 24 (12.06%) | 118 (59.30%) | 57 (28.64%) |
| Rule-based | overall | 600 | 348 (58.00%) | 48 (8.00%) | 204 (34.00%) | 0 (0.00%) | 0 (0.00%) |
| Rule-based | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Rule-based | B | 204 | 0 (0.00%) | 0 (0.00%) | 204 (100.00%) | 0 (0.00%) | 0 (0.00%) |
| Rule-based | C | 199 | 151 (75.88%) | 48 (24.12%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Official DQN | overall | 600 | 499 (83.17%) | 85 (14.17%) | 13 (2.17%) | 0 (0.00%) | 3 (0.50%) |
| Official DQN | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Official DQN | B | 204 | 188 (92.16%) | 0 (0.00%) | 13 (6.37%) | 0 (0.00%) | 3 (1.47%) |
| Official DQN | C | 199 | 114 (57.29%) | 85 (42.71%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

Random picked up 54 of 600 pallets. The policy registered no worker contacts in this set, but delivered no missions. Its high shelf, wall and timeout shares show why overall worker contact alone is an exposure-dependent measure. Exposure to the worker's crossing was not recorded in these episode-level files.

## Original 200k runs and checkpoint roles

Best checkpoints were selected using earlier validation. When best equals fixed 275k, the rows refer to the same evaluation and should not be counted twice.

| Policy | Scope | N | Delivery | Worker | Shelf | Wall | Timeout |
|---|---|---|---|---|---|---|---|
| Seed 42 / Validation best | overall | 600 | 499 (83.17%) | 85 (14.17%) | 13 (2.17%) | 0 (0.00%) | 3 (0.50%) |
| Seed 42 / Validation best | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 42 / Validation best | B | 204 | 188 (92.16%) | 0 (0.00%) | 13 (6.37%) | 0 (0.00%) | 3 (1.47%) |
| Seed 42 / Validation best | C | 199 | 114 (57.29%) | 85 (42.71%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 42 / Fixed 275k | overall | 600 | 499 (83.17%) | 85 (14.17%) | 13 (2.17%) | 0 (0.00%) | 3 (0.50%) |
| Seed 42 / Fixed 275k | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 42 / Fixed 275k | B | 204 | 188 (92.16%) | 0 (0.00%) | 13 (6.37%) | 0 (0.00%) | 3 (1.47%) |
| Seed 42 / Fixed 275k | C | 199 | 114 (57.29%) | 85 (42.71%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 42 / Final 300k | overall | 600 | 230 (38.33%) | 94 (15.67%) | 78 (13.00%) | 0 (0.00%) | 198 (33.00%) |
| Seed 42 / Final 300k | A | 197 | 134 (68.02%) | 0 (0.00%) | 1 (0.51%) | 0 (0.00%) | 62 (31.47%) |
| Seed 42 / Final 300k | B | 204 | 96 (47.06%) | 0 (0.00%) | 77 (37.75%) | 0 (0.00%) | 31 (15.20%) |
| Seed 42 / Final 300k | C | 199 | 0 (0.00%) | 94 (47.24%) | 0 (0.00%) | 0 (0.00%) | 105 (52.76%) |
| Seed 123 / Validation best | overall | 600 | 499 (83.17%) | 86 (14.33%) | 15 (2.50%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Validation best | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Validation best | B | 204 | 189 (92.65%) | 0 (0.00%) | 15 (7.35%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Validation best | C | 199 | 113 (56.78%) | 86 (43.22%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Fixed 275k | overall | 600 | 499 (83.17%) | 86 (14.33%) | 15 (2.50%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Fixed 275k | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Fixed 275k | B | 204 | 189 (92.65%) | 0 (0.00%) | 15 (7.35%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Fixed 275k | C | 199 | 113 (56.78%) | 86 (43.22%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Final 300k | overall | 600 | 465 (77.50%) | 77 (12.83%) | 58 (9.67%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Final 300k | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Final 300k | B | 204 | 146 (71.57%) | 0 (0.00%) | 58 (28.43%) | 0 (0.00%) | 0 (0.00%) |
| Seed 123 / Final 300k | C | 199 | 122 (61.31%) | 77 (38.69%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Validation best | overall | 600 | 496 (82.67%) | 80 (13.33%) | 0 (0.00%) | 24 (4.00%) | 0 (0.00%) |
| Seed 456 / Validation best | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Validation best | B | 204 | 180 (88.24%) | 0 (0.00%) | 0 (0.00%) | 24 (11.76%) | 0 (0.00%) |
| Seed 456 / Validation best | C | 199 | 119 (59.80%) | 80 (40.20%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Fixed 275k | overall | 600 | 513 (85.50%) | 87 (14.50%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Fixed 275k | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Fixed 275k | B | 204 | 204 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Fixed 275k | C | 199 | 112 (56.28%) | 87 (43.72%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Final 300k | overall | 600 | 512 (85.33%) | 88 (14.67%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Final 300k | A | 197 | 197 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Final 300k | B | 204 | 204 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Seed 456 / Final 300k | C | 199 | 111 (55.78%) | 88 (44.22%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

The paired outcome table compares the same mission between a checkpoint role and final 300k. It records all outcome transitions, including recovered deliveries and changes in failure type, without scoring the same mission as independent observations.

## Observed behavior in the development traces

These purposively selected traces are diagnostic examples. The counts below describe those traces, with no prevalence estimate for the complete confirmation set.

| Seed | Checkpoint | Outcome | Steps | Near-worker forward | Near-worker wait | Stationary suffix | Alternating-turn suffix |
|---|---|---|---|---|---|---|---|
| 60000 | 275000 | delivered | 66 | 0 | 0 | 1 | 1 |
| 60000 | 300000 | timeout | 500 | 0 | 0 | 438 | 438 |
| 60004 | 275000 | delivered | 78 | 0 | 0 | 1 | 1 |
| 60004 | 300000 | delivered | 99 | 0 | 0 | 0 | 0 |
| 60009 | 275000 | delivered | 67 | 0 | 0 | 1 | 1 |
| 60009 | 300000 | timeout | 500 | 2 | 0 | 433 | 433 |
| 60001 | 275000 | worker | 53 | 2 | 0 | 0 | 0 |
| 60001 | 300000 | worker | 53 | 2 | 0 | 0 | 0 |
| 60068 | 275000 | shelf | 30 | 0 | 0 | 1 | 0 |
| 60068 | 300000 | delivered | 111 | 0 | 0 | 0 | 0 |
| 60088 | 275000 | timeout | 500 | 0 | 0 | 479 | 479 |
| 60088 | 300000 | shelf | 68 | 0 | 0 | 0 | 0 |

Near-worker means center separation of at most 1 simulator unit at action start. A stationary suffix counts trailing actions that did not move the forklift center. The alternating-turn suffix counts trailing alternating Left/Right actions.

- **Continued forward motion and no timely wait.** Frozen seed 60001 chose Forward toward the worker and kept doing so before impact. The earlier paired rule-based replay on the same seed paused while the worker moved away and eventually delivered. The frozen replay shows omitted waiting before the collision. It does not show that the DQN waited too late, or that inserting one particular wait would suffice.
- **Oscillation.** Frozen seed 60088 alternated left and right near the shelf and reached the 500-step time limit. This is distinct from a stationary WAIT action. The action sequence and state are in the original transition CSV.
- **Shelf contact and timeouts.** Frozen seed 60068 ended in shelf contact. In the separate 300k checkpoint replays, development seeds 60000 and 60009 changed from delivery to timeout. Episode outcome logs alone cannot identify the maneuver that caused a shelf contact or a timeout.

A learned worker-timing weakness, small action-value margins, or shifts in the states visited by later checkpoints are possible explanations for some trajectories. The logs do not establish a causal mechanism or population frequency.

[Archived confirmation episodes](../scientific_confirmation_71000/episode_results.csv) · [Archived trajectories](../deep_rl_analysis_seed42/trajectory_transitions.csv) · [Matched outcome data](paired_outcome_transitions.csv)

## Paired changes from 275k to final 300k

- Seed 42 lost 279 of its 499 former deliveries: 198 became timeouts, 72 shelf collisions and 9 worker collisions. Ten previous shelf failures became deliveries. In C, all 114 former deliveries were lost: 105 became timeouts and 9 worker collisions.
- Seed 123 lost 48 prior deliveries to shelves, recovered 5 shelf failures and turned 9 worker collisions into deliveries. The net result was 34 fewer deliveries overall despite 9 more in C.
- Seed 456 lost 12 prior deliveries to worker contact and recovered 11 former worker collisions. Its overall totals were nearly unchanged at 513 and 512 deliveries, while 23 individual C missions switched between delivery and worker collision. Its validation-best checkpoint at 250k had 24 wall collisions overall; fixed 275k and final 300k had none.

## Limits of the behavioral count

Seed 60001 ended in worker contact at both 275k and 300k. In each replay the final five actions were Forward. Two pre-action states were within 1 unit of the worker, and both selected Forward. Neither replay contained a WAIT. The archive does not support a count of cases that waited too late. In the timeout traces, the alternating stationary suffix lasted 479 steps for seed 60088 at 275k, 438 for seed 60000 at 300k, and 433 for seed 60009 at 300k.

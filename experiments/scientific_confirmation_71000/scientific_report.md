# Independent replay-buffer confirmation

600 identical missions, seeds 71000–71599. Scenario counts were A 197, B 204, C 199.
All checkpoints were declared using the original validation records before evaluating these missions.
Mean ± SD measures variation across the three training seeds. Paired percentile intervals resample missions within the stated scope. The across-seed average uses one paired draw per mission shared across all training-seed pairs, and conditions on the three observed seeds.

## Checkpoint and controller results

| Policy | Overall | A | B | C | Worker | Shelf | Wall | Timeout | Mean reward | Mean steps |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 21.83% | 52.67% | 25.50% | -40.87 | 278.43 |
| Rule-based | 58.00% | 100.00% | 0.00% | 75.88% | 8.00% | 34.00% | 0.00% | 0.00% | 58.00 | 92.32 |
| Official DQN | 83.17% | 100.00% | 92.16% | 57.29% | 14.17% | 2.17% | 0.00% | 0.50% | 96.65 | 69.93 |
| Validation-selected best / seed 42, 100k, 175k step | 74.67% | 100.00% | 68.63% | 55.78% | 14.67% | 9.17% | 0.00% | 1.50% | 84.09 | 76.18 |
| Validation-selected best / seed 42, 200k, 275k step | 83.17% | 100.00% | 92.16% | 57.29% | 14.17% | 2.17% | 0.00% | 0.50% | 96.65 | 69.93 |
| Validation-selected best / seed 123, 100k, 200k step | 65.50% | 100.00% | 35.78% | 61.81% | 12.67% | 21.83% | 0.00% | 0.00% | 69.67 | 65.55 |
| Validation-selected best / seed 123, 200k, 275k step | 83.17% | 100.00% | 92.65% | 56.78% | 14.33% | 2.50% | 0.00% | 0.00% | 96.45 | 69.55 |
| Validation-selected best / seed 456, 100k, 275k step | 76.83% | 100.00% | 83.33% | 47.24% | 17.50% | 5.67% | 0.00% | 0.00% | 86.87 | 71.56 |
| Validation-selected best / seed 456, 200k, 250k step | 82.67% | 100.00% | 88.24% | 59.80% | 13.33% | 0.00% | 4.00% | 0.00% | 95.66 | 69.88 |
| Fixed 275k / seed 42, 100k, 275k step | 71.33% | 100.00% | 52.94% | 61.81% | 12.67% | 16.00% | 0.00% | 0.00% | 78.56 | 61.24 |
| Fixed 275k / seed 42, 200k, 275k step | 83.17% | 100.00% | 92.16% | 57.29% | 14.17% | 2.17% | 0.00% | 0.50% | 96.65 | 69.93 |
| Fixed 275k / seed 123, 100k, 275k step | 50.00% | 100.00% | 0.00% | 51.76% | 16.00% | 34.00% | 0.00% | 0.00% | 46.37 | 49.64 |
| Fixed 275k / seed 123, 200k, 275k step | 83.17% | 100.00% | 92.65% | 56.78% | 14.33% | 2.50% | 0.00% | 0.00% | 96.45 | 69.55 |
| Fixed 275k / seed 456, 100k, 275k step | 76.83% | 100.00% | 83.33% | 47.24% | 17.50% | 5.67% | 0.00% | 0.00% | 86.87 | 71.56 |
| Fixed 275k / seed 456, 200k, 275k step | 85.50% | 100.00% | 100.00% | 56.28% | 14.50% | 0.00% | 0.00% | 0.00% | 100.01 | 68.25 |
| Final 300k / seed 42, 100k, 300k step | 51.00% | 100.00% | 0.00% | 54.77% | 3.83% | 45.17% | 0.00% | 0.00% | 47.71 | 53.05 |
| Final 300k / seed 42, 200k, 300k step | 38.33% | 68.02% | 47.06% | 0.00% | 15.67% | 13.00% | 0.00% | 33.00% | 40.68 | 223.36 |
| Final 300k / seed 123, 100k, 300k step | 49.83% | 100.00% | 0.00% | 51.26% | 16.17% | 34.00% | 0.00% | 0.00% | 46.13 | 47.30 |
| Final 300k / seed 123, 200k, 300k step | 77.50% | 100.00% | 71.57% | 61.31% | 12.83% | 9.67% | 0.00% | 0.00% | 87.90 | 65.96 |
| Final 300k / seed 456, 100k, 300k step | 77.33% | 100.00% | 87.75% | 44.22% | 17.83% | 4.17% | 0.00% | 0.67% | 87.88 | 73.38 |
| Final 300k / seed 456, 200k, 300k step | 85.33% | 100.00% | 100.00% | 55.78% | 14.67% | 0.00% | 0.00% | 0.00% | 99.74 | 69.82 |

## Buffer comparison

| Checkpoint role | Scope | 100k mean ± SD | 200k mean ± SD | Seed 42 Δ pp | Seed 123 Δ pp | Seed 456 Δ pp | Mean Δ pp [95% mission CI] |
|---|---|---|---|---|---|---|---|
| Validation-selected best | overall | 72.33% ± 6.02 | 83.00% ± 0.29 | +8.50 | +17.67 | +5.83 | +10.67 [+8.78, +12.56] |
| Validation-selected best | A | 100.00% ± 0.00 | 100.00% ± 0.00 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] |
| Validation-selected best | B | 62.58% ± 24.34 | 91.01% ± 2.42 | +23.53 | +56.86 | +4.90 | +28.43 [+24.34, +32.52] |
| Validation-selected best | C | 54.94% ± 7.32 | 57.96% ± 1.62 | +1.51 | -5.03 | +12.56 | +3.02 [+0.67, +5.36] |
| Fixed 275k | overall | 66.06% ± 14.17 | 83.94% ± 1.35 | +11.83 | +33.17 | +8.67 | +17.89 [+15.50, +20.33] |
| Fixed 275k | A | 100.00% ± 0.00 | 100.00% ± 0.00 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] |
| Fixed 275k | B | 45.42% ± 42.17 | 94.93% ± 4.39 | +39.22 | +92.65 | +16.67 | +49.51 [+45.75, +53.27] |
| Fixed 275k | C | 53.60% ± 7.46 | 56.78% ± 0.50 | -4.52 | +5.03 | +9.05 | +3.18 [+0.17, +6.03] |
| Final 300k | overall | 59.39% ± 15.55 | 67.06% ± 25.18 | -12.67 | +27.67 | +8.00 | +7.67 [+4.72, +10.67] |
| Final 300k | A | 100.00% ± 0.00 | 89.34% ± 18.46 | -31.98 | +0.00 | +0.00 | -10.66 [-12.86, -8.46] |
| Final 300k | B | 29.25% ± 50.66 | 72.88% ± 26.49 | +47.06 | +71.57 | +12.25 | +43.63 [+39.38, +47.88] |
| Final 300k | C | 50.08% ± 5.37 | 39.03% ± 33.91 | -54.77 | +10.05 | +11.56 | -11.06 [-15.41, -6.87] |

## Official DQN paired comparisons

| Comparison | Scope | Delivery difference pp [95% mission CI] |
|---|---|---|
| official minus random | overall | +83.17 [+80.17, +86.17] |
| official minus rule_based | overall | +25.17 [+19.67, +30.67] |
| official minus random | A | +100.00 [+100.00, +100.00] |
| official minus rule_based | A | +0.00 [+0.00, +0.00] |
| official minus random | B | +92.16 [+88.24, +95.59] |
| official minus rule_based | B | +92.16 [+88.24, +95.59] |
| official minus random | C | +57.29 [+50.25, +64.32] |
| official minus rule_based | C | -18.59 [-29.65, -7.54] |

## Verification and limitations

17 unique policy evaluations and 10,200 episode records. Evaluation wall time was 535.23 seconds.
Checkpoints and the official model were preserved. The reward-shaped 250k and worker-relative 300k checkpoints are a separate development record.
There are three paired training seeds. The mission bootstrap does not measure uncertainty for unseen training seeds. Checkpoint roles overlap when the original validation-selected best was 275k. The comparison concerns the original simulator and this mission distribution.

See the CSVs for per-scenario terminal outcomes, original returns, episode lengths, seed-level differences, and paired intervals.

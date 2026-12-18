# Scenario C experiments | Consolidated development comparison

Every treatment used seed 42, 300k environment steps, a 200k replay buffer, the original DQN learning settings, and the same matched uniform original control. Dynamics and action space were held fixed. The unmodified reward was used for all evaluation. The features and exposure trials also retained the original training reward. The feature and shaping trials retained the original uniform training distribution. Development evaluation used 600 shared seeds 60000–60599 at each of 12 checkpoints. Comparisons here use development data only.

| Experiment | Window | Overall | A | B | C | C worker | C timeout | C paired delta pp [95% mission CI] |
|---|---|---|---|---|---|---|---|---|
| Worker-relative features | 12-checkpoint mean | 36.22% → 47.72% | 60.41% → 86.07% | 17.07% → 26.18% | 31.40% → 30.76% | 40.98% → 49.23% | 19.63% → 13.36% | -0.64 [-4.25, +3.05] |
| Worker-relative features | 275k | 82.33% → 70.17% | 100.00% → 100.00% | 91.22% → 80.00% | 54.64% → 28.87% | 45.36% → 51.55% | 0.00% → 0.00% | -25.77 [-36.08, -15.46] |
| Worker-relative features | 300k | 35.33% → 84.17% | 61.69% → 100.00% | 42.93% → 100.00% | 0.00% → 51.03% | 50.52% → 48.97% | 49.48% → 0.00% | +51.03 [+43.81, +58.25] |
| Increased C exposure | 12-checkpoint mean | 36.22% → 29.35% | 60.41% → 54.68% | 17.07% → 2.03% | 31.40% → 31.96% | 40.98% → 32.43% | 19.63% → 28.57% | +0.56 [-1.50, +2.49] |
| Increased C exposure | 275k | 82.33% → 39.33% | 100.00% → 82.59% | 91.22% → 0.00% | 54.64% → 36.08% | 45.36% → 15.98% | 0.00% → 0.00% | -18.56 [-25.26, -11.34] |
| Increased C exposure | 300k | 35.33% → 45.17% | 61.69% → 57.71% | 42.93% → 24.39% | 0.00% → 54.12% | 50.52% → 21.13% | 49.48% → 0.00% | +54.12 [+46.91, +61.34] |
| Approach-risk shaping | 12-checkpoint mean | 36.22% → 51.31% | 60.41% → 85.20% | 17.07% → 21.02% | 31.40% → 48.20% | 40.98% → 35.78% | 19.63% → 15.42% | +16.80 [+11.94, +21.61] |
| Approach-risk shaping | 275k | 82.33% → 62.67% | 100.00% → 100.00% | 91.22% → 31.22% | 54.64% → 57.22% | 45.36% → 42.78% | 0.00% → 0.00% | +2.58 [-6.19, +11.34] |
| Approach-risk shaping | 300k | 35.33% → 24.17% | 61.69% → 52.74% | 42.93% → 0.00% | 0.00% → 20.10% | 50.52% → 44.33% | 49.48% → 35.57% | +20.10 [+14.43, +25.77] |

## Worker-relative features

Disentangle worker approach geometry. Add four normalized forklift-frame worker offset and velocity features. Observations increase from 16 to 20. Uses a more explicit representation of the same worker quantities. Late overall gains do not establish persistent worker-crossing gains.

## Increased C exposure

Give replay more worker-crossing experience. Sample A/B/C once per episode at 25%/25%/50% during training. Increased C exposure as intended. Lower worker contacts coexisted with more C timeouts on average and severe B regression.

## Approach-risk shaping

Give earlier training feedback near a predicted worker approach. Training-only r + 0.99 Phi(next) - Phi(current), Phi = -0.10 clip((1.15 - d)/0.60,0,1). d is distance to the reflected 0.5 s worker sweep. True terminal successor potential is zero. The actual final potential is retained at bootstrapped truncation. Improved mean delivery across the curve, with weaker late results and a B shelf-collision regression at matched 275k.

The official model remains the original seed-42 275k DQN. The shaped 250k candidate reached 86.17% overall and 57.22% in C on these development missions. Its later regression and single training seed limit the evidence for replacing the official model. The 20-feature 300k candidate is preserved as a separate experimental artifact.

The confidence intervals resample development missions conditional on one training seed. No comparison in this report pools or treats development and confirmation percentages as interchangeable.

## Implementation detail and selection rationale

- **Worker-relative features:** Let h be forklift heading. Project relative world coordinates onto forward (cos h, sin h) and lateral (-sin h, cos h), divide the two position projections by the warehouse diagonal, and apply the same projections to the already normalized velocities. Append the four values clipped to [-1, 1]. Final overall success rose from 35.33% to 84.17%, but the control's final C result had already fallen to zero. C success across the curve did not improve and C worker collisions increased from 40.98% to 49.23%. Keep the 300k checkpoint as a separate candidate.
- **Increased C exposure:** Measured C share was 50.22% of episode starts, 49.91% of transitions and 50.94% of cumulative minibatch rows. At 275k, C worker collisions fell but the treatment recorded 93 C shelf collisions versus zero in the control, and B fell from 91.22% to 0%. Retain the original model.
- **Approach-risk shaping:** Its curve-average C gain was the largest of the three. At matched 275k, the C interval crossed zero, and B fell from 91.22% to 31.22%. The shaped peak at 250k was followed by 24.17% overall at 300k. Preserve the 250k checkpoint as an experimental candidate and keep the official model.

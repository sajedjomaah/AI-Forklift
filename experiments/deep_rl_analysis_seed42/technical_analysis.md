# What the warehouse DQN learned

## Scope and evidence

The official DQN is the original 16-feature, 200k replay-buffer seed-42 275k checkpoint. Six missions were chosen from the saved development results on seeds 60000–60599 to cover successful A, B, and C deliveries, a worker collision, a shelf collision and a timeout. The selection is illustrative. No independent confirmation or published final missions were replayed. The comparison against the 300k checkpoint uses those same development seeds. All 12 replays match the archived outcomes, lengths, collision types, and original rewards.

## From observation to action

The 16 inputs describe normalized position, sine and cosine of heading, normalized target distance, sine and cosine of relative target bearing, four normalized distances to shelves or walls, normalized worker offsets and velocity, and carrying. The 128×128 ReLU network outputs one scalar Q-value for each action. Greedy inference chooses the largest online-network output. These values are estimates in discounted reward units. An observation/action association alone does not establish which input the network relied on. The 16 input and successor values, physical positions, headings, immediate reward, and outcome are recorded in [the transition CSV](trajectory_transitions.csv).

| Seed | Step | Context | Forward | Left | Right | Wait | Reverse | Greedy | Immediate reward |
|---|---|---|---|---|---|---|---|---|---|
| 60000 | 1 | Initial action | 31.178 | 30.236 | 30.242 | 30.785 | 30.538 | Forward | 0.040 |
| 60000 | 66 | Final transition | 41.744 | 42.951 | 40.909 | 41.891 | 41.906 | Turn left | 99.990 |
| 60004 | 1 | Initial action | 25.194 | 25.007 | 26.108 | 25.591 | 25.860 | Turn right | -0.010 |
| 60004 | 78 | Final transition | 41.474 | 42.686 | 40.569 | 41.614 | 41.644 | Turn left | 99.990 |
| 60009 | 1 | Initial action | 30.958 | 29.783 | 29.982 | 30.568 | 30.307 | Forward | 0.040 |
| 60009 | 55 | Crosses worker patrol line | 34.024 | 32.464 | 33.424 | 33.242 | 32.718 | Forward | 0.031 |
| 60009 | 67 | Final transition | 42.969 | 43.500 | 41.582 | 42.743 | 42.511 | Turn left | 99.990 |
| 60001 | 1 | Initial action | 30.359 | 29.405 | 29.402 | 29.991 | 29.749 | Forward | 0.040 |
| 60001 | 50 | Three actions before worker contact | 30.701 | 29.590 | 29.756 | 30.009 | 29.514 | Forward | 0.037 |
| 60001 | 52 | One action before worker contact | 32.003 | 30.756 | 31.145 | 31.279 | 30.784 | Forward | 0.036 |
| 60001 | 53 | Final transition | 32.690 | 31.363 | 31.878 | 31.948 | 31.451 | Forward | -50.010 |
| 60068 | 1 | Initial action | 24.921 | 24.754 | 25.844 | 25.300 | 25.571 | Turn right | -0.010 |
| 60068 | 30 | Final transition | 15.809 | 15.015 | 14.750 | 15.289 | 15.120 | Forward | -50.010 |
| 60088 | 1 | Initial action | 24.773 | 24.556 | 25.621 | 25.089 | 25.374 | Turn right | -0.010 |
| 60088 | 500 | Final transition | 12.427 | 12.501 | 12.460 | 12.429 | 12.269 | Turn left | -10.010 |

In A the model begins by moving forward. In B the initial heading is north and the model turns right before its successful approach on seed 60004. In C seed 60009 the forklift crossed the patrol line from just south of y=6.4 while the worker was 1.96 units away. Forward scored 34.024. In C seed 60001, worker clearance fell from 1.316 at step 50 to 0.617 on the action that collided. Forward remained highest, rising from 30.701 to 32.690. This is an observed action-ranking failure in that state, rather than evidence that Forward was always unsafe. Seed 60088 alternated right and left turns at the same position near the shelf in the final ten steps.

## Discounted return and one-step TD diagnostics

The realized return for the recorded suffix is G_t = r_t + 0.99 G_(t+1), with zero beyond the last recorded reward. The online Q is the model's estimate for the chosen action. The one-step target is y = r + 0.99 m max_a Q_target(s_next,a), with target-network maximization as implemented by this SB3 DQN. The signed TD error is y minus online Q. SB3 trains with Smooth L1 loss over replay minibatches. These diagnostic TD errors use frozen networks and selected greedy transitions. They are not historical training errors.

The bootstrap mask m is zero at true collision or delivery and one at a time-limit truncation, consistent with the saved replay settings. Timeout uses the actual final observation before reset. The recorded truncated suffix G stops at the timeout; it is shorter than the bootstrap objective. A delivery terminal's target is 99.99 on the three selected delivery steps. A collision terminal's target is −50.01. At the selected truncation it is approximately −10.01 + 0.99 × 12.523 = 2.388. At worker impact, online Q of 32.690 implies a diagnostic error of −82.700. At the final A delivery step the error is positive (+57.039), showing why the selected errors cannot establish a general upward estimation bias. A small one-step error can also coexist with a large gap to actual return, as on the nonterminal lead-up to the worker collision.

| Seed | Step | Q chosen | Realized G | Reward | Max target Q next | Mask | Target y | TD error y−Q |
|---|---|---|---|---|---|---|---|---|
| 60000 | 1 | 31.178 | 71.929 | 0.040 | 31.485 | 1 | 31.210 | 0.031 |
| 60000 | 66 | 42.951 | 99.990 | 99.990 | 42.479 | 0 | 99.990 | 57.039 |
| 60004 | 1 | 26.108 | 64.904 | -0.010 | 26.522 | 1 | 26.247 | 0.139 |
| 60004 | 78 | 42.686 | 99.990 | 99.990 | 42.149 | 0 | 99.990 | 57.304 |
| 60009 | 1 | 30.958 | 71.251 | 0.040 | 31.296 | 1 | 31.023 | 0.065 |
| 60009 | 55 | 34.024 | 88.954 | 0.031 | 34.632 | 1 | 34.317 | 0.293 |
| 60009 | 67 | 43.500 | 99.990 | 99.990 | 43.786 | 0 | 99.990 | 56.490 |
| 60001 | 1 | 30.359 | -10.139 | 0.040 | 30.696 | 1 | 30.429 | 0.070 |
| 60001 | 50 | 30.701 | -48.416 | 0.037 | 31.282 | 1 | 31.006 | 0.305 |
| 60001 | 52 | 32.003 | -49.474 | 0.036 | 32.632 | 1 | 32.342 | 0.339 |
| 60001 | 53 | 32.690 | -50.010 | -50.010 | 32.814 | 0 | -50.010 | -82.700 |
| 60068 | 1 | 25.844 | -19.350 | -0.010 | 26.332 | 1 | 26.058 | 0.215 |
| 60068 | 30 | 15.809 | -50.010 | -50.010 | 15.754 | 0 | -50.010 | -65.819 |
| 60088 | 1 | 25.621 | 17.221 | -0.010 | 26.089 | 1 | 25.819 | 0.198 |
| 60088 | 500 | 12.501 | -10.010 | -10.010 | 12.523 | 1 | 2.388 | -10.113 |

## Training behavior and late degradation

| Training seed | Replay | 275k validation success | 300k validation success | 275k training mean reward | 300k training mean reward |
|---|---|---|---|---|---|
| 42 | 100k | 73.33% | 44.44% | 50.581 | 40.695 |
| 42 | 200k | 82.22% | 37.78% | 72.947 | 85.784 |
| 123 | 100k | 46.67% | 44.44% | 26.315 | 22.147 |
| 123 | 200k | 77.78% | 73.33% | 73.055 | 82.544 |
| 456 | 100k | 75.56% | 74.44% | 71.706 | 87.383 |
| 456 | 200k | 84.44% | 81.11% | 78.964 | 90.328 |

The original training rewards are interval means over completed exploratory episodes. Validation is greedy on 90 fixed missions. For seed 42 / 200k, training mean reward increased from 72.947 to 85.784 while validation delivery fell from 82.22% to 37.78%. Original validation A/B/C went from 100.00% / 91.18% / 53.57% to 71.43% / 41.18% / 0.00%. Mean evaluation length rose from 67.99 to 208.09 steps. The archived development evaluation also dropped from 82.33% to 35.33%, including 54.64% to 0.00% in C. Seeds 123 and 456 with 200k replay had smaller drops in the original validation. The six original logs do not contain optimization loss. The separately prepared seed-42 200k reproduction matched all 12 original online and target policy payloads byte-for-byte and logged training Smooth L1 loss. Its interval mean was 0.8684 at 275k and 0.8765 at 300k, while the final minibatch losses were 0.0423 and 0.0374. Neither series tracks policy quality alone.

### Matched action preferences

The networks at 250k, 275k and 300k are evaluated on the same fixed 275k observations. These are preference comparisons. A changed action would change later states, so these rows cannot stand in for a counterfactual rollout. We also replayed 300k independently on the same seeds. The A success at seed 60000 and C success at seed 60009 became timeouts, B seed 60004 remained a delivery, and the shelf failure on seed 60068 became a delivery.

| Seed | Frozen states | Different action at 300k | First disagreement | 275k → 300k action |
|---|---|---|---|---|
| 60000 | 66 | 4 | 25 | Turn left → Forward |
| 60004 | 78 | 5 | 14 | Turn right → Forward |
| 60009 | 67 | 3 | 42 | Forward → Turn left |
| 60001 | 53 | 1 | 43 | Forward → Turn left |
| 60068 | 30 | 2 | 15 | Forward → Turn right |
| 60088 | 500 | 130 | 15 | Forward → Turn right |

On C seed 60009 at step 42 the 275k network slightly preferred Forward (25.497 versus Left 25.465). The 300k network preferred Left on the identical observation (32.917 versus Forward 32.877). On A seed 60000 at step 25 the 275k network chose Left by only 0.004 Q units over Forward. At 300k Forward led by 0.013. These small rank changes are concrete evidence of policy change, and the rollouts show different outcomes. They do not isolate the cause of the regression.

## Exploration, replay, and target synchronization

Epsilon follows max(0.05, 1 − 0.95t/90,000), with t in training environment steps. The first 5,000 interactions use uniformly random warm-up actions. After warm-up the agent uses epsilon-greedy sampling, reaching 0.05 at 90k and staying there through 300k. Every four environment steps after warm-up trigger one gradient step with a 64-transition minibatch. This yields 5,000 updates by 25k, 67,500 by 275k and 73,750 by 300k. The target network is copied every 1,000 environment steps, plus its initial initialization. The 100k and 200k replay buffers fill at 100k and 200k respectively and then overwrite the oldest entries. The paired buffers had matching saved policy payloads and completed-episode records through 100k for all three seeds. Later eviction changes which transitions are available, but the historical logs do not record the sampled minibatches that would be needed to attribute the late degradation. Both the 275k and 300k validation checkpoints used greedy actions, and training epsilon was 0.05 at both.

## Original reward decomposition

The step cost is −0.01. Progress is 0.25 times the signed reduction in distance to the target from before the action, except on collision, when progress is zero. The terminal terms are +100 for delivery, −50 for collision and −10 for timeout. Pickup contributes +20.

| Seed | Outcome | Steps | Step cost | Progress | Pickup | Delivery | Collision | Timeout | Sum | Discounted G |
|---|---|---|---|---|---|---|---|---|---|---|
| 60000 | A delivery | 66 | -0.660 | 2.595 | 20.000 | 100.000 | 0.000 | 0.000 | 121.935 | 71.929 |
| 60004 | B delivery | 78 | -0.780 | 2.400 | 20.000 | 100.000 | 0.000 | 0.000 | 121.620 | 64.904 |
| 60009 | C delivery | 67 | -0.670 | 2.658 | 20.000 | 100.000 | 0.000 | 0.000 | 121.988 | 71.251 |
| 60001 | C worker collision | 53 | -0.530 | 2.110 | 20.000 | 0.000 | -50.000 | 0.000 | -28.420 | -10.139 |
| 60068 | B shelf collision | 30 | -0.300 | 0.598 | 20.000 | 0.000 | -50.000 | 0.000 | -29.702 | -19.350 |
| 60088 | B timeout | 500 | -5.000 | 0.597 | 20.000 | 0.000 | 0.000 | -10.000 | 5.597 | 17.221 |

Discounting weights rewards by when they arrive. For seed 60000 the delivery bonus contributes 100 to the undiscounted sum and 100 × 0.99^65 to the starting discounted return. In seed 60088 the early pickup still receives substantial discounted weight while the timeout penalty arrives at step 500. The per-component discounted totals are in the CSV and plotted in Figure 6.

### Separate reward-shaping result

The approved potential-based experiment changed only training reward. It used a reflected half-second worker forecast and a bounded potential difference, with true terminal and timeout handling matched to the bootstrap semantics. Evaluation still used the original reward. On the previous 600-mission development set, mean C success across checkpoints was 48.20% versus 31.40% for the uniform control. The shaped 250k candidate scored 86.17% overall, but the shaped 300k checkpoint fell to 24.17%. These results belong to a different training configuration. The official checkpoint and all calculations above use the original reward.

## Limits and implications

The model learned effective action rankings for representative successful missions in all three scenarios. Its strengths and failure modes vary with worker phase and positioning near obstacles. The six cases are purposive and do not estimate population error or establish feature attribution. A deterministic replay gives one realized trajectory from one initial condition, while the network estimates discounted value and the bootstrapped target uses the target network's estimates. Selected Q versus realized-return gaps are not a bias estimate. Historical records cannot establish overfitting, catastrophic forgetting, overestimation, or replay contents as the cause of the 275k–300k change. Shared-network approximation with changing data and targets provides plausible mechanisms, but causal tests were outside this read-only analysis.

## Artifacts and reference

[Figures](drl_figures.pdf) · [Selected Q-values](q_value_decisions.csv) · [Full transitions](trajectory_transitions.csv) · [Same-state comparisons](matched_checkpoint_preferences.csv) · [Reward components](episode_reward_decomposition.csv) · [Loss provenance](recorded_control16_loss.csv) · [Schedule](epsilon_replay_schedule.csv) · [Presentation notes](presentation_notes.md)

The original DQN paper describes the use of experience replay and separate target estimates. Project calculations follow the installed SB3 2.9.2 DQN and replay-buffer implementation. [Mnih et al., 2015](https://www.nature.com/articles/nature14236)

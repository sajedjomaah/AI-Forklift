# University presentation | DQN decisions and stability

1. The network gives five scores from one 16-value observation. The forklift chooses the highest one. On one successful Scenario C crossing, Forward scored 34.02 while the worker was 1.96 units away.
2. The same network can rank an unsafe action first. In a worker-collision replay, Forward scored 32.69 immediately before the simulator returned −50.01. That shows a concrete failure of the action ranking in that state.
3. Predicted Q, eventual reward and the training target answer different questions. The real reward comes from the simulator, the discounted return adds later rewards with smaller weight, and the one-step target uses a second network to estimate what follows.
4. Training reward increased late in seed 42, but greedy validation delivery fell from 82.22% to 37.78%. A low loss on sampled training transitions does not guarantee robust performance on a complete navigation mission.
5. The 200k buffer improved independent fixed-275k results across all three seeds. That checkpoint result and the late policy degradation explain why we preserved the validation-selected official model.

Use Figures 1, 3 and 5 for the talk. Keep the TD-error equations for questions.

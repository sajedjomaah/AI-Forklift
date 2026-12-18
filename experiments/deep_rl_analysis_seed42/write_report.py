"""Write the report from the audited diagnostic CSVs."""
import csv,json
from pathlib import Path

root=Path(__file__).parent
def read(name):
    with (root/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])
def f(x):
    return f"{float(x):.3f}"
dec=read("q_value_decisions.csv")
episodes=read("episode_reward_decomposition.csv")
training=read("training_performance_aligned.csv")
comparisons=read("matched_preferences_summary.csv")
selected=[r for r in dec if r["step"]=="1" or r["outcome"]!="running" or
          "patrol line" in r["landmark"] or "before worker" in r["landmark"]]
qa=table(["Seed","Step","Context","Forward","Left","Right","Wait","Reverse","Greedy","Immediate reward"],
         [[r["seed"],r["step"],r["landmark"].replace("; "," / "),*[f(r[f"Q_{j}"]) for j in range(5)],
           r["action"],f(r["reward"])] for r in selected])
td=table(["Seed","Step","Q chosen","Realized G","Reward","Max target Q next","Mask","Target y","TD error y−Q"],
         [[r["seed"],r["step"],*[f(r[k]) for k in ("q_selected","realized_return","reward","max_target_q_next")],
           r["bootstrap_mask"],f(r["bellman_target"]),f(r["td_error"])] for r in selected])
reward_keys=("step_cost","progress","pickup_bonus","delivery_bonus","collision_penalty","timeout_penalty")
decomp=table(["Seed","Outcome","Steps","Step cost","Progress","Pickup","Delivery","Collision","Timeout","Sum","Discounted G"],
              [[r["seed"],r["case"],r["steps"],*[f(r[k]) for k in reward_keys],
                f(r["original_return"]),f(r["discounted_return"])] for r in episodes if r["checkpoint"]=="275000"])
val=[]
for seed in (42,123,456):
    for size in (100,200):
        a,b=[next(r for r in training if r["seed"]==str(seed) and r["buffer"]==str(size) and
                 r["timesteps"]==str(t)) for t in (275000,300000)]
        val.append([seed,f"{size}k",f'{100*float(a["validation_success"]):.2f}%',
                   f'{100*float(b["validation_success"]):.2f}%',f(a["training_reward"]),f(b["training_reward"])])
matched=table(["Seed","Frozen states","Different action at 300k","First disagreement","275k → 300k action"],
              [[r["seed"],r["states"],r["disagreements"],r["first_step"],
                r["frozen_action"]+" → "+r["other_action"]]
               for r in comparisons if r["against_checkpoint"]=="300000"])
report=f"""# What the warehouse DQN learned

## Scope and evidence

The official DQN is the original 16-feature, 200k replay-buffer seed-42 275k checkpoint. Six missions were chosen from the saved development results on seeds 60000–60599 to cover successful A, B, and C deliveries, a worker collision, a shelf collision and a timeout. The selection is illustrative. No independent confirmation or published final missions were replayed. The comparison against the 300k checkpoint uses those same development seeds. All 12 replays match the archived outcomes, lengths, collision types, and original rewards.

## From observation to action

The 16 inputs describe normalized position, sine and cosine of heading, normalized target distance, sine and cosine of relative target bearing, four normalized distances to shelves or walls, normalized worker offsets and velocity, and carrying. The 128×128 ReLU network outputs one scalar Q-value for each action. Greedy inference chooses the largest online-network output. These values are estimates in discounted reward units. An observation/action association alone does not establish which input the network relied on. The 16 input and successor values, physical positions, headings, immediate reward, and outcome are recorded in [the transition CSV](trajectory_transitions.csv).

{qa}

In A the model begins by moving forward. In B the initial heading is north and the model turns right before its successful approach on seed 60004. In C seed 60009 the forklift crossed the patrol line from just south of y=6.4 while the worker was 1.96 units away. Forward scored 34.024. In C seed 60001, worker clearance fell from 1.316 at step 50 to 0.617 on the action that collided. Forward remained highest, rising from 30.701 to 32.690. This is an observed action-ranking failure in that state, rather than evidence that Forward was always unsafe. Seed 60088 alternated right and left turns at the same position near the shelf in the final ten steps.

## Discounted return and one-step TD diagnostics

The realized return for the recorded suffix is G_t = r_t + 0.99 G_(t+1), with zero beyond the last recorded reward. The online Q is the model's estimate for the chosen action. The one-step target is y = r + 0.99 m max_a Q_target(s_next,a), with target-network maximization as implemented by this SB3 DQN. The signed TD error is y minus online Q. SB3 trains with Smooth L1 loss over replay minibatches. These diagnostic TD errors use frozen networks and selected greedy transitions. They are not historical training errors.

The bootstrap mask m is zero at true collision or delivery and one at a time-limit truncation, consistent with the saved replay settings. Timeout uses the actual final observation before reset. The recorded truncated suffix G stops at the timeout; it is shorter than the bootstrap objective. A delivery terminal's target is 99.99 on the three selected delivery steps. A collision terminal's target is −50.01. At the selected truncation it is approximately −10.01 + 0.99 × 12.523 = 2.388. At worker impact, online Q of 32.690 implies a diagnostic error of −82.700. At the final A delivery step the error is positive (+57.039), showing why the selected errors cannot establish a general upward estimation bias. A small one-step error can also coexist with a large gap to actual return, as on the nonterminal lead-up to the worker collision.

{td}

## Training behavior and late degradation

{table(["Training seed","Replay","275k validation success","300k validation success","275k training mean reward","300k training mean reward"],val)}

The original training rewards are interval means over completed exploratory episodes. Validation is greedy on 90 fixed missions. For seed 42 / 200k, training mean reward increased from 72.947 to 85.784 while validation delivery fell from 82.22% to 37.78%. Original validation A/B/C went from 100.00% / 91.18% / 53.57% to 71.43% / 41.18% / 0.00%. Mean evaluation length rose from 67.99 to 208.09 steps. The archived development evaluation also dropped from 82.33% to 35.33%, including 54.64% to 0.00% in C. Seeds 123 and 456 with 200k replay had smaller drops in the original validation. The six original logs do not contain optimization loss. The separately prepared seed-42 200k reproduction matched all 12 original online and target policy payloads byte-for-byte and logged training Smooth L1 loss. Its interval mean was 0.8684 at 275k and 0.8765 at 300k, while the final minibatch losses were 0.0423 and 0.0374. Neither series tracks policy quality alone.

### Matched action preferences

The networks at 250k, 275k and 300k are evaluated on the same fixed 275k observations. These are preference comparisons. A changed action would change later states, so these rows cannot stand in for a counterfactual rollout. We also replayed 300k independently on the same seeds. The A success at seed 60000 and C success at seed 60009 became timeouts, B seed 60004 remained a delivery, and the shelf failure on seed 60068 became a delivery.

{matched}

On C seed 60009 at step 42 the 275k network slightly preferred Forward (25.497 versus Left 25.465). The 300k network preferred Left on the identical observation (32.917 versus Forward 32.877). On A seed 60000 at step 25 the 275k network chose Left by only 0.004 Q units over Forward. At 300k Forward led by 0.013. These small rank changes are concrete evidence of policy change, and the rollouts show different outcomes. They do not isolate the cause of the regression.

## Exploration, replay, and target synchronization

Epsilon follows max(0.05, 1 − 0.95t/90,000), with t in training environment steps. The first 5,000 interactions use uniformly random warm-up actions. After warm-up the agent uses epsilon-greedy sampling, reaching 0.05 at 90k and staying there through 300k. Every four environment steps after warm-up trigger one gradient step with a 64-transition minibatch. This yields 5,000 updates by 25k, 67,500 by 275k and 73,750 by 300k. The target network is copied every 1,000 environment steps, plus its initial initialization. The 100k and 200k replay buffers fill at 100k and 200k respectively and then overwrite the oldest entries. The paired buffers had matching saved policy payloads and completed-episode records through 100k for all three seeds. Later eviction changes which transitions are available, but the historical logs do not record the sampled minibatches that would be needed to attribute the late degradation. Both the 275k and 300k validation checkpoints used greedy actions, and training epsilon was 0.05 at both.

## Original reward decomposition

The step cost is −0.01. Progress is 0.25 times the signed reduction in distance to the target from before the action, except on collision, when progress is zero. The terminal terms are +100 for delivery, −50 for collision and −10 for timeout. Pickup contributes +20.

{decomp}

Discounting weights rewards by when they arrive. For seed 60000 the delivery bonus contributes 100 to the undiscounted sum and 100 × 0.99^65 to the starting discounted return. In seed 60088 the early pickup still receives substantial discounted weight while the timeout penalty arrives at step 500. The per-component discounted totals are in the CSV and plotted in Figure 6.

### Separate reward-shaping result

The approved potential-based experiment changed only training reward. It used a reflected half-second worker forecast and a bounded potential difference, with true terminal and timeout handling matched to the bootstrap semantics. Evaluation still used the original reward. On the previous 600-mission development set, mean C success across checkpoints was 48.20% versus 31.40% for the uniform control. The shaped 250k candidate scored 86.17% overall, but the shaped 300k checkpoint fell to 24.17%. These results belong to a different training configuration. The official checkpoint and all calculations above use the original reward.

## Limits and implications

The model learned effective action rankings for representative successful missions in all three scenarios. Its strengths and failure modes vary with worker phase and positioning near obstacles. The six cases are purposive and do not estimate population error or establish feature attribution. A deterministic replay gives one realized trajectory from one initial condition, while the network estimates discounted value and the bootstrapped target uses the target network's estimates. Selected Q versus realized-return gaps are not a bias estimate. Historical records cannot establish overfitting, catastrophic forgetting, overestimation, or replay contents as the cause of the 275k–300k change. Shared-network approximation with changing data and targets provides plausible mechanisms, but causal tests were outside this read-only analysis.

## Artifacts and reference

[Figures](drl_figures.pdf) · [Selected Q-values](q_value_decisions.csv) · [Full transitions](trajectory_transitions.csv) · [Same-state comparisons](matched_checkpoint_preferences.csv) · [Reward components](episode_reward_decomposition.csv) · [Loss provenance](recorded_control16_loss.csv) · [Schedule](epsilon_replay_schedule.csv) · [Presentation notes](presentation_notes.md)

The original DQN paper describes the use of experience replay and separate target estimates. Project calculations follow the installed SB3 2.9.2 DQN and replay-buffer implementation. [Mnih et al., 2015](https://www.nature.com/articles/nature14236)
"""
(root/"technical_analysis.md").write_text(report,encoding="utf8")
notes="""# University presentation | DQN decisions and stability

1. The network gives five scores from one 16-value observation. The forklift chooses the highest one. On one successful Scenario C crossing, Forward scored 34.02 while the worker was 1.96 units away.
2. The same network can rank an unsafe action first. In a worker-collision replay, Forward scored 32.69 immediately before the simulator returned −50.01. That shows a concrete failure of the action ranking in that state.
3. Predicted Q, eventual reward and the training target answer different questions. The real reward comes from the simulator, the discounted return adds later rewards with smaller weight, and the one-step target uses a second network to estimate what follows.
4. Training reward increased late in seed 42, but greedy validation delivery fell from 82.22% to 37.78%. A low loss on sampled training transitions does not guarantee robust performance on a complete navigation mission.
5. The 200k buffer improved independent fixed-275k results across all three seeds. That checkpoint result and the late policy degradation explain why we preserved the validation-selected official model.

Use Figures 1, 3 and 5 for the talk. Keep the TD-error equations for questions.
"""
(root/"presentation_notes.md").write_text(notes,encoding="utf8")


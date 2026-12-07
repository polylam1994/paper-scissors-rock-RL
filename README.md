# Human vs PPO

A dependency-free, CPU-only rock-paper-scissors game. Open `index.html` in a modern browser or deploy the root of `main` through GitHub Pages.

## Play

Choose Rock, Paper or Scissors (keyboard 1/2/3). Each round the automated player samples its move before human input is enabled. Anyone can inspect the game source in index.html to verify the order of action selection and training. The arena reveals the human's move on the left and the agent's on the right, using inline SVG illustrations and winner highlighting. The last completed round's action distribution is hidden by default; click its disclosure panel to inspect it. Each selected PPO agent learns every 3 rounds by default. Set any integer from 1–512 in the PPO update interval field and click Apply. Changes during a partially filled rollout take effect at the next rollout boundary; the dashboard reports the active and queued interval and actual last training batch size. Refresh or reset to restore each PPO agent to its selected initialization. No player history is transmitted by the game.

## Participants and automated simulation

Both left and right selectors support all ten modes:

| Strategy | Behaviour |
|---|---|
| Human | Manual choice; two humans can play on the same device by taking turns entering hidden moves |
| PPO (Trained) | Independent online actor–critic policy, initialized from the pretrained checkpoint |
| PPO (Untrained) | Independent online actor–critic policy, initialized with fresh random weights and no pretraining |
| Random | Independent uniform choices |
| Rock-biased | Rock 70%, paper 15%, scissors 15% |
| Sequential | Rock → paper → scissors, repeating from rock |
| Win-stay | Repeat own last move after a win; otherwise uniform random |
| Lose-shift | After a loss, choose uniformly between the two other moves; otherwise repeat |
| Reactive | Counter the opponent's previous move |
| Random strategy-switching | Randomly choose a rule from rock-biased, sequential, win-stay, lose-shift, reactive and random for each 10-round block; consecutive blocks always use different rules |

History-dependent strategies use a uniform choice when no history exists. Random strategy-switching starts with a randomly selected rule, then independently selects uniformly from the other five rules every 10 rounds for each switching participant. Sequential phases use the global round index. Rule-based strategies do not update weights.

Any two non-human participants automatically run the selected number of rounds (default 100; range 1–100,000). Click Run simulation to repeat with new settings. Each new match starts with fresh history and the selected PPO initialization (pretrained checkpoint or newly randomized weights). Both moves are sampled using only past history before any rewards or model updates. Each PPO has its own model, optimizer, history (own reward and actions), and rollout. The dashboard reports total PPO updates and per-side rollout counts; with two PPO agents, 100 rounds at the default interval of 3 produce 33 updates per agent, 66 total, with one sample left per agent. Incomplete final batches are not trained. Intermediate DOM rendering and animations are skipped. The last round, aggregate rates, chart and hidden per-side action distributions are shown at completion. Local two-human mode hides the first selection in the interface but is not a secure protocol.

## PPO

24 input features, 24 tanh hidden units, three policy logits and one value output (700 parameters). Features encode past actions/outcomes, move frequencies and conditional transitions. Immediate reward +1/0/-1, gamma=0, PPO clipping 0.2, Adam learning rate 0.003, entropy coefficient 0.012, four online epochs, mini-batch 8. The configurable rollout (3 samples by default) is discarded after each update. A mini-batch is at most 8 samples; smaller and non-multiple-of-8 rollout sizes are supported. PPO (Trained) starts from weights pretrained for 42,240 simulated rounds using seeded opponents. PPO (Untrained) starts from randomly initialized weights with no prior training. Both use the same online PPO updates. If the simulation is shorter than the update interval, neither agent changes its weights. Run `node train.cjs` to reproduce the checkpoint (printed as JSON).

## Simulation results

30 sessions of 240 rounds per strategy, with online adaptation. Net reward = win fraction minus loss fraction.

| Opponent | First 120 net | Last 120 net |
|---|---:|---:|
| Uniform random | +1.0% | -0.9% |
| Biased | +84.5% | +87.2% |
| Sequential | +80.8% | +88.3% |
| Win-stay / lose-shift | +15.8% | +23.4% |
| Reactive | +47.7% | +63.8% |
| Switching | +78.2% | +87.4% |

These results refer to the pretrained agent, not the newly added untrained agent. These are original simulated opponents from the same strategy family used during pretraining, not human trials or a controlled comparison with a frozen policy. The switching results predate the current randomized 10-round switching mode. No guarantee of beating a human, especially one playing randomly.

## Deployment

In Settings > Pages, choose Deploy from a branch, select `main` and `/ (root)`, then Save. No build step, server or GPU needed.

# Human vs PPO

A dependency-free, CPU-only rock-paper-scissors game. Open `index.html` in a modern browser or deploy the root of `main` through GitHub Pages.

## Play

Choose Rock, Paper or Scissors (keyboard 1/2/3). Each round the agent samples its move before the human chooses; a SHA-256 commitment and reveal are available in the fairness panel. The arena reveals the human's move on the left and the agent's on the right, using inline SVG illustrations and winner highlighting. The last completed round's action distribution is hidden by default; click its disclosure panel to inspect it. The agent learns every 24 rounds by default. Set any integer from 1–512 in the PPO update interval field and click Apply. Changes during a partially filled rollout take effect at the next rollout boundary; the dashboard reports the active and queued interval and actual last training batch size. Refresh or reset to restore pretrained weights. No player history is transmitted by the game.

## PPO

24 input features, 24 tanh hidden units, three policy logits and one value output (700 parameters). Features encode past actions/outcomes, move frequencies and conditional transitions. Immediate reward +1/0/-1, gamma=0, PPO clipping 0.2, Adam learning rate 0.003, entropy coefficient 0.012, four online epochs, mini-batch 8. The configurable rollout (24 samples by default) is discarded after each update. A mini-batch is at most 8 samples; smaller and non-multiple-of-8 rollout sizes are supported. The initial weights were pretrained for 42,240 simulated rounds using seeded opponents. Run `node train.cjs` to reproduce the checkpoint (printed as JSON).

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

These are simulated opponents from the same strategy family used during pretraining, not human trials or a controlled comparison with a frozen policy. No guarantee of beating a human, especially one playing randomly.

## Deployment

In Settings > Pages, choose Deploy from a branch, select `main` and `/ (root)`, then Save. No build step, server or GPU needed.

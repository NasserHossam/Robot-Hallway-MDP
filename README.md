# Robot Hallway MDP

A Markov Decision Process for a robot navigating a 1D hallway to reach a charging station, solved with value iteration and visualized with matplotlib.

## The problem

- **States:** positions 0-3 in the hallway; position 3 is the charging station (terminal)
- **Actions:** LEFT / RIGHT
- **Dynamics:** a move succeeds with probability 0.8 and stays in place with probability 0.2
- **Rewards:** +10 for reaching the charging station, -1 per move
- **Discount factor:** 0.95

The optimal policy turns out to be "always move RIGHT"; the interesting part is watching value iteration converge to it.

## Files

- `mdp.py` - the `RobotMDP` class: transition model, rewards, value iteration, policy extraction, episode simulation. Running it solves the MDP, prints the optimal policy and Q-values, then starts an interactive simulation.
- `visualization.ipynb` - convergence plots, optimal-policy visualization, Q-value heatmap, reward-structure plot and animated episodes.

## Run

```bash
pip install numpy matplotlib seaborn pandas
python mdp.py
```

Then open `visualization.ipynb` for the plots and animations.

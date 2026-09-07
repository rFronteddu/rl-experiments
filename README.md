# RL Experiments

Learning RL fundamentals by implementing four algorithms from scratch:
value iteration (model-based), Monte Carlo control (model-free, full-episode
returns), SARSA (on-policy TD), and Q-learning (off-policy TD).

## Roadmap

1. **Custom GridWorld** (`envs/gridworld.py`) -- small grid, known dynamics
   - `value_iteration/gridworld.py`
   - `monte_carlo/gridworld.py`
   - `sarsa/gridworld.py`
   - `q/gridworld.py`
2. **FrozenLake** (Gymnasium) -- `sarsa/frozenlake.py`, `q/frozenlake.py`
3. **CliffWalking** (Gymnasium) -- `sarsa/cliffwalking.py`, `q/cliffwalking.py`
   (classic SARSA-vs-Q-learning safe/risky path comparison)

## Layout

    envs/               shared environments
    value_iteration/    model-based DP
    monte_carlo/        model-free, full-episode returns
    sarsa/              on-policy TD control
    q/                  off-policy TD control

## Setup

`numpy` + `matplotlib` are already installed system-wide -- Phase 1 needs nothing else.
Phase 2/3 need `gymnasium` (`pip install gymnasium`, once you have network access).

## Status

- [x] GridWorld environment
- [x] Value iteration
- [x] Monte Carlo
- [ ] SARSA
- [ ] Q-learning
- [ ] FrozenLake
- [ ] CliffWalking

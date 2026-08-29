# RL Experiments

Learning RL fundamentals by implementing three algorithms from scratch:
value iteration (model-based), SARSA (on-policy TD), and Q-learning (off-policy TD).

## Roadmap

1. **Custom GridWorld** (`envs/gridworld.py`) -- small grid, known dynamics
   - `value_iteration/gridworld.py`
   - `sarsa/gridworld.py`
   - `q/gridworld.py`
2. **FrozenLake** (Gymnasium) -- `sarsa/frozenlake.py`, `q/frozenlake.py`
3. **CliffWalking** (Gymnasium) -- `sarsa/cliffwalking.py`, `q/cliffwalking.py`
   (classic SARSA-vs-Q-learning safe/risky path comparison)

## Layout

    envs/               shared environments
    value_iteration/    model-based DP
    sarsa/              on-policy TD control
    q/                  off-policy TD control

## Setup

`numpy` + `matplotlib` are already installed system-wide -- Phase 1 needs nothing else.
Phase 2/3 need `gymnasium` (`pip install gymnasium`, once you have network access).

## Status

- [x] GridWorld environment
- [ ] Value iteration
- [ ] SARSA
- [ ] Q-learning
- [ ] FrozenLake
- [ ] CliffWalking

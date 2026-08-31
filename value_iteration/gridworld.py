"""
Value iteration on the custom GridWorld.
"""

from collections import defaultdict
import math

from envs.gridworld import GridWorld, ACTIONS

n_rows = 5
n_cols = 5
start = (0, 0)
goal = (4, 4)
pits = ((2, 2), (3, 1))
step_reward = -1
goal_reward = 10
pit_reward = -10

gw = GridWorld(n_rows=n_rows, n_cols=n_cols, start=start, goal=goal,
               pits=pits, step_reward=step_reward, goal_reward=goal_reward,
               pit_reward=pit_reward)


def compute_q(gw, state, action, v, gamma):
    next_state, reward, done = gw.transition(state, action)
    if done:
        return reward  # there is no next state to consider if we are done
    else:
        return reward + gamma * v[gw.state_to_index(next_state)]

def value_iteration(gw, gamma=0.9, min_delta=0.001):
  v = [0 for _ in range(n_rows * n_cols)]  # initialize V(s) = 0 for all states

  cur_delta = math.inf

  while cur_delta > min_delta:
    cur_delta = -math.inf

    for state in gw.states():
        # print(f"State: {state}, Value: {v[gw.state_to_index(state)]}")

        q_max = -math.inf
        for action in gw.actions():
            q = compute_q(gw, state, action, v, gamma)
            q_max = max(q_max, q)

        cur_delta = max(cur_delta, abs(v[gw.state_to_index(state)] - q_max))
        v[gw.state_to_index(state)] = q_max

  policy = defaultdict(dict)

  for state in gw.states():
    max_q = -math.inf

    for action in gw.actions():
      q = compute_q(gw, state, action, v, gamma)
      if q > max_q:
        max_q = q
        policy[state] = action

  return v, policy


v, policy = value_iteration(gw, gamma=0.9, min_delta=0.001)

ACTION_SYMBOLS = {0: '^', 1: 'v', 2: '<', 3: '>'}


def print_policy(gw, policy):
    for r in range(gw.n_rows):
        row = []
        for c in range(gw.n_cols):
            state = (r, c)
            if state == gw.goal:
                row.append('G')
            elif state in gw.pits:
                row.append('X')
            else:
                row.append(ACTION_SYMBOLS[policy[state]])
        print(' '.join(row))


def print_values(gw, v):
    for r in range(gw.n_rows):
        row = []
        for c in range(gw.n_cols):
            state = (r, c)
            row.append(f"{v[gw.state_to_index(state)]:6.2f}")
        print(' '.join(row))


print("Values:")
print_values(gw, v)
print()
print("Policy:")
print_policy(gw, policy)

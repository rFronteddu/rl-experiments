"""
Q-learning on the custom GridWorld (Phase 1).
"""
import math
import random
from collections import defaultdict

from envs.gridworld import GridWorld, print_policy


def get_best_action(gw: GridWorld, q, state):
  if state not in q:
    return random.choice(gw.actions())

  q_values = q[state]
  max_q = -math.inf
  max_actions = []

  for action in gw.actions():
      action_q = q_values.get(action, 0)
      if action_q == max_q:
        max_actions.append(action)
      elif action_q > max_q:
        max_actions = []
        max_actions.append(action)
        max_q = action_q

  return random.choice(max_actions)

def get_actiton_epsilon_greedy(gw: GridWorld, q, state, epsilon):
  if random.random() < epsilon:
    return random.choice(gw.actions())

  return get_best_action(gw, q, state)

def get_max_q(gw: GridWorld, q, state, done):
  if done or state not in q:
    return 0

  return q[state].get(get_best_action(gw, q, state), 0)


def q_l(gw: GridWorld, num_episodes: int=1000, max_steps=1000, eps_min=0.05, eps_start=0.95, alpha=0.1, gamma=0.95):
  q = defaultdict(dict)

  decay_rate = (eps_min/eps_start)**(1/num_episodes) # common way to tie decay_rate to hoo many episodes to reach the floor
  rewards = []
  for ep in range(num_episodes):
    state = gw.reset()
    total_r = 0

    epsilon = max(eps_min, eps_start * decay_rate**ep)

    for step in range (max_steps):
      # behavior policy
      action = get_actiton_epsilon_greedy(gw, q, state, epsilon)
      next_state, reward, done = gw.transition(state, action)

      max_q_next = get_max_q(gw, q, next_state, done)

      q[state][action] = q[state].get(action,0) + alpha * (reward + gamma * max_q_next - q[state].get(action,0))
      total_r += reward

      state = next_state

      if done:
        break

    rewards.append(total_r)
    print(f"Ep: {ep} Reward: {total_r}")

  # extract policy
  policy = {}
  for state in gw.states():
    action = get_best_action(gw, q, state)
    policy[state] = action
  return policy, rewards

if __name__ == "__main__":
  gw = GridWorld(
      n_rows=5, n_cols=5,
      start=(0, 0), goal=(4, 4),
      pits=((2, 2), (3, 1)),
      step_reward=-1, goal_reward=10, pit_reward=-10
  )

  policy, rewards = q_l(gw)
  print_policy(gw, policy)

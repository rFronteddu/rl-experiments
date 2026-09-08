"""
SARSA on the custom GridWorld.
"""

import math
import random
from collections import defaultdict

from envs.gridworld import GridWorld, print_policy


def get_epsilon_greedy(gw, q, curr_state, epsilon):
  if random.random() < epsilon:
    return random.choice(gw.actions())

  if curr_state not in q:
    return random.choice(gw.actions())

  actions = q[curr_state]

  max_actions = []
  max_q = -math.inf

  for action in gw.actions():
    v = actions.get(action, 0)
    if v == max_q:
      max_q = v
      max_actions.append(action)
    if v > max_q:
      max_actions = []
      max_q = v
      max_actions.append(action)

  return random.choice(max_actions)

def sarsa(gw: GridWorld, num_episodes, max_steps, alpha, gamma, ep_min=0.1, ep_start=0.20):
  q = defaultdict(dict)
  rewards = []

  for ep in range(num_episodes):
    # reset environment to starting state s
    curr_state = gw.reset()
    next_action = None

    epsilon = max(ep_min, ep_start - (ep_start-ep_min) * ep / num_episodes)
    episode_reward = 0

    for step in range(max_steps):
      # chose an action a from s using an epsilon-greedy policy over Q
      if(next_action is None):
        action = get_epsilon_greedy(gw, q, curr_state, epsilon)
      else:
        action = next_action

      next_state, reward, done = gw.transition(curr_state, action)
      episode_reward += reward
      if done:
        q[curr_state][action] = q[curr_state].get(action, 0) + alpha * (reward - q[curr_state].get(action, 0))
        break

      next_action = get_epsilon_greedy(gw, q, next_state, epsilon)

      # update q(s,a) <- q(s,a) + alpha + (r+gamma*q(s',a')-q(s,a))
      q[curr_state][action] = q[curr_state].get(action, 0) + alpha * (reward + gamma * q[next_state].get(next_action, 0) - q[curr_state].get(action, 0))
      # print(f"Episode {ep}, Step {step}, q: {q[curr_state][action]}")

      curr_state = next_state
    rewards.append(episode_reward)
    print(f"Episode {ep} reward: {episode_reward}")


  policy = defaultdict(dict)
  for state in gw.states():
    action = get_epsilon_greedy(gw, q, state, 0)
    policy[state] = action
  return policy, rewards

if __name__ == "__main__":
  gw = GridWorld(
      n_rows=5, n_cols=5,
      start=(0, 0), goal=(4, 4),
      pits=((2, 2), (3, 1)),
      step_reward=-1, goal_reward=10, pit_reward=-10
  )

  policy, rewards = sarsa(gw, num_episodes=1000, max_steps=1000, alpha=0.1, gamma=0.95, ep_min=0.1, ep_start=0.95)
  print_policy(gw, policy)

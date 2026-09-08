"""
Monte Carlo control on the custom GridWorld.

Unlike value iteration (needs the true model) and unlike SARSA/Q-learning (update after every single
step from a bootstrapped estimate), Monte Carlo control is model-free but waits until an entire episode
finishes, then updates using the ACTUAL total reward that followed -- no bootstrapping off of any
other estimate at all.

Algorithm can be summarized as:
- for many episodes:
  - curr_stet = start
  - until done:
    - with probability epsilon pick best known action, with prob 1-epsilon pick random action
    - cache state action and reward
  - Following steps in reverse, calculate G at each step as G = reward + gamma * G
  - Following steps, update Q using G thefirst stame (state, action) is met
"""

import math
import random
from collections import defaultdict

from envs.gridworld import GridWorld, print_policy


def get_best_action(gw, q, state):
  max_q = -math.inf
  max_actions = []
  for curr_action in gw.actions():
    if q[state].get(curr_action, 0) == max_q:
      # fairer get next action for ties is to use random choice later
      max_actions.append(curr_action)
    if q[state].get(curr_action, 0) > max_q:
      # if I haven't tried an action, it will have 0 as q, so betteer than a previous bad action
      max_actions = []
      max_actions.append(curr_action)
      max_q = q[state].get(curr_action, 0)
  return random.choice(max_actions)

def monte_carlo(gw: GridWorld, num_episodes=1000, max_steps=1000, gamma=0.95, ep_min=0.1, ep_start=0.20):
  """Learn a policy for gw using first-visit Monte Carlo control.

  Args:
      gw: the environment (must expose actions(), states(), transition()).
      num_episodes: how many episodes to train for.
      max_steps: cap on steps per episode, for episodes that never reach a terminal state.
      gamma: discount factor applied when computing returns.
      ep_start: epsilon at episode 0 -- how often to act randomly early on, when Q is unreliable.
      ep_min: floor epsilon -- decay never goes below this, so some exploration always remains.


  Returns:
      A dict mapping state -> best action found.
  """
  q = defaultdict(dict) # Q(s,a) -> q
  running_avg = defaultdict(lambda: [0, 0])
  visited = defaultdict(int)

  rewards = []

  for ep in range(num_episodes):
    epsilon = max(ep_min, ep_start - (ep_start-ep_min) * ep/num_episodes)
    history = []
    completed = False
    curr_state = gw.reset()
    reward_sum = 0
    seen = set()

    for _ in range(max_steps):

      if curr_state not in seen:
        visited[curr_state] = visited[curr_state] + 1
        seen.add(curr_state)

      if random.random() < epsilon:
        action = random.choice(gw.actions())
      else:
        if curr_state not in q:
          # I haven't populated this yet
          action = random.choice(gw.actions())
        else:
          action = get_best_action(gw, q, curr_state)

      next_state, reward, done = gw.transition(curr_state, action)
      reward_sum += reward
      history.append((curr_state, action, reward))

      if done:
        completed = True
        break

      curr_state = next_state
    if not completed:
      # goal was not found, discard episode
      rewards.append(reward_sum)
      continue

    # now we walk backward to comput G at each time step - the discounted sum of each reward from that point to the end of the episode
    returns = []
    G = 0
    for (curr_state, action, reward) in reversed(history):
      G = reward + G * gamma
      returns.append(G)
    print(f"Total Reward for episode {ep} is {G}")
    seen = set()
    returns.reverse()
    for (state, action, reward), G in zip(history, returns):
      # update only the first occurrence of a state
      if((state, action) in seen):
        continue

      seen.add((state, action))

      # is the running avg between episodes for that state and action
      running_avg[(state, action)] = (running_avg[(state, action)][0] + G, running_avg[(state, action)][1] + 1)
      q[state][action] = running_avg[(state, action)][0] / running_avg[(state, action)][1]

    rewards.append(reward_sum)

  # now we extract the policy
  for state in visited:
    print(f"State {state} visited {visited[state]} times")

  policy = defaultdict(dict)
  for state in gw.states():
    action = get_best_action(gw, q, state)
    policy[state] = action
  return policy, rewards

if __name__ == "__main__":
  n_rows = 5
  n_cols = 5
  goal = (4, 4)
  pits = ((2, 2), (3, 1))
  step_reward = -1
  goal_reward = 10
  pit_reward = -10
  start = (0, 0)

  gw = GridWorld(n_rows=n_rows, n_cols=n_cols, start=start, goal=goal, pits=pits, step_reward=step_reward, goal_reward=goal_reward, pit_reward=pit_reward)

  policy, rewards = monte_carlo(gw, num_episodes=1000, max_steps=1000, gamma=0.95, ep_min=0.1, ep_start=0.95)
  print_policy(gw, policy)
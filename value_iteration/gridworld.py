"""
Value iteration on the custom GridWorld (Phase 1).

TODO:
  - import your GridWorld from envs/gridworld.py
  - initialize V(s) = 0 for all states
  - repeat:
      for every state s:
          V(s) <- max over actions a of:
                     sum over s' of P(s'|s,a) * [ R(s,a,s') + gamma * V(s') ]
    until the largest change in V across all states is below some small
    threshold (this is your convergence check)
  - once V has converged, extract the greedy policy:
      pi(s) = argmax over a of the same expression above
  - print (or plot) the final value function and the resulting policy

Questions to think about as you write this:
  - what discount factor (gamma) makes sense for this grid, and why?
  - how do you handle terminal states in the update (should V keep
    changing for them)?
  - how many iterations does it take to converge, roughly?
"""

from cmath import inf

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

v = [0 for _ in range(n_rows * n_cols)]  # initialize V(s) = 0 for all states

min_delta = 0.001 # stop when max state change is small
cur_delta = inf

gamma = 0.9 # discount

while cur_delta > min_delta:
  cur_delta = -inf

  for state in gw.states():
      print(f"State: {state}, Value: {v[gw.state_to_index(state)]}")

      v_max = -inf
      for action in gw.actions():
          next_state, reward, done = gw.transition(state, action)
          if done:
              v_sum = reward # there is no next state to consider if we are done
          else:
              v_sum = reward + gamma * v[gw.state_to_index(next_state)]
          v_max = max(v_max, v_sum)

      cur_delta = max(cur_delta, abs(v[gw.state_to_index(state)] - v_max))
      v[gw.state_to_index(state)] = v_max


policy = []
curr_state = start
while True:
    best_action = None
    best_value = -inf
    best_done = False
    best_next_state = None
    for action in gw.actions():
        next_state, reward, done = gw.transition(curr_state, action)
        q = reward + gamma * v[gw.state_to_index(next_state)]
        if q > best_value:
            best_action = action
            best_value = q
            best_done = done
            best_next_state = next_state
    policy.append(best_action)
    curr_state = best_next_state

    if best_done:
        break
for p in policy:
  print(p)

"""
SARSA on the custom GridWorld (Phase 1).

TODO:
  - import your GridWorld from envs/gridworld.py
  - initialize Q(s, a) arbitrarily (e.g. all zeros)
  - for each episode:
      - reset the environment to get the starting state s
      - choose an action a from s using an epsilon-greedy policy over Q
      - for each step until the episode ends:
          - take action a, observe reward r and next state s'
          - choose the NEXT action a' from s', also epsilon-greedy
            (choosing a' from the same policy you're improving is what
            makes SARSA "on-policy")
          - update: Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))
          - s, a <- s', a'
  - track total reward (or steps to goal) per episode so you can see
    whether/how fast it's learning
  - once trained, extract and print the greedy policy from Q

Questions to think about:
  - how do epsilon, alpha, and gamma each affect learning?
  - does the learned policy match the one from value iteration?
"""

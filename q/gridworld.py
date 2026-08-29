"""
Q-learning on the custom GridWorld (Phase 1).

TODO:
  - import your GridWorld from envs/gridworld.py
  - initialize Q(s, a) arbitrarily (e.g. all zeros)
  - for each episode:
      - reset the environment to get the starting state s
      - for each step until the episode ends:
          - choose action a from s using an epsilon-greedy policy over Q
            (this is the "behavior" policy -- how you actually act)
          - take action a, observe reward r and next state s'
          - update using the BEST possible next action, regardless of
            what you'd actually pick next:
              Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
          - s <- s'
  - track total reward (or steps to goal) per episode
  - once trained, extract and print the greedy policy from Q

Questions to think about:
  - what's the actual difference between this update and SARSA's? (look
    at the two update lines side by side)
  - this is why Q-learning is called "off-policy" -- can you explain why,
    in your own words, once both are implemented?
"""

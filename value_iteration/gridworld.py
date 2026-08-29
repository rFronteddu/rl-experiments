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

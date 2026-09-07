"""
GridWorld environment.

Deterministic grid world:
  - agent starts at `start`, wants to reach `goal`
  - stepping into a pit ends the episode with a penalty
  - walking into a wall or off the edge -- you decide what happens in
    transition() below (bouncing back / staying in place is simplest)

The boilerplate (constructor, action deltas, reset/step wiring) is filled
in. The three methods below are the actual environment logic -- that's
the part worth writing yourself. Suggested order: in_bounds() first (it's
the simplest and transition() will need it), then states(), then
transition() last, since it's the one that ties everything together.
"""

ACTIONS = {
    0: (-1, 0), # up
    1: (1, 0), # down
    2: (0, -1), # left
    3: (0, 1), # right
}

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


class GridWorld:
    def __init__(self,
                 n_rows=5, n_cols=5,
                 start=(0, 0), goal=(4, 4),
                 pits=((2, 2), (3, 1)),
                 step_reward=-1,
                 goal_reward=10,
                 pit_reward=-10):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.start = start
        self.goal = goal
        self.pits = set(pits)
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.pit_reward = pit_reward

        self.current_state = None  # set by reset()


    def actions(self):
        """All avaialble actions."""
        return list(ACTIONS.keys())

    def reset(self):
        """puts the agent back at the start."""
        self.current_state = self.start
        return self.current_state

    def in_bounds(self, state):
        """return True if `state` is inside the grid, False otherwise."""

        (r, c) = state

        if r < 0 or r >= self.n_rows:
            return False
        return not (c < 0 or c >= self.n_cols)

    def state_to_index(self, state):
        """return a unique index for each state, so we can store V(s) in a list."""
        return state[0] * self.n_cols + state[1]


    def states(self):
        """
        return a list of every (row, col) state in the grid (n_rows * n_cols of them).
        Value iteration will loop over this.
        """

        return [(r, c) for r in range(self.n_rows) for c in range(self.n_cols)]


    def transition(self, state, action):
      """
      given a state and an action:
      1. Look up the (delta_row, delta_col) for this action in ACTIONS
      2. Compute the candidate next state
      3. Decide what happens if the candidate is out of bounds
      4. Figure out the reward for landing on next_state (goal? pit? an ordinary step?)

      Return a tuple: (next_state, reward, done)
      """

      states = self.states()

      next_state = (state[0] + ACTIONS[action][0], state[1] + ACTIONS[action][1])
      next_state = next_state if self.in_bounds(next_state) else state

      if next_state in self.pits: # pit
          return next_state, self.pit_reward, True

      if next_state not in states: # out of bounds, stay where you are but wasted time
          return state, self.step_reward, False

      if next_state == self.goal: # done
          return next_state, self.goal_reward, True

      return next_state, self.step_reward, False

    def step(self, action):
        """
        stateful wrapper SARSA/Q-L will call. It delegates to transition() and updates
        where the agentt currently is.
        """

        next_state, reward, done = self.transition(self.current_state, action)
        self.current_state = next_state

        return next_state, reward, done

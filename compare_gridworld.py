"""
Compare Monte Carlo, SARSA, and Q-learning on the same GridWorld.

Runs each algorithm, collects (policy, reward-history), and plots reward
curves side by side so you can see how learning speed/stability differ.
"""

import matplotlib

# matplotlib.use("Agg")  # no display attached in this environment -- render straight to a file
import matplotlib.pyplot as plt

from envs.gridworld import GridWorld, print_policy


class AlgorithmComparison:
    def __init__(self, gw: GridWorld):
        self.gw = gw
        self.results = {}  # name -> {"policy": ..., "rewards": [...]}

    def run(self, name, train_fn, **kwargs):
        """
        Run one algorithm's training function against self.gw and store its results.

        train_fn must return (policy, rewards) -- exactly what monte_carlo(),
        sarsa(), and q_l() already return. kwargs are passed straight through.
        """
        policy, reward = train_fn(self.gw, **kwargs)
        self.results[name] = {"policy": policy, "rewards": reward}

    def plot_rewards(self, path="reward_comparison.png"):
        """Plot every stored reward history on one chart and save it to `path`."""
        colors = {"monte_carlo": "tab:blue", "sarsa": "tab:green", "q": "tab:red"}

        plt.figure()
        for name, result in self.results.items():
            plt.plot(result["rewards"], label=name, color=colors.get(name, "gray"))
        plt.xlabel("Episode")
        plt.ylabel("Total rewards")
        plt.title("Reward per episode")
        plt.legend()
        if path:
            plt.savefig(path)
        plt.show()


    def print_policies(self):
        """Print each stored algorithm's policy grid, labeled by name."""
        for name, result in self.results.items():
            print(f"Name: {name}")
            print_policy(self.gw, result["policy"])



if __name__ == "__main__":
    from monte_carlo.gridworld import monte_carlo
    from q.gridworld import q_l
    from sarsa.gridworld import sarsa

    gw = GridWorld(
        n_rows=5, n_cols=5,
        start=(0, 0), goal=(4, 4),
        pits=((2, 2), (3, 1)),
        step_reward=-1, goal_reward=10, pit_reward=-10,
    )


    comp = AlgorithmComparison(gw)

    comp.run("monte_carlo", monte_carlo, num_episodes=1000, max_steps=1000, gamma=0.95, ep_min=0.1, ep_start=0.95)
    comp.run("sarsa", sarsa, num_episodes=1000, max_steps=1000, alpha=0.1, gamma=0.95, ep_min=0.1, ep_start=0.95)
    comp.run("q", q_l, num_episodes=1000, max_steps=1000, eps_min=0.05, eps_start=0.95, alpha=0.1, gamma=0.95)

    comp.plot_rewards(path=None)
    comp.print_policies()

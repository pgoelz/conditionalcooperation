"""
Random Cooperation Dynamics Simulation

Implements the random cooperation dynamics from Section 4.2 of the paper.
Players are ordered by increasing cooperation threshold α_i.
At each timestep, a random player updates: cooperates with probability 1-ε
if peer cooperation meets their threshold, otherwise defects.
"""
import random
from collections import Counter

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'


def sci_format(value, _pos):
    """Tick label as mathtext, e.g. 0, 2×10^5, 10^6 — no separate offset text."""
    if value == 0:
        return '0'
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = round(value / 10 ** exponent, 2)
    if mantissa == 1:
        return rf'$10^{{{exponent}}}$'
    return rf'${mantissa:g} \times 10^{{{exponent}}}$'


def find_equilibria(alpha, eps):
    """Find stable equilibria where α curve crosses threshold line from below."""
    n = len(alpha)

    def g(t):
        return (1 - eps) * t / n

    def H(t):
        return alpha[t - 1] - g(t)

    equilibria = []
    if H(1) > 0:
        equilibria.append(0)
    for t in range(1, n):
        if H(t) <= 0 and H(t + 1) > 0:
            equilibria.append(t)
    if H(n) <= 0:
        equilibria.append(n)

    return equilibria


def simulate_dynamics(alpha, eps, num_steps, seed=0):
    """Simulate random cooperation dynamics, returning trajectory of cooperation counts."""
    random.seed(seed)
    n = len(alpha)

    # "At time step 0, each player cooperates independetly with probability 1 - \epsilon…"
    cooperating = [random.random() < 1 - eps for _ in range(n)]
    num_cooperators = sum(cooperating)
    trajectory = []

    for _ in range(num_steps):
        # "In each subsequent timestep, a random player i is selected."
        i = random.randint(0, n - 1)
        was_cooperating = cooperating[i]
        peer_cooperation = num_cooperators - (1 if cooperating[i] else 0)

        # "This player compares the current level of coopeation among their peers with their threshold \alpha_i"
        if peer_cooperation >= alpha[i] * (n - 1):
            # "If the coopeartion is at least \alpha_i, the player flips a biased coin and cooperates with probability
            # 1 - \epsilon and defects otherwise."
            cooperating[i] = random.random() < (1 - eps)
        else:
            # "If cooperation lies below this threshold, the player defects."
            cooperating[i] = False

        num_cooperators += cooperating[i] - was_cooperating
        trajectory.append(num_cooperators)

    return trajectory


def plot_dynamics(alpha, eps, trajectories_display, trajectories_histogram):
    """Create 3-panel visualization and save to plot.pdf."""
    n = len(alpha)
    equilibria = find_equilibria(alpha, eps)
    num_display = len(trajectories_display)
    num_histogram = len(trajectories_histogram)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 14),
        gridspec_kw={'height_ratios': [1.15, 1.69, 1], 'hspace': 0.45})

    # Panel 1: α curve vs threshold line
    indices = np.arange(1, n + 1)
    g_values = [(1 - eps) * t / n for t in indices]

    ax1.plot(indices, alpha, 'o-', color='#3366CC', label=r'$\alpha_i$', linewidth=3, markersize=4)
    ax1.plot(indices, g_values, '-', color='orange', label=r'$\frac{(1-\varepsilon) i}{n}$', linewidth=3)
    for eq in equilibria:
        ax1.axvline(eq, color='black', linestyle='--', dashes=(3, 3), alpha=0.7, linewidth=2.5)

    ax1.set_xlabel(r'Agent index $i$', fontsize=30)
    ax1.set_ylabel('Threshold', fontsize=30)
    ax1.set_title('Cooperation thresholds', fontsize=33)
    ax1.legend(fontsize=27, framealpha=1, facecolor='white', loc='upper left')
    ax1.tick_params(axis='both', labelsize=27)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-0.05, 1.15)
    ax1.set_xlim(-2, n + 2)

    # Panel 2: Trajectories
    colors = plt.cm.viridis(np.linspace(0, 0.9, num_display))
    for idx, traj in enumerate(trajectories_display):
        ax2.plot(traj, alpha=0.7, linewidth=3, color=colors[idx], label=f'Run {idx + 1}')
    for eq in equilibria:
        ax2.axhline((1 - eps) * eq, color='black', linestyle='--', dashes=(3, 3), alpha=0.7, linewidth=2.5)

    ax2.set_xlabel('Time step', fontsize=30)
    ax2.set_ylabel('Number of cooperators', fontsize=30)
    ax2.set_title(f'Sample trajectories ({num_display} random runs)', fontsize=33)
    ax2.grid(True, alpha=0.3)
    num_steps = len(trajectories_display[0])
    ax2.set_xlim(-num_steps * 0.02, num_steps * 1.02)
    ax2.set_ylim(-2, n + 2)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.legend(fontsize=27, ncol=3, loc='upper right', framealpha=1, facecolor='white')
    ax2.tick_params(axis='both', labelsize=27)
    ax2.xaxis.set_major_formatter(FuncFormatter(sci_format))

    # Panel 3: Time distribution
    counts = Counter(count for traj in trajectories_histogram for count in traj)
    total = sum(counts.values())
    levels = range(n + 1)
    fractions = [counts[level] / total for level in levels]

    ax3.bar(levels, fractions, width=1.0, color='#3366CC', edgecolor='none')
    for eq in equilibria:
        ax3.axvline((1 - eps) * eq, color='black', linestyle='--', dashes=(3, 3), alpha=0.7, linewidth=2.5)

    ax3.set_xlabel('Number of cooperators', fontsize=30)
    ax3.set_ylabel('Fraction of time', fontsize=30)
    ax3.set_title(f'Time distribution across cooperation levels ({num_histogram} runs, log scale)', fontsize=33)
    ax3.tick_params(axis='both', labelsize=27)
    ax3.set_xticks([0, 20, 40, 60, 80, 100])
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_xlim(-2, n + 2)
    ax3.set_yscale('log')
    ax3.set_ylim(10 ** -5, None)

    plt.subplots_adjust(left=0.12, right=0.95, top=0.95, bottom=0.08)
    plt.savefig("plot.pdf", dpi=300)
    plt.close()


def main():
    n = 100
    eps = 0.1
    num_runs_display = 5
    num_runs_histogram = 1000
    steps_per_run = 1_000_000

    alpha = 20 * [0.09] + 20 * [0.27] + 20 * [0.45] + 20 * [0.63] + 20 * [0.81]
    assert len(alpha) == n
    assert sorted(alpha) == alpha

    print(f"Running experiment: n={n}, ε={eps}, {num_runs_histogram} runs, {steps_per_run:,} steps each")

    trajectories = [simulate_dynamics(alpha, eps, steps_per_run, seed=i) for i in range(num_runs_histogram)]
    plot_dynamics(alpha, eps, trajectories[:num_runs_display], trajectories)

    print("Output saved to ./plot.pdf")


if __name__ == "__main__":
    main()

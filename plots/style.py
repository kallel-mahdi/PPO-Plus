"""Shared publication styling for PPO+ figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

PLOT_PARAMS = {
    "figure.figsize": (24, 12),
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 24,
    "lines.linewidth": 2.5,
    "lines.markersize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "white",
    "legend.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
}

plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "DejaVu Sans",
    }
)

plt.rcParams.update(PLOT_PARAMS)

ALGORITHM_COLORS = {
    "PPO+": "#2E8B8B",
    "+ Min target": "#8E44AD",
    "- Off-policy data": "#FF8C42",
    "- LayerNorm": "#E74C3C",
    "- Bounded actions": "#3498DB",
    "- Entropy": "#F1C40F",
    "PPO": "#8E44AD",
    "PPO(ours)": "#FF8C42",
    "SAC": "#E74C3C",
    "TRPO": "#3498DB",
    "-Obs norm": "#FF8C42",
    "-Reward norm": "#2E8B8B",
}


def apply_spine_styling(ax):
    """Apply consistent spine styling to an axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#7F8C8D")
    ax.spines["bottom"].set_color("#7F8C8D")
    ax.tick_params(axis="both", which="major", labelcolor="#34495E")
    ax.xaxis.label.set_color("#2C3E50")
    ax.yaxis.label.set_color("#2C3E50")


def plot_interval_bars(ax, estimates, intervals, keys, labels, order, colors, xlabel):
    """Plot ordered IQM estimates and confidence intervals on one axes."""
    ordered_bars = (
        (key, label) for label in order for key, name in zip(keys, labels) if name == label
    )
    for key, label in ordered_bars:
        value = estimates[key][0]
        lower, upper = intervals[key][:, 0]
        position = len(order) - 1 - order.index(label)
        ax.barh(position, value, color=colors[label], alpha=0.7, height=0.6)
        ax.errorbar(
            value,
            position,
            xerr=[[value - lower], [upper - value]],
            color="black",
            linewidth=2,
            capsize=4,
        )
    ax.set_yticks([])
    ax.set_xlabel(xlabel, color="#2C3E50")


def create_publication_ready_figure(figsize, nrows, ncols):
    """Create a figure with publication-ready settings and white background."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    fig.patch.set_facecolor("white")
    fig.set_facecolor("white")
    axes = axes.flatten()
    for ax in axes:
        ax.set_facecolor("white")
        apply_spine_styling(ax)

    return fig, axes


def create_shared_legend_from_algorithms(fig, algorithms, algorithm_colors, y_pos=1.02):
    """Create a shared legend from algorithm names and colors."""
    import matplotlib.patches as mpatches

    legend_elements = [
        mpatches.Patch(color=algorithm_colors[algorithm], label=algorithm)
        for algorithm in algorithms
    ]
    setup_shared_legend(
        fig,
        legend_elements,
        algorithms,
        ncol=len(algorithms),
        bbox_y=y_pos,
    )
    return legend_elements


def setup_shared_legend(fig, handles, labels, ncol, font_size=None, bbox_y=1.02):
    """Create a professionally styled shared legend with white background."""
    return fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, bbox_y),
        ncol=ncol,
        fontsize=font_size or plt.rcParams["legend.fontsize"],
        frameon=True,
        fancybox=True,
        shadow=True,
        columnspacing=1.5,
        handletextpad=0.8,
        handlelength=2.0,
        borderaxespad=0.5,
        facecolor="white",
        edgecolor="white",
    )


def save_publication_figure(fig, path_without_extension):
    """Save figure in both PDF and PNG formats with high quality."""
    path_without_extension = Path(path_without_extension)
    path_without_extension.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        f"{path_without_extension}.pdf",
        format="pdf",
        bbox_inches="tight",
        dpi=300,
        facecolor="white",
    )

    fig.savefig(
        f"{path_without_extension}.png",
        format="png",
        bbox_inches="tight",
        dpi=300,
        facecolor="white",
    )


def set_axis_labels(ax, xlabel, ylabel, title):
    """Set axis labels with consistent styling."""
    ax.set_xlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"])
    ax.set_ylabel(ylabel, fontsize=plt.rcParams["axes.labelsize"])
    ax.set_title(title, fontsize=plt.rcParams["axes.titlesize"])

"""Gradient-quality diagnostics for PPO+."""

from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rliable.library as rly_lib
import rliable.metrics as rly
import seaborn as sns
import wandb

from plots.style import (
    apply_spine_styling,
    plot_interval_bars,
    save_publication_figure,
)
from plots.tracking import (
    filter_runs_by_config,
    mean_history_metric,
    run_single_project_plot,
)

DIAGNOSTIC_CONFIGS = {
    "InvertedDoublePendulum": {"env_name": "InvertedDoublePendulum-v5"},
    "Hopper": {"env_name": "Hopper-v5"},
    "Walker2d": {"env_name": "Walker2d-v5"},
    "HalfCheetah": {"env_name": "HalfCheetah-v5"},
    "Ant": {"env_name": "Ant-v5"},
    "Humanoid": {"env_name": "Humanoid-v5"},
}
COSINE_METRICS = [
    "train/cosine_true_normal",
    "train/cosine_true_on",
    "train/cosine_true_min",
    "train/cosine_true_no",
]
BIAS_METRICS = [
    "train/q_relative_bias_off_policy_control",
    "train/q_relative_bias_on_policy_only",
    "train/q_relative_bias_min_target",
    "train/q_relative_bias_no_layernorm",
]
DIAGNOSTIC_LABELS = ["PPO+", "- Off-policy data", "+ Min target", "- LayerNorm"]


def _matching_runs(api, project_path, config):
    return filter_runs_by_config(api.runs(project_path), config)


def fetch_cosine_scores(
    project_path,
    *,
    api_factory: Callable[[], Any] = wandb.Api,
):
    api = api_factory()
    task_names = list(DIAGNOSTIC_CONFIGS)
    runs_by_task = {
        task: _matching_runs(api, project_path, config)
        for task, config in DIAGNOSTIC_CONFIGS.items()
    }
    run_count = len(runs_by_task[task_names[0]])
    return {
        label: np.asarray(
            [
                [mean_history_metric(runs_by_task[task][index], metric) for task in task_names]
                for index in range(run_count)
            ]
        )
        for metric, label in zip(COSINE_METRICS, DIAGNOSTIC_LABELS)
    }


def generate_cosine_plot(project_path, ax, algorithm_colors, y_axis_order):
    scores = fetch_cosine_scores(project_path)
    aggregate_scores, intervals = rly_lib.get_interval_estimates(
        scores,
        lambda values: np.array([rly.aggregate_iqm(values)]),
        reps=50_000,
    )
    algorithms = list(scores)
    plot_interval_bars(
        ax,
        aggregate_scores,
        intervals,
        algorithms,
        algorithms,
        y_axis_order,
        algorithm_colors,
        "Cosine Similarity",
    )
    ax.grid(True, alpha=0.3, linestyle="--", color="#BDC3C7", zorder=0)
    ax.set_facecolor("white")
    apply_spine_styling(ax)
    return [name for name in y_axis_order if name in algorithms]


def _diagnostic_history(runs, metrics):
    histories = []
    for run in runs:
        history = run.history(samples=20_000, keys=metrics + ["_step"]).dropna()
        histories.append(history.loc[history["_step"] < 500_000, metrics])
    return pd.concat(histories, ignore_index=True)


def aggregate_bias(
    project_path,
    *,
    api_factory: Callable[[], Any] = wandb.Api,
):
    aggregated = {metric: [] for metric in BIAS_METRICS}
    environment_medians = {metric: [] for metric in BIAS_METRICS}
    api = api_factory()

    for config in DIAGNOSTIC_CONFIGS.values():
        data = _diagnostic_history(_matching_runs(api, project_path, config), BIAS_METRICS)
        for metric in BIAS_METRICS:
            values = data[metric].to_numpy()
            aggregated[metric].extend(values)
            environment_medians[metric].append(np.median(values))

    return (
        {metric: np.asarray(values) for metric, values in aggregated.items()},
        environment_medians,
    )


def _remove_outliers(values):
    lower, upper = np.percentile(values, [25, 75])
    width = upper - lower
    return values[(values >= lower - 1.5 * width) & (values <= upper + 1.5 * width)]


def generate_bias_plot(project_path, ax, algorithm_colors, y_axis_order):
    aggregated, environment_medians = aggregate_bias(project_path)
    data_by_label = {
        label: _remove_outliers(aggregated[metric])
        for metric, label in zip(BIAS_METRICS, DIAGNOSTIC_LABELS)
    }
    labels = [label for label in y_axis_order if label in data_by_label]
    values = [data_by_label[label] for label in labels]
    positions = np.asarray([len(y_axis_order) - 1 - y_axis_order.index(label) for label in labels])

    parts = ax.violinplot(
        values,
        positions=positions,
        showmeans=True,
        showmedians=True,
        showextrema=True,
        widths=0.7,
        bw_method=0.3,
        vert=False,
    )
    for body, label in zip(parts["bodies"], labels):
        body.set_facecolor(algorithm_colors[label])
        body.set_alpha(0.8)
        body.set_edgecolor("darkgray")
        body.set_linewidth(1.5)

    parts["cmeans"].set_color("#2C3E50")
    parts["cmeans"].set_linewidth(2.5)
    parts["cmeans"].set_linestyle("--")
    parts["cmedians"].set_color("white")
    parts["cmedians"].set_linewidth(3)
    for name in ("cbars", "cmins", "cmaxes"):
        parts[name].set_color("#34495E")
        parts[name].set_linewidth(1.8)

    for position, label in zip(positions, labels):
        metric = BIAS_METRICS[DIAGNOSTIC_LABELS.index(label)]
        medians = environment_medians[metric]
        ax.scatter(
            medians,
            np.full(len(medians), position) + np.random.normal(0, 0.05, len(medians)),
            color="gold",
            alpha=0.9,
            s=120,
            marker="*",
            edgecolors="black",
            linewidth=1.5,
            zorder=3,
        )

    for position, data in zip(positions, values):
        offset = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.02
        ax.text(
            np.max(data) + offset,
            position,
            f"{np.median(data):.2f}",
            ha="left",
            va="center",
            color="#2C3E50",
            fontsize=11,
            fontweight="bold",
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "pad": 3,
                "boxstyle": "round,pad=0.3",
                "edgecolor": "#2C3E50",
                "linewidth": 1,
            },
        )

    ax.set_xlabel("Relative Bias", color="#2C3E50")
    ax.set_yticks(positions)
    ax.set_yticklabels([])
    ax.axvline(0, color="#7F8C8D", linewidth=2, alpha=0.8, zorder=1)
    ax.grid(True, alpha=0.3, linestyle="--", color="#BDC3C7", zorder=0)
    ax.set_facecolor("white")
    apply_spine_styling(ax)
    return labels


def create_cosine_boxplots(project_path: str, output_path: str):
    """Generate the per-task gradient diagnostic from the appendix."""
    api = wandb.Api()
    fig, axes = plt.subplots(2, 3, sharey=True)

    for axis, (task, config) in zip(axes.flatten(), DIAGNOSTIC_CONFIGS.items()):
        data = _diagnostic_history(_matching_runs(api, project_path, config), COSINE_METRICS)
        sns.boxplot(
            data=data,
            ax=axis,
            showfliers=False,
            linewidth=1.2,
            medianprops={"color": "black", "linewidth": 2},
            whiskerprops={"color": "black", "linewidth": 1.2},
            capprops={"color": "black", "linewidth": 1.2},
            boxprops={"edgecolor": "black"},
        )
        for index, median in enumerate(data.median()):
            axis.text(
                index,
                median,
                f"{median:.2f}",
                ha="center",
                va="bottom",
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 2},
            )
        axis.set(title=task, xlabel="", xticks=[], ylim=(-1.1, 1.1))

    axes[0, 0].set_ylabel("Cosine Similarity")
    labels = ["Off-Policy", "On-Policy", "Min Target", "No LayerNorm"]
    handles = [
        mpatches.Patch(color=color, label=label)
        for color, label in zip(sns.color_palette(n_colors=len(labels)), labels)
    ]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels))
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_publication_figure(fig, output_path)
    return fig


def main(argv: Sequence[str] | None = None) -> int:
    return run_single_project_plot(create_cosine_boxplots, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())

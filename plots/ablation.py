"""Component ablation analysis for PPO+."""

from collections.abc import Callable
from typing import Any

import numpy as np
import rliable.library as rly_lib
import rliable.metrics as rly
import wandb

from plots.style import apply_spine_styling, plot_interval_bars
from plots.tracking import config_filters, mean_history_metric

NUM_SEEDS = 10
BASELINE = "PPO+"
TASKS = (
    "InvertedDoublePendulum-v5",
    "Hopper-v5",
    "Walker2d-v5",
    "HalfCheetah-v5",
    "Ant-v5",
    "Humanoid-v5",
)
NAMES = {
    "On-Policy Critic": "- Off-policy data",
    "Unbounded Actions": "- Bounded actions",
    "No Entropy": "- Entropy",
    "No LayerNorm": "- LayerNorm",
    "Min Target": "+ Min target",
}
DEFAULT_CONFIG = {
    "algo_name": "ppo_plus",
    "gamma": 0.99,
    "on_policy_data": False,
    "temperature": 1.0,
    "buffer_size": 50_000,
    "use_layer_norm": True,
    "clipping_ratio": 0.25,
    "num_critics": 2,
    "bound_actions": True,
    "gae_lambda": 0.5,
    "min_target": False,
}
ABLATIONS = {
    "On-Policy Critic": {"on_policy_data": True},
    "Unbounded Actions": {"bound_actions": False},
    "No Entropy": {"temperature": 0.0},
    "No LayerNorm": {"use_layer_norm": False},
    "Min Target": {"min_target": True},
}
ALGORITHMS = {
    BASELINE: DEFAULT_CONFIG,
    **{name: {**DEFAULT_CONFIG, **changes} for name, changes in ABLATIONS.items()},
}


def fetch_scores(
    project_path: str,
    *,
    api_factory: Callable[[], Any] = wandb.Api,
) -> dict[str, np.ndarray]:
    api = api_factory()
    scores = {name: np.full((NUM_SEEDS, len(TASKS)), np.nan) for name in ALGORITHMS}
    for algorithm, config in ALGORITHMS.items():
        for task_index, task in enumerate(TASKS):
            filters = config_filters(config, base={"config.env_name": task})
            for run_index, run in enumerate(api.runs(project_path, filters=filters)[:NUM_SEEDS]):
                scores[algorithm][run_index, task_index] = mean_history_metric(
                    run, "evaluation/undisc_policy_return"
                )
    return scores


def generate_ablation_plot(project_path, axis, colors, order):
    """Draw the component-ablation panel and return its labels."""
    scores = fetch_scores(project_path)
    losses = {
        name: 100 * (scores[BASELINE] - scores[name]) / (np.abs(scores[BASELINE]) + 1e-10)
        for name in ABLATIONS
    }
    estimates, intervals = rly_lib.get_interval_estimates(
        losses,
        lambda values: np.array([rly.aggregate_iqm(values)]),
        reps=50_000,
    )
    labels = [NAMES[name] for name in ABLATIONS]
    plot_interval_bars(
        axis,
        estimates,
        intervals,
        list(ABLATIONS),
        labels,
        order,
        colors,
        "Percent Loss",
    )
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.grid(True, alpha=0.3, linestyle="--", color="#BDC3C7", zorder=0)
    axis.set_facecolor("white")
    apply_spine_styling(axis)
    return [name for name in order if name in labels]

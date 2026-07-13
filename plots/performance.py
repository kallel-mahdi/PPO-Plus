"""Generate the paper's benchmark and hyperparameter figures."""

import argparse
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb

from plots.style import (
    ALGORITHM_COLORS,
    create_publication_ready_figure,
    save_publication_figure,
    set_axis_labels,
    setup_shared_legend,
)
from plots.tracking import config_filters

RETURN_KEY = "evaluation/undisc_policy_return"
PAPER_ENVS = (
    "InvertedDoublePendulum-v5",
    "Hopper-v5",
    "Walker2d-v5",
    "HalfCheetah-v5",
    "Ant-v5",
    "Humanoid-v5",
)
PAPER_MAX_STEPS = (2e5, 1e6, 1e6, 1e6, 1e6, 5e6)
DOG_ENVS = ("dog-stand", "dog-walk", "dog-trot", "dog-run")
DOG_MAX_STEPS = (5e6, 5e6, 5e6, 5e6)


def preprocess_learning_curve_history(
    history: pd.DataFrame, *, environment: str, algorithm: str
) -> pd.DataFrame:
    """Apply the benchmark figure's historical smoothing and step quantization."""
    frame = history.dropna().copy()
    window = 1 if environment == "InvertedDoublePendulum-v5" else 5
    frame["return"] = frame[RETURN_KEY].rolling(window).mean()
    frame["step"] = np.round(frame["_step"] / 10_000) * 10_000
    frame["env"] = environment
    frame["algo"] = algorithm
    return frame[["step", "return", "env", "algo"]]


def fetch_learning_curves(
    project_path: str,
    algorithms: Mapping[str, Mapping[str, Any]],
    environments: Sequence[str],
    *,
    api_factory: Callable[[], Any] = wandb.Api,
) -> dict[str, pd.DataFrame]:
    """Fetch and preprocess the learning curves selected by exact run configs."""
    api = api_factory()

    data = {}
    for algorithm, config in algorithms.items():
        frames = []
        for environment in environments:
            filters = config_filters(config, base={"config.env_name": environment})

            runs = api.runs(project_path, filters=filters)

            for run in runs:
                frames.append(
                    preprocess_learning_curve_history(
                        run.history(keys=[RETURN_KEY, "_step"], pandas=True),
                        environment=environment,
                        algorithm=algorithm,
                    )
                )

        data[algorithm] = pd.concat(frames, ignore_index=True)

    return data


def create_learning_curve_figure(
    data: Mapping[str, pd.DataFrame],
    algorithms: Sequence[str],
    environments: Sequence[str],
    max_steps: Sequence[float],
    output_path: str,
    *,
    colors: Mapping[str, str] | None = None,
) -> Any:
    """Plot a paper learning-curve grid."""
    nrows, ncols = ((1, 4) if len(environments) == 4 else (2, 3))
    figsize = (24, 6) if nrows == 1 else (24, 12)
    fig, axes = create_publication_ready_figure(figsize=figsize, nrows=nrows, ncols=ncols)
    for axis, environment, step_limit in zip(axes, environments, max_steps):
        for algorithm in algorithms:
            environment_data = data[algorithm][data[algorithm]["env"] == environment]
            environment_data = environment_data[environment_data["step"] < step_limit]

            grouped_returns = environment_data.groupby("step")["return"]
            steps = grouped_returns.mean().index / 1e6
            mean = grouped_returns.mean()
            confidence_width = 2 * grouped_returns.std() / np.sqrt(grouped_returns.count())
            color = colors.get(algorithm) if colors is not None else None
            axis.plot(steps, mean, label=algorithm.upper(), color=color, linewidth=2.5)
            axis.fill_between(
                steps,
                mean - confidence_width,
                mean + confidence_width,
                color=color,
                alpha=0.3,
            )

        set_axis_labels(axis, "Million Steps", "Policy Return", environment)
        axis.grid(True, alpha=0.3, linestyle="--", color="#BDC3C7", zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    setup_shared_legend(fig, handles, labels, ncol=len(algorithms), bbox_y=1.08)

    top = 0.85 if nrows == 1 else 0.88
    plt.subplots_adjust(top=top, left=0.06, right=0.94, bottom=0.12, wspace=0.25, hspace=0.3)
    save_publication_figure(fig, output_path)
    return fig


PPO_PLUS_CONFIG = {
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

BENCHMARK_ALGORITHMS = {
    "PPO+": PPO_PLUS_CONFIG,
    "PPO": {"algo_name": "ppo", "hidden_dims": 64},
    "PPO(ours)": {"algo_name": "ppo", "hidden_dims": 256, "update_epochs": 10},
    "SAC": {"algo_name": "sac", "buffer_size": 1e6},
    "TRPO": {"algo_name": "trpo"},
}

DOG_ALGORITHMS = {
    "PPO+": {"algo_name": "ppo_plus"},
    "PPO": {"algo_name": "ppo", "hidden_dims": 64},
    "PPO(ours)": {"algo_name": "ppo", "hidden_dims": 256},
    "SAC": {"algo_name": "sac"},
    "TRPO": {"algo_name": "trpo"},
}

BUFFER_ALGORITHMS = {
    "RB = 5000 (On-policy)": {**PPO_PLUS_CONFIG, "on_policy_data": True},
    "RB = 25_000": {**PPO_PLUS_CONFIG, "buffer_size": 25_000},
    "RB=50_000": PPO_PLUS_CONFIG,
    "RB=100_000": {**PPO_PLUS_CONFIG, "buffer_size": 100_000},
}

SENSITIVITY_DEFAULT = {
    "algo_name": "ppo",
    "hidden_dims": 64,
    "gae_lambda": 0.95,
    "normalize_observation": True,
    "normalize_reward": True,
    "norm_adv": True,
    "anneal_lr": True,
}
SENSITIVITY_ALGORITHMS = {
    "PPO (λ=0.95)": SENSITIVITY_DEFAULT,
    "λ=0": {**SENSITIVITY_DEFAULT, "gae_lambda": 0.0},
    "λ=0.5": {**SENSITIVITY_DEFAULT, "gae_lambda": 0.5},
    "λ=0.7": {**SENSITIVITY_DEFAULT, "gae_lambda": 0.7},
    "-Obs norm": {**SENSITIVITY_DEFAULT, "normalize_observation": False},
    "-Reward norm": {**SENSITIVITY_DEFAULT, "normalize_reward": False},
}
SENSITIVITY_ENVS = ("Hopper-v5", "Walker2d-v5")

GAE_LAMBDAS = (0.95, 0.7, 0.5, 0.0)
GAE_ENVS = ("Hopper-v5", "Walker2d-v5", "HalfCheetah-v5")
GAE_ALGORITHMS = {
    "PPO": {
        f"λ={value}": {
            "algo_name": "ppo",
            "gamma": 0.99,
            "norm_adv": True,
            "normalize_observation": True,
            "normalize_reward": True,
            "anneal_lr": True,
            "gae_lambda": value,
        }
        for value in GAE_LAMBDAS
    },
    "PPO+": {
        f"λ={value}": {
            "algo_name": "ppo_plus",
            "gamma": 0.99,
            "on_policy_data": False,
            "gae_lambda": value,
        }
        for value in GAE_LAMBDAS
    },
}


def create_benchmark(project_path: str, output_path: str):
    data = fetch_learning_curves(project_path, BENCHMARK_ALGORITHMS, PAPER_ENVS)
    return create_learning_curve_figure(
        data,
        list(BENCHMARK_ALGORITHMS),
        PAPER_ENVS,
        PAPER_MAX_STEPS,
        output_path,
        colors=ALGORITHM_COLORS,
    )


def create_dog_benchmark(project_path: str, output_path: str):
    data = fetch_learning_curves(project_path, DOG_ALGORITHMS, DOG_ENVS)
    return create_learning_curve_figure(
        data,
        list(DOG_ALGORITHMS),
        DOG_ENVS,
        DOG_MAX_STEPS,
        output_path,
        colors=ALGORITHM_COLORS,
    )


def create_buffer_ablation(project_path: str, output_path: str):
    data = fetch_learning_curves(project_path, BUFFER_ALGORITHMS, PAPER_ENVS)
    return create_learning_curve_figure(
        data,
        list(BUFFER_ALGORITHMS),
        PAPER_ENVS,
        PAPER_MAX_STEPS,
        output_path,
    )


def preprocess_sensitivity_history(
    history: pd.DataFrame, *, environment: str, algorithm: str
) -> pd.DataFrame:
    frame = history.dropna().copy()
    frame["return"] = frame[RETURN_KEY].rolling(5).mean()
    frame["step"] = (frame["_step"] // 10_000) * 10_000
    frame["env"] = environment
    frame["algo"] = algorithm
    return frame[["step", "return", "env", "algo"]]


def fetch_sensitivity(
    project_path: str, *, api_factory: Callable[[], Any] = wandb.Api
) -> dict[str, pd.DataFrame]:
    api = api_factory()
    data = {}
    for algorithm, config in SENSITIVITY_ALGORITHMS.items():
        frames = []
        for environment in SENSITIVITY_ENVS:
            filters = config_filters(config, base={"config.env_name": environment})
            for run in list(api.runs(project_path, filters=filters))[:5]:
                frames.append(
                    preprocess_sensitivity_history(
                        run.history(keys=[RETURN_KEY, "_step"], pandas=True),
                        environment=environment,
                        algorithm=algorithm,
                    )
                )
        data[algorithm] = pd.concat(frames, ignore_index=True)
    return data


def create_sensitivity(project_path: str, output_path: str):
    data = fetch_sensitivity(project_path)
    fig, axes = create_publication_ready_figure(figsize=(16, 6), nrows=1, ncols=2)

    for axis, environment in zip(axes, SENSITIVITY_ENVS):
        for algorithm in SENSITIVITY_ALGORITHMS:
            environment_data = data[algorithm][data[algorithm]["env"] == environment]
            environment_data = environment_data[environment_data["step"] < 1e6]
            grouped = environment_data.groupby("step")["return"]
            steps = grouped.mean().index / 1e6
            mean = grouped.mean()
            standard_error = grouped.std() / np.sqrt(grouped.count())
            axis.plot(steps, mean, label=algorithm, linewidth=2.5)
            axis.fill_between(steps, mean - standard_error, mean + standard_error, alpha=0.3)

        set_axis_labels(axis, "Million Steps", "Policy Return", environment)
        axis.grid(True, alpha=0.3, linestyle="--", color="#BDC3C7", zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    setup_shared_legend(
        fig,
        handles,
        labels,
        ncol=len(SENSITIVITY_ALGORITHMS),
        font_size=23,
        bbox_y=1.05,
    )
    plt.subplots_adjust(top=0.85, left=0.06, right=0.94, bottom=0.15, wspace=0.25)
    save_publication_figure(fig, output_path)
    return fig


def create_gae_lambda_ablation(project_path: str, output_path: str):
    api = wandb.Api()
    fig, axes = create_publication_ready_figure(figsize=(24, 12), nrows=2, ncols=3)

    for row, (group, algorithms) in enumerate(GAE_ALGORITHMS.items()):
        data = {}
        for algorithm, config in algorithms.items():
            frames = []
            for environment in GAE_ENVS:
                filters = config_filters(config, base={"config.env_name": environment})
                for run in list(api.runs(project_path, filters=filters))[:5]:
                    frames.append(
                        preprocess_learning_curve_history(
                            run.history(keys=[RETURN_KEY, "_step"], pandas=True),
                            environment=environment,
                            algorithm=algorithm,
                        )
                    )
            data[algorithm] = pd.concat(frames, ignore_index=True)

        for column, environment in enumerate(GAE_ENVS):
            axis = axes[row * len(GAE_ENVS) + column]
            for algorithm in algorithms:
                environment_data = data[algorithm][data[algorithm]["env"] == environment]
                environment_data = environment_data[environment_data["step"] < 1e6]
                grouped = environment_data.groupby("step")["return"]
                steps = grouped.mean().index / 1e6
                mean = grouped.mean()
                standard_error = grouped.std() / np.sqrt(grouped.count())
                axis.plot(steps, mean, label=algorithm)
                axis.fill_between(
                    steps,
                    mean - standard_error,
                    mean + standard_error,
                    alpha=0.2,
                )
            set_axis_labels(axis, "Million Steps", "Policy Return", environment)

        fig.text(0.02, 0.72 - 0.47 * row, group, rotation=90, fontsize=22, va="center")

    handles, labels = axes[0].get_legend_handles_labels()
    setup_shared_legend(fig, handles, labels, ncol=len(GAE_LAMBDAS), bbox_y=0.98)
    plt.tight_layout(rect=[0.04, 0.03, 1, 0.92])
    save_publication_figure(fig, output_path)
    return fig


FIGURES = {
    "benchmark": create_benchmark,
    "dog": create_dog_benchmark,
    "buffer": create_buffer_ablation,
    "sensitivity": create_sensitivity,
    "gae-lambda": create_gae_lambda_ablation,
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=FIGURES)
    parser.add_argument("--project-path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    FIGURES[args.figure](args.project_path, args.output)


if __name__ == "__main__":
    main()

"""Generate the three bounded-action figures used in the paper."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import wandb
from matplotlib.lines import Line2D

from plots.style import apply_spine_styling, save_publication_figure


def density_samples():
    samples = jax.random.normal(jax.random.PRNGKey(0), shape=(1_000_000,))
    gaussian = samples * 0.5 + 0.5
    return gaussian, jnp.clip(gaussian, -1, 1), jnp.tanh(gaussian)


def histogram_distance(p_samples, q_samples, n_bins=1_000):
    p_low, p_high = jnp.percentile(p_samples, jnp.array([1, 99]))
    q_low, q_high = jnp.percentile(q_samples, jnp.array([1, 99]))
    p_samples = p_samples[(p_samples >= p_low) & (p_samples <= p_high)]
    q_samples = q_samples[(q_samples >= q_low) & (q_samples <= q_high)]

    bins = jnp.linspace(
        min(p_samples.min(), q_samples.min()),
        max(p_samples.max(), q_samples.max()),
        n_bins + 1,
    )
    centers = (bins[:-1] + bins[1:]) / 2
    p_density, _ = jnp.histogram(p_samples, bins=bins, density=True)
    q_density, _ = jnp.histogram(q_samples, bins=bins, density=True)
    distance = 0.5 * jnp.sum(jnp.abs(p_density - q_density)) * (bins[1] - bins[0])
    return centers, p_density, q_density, distance


def effective_distance_data():
    means = jnp.linspace(0, 1, 51)[:-1]
    samples = jax.random.normal(jax.random.PRNGKey(0), shape=(10_000_000,))
    distances = []
    selected_histograms = []

    for mean in means:
        gaussian = samples * 0.1 + mean
        clipped = jnp.clip(gaussian, -1, 1)
        shifted = jnp.clip(gaussian + 0.1, -1, 1)
        centers, density, _, distance = histogram_distance(clipped, shifted)
        distances.append(distance)
        if round(float(mean), 3) in (0.0, 0.3, 0.6, 0.9):
            selected_histograms.append((centers, density))

    _, _, _, reference = histogram_distance(clipped, shifted)
    return means, jnp.asarray(distances), selected_histograms, reference


def fetch_oob_history(
    project_path: str, *, api_factory: Callable[[], Any] = wandb.Api
):
    run = api_factory().runs(project_path)[0]
    metrics = ["_step", "OOB_error", "training/out_of_bound_percentage"]
    return run.history(samples=1_000_000, keys=metrics).dropna(subset=metrics)


def create_density_plot(output_path: Path):
    gaussian, clipped, tanh = density_samples()
    fig, axis = plt.subplots(figsize=(10, 6))
    for samples, label, palette in (
        (gaussian, "Gaussian", "Blues"),
        (clipped, "Clipped Gaussian", "Oranges"),
        (tanh, "Tanh Gaussian", "Greens"),
    ):
        sns.kdeplot(
            np.asarray(samples),
            fill=True,
            alpha=0.5,
            label=label,
            color=sns.color_palette(palette, 1)[0],
            linewidth=2,
            ax=axis,
        )
    axis.set(xlabel="x", ylabel="Density", title="Probability density function", ylim=(0, 3))
    axis.legend(loc="upper left")
    apply_spine_styling(axis)
    save_publication_figure(fig, output_path)
    return fig


def create_effective_distance_plot(output_path: Path):
    means, distances, histograms, reference = effective_distance_data()
    fig, density_axis = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("Blues", len(histograms))
    for color, (centers, density) in zip(palette, histograms):
        density_axis.fill_between(centers, density, color=color, alpha=0.3)
        density_axis.plot(centers, density, color=color, linewidth=4)

    density_axis.set(
        xlabel=r"$\mu$",
        ylabel="Density",
        title=r"Evolution of effective KL as $\mu \to 1$",
        xlim=(0, 1),
    )
    density_axis.tick_params(axis="y", colors=palette[-1])
    density_axis.legend(
        handles=[
            Line2D([0], [0], color=color, linewidth=4, label=rf"$\mu = {mean}$")
            for color, mean in zip(palette, (0.0, 0.3, 0.6, 0.9))
        ],
        loc="upper left",
        bbox_to_anchor=(0, 0.85),
    )

    distance_axis = density_axis.twinx()
    distance_axis.plot(means, distances, marker="o", color="tab:orange")
    distance_axis.set_ylabel("True KL", color="tab:orange")
    distance_axis.tick_params(axis="y", colors="tab:orange")
    distance_axis.axhline(reference, color="tab:green", linestyle="--")
    distance_axis.text(
        means[len(means) // 2],
        reference * 1.01,
        r"Unbounded KL ($\delta$)",
        color="tab:green",
        ha="center",
        va="bottom",
    )
    apply_spine_styling(density_axis)
    fig.tight_layout()
    save_publication_figure(fig, output_path)
    return fig


def create_oob_plot(project_path: str, output_path: Path):
    history = fetch_oob_history(project_path)
    fig, error_axis = plt.subplots(figsize=(10, 6))
    error_axis.plot(
        history["_step"] / 1e6,
        history["OOB_error"],
        marker="o",
        color="tab:blue",
        label="Average OOB error",
    )
    error_axis.set(xlabel="Million steps", ylabel="OOB error")
    error_axis.tick_params(axis="y", labelcolor="tab:blue")

    percentage_axis = error_axis.twinx()
    percentage_axis.plot(
        history["_step"] / 1e6,
        history["training/out_of_bound_percentage"],
        marker="o",
        color="tab:orange",
        label="Percentage of OOB actions",
    )
    percentage_axis.set_ylabel("Percentage of OOB actions", color="tab:orange")
    percentage_axis.tick_params(axis="y", labelcolor="tab:orange")
    error_axis.set_title("Evolution of out of bounds actions")
    lines = error_axis.lines + percentage_axis.lines
    error_axis.legend(lines, [line.get_label() for line in lines], loc="upper left")
    apply_spine_styling(error_axis)
    fig.tight_layout()
    save_publication_figure(fig, output_path)
    return fig


def create_distribution_plots(project_path: str, output_dir: str):
    output_dir = Path(output_dir)
    with jax.experimental.enable_x64():
        return (
            create_density_plot(output_dir / "clipped_gaussian"),
            create_effective_distance_plot(output_dir / "histogram_combined"),
            create_oob_plot(project_path, output_dir / "error"),
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    create_distribution_plots(args.project_path, args.output_dir)


if __name__ == "__main__":
    main()

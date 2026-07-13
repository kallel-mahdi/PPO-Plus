"""Assemble the paper's component-ablation and gradient-diagnostic panels."""

import argparse
from collections.abc import Sequence

import matplotlib.pyplot as plt

from plots.ablation import generate_ablation_plot
from plots.diagnostics import generate_bias_plot, generate_cosine_plot
from plots.style import (
    ALGORITHM_COLORS,
    create_publication_ready_figure,
    create_shared_legend_from_algorithms,
    save_publication_figure,
)

ALGORITHM_ORDER = [
    "PPO+",
    "+ Min target",
    "- Off-policy data",
    "- LayerNorm",
    "- Bounded actions",
    "- Entropy",
]


def create_combined_plot(ablation_project_path, diagnostics_project_path, output_path):
    fig, axes = create_publication_ready_figure(figsize=(24, 6), nrows=1, ncols=3)
    panels = (
        (generate_ablation_plot, ablation_project_path, "A) Loss in policy return"),
        (generate_cosine_plot, diagnostics_project_path, "B) Quality of the policy gradient"),
        (generate_bias_plot, diagnostics_project_path, "C) Quality of the Q-estimator"),
    )
    shown = set()
    for axis, (plot, project_path, title) in zip(axes, panels):
        shown.update(plot(project_path, axis, ALGORITHM_COLORS, ALGORITHM_ORDER))
        axis.set_title(title, pad=20, fontweight="bold", color="#2C3E50")

    create_shared_legend_from_algorithms(
        fig,
        [name for name in ALGORITHM_ORDER if name in shown],
        ALGORITHM_COLORS,
        y_pos=1.08,
    )
    plt.subplots_adjust(top=0.85, left=0.06, right=0.94, bottom=0.12, wspace=0.25)
    save_publication_figure(fig, output_path)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-project-path", required=True)
    parser.add_argument("--diagnostics-project-path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    create_combined_plot(
        args.ablation_project_path,
        args.diagnostics_project_path,
        args.output,
    )


if __name__ == "__main__":
    main()

"""Small, figure-only helpers for resolving and reading W&B projects."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


def config_filters(config: Mapping[str, Any], *, base: Mapping[str, Any]) -> dict[str, Any]:
    """Build the exact server-side config filter used by the figure scripts."""
    filters = dict(base)
    filters.update({f"config.{key}": value for key, value in config.items()})
    return filters


def filter_runs_by_config(runs: Iterable[Any], config: Mapping[str, Any]) -> list[Any]:
    """Apply the figure scripts' exact client-side config matching."""
    return [
        run for run in runs if all(run.config.get(key) == value for key, value in config.items())
    ]


def mean_history_metric(run: Any, metric: str) -> float:
    """Return the NaN-skipping mean used by aggregate diagnostic figures."""
    history = run.history(keys=[metric], pandas=True)
    return history[metric].dropna().mean()


def run_single_project_plot(
    create_plot: Callable[[str, str], Any],
    description: str,
    argv: Sequence[str] | None = None,
) -> int:
    """Run the common command-line interface for one-project figures."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--project-path",
        required=True,
        help="W&B source as entity/project",
    )
    parser.add_argument("--output", required=True, help="Output path without an extension")
    args = parser.parse_args(argv)
    create_plot(args.project_path, args.output)
    return 0

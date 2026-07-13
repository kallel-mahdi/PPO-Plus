"""Run a paper experiment or diagnostic."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence

RUNNERS = {
    "ppo_plus": "ppo_plus.agent",
    "ppo": "paper_baselines.ppo",
    "trpo": "paper_baselines.trpo",
    "sac": "ppo_plus.sac",
    "diagnostics": "ppo_plus.diagnostics",
    "sweep": "ppo_plus.sweep",
}


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch the remaining arguments to the selected runner."""
    algorithm, *arguments = sys.argv[1:] if argv is None else argv
    os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    importlib.import_module(RUNNERS[algorithm]).main(arguments)


if __name__ == "__main__":
    main()

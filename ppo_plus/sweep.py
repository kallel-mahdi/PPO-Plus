"""Expand and launch paper experiment sweeps."""

from __future__ import annotations

import argparse
import ast
import itertools
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from ppo_plus.environments import get_max_steps_for_env

ALGORITHM_CONFIGS = {
    "ppo": {
        "learning_rate": 3e-4,
        "num_steps": 2048,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "num_minibatches": 32,
        "update_epochs": 10,
        "clip_coef": 0.15,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "hidden_dims": 64,
        "use_layer_norm": False,
        "normalize_reward": True,
        "normalize_observation": True,
    },
    "ppo_ours": {
        "learning_rate": 3e-4,
        "num_steps": 5000,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "num_minibatches": 20,
        "update_epochs": 10,
        "clip_coef": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "hidden_dims": 256,
        "use_layer_norm": True,
        "normalize_reward": True,
        "normalize_observation": True,
    },
    "ppo_plus": {
        "gamma": 0.99,
        "entropy_coeff": 0.5,
        "num_critics": 2,
        "hidden_dims": 256,
        "temperature": 1.0,
        "clipping_ratio": 0.25,
        "gae_lambda": 0.5,
        "buffer_size": 50_000,
        "policy_steps": 5_000,
        "num_epochs": 10,
        "use_layer_norm": True,
        "bound_actions": True,
    },
    "sac": {"gamma": 0.99, "entropy_coeff": 0.5, "buffer_size": 1_000_000},
    "trpo": {
        "learning_rate": 3e-4,
        "num_steps": 5120,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "num_minibatches": 32,
        "update_epochs": 10,
        "clip_coef": 0.2,
        "max_grad_norm": 0.5,
        "target_kl": 0.01,
        "anneal_lr": True,
        "norm_adv": True,
    },
}

DEFAULT_ENVS = [
    "Hopper-v5",
    "Walker2d-v5",
    "HalfCheetah-v5",
    "Ant-v5",
    "Humanoid-v5",
]


def create_parser() -> argparse.ArgumentParser:
    """Create the experiment-launcher command-line interface."""
    parser = argparse.ArgumentParser(description="Run RL experiments with multiple algorithms")

    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["ppo", "ppo_plus", "sac", "ppo_ours", "trpo"],
        required=True,
        help="Algorithm to run",
    )
    parser.add_argument("--project_name", type=str, default="PPO-Plus", help="WandB project name")
    parser.add_argument(
        "--num_seeds", type=int, default=5, help="Number of random seeds to generate"
    )
    parser.add_argument(
        "--base_seed", type=int, default=42, help="Base seed for random seed generation"
    )

    parser.add_argument(
        "--env_names", nargs="+", default=DEFAULT_ENVS, help="List of environment names"
    )
    parser.add_argument("--max_steps", type=int, default=None, help="Maximum training steps")

    parser.add_argument(
        "--sweep_params",
        type=str,
        nargs="+",
        default=[],
        help="Parameters to sweep (format: param_name:val1,val2,val3)",
    )

    return parser


def parse_sweep_params(sweep_params: list[str]) -> dict[str, list[Any]]:
    """Parse ``name:value1,value2`` sweep specifications."""
    sweep = {}
    for param in sweep_params:
        name, values = param.split(":")
        sweep[name] = [ast.literal_eval(value) for value in values.split(",")]
    return sweep


def generate_configs(
    algorithm: str,
    args: argparse.Namespace,
    sweep_params: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Generate the Cartesian product of seeds, tasks, and sweep values."""

    base_config = ALGORITHM_CONFIGS[algorithm]

    seeds = list(np.random.RandomState(args.base_seed).randint(0, 1e6, args.num_seeds))

    param_names = ["seed", "env_name", "project_name"]
    param_values = [seeds, args.env_names, [args.project_name]]
    if args.max_steps is not None and "max_steps" not in sweep_params:
        param_names.append("max_steps")
        param_values.append([args.max_steps])

    for param, value in base_config.items():
        if param not in sweep_params:
            param_names.append(param)
            param_values.append([value])

    for param, values in sweep_params.items():
        param_names.append(param)
        param_values.append(values)

    configs = []
    for combination in itertools.product(*param_values):
        config = dict(zip(param_names, combination))
        config.setdefault("max_steps", get_max_steps_for_env(config["env_name"]))
        configs.append(config)

    return configs


def build_command(
    algorithm: str,
    config: dict[str, Any],
) -> list[str]:
    """Build a subprocess argument vector for one experiment."""
    runner = "ppo" if algorithm == "ppo_ours" else algorithm
    command = [sys.executable, "run.py", runner]
    for param, value in config.items():
        if isinstance(value, bool):
            command.append(f"--{'' if value else 'no-'}{param}")
        else:
            command.extend([f"--{param}", str(value)])

    return command


def main(argv: Sequence[str] | None = None) -> None:
    """Expand and execute the requested experiment configurations."""
    parser = create_parser()
    args = parser.parse_args(argv)

    sweep_params = parse_sweep_params(args.sweep_params)
    configs = generate_configs(args.algorithm, args, sweep_params)

    print(f"Generated {len(configs)} experiment configurations")
    print(f"Algorithm: {args.algorithm}")
    print(f"Environments: {args.env_names}")
    print(f"Seeds: {args.num_seeds}")
    print(f"Sweep parameters: {sweep_params}")

    for config in configs:
        print(f"Executing: {config['env_name']}, seed={config['seed']}")
        subprocess.run(build_command(args.algorithm, config), check=True)


if __name__ == "__main__":
    main()

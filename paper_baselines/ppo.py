"""PPO baseline adapted from CleanRL for the PPO+ experiments."""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

from paper_baselines.common import layer_init
from ppo_plus.environments import get_max_steps_for_env, rollout_policy_ppo
from ppo_plus.tracking import setup_wandb

np.seterr(all="raise")


def create_parser() -> argparse.ArgumentParser:
    """Create the PPO baseline command-line interface."""
    parser = argparse.ArgumentParser(description="PPO Arguments")
    parser.set_defaults(algo_name="ppo")
    parser.add_argument("--seed", type=int, default=1, help="seed of the experiment")
    parser.add_argument(
        "--torch_deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic cuDNN operations",
    )
    parser.add_argument(
        "--cuda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA when it is available",
    )
    parser.add_argument(
        "--project_name", type=str, default="PPO-Plus", help="the wandb's project name"
    )
    parser.add_argument(
        "--env_name", type=str, default="Hopper-v5", help="the id of the environment"
    )
    parser.add_argument(
        "--max_steps", type=int, default=None, help="total timesteps of the experiments"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=3e-4, help="the learning rate of the optimizer"
    )
    parser.add_argument(
        "--num_envs", type=int, default=1, help="the number of parallel game environments"
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=5120,
        help="the number of steps to run in each environment per policy rollout",
    )
    parser.add_argument(
        "--anneal_lr",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Toggle learning rate annealing for policy and value networks",
    )
    parser.add_argument("--normalize_reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--normalize_observation", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--full_batch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gamma", type=float, default=0.99, help="the discount factor gamma")
    parser.add_argument(
        "--gae_lambda",
        type=float,
        default=0.95,
        help="the lambda for the general advantage estimation",
    )
    parser.add_argument(
        "--num_minibatches", type=int, default=32, help="the number of mini-batches"
    )
    parser.add_argument(
        "--update_epochs", type=int, default=10, help="the K epochs to update the policy"
    )
    parser.add_argument(
        "--norm_adv",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Toggles advantages normalization",
    )
    parser.add_argument(
        "--clip_coef", type=float, default=0.2, help="the surrogate clipping coefficient"
    )
    parser.add_argument(
        "--clip_vloss",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "Toggles whether or not to use a clipped loss for the value function, as per the paper."
        ),
    )
    parser.add_argument("--ent_coef", type=float, default=0.0, help="coefficient of the entropy")
    parser.add_argument(
        "--vf_coef", type=float, default=0.5, help="coefficient of the value function"
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=0.5,
        help="the maximum norm for the gradient clipping",
    )
    parser.add_argument(
        "--target_kl", type=float, default=None, help="the target KL divergence threshold"
    )
    parser.add_argument(
        "--hidden_dims", type=int, default=256, help="the hidden dimensions of the network"
    )
    parser.add_argument(
        "--use_layer_norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Toggle to use layer norm in the policy/value networks",
    )
    return parser


def make_env(
    env_name: str,
    gamma: float,
    *,
    normalize_observation: bool,
    normalize_reward: bool,
    evaluation: bool = False,
) -> Callable[[], gym.Env]:
    """Build one wrapped environment when called."""

    def thunk() -> gym.Env:
        env = gym.make(env_name, max_episode_steps=1_000)

        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.ClipAction(env)

        if normalize_observation:
            env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(
            env, lambda obs: np.clip(obs, -10, 10), env.observation_space
        )
        if normalize_reward and not evaluation:
            env = gym.wrappers.NormalizeReward(env, gamma=gamma)
            env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


class PPOAgent(nn.Module):
    """Gaussian actor and value network used by the PPO baseline."""

    def __init__(self, envs: Any, hidden_size: int, use_layer_norm: bool):
        super().__init__()
        input_dim = int(np.prod(envs.single_observation_space.shape))
        action_dim = int(np.prod(envs.single_action_space.shape))

        def norm_layer(dim):
            return nn.LayerNorm(dim) if use_layer_norm else nn.Identity()

        self.critic = nn.Sequential(
            layer_init(nn.Linear(input_dim, hidden_size)),
            norm_layer(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            norm_layer(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(input_dim, hidden_size)),
            norm_layer(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            norm_layer(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)

    def sample_actions(self, x: np.ndarray) -> np.ndarray:
        x = torch.Tensor(x).to(self.actor_logstd.device)
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        action = probs.sample()
        return action.cpu().detach().numpy()

    def deterministic_action(self, x: np.ndarray) -> np.ndarray:
        x = torch.Tensor(x).to(self.actor_logstd.device)
        action_mean = self.actor_mean(x)
        return action_mean.cpu().detach().numpy()


def train(args: argparse.Namespace) -> None:
    """Train the PPO baseline from a parsed configuration."""
    max_steps = get_max_steps_for_env(args.env_name) if args.max_steps is None else args.max_steps

    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = max_steps // args.batch_size
    wandb_run = setup_wandb(args.project_name, args.__dict__)

    # Seed all sources used by the PPO baseline.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_name,
                args.gamma,
                normalize_observation=args.normalize_observation,
                normalize_reward=args.normalize_reward,
            )
            for _ in range(args.num_envs)
        ]
    )

    eval_env = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_name,
                args.gamma,
                normalize_observation=args.normalize_observation,
                normalize_reward=args.normalize_reward,
                evaluation=True,
            )
            for _ in range(args.num_envs)
        ]
    )

    assert isinstance(envs.single_action_space, gym.spaces.Box), (
        "only continuous action space is supported"
    )

    log_interval = 20000
    unlogged_steps, total_steps = 0, 0
    agent = PPOAgent(envs, args.hidden_dims, args.use_layer_norm).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, betas=(0.0, 0.999))

    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(
        device
    )
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(
        device
    )
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    global_step = 0
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            learning_rate = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = learning_rate

        for step in range(args.num_steps):
            unlogged_steps += 1
            total_steps += 1
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = (
                torch.Tensor(next_obs).to(device),
                torch.Tensor(next_done).to(device),
            )

            if "episode" in infos:
                wandb_run.log(
                    {"training/episodic_return": infos["episode"]["r"]},
                    step=global_step,
                    commit=False,
                )

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            last_advantage = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    next_nonterminal = 1.0 - next_done
                    next_values = next_value
                else:
                    next_nonterminal = 1.0 - dones[t + 1]
                    next_values = values[t + 1]
                delta = rewards[t] + args.gamma * next_values * next_nonterminal - values[t]
                advantages[t] = last_advantage = (
                    delta + args.gamma * args.gae_lambda * next_nonterminal * last_advantage
                )
            returns = advantages + values

        flat_observations = obs.reshape((-1,) + envs.single_observation_space.shape)
        old_log_probs = logprobs.reshape(-1)
        flat_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)
        old_values = values.reshape(-1)

        indices = np.arange(args.batch_size)
        for _ in range(args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size

                if args.full_batch:
                    minibatch_indices = indices
                else:
                    minibatch_indices = indices[start:end]

                _, new_log_prob, entropy, new_value = agent.get_action_and_value(
                    flat_observations[minibatch_indices], flat_actions[minibatch_indices]
                )
                log_ratio = new_log_prob - old_log_probs[minibatch_indices]
                ratio = log_ratio.exp()
                wandb_run.log(
                    {"ratio": ratio.mean(), "min_ratio": ratio.min(), "max_ratio": ratio.max()},
                    step=global_step,
                    commit=False,
                )

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()

                minibatch_advantages = flat_advantages[minibatch_indices]
                if args.norm_adv:
                    minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                        minibatch_advantages.std() + 1e-8
                    )

                policy_loss_unclipped = -minibatch_advantages * ratio
                policy_loss_clipped = -minibatch_advantages * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                policy_loss = torch.max(policy_loss_unclipped, policy_loss_clipped).mean()

                new_value = new_value.view(-1)
                if args.clip_vloss:
                    value_loss_unclipped = (new_value - flat_returns[minibatch_indices]) ** 2
                    clipped_value = old_values[minibatch_indices] + torch.clamp(
                        new_value - old_values[minibatch_indices],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    value_loss_clipped = (clipped_value - flat_returns[minibatch_indices]) ** 2
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    value_loss = 0.5 * ((new_value - flat_returns[minibatch_indices]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = policy_loss - args.ent_coef * entropy_loss + value_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        if unlogged_steps >= log_interval:
            unlogged_steps = 0

            if args.normalize_observation:
                eval_env.envs[0].env.obs_rms = envs.envs[0].env.env.env.obs_rms

            undisc_policy_return = rollout_policy_ppo(agent, env=eval_env, num_rollouts=10)
            eval_metrics = {"undisc_policy_return": undisc_policy_return}

            eval_metrics = {f"evaluation/{k}": v for k, v in eval_metrics.items()}

            wandb_run.log(eval_metrics, step=total_steps, commit=True)

    envs.close()
    eval_env.close()
    wandb_run.finish()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse command-line arguments and train the PPO baseline."""
    train(create_parser().parse_args(argv))


if __name__ == "__main__":
    main()

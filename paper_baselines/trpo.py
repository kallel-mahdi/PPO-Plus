"""TRPO baseline adapted for the PPO+ experiments."""

from __future__ import annotations

import argparse
import copy
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.kl import kl_divergence
from torch.distributions.normal import Normal

from paper_baselines.common import layer_init
from ppo_plus.environments import get_max_steps_for_env, rollout_policy_ppo
from ppo_plus.tracking import setup_wandb


def create_parser() -> argparse.ArgumentParser:
    """Create the TRPO baseline command-line interface."""
    parser = argparse.ArgumentParser()
    parser.set_defaults(algo_name="trpo")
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
        "--env_name", type=str, default="Walker2d-v5", help="the id of the environment"
    )
    parser.add_argument(
        "--max_steps", type=int, default=None, help="total timesteps of the experiments"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,
        help="the learning rate of the critic optimizer",
    )
    parser.add_argument(
        "--num_envs", type=int, default=1, help="the number of parallel game environments"
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=2048,
        help="the number of steps to run in each environment per policy rollout",
    )
    parser.add_argument(
        "--anneal_lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Toggle learning rate annealing for policy and value networks",
    )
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
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Toggles advantages normalization",
    )
    parser.add_argument(
        "--clip_coef", type=float, default=0.2, help="the surrogate clipping coefficient"
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=0.5,
        help="the maximum norm for the gradient clipping",
    )
    parser.add_argument(
        "--target_kl", type=float, default=0.01, help="the target KL divergence threshold"
    )
    return parser


def make_env(
    env_name: str,
    gamma: float,
    *,
    evaluation: bool = False,
) -> Callable[[], gym.Env]:
    """Build one wrapped environment when called."""

    def thunk() -> gym.Env:
        env = gym.make(env_name, max_episode_steps=1_000)
        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(
            env, lambda obs: np.clip(obs, -10, 10), env.observation_space
        )
        if not evaluation:
            env = gym.wrappers.NormalizeReward(env, gamma=gamma)
            env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


def _fisher_vector_product(
    actor: nn.Module,
    observations: torch.Tensor,
    vector: torch.Tensor,
    cg_damping: float = 0.1,
) -> torch.Tensor:
    pi_new = actor(observations)
    with torch.no_grad():
        pi_old = actor(observations)
    kl = kl_divergence(pi_old, pi_new).mean()
    kl_grads = torch.autograd.grad(kl, tuple(actor.parameters()), create_graph=True)
    flat_kl_grad = torch.cat([grad.view(-1) for grad in kl_grads])
    kl_grad_p = (flat_kl_grad * vector).sum()
    kl_hessian_p = torch.autograd.grad(kl_grad_p, tuple(actor.parameters()))
    flat_kl_hessian_p = torch.cat([grad.contiguous().view(-1) for grad in kl_hessian_p])

    return flat_kl_hessian_p + cg_damping * vector


def conjugate_gradient(
    actor: nn.Module,
    observations: torch.Tensor,
    vector: torch.Tensor,
    cg_iters: int,
    cg_residual_tol: float = 1e-10,
) -> torch.Tensor:
    """Solve the TRPO Fisher system with matrix-vector products.

    The Fisher information matrix is never materialized. Its product with the
    current direction is computed by ``_fisher_vector_product``.
    """
    solution = torch.zeros_like(vector)
    residual = vector.clone()
    direction = vector.clone()
    residual_norm = torch.dot(residual, residual)
    for _ in range(cg_iters):
        fisher_product = _fisher_vector_product(actor, observations, direction)
        alpha = residual_norm / torch.dot(direction, fisher_product)
        solution += alpha * direction
        residual -= alpha * fisher_product
        new_residual_norm = torch.dot(residual, residual)
        beta = new_residual_norm / residual_norm
        direction = residual + beta * direction
        residual_norm = new_residual_norm
        if residual_norm < cg_residual_tol:
            break
    return solution


def update_model(model: nn.Module, new_params: torch.Tensor) -> None:
    """Copy one flat parameter vector into a model."""
    index = 0
    for params in model.parameters():
        params_length = len(params.view(-1))
        new_param = new_params[index : index + params_length]
        new_param = new_param.view(params.size())
        params.data.copy_(new_param)
        index += params_length


class TRPOActor(nn.Module):
    """Gaussian policy used by the TRPO baseline."""

    def __init__(self, envs: Any):
        super().__init__()
        hidden_size = 256
        input_dim = int(np.prod(envs.single_observation_space.shape))
        action_dim = int(np.prod(envs.single_action_space.shape))

        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(input_dim, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def get_action(self, x, action=None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1)

    def deterministic_action(self, x: np.ndarray) -> np.ndarray:
        device = next(self.parameters()).device
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
        action_mean = self.actor_mean(x)
        return action_mean.cpu().detach().numpy()

    def forward(self, x):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        return Normal(action_mean, action_std)


class TRPOCritic(nn.Module):
    """Value network used by the TRPO baseline."""

    def __init__(self, envs: Any):
        super().__init__()
        hidden_size = 256
        input_dim = int(np.prod(envs.single_observation_space.shape))

        self.critic = nn.Sequential(
            layer_init(nn.Linear(input_dim, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )

    def get_value(self, x):
        return self.critic(x)


def train(args: argparse.Namespace) -> None:
    """Train the TRPO baseline from a parsed configuration."""
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    max_steps = get_max_steps_for_env(args.env_name) if args.max_steps is None else args.max_steps

    wandb_run = setup_wandb(args.project_name, args.__dict__)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_name, args.gamma) for _ in range(args.num_envs)]
    )

    eval_env = gym.vector.SyncVectorEnv(
        [make_env(args.env_name, args.gamma, evaluation=True) for _ in range(args.num_envs)]
    )

    assert isinstance(envs.single_action_space, gym.spaces.Box), (
        "only continuous action space is supported"
    )

    actor = TRPOActor(envs).to(device)
    critic = TRPOCritic(envs).to(device)
    optimizer_critic = optim.Adam(critic.parameters(), lr=args.learning_rate, eps=1e-5)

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
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    num_updates = max_steps // args.batch_size
    log_interval = 20_000
    unlogged_steps, total_steps = 0, 0

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            learning_rate = frac * args.learning_rate
            optimizer_critic.param_groups[0]["lr"] = learning_rate

        for step in range(args.num_steps):
            unlogged_steps += 1
            total_steps += 1
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _ = actor.get_action(next_obs)
                values[step] = critic.get_value(next_obs).flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

            if "episode" in infos:
                wandb_run.log(
                    {"training/episodic_return": infos["episode"]["r"]},
                    step=global_step,
                    commit=False,
                )

        with torch.no_grad():
            next_value = critic.get_value(next_obs).reshape(1, -1)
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
        clip_fractions = []
        line_search_fractions = []
        for _ in range(args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                minibatch_indices = indices[start:end]

                _, new_log_prob, _ = actor.get_action(
                    flat_observations[minibatch_indices], flat_actions[minibatch_indices]
                )
                new_value = critic.get_value(flat_observations[minibatch_indices])
                log_ratio = new_log_prob - old_log_probs[minibatch_indices]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-log_ratio).mean()
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fractions.append(
                        ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    )

                minibatch_advantages = flat_advantages[minibatch_indices]
                if args.norm_adv:
                    minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                        minibatch_advantages.std() + 1e-8
                    )

                new_value = new_value.view(-1)
                value_loss = 0.5 * ((new_value - flat_returns[minibatch_indices]) ** 2).mean()
                optimizer_critic.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                optimizer_critic.step()

                policy_loss = (minibatch_advantages * ratio).mean()
                actor.zero_grad()
                policy_gradients = torch.autograd.grad(policy_loss, tuple(actor.parameters()))
                flat_policy_gradient = torch.cat(
                    [gradient.view(-1) for gradient in policy_gradients]
                )
                step_direction = conjugate_gradient(
                    actor,
                    flat_observations[minibatch_indices],
                    flat_policy_gradient,
                    cg_iters=10,
                )
                step_size = torch.sqrt(
                    2
                    * args.target_kl
                    / (
                        torch.dot(
                            step_direction,
                            _fisher_vector_product(
                                actor,
                                flat_observations[minibatch_indices],
                                step_direction,
                            ),
                        )
                        + 1e-8
                    )
                )
                step_direction *= step_size

                old_actor = copy.deepcopy(actor)
                params = torch.cat([param.view(-1) for param in actor.parameters()])
                fraction = 1.0
                for _ in range(10):
                    new_params = params + fraction * step_direction
                    update_model(actor, new_params)
                    _, new_log_prob, _ = actor.get_action(
                        flat_observations[minibatch_indices],
                        flat_actions[minibatch_indices],
                    )
                    log_ratio = new_log_prob - old_log_probs[minibatch_indices]
                    ratio = log_ratio.exp()
                    new_policy_loss = (advantages[minibatch_indices] * ratio).mean()
                    loss_improve = new_policy_loss - policy_loss
                    kl = kl_divergence(
                        old_actor(flat_observations[minibatch_indices]),
                        actor(flat_observations[minibatch_indices]),
                    ).mean()
                    if kl < args.target_kl and loss_improve > 0:
                        break
                    fraction *= 0.5
                else:
                    update_model(actor, params)
                    fraction = 0.0
                line_search_fractions.append(fraction)

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = old_values.cpu().numpy(), flat_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        wandb_run.log(
            {
                "charts/critic_learning_rate": optimizer_critic.param_groups[0]["lr"],
                "charts/actor_learning_rate": np.mean(line_search_fractions),
                "losses/value_loss": value_loss.item(),
                "losses/policy_loss": policy_loss.item(),
                "losses/old_approx_kl": old_approx_kl.item(),
                "losses/approx_kl": approx_kl.item(),
                "losses/clipfrac": np.mean(clip_fractions),
                "losses/explained_variance": explained_var,
                "charts/SPS": int(global_step / (time.time() - start_time)),
            },
            step=global_step,
            commit=False,
        )

        if unlogged_steps >= log_interval:
            unlogged_steps = 0

            eval_env.envs[0].env.obs_rms = envs.envs[0].env.env.env.obs_rms
            undisc_policy_return = rollout_policy_ppo(actor, env=eval_env, num_rollouts=10)

            eval_metrics = {"undisc_policy_return": undisc_policy_return}
            eval_metrics = {f"evaluation/{k}": v for k, v in eval_metrics.items()}

            wandb_run.log(eval_metrics, step=total_steps, commit=True)

    envs.close()
    eval_env.close()
    wandb_run.finish()


def main(argv: Sequence[str] | None = None) -> None:
    """Parse command-line arguments and train the TRPO baseline."""
    train(create_parser().parse_args(argv))


if __name__ == "__main__":
    main()

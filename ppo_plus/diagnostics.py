"""Critic-bias and policy-gradient diagnostics for PPO+."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import tqdm
from flax.training.train_state import TrainState

from ppo_plus.agent import (
    PPOPlusAgent,
    PPOPlusConfig,
    create_learner,
)
from ppo_plus.agent import (
    create_parser as create_ppo_parser,
)
from ppo_plus.environments import create_environments, rollout_policy
from ppo_plus.kernels import policy_objective
from ppo_plus.replay import ReplayBuffer
from ppo_plus.tracking import setup_wandb

DIAGNOSTIC_SAMPLE_POOL_BATCHES = 2_000
DIAGNOSTIC_INTERVAL = 20_000
REFERENCE_TRANSITIONS = 100_000


class BatchData(NamedTuple):
    """Transition arrays consumed by the diagnostic functions."""

    observations: jnp.ndarray
    actions: jnp.ndarray
    rewards: jnp.ndarray
    next_observations: jnp.ndarray
    masks: jnp.ndarray
    log_probs: jnp.ndarray
    pre_actions: jnp.ndarray
    truncateds: jnp.ndarray


def create_experimental_agents(
    base_config: PPOPlusConfig,
    example_transition: dict[str, Any],
) -> dict[str, PPOPlusAgent]:
    """Create the five PPO+ variants used by the diagnostics."""
    configs = {
        "no_layernorm": replace(base_config, use_layer_norm=False),
        "min_target": replace(base_config, min_target=True),
        "on_policy_only": base_config,
        "off_policy_control": base_config,
        "reference": base_config,
    }

    return {
        name: create_learner(
            config=config,
            observations=example_transition["observations"][None],
            actions=example_transition["actions"][None],
        )
        for name, config in configs.items()
    }


def train_fresh_critic_ppo(
    batch_data: BatchData,
    agent_state: PPOPlusAgent,
    seed: int = 42,
    sample_pool_batches: int = 50_000,
) -> TrainState:
    """Train a fresh critic from scratch."""
    fresh_config = replace(agent_state.config, seed=seed)

    fresh_agent = create_learner(
        config=fresh_config,
        observations=batch_data.observations[:1],
        actions=batch_data.actions[:1],
    )

    transitions = {
        "observations": batch_data.observations,
        "actions": batch_data.actions,
        "rewards": batch_data.rewards,
        "next_observations": batch_data.next_observations,
        "masks": batch_data.masks,
    }

    return fresh_agent.update_critics_seq(
        transitions,
        sample_pool_batches=sample_pool_batches,
    ).critic


def compute_ppo_actor_gradient(
    agent: PPOPlusAgent, batch_data: BatchData, advantages: jnp.ndarray
) -> jnp.ndarray:
    """Compute PPO actor gradient using advantages."""

    def actor_loss_fn(actor_params):
        distribution = agent.actor.apply_fn({"params": actor_params}, batch_data.observations)
        actor_loss, _ = policy_objective(
            distribution.log_prob(batch_data.pre_actions),
            batch_data.pre_actions,
            batch_data.log_probs,
            batch_data.masks,
            advantages,
            agent.config.clipping_ratio,
            tanh_squash_actions=agent.config.tanh_squash_actions,
        )
        return actor_loss

    grads = jax.grad(actor_loss_fn)(agent.actor.params)
    flat_grads, _ = jax.flatten_util.ravel_pytree(grads)
    return flat_grads


def compute_advantages_with_critic(
    agent: PPOPlusAgent, critic: TrainState, batch_data: BatchData
) -> jnp.ndarray:
    """Compute advantages using a specific critic."""
    q_values = critic.apply_fn(
        {"params": critic.params}, batch_data.observations, batch_data.actions
    ).mean(axis=0)

    sample_keys = jax.random.split(jax.random.PRNGKey(0), 10)

    @partial(jax.vmap, in_axes=(None, 0))
    def evaluate_v(obs, key):
        sampled_actions, log_probs, _ = agent.sample_actions(obs, seed=key)
        sampled_q_values = critic.apply_fn({"params": critic.params}, obs, sampled_actions)
        return jnp.mean(sampled_q_values, axis=0), log_probs

    value_samples, log_prob_samples = evaluate_v(batch_data.observations, sample_keys)
    values = jnp.mean(value_samples, axis=0)
    sampled_log_probs = jnp.mean(log_prob_samples, axis=0)

    temperature = agent.temp.apply_fn({"params": agent.temp.params})
    advantages = (q_values - temperature * batch_data.log_probs) - (
        values - temperature * sampled_log_probs
    )

    return advantages.reshape(-1)


def cosine_similarity(first: jnp.ndarray, second: jnp.ndarray) -> float:
    """Compute cosine similarity between two flattened gradients."""
    first_norm = jnp.linalg.norm(first)
    second_norm = jnp.linalg.norm(second)
    similarity = (
        jnp.dot(first, second) / (first_norm * second_norm)
        if min(first_norm, second_norm) > 1e-8
        else 0.0
    )
    return float(similarity)


def compute_q_bias_metrics(
    agent_q_values: dict[str, jnp.ndarray], reference_q_values: jnp.ndarray
) -> dict[str, float]:
    """Compute Q-function bias metrics against the reference critic."""
    bias_metrics = {}

    for agent_name, q_values in agent_q_values.items():
        if agent_name == "reference":
            continue

        bias = q_values - reference_q_values

        relative_bias = float(jnp.mean(bias / (jnp.abs(reference_q_values) + 1e-8)))
        bias_metrics[f"train/q_relative_bias_{agent_name}"] = relative_bias

    return bias_metrics


def evaluate_experimental_agents_gradients(
    experimental_agents: dict[str, PPOPlusAgent],
    actor_buffer: Any,
    replay_buffer: Any,
    reference_buffer: Any,
    step_num: int,
) -> tuple[dict[str, PPOPlusAgent], dict[str, float], dict[str, float]]:
    """Evaluate gradient alignment and critic bias for all variants."""

    def buffer_to_batch_data(buffer):
        data = buffer.get_all()
        return BatchData(**jax.tree.map(jax.device_put, data))

    actor_data = buffer_to_batch_data(actor_buffer)
    replay_data = buffer_to_batch_data(replay_buffer)
    reference_data = buffer_to_batch_data(reference_buffer)

    agent_gradients = {}
    training_data = {
        "no_layernorm": replay_data,
        "min_target": replay_data,
        "on_policy_only": actor_data,
        "off_policy_control": replay_data,
        "reference": reference_data,
    }
    gradient_data = {name: actor_data for name in experimental_agents}
    gradient_data["reference"] = reference_data

    for variant_index, (agent_name, agent) in enumerate(experimental_agents.items()):
        trained_critic = train_fresh_critic_ppo(
            training_data[agent_name],
            agent,
            step_num + variant_index,
            DIAGNOSTIC_SAMPLE_POOL_BATCHES,
        )
        updated_agent = agent.replace(critic=trained_critic)
        data = gradient_data[agent_name]
        advantages = compute_advantages_with_critic(updated_agent, trained_critic, data)
        agent_gradients[agent_name] = compute_ppo_actor_gradient(updated_agent, data, advantages)
        experimental_agents[agent_name] = updated_agent

    agent_q_values = {
        agent_name: agent.critic.apply_fn(
            {"params": agent.critic.params},
            actor_data.observations,
            actor_data.actions,
        ).mean(axis=0)
        for agent_name, agent in experimental_agents.items()
    }

    gradient_metrics = compute_cosines(agent_gradients)
    bias_metrics = compute_q_bias_metrics(agent_q_values, agent_q_values["reference"])

    return experimental_agents, gradient_metrics, bias_metrics


def compute_cosines(agent_gradients: dict[str, jnp.ndarray]) -> dict[str, float]:
    """Compute alignment with the reference-policy gradient."""
    return {
        "train/cosine_true_normal": cosine_similarity(
            agent_gradients["off_policy_control"], agent_gradients["reference"]
        ),
        "train/cosine_true_min": cosine_similarity(
            agent_gradients["min_target"], agent_gradients["reference"]
        ),
        "train/cosine_true_on": cosine_similarity(
            agent_gradients["on_policy_only"], agent_gradients["reference"]
        ),
        "train/cosine_true_no": cosine_similarity(
            agent_gradients["no_layernorm"], agent_gradients["reference"]
        ),
    }


def create_parser() -> argparse.ArgumentParser:
    parser = create_ppo_parser()
    parser.set_defaults(
        env_name="Ant-v5",
        max_steps=500_000,
        entropy_coeff=1.0,
        temperature=0.0,
    )
    return parser


def train(args: argparse.Namespace) -> None:
    run = setup_wandb(args.project_name, vars(args))
    env, eval_env = create_environments(args.env_name)
    replay_capacity = args.policy_steps if args.on_policy_data else args.buffer_size

    example_transition = {
        "observations": env.observation_space.sample(),
        "actions": env.action_space.sample(),
        "rewards": 0.0,
        "masks": 1.0,
        "truncateds": 0.0,
        "next_observations": env.observation_space.sample(),
        "pre_actions": env.action_space.sample(),
        "log_probs": 0.0,
    }
    replay_buffer = ReplayBuffer.create(example_transition, size=replay_capacity)
    actor_buffer = ReplayBuffer.create(example_transition, size=args.policy_steps)
    reference_buffer = ReplayBuffer.create(example_transition, size=REFERENCE_TRANSITIONS)

    config = PPOPlusConfig.from_args(args)
    agent = create_learner(
        config,
        example_transition["observations"][None],
        example_transition["actions"][None],
    )
    experimental_agents = create_experimental_agents(config, example_transition)
    exploration_rng = jax.random.PRNGKey(args.seed)
    environment_steps = steps_since_evaluation = 0

    with tqdm.tqdm(total=args.max_steps) as progress:
        while environment_steps < args.max_steps:
            exploration_rng, rollout_rng = jax.random.split(exploration_rng)
            if args.on_policy_data:
                replay_buffer.reset()
            policy_return, undiscounted_return, num_steps = rollout_policy(
                agent,
                env,
                rollout_rng,
                discount=args.gamma,
                max_steps=args.policy_steps,
                reset_seed=args.seed if environment_steps == 0 else None,
                replay_buffer=replay_buffer,
                actor_buffer=actor_buffer,
            )
            environment_steps += num_steps
            steps_since_evaluation += num_steps
            progress.update(num_steps)
            critic_transitions = replay_buffer.get_all()
            actor_transitions = actor_buffer.get_all()

            for _ in range(args.num_epochs):
                agent = agent.update_critics_seq(critic_transitions)

            if environment_steps % DIAGNOSTIC_INTERVAL == 0:
                exploration_rng, reference_rng = jax.random.split(exploration_rng)
                rollout_policy(
                    agent,
                    env,
                    reference_rng,
                    discount=args.gamma,
                    max_steps=REFERENCE_TRANSITIONS,
                    reset_seed=args.seed + environment_steps,
                    replay_buffer=reference_buffer,
                )
                experimental_agents = {
                    name: experimental_agent.replace(actor=agent.actor)
                    for name, experimental_agent in experimental_agents.items()
                }
                experimental_agents, gradients, biases = evaluate_experimental_agents_gradients(
                    experimental_agents,
                    actor_buffer,
                    replay_buffer,
                    reference_buffer,
                    environment_steps,
                )
                run.log(gradients, step=environment_steps)
                run.log(biases, step=environment_steps)

            for _ in range(args.num_epochs):
                agent, actor_info = agent.update_actor_seq(actor_transitions)

            training = {f"training/{key}": value for key, value in actor_info.items()}
            training["training/undisc_return"] = undiscounted_return
            run.log(training, step=environment_steps, commit=False)
            run.log(
                {"exploration/disc_return": policy_return},
                step=environment_steps,
                commit=False,
            )

            if steps_since_evaluation >= DIAGNOSTIC_INTERVAL:
                policy_return, undiscounted_return, _ = rollout_policy(
                    agent,
                    eval_env,
                    exploration_rng,
                    discount=args.gamma,
                    max_rollouts=10,
                    reset_seed=args.seed + 1,
                    eval=True,
                )
                evaluation = {
                    "evaluation/policy_return": policy_return,
                    "evaluation/undisc_policy_return": undiscounted_return,
                }
                print(evaluation)
                run.log(evaluation, step=environment_steps, commit=True)
                steps_since_evaluation = 0

    env.close()
    eval_env.close()
    run.finish()


def main(argv: Sequence[str] | None = None) -> None:
    args = create_parser().parse_args(argv)
    np.random.seed(args.seed)
    train(args)

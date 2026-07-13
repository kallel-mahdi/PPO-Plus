"""SAC learner state and update equations."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm
from flax.training.train_state import TrainState

from ppo_plus.environments import create_environments, get_max_steps_for_env, rollout_policy
from ppo_plus.networks import OriginalCritic, Policy, ensemblize
from ppo_plus.replay import ReplayBuffer
from ppo_plus.tracking import setup_wandb

Batch = dict[str, object]


def _apply(state: TrainState, *args, params=None, **kwargs):
    parameters = state.params if params is None else params
    return state.apply_fn({"params": parameters}, *args, **kwargs)


def _apply_loss(state: TrainState, loss_fn):
    gradients, metrics = jax.grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=gradients), metrics


def _target_update(model: TrainState, target: TrainState, tau: float) -> TrainState:
    parameters = jax.tree.map(
        lambda current, old: current * tau + old * (1 - tau),
        model.params,
        target.params,
    )
    return target.replace(params=parameters)


class Temperature(nn.Module):
    """Scalar entropy temperature represented in log space."""

    initial_temperature: float = 1.0

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        log_temp = self.param(
            "log_temp", init_fn=lambda key: jnp.full((), jnp.log(self.initial_temperature))
        )
        return jnp.exp(log_temp)


class SACAgent(flax.struct.PyTreeNode):
    """Immutable SAC learner state and update operations."""

    rng: jax.Array
    critic: TrainState
    target_critic: TrainState
    actor: TrainState
    temp: TrainState
    config: dict = flax.struct.field(pytree_node=False)

    @jax.jit
    def update(self, batch: Batch) -> tuple[SACAgent, dict[str, jax.Array]]:
        """Apply one critic, actor, and temperature update."""
        new_rng, current_key, next_key = jax.random.split(self.rng, 3)

        def critic_loss_fn(critic_params):
            next_distribution = _apply(self.actor, batch["next_observations"])
            next_actions, next_log_probs = next_distribution.sample_and_log_prob(seed=next_key)

            next_q1, next_q2 = _apply(
                self.target_critic,
                batch["next_observations"],
                next_actions,
            )
            next_q = jnp.minimum(next_q1, next_q2)
            target_q = batch["rewards"] + self.config["discount"] * batch["masks"] * next_q

            target_q = target_q - self.config["discount"] * batch[
                "masks"
            ] * next_log_probs * _apply(self.temp)

            q1, q2 = _apply(
                self.critic,
                batch["observations"],
                batch["actions"],
                params=critic_params,
            )
            critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()

            return critic_loss, {
                "critic_loss": critic_loss,
                "q1": q1.mean(),
            }

        def actor_loss_fn(actor_params):
            distribution = _apply(self.actor, batch["observations"], params=actor_params)
            actions, log_probs = distribution.sample_and_log_prob(seed=current_key)

            q1, q2 = _apply(self.critic, batch["observations"], actions)
            q = jnp.minimum(q1, q2)

            actor_loss = (log_probs * _apply(self.temp) - q).mean()
            return actor_loss, {
                "actor_loss": actor_loss,
                "entropy": -1 * log_probs.mean(),
            }

        def temp_loss_fn(temp_params, entropy, target_entropy):
            temperature = _apply(self.temp, params=temp_params)
            temp_loss = (temperature * (entropy - target_entropy)).mean()
            return temp_loss, {
                "temp_loss": temp_loss,
                "temperature": temperature,
            }

        new_critic, critic_info = _apply_loss(self.critic, critic_loss_fn)
        new_target_critic = _target_update(
            self.critic, self.target_critic, self.config["target_update_rate"]
        )
        new_actor, actor_info = _apply_loss(self.actor, actor_loss_fn)

        new_temp, temp_info = _apply_loss(
            self.temp,
            lambda params: temp_loss_fn(
                params,
                actor_info["entropy"],
                self.config["target_entropy"],
            ),
        )

        return self.replace(
            rng=new_rng,
            critic=new_critic,
            target_critic=new_target_critic,
            actor=new_actor,
            temp=new_temp,
        ), {**critic_info, **actor_info, **temp_info}

    @jax.jit
    def sample_actions(
        self,
        observations: np.ndarray,
        seed: jax.Array,
        temperature: float = 1.0,
    ) -> jnp.ndarray:
        """Sample actions from the current policy."""
        return _apply(self.actor, observations, temperature=temperature).sample(seed=seed)

    @jax.jit
    def deterministic_action(
        self,
        observations: np.ndarray,
    ) -> jnp.ndarray:
        """Return the zero-temperature policy action."""
        seed = jax.random.PRNGKey(0)
        distribution = _apply(self.actor, observations, temperature=0.0)
        actions, _ = distribution.sample_and_log_prob(seed=seed)
        return actions


def create_learner(
    seed: int,
    observations: jnp.ndarray,
    actions: jnp.ndarray,
    discount: float = 0.99,
    entropy_coeff: float = 0.5,
) -> SACAgent:
    """Create a SAC learner from example observations and actions."""
    rng = jax.random.PRNGKey(seed)
    rng, actor_key, critic_key = jax.random.split(rng, 3)

    action_dim = actions.shape[-1]
    actor_def = Policy(
        (256, 256),
        action_dim=action_dim,
        use_layer_norm=False,
        activations=nn.relu,
        tanh_squash_distribution=True,
        final_fc_init_scale=1.0,
    )

    actor_params = actor_def.init(actor_key, observations)["params"]
    actor = TrainState.create(
        apply_fn=actor_def.apply,
        params=actor_params,
        tx=optax.adam(learning_rate=3e-4),
    ).replace(step=1)

    critic_def = ensemblize(OriginalCritic, num_qs=2)(
        (256, 256),
        use_layer_norm=False,
        activations=nn.relu,
    )
    critic_params = critic_def.init(critic_key, observations, actions)["params"]
    critic = TrainState.create(
        apply_fn=critic_def.apply,
        params=critic_params,
        tx=optax.adam(learning_rate=3e-4),
    ).replace(step=1)
    target_critic = critic.replace(tx=None, opt_state=None)

    temp_def = Temperature()
    temp_params = temp_def.init(rng)["params"]
    temp = TrainState.create(
        apply_fn=temp_def.apply,
        params=temp_params,
        tx=optax.adam(learning_rate=3e-4),
    ).replace(step=1)

    config = flax.core.FrozenDict(
        {
            "discount": discount,
            "target_update_rate": 0.005,
            "target_entropy": -entropy_coeff * action_dim,
        }
    )

    return SACAgent(
        rng, critic=critic, target_critic=target_critic, actor=actor, temp=temp, config=config
    )


def _flatten(values: Mapping[str, Any], parent: str = "") -> dict[str, Any]:
    items = []
    for name, value in values.items():
        name = f"{parent}.{name}" if parent else name
        if isinstance(value, Mapping):
            items.extend(_flatten(value, name).items())
        else:
            items.append((name, value))
    return dict(items)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.set_defaults(algo_name="sac")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--project_name", type=str, default="PPO-Plus")
    parser.add_argument("--env_name", type=str, default="Walker2d-v5")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy_coeff", type=float, default=0.5)
    parser.add_argument("--buffer_size", type=int, default=1_000_000)
    parser.add_argument("--max_steps", type=int, default=None)
    return parser


def train(args: argparse.Namespace) -> None:
    batch_size, start_steps = 256, 10_000
    log_interval, eval_interval = 20_000, 10_000
    run = setup_wandb(args.project_name, vars(args))
    env, eval_env = create_environments(args.env_name)
    max_steps = get_max_steps_for_env(args.env_name) if args.max_steps is None else args.max_steps

    example_transition = {
        "observations": env.observation_space.sample(),
        "actions": env.action_space.sample(),
        "rewards": 0.0,
        "masks": 1.0,
        "next_observations": env.observation_space.sample(),
    }
    replay_buffer = ReplayBuffer.create(example_transition, size=args.buffer_size)
    agent = create_learner(
        args.seed,
        example_transition["observations"][None],
        example_transition["actions"][None],
        discount=args.gamma,
        entropy_coeff=args.entropy_coeff,
    )

    exploration_metrics = {}
    observation, info = env.reset(seed=args.seed)
    exploration_rng = jax.random.PRNGKey(args.seed)

    for step in tqdm.tqdm(range(1, max_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if step < start_steps:
            action = env.action_space.sample()
        else:
            exploration_rng, action_rng = jax.random.split(exploration_rng)
            action = agent.sample_actions(observation, seed=action_rng)

        next_observation, reward, terminated, truncated, info = env.step(action)
        replay_buffer.add_transition(
            {
                "observations": observation,
                "actions": action,
                "rewards": reward,
                "masks": float(not terminated),
                "next_observations": next_observation,
            }
        )
        observation = next_observation

        if terminated or truncated:
            exploration_metrics = {
                f"exploration/{key}": value for key, value in _flatten(info).items()
            }
            observation, info = env.reset()

        if replay_buffer.size < start_steps:
            continue

        agent, update_info = agent.update(replay_buffer.sample(batch_size))
        if step % log_interval == 0:
            run.log({f"training/{key}": value for key, value in update_info.items()}, step=step)
            run.log(exploration_metrics, step=step)
            exploration_metrics = {}

        if step % eval_interval == 0:
            policy_return, undiscounted_return, _ = rollout_policy(
                agent,
                eval_env,
                exploration_rng,
                discount=agent.config["discount"],
                max_rollouts=10,
                reset_seed=args.seed + 1,
                eval=True,
            )
            evaluation = {
                "evaluation/policy_return": policy_return,
                "evaluation/undisc_policy_return": undiscounted_return,
            }
            print(evaluation)
            run.log(evaluation, step=step, commit=True)

    env.close()
    eval_env.close()
    run.finish()


def main(argv: Sequence[str] | None = None) -> None:
    args = create_parser().parse_args(argv)
    np.random.seed(args.seed)
    train(args)

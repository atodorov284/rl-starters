"""
Single-file PQN implementation for MuJoCo Playground environments.

Structure:
1. Models and train state
2. Config and environment builders
3. Optimizer and state creation
4. Train and evaluation function builders
5. Experiment runner and Hydra entrypoint
"""

import time
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, NamedTuple

import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from flax import struct
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_starters.utils import (
    ClipAction,
    LogVecWrapper,
    NormalizeVecObservation,
    NormalizeVecReward,
    PlaygroundVecGymnaxWrapper,
)


def split_actor_critic_obs(obs: Any) -> tuple[jax.Array, jax.Array]:
    if isinstance(obs, dict):
        return obs["actor"], obs["critic"]
    return obs, obs


def make_dummy_observation(
    actor_obs_shape: tuple[int, ...],
    critic_obs_shape: tuple[int, ...],
) -> Any:
    return {
        "actor": jnp.zeros((1, *actor_obs_shape), dtype=jnp.float32),
        "critic": jnp.zeros((1, *critic_obs_shape), dtype=jnp.float32),
    }


def find_obs_norm_state(env_state: Any) -> Any:
    current_state = env_state
    while current_state is not None:
        if all(
            hasattr(current_state, attr)
            for attr in ("actor_mean", "actor_var", "critic_mean", "critic_var")
        ):
            return current_state
        current_state = getattr(current_state, "env_state", None)
    return None


def normalize_observation(obs: Any, env_state: Any) -> Any:
    obs_norm_state = find_obs_norm_state(env_state)
    if obs_norm_state is None:
        return obs

    actor_obs, critic_obs = split_actor_critic_obs(obs)
    return {
        "actor": (actor_obs - obs_norm_state.actor_mean)
        / jnp.sqrt(obs_norm_state.actor_var + 1e-8),
        "critic": (critic_obs - obs_norm_state.critic_mean)
        / jnp.sqrt(obs_norm_state.critic_var + 1e-8),
    }


def smooth_l1_loss(prediction: jax.Array, target: jax.Array, beta: float = 1.0):
    diff = prediction - target
    abs_diff = jnp.abs(diff)
    return jnp.where(
        abs_diff < beta,
        0.5 * jnp.square(diff) / beta,
        abs_diff - 0.5 * beta,
    )


def get_activation(name: str):
    if name == "relu":
        return nn.relu
    if name == "tanh":
        return nn.tanh
    raise ValueError(f"Unsupported activation: {name}")


class Actor(nn.Module):
    action_dim: int
    action_scale: jax.Array
    action_bias: jax.Array
    hidden_sizes: tuple[int, ...]
    activation: str = "relu"
    init_scale: float = 1.0

    @nn.compact
    def __call__(self, obs: Any):
        actor_obs, _ = split_actor_critic_obs(obs)
        activation_fn = get_activation(self.activation)

        x = actor_obs
        for hidden_size in self.hidden_sizes:
            x = nn.Dense(
                hidden_size,
                kernel_init=orthogonal(self.init_scale),
                bias_init=constant(0.0),
            )(x)
            x = nn.LayerNorm(epsilon=1e-6)(x)
            x = activation_fn(x)

        x = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(self.init_scale),
            bias_init=constant(0.0),
        )(x)
        x = nn.tanh(x)
        return x * self.action_scale + self.action_bias


class Critic(nn.Module):
    hidden_sizes: tuple[int, ...]
    activation: str = "relu"
    init_scale: float = 1.0

    @nn.compact
    def __call__(self, obs: Any, action: jax.Array):
        _, critic_obs = split_actor_critic_obs(obs)
        activation_fn = get_activation(self.activation)

        x = jnp.concatenate([critic_obs, action], axis=-1)
        for hidden_size in self.hidden_sizes:
            x = nn.Dense(
                hidden_size,
                kernel_init=orthogonal(self.init_scale),
                bias_init=constant(0.0),
            )(x)
            x = nn.LayerNorm(epsilon=1e-6)(x)
            x = activation_fn(x)

        x = nn.Dense(
            1,
            kernel_init=orthogonal(self.init_scale),
            bias_init=constant(0.0),
        )(x)
        return jnp.squeeze(x, axis=-1)


class Transition(NamedTuple):
    done: jnp.ndarray
    original_action: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    noise: jnp.ndarray
    obs: Any
    info: Any


class MinibatchMetrics(NamedTuple):
    total_loss: jnp.ndarray
    critic_loss: jnp.ndarray
    actor_loss: jnp.ndarray
    value_loss: jnp.ndarray
    q_mean: jnp.ndarray
    critic_value_diff: jnp.ndarray
    policy_value: jnp.ndarray
    actor_penalty_loss: jnp.ndarray
    actor_penalty_ratio: jnp.ndarray
    actor_penalty_diff: jnp.ndarray
    critic_grad_norm: jnp.ndarray
    actor_grad_norm: jnp.ndarray


class CustomTrainState(TrainState):
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


@struct.dataclass
class LearnerState:
    actor: CustomTrainState
    critic: CustomTrainState


@dataclass(frozen=True)
class EnvContext:
    train_env: Any
    eval_env: Any
    env_params: Any
    actor_obs_shape: tuple[int, ...]
    critic_obs_shape: tuple[int, ...]
    action_dim: int
    action_scale: jax.Array
    action_bias: jax.Array
    test_num_steps: int


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    config["TOTAL_TIMESTEPS"] = int(config["TOTAL_TIMESTEPS"])
    config["NUM_ENVS"] = int(config["NUM_ENVS"])
    config["NUM_STEPS"] = int(config["NUM_STEPS"])
    config["NUM_EPOCHS"] = int(config["NUM_EPOCHS"])
    config["NUM_MINIBATCHES"] = int(config["NUM_MINIBATCHES"])
    config["NUM_CRITICS"] = int(config["NUM_CRITICS"])
    config["NUM_SEEDS"] = int(config["NUM_SEEDS"])
    config["SEED"] = int(config["SEED"])
    config["ACTOR_UPDATE_FREQ"] = int(config["ACTOR_UPDATE_FREQ"])
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_STEPS"] * config["NUM_ENVS"] // config["NUM_MINIBATCHES"]
    )
    config["LR_DECAY_UPDATES"] = max(
        1,
        int(config["NUM_UPDATES"] * float(config.get("LR_DECAY", 1.0))),
    )
    config["NOISE_DECAY_UPDATES"] = max(
        1,
        int(config["NUM_UPDATES"] * float(config.get("NOISE_DECAY", 1.0))),
    )
    config["ACTOR_HIDDEN_SIZES"] = tuple(config["ACTOR_HIDDEN_SIZES"])
    config["CRITIC_HIDDEN_SIZES"] = tuple(config["CRITIC_HIDDEN_SIZES"])

    assert config["NUM_UPDATES"] > 0, "TOTAL_TIMESTEPS is too small for the batch setup"
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config[
        "NUM_MINIBATCHES"
    ] == 0, "NUM_MINIBATCHES must divide NUM_STEPS * NUM_ENVS"
    assert (
        config.get("NORM_TYPE", "layer_norm") == "layer_norm"
    ), "Only layer_norm is supported in pqn_mujoco_playground"
    assert not config.get(
        "NORM_INPUT", False
    ), "NORM_INPUT is not supported in pqn_mujoco_playground"
    assert config.get(
        "USE_QLAMBDA", True
    ), "pqn_mujoco_playground requires USE_QLAMBDA=True"

    if config.get("TEST_NUM_ENVS") is None:
        config["TEST_NUM_ENVS"] = config["NUM_ENVS"]
    else:
        config["TEST_NUM_ENVS"] = int(config["TEST_NUM_ENVS"])
    if config.get("TEST_NUM_STEPS") is not None:
        config["TEST_NUM_STEPS"] = int(config["TEST_NUM_STEPS"])
    return config


def get_box_shape(space: Any) -> tuple[int, ...]:
    return tuple(int(dim) for dim in space.shape)


def make_env(config: dict[str, Any]) -> EnvContext:
    env_kwargs = config.get("ENV_KWARGS") or {}
    unsupported_env_kwargs = set(env_kwargs) - {"config_overrides", "custom_command"}
    assert not unsupported_env_kwargs, (
        "Unsupported MuJoCo Playground ENV_KWARGS: "
        f"{sorted(unsupported_env_kwargs)}"
    )
    config_overrides = env_kwargs.get("config_overrides")
    custom_command = env_kwargs.get("custom_command")
    base_env = PlaygroundVecGymnaxWrapper(
        config["ENV_NAME"],
        config_overrides=config_overrides,
        custom_command=custom_command,
    )
    action_space = base_env.action_space(None)

    train_env = base_env
    train_env = ClipAction(train_env, low=action_space.low, high=action_space.high)
    train_env = LogVecWrapper(train_env)
    if config.get("NORMALIZE_OBS", False):
        train_env = NormalizeVecObservation(train_env)
    if config.get("NORMALIZE_REWARD", False):
        train_env = NormalizeVecReward(train_env, config["GAMMA"])

    eval_env = PlaygroundVecGymnaxWrapper(
        config["ENV_NAME"],
        config_overrides=config_overrides,
        custom_command=custom_command,
    )
    eval_env = ClipAction(eval_env, low=action_space.low, high=action_space.high)
    eval_env = LogVecWrapper(eval_env)

    action_low = jnp.asarray(action_space.low, dtype=jnp.float32)
    action_high = jnp.asarray(action_space.high, dtype=jnp.float32)
    action_scale = (action_high - action_low) / 2.0
    action_bias = (action_high + action_low) / 2.0
    observation_space = base_env.observation_space(None)

    return EnvContext(
        train_env=train_env,
        eval_env=eval_env,
        env_params=None,
        actor_obs_shape=get_box_shape(observation_space["actor"]),
        critic_obs_shape=get_box_shape(observation_space["critic"]),
        action_dim=int(base_env.action_space(None).shape[0]),
        action_scale=action_scale,
        action_bias=action_bias,
        test_num_steps=int(config["TEST_NUM_STEPS"] or base_env.episode_length),
    )


def make_optimizer(config: dict[str, Any]):
    decay_steps = max(
        1,
        int(
            config["LR_DECAY_UPDATES"]
            * config["NUM_MINIBATCHES"]
            * config["NUM_EPOCHS"]
        ),
    )
    lr_scheduler = optax.linear_schedule(
        init_value=config["LR_START"],
        end_value=float(config["LR_END"]),
        transition_steps=decay_steps,
    )
    learning_rate = (
        lr_scheduler if config.get("ANNEAL_LR", False) else config["LR_START"]
    )
    tx = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.radam(learning_rate=learning_rate),
    )
    return tx, lr_scheduler


def make_train_state(
    config: dict[str, Any],
    actor: Actor,
    critic: Critic,
    actor_obs_shape: tuple[int, ...],
    critic_obs_shape: tuple[int, ...],
    action_dim: int,
    rng: jax.Array,
) -> LearnerState:
    actor_rng, critic_rng = jax.random.split(rng)
    dummy_obs = make_dummy_observation(
        actor_obs_shape,
        critic_obs_shape,
    )
    dummy_action = jnp.zeros((1, action_dim), dtype=jnp.float32)

    actor_variables = actor.init(actor_rng, dummy_obs)
    critic_rngs = jax.random.split(critic_rng, config["NUM_CRITICS"])
    critic_variables = jax.vmap(critic.init, in_axes=(0, None, None))(
        critic_rngs,
        dummy_obs,
        dummy_action,
    )

    tx, _ = make_optimizer(config)
    actor_state = CustomTrainState.create(
        apply_fn=actor.apply,
        params=actor_variables["params"],
        tx=tx,
    )
    critic_state = CustomTrainState.create(
        apply_fn=critic.apply,
        params=critic_variables["params"],
        tx=tx,
    )
    return LearnerState(actor=actor_state, critic=critic_state)


def safe_mean(value_sum: jax.Array, count: jax.Array) -> jax.Array:
    return jnp.where(count > 0, value_sum / count, 0.0)


def summarize_episode_metrics(
    infos: dict[str, jax.Array],
    n_envs: int,
) -> dict[str, jax.Array]:
    completed = infos["returned_episode"].astype(jnp.float32)
    done_count = completed.sum()
    returns = safe_mean(
        (infos["returned_episode_returns"] * completed).sum(), done_count
    )
    lengths = safe_mean(
        (infos["returned_episode_lengths"] * completed).sum(), done_count
    )
    return {
        "returned_episode_returns": returns,
        "returned_episode_lengths": lengths,
        "done_episodes": done_count / n_envs,
    }


def make_train(
    config: dict[str, Any],
    env_context: EnvContext,
    actor: Actor,
    critic: Critic,
):
    env = env_context.train_env
    env_params = env_context.env_params
    _, lr_scheduler = make_optimizer(config)
    noise_scheduler = optax.linear_schedule(
        init_value=config["NOISE_START"],
        end_value=config["NOISE_FINISH"],
        transition_steps=config["NOISE_DECAY_UPDATES"],
    )

    def current_lr(grad_steps: int) -> jax.Array:
        if config.get("ANNEAL_LR", False):
            return lr_scheduler(grad_steps)
        return jnp.asarray(config["LR_START"], dtype=jnp.float32)

    def reset_env(rng, n_envs):
        return env.reset(jax.random.split(rng, n_envs), env_params)

    def step_env(rng, env_state, action, n_envs):
        return env.step(jax.random.split(rng, n_envs), env_state, action, env_params)

    def apply_actor(actor_params, obs):
        return actor.apply({"params": actor_params}, obs)

    def apply_critic(critic_params, obs, action):
        return critic.apply({"params": critic_params}, obs, action)

    def ensemble_values(critic_params, obs, action):
        values = jax.vmap(apply_critic, in_axes=(0, None, None))(
            critic_params,
            obs,
            action,
        )
        return values, values.mean(axis=0)

    def act(learner_state, obs, rng, noise_std):
        action = apply_actor(learner_state.actor.params, obs)
        original_action = action
        rng, noise_rng = jax.random.split(rng)
        noise = (
            jax.random.normal(noise_rng, action.shape)
            * noise_std
            * env_context.action_scale
        )
        noisy_action = env.clip_action(action + noise)
        _, value = ensemble_values(learner_state.critic.params, obs, noisy_action)
        return original_action, noisy_action, value, noise

    def init_exploration(rng):
        return reset_env(rng, config["NUM_ENVS"])

    def train_update(train_state: LearnerState, expl_state, rng):
        def _step_env(carry, _):
            learner_state, env_state, last_obs, step_rng = carry
            step_rng, action_rng, env_rng = jax.random.split(step_rng, 3)
            noise_std = noise_scheduler(learner_state.actor.n_updates)
            original_action, action, value, noise = act(
                learner_state,
                last_obs,
                action_rng,
                noise_std,
            )
            next_obs, next_env_state, reward, done, info = step_env(
                env_rng,
                env_state,
                action,
                config["NUM_ENVS"],
            )
            transition = Transition(
                done=done,
                original_action=original_action,
                action=action,
                value=value,
                reward=reward,
                noise=noise,
                obs=last_obs,
                info=info,
            )
            return (learner_state, next_env_state, next_obs, step_rng), transition

        last_obs, env_state = expl_state
        rng, rollout_rng = jax.random.split(rng)
        (_, env_state, last_obs, _), traj_batch = jax.lax.scan(
            _step_env,
            (train_state, env_state, last_obs, rollout_rng),
            None,
            config["NUM_STEPS"],
        )

        rng, bootstrap_rng = jax.random.split(rng)
        noise_std = noise_scheduler(train_state.actor.n_updates)
        _, last_action, last_value, _ = act(
            train_state,
            last_obs,
            bootstrap_rng,
            noise_std,
        )
        del last_action

        last_value = last_value * (1.0 - traj_batch.done[-1])
        lambda_returns = traj_batch.reward[-1] + config["GAMMA"] * last_value

        def _get_target(carry, transition):
            current_lambda_returns, next_q = carry
            target_bootstrap = (
                transition.reward + config["GAMMA"] * (1.0 - transition.done) * next_q
            )
            delta = current_lambda_returns - next_q
            current_lambda_returns = (
                target_bootstrap + config["GAMMA"] * config["LAMBDA"] * delta
            )
            current_lambda_returns = (
                (1.0 - transition.done) * current_lambda_returns
                + transition.done * transition.reward
            )
            next_q = transition.value
            return (current_lambda_returns, next_q), current_lambda_returns

        _, targets = jax.lax.scan(
            _get_target,
            (lambda_returns, last_value),
            jax.tree_util.tree_map(lambda value: value[:-1], traj_batch),
            reverse=True,
        )
        targets = jnp.concatenate([targets, lambda_returns[None, ...]], axis=0)

        def _update_epoch(carry, _):
            learner_state, epoch_rng = carry
            epoch_rng, shuffle_rng = jax.random.split(epoch_rng)
            batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
            permutation = jax.random.permutation(shuffle_rng, batch_size)

            batch = (traj_batch, targets)
            batch = jax.tree_util.tree_map(
                lambda value: value.reshape((batch_size,) + value.shape[2:]),
                batch,
            )
            batch = jax.tree_util.tree_map(
                lambda value: jnp.take(value, permutation, axis=0),
                batch,
            )
            minibatches = jax.tree_util.tree_map(
                lambda value: value.reshape(
                    (config["NUM_MINIBATCHES"], config["MINIBATCH_SIZE"])
                    + value.shape[1:]
                ),
                batch,
            )

            def _update_minibatch(inner_state: LearnerState, batch_info):
                minibatch, minibatch_targets = batch_info

                def _critic_loss_fn(critic_params):
                    values = jax.vmap(apply_critic, in_axes=(0, None, None))(
                        critic_params,
                        minibatch.obs,
                        minibatch.action,
                    )
                    value_losses = jax.vmap(smooth_l1_loss, in_axes=(0, None))(
                        values,
                        minibatch_targets,
                    )
                    loss = value_losses.mean(axis=-1).sum()
                    metrics = {
                        "value_loss": value_losses.mean(),
                        "q_mean": values.mean(),
                        "critic_value_diff": jnp.abs(values - minibatch.value).mean(),
                    }
                    return loss, metrics

                (critic_loss, critic_metrics), critic_grads = jax.value_and_grad(
                    _critic_loss_fn, has_aux=True
                )(inner_state.critic.params)
                critic_state = inner_state.critic.apply_gradients(grads=critic_grads)
                critic_state = critic_state.replace(
                    grad_steps=inner_state.critic.grad_steps + 1
                )

                def _actor_loss_fn(actor_params):
                    new_action = apply_actor(actor_params, minibatch.obs)
                    values = jax.vmap(apply_critic, in_axes=(0, None, None))(
                        critic_state.params,
                        minibatch.obs,
                        new_action,
                    )
                    policy_value = values.mean(axis=0)

                    normalized_scale = jnp.maximum(env_context.action_scale, 1e-6)
                    action_diff = jnp.abs(
                        (new_action - minibatch.original_action) / normalized_scale
                    ).mean(axis=-1)
                    penalty_loss = smooth_l1_loss(
                        new_action, minibatch.original_action
                    ).mean(axis=-1)
                    penalty = jnp.where(
                        action_diff < config["THRESHOLD"],
                        0.0,
                        config["PENALTY_COEFF"] * penalty_loss,
                    )
                    actor_loss = jnp.mean(-policy_value + penalty)
                    metrics = {
                        "policy_value": policy_value.mean(),
                        "actor_penalty_loss": penalty_loss.mean(),
                        "actor_penalty_ratio": (
                            action_diff > config["THRESHOLD"]
                        ).mean(),
                        "actor_penalty_diff": action_diff.mean(),
                    }
                    return actor_loss, metrics

                should_update_actor = (
                    (critic_state.grad_steps % config["ACTOR_UPDATE_FREQ"]) == 0
                )

                def _do_actor_update(_):
                    (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(
                        _actor_loss_fn, has_aux=True
                    )(inner_state.actor.params)
                    actor_state = inner_state.actor.apply_gradients(grads=actor_grads)
                    actor_state = actor_state.replace(
                        grad_steps=inner_state.actor.grad_steps + 1
                    )
                    actor_grad_norm = optax.global_norm(actor_grads)
                    return actor_state, actor_loss, actor_grad_norm, actor_metrics

                def _skip_actor_update(_):
                    zero = jnp.asarray(0.0, dtype=jnp.float32)
                    return (
                        inner_state.actor,
                        zero,
                        zero,
                        {
                            "policy_value": zero,
                            "actor_penalty_loss": zero,
                            "actor_penalty_ratio": zero,
                            "actor_penalty_diff": zero,
                        },
                    )

                actor_state, actor_loss, actor_grad_norm, actor_metrics = jax.lax.cond(
                    should_update_actor,
                    _do_actor_update,
                    _skip_actor_update,
                    operand=None,
                )

                next_state = LearnerState(actor=actor_state, critic=critic_state)
                minibatch_metrics = MinibatchMetrics(
                    total_loss=critic_loss + actor_loss,
                    critic_loss=critic_loss,
                    actor_loss=actor_loss,
                    value_loss=critic_metrics["value_loss"],
                    q_mean=critic_metrics["q_mean"],
                    critic_value_diff=critic_metrics["critic_value_diff"],
                    policy_value=actor_metrics["policy_value"],
                    actor_penalty_loss=actor_metrics["actor_penalty_loss"],
                    actor_penalty_ratio=actor_metrics["actor_penalty_ratio"],
                    actor_penalty_diff=actor_metrics["actor_penalty_diff"],
                    critic_grad_norm=optax.global_norm(critic_grads),
                    actor_grad_norm=actor_grad_norm,
                )
                return next_state, minibatch_metrics

            learner_state, metrics = jax.lax.scan(
                _update_minibatch,
                learner_state,
                minibatches,
            )
            return (learner_state, epoch_rng), metrics

        rng, update_rng = jax.random.split(rng)
        (train_state, _), metric_tensors = jax.lax.scan(
            _update_epoch,
            (train_state, update_rng),
            None,
            config["NUM_EPOCHS"],
        )

        timesteps = train_state.actor.timesteps + config["NUM_STEPS"] * config["NUM_ENVS"]
        n_updates = train_state.actor.n_updates + 1
        train_state = LearnerState(
            actor=train_state.actor.replace(timesteps=timesteps, n_updates=n_updates),
            critic=train_state.critic.replace(timesteps=timesteps, n_updates=n_updates),
        )

        env_metrics = summarize_episode_metrics(traj_batch.info, config["NUM_ENVS"])
        env_metrics.update(
            {
                "env_step": train_state.actor.timesteps,
                "update_step": train_state.actor.n_updates,
            }
        )
        algo_metrics = {
            "loss": metric_tensors.total_loss.mean(),
            "critic_loss": metric_tensors.critic_loss.mean(),
            "actor_loss": metric_tensors.actor_loss.mean(),
            "value_loss": metric_tensors.value_loss.mean(),
            "q_mean": metric_tensors.q_mean.mean(),
            "critic_value_diff": metric_tensors.critic_value_diff.mean(),
            "policy_value": metric_tensors.policy_value.mean(),
            "actor_penalty_loss": metric_tensors.actor_penalty_loss.mean(),
            "actor_penalty_ratio": metric_tensors.actor_penalty_ratio.mean(),
            "actor_penalty_diff": metric_tensors.actor_penalty_diff.mean(),
            "actor_grad_norm": metric_tensors.actor_grad_norm.mean(),
            "critic_grad_norm": metric_tensors.critic_grad_norm.mean(),
            "actor_grad_steps": train_state.actor.grad_steps,
            "critic_grad_steps": train_state.critic.grad_steps,
            "noise": noise_scheduler(train_state.actor.n_updates),
            "actor_lr": current_lr(train_state.actor.grad_steps),
            "critic_lr": current_lr(train_state.critic.grad_steps),
        }
        return (
            train_state,
            (last_obs, env_state),
            rng,
            {
                "env": env_metrics,
                "algo": algo_metrics,
            },
        )

    return init_exploration, train_update


def make_evaluator(
    config: dict[str, Any],
    env_context: EnvContext,
    actor: Actor,
):
    env = env_context.eval_env
    env_params = env_context.env_params

    def reset_env(rng, n_envs):
        return env.reset(jax.random.split(rng, n_envs), env_params)

    def step_env(rng, env_state, action, n_envs):
        return env.step(jax.random.split(rng, n_envs), env_state, action, env_params)

    def evaluate(train_state: LearnerState, train_env_state, rng):
        rng, reset_rng = jax.random.split(rng)
        raw_obs, env_state = reset_env(reset_rng, config["TEST_NUM_ENVS"])
        eval_obs = normalize_observation(raw_obs, train_env_state)
        returns = {
            "running_returns": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_lengths": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_done": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=bool),
        }

        def _eval_step(carry, _):
            current_obs, eval_env_state, eval_rng, eval_returns = carry
            eval_rng, env_rng = jax.random.split(eval_rng)
            action = actor.apply({"params": train_state.actor.params}, current_obs)
            next_raw_obs, next_env_state, reward, done, _ = step_env(
                env_rng,
                eval_env_state,
                action,
                config["TEST_NUM_ENVS"],
            )
            next_obs = normalize_observation(next_raw_obs, train_env_state)
            eval_returns["running_returns"] = jnp.where(
                ~eval_returns["running_done"],
                eval_returns["running_returns"] + reward,
                eval_returns["running_returns"],
            )
            eval_returns["running_lengths"] = jnp.where(
                ~eval_returns["running_done"],
                eval_returns["running_lengths"] + 1.0,
                eval_returns["running_lengths"],
            )
            eval_returns["running_done"] = eval_returns["running_done"] | done.astype(
                bool
            )
            return (next_obs, next_env_state, eval_rng, eval_returns), None

        (_, _, _, returns), _ = jax.lax.scan(
            _eval_step,
            (eval_obs, env_state, rng, returns),
            None,
            env_context.test_num_steps,
        )

        done_count = jnp.maximum(1.0, returns["running_done"].sum())
        return {
            "returned_episode_returns": returns["running_returns"].sum() / done_count,
            "returned_episode_lengths": returns["running_lengths"].sum() / done_count,
            "done_episodes": returns["running_done"].sum() / config["TEST_NUM_ENVS"],
        }

    return evaluate


def to_python_metrics(
    metrics: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    return jax.tree_util.tree_map(lambda value: float(np.asarray(value)), metrics)


def flatten_metric_groups(groups: dict[str, dict[str, float]]) -> dict[str, float]:
    flat_metrics = {}
    for group_name, group_metrics in groups.items():
        for metric_name, metric_value in group_metrics.items():
            flat_metrics[f"{group_name}/{metric_name}"] = metric_value
    return flat_metrics


def make_wandb_run_name(config: dict[str, Any]) -> str:
    return f"{config['ALG_NAME']}_{config['ENV_NAME']}"


def single_run(config: dict[str, Any]):
    config = prepare_config(config)
    env_context = make_env(config)
    actor = Actor(
        action_dim=env_context.action_dim,
        action_scale=env_context.action_scale,
        action_bias=env_context.action_bias,
        hidden_sizes=config["ACTOR_HIDDEN_SIZES"],
        activation=config.get("ACTIVATION", "relu"),
        init_scale=config.get("ACTOR_INIT_SCALE", 1.0),
    )
    critic = Critic(
        hidden_sizes=config["CRITIC_HIDDEN_SIZES"],
        activation=config.get("ACTIVATION", "relu"),
        init_scale=config.get("CRITIC_INIT_SCALE", 1.0),
    )
    init_exploration, train_update = make_train(config, env_context, actor, critic)
    evaluator = make_evaluator(config, env_context, actor)

    init_exploration = jax.jit(init_exploration)
    train_update = jax.jit(train_update)
    evaluator = jax.jit(evaluator)

    wandb.init(
        entity=config["ENTITY"] or None,
        project=config["PROJECT"],
        group=config.get("WANDB_GROUP") or None,
        name=make_wandb_run_name(config),
        tags=[
            config["ALG_NAME"].upper(),
            config["ENV_NAME"].upper(),
            "MUJOCO_PLAYGROUND",
        ],
        config=config,
        mode=config["WANDB_MODE"],
    )
    wandb.define_metric("env/*", step_metric="env/env_step")
    wandb.define_metric("algo/*", step_metric="env/env_step")
    wandb.define_metric("eval/*", step_metric="env/env_step")

    eval_interval_updates = max(1, int(config["NUM_UPDATES"] * config["TEST_INTERVAL"]))
    total_t0 = time.time()

    for seed_idx in range(config["NUM_SEEDS"]):
        seed = int(config["SEED"]) + seed_idx
        rng = jax.random.PRNGKey(seed)

        rng, train_state_rng = jax.random.split(rng)
        train_state = make_train_state(
            config,
            actor,
            critic,
            env_context.actor_obs_shape,
            env_context.critic_obs_shape,
            env_context.action_dim,
            train_state_rng,
        )

        rng, exploration_rng = jax.random.split(rng)
        expl_state = jax.block_until_ready(init_exploration(exploration_rng))

        last_log_time = None
        seed_t0 = time.time()

        for update_idx in range(1, config["NUM_UPDATES"] + 1):
            rng, train_rng = jax.random.split(rng)
            train_state, expl_state, rng, train_metrics = jax.block_until_ready(
                train_update(train_state, expl_state, train_rng)
            )
            train_metrics = to_python_metrics(train_metrics)

            now = time.time()
            train_metrics["env"]["walltime"] = now - seed_t0
            if last_log_time is None:
                train_metrics["env"]["sps"] = 0.0
            else:
                elapsed = max(now - last_log_time, 1e-8)
                train_metrics["env"]["sps"] = (
                    config["NUM_ENVS"] * config["NUM_STEPS"] / elapsed
                )
            last_log_time = now

            log_step = int(train_metrics["env"]["env_step"])
            wandb_train_metrics = flatten_metric_groups(train_metrics)
            if config["WANDB_MODE"] != "disabled":
                wandb.log(wandb_train_metrics, step=log_step)

            should_eval = config.get("TEST_DURING_TRAINING", True) and (
                update_idx % eval_interval_updates == 0
                or update_idx == config["NUM_UPDATES"]
            )
            if should_eval:
                rng, eval_rng = jax.random.split(rng)
                eval_metrics = jax.block_until_ready(
                    evaluator(train_state, expl_state[1], eval_rng)
                )
                eval_metrics = jax.tree_util.tree_map(
                    lambda value: float(np.asarray(value)),
                    eval_metrics,
                )
                wandb_eval_metrics = {
                    f"eval/{key}": value for key, value in eval_metrics.items()
                }
                if config["WANDB_MODE"] != "disabled":
                    wandb.log(wandb_eval_metrics, step=log_step)

                print(
                    f"[Seed {seed}] Update {update_idx}/{config['NUM_UPDATES']}: "
                    f"train_return={train_metrics['env']['returned_episode_returns']:.3f}, "
                    f"eval_return={eval_metrics['returned_episode_returns']:.3f}"
                )

    print(f"Total runtime: {time.time() - total_t0:.2f}s")
    wandb.finish()


@hydra.main(
    version_base=None,
    config_path="../../configs/mujoco_playground",
    config_name="mjc_locomotion",
)
def main(config):
    config = OmegaConf.to_container(config, resolve=True)
    print("Config:\n", OmegaConf.to_yaml(OmegaConf.create(config)))
    single_run(config)


if __name__ == "__main__":
    main()

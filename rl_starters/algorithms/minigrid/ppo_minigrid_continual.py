"""
Single-file PPO implementation for continual Navix Minigrid learning.

Structure:
1. Models and train state
2. Config and environment builders
3. Optimizer and state creation
4. Train and evaluation function builders
5. Experiment runner and Hydra entrypoint
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import distrax
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import navix as nx
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb

if __package__ is None or __package__ == "":
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from rl_starters.utils import FlattenObservationWrapper, LogWrapper, NavixGymnaxWrapper


def get_activation(name: str):
    if name == "relu":
        return nn.relu
    if name == "tanh":
        return nn.tanh
    if name == "swish":
        return nn.swish
    raise ValueError(f"Unsupported activation: {name}")


def get_observation_fn(name: str):
    observation_fns = {
        "symbolic_first_person": nx.observations.symbolic_first_person,
        "categorical_first_person": nx.observations.categorical_first_person,
        "rgb_first_person": nx.observations.rgb_first_person,
        "symbolic": nx.observations.symbolic,
        "rgb": nx.observations.rgb,
    }
    if name not in observation_fns:
        supported = ", ".join(sorted(observation_fns))
        raise ValueError(
            f"Unsupported observation mode: {name}. Supported modes: {supported}"
        )
    return observation_fns[name]


class ActorCritic(nn.Module):
    action_dim: int
    hidden_size: int = 64
    num_layers: int = 2
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        activation_fn = get_activation(self.activation)

        actor_hidden = x
        for _ in range(self.num_layers):
            actor_hidden = nn.Dense(
                self.hidden_size,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(actor_hidden)
            actor_hidden = activation_fn(actor_hidden)
        logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor_hidden)

        critic_hidden = x
        for _ in range(self.num_layers):
            critic_hidden = nn.Dense(
                self.hidden_size,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(critic_hidden)
            critic_hidden = activation_fn(critic_hidden)
        value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic_hidden)

        return distrax.Categorical(logits=logits), jnp.squeeze(value, axis=-1)


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: Any


class CustomTrainState(TrainState):
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


@dataclass(frozen=True)
class TaskSpec:
    name: str
    env_kwargs: dict[str, Any]


@dataclass(frozen=True)
class EnvContext:
    task_name: str
    env: Any
    env_params: Any
    base_obs_shape: tuple[int, ...]
    obs_shape: tuple[int, ...]
    action_dim: int
    test_num_steps: int


@dataclass(frozen=True)
class TaskRunner:
    task_spec: TaskSpec
    env_context: EnvContext
    init_exploration: Any
    train_update: Any
    evaluator: Any


def normalize_task_specs(tasks: list[Any]) -> list[TaskSpec]:
    task_specs = []
    for task in tasks:
        if isinstance(task, str):
            task_specs.append(TaskSpec(name=task, env_kwargs={}))
            continue
        if not isinstance(task, dict) or "name" not in task:
            raise ValueError(
                "Each task must be either a string env name or a dict with a `name` key."
            )
        task_specs.append(
            TaskSpec(
                name=task["name"],
                env_kwargs=dict(task.get("env_kwargs", {})),
            )
        )
    if not task_specs:
        raise ValueError("TASKS must contain at least one task.")
    return task_specs


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)

    task_specs = normalize_task_specs(config["TASKS"])
    config["TASKS"] = [
        {"name": task_spec.name, "env_kwargs": task_spec.env_kwargs}
        for task_spec in task_specs
    ]
    config["TASK_NAMES"] = [task_spec.name for task_spec in task_specs]
    config["NUM_TASKS"] = len(task_specs)

    config["TOTAL_TIMESTEPS_PER_TASK"] = int(config["TOTAL_TIMESTEPS_PER_TASK"])
    config["TOTAL_TIMESTEPS"] = config["TOTAL_TIMESTEPS_PER_TASK"] * config["NUM_TASKS"]
    config["TOTAL_TIMESTEPS_DECAY"] = int(
        config.get("TOTAL_TIMESTEPS_DECAY") or config["TOTAL_TIMESTEPS"]
    )
    config["NUM_UPDATES_PER_TASK"] = (
        config["TOTAL_TIMESTEPS_PER_TASK"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["NUM_UPDATES_DECAY"] = (
        config["TOTAL_TIMESTEPS_DECAY"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_STEPS"] * config["NUM_ENVS"] // config["NUM_MINIBATCHES"]
    )

    assert config["NUM_UPDATES_PER_TASK"] > 0, (
        "TOTAL_TIMESTEPS_PER_TASK is too small for the batch setup"
    )
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config[
        "NUM_MINIBATCHES"
    ] == 0, "NUM_MINIBATCHES must divide NUM_STEPS * NUM_ENVS"

    if config.get("TEST_NUM_ENVS") is None:
        config["TEST_NUM_ENVS"] = config["NUM_ENVS"]

    config["OBS_RADIUS"] = int(config.get("OBS_RADIUS", 3))
    config["ENV_KWARGS"] = dict(config.get("ENV_KWARGS", {}))
    config["PASS_TASK_ID"] = bool(config.get("PASS_TASK_ID", False))
    config["OBSERVATION_MODE"] = config.get("OBSERVATION_MODE", "symbolic_first_person")
    return config


def get_augmented_obs_shape(
    base_obs_shape: tuple[int, ...],
    config: dict[str, Any],
) -> tuple[int, ...]:
    if not config["PASS_TASK_ID"]:
        return base_obs_shape
    assert len(base_obs_shape) == 1, "Task IDs currently require flattened 1D inputs"
    return (base_obs_shape[0] + config["NUM_TASKS"],)


def augment_observation(
    obs: jax.Array,
    task_index: int,
    config: dict[str, Any],
) -> jax.Array:
    obs = obs.astype(jnp.float32)
    if not config["PASS_TASK_ID"]:
        return obs
    task_vector = jax.nn.one_hot(
        task_index,
        config["NUM_TASKS"],
        dtype=obs.dtype,
    )
    task_features = jnp.broadcast_to(
        task_vector,
        obs.shape[:-1] + (config["NUM_TASKS"],),
    )
    return jnp.concatenate([obs, task_features], axis=-1)


def make_env(task_spec: TaskSpec, config: dict[str, Any]) -> EnvContext:
    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs.update(task_spec.env_kwargs)
    env_kwargs["observation_fn"] = get_observation_fn(config["OBSERVATION_MODE"])

    base_env = NavixGymnaxWrapper(task_spec.name, env_kwargs)
    env = FlattenObservationWrapper(base_env)
    env = LogWrapper(env)

    base_obs_shape = tuple(env.observation_space(None).shape)
    test_num_steps = config.get("TEST_NUM_STEPS")
    default_test_steps = 100 if base_env.max_steps is None else base_env.max_steps

    return EnvContext(
        task_name=task_spec.name,
        env=env,
        env_params=None,
        base_obs_shape=base_obs_shape,
        obs_shape=get_augmented_obs_shape(base_obs_shape, config),
        action_dim=env.action_space(None).n,
        test_num_steps=int(
            default_test_steps if test_num_steps is None else test_num_steps
        ),
    )


def build_task_contexts(
    config: dict[str, Any],
) -> tuple[list[TaskSpec], list[EnvContext]]:
    nx.observations.set_radius(config["OBS_RADIUS"])
    task_specs = normalize_task_specs(config["TASKS"])
    env_contexts = [make_env(task_spec, config) for task_spec in task_specs]

    reference_obs_shape = env_contexts[0].base_obs_shape
    reference_action_dim = env_contexts[0].action_dim
    for env_context in env_contexts[1:]:
        if env_context.base_obs_shape != reference_obs_shape:
            raise ValueError(
                "All tasks must share the same base observation shape for continual "
                "learning with one fixed MLP. "
                f"Got {reference_obs_shape} and {env_context.base_obs_shape}. "
                "Use a fixed first-person observation mode and radius."
            )
        if env_context.action_dim != reference_action_dim:
            raise ValueError(
                "All tasks must share the same action dimension for continual learning. "
                f"Got {reference_action_dim} and {env_context.action_dim}."
            )

    return task_specs, env_contexts


def make_optimizer(config: dict[str, Any]):
    decay_steps = max(
        1,
        int(
            config["NUM_UPDATES_DECAY"]
            * config["NUM_MINIBATCHES"]
            * config["NUM_EPOCHS"]
        ),
    )
    lr_scheduler = optax.linear_schedule(
        init_value=config["LR"],
        end_value=float(config.get("LR_END", 0.0)),
        transition_steps=decay_steps,
    )
    learning_rate = (
        lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]
    )
    tx = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(learning_rate=learning_rate, eps=1e-5),
    )
    return tx, lr_scheduler


def make_train_state(
    config: dict[str, Any],
    network: ActorCritic,
    obs_shape: tuple[int, ...],
    rng: jax.Array,
) -> CustomTrainState:
    variables = network.init(rng, jnp.zeros((1, *obs_shape), dtype=jnp.float32))
    tx, _ = make_optimizer(config)
    return CustomTrainState.create(
        apply_fn=network.apply,
        params=variables["params"],
        tx=tx,
    )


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
    network: ActorCritic,
    task_index: int,
):
    env = env_context.env
    env_params = env_context.env_params
    _, lr_scheduler = make_optimizer(config)

    def current_lr(grad_steps: int) -> jax.Array:
        if config.get("LR_LINEAR_DECAY", False):
            return lr_scheduler(grad_steps)
        return jnp.asarray(config["LR"], dtype=jnp.float32)

    vmap_reset = lambda n_envs: (
        lambda rng: jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(rng, n_envs),
            env_params,
        )
    )
    vmap_step = lambda n_envs: (
        lambda rng, env_state, action: jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            jax.random.split(rng, n_envs),
            env_state,
            action,
            env_params,
        )
    )

    def add_task_context(obs: jax.Array) -> jax.Array:
        return augment_observation(obs, task_index, config)

    def init_exploration(rng):
        obs, env_state = vmap_reset(config["NUM_ENVS"])(rng)
        return add_task_context(obs), env_state

    def train_update(train_state, expl_state, rng):
        def _step_env(carry, _):
            current_train_state, env_state, last_obs, step_rng = carry
            step_rng, action_rng, env_rng = jax.random.split(step_rng, 3)

            pi, value = network.apply({"params": current_train_state.params}, last_obs)
            action = pi.sample(seed=action_rng)
            log_prob = pi.log_prob(action)

            next_obs, next_env_state, reward, done, info = vmap_step(
                config["NUM_ENVS"]
            )(
                env_rng,
                env_state,
                action,
            )
            next_obs = add_task_context(next_obs)
            transition = Transition(
                done=done,
                action=action,
                value=value,
                reward=reward,
                log_prob=log_prob,
                obs=last_obs,
                info=info,
            )
            return (current_train_state, next_env_state, next_obs, step_rng), transition

        last_obs, env_state = expl_state
        rng, rollout_rng = jax.random.split(rng)
        (_, env_state, last_obs, _), traj_batch = jax.lax.scan(
            _step_env,
            (train_state, env_state, last_obs, rollout_rng),
            None,
            config["NUM_STEPS"],
        )
        train_state = train_state.replace(
            timesteps=train_state.timesteps + config["NUM_STEPS"] * config["NUM_ENVS"]
        )

        _, last_value = network.apply({"params": train_state.params}, last_obs)

        def _get_advantages(carry, transition):
            gae, next_value = carry
            delta = (
                transition.reward
                + config["GAMMA"] * next_value * (1.0 - transition.done)
                - transition.value
            )
            gae = (
                delta
                + config["GAMMA"] * config["GAE_LAMBDA"] * (1.0 - transition.done) * gae
            )
            return (gae, transition.value), gae

        (_, _), advantages = jax.lax.scan(
            _get_advantages,
            (jnp.zeros_like(last_value), last_value),
            traj_batch,
            reverse=True,
            unroll=16,
        )
        targets = advantages + traj_batch.value

        def _update_epoch(carry, _):
            epoch_state, epoch_rng = carry
            epoch_rng, shuffle_rng = jax.random.split(epoch_rng)
            batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
            permutation = jax.random.permutation(shuffle_rng, batch_size)

            batch = (traj_batch, advantages, targets)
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

            def _update_minibatch(inner_state, batch_info):
                minibatch, minibatch_advantages, minibatch_targets = batch_info

                def _loss_fn(params):
                    pi, value = network.apply({"params": params}, minibatch.obs)
                    log_prob = pi.log_prob(minibatch.action)

                    value_pred_clipped = minibatch.value + (
                        value - minibatch.value
                    ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                    value_loss = (
                        0.5
                        * jnp.maximum(
                            jnp.square(value - minibatch_targets),
                            jnp.square(value_pred_clipped - minibatch_targets),
                        ).mean()
                    )

                    normalized_advantages = (
                        minibatch_advantages - minibatch_advantages.mean()
                    ) / (minibatch_advantages.std() + 1e-8)
                    log_ratio = log_prob - minibatch.log_prob
                    ratio = jnp.exp(log_ratio)
                    loss_actor_1 = ratio * normalized_advantages
                    loss_actor_2 = (
                        jnp.clip(
                            ratio,
                            1.0 - config["CLIP_EPS"],
                            1.0 + config["CLIP_EPS"],
                        )
                        * normalized_advantages
                    )
                    policy_loss = -jnp.minimum(loss_actor_1, loss_actor_2).mean()
                    entropy = pi.entropy().mean()
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (jnp.abs(ratio - 1.0) > config["CLIP_EPS"]).mean()

                    total_loss = (
                        policy_loss
                        + config["VF_COEF"] * value_loss
                        - config["ENT_COEF"] * entropy
                    )
                    return total_loss, (
                        policy_loss,
                        value_loss,
                        entropy,
                        approx_kl,
                        clip_fraction,
                    )

                (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                    inner_state.params
                )
                inner_state = inner_state.apply_gradients(grads=grads)
                inner_state = inner_state.replace(
                    grad_steps=inner_state.grad_steps + 1,
                )
                policy_loss, value_loss, entropy, approx_kl, clip_fraction = aux
                return inner_state, (
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    approx_kl,
                    clip_fraction,
                    optax.global_norm(grads),
                )

            epoch_state, metrics = jax.lax.scan(
                _update_minibatch,
                epoch_state,
                minibatches,
            )
            return (epoch_state, epoch_rng), metrics

        rng, update_rng = jax.random.split(rng)
        (train_state, _), metric_tensors = jax.lax.scan(
            _update_epoch,
            (train_state, update_rng),
            None,
            config["NUM_EPOCHS"],
        )
        (
            losses,
            policy_losses,
            value_losses,
            entropies,
            approx_kls,
            clip_fractions,
            grad_norms,
        ) = metric_tensors
        train_state = train_state.replace(n_updates=train_state.n_updates + 1)

        env_metrics = summarize_episode_metrics(traj_batch.info, config["NUM_ENVS"])
        env_metrics.update(
            {
                "env_step": train_state.timesteps,
                "update_step": train_state.n_updates,
                "task_idx": jnp.asarray(task_index, dtype=jnp.float32),
            }
        )
        algo_metrics = {
            "loss": losses.mean(),
            "policy_loss": policy_losses.mean(),
            "value_loss": value_losses.mean(),
            "entropy": entropies.mean(),
            "approx_kl": approx_kls.mean(),
            "clip_fraction": clip_fractions.mean(),
            "grad_norm": grad_norms.mean(),
            "grad_steps": train_state.grad_steps,
            "lr": current_lr(train_state.grad_steps),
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
    network: ActorCritic,
    task_index: int,
):
    env = env_context.env
    env_params = env_context.env_params

    vmap_reset = lambda n_envs: (
        lambda rng: jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(rng, n_envs),
            env_params,
        )
    )
    vmap_step = lambda n_envs: (
        lambda rng, env_state, action: jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            jax.random.split(rng, n_envs),
            env_state,
            action,
            env_params,
        )
    )

    def add_task_context(obs: jax.Array) -> jax.Array:
        return augment_observation(obs, task_index, config)

    def evaluate(train_state, rng):
        rng, reset_rng = jax.random.split(rng)
        last_obs, env_state = vmap_reset(config["TEST_NUM_ENVS"])(reset_rng)
        last_obs = add_task_context(last_obs)
        returns = {
            "running_returns": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_lengths": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_done": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=bool),
        }

        def _eval_step(carry, _):
            eval_obs, eval_env_state, eval_rng, eval_returns = carry
            eval_rng, env_rng = jax.random.split(eval_rng)
            pi, _ = network.apply({"params": train_state.params}, eval_obs)
            action = pi.mode()
            next_obs, next_env_state, reward, done, _ = vmap_step(
                config["TEST_NUM_ENVS"]
            )(
                env_rng,
                eval_env_state,
                action,
            )
            next_obs = add_task_context(next_obs)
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
            (last_obs, env_state, rng, returns),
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


def sanitize_metric_name(name: str) -> str:
    return "".join(
        character if character.isalnum() else "_" for character in name
    ).strip("_")


def make_wandb_run_name(config: dict[str, Any]) -> str:
    if config.get("RUN_NAME"):
        return config["RUN_NAME"]
    return f"{config['ALG_NAME']}_minigrid_continual_{config['NUM_TASKS']}tasks"


def evaluate_seen_tasks(
    task_runners: list[TaskRunner],
    seen_task_count: int,
    train_state: CustomTrainState,
    rng: jax.Array,
) -> tuple[list[dict[str, float]], dict[str, float], jax.Array]:
    eval_metrics_by_task = []
    for eval_task_idx in range(seen_task_count):
        rng, eval_rng = jax.random.split(rng)
        eval_metrics = jax.block_until_ready(
            task_runners[eval_task_idx].evaluator(train_state, eval_rng)
        )
        eval_metrics = jax.tree_util.tree_map(
            lambda value: float(np.asarray(value)),
            eval_metrics,
        )
        eval_metrics_by_task.append(eval_metrics)

    seen_mean_metrics = {
        key: float(np.mean([metrics[key] for metrics in eval_metrics_by_task]))
        for key in eval_metrics_by_task[0]
    }
    return eval_metrics_by_task, seen_mean_metrics, rng


def single_run(config: dict[str, Any]):
    config = prepare_config(config)
    task_specs, env_contexts = build_task_contexts(config)

    network = ActorCritic(
        action_dim=env_contexts[0].action_dim,
        hidden_size=config.get("HIDDEN_SIZE", 64),
        num_layers=config.get("NUM_LAYERS", 2),
        activation=config.get("ACTIVATION", "tanh"),
    )

    task_runners = []
    for task_index, (task_spec, env_context) in enumerate(
        zip(task_specs, env_contexts)
    ):
        init_exploration, train_update = make_train(
            config, env_context, network, task_index
        )
        evaluator = make_evaluator(config, env_context, network, task_index)
        task_runners.append(
            TaskRunner(
                task_spec=task_spec,
                env_context=env_context,
                init_exploration=jax.jit(init_exploration),
                train_update=jax.jit(train_update),
                evaluator=jax.jit(evaluator),
            )
        )

    wandb.init(
        entity=config["ENTITY"] or None,
        project=config["PROJECT"],
        group=config.get("WANDB_GROUP") or None,
        name=make_wandb_run_name(config),
        tags=[
            config["ALG_NAME"].upper(),
            "MINIGRID",
            "CONTINUAL",
            config["OBSERVATION_MODE"].upper(),
        ],
        config=config,
        mode=config["WANDB_MODE"],
    )
    wandb.define_metric("env/*", step_metric="env/env_step")
    wandb.define_metric("algo/*", step_metric="env/env_step")
    wandb.define_metric("eval/*", step_metric="env/env_step")
    wandb.define_metric("eval_returns/*", step_metric="env/env_step")

    eval_interval_updates = max(
        1,
        int(config["NUM_UPDATES_PER_TASK"] * config["TEST_INTERVAL"]),
    )
    total_t0 = time.time()

    for seed_idx in range(config["NUM_SEEDS"]):
        seed = int(config["SEED"]) + seed_idx
        rng = jax.random.PRNGKey(seed)

        rng, train_state_rng = jax.random.split(rng)
        train_state = make_train_state(
            config,
            network,
            env_contexts[0].obs_shape,
            train_state_rng,
        )

        seed_t0 = time.time()
        for task_index, task_runner in enumerate(task_runners):
            rng, exploration_rng = jax.random.split(rng)
            expl_state = jax.block_until_ready(
                task_runner.init_exploration(exploration_rng)
            )

            task_t0 = time.time()
            last_log_time = None
            for update_idx in range(1, config["NUM_UPDATES_PER_TASK"] + 1):
                rng, train_rng = jax.random.split(rng)
                train_state, expl_state, rng, train_metrics = jax.block_until_ready(
                    task_runner.train_update(train_state, expl_state, train_rng)
                )
                train_metrics = to_python_metrics(train_metrics)

                now = time.time()
                train_metrics["env"]["walltime"] = now - seed_t0
                train_metrics["env"]["task_walltime"] = now - task_t0
                train_metrics["env"]["task_step"] = (
                    update_idx * config["NUM_ENVS"] * config["NUM_STEPS"]
                )
                train_metrics["env"]["num_seen_tasks"] = float(task_index + 1)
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
                    or update_idx == config["NUM_UPDATES_PER_TASK"]
                )
                if should_eval:
                    eval_metrics_by_task, seen_mean_metrics, rng = evaluate_seen_tasks(
                        task_runners,
                        task_index + 1,
                        train_state,
                        rng,
                    )

                    wandb_eval_metrics = {
                        "eval/current_task_idx": float(task_index),
                        "eval/num_seen_tasks": float(task_index + 1),
                        "eval/current_task": eval_metrics_by_task[task_index][
                            "returned_episode_returns"
                        ],
                    }
                    for key, value in seen_mean_metrics.items():
                        wandb_eval_metrics[f"eval/seen_mean/{key}"] = value
                    for eval_task_idx, eval_metrics in enumerate(eval_metrics_by_task):
                        for key, value in eval_metrics.items():
                            wandb_eval_metrics[f"eval/task_{eval_task_idx}/{key}"] = (
                                value
                            )
                        task_metric_name = sanitize_metric_name(
                            task_runners[eval_task_idx].task_spec.name
                        )
                        wandb_eval_metrics[f"eval_returns/{task_metric_name}"] = (
                            eval_metrics["returned_episode_returns"]
                        )

                    if config["WANDB_MODE"] != "disabled":
                        wandb.log(wandb_eval_metrics, step=log_step)

                    current_task_eval = eval_metrics_by_task[task_index][
                        "returned_episode_returns"
                    ]
                    print(
                        f"[Seed {seed}] Task {task_index + 1}/{config['NUM_TASKS']} "
                        f"({task_runner.task_spec.name}) Update "
                        f"{update_idx}/{config['NUM_UPDATES_PER_TASK']}: "
                        f"train_return={train_metrics['env']['returned_episode_returns']:.3f}, "
                        f"current_eval={current_task_eval:.3f}, "
                        f"seen_mean_eval={seen_mean_metrics['returned_episode_returns']:.3f}"
                    )

    print(f"Total runtime: {time.time() - total_t0:.2f}s")
    wandb.finish()


@hydra.main(
    version_base=None,
    config_path="../../configs/minigrid",
    config_name="ppo_minigrid_continual",
)
def main(config):
    config = OmegaConf.to_container(config, resolve=True)
    print("Config:\n", OmegaConf.to_yaml(OmegaConf.create(config)))
    single_run(config)


if __name__ == "__main__":
    main()

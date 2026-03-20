"""
Single-file DQN implementation for Gymnax environments.

Structure:
1. Models and train state
2. Config and environment builders
3. Optimizer and state creation
4. Train and evaluation function builders
5. Experiment runner and Hydra entrypoint
"""

from dataclasses import dataclass
import time
from typing import Any

import chex
import flashbax as fbx
import flax
import flax.linen as nn
import gymnax
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb
from rl_starters.utils import FlattenObservationWrapper, LogWrapper


class QNetwork(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        x = nn.Dense(120)(x)
        x = nn.relu(x)
        x = nn.Dense(84)(x)
        x = nn.relu(x)
        return nn.Dense(self.action_dim)(x)


@chex.dataclass(frozen=True)
class ReplayStep:
    obs: chex.Array
    action: chex.Array
    reward: chex.Array
    done: chex.Array


class CustomTrainState(TrainState):
    target_network_params: flax.core.FrozenDict
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0
    target_updates: int = 0


@dataclass(frozen=True)
class EnvContext:
    env: Any
    env_params: Any
    obs_shape: tuple[int, ...]
    action_dim: int
    test_num_steps: int


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    config["TOTAL_TIMESTEPS"] = int(config["TOTAL_TIMESTEPS"])
    config["TOTAL_TIMESTEPS_DECAY"] = int(
        config.get("TOTAL_TIMESTEPS_DECAY", config["TOTAL_TIMESTEPS"])
    )
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["NUM_UPDATES_DECAY"] = (
        config["TOTAL_TIMESTEPS_DECAY"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    assert config["NUM_UPDATES"] > 0, "TOTAL_TIMESTEPS is too small for the batch setup"
    if config.get("TEST_NUM_ENVS") is None:
        config["TEST_NUM_ENVS"] = config["NUM_ENVS"]
    return config


def make_env(config: dict[str, Any]) -> EnvContext:
    env, env_params = gymnax.make(config["ENV_NAME"])
    env = FlattenObservationWrapper(env)
    env = LogWrapper(env)
    test_num_steps = config.get("TEST_NUM_STEPS")
    return EnvContext(
        env=env,
        env_params=env_params,
        obs_shape=tuple(env.observation_space(env_params).shape),
        action_dim=env.action_space(env_params).n,
        test_num_steps=int(
            env_params.max_steps_in_episode
            if test_num_steps is None
            else test_num_steps
        ),
    )


def make_optimizer(config: dict[str, Any]):
    decay_steps = max(1, int(config["NUM_UPDATES_DECAY"] * config["NUM_STEPS"]))
    lr_scheduler = optax.linear_schedule(
        init_value=config["LR"],
        end_value=float(config.get("LR_END", config["LR"])),
        transition_steps=decay_steps,
    )
    learning_rate = (
        lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]
    )
    tx = optax.adam(learning_rate=learning_rate)
    return tx, lr_scheduler


def make_train_state(
    config: dict[str, Any],
    network: QNetwork,
    obs_shape: tuple[int, ...],
    rng: jax.Array,
) -> CustomTrainState:
    variables = network.init(rng, jnp.zeros((1, *obs_shape), dtype=jnp.float32))
    tx, _ = make_optimizer(config)
    return CustomTrainState.create(
        apply_fn=network.apply,
        params=variables["params"],
        target_network_params=jax.tree_util.tree_map(
            lambda value: jnp.copy(value),
            variables["params"],
        ),
        tx=tx,
    )


def make_replay_buffer(config: dict[str, Any], env_context: EnvContext):
    buffer = fbx.make_flat_buffer(
        max_length=config["BUFFER_SIZE"],
        min_length=config["BATCH_SIZE"],
        sample_batch_size=config["BATCH_SIZE"],
        add_sequences=False,
        add_batch_size=config["NUM_ENVS"],
    )
    buffer = buffer.replace(
        init=jax.jit(buffer.init),
        add=jax.jit(buffer.add, donate_argnums=0),
        sample=jax.jit(buffer.sample),
        can_sample=jax.jit(buffer.can_sample),
    )
    template_step = ReplayStep(
        obs=jnp.zeros(env_context.obs_shape, dtype=jnp.float32),
        action=jnp.asarray(0, dtype=jnp.int32),
        reward=jnp.asarray(0.0, dtype=jnp.float32),
        done=jnp.asarray(False),
    )
    return buffer, template_step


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
    network: QNetwork,
):
    env = env_context.env
    env_params = env_context.env_params
    buffer, template_step = make_replay_buffer(config, env_context)
    _, lr_scheduler = make_optimizer(config)

    def current_lr(grad_steps: int) -> jax.Array:
        if config.get("LR_LINEAR_DECAY", False):
            return lr_scheduler(grad_steps)
        return jnp.asarray(config["LR"], dtype=jnp.float32)

    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=max(
            1, int(config["EPS_DECAY"] * config["TOTAL_TIMESTEPS_DECAY"])
        ),
    )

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

    def eps_greedy_exploration(rng, q_values, timesteps):
        action_rng, explore_rng = jax.random.split(rng)
        epsilon = eps_scheduler(timesteps)
        greedy_action = jnp.argmax(q_values, axis=-1)
        random_action = jax.random.randint(
            action_rng,
            shape=greedy_action.shape,
            minval=0,
            maxval=q_values.shape[-1],
        )
        choose_random = jax.random.uniform(explore_rng, greedy_action.shape) < epsilon
        return jnp.where(choose_random, random_action, greedy_action), epsilon

    def init_exploration(rng):
        init_obs, env_state = vmap_reset(config["NUM_ENVS"])(rng)
        buffer_state = buffer.init(template_step)
        return init_obs, env_state, buffer_state

    def train_update(train_state, expl_state, rng):
        def _step_env(carry, _):
            current_train_state, buffer_state, env_state, last_obs, step_rng = carry
            step_rng, action_rng, env_rng, learn_rng = jax.random.split(step_rng, 4)

            q_values = network.apply({"params": current_train_state.params}, last_obs)
            action, epsilon = eps_greedy_exploration(
                action_rng,
                q_values,
                current_train_state.timesteps,
            )
            next_obs, next_env_state, reward, done, info = vmap_step(
                config["NUM_ENVS"]
            )(
                env_rng,
                env_state,
                action,
            )
            current_train_state = current_train_state.replace(
                timesteps=current_train_state.timesteps + config["NUM_ENVS"]
            )
            buffer_state = buffer.add(
                buffer_state,
                ReplayStep(
                    obs=last_obs,
                    action=action,
                    reward=reward,
                    done=done,
                ),
            )

            def _learn_phase(train_state_to_update):
                learn_batch = buffer.sample(buffer_state, learn_rng).experience

                q_next_target = network.apply(
                    {"params": train_state_to_update.target_network_params},
                    learn_batch.second.obs,
                )
                q_next_target = jnp.max(q_next_target, axis=-1)
                targets = (
                    learn_batch.first.reward
                    + (1.0 - learn_batch.first.done) * config["GAMMA"] * q_next_target
                )

                def _loss_fn(params):
                    predicted_q = network.apply(
                        {"params": params},
                        learn_batch.first.obs,
                    )
                    chosen_q = jnp.take_along_axis(
                        predicted_q,
                        learn_batch.first.action[..., None],
                        axis=-1,
                    ).squeeze(axis=-1)
                    loss = jnp.mean(jnp.square(chosen_q - targets))
                    return loss, chosen_q.mean()

                (loss, q_mean), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                    train_state_to_update.params
                )
                train_state_to_update = train_state_to_update.apply_gradients(
                    grads=grads
                )
                train_state_to_update = train_state_to_update.replace(
                    n_updates=train_state_to_update.n_updates + 1,
                    grad_steps=train_state_to_update.grad_steps + 1,
                )
                return train_state_to_update, (
                    loss,
                    q_mean,
                    optax.global_norm(grads),
                    jnp.asarray(1.0, dtype=jnp.float32),
                )

            can_learn = (
                buffer.can_sample(buffer_state)
                & (current_train_state.timesteps >= config["LEARNING_STARTS"])
                & (current_train_state.timesteps % config["TRAINING_INTERVAL"] == 0)
            )
            current_train_state, learn_metrics = jax.lax.cond(
                can_learn,
                _learn_phase,
                lambda state: (
                    state,
                    (
                        jnp.asarray(0.0, dtype=jnp.float32),
                        jnp.asarray(0.0, dtype=jnp.float32),
                        jnp.asarray(0.0, dtype=jnp.float32),
                        jnp.asarray(0.0, dtype=jnp.float32),
                    ),
                ),
                current_train_state,
            )

            target_due = (
                current_train_state.timesteps % config["TARGET_UPDATE_INTERVAL"] == 0
            )
            current_train_state = jax.lax.cond(
                target_due,
                lambda state: state.replace(
                    target_network_params=optax.incremental_update(
                        state.params,
                        state.target_network_params,
                        config["TAU"],
                    ),
                    target_updates=state.target_updates + 1,
                ),
                lambda state: state,
                current_train_state,
            )

            loss, q_mean, grad_norm, _ = learn_metrics
            algo_metrics = {
                "td_loss": loss,
                "q_mean": q_mean,
                "grad_norm": grad_norm,
                "epsilon": epsilon,
            }
            return (
                current_train_state,
                buffer_state,
                next_env_state,
                next_obs,
                step_rng,
            ), (info, algo_metrics)

        last_obs, env_state, buffer_state = expl_state
        rng, rollout_rng = jax.random.split(rng)
        (
            (
                train_state,
                buffer_state,
                env_state,
                last_obs,
                _,
            ),
            (infos, algo_metric_tensors),
        ) = jax.lax.scan(
            _step_env,
            (train_state, buffer_state, env_state, last_obs, rollout_rng),
            None,
            config["NUM_STEPS"],
        )

        env_metrics = summarize_episode_metrics(infos, config["NUM_ENVS"])
        env_metrics.update(
            {
                "env_step": train_state.timesteps,
                "update_step": train_state.n_updates,
            }
        )
        algo_metrics = {
            "td_loss": algo_metric_tensors["td_loss"].mean(),
            "q_mean": algo_metric_tensors["q_mean"].mean(),
            "grad_norm": algo_metric_tensors["grad_norm"].mean(),
            "epsilon": algo_metric_tensors["epsilon"][-1],
            "grad_steps": train_state.grad_steps,
            "target_updates": train_state.target_updates,
            "lr": current_lr(train_state.grad_steps),
        }
        return (
            train_state,
            (last_obs, env_state, buffer_state),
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
    network: QNetwork,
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

    def evaluate(train_state, rng):
        rng, reset_rng = jax.random.split(rng)
        last_obs, env_state = vmap_reset(config["TEST_NUM_ENVS"])(reset_rng)
        returns = {
            "running_returns": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_lengths": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_done": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=bool),
        }

        def _eval_step(carry, _):
            eval_obs, eval_env_state, eval_rng, eval_returns = carry
            eval_rng, env_rng = jax.random.split(eval_rng)
            q_values = network.apply({"params": train_state.params}, eval_obs)
            action = jnp.argmax(q_values, axis=-1)
            next_obs, next_env_state, reward, done, _ = vmap_step(
                config["TEST_NUM_ENVS"]
            )(
                env_rng,
                eval_env_state,
                action,
            )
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


def prune_empty_episode_metrics(
    metrics: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    metrics = {
        group_name: dict(group_metrics) for group_name, group_metrics in metrics.items()
    }
    if metrics["env"]["done_episodes"] == 0.0:
        metrics["env"].pop("returned_episode_returns", None)
        metrics["env"].pop("returned_episode_lengths", None)
    return metrics


def make_wandb_run_name(config: dict[str, Any]) -> str:
    return f"{config['ALG_NAME']}_{config['ENV_NAME']}"


def single_run(config: dict[str, Any]):
    config = prepare_config(config)
    env_context = make_env(config)
    network = QNetwork(action_dim=env_context.action_dim)
    init_exploration, train_update = make_train(config, env_context, network)
    evaluator = make_evaluator(config, env_context, network)

    init_exploration = jax.jit(init_exploration)
    train_update = jax.jit(train_update)
    evaluator = jax.jit(evaluator)

    wandb.init(
        entity=config["ENTITY"] or None,
        project=config["PROJECT"],
        group=config.get("WANDB_GROUP") or None,
        name=make_wandb_run_name(config),
        tags=[config["ALG_NAME"].upper(), config["ENV_NAME"].upper(), "GYMNAX"],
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
            network,
            env_context.obs_shape,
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
            train_metrics = prune_empty_episode_metrics(train_metrics)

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
                eval_metrics = jax.block_until_ready(evaluator(train_state, eval_rng))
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
    config_path="../../configs/gymnax",
    config_name="dqn_gymnax",
)
def main(config):
    config = OmegaConf.to_container(config, resolve=True)
    print("Config:\n", OmegaConf.to_yaml(OmegaConf.create(config)))
    single_run(config)


if __name__ == "__main__":
    main()

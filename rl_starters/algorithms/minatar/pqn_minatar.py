"""
Single-file PQN implementation for Gymnax MinAtar environments.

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
import flax.linen as nn
import gymnax
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from flax.training.train_state import TrainState
from gymnax.wrappers.purerl import LogWrapper
from omegaconf import OmegaConf


def _repeat_or_validate_features(value: Any, num_layers: int) -> tuple[int, ...]:
    if isinstance(value, (int, float)):
        features = (int(value),) * num_layers
    else:
        features = tuple(int(item) for item in value)
    assert len(features) == num_layers, (
        "CNN_FEATURES must be a scalar or contain CNN_NUM_LAYERS entries"
    )
    assert all(item > 0 for item in features), "CNN_FEATURES entries must be positive"
    return features


def _repeat_or_validate_pairs(
    value: Any,
    num_layers: int,
    name: str,
) -> tuple[tuple[int, int], ...]:
    values = list(value)
    if len(values) == 2 and all(isinstance(item, (int, float)) for item in values):
        pairs = ((int(values[0]), int(values[1])),) * num_layers
    else:
        pairs = tuple(tuple(int(item) for item in pair) for pair in values)
    assert len(pairs) == num_layers, (
        f"{name} must be one [height, width] pair or contain "
        "CNN_NUM_LAYERS pairs"
    )
    assert all(len(pair) == 2 and min(pair) > 0 for pair in pairs), (
        f"{name} entries must be positive [height, width] pairs"
    )
    return pairs


@dataclass(frozen=True)
class CNNConfig:
    features: tuple[int, ...]
    kernel_sizes: tuple[tuple[int, int], ...]
    strides: tuple[tuple[int, int], ...]
    padding: str


def make_cnn_config(config: dict[str, Any]) -> CNNConfig:
    num_layers = int(config.get("CNN_NUM_LAYERS", 1))
    assert num_layers > 0, "CNN_NUM_LAYERS must be positive"
    padding = str(config.get("CNN_PADDING", "VALID")).upper()
    assert padding in {"SAME", "VALID"}, "CNN_PADDING must be SAME or VALID"
    return CNNConfig(
        features=_repeat_or_validate_features(
            config.get("CNN_FEATURES", 16),
            num_layers,
        ),
        kernel_sizes=_repeat_or_validate_pairs(
            config.get("CNN_KERNEL_SIZE", (3, 3)),
            num_layers,
            "CNN_KERNEL_SIZE",
        ),
        strides=_repeat_or_validate_pairs(
            config.get("CNN_STRIDE", (1, 1)),
            num_layers,
            "CNN_STRIDE",
        ),
        padding=padding,
    )


class QNetwork(nn.Module):
    action_dim: int
    cnn_config: CNNConfig
    hidden_size: int = 128

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        x = x.astype(jnp.float32)
        for features, kernel_size, strides in zip(
            self.cnn_config.features,
            self.cnn_config.kernel_sizes,
            self.cnn_config.strides,
            strict=True,
        ):
            x = nn.Conv(
                features=features,
                kernel_size=kernel_size,
                strides=strides,
                padding=self.cnn_config.padding,
                kernel_init=nn.initializers.he_normal(),
            )(x)
            x = nn.LayerNorm()(x)
            x = nn.relu(x)

        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(
            self.hidden_size,
            kernel_init=nn.initializers.he_normal(),
        )(x)
        x = nn.LayerNorm()(x)
        x = nn.relu(x)
        return nn.Dense(self.action_dim)(x)


@chex.dataclass(frozen=True)
class Transition:
    obs: chex.Array
    action: chex.Array
    reward: chex.Array
    done: chex.Array
    next_obs: chex.Array
    q_values: chex.Array


class CustomTrainState(TrainState):
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


@dataclass(frozen=True)
class EnvContext:
    env: Any
    env_params: Any
    obs_shape: tuple[int, ...]
    action_dim: int
    test_num_steps: int


def prepare_config(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    integer_keys = (
        "NUM_SEEDS",
        "SEED",
        "NUM_ENVS",
        "NUM_STEPS",
        "NUM_MINIBATCHES",
        "NUM_EPOCHS",
        "TEST_NUM_ENVS",
        "CNN_NUM_LAYERS",
        "HIDDEN_SIZE",
    )
    for key in integer_keys:
        if config.get(key) is not None:
            config[key] = int(config[key])

    config["TOTAL_TIMESTEPS"] = int(config["TOTAL_TIMESTEPS"])
    config["TOTAL_TIMESTEPS_DECAY"] = int(
        config.get("TOTAL_TIMESTEPS_DECAY", config["TOTAL_TIMESTEPS"])
    )
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["NUM_UPDATES_DECAY"] = (
        config["TOTAL_TIMESTEPS_DECAY"]
        // config["NUM_STEPS"]
        // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_STEPS"] * config["NUM_ENVS"] // config["NUM_MINIBATCHES"]
    )

    assert config["NUM_UPDATES"] > 0, "TOTAL_TIMESTEPS is too small for the batch setup"
    assert config["NUM_UPDATES_DECAY"] > 0, (
        "TOTAL_TIMESTEPS_DECAY is too small for the batch setup"
    )
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config[
        "NUM_MINIBATCHES"
    ] == 0, "NUM_MINIBATCHES must divide NUM_STEPS * NUM_ENVS"
    assert config["HIDDEN_SIZE"] > 0, "HIDDEN_SIZE must be positive"

    make_cnn_config(config)

    if config.get("TEST_NUM_ENVS") is None:
        config["TEST_NUM_ENVS"] = config["NUM_ENVS"]
    if config.get("TEST_NUM_STEPS") is not None:
        config["TEST_NUM_STEPS"] = int(config["TEST_NUM_STEPS"])
    return config


def make_env(config: dict[str, Any]) -> EnvContext:
    env, env_params = gymnax.make(
        config["ENV_NAME"],
        **config.get("ENV_KWARGS", {}),
    )
    env = LogWrapper(env)
    obs_shape = tuple(env.observation_space(env_params).shape)
    assert len(obs_shape) == 3, (
        f"MinAtar requires image observations shaped (height, width, channels), got {obs_shape}"
    )
    test_num_steps = config.get("TEST_NUM_STEPS")
    return EnvContext(
        env=env,
        env_params=env_params,
        obs_shape=obs_shape,
        action_dim=env.action_space(env_params).n,
        test_num_steps=int(
            env_params.max_steps_in_episode
            if test_num_steps is None
            else test_num_steps
        ),
    )


def make_network(config: dict[str, Any], action_dim: int) -> QNetwork:
    return QNetwork(
        action_dim=action_dim,
        cnn_config=make_cnn_config(config),
        hidden_size=config["HIDDEN_SIZE"],
    )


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
        end_value=float(config.get("LR_END", 1e-20)),
        transition_steps=decay_steps,
    )
    learning_rate = (
        lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]
    )
    tx = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.radam(learning_rate=learning_rate),
    )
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
        (infos["returned_episode_returns"] * completed).sum(),
        done_count,
    )
    lengths = safe_mean(
        (infos["returned_episode_lengths"] * completed).sum(),
        done_count,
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
    _, lr_scheduler = make_optimizer(config)

    def current_lr(grad_steps: int) -> jax.Array:
        if config.get("LR_LINEAR_DECAY", False):
            return lr_scheduler(grad_steps)
        return jnp.asarray(config["LR"], dtype=jnp.float32)

    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=max(
            1,
            int(config["EPS_DECAY"] * config["NUM_UPDATES_DECAY"]),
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

    def eps_greedy_exploration(rng, q_values, eps):
        action_rng, explore_rng = jax.random.split(rng)
        greedy_action = jnp.argmax(q_values, axis=-1)
        random_action = jax.random.randint(
            action_rng,
            shape=greedy_action.shape,
            minval=0,
            maxval=q_values.shape[-1],
        )
        choose_random = jax.random.uniform(explore_rng, greedy_action.shape) < eps
        return jnp.where(choose_random, random_action, greedy_action)

    def init_exploration(rng):
        return vmap_reset(config["NUM_ENVS"])(rng)

    def train_update(train_state, expl_state, rng):
        def _step_env(carry, _):
            last_obs, env_state, step_rng = carry
            step_rng, action_rng, env_rng = jax.random.split(step_rng, 3)

            q_values = network.apply({"params": train_state.params}, last_obs)
            eps = jnp.full((config["NUM_ENVS"],), eps_scheduler(train_state.n_updates))
            action = jax.vmap(eps_greedy_exploration)(
                jax.random.split(action_rng, config["NUM_ENVS"]),
                q_values,
                eps,
            )
            next_obs, next_env_state, reward, done, info = vmap_step(
                config["NUM_ENVS"]
            )(
                env_rng,
                env_state,
                action,
            )
            transition = Transition(
                obs=last_obs,
                action=action,
                reward=config.get("REW_SCALE", 1.0) * reward,
                done=done,
                next_obs=next_obs,
                q_values=q_values,
            )
            return (next_obs, next_env_state, step_rng), (transition, info)

        last_obs, env_state = expl_state
        rng, rollout_rng = jax.random.split(rng)
        (last_obs, env_state, _), (transitions, infos) = jax.lax.scan(
            _step_env,
            (last_obs, env_state, rollout_rng),
            None,
            config["NUM_STEPS"],
        )

        train_state = train_state.replace(
            timesteps=train_state.timesteps + config["NUM_STEPS"] * config["NUM_ENVS"]
        )

        last_q_values = network.apply(
            {"params": train_state.params},
            transitions.next_obs[-1],
        )
        last_q = jnp.max(last_q_values, axis=-1) * (1.0 - transitions.done[-1])

        def _get_target(carry, transition):
            lambda_returns, next_q = carry
            bootstrap = (
                transition.reward + config["GAMMA"] * (1.0 - transition.done) * next_q
            )
            delta = lambda_returns - next_q
            lambda_returns = bootstrap + config["GAMMA"] * config["LAMBDA"] * delta
            lambda_returns = (
                1.0 - transition.done
            ) * lambda_returns + transition.done * transition.reward
            next_q = jnp.max(transition.q_values, axis=-1)
            return (lambda_returns, next_q), lambda_returns

        bootstrap_returns = transitions.reward[-1] + config["GAMMA"] * last_q
        _, targets = jax.lax.scan(
            _get_target,
            (bootstrap_returns, last_q),
            jax.tree_util.tree_map(lambda value: value[:-1], transitions),
            reverse=True,
        )
        lambda_targets = jnp.concatenate((targets, bootstrap_returns[jnp.newaxis]))

        def _learn_epoch(carry, _):
            epoch_state, epoch_rng = carry
            epoch_rng, shuffle_rng = jax.random.split(epoch_rng)
            batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
            permutation = jax.random.permutation(shuffle_rng, batch_size)

            batch = (transitions, lambda_targets)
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

            def _learn_minibatch(inner_state, minibatch_and_target):
                minibatch, target = minibatch_and_target

                def _loss_fn(params):
                    q_values = network.apply({"params": params}, minibatch.obs)
                    chosen_q_values = jnp.take_along_axis(
                        q_values,
                        minibatch.action[..., None],
                        axis=-1,
                    ).squeeze(axis=-1)
                    loss = 0.5 * jnp.square(chosen_q_values - target).mean()
                    return loss, chosen_q_values

                (loss, chosen_q_values), grads = jax.value_and_grad(
                    _loss_fn,
                    has_aux=True,
                )(inner_state.params)
                inner_state = inner_state.apply_gradients(grads=grads)
                inner_state = inner_state.replace(
                    grad_steps=inner_state.grad_steps + 1,
                )
                return inner_state, (
                    loss,
                    chosen_q_values.mean(),
                    optax.global_norm(grads),
                )

            epoch_state, (losses, q_means, grad_norms) = jax.lax.scan(
                _learn_minibatch,
                epoch_state,
                minibatches,
            )
            return (epoch_state, epoch_rng), (losses, q_means, grad_norms)

        rng, learn_rng = jax.random.split(rng)
        (train_state, _), (losses, q_means, grad_norms) = jax.lax.scan(
            _learn_epoch,
            (train_state, learn_rng),
            None,
            config["NUM_EPOCHS"],
        )
        train_state = train_state.replace(n_updates=train_state.n_updates + 1)

        env_metrics = summarize_episode_metrics(infos, config["NUM_ENVS"])
        env_metrics.update(
            {
                "env_step": train_state.timesteps,
                "update_step": train_state.n_updates,
            }
        )
        algo_metrics = {
            "td_loss": losses.mean(),
            "q_mean": q_means.mean(),
            "grad_norm": grad_norms.mean(),
            "grad_steps": train_state.grad_steps,
            "epsilon": eps_scheduler(train_state.n_updates),
            "lr": current_lr(train_state.grad_steps),
        }

        metrics = {"env": env_metrics, "algo": algo_metrics}
        return train_state, (last_obs, env_state), rng, metrics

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

    def eps_greedy_exploration(rng, q_values, eps):
        action_rng, explore_rng = jax.random.split(rng)
        greedy_action = jnp.argmax(q_values, axis=-1)
        random_action = jax.random.randint(
            action_rng,
            shape=greedy_action.shape,
            minval=0,
            maxval=q_values.shape[-1],
        )
        choose_random = jax.random.uniform(explore_rng, greedy_action.shape) < eps
        return jnp.where(choose_random, random_action, greedy_action)

    def evaluate(train_state, rng):
        rng, reset_rng = jax.random.split(rng)
        last_obs, env_state = vmap_reset(config["TEST_NUM_ENVS"])(reset_rng)
        returns = {
            "running_returns": jnp.zeros(
                (config["TEST_NUM_ENVS"],),
                dtype=jnp.float32,
            ),
            "running_lengths": jnp.zeros(
                (config["TEST_NUM_ENVS"],),
                dtype=jnp.float32,
            ),
            "running_done": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=bool),
        }

        def _eval_step(carry, _):
            eval_obs, eval_env_state, eval_rng, eval_returns = carry
            eval_rng, action_rng, env_rng = jax.random.split(eval_rng, 3)
            q_values = network.apply({"params": train_state.params}, eval_obs)
            eps = jnp.full((config["TEST_NUM_ENVS"],), config["EPS_TEST"])
            action = jax.vmap(eps_greedy_exploration)(
                jax.random.split(action_rng, config["TEST_NUM_ENVS"]),
                q_values,
                eps,
            )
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
            "done_episodes": returns["running_done"].sum()
            / config["TEST_NUM_ENVS"],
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
    network = make_network(config, env_context.action_dim)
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
        tags=[config["ALG_NAME"].upper(), config["ENV_NAME"].upper(), "MINATAR"],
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
    config_path="../../configs/minatar",
    config_name="pqn_minatar",
)
def main(config):
    config = OmegaConf.to_container(config, resolve=True)
    print("Config:\n", OmegaConf.to_yaml(OmegaConf.create(config)))
    single_run(config)


if __name__ == "__main__":
    main()

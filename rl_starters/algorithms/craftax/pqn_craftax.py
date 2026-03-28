"""
Single-file PQN implementation for Craftax environments.

Structure:
1. Models and train state
2. Config and environment builders
3. Optimizer and state creation
4. Train and evaluation function builders
5. Experiment runner and Hydra entrypoint
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import chex
from craftax.craftax_env import make_craftax_env_from_name
import flax.linen as nn
from flax import serialization, traverse_util
from flax.training.train_state import TrainState
import hydra
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import optax
import wandb

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_starters.utils import BatchEnvWrapper, LogWrapper, OptimisticResetVecEnvWrapper


class QNetwork(nn.Module):
    action_dim: int
    hidden_size: int = 1024
    num_layers: int = 4
    norm_input: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        if self.norm_input:
            x = nn.LayerNorm()(x)

        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_size)(x)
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
    train_env: Any
    eval_env: Any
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
    config["NUM_ENVS"] = int(config["NUM_ENVS"])
    config["NUM_STEPS"] = int(config["NUM_STEPS"])
    config["NUM_MINIBATCHES"] = int(config["NUM_MINIBATCHES"])
    config["NUM_EPOCHS"] = int(config["NUM_EPOCHS"])
    config["NUM_SEEDS"] = int(config["NUM_SEEDS"])
    config["SEED"] = int(config["SEED"])
    config["WANDB_LOG_INTERVAL"] = int(config.get("WANDB_LOG_INTERVAL", 1))
    config["USE_QLAMBDA"] = bool(
        config.get("USE_QLAMBDA", config.get("Q_LAMBDA", True))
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

    assert config["NUM_UPDATES"] > 0, "TOTAL_TIMESTEPS is too small for the batch setup"
    assert config["NUM_UPDATES_DECAY"] > 0, (
        "TOTAL_TIMESTEPS_DECAY is too small for the batch setup"
    )
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config[
        "NUM_MINIBATCHES"
    ] == 0, "NUM_MINIBATCHES must divide NUM_STEPS * NUM_ENVS"
    assert (
        config.get("NORM_TYPE", "layer_norm") == "layer_norm"
    ), "Only layer_norm is supported in pqn_craftax"

    if config.get("TEST_NUM_ENVS") is None:
        config["TEST_NUM_ENVS"] = config["NUM_ENVS"]
    else:
        config["TEST_NUM_ENVS"] = int(config["TEST_NUM_ENVS"])
    if config.get("TEST_NUM_STEPS") is not None:
        config["TEST_NUM_STEPS"] = int(config["TEST_NUM_STEPS"])

    if config.get("USE_OPTIMISTIC_RESETS", False):
        config["TRAIN_RESET_RATIO"] = min(
            int(config["OPTIMISTIC_RESET_RATIO"]),
            config["NUM_ENVS"],
        )
        config["EVAL_RESET_RATIO"] = min(
            int(config["OPTIMISTIC_RESET_RATIO"]),
            config["TEST_NUM_ENVS"],
        )
        assert config["NUM_ENVS"] % config["TRAIN_RESET_RATIO"] == 0, (
            "OPTIMISTIC_RESET_RATIO must divide NUM_ENVS"
        )
        assert config["TEST_NUM_ENVS"] % config["EVAL_RESET_RATIO"] == 0, (
            "OPTIMISTIC_RESET_RATIO must divide TEST_NUM_ENVS"
        )

    return config


def build_craftax_env(config: dict[str, Any], num_envs: int):
    auto_reset = not config.get("USE_OPTIMISTIC_RESETS", False)
    base_env = make_craftax_env_from_name(config["ENV_NAME"], auto_reset=auto_reset)
    env = LogWrapper(base_env)

    if config.get("USE_OPTIMISTIC_RESETS", False):
        reset_ratio = min(int(config["OPTIMISTIC_RESET_RATIO"]), num_envs)
        env = OptimisticResetVecEnvWrapper(
            env,
            num_envs=num_envs,
            reset_ratio=reset_ratio,
        )
    else:
        env = BatchEnvWrapper(env, num_envs=num_envs)

    return env, base_env.default_params


def make_env(config: dict[str, Any]) -> EnvContext:
    train_env, default_params = build_craftax_env(config, config["NUM_ENVS"])
    eval_env, _ = build_craftax_env(config, config["TEST_NUM_ENVS"])

    dummy_env = make_craftax_env_from_name(config["ENV_NAME"], auto_reset=True)
    test_num_steps = config.get("TEST_NUM_STEPS")

    return EnvContext(
        train_env=train_env,
        eval_env=eval_env,
        env_params=None,
        obs_shape=tuple(dummy_env.observation_space(default_params).shape),
        action_dim=dummy_env.action_space(default_params).n,
        test_num_steps=int(
            default_params.max_timesteps if test_num_steps is None else test_num_steps
        ),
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
    log_achievements: bool,
) -> dict[str, jax.Array]:
    completed = infos["returned_episode"].astype(jnp.float32)
    done_count = completed.sum()

    metrics = {
        "returned_episode_returns": safe_mean(
            (infos["returned_episode_returns"] * completed).sum(),
            done_count,
        ),
        "returned_episode_lengths": safe_mean(
            (infos["returned_episode_lengths"] * completed).sum(),
            done_count,
        ),
        "done_episodes": done_count / n_envs,
    }

    if log_achievements:
        for key, value in infos.items():
            if "achievement" in key.lower():
                metrics[key] = safe_mean((value * completed).sum(), done_count)

    return metrics


def make_train(
    config: dict[str, Any],
    env_context: EnvContext,
    network: QNetwork,
):
    env = env_context.train_env
    env_params = env_context.env_params
    _, lr_scheduler = make_optimizer(config)

    def current_lr(grad_steps: int) -> jax.Array:
        if config.get("LR_LINEAR_DECAY", False):
            return lr_scheduler(grad_steps)
        return jnp.asarray(config["LR"], dtype=jnp.float32)

    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=max(1, int(config["EPS_DECAY"] * config["NUM_UPDATES_DECAY"])),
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
        return env.reset(rng, env_params)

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
            next_obs, next_env_state, reward, done, info = env.step(
                env_rng,
                env_state,
                action,
                env_params,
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
        lambda_targets = jnp.concatenate(
            (targets, bootstrap_returns[jnp.newaxis]),
            axis=0,
        )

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
                    if config["USE_QLAMBDA"]:
                        q_values = network.apply({"params": params}, minibatch.obs)
                        target_values = target
                    else:
                        all_q_values = network.apply(
                            {"params": params},
                            jnp.concatenate((minibatch.obs, minibatch.next_obs), axis=0),
                        )
                        split_index = minibatch.obs.shape[0]
                        q_values = all_q_values[:split_index]
                        next_q_values = jax.lax.stop_gradient(all_q_values[split_index:])
                        target_values = (
                            minibatch.reward
                            + (1.0 - minibatch.done)
                            * config["GAMMA"]
                            * jnp.max(next_q_values, axis=-1)
                        )

                    chosen_q_values = jnp.take_along_axis(
                        q_values,
                        minibatch.action[..., None],
                        axis=-1,
                    ).squeeze(axis=-1)
                    loss = 0.5 * jnp.square(chosen_q_values - target_values).mean()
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

        env_metrics = summarize_episode_metrics(
            infos,
            config["NUM_ENVS"],
            log_achievements=config.get("LOG_ACHIEVEMENTS", False),
        )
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
    env = env_context.eval_env
    env_params = env_context.env_params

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
        last_obs, env_state = env.reset(reset_rng, env_params)
        returns = {
            "running_returns": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
            "running_lengths": jnp.zeros((config["TEST_NUM_ENVS"],), dtype=jnp.float32),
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
            next_obs, next_env_state, reward, done, _ = env.step(
                env_rng,
                eval_env_state,
                action,
                env_params,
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


def make_wandb_run_name(config: dict[str, Any]) -> str:
    return f"{config['ALG_NAME']}_{config['ENV_NAME']}"


def save_params_npz(save_path: Path, params: Any):
    flat_params = traverse_util.flatten_dict(serialization.to_state_dict(params))
    np.savez(
        save_path,
        **{"__".join(path): np.asarray(value) for path, value in flat_params.items()},
    )


def maybe_save_model(config: dict[str, Any], seed: int, train_state: CustomTrainState):
    save_root = config.get("SAVE_PATH")
    if not save_root:
        return

    save_dir = Path(save_root) / config["ENV_NAME"]
    save_dir.mkdir(parents=True, exist_ok=True)
    config_path = save_dir / f"{config['ALG_NAME']}_{config['ENV_NAME']}_seed{seed}.yaml"
    params_path = save_dir / f"{config['ALG_NAME']}_{config['ENV_NAME']}_seed{seed}.npz"

    OmegaConf.save(
        OmegaConf.create(config),
        config_path,
    )
    save_params_npz(params_path, train_state.params)


def single_run(config: dict[str, Any]):
    config = prepare_config(config)
    env_context = make_env(config)
    network = QNetwork(
        action_dim=env_context.action_dim,
        hidden_size=config.get("HIDDEN_SIZE", 1024),
        num_layers=config.get("NUM_LAYERS", 4),
        norm_input=config.get("NORM_INPUT", False),
    )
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
        tags=[config["ALG_NAME"].upper(), config["ENV_NAME"].upper(), "CRAFTAX"],
        config=config,
        mode=config["WANDB_MODE"],
    )
    wandb.define_metric("env/*", step_metric="env/env_step")
    wandb.define_metric("algo/*", step_metric="env/env_step")
    wandb.define_metric("eval/*", step_metric="env/env_step")

    eval_interval_updates = max(1, int(config["NUM_UPDATES"] * config["TEST_INTERVAL"]))
    log_interval_updates = max(1, int(config.get("WANDB_LOG_INTERVAL", 1)))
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
            should_log_train = (
                update_idx % log_interval_updates == 0
                or update_idx == config["NUM_UPDATES"]
            )
            should_eval = config.get("TEST_DURING_TRAINING", True) and (
                update_idx % eval_interval_updates == 0
                or update_idx == config["NUM_UPDATES"]
            )

            if should_log_train and config["WANDB_MODE"] != "disabled":
                wandb.log(flatten_metric_groups(train_metrics), step=log_step)

            if should_eval:
                rng, eval_rng = jax.random.split(rng)
                eval_metrics = jax.block_until_ready(evaluator(train_state, eval_rng))
                eval_metrics = jax.tree_util.tree_map(
                    lambda value: float(np.asarray(value)),
                    eval_metrics,
                )
                if config["WANDB_MODE"] != "disabled":
                    wandb.log(
                        {f"eval/{key}": value for key, value in eval_metrics.items()},
                        step=log_step,
                    )
                print(
                    f"[Seed {seed}] Update {update_idx}/{config['NUM_UPDATES']}: "
                    f"train_return={train_metrics['env']['returned_episode_returns']:.3f}, "
                    f"eval_return={eval_metrics['returned_episode_returns']:.3f}"
                )
            elif should_log_train:
                print(
                    f"[Seed {seed}] Update {update_idx}/{config['NUM_UPDATES']}: "
                    f"train_return={train_metrics['env']['returned_episode_returns']:.3f}"
                )

        maybe_save_model(config, seed, train_state)

    print(f"Total runtime: {time.time() - total_t0:.2f}s")
    wandb.finish()


@hydra.main(
    version_base=None,
    config_path="../../configs/craftax",
    config_name="pqn_craftax",
)
def main(config):
    config = OmegaConf.to_container(config, resolve=True)
    print("Config:\n", OmegaConf.to_yaml(OmegaConf.create(config)))
    single_run(config)


if __name__ == "__main__":
    main()

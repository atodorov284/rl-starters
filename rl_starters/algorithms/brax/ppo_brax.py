"""
Single-file PPO implementation for continuous Brax environments.

Structure:
1. Models and train state
2. Config and environment builders
3. Optimizer and state creation
4. Train and evaluation function builders
5. Experiment runner and Hydra entrypoint
"""

import time
from dataclasses import dataclass
from typing import Any, NamedTuple

import distrax
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb
from rl_starters.utils import (
    BraxGymnaxWrapper,
    ClipAction,
    LogVecWrapper,
    NormalizeVecObservation,
    NormalizeVecReward,
    TransformObservation,
    VecEnv,
)


def split_actor_critic_obs(obs: Any) -> tuple[jax.Array, jax.Array]:
    if isinstance(obs, dict):
        return obs["actor"], obs["critic"]
    return obs, obs


def make_dummy_observation(
    obs_shape: tuple[int, ...],
    normalize_env: bool,
) -> Any:
    dummy_obs = jnp.zeros((1, *obs_shape), dtype=jnp.float32)
    if normalize_env:
        return {"actor": dummy_obs, "critic": dummy_obs}
    return dummy_obs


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


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs.

    Top-level param names are prefixed with "actor"/"critic" (plus the actor's
    "log_std"); `param_group` relies on this to split params between networks.
    """

    action_dim: int
    actor_hidden_sizes: tuple[int, ...] = (256, 256)
    critic_hidden_sizes: tuple[int, ...] = (256, 256)

    @nn.compact
    def __call__(self, obs: Any):
        actor_obs, critic_obs = split_actor_critic_obs(obs)

        actor_hidden = actor_obs
        for i, size in enumerate(self.actor_hidden_sizes):
            actor_hidden = nn.Dense(
                size,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name=f"actor_{i}",
            )(actor_hidden)
            actor_hidden = nn.tanh(actor_hidden)
        actor_mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_mean",
        )(actor_hidden)
        actor_log_std = self.param(
            "log_std",
            nn.initializers.zeros,
            (self.action_dim,),
        )
        pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_log_std))

        critic_hidden = critic_obs
        for i, size in enumerate(self.critic_hidden_sizes):
            critic_hidden = nn.Dense(
                size,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name=f"critic_{i}",
            )(critic_hidden)
            critic_hidden = nn.tanh(critic_hidden)
        value = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="critic_value",
        )(critic_hidden)

        return pi, jnp.squeeze(value, axis=-1)


def param_group(name: str) -> str:
    return "critic" if name.startswith("critic") else "actor"


def split_params(params: Any) -> dict[str, dict[str, Any]]:
    groups = {"actor": {}, "critic": {}}
    for name, value in params.items():
        groups[param_group(name)][name] = value
    return groups


def param_labels(params: Any) -> Any:
    return jax.tree_util.tree_map_with_path(
        lambda path, _: param_group(path[0].key),
        params,
    )


def count_params(params: Any) -> int:
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: Any
    info: Any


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
    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config[
        "NUM_MINIBATCHES"
    ] == 0, "NUM_MINIBATCHES must divide NUM_STEPS * NUM_ENVS"
    default_hidden_sizes = [config.get("HIDDEN_SIZE", 256)] * config.get(
        "NUM_LAYERS", 2
    )
    config["ACTOR_HIDDEN_SIZES"] = tuple(
        int(size) for size in config.get("ACTOR_HIDDEN_SIZES", default_hidden_sizes)
    )
    config["CRITIC_HIDDEN_SIZES"] = tuple(
        int(size) for size in config.get("CRITIC_HIDDEN_SIZES", default_hidden_sizes)
    )
    if config.get("TEST_NUM_ENVS") is None:
        config["TEST_NUM_ENVS"] = config["NUM_ENVS"]
    if config.get("TEST_NUM_STEPS") is None:
        config["TEST_NUM_STEPS"] = 1000
    return config


def make_env(config: dict[str, Any]) -> EnvContext:
    train_env = BraxGymnaxWrapper(config["ENV_NAME"])
    train_env = ClipAction(train_env)
    train_env = VecEnv(train_env)
    train_env = LogVecWrapper(train_env)
    if config.get("NORMALIZE_ENV", False):
        train_env = TransformObservation(
            train_env,
            lambda obs: {"actor": obs, "critic": obs},
        )
        train_env = NormalizeVecObservation(train_env)
        train_env = NormalizeVecReward(train_env, config["GAMMA"])

    eval_env = BraxGymnaxWrapper(config["ENV_NAME"])
    eval_env = ClipAction(eval_env)
    eval_env = VecEnv(eval_env)
    eval_env = LogVecWrapper(eval_env)

    return EnvContext(
        train_env=train_env,
        eval_env=eval_env,
        env_params=None,
        obs_shape=tuple(eval_env.observation_space(None).shape),
        action_dim=int(eval_env.action_space(None).shape[0]),
        test_num_steps=int(config["TEST_NUM_STEPS"]),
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
        end_value=float(config.get("LR_END", 0.0)),
        transition_steps=decay_steps,
    )
    learning_rate = (
        lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]
    )

    # Actor and critic get separate gradient clipping and Adam states, so a
    # large critic gradient can't eat the actor's share of the clipping budget.
    def network_tx():
        return optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=learning_rate, eps=1e-5),
        )

    tx = optax.multi_transform(
        {"actor": network_tx(), "critic": network_tx()},
        param_labels,
    )
    return tx, lr_scheduler


def make_train_state(
    config: dict[str, Any],
    network: ActorCritic,
    obs_shape: tuple[int, ...],
    rng: jax.Array,
) -> CustomTrainState:
    dummy_obs = make_dummy_observation(
        obs_shape,
        normalize_env=config.get("NORMALIZE_ENV", False),
    )
    variables = network.init(rng, dummy_obs)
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
):
    env = env_context.train_env
    env_params = env_context.env_params
    _, lr_scheduler = make_optimizer(config)

    def current_lr(grad_steps: int) -> jax.Array:
        if config.get("LR_LINEAR_DECAY", False):
            return lr_scheduler(grad_steps)
        return jnp.asarray(config["LR"], dtype=jnp.float32)

    def reset_env(rng, n_envs):
        return env.reset(jax.random.split(rng, n_envs), env_params)

    def step_env(rng, env_state, action, n_envs):
        return env.step(jax.random.split(rng, n_envs), env_state, action, env_params)

    def init_exploration(rng):
        return reset_env(rng, config["NUM_ENVS"])

    def train_update(train_state, expl_state, rng):
        def _step_env(carry, _):
            current_train_state, env_state, last_obs, step_rng = carry
            step_rng, action_rng, env_rng = jax.random.split(step_rng, 3)

            pi, value = network.apply({"params": current_train_state.params}, last_obs)
            action = pi.sample(seed=action_rng)
            log_prob = pi.log_prob(action)

            next_obs, next_env_state, reward, done, info = step_env(
                env_rng,
                env_state,
                action,
                config["NUM_ENVS"],
            )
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
                grad_groups = split_params(grads)
                return inner_state, (
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    approx_kl,
                    clip_fraction,
                    optax.global_norm(grad_groups["actor"]),
                    optax.global_norm(grad_groups["critic"]),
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
            actor_grad_norms,
            critic_grad_norms,
        ) = metric_tensors
        train_state = train_state.replace(n_updates=train_state.n_updates + 1)

        env_metrics = summarize_episode_metrics(traj_batch.info, config["NUM_ENVS"])
        env_metrics.update(
            {
                "env_step": train_state.timesteps,
                "update_step": train_state.n_updates,
            }
        )
        algo_metrics = {
            "loss": losses.mean(),
            "policy_loss": policy_losses.mean(),
            "value_loss": value_losses.mean(),
            "entropy": entropies.mean(),
            "approx_kl": approx_kls.mean(),
            "clip_fraction": clip_fractions.mean(),
            "actor_grad_norm": actor_grad_norms.mean(),
            "critic_grad_norm": critic_grad_norms.mean(),
            "grad_steps": train_state.grad_steps,
            "lr": current_lr(train_state.grad_steps),
            "action_std": jnp.exp(train_state.params["log_std"]).mean(),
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
):
    env = env_context.eval_env
    env_params = env_context.env_params

    def reset_env(rng, n_envs):
        return env.reset(jax.random.split(rng, n_envs), env_params)

    def step_env(rng, env_state, action, n_envs):
        return env.step(jax.random.split(rng, n_envs), env_state, action, env_params)

    def evaluate(train_state, train_env_state, rng):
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
            pi, _ = network.apply({"params": train_state.params}, current_obs)
            action = pi.mode()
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
    if config.get("RUN_NAME"):
        return config["RUN_NAME"]
    actor = "x".join(str(s) for s in config["ACTOR_HIDDEN_SIZES"])
    critic = "x".join(str(s) for s in config["CRITIC_HIDDEN_SIZES"])
    return f"{config['ALG_NAME']}_{config['ENV_NAME']}_a{actor}_c{critic}"


def single_run(config: dict[str, Any]):
    config = prepare_config(config)
    env_context = make_env(config)
    network = ActorCritic(
        action_dim=env_context.action_dim,
        actor_hidden_sizes=config["ACTOR_HIDDEN_SIZES"],
        critic_hidden_sizes=config["CRITIC_HIDDEN_SIZES"],
    )
    param_groups = split_params(
        make_train_state(
            config, network, env_context.obs_shape, jax.random.PRNGKey(0)
        ).params
    )
    config["ACTOR_PARAMS"] = count_params(param_groups["actor"])
    config["CRITIC_PARAMS"] = count_params(param_groups["critic"])
    print(
        f"Actor params: {config['ACTOR_PARAMS']}, "
        f"critic params: {config['CRITIC_PARAMS']}"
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
        tags=[config["ALG_NAME"].upper(), config["ENV_NAME"].upper(), "BRAX"],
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
    config_path="../../configs/brax",
    config_name="ppo_brax",
)
def main(config):
    config = OmegaConf.to_container(config, resolve=True)
    print("Config:\n", OmegaConf.to_yaml(OmegaConf.create(config)))
    single_run(config)


if __name__ == "__main__":
    main()

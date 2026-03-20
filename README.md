## Tuned, single-file RL starter files

This repository presents a collection of tuned single-file Jax algorithms from other popular repositories with a common interface. In particular, much of the inspiration has been taken from the following libraries, and full credit goes to them. The only contribution of this repository is unifying these already existing codebases in a common interface.
- Matteo Gallici and their [purejaxql](https://github.com/mttga/purejaxql/tree/main) repository.
- Chris Lu and their [PureJaxRL](https://github.com/luchris429/purejaxrl/tree/main) repository.



This repository is organized as follows:

- each algorithm lives in a single implementation file
- canonical entrypoints live under `rl_starters/algorithms/<env-family>/`
- the only shared code is limited to wrappers and environment utilities in [`rl_starters/utils.py`]
- configs live under `rl_starters/configs/<env-family>/`
- all logging is done using Hydra and is comparable in `wandb`.

The goal is to keep implementations self-contained, fast (through Jax jitting), and easy to use as starter files.

## Philosophy

There is no shared trainer package and no shared experimental setup on purpose. I believe large repositories often slow down the chain of thought by having to deal with implementation details and abstraction. This can, of course, be useful for further experimentation and a more industrial setting, however, single-file, already-tuned, extremely fast implementations can be very useful for initial experimentation with raw ideas. This, in turn, requires a lot of maintenance, is prone to bugs, and harder to scale and refactor.

Each file follows the same high-level shape, which gives a consistent interface without hiding algorithmic logic:

1. miscellaneous functions, often to ensure compatibility
2. model definitions
3. transition and train-state definitions
4. `prepare_config`
5. `make_env`
6. `make_optimizer`
7. `make_train_state`
8. `make_train`
9. `make_evaluator`
10. `single_run`
11. Hydra `main`

## Layout

```text
rl_starters/
  algorithms/
    gymnax/
      pqn_gymnax.py
      ppo_discrete_gymnax.py
      dqn_gymnax.py
    brax/
      ppo_brax.py
      pqn_brax.py
  configs/
    gymnax/
      pqn_gymnax.yaml
      ppo_discrete_gymnax.yaml
      dqn_gymnax.yaml
    brax/
      ppo_brax.yaml
      pqn_brax.yaml
  utils.py
```

Run the files under `rl_starters/algorithms/` directly. That is the canonical interface for the repository.

## Setup

This repository is meant to be used with `uv`.

```bash
uv sync
uv pip install -e .
```

`uv sync` installs the locked dependencies, and `uv pip install -e .` installs the local `rl_starters` package in editable mode so direct script execution like `uv run python rl_starters/algorithms/...` works.

If you want to confirm the environment is usable:

```bash
uv run python -c "import jax; print(jax.devices())"
```

## Running

Use direct entrypoints under `rl_starters/algorithms/`:

```bash
uv run python rl_starters/algorithms/gymnax/pqn_gymnax.py
uv run python rl_starters/algorithms/gymnax/ppo_discrete_gymnax.py
uv run python rl_starters/algorithms/gymnax/dqn_gymnax.py
uv run python rl_starters/algorithms/brax/ppo_brax.py
uv run python rl_starters/algorithms/brax/pqn_brax.py
```

Hydra overrides are passed on the command line:

```bash
uv run python rl_starters/algorithms/gymnax/pqn_gymnax.py ENV_NAME=CartPole-v1 WANDB_MODE=disabled
uv run python rl_starters/algorithms/gymnax/ppo_discrete_gymnax.py ENV_NAME=CartPole-v1 TOTAL_TIMESTEPS=100000 WANDB_MODE=disabled
uv run python rl_starters/algorithms/brax/ppo_brax.py ENV_NAME=hopper NUM_ENVS=256 TOTAL_TIMESTEPS=1000000 WANDB_MODE=disabled
uv run python rl_starters/algorithms/brax/pqn_brax.py ENV_NAME=hopper NUM_ENVS=256 TOTAL_TIMESTEPS=1000000 WANDB_MODE=disabled
```

## W&B Conventions

W&B logging is standardized across the canonical files:

- `env/*` for rollout and environment progress
- `algo/*` for optimization and algorithm-specific values
- `eval/*` for evaluation

Run metadata is standardized too:

- `ALG_NAME` is the canonical algorithm name, for example `pqn`, `ppo_discrete`, `dqn`, or `ppo_brax`
- W&B run names are always `ALG_NAME + "_" + ENV_NAME`
- `WANDB_GROUP` can be set in config to group related runs together

Typical environment metrics include:

- `env/env_step`
- `env/update_step`
- `env/returned_episode_returns`
- `env/returned_episode_lengths`
- `env/done_episodes`
- `env/sps`
- `env/walltime`

Evaluation metrics live under `eval/*`, and algorithm-specific losses and schedules live under `algo/*`.

## Current Status

The canonical single-file pattern is currently used by:

- [`rl_starters/algorithms/gymnax/pqn_gymnax.py`](/Users/atodrv/Documents/PersonalProjects/rl-starters/rl_starters/algorithms/gymnax/pqn_gymnax.py)
- [`rl_starters/algorithms/gymnax/ppo_discrete_gymnax.py`](/Users/atodrv/Documents/PersonalProjects/rl-starters/rl_starters/algorithms/gymnax/ppo_discrete_gymnax.py)
- [`rl_starters/algorithms/gymnax/dqn_gymnax.py`](/Users/atodrv/Documents/PersonalProjects/rl-starters/rl_starters/algorithms/gymnax/dqn_gymnax.py)
- [`rl_starters/algorithms/brax/ppo_brax.py`](/Users/atodrv/Documents/PersonalProjects/rl-starters/rl_starters/algorithms/brax/ppo_brax.py)
- [`rl_starters/algorithms/brax/pqn_brax.py`](/Users/atodrv/Documents/PersonalProjects/rl-starters/rl_starters/algorithms/brax/pqn_brax.py)

The remaining older files should be migrated to this shape rather than introducing new shared runtime layers.

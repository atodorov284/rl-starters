See [Haukur's notes](./haukurs_notes/index.md) for the project notes.

## Tuned, single-file RL starter files

This repository presents a collection of tuned single-file Jax algorithms from other popular repositories with a common interface. In particular, much of the inspiration has been taken from the following libraries, and full credit goes to them. The only contribution of this repository is unifying these already existing codebases in a common interface.
- Matteo Gallici and their [purejaxql](https://github.com/mttga/purejaxql/tree/main) repository.
- Chris Lu and their [PureJaxRL](https://github.com/luchris429/purejaxrl/tree/main) repository.



This repository is organized as follows:

- each algorithm lives in a single implementation file
- entrypoints are under `rl_starters/algorithms/<env-family>/`
- the only shared code is limited to wrappers and environment utilities in `rl_starters/utils.py`
- configs live under `rl_starters/configs/<env-family>/`
- all logging is done using Hydra and is comparable in `wandb`.

## Philosophy

There is no shared trainer package and no shared experimental setup on purpose. I believe large repositories often slow down the chain of thought by having to deal with implementation details and abstraction. This can, of course, be useful for further experimentation and a more industrial setting, however, single-file, already-tuned, extremely fast implementations can be very useful for initial experimentation with raw ideas. This, in turn, requires a lot of maintenance, is prone to bugs, and harder to scale and refactor. The goal of this repository is to be cloned, have its files deleted, modified, integrated in pipelines, and so on.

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
    mujoco_playground/
      pqn_mujoco_playground.py
    craftax/
      pqn_craftax.py
    minatar/
      pqn_minatar.py
    minigrid/
      ppo_minigrid.py
  configs/
    gymnax/
      pqn_gymnax.yaml
      ppo_discrete_gymnax.yaml
      dqn_gymnax.yaml
    brax/
      ppo_brax.yaml
      pqn_brax.yaml
    mujoco_playground/
      dm_control.yaml
      mjc_locomotion.yaml
      mjc_manipulation.yaml
    craftax/
      pqn_craftax.yaml
    minatar/
      pqn_minatar.yaml
    minigrid/
      ppo_minigrid.yaml
  utils.py
```

## Supported Algorithms and Environments

| Algorithm | Supported environments | Tuned | Done | Walltime (L40S)
| --- | --- | --- | --- | --- |
| `pqn_gymnax.py` | Gymnax discrete environments | Yes | [x] | <5s |
| `ppo_discrete_gymnax.py` | Gymnax discrete environments | Yes | [x] | <5s |
| `dqn_gymnax.py` | Gymnax discrete environments | Yes | [x] | <5s |
| `ppo_brax.py` | All Brax environments | Yes | [x] | 150-200s |
| `pqn_brax.py` | All Brax environments | [To Do] | [x] | 150-200s |
| `pqn_mujoco_playground.py` | MuJoCo Playground DM Control, locomotion, and manipulation environments | Yes | [x] | [To Do] |
| `pqn_craftax.py` | Craftax symbolic and pixel environments | [To Do] | [x] | [To Do] |
| `ppo_minigrid.py` | Navix Minigrid environments | Yes | [x] | [To Do] |
| `ppo_minigrid_continual.py` | Continual Navix Minigrid environments | Yes | [x] | [To Do] |
| `ppo_atari.py` | All 57 Atari environments | [To Do] | [To Do] | [To Do] |
| `pqn_atari.py` | All 57 Atari environments | [To Do] | [To Do] |[To Do]  |
| `ppo_minatar.py` | Gymnax MinAtar environments | [To Do] | [To Do] |[To Do]  |
| `pqn_minatar.py` | Gymnax MinAtar environments | [To Do] | [x] | [To Do] |


Gymnax discrete environments: Acrobot-v1, CartPole-v1, MountainCar-v0, Asterix-MinAtar, Breakout-MinAtar, Freeway-MinAtar, SpaceInvaders-MinAtar, Catch-bsuite, DeepSea-bsuite, MemoryChain-bsuite, UmbrellaChain-bsuite, DiscountingChain-bsuite, MNISTBandit-bsuite, SimpleBandit-bsuite, FourRooms-misc, Pong-misc.

Note that MinAtar-Gymnax environments are more suited for CNN-based neural networks as in `pqn_minatar.py` and `ppo_minatar.py`.

Brax environments: Ant, Fast, HalfCheetah, Hopper, Humanoid, HumanoidStandup, InvertedDoublePendulum, InvertedPendulum, Pusher, Reacher, Swimmer, Walker2d.

MuJoCo Playground environments: configured starter profiles are `dm_control.yaml`, `mjc_locomotion.yaml`, and `mjc_manipulation.yaml`. They use MJX `impl: jax` by default for CPU/GPU portability; CUDA/Warp users can override `ENV_KWARGS.config_overrides.impl=warp`.

Craftax environments: Craftax-Symbolic-v1, Craftax-Pixels-v1, Craftax-Classic-Symbolic-v1, Craftax-Classic-Pixels-v1.

MiniGrid environments: Navix environments such as Navix-Empty-5x5-v0.

Since MiniGrid environments can be made to have the same observation space through `OBSERVATION_MODE: "symbolic_first_person"`, they are useful for fast benchmarking of continual or curriculum learning so only that only a single head is required. In `ppo_minigrid_continual.py`, there is the option to pass the task ID or not, and evaluation also happens on all seen tasks so far.



## Setup

This repository is meant to be used with `uv`. See [Astral](https://docs.astral.sh/uv/#installation) for more info. To install all dependencies, do:

```bash
uv sync
```

If you are on Linux, `jax[cuda]` will automatically be installed. [To Do: separate accelerator environments]
 
If you want to confirm the environment is usable:

```bash
uv run python -c "import jax; print(jax.devices())"
```

## Running

Use the direct entrypoints under `rl_starters/algorithms/`:

```bash
uv run python rl_starters/algorithms/gymnax/pqn_gymnax.py
uv run python rl_starters/algorithms/gymnax/ppo_discrete_gymnax.py
uv run python rl_starters/algorithms/gymnax/dqn_gymnax.py
uv run python rl_starters/algorithms/brax/ppo_brax.py
uv run python rl_starters/algorithms/brax/pqn_brax.py
uv run python rl_starters/algorithms/mujoco_playground/pqn_mujoco_playground.py
uv run python rl_starters/algorithms/craftax/pqn_craftax.py
uv run python rl_starters/algorithms/minatar/pqn_minatar.py
uv run python rl_starters/algorithms/minigrid/ppo_minigrid.py
```

Hydra overrides are passed on the command line:

```bash
uv run python rl_starters/algorithms/gymnax/pqn_gymnax.py ENV_NAME=CartPole-v1 WANDB_MODE=disabled
uv run python rl_starters/algorithms/gymnax/ppo_discrete_gymnax.py ENV_NAME=CartPole-v1 TOTAL_TIMESTEPS=100000 
uv run python rl_starters/algorithms/brax/ppo_brax.py ENV_NAME=hopper NUM_ENVS=256 TOTAL_TIMESTEPS=1000000
uv run python rl_starters/algorithms/mujoco_playground/pqn_mujoco_playground.py --config-name dm_control ENV_NAME=CartpoleBalance WANDB_MODE=disabled
uv run python rl_starters/algorithms/mujoco_playground/pqn_mujoco_playground.py ENV_NAME=Go1Footstand WANDB_MODE=disabled
uv run python rl_starters/algorithms/craftax/pqn_craftax.py ENV_NAME=Craftax-Symbolic-v1 WANDB_MODE=disabled
uv run python rl_starters/algorithms/minatar/pqn_minatar.py ENV_NAME=Asterix-MinAtar WANDB_MODE=disabled
uv run python rl_starters/algorithms/minigrid/ppo_minigrid.py ENV_NAME=Navix-Empty-5x5-v0 WANDB_MODE=disabled
```

## W&B Conventions

W&B logging is standardized across the implementations:

- `env/*` for rollout and environment progress
- `algo/*` for optimization and algorithm-specific values
- `eval/*` for evaluation

Run metadata is standardized too:

- `ALG_NAME` is the algorithm name, for example `pqn`, or `ppo`.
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

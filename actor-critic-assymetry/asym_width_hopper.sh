#!/usr/bin/env bash
# Sweep different actor/critic asymmetries (hidden width, depth 2).
# Run names are auto-generated as ppo_<env>_a<actor>_c<critic>.
# One script per experiment; each experiment gets its own wandb group.

# Stop the whole sweep if any run fails (including Ctrl+C).
set -e

GROUP="asym-width-hopper-v1"

# The system CUDA 12.2 in LD_LIBRARY_PATH shadows the newer CUDA libs bundled
# with jax[cuda] and breaks GPU init (cuSPARSE not found), so drop it.
unset LD_LIBRARY_PATH

# "actor_width critic_width"
SIZES=(
  # actor > critic
  "1024 64"
  "512 128"
  # actor == critic
  "256 256"
  # critic > actor
  "64 1024"
  "128 512"
)

for pair in "${SIZES[@]}"; do
  read -r actor critic <<< "$pair"
  uv run python -m rl_starters.algorithms.brax.ppo_brax \
    "ACTOR_HIDDEN_SIZES=[$actor,$actor]" \
    "CRITIC_HIDDEN_SIZES=[$critic,$critic]" \
    "WANDB_GROUP=$GROUP"
done

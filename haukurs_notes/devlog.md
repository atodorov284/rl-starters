
01.12.2026:

This is a jax environment, runs pretty fast on cpu, no need to try to run on "mps"

Actor/critic sizes in ppo_brax are now set separately (ACTOR_HIDDEN_SIZES / CRITIC_HIDDEN_SIZES),
with separate grad clipping + Adam per network (optax.multi_transform).

TODO: VF_COEF scales the critic loss, and a bigger critic may want a different value.
Either keep VF_COEF fixed across a size sweep (and say so), or sweep it jointly with the sizes,
otherwise a size effect could really be a VF_COEF mismatch.


To set sizes from the command line:
```
uv run python -m rl_starters.algorithms.brax.ppo_brax 'ACTOR_HIDDEN_SIZES=[64,64]' 'CRITIC_HIDDEN_SIZES=[1024,1024]'
```
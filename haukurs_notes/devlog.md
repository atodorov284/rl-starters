# Haukur's Labbook

## 01.12.2026: Setup and first look

This is a jax environment, runs pretty fast on cpu, no need to try to run on "mps"

Actor/critic sizes in ppo_brax are now set separately (ACTOR_HIDDEN_SIZES / CRITIC_HIDDEN_SIZES),
with separate grad clipping + Adam per network (optax.multi_transform).

TODO: VF_COEF scales the critic loss, and a bigger critic may want a different value.
Either keep VF_COEF fixed across a size sweep (and say so), or sweep it jointly with the sizes,
otherwise a size effect could really be a VF_COEF mismatch.


To set sizes from the command line:
```
uv run python -m rl_starters.algorithms.brax.ppo_brax 'ACTOR_uIDDEN_SIZES=[64,64]' 'CRITIC_HIDDEN_SIZES=[1024,1024]'
```

## 03.12.2026: Does actor/critic size asymmetry affect PPO performance? ((Brax)

QUESTION
Does the relative capacity of the actor and critic affect PPO on Brax, independent of total size?

HYPOTHESIS
H1: A critic larger than the actor helps, because value estimation is the harder regression problem
    and a better critic gives lower-variance advantages.
H0: Only total capacity or the width of the smaller network matters. Asymmetry itself has no effect.

- I think that symmetric actor-critics will work well (that's what we know from before). And I think that a smaller actor will also work well, but if it is too small it might overfit the critic (like we saw in the paper "optimistic critics can empover small actors"). I think that a larger actor will make the policy overfit, and the critic might underfit (not have the capacity). I also think there might be no sweet spot there, or advantage of a slightly larger actor and a smaller critic

METHOD
- Independent variable: (actor width, critic width), depth fixed at 2.
    actor > critic: 1024/64, 512/128
    actor = critic: 256/256   <- control
    critic > actor: 64/1024, 128/512
- Held fixed: everything else in configs/brax/ppo_brax.yaml (LR 3e-4, VF_COEF 0.5, ENT_COEF 0,
  CLIP_EPS 0.2, 5e7 timesteps), same env.
- Dependent variables: eval return (final and learning curve), plus critic value loss and grad norms.
- Seeds: only 1 seed, seed=0 for all runs. This is just for quick testing, but can't rule out random error.
- Script: actor-critic-assymetry/asym_width_hopper.sh, wandb project actor-critic-asymmetry, run names
  ppo_<env>_a<actor>_c<critic>.

CONTROLS AND CONFOUNDS
- VF_COEF kept fixed at 0.5, not swept. Reasoning: actor and critic are separate networks with separate
  Adam and grad clipping, and Adam is roughly invariant to loss scale, so VF_COEF should barely matter.
  The one exception is the critic grad norm exceeding MAX_GRAD_NORM. This comes from reading the code and
  has NOT been tested. Check the logged grad norms to confirm.
- Known confound: the critic may want a different LR from the actor at different sizes. Not controlled here.
  If results look size-dependent, this is the first thing to rule out.
- The 256/256 control has a different total parameter count from the asymmetric pairs, so "asymmetry"
  and "total capacity" are partly mixed up. A follow-up could match total parameters.

RESULTS
Env: hopper, 5e7 timesteps, 1 seed (SEED=0) per config. All 5 runs finished.
Eval return (TEST_NUM_ENVS=128, 21 eval points per run). "last5" = mean of last 5 evals, "mean" = mean over
the whole curve (a rough speed-of-learning measure).

| actor/critic | case             | final  | last5  | max    | mean   |
|--------------|------------------|--------|--------|--------|--------|
| 1024/64      | actor > critic   | 2343   | 2302   | 2366   | 1632   |
| 512/128      | actor > critic   | 2445   | 2374   | 2450   | 1914   |
| 256/256      | equal (control)  | 2361   | 2291   | 2368   | 1769   |
| 128/512      | critic > actor   | 1397   | 1393   | 1412   | 1370   |
| 64/1024      | critic > actor   | 2104   | 2306   | 2536   | 2121   |

Grad norms (MAX_GRAD_NORM = 0.5): critic grad norm max over training was 0.05-0.14 in every run, so the
critic was never clipped. Actor grad norm median was 1.4-7.1, i.e. the actor is always clipped.
Final value loss: 0.029 (1024/64), 0.009 (512/128), 0.034 (256/256), 0.004 (128/512), 0.017 (64/1024).

Observations (no interpretation yet):
- 4 of 5 configs end at about 2300-2450 final return, including the 256/256 control. The spread among them
  (~150) is probably within seed noise, but I only have 1 seed so I can't say.
- 128/512 is the clear outlier: ~1400 and flat (last5 1393, max 1412), roughly 900 below the control.
- 64/1024 reaches the highest max (2536) and learns fastest (highest curve mean, 2121), but its final eval
  (2104) is below its last5 (2306), so it is still noisy at the end.
- The critic is never clipped, so the VF_COEF/clipping concern from CONTROLS AND CONFOUNDS did not apply
  here: the critic gradients are well below 0.5.
- Actor grad norm is high (median 7.1) for the worst run (128/512) and lowest (1.4) for 64/1024. The
  sign of that relation is unexplained.

INTERPRETATION
Inconclusive. Neither H1 nor H0 is supported or ruled out.
- 4 of 5 configs end at about the same return, so asymmetry made no clear difference on hopper.
- The critic > actor runs disagree with each other (64/1024 best learner, 128/512 worst), which looks like
  seed noise, not an effect of critic size. 1 seed per config can't settle it.
- Hopper may be too easy (possible ceiling at ~2400), so it may not be able to tell the configs apart.
Would change my mind: consistent results over several seeds, or a harder env where capacity matters.

NEXT
- rerun with multiple seeds (at least 128/512 and 64/1024, ideally all)
- try a harder env than hopper
- possible follow-ups: critic-specific LR, matched total parameters
- DONE: checked critic grad norm vs MAX_GRAD_NORM (critic never clipped)
- wandb: group runs per sweep/experiment, not just by project. WANDB_GROUP is currently one fixed value
  ("actor-critic-asymmetry-official") for everything, so different sweeps get mixed together. Set a distinct
  WANDB_GROUP per sweep (e.g. in the experiment script) so seeds and configs from one experiment can be compared cleanly.

---
SETUP NOTES (engineering, not results)
- wandb run names were hardcoded to {ALG_NAME}_{ENV_NAME}. Now include sizes; override with RUN_NAME=...
- asym_width_hopper.sh uses `set -e` (stops the sweep on failure or Ctrl+C) and `unset LD_LIBRARY_PATH`.
- WSL gotcha: LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64 shadows jax[cuda]'s bundled CUDA libs
  ("Unable to load cuSPARSE ... Falling back to cpu"). The "kernel mode driver version X.Y.Z"
  errors are harmless WSL noise.
- wandb login: `uv run wandb login`, key from wandb.ai/authorize.

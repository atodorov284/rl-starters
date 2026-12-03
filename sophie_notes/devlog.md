# Labbook entry template

Copy one block per experiment into your labbook. Dated heading, then the sections below.
Write the QUESTION, HYPOTHESIS and METHOD *before* you run anything. Fill in the rest afterwards.
Delete sections that don't apply, but keep the order.

```markdown
## DD.MM.YYYY: <short title> (<env/setting>)

QUESTION
One sentence: what are you trying to find out?

HYPOTHESIS
H1: what you expect, and why.
H0: the boring alternative (no effect).
- Optional: your gut prediction, in plain words.

METHOD
- Independent variable(s): what you vary, and the values.
- Held fixed: everything else (config file, key hyperparameters, timesteps, env).
- Dependent variables: what you measure.
- Seeds: how many, and which.
- Script / wandb project / run names: how to reproduce it.

CONTROLS AND CONFOUNDS
- What could fake the effect? What did you control, and what didn't you?
- Mark untested assumptions as untested.

RESULTS
Table or numbers only, plus a few observations. No interpretation here.

INTERPRETATION
Supported / not supported / inconclusive, and why.
What would change your mind?

NEXT
- follow-ups, reruns, TODOs (mark finished ones DONE)

---
SETUP NOTES (engineering, not results)
- gotchas, commands, fixes that someone else will hit too
```

Example: the 03.12.2026 entry in [devlog.md](./devlog.md).

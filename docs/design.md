# Design: agentic weight-space merging

## Setup

- Base model B, donors A1 and A2 (fine-tunes of B with different skills).
- Target ability T (dev set + held-out test set) and a retention suite R (abilities that must not regress).
- Output: one merged checkpoint.

## Harness (OpenWSP-style Python kernel, persistent, no network)

Read tools
- `names()`: tensor names
- `load(model, name)`: float32 tensor for model in {base, A1, A2, merge}
- `delta(model, name)`: model minus base

Write tools
- `save_merge(name, tensor)`, `drop_merge(name)`, `merged()`
- Library helpers (optional, not the method): `avg`, `slerp`, `ties`, `dare`

Measurement tools (budgeted)
- `forward(request)`: score the current merge on T-dev or R-dev (log-likelihood scoring preferred over generation)
- `ablate(model, component, mode)`: zero or mean ablate a head / MLP / layer in a donor at forward time and report the T-dev drop. Each call counts against the forward-pass budget; batched sweeps count as one pass per evaluated config.

Rules: no gradient training, no reimplementing the forward pass in the kernel.

## Baselines (equal forward-pass budget)

1. Task arithmetic, TIES, DARE, SLERP with coefficient search (grid / Bayesian).
2. Scripted localize-then-transplant: automated ablation attribution, transplant the top-k donor components, sweep k. No LLM. This is the key control.
3. Agent ablations: no weight reading (black-box search only); no `ablate` tool; budgets 10 / 25 / 50.

## Evaluation protocol

- Report target gain AND retention loss together.
- Held-out test set never seen by the agent; multiple seeds. Adaptive search against a dev signal overfits (see arXiv 2611.09382).
- Log which tensors and components the agent reads (access-pattern analysis, which existing WSP papers do not report).

## Stages

1. Same-base, complementary-skill donors on a small model. Go/no-go: agent >= scripted localization >= tuned TIES/DARE.
2. Cross-base / different-architecture merging (only if stage 1 holds).
3. Larger models.

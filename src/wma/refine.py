"""Refinement setting: start from tuned standard merges and try to improve on them.

`make_candidates` runs the chosen baseline searches (each with its own forward-pass budget) and
keeps their merged tensors and dev scores. The agent then gets those candidates plus a fresh
refinement budget. `scripted_refine` is the LLM-free control with the same refinement budget:
coordinate search over one scale per layer group on the start merge's change from base.
"""
import numpy as np

from . import baselines
from .runtime import BudgetExceeded

GROUPS = ("blocks.0.", "blocks.1.", "blocks.2.", "fc.")


def make_candidates(make_ws, donors, tasks, methods, budget):
    """{method: {"dev", "dev_tasks", "config", "tensors", "test"}} from baseline searches (each fresh, own budget).

    make_ws(budget) -> a fresh Workspace. The held-out test score is recorded for reporting only;
    it must not be shown to the agent (see candidates_view).
    """
    out = {}
    for m in methods:
        ws = make_ws(budget)
        out[m] = baselines.METHODS[m](ws, donors, tasks, keep=True)
    return out


def candidates_view(cands):
    """What the agent may see: dev scores, config and tensors, never test scores."""
    return {
        m: {
            "dev": dict(c["dev_tasks"]),
            "dev_mean": c["dev"],
            "config": c["config"],
            "tensors": {n: t.clone() for n, t in c["tensors"].items()},
        }
        for m, c in cands.items()
    }


def best_by_dev(cands):
    return max(cands, key=lambda m: cands[m]["dev"])


def scripted_refine(ws, start, start_dev, tasks, keep=False):
    """Coordinate search over per-group scales of (start - base), using the remaining budget.

    Round 1 tries multipliers 0.6, 0.8, 1.2, 1.4 for each layer group (accepting improvements on
    dev); later rounds try +/-0.1 around the current multiplier. An improvement must beat the
    best dev mean so far (start_dev to begin with), so the result is never worse on dev than start.
    """
    names = ws.names()
    base = {n: ws.load("base", n) for n in names}
    change = {n: start[n] - base[n] for n in names}
    mult = {g: 1.0 for g in GROUPS}

    def build(mu):
        return {n: base[n] + next(mu[g] for g in GROUPS if n.startswith(g)) * change[n] for n in names}

    def candidates():
        for v in (0.6, 0.8, 1.2, 1.4):
            for g in GROUPS:
                yield g, lambda cur, v=v: v
        while True:
            for d in (-0.1, 0.1):
                for g in GROUPS:
                    yield g, lambda cur, d=d: round(cur + d, 3)

    best_dev, best_mu, tried = start_dev, dict(mult), 0
    for g, propose in candidates():
        if ws.budget()["remaining"] < len(tasks):
            break
        mu = dict(best_mu)
        mu[g] = propose(best_mu[g])
        if mu[g] <= 0 or mu == best_mu:
            continue
        try:
            score, _ = baselines._score(ws, build(mu), tasks)
        except BudgetExceeded:
            break
        tried += 1
        if score > best_dev:
            best_dev, best_mu = score, mu
    tensors = build(best_mu)
    res = {"dev": best_dev, "config": best_mu, "tensors": tensors, "dev_tasks": None, "tried": tried}
    return baselines._finish(ws, res, tasks, keep)

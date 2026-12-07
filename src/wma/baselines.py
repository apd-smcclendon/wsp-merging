"""Baseline merges under a matched forward-pass budget, written against the Workspace API only.

Each method sees exactly what the agent will see: tensors from the store, `save_merge`, and a
budgeted `forward`. A candidate merge is scored on the dev split of every skill task (one pass
each), and the best candidate by mean dev score is kept. The held-out test split is only
touched afterwards, by `final_test`.

Methods: coefficient-searched task arithmetic (shared scale and per-donor scales), TIES, DARE
plus task arithmetic, SLERP between donors, and `scripted_transplant`, the LLM-free
localize-then-transplant control (ablate donor channel groups, transplant the important ones).
"""
import itertools

import numpy as np
import torch

from . import merge_ops as ops
from .runtime import BudgetExceeded


def _spread(configs, n):
    """n evenly spaced entries of a config list (all of them if n >= len)."""
    if n >= len(configs):
        return list(configs)
    idx = sorted(set(np.linspace(0, len(configs) - 1, n).round().astype(int).tolist()))
    return [configs[i] for i in idx]


def _tensors(ws, donors, need_full=False):
    """Base, deltas and (only if need_full) the full donor tensors; keeping fewer copies matters for 360M LMs."""
    names = ws.names()
    base = {n: ws.load("base", n) for n in names}
    full = {d: {n: ws.load(d, n) for n in names} for d in donors} if need_full else {}
    delta = {d: {n: ws.load(d, n) - base[n] for n in names} for d in donors}
    return names, base, full, delta


def _score(ws, tensors, tasks):
    """Save a candidate merge (name -> tensor), score it on each task's dev split; returns the mean."""
    for n, t in tensors.items():
        ws.save_merge(n, t)
    per_task = {t: float(ws.forward(t)["score"]) for t in tasks}
    return float(np.mean(list(per_task.values()))), per_task


def _search(ws, donors, tasks, configs, build):
    """Evaluate spread-out configs within the remaining budget. build(cfg) -> {name: tensor}."""
    n_cand = ws.budget()["remaining"] // len(tasks)
    best = (-1.0, None, None, None)
    tried = 0
    for cfg in _spread(configs, n_cand):
        try:
            tensors = build(cfg)
            score, per_task = _score(ws, tensors, tasks)
        except BudgetExceeded:
            break
        tried += 1
        if score > best[0]:
            best = (score, cfg, tensors, per_task)
    return {"dev": best[0], "config": best[1], "tensors": best[2], "dev_tasks": best[3], "tried": tried}


def _finish(ws, res, tasks, keep=False):
    """Re-apply the best candidate and score it on the held-out test split."""
    for n, t in res["tensors"].items():
        ws.save_merge(n, t)
    res["test"] = {t: ws.final_test(t)["score"] for t in tasks}
    res["test_mean"] = float(np.mean([res["test"][t] for t in tasks]))
    res["budget_used"] = ws.budget()["used"]
    if not keep:
        del res["tensors"]
    return res


# ---- coefficient-search baselines ---------------------------------------------------------
def task_arithmetic_search(ws, donors, tasks, keep=False):
    names, base, _, delta = _tensors(ws, donors)
    configs = [float(s) for s in np.linspace(0.2, 1.5, 24)]
    build = lambda s: {n: ops.task_arithmetic(base[n], [delta[d][n] for d in donors], s) for n in names}  # noqa: E731
    return _finish(ws, _search(ws, donors, tasks, configs, build), tasks, keep)


def task_arithmetic_2d_search(ws, donors, tasks, keep=False):
    names, base, _, delta = _tensors(ws, donors)
    grid = [0.2, 0.5, 0.8, 1.1, 1.4]
    configs = list(itertools.product(grid, repeat=len(donors)))
    build = lambda sc: {n: ops.task_arithmetic(base[n], [delta[d][n] for d in donors], list(sc)) for n in names}  # noqa: E731
    return _finish(ws, _search(ws, donors, tasks, configs, build), tasks, keep)


def ties_search(ws, donors, tasks, keep=False):
    names, base, _, delta = _tensors(ws, donors)
    configs = list(itertools.product([0.2, 0.4, 0.6, 0.8], [0.6, 0.9, 1.2, 1.5, 1.8, 2.1]))  # (density, lambda)
    build = lambda c: {  # noqa: E731
        n: base[n] + c[1] * ops.ties([delta[d][n] for d in donors], density=c[0]) for n in names
    }
    return _finish(ws, _search(ws, donors, tasks, configs, build), tasks, keep)


def dare_search(ws, donors, tasks, keep=False):
    names, base, _, delta = _tensors(ws, donors)
    configs = list(itertools.product([0.5, 0.8, 0.9], [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]))  # (p, scale)
    build = lambda c: {  # noqa: E731
        n: ops.task_arithmetic(
            base[n], [ops.dare(delta[d][n], c[0], seed=k) for k, d in enumerate(donors)], c[1]
        )
        for n in names
    }
    return _finish(ws, _search(ws, donors, tasks, configs, build), tasks, keep)


def slerp_search(ws, donors, tasks, keep=False):
    if len(donors) != 2:
        raise ValueError("slerp needs exactly two donors")
    names, _, full, _ = _tensors(ws, donors, need_full=True)
    configs = [float(t) for t in np.linspace(0.05, 0.95, 19)]
    build = lambda t: {n: ops.slerp(full[donors[0]][n], full[donors[1]][n], t) for n in names}  # noqa: E731
    return _finish(ws, _search(ws, donors, tasks, configs, build), tasks, keep)


# ---- scripted localize-then-transplant (no LLM) ---------------------------------------------
def _row_mask(tensor, lo, hi):
    m = torch.zeros_like(tensor)
    m[lo : hi + 1] = 1.0
    return m


def scripted_transplant(ws, donors, skills, tasks, groups_per_layer=4, keep_frac=0.5, keep_tensors=False):
    """Control for the agent: ablate each donor's channel groups on its own skill task, keep the
    donor delta only in the highest-drop groups (plus the whole classifier layer), then search a
    shared scale with whatever budget remains. Toy-specific: knows the ToyCNN parameter names.

    skills: {donor: task}. Costs (groups_per_layer * n_layers + 1) passes per donor.
    """
    names, base, _, delta = _tensors(ws, donors)
    layers = len(ws.model.blocks)
    groups = []  # (layer, lo, hi)
    for i in range(layers):
        width = ws.model.blocks[i].conv.out_channels
        step = width // groups_per_layer
        groups += [(i, g * step, (g + 1) * step - 1) for g in range(groups_per_layer)]
    comps = [f"L{i}.ch{lo}-{hi}" for i, lo, hi in groups]

    masked = {}  # donor -> {name: masked delta}
    for d in donors:
        drops = ws.ablate(d, comps, skills[d])
        keep = set()
        for i in range(layers):
            idx = [k for k, g in enumerate(groups) if g[0] == i]
            idx.sort(key=lambda k: -drops[comps[k]]["drop"])
            keep.update(idx[: max(1, round(keep_frac * len(idx)))])
        md = {}
        for n in names:
            t = delta[d][n]
            parts = n.split(".")
            if parts[0] == "blocks":
                i = int(parts[1])
                mask = torch.zeros_like(t)
                for k in keep:
                    if groups[k][0] == i:
                        mask += _row_mask(t, groups[k][1], groups[k][2])
                t = t * mask
            md[n] = t  # fc is transplanted whole
        masked[d] = md

    configs = [float(s) for s in np.linspace(0.3, 1.5, 24)]
    build = lambda s: {n: ops.task_arithmetic(base[n], [masked[d][n] for d in donors], s) for n in names}  # noqa: E731
    return _finish(ws, _search(ws, donors, tasks, configs, build), tasks, keep_tensors)


METHODS = {
    "task_arithmetic": task_arithmetic_search,
    "task_arithmetic_2d": task_arithmetic_2d_search,
    "ties": ties_search,
    "dare": dare_search,
    "slerp": slerp_search,
}

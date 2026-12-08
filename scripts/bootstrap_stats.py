"""Paired bootstrap confidence intervals for the main comparisons (no API calls).

    .venv/Scripts/python scripts/bootstrap_stats.py

For each comparison: per-seed paired differences (method A minus method B), the mean, a 95% percentile
bootstrap CI over seeds (20,000 resamples), wins / ties / losses, and a two-sided Wilcoxon signed-rank p-value.
Seeds are the unit of replication; with few seeds the intervals are wide, which is the point.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

RNG = np.random.RandomState(0)
ROWS = []


def paired(name, a, b, label_a, label_b):
    d = np.asarray(a) - np.asarray(b)
    boots = d[RNG.randint(0, len(d), (20000, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    try:
        p = wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0
    except ValueError:
        p = float("nan")
    ROWS.append((name, f"{label_a} - {label_b}", len(d), d.mean(), lo, hi, wins, len(d) - wins - losses, losses, p))


def latest(pattern):
    fs = sorted(glob.glob(pattern))
    return fs[-1] if fs else None


# ---- no-tools, independent init (15 seeds; baselines recomputed deterministically, cached) ----
def indep():
    from wma import tiny

    model = {}
    for f in sorted(glob.glob("runs/notools_indep_*/results.json")):
        for r in json.load(open(f)):
            if r.get("parsed"):
                model[r["seed"]] = r["model"]["mean"]
    cache = "runs/indep_baselines_cache.json"
    base = json.load(open(cache)) if os.path.exists(cache) else {}
    for s in sorted(model):
        if str(s) in base:
            continue
        data = tiny.load_data(s)
        m = tiny.build("indep", s, data)
        q = {k: (tiny.quantize(v) if v is not None else None) for k, v in m.items()}
        b, _ = tiny.baselines(q, data, "indep")
        base[str(s)] = {k: v[0] for k, v in b.items()}
    json.dump(base, open(cache, "w"))
    seeds = sorted(model)
    for other in ("zipit", "aligned_average", "rebasin_activation", "average"):
        paired("no-tools, independent init (digits)", [model[s] for s in seeds], [base[str(s)][other] for s in seeds],
               "model", {"aligned_average": "rebasin_weight", "rebasin_activation": "rebasin_act"}.get(other, other))


# ---- no-tools, same parent 'seq' ----
def seq():
    recs = []
    for f in sorted(glob.glob("runs/notools_seq_*/results.json")):
        recs += [r for r in json.load(open(f)) if r.get("parsed")]
    by = {r["seed"]: r for r in recs}
    seeds = sorted(by)
    for other in ("task_arithmetic", "ties", "dare", "average"):
        paired("no-tools, same parent (digits 1-3 / 4-6 / 7-9)", [by[s]["model"]["mean"] for s in seeds],
               [by[s]["baselines"][other]["mean"] for s in seeds], "model", other)


# ---- tool-using agent on the toy CNN ----
def toy(setting, prefix, label):
    bfile = latest(f"runs/baselines_{setting}_*.json")
    bl = json.load(open(bfile))["results"]
    skills = ("animals", "vehicles")
    agent = {}
    for f in sorted(glob.glob(f"runs/{prefix}_{setting}_seed*_*/result.json")):
        r = json.load(open(f))
        agent[r["args"]["seed"]] = float(np.mean([r["test"][t] for t in skills]))
    seeds = sorted(s for s in agent if str(s) in bl)
    for other in ("task_arithmetic", "slerp", "ties"):
        paired(label, [agent[s] for s in seeds], [float(np.mean([bl[str(s)][other]["test_all"][t] for t in skills])) for s in seeds],
               "agent", other)


if __name__ == "__main__":
    indep()
    seq()
    toy("toy-animals-vehicles", "agent", "tool agent, toy CNN")
    toy("toy-animals-vehicles", "agentrich", "tool agent + rich feedback, toy CNN")
    toy("toy-localized", "agent", "tool agent, localized toy CNN")
    print(f"{'setting':50s} {'comparison':26s} {'n':>3s} {'mean diff':>9s} {'95% CI':>18s} {'W/T/L':>8s} {'Wilcoxon p':>10s}")
    for name, cmp_, n, m, lo, hi, w, t, l, p in ROWS:
        print(f"{name:50s} {cmp_:26s} {n:3d} {m:+9.3f} [{lo:+.3f}, {hi:+.3f}] {w:>3d}/{t}/{l:<3d} {p:10.4f}")

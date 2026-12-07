"""Recompute published baselines for the independent-init no-tools runs and compare with the saved model results.

    .venv/Scripts/python scripts/compare_notools.py
Reads runs/notools_indep_*/results.json (model scores), rebuilds each seed's donors deterministically.
Published methods only: plain average, Git Re-Basin weight matching, Git Re-Basin activation matching, ZipIt.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wma import tiny  # noqa: E402

KEEP = {"average": "average", "aligned_average": "rebasin_weight", "rebasin_activation": "rebasin_act", "zipit": "zipit"}
model = {}
for f in glob.glob("runs/notools_indep_*/results.json"):
    for r in json.load(open(f)):
        if "model" in r:
            model[r["seed"]] = r["model"]["mean"]
rows = {}
for s in sorted(model):
    data = tiny.load_data(s)
    m = tiny.build("indep", s, data)
    q = {k: (tiny.quantize(v) if v is not None else None) for k, v in m.items()}
    b, ceil = tiny.baselines(q, data, "indep")
    rows[s] = {KEEP[k]: b[k][0] for k in KEEP}
    rows[s].update(MODEL=model[s], ceiling=ceil)
names = list(next(iter(rows.values())))
print("seed", *[f"{n:>14s}" for n in names])
for s, r in rows.items():
    print(f"{s:>4d}", *[f"{r[n]:14.3f}" for n in names])
print("mean", *[f"{np.mean([r[n] for r in rows.values()]):14.3f}" for n in names])
pub = [n for n in names if n not in ("MODEL", "ceiling")]
print("model above the best published method on", sum(r["MODEL"] > max(r[n] for n in pub) for r in rows.values()), "of", len(rows), "seeds")

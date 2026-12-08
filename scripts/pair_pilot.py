"""Pilot: score a naive average of every pair of GLUE donors (dev slice) to find clearly conflicting pairs.

    .venv/Scripts/python scripts/pair_pilot.py --tasks cola sst2 mrpc rte
Uses the dev slice only. Score = metric relative to each task's own specialist; the pair's value is the mean of its two tasks.
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma.bert_ws import load_bert_workspace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["cola", "sst2", "mrpc", "rte"])
    args = ap.parse_args()
    ws = load_bert_workspace(args.tasks, 1000)
    names = ws.store.names("base")
    for a, b in itertools.combinations(args.tasks, 2):
        for n in names:  # average of the two donors' weights, tensor by tensor
            ws.save_merge(n, (ws.store.load(a, n) + ws.store.load(b, n)) / 2)
        sa, sb = (ws.forward(t)["score"] for t in (a, b))
        print(f"{a}+{b}: {a}={sa:.3f} {b}={sb:.3f} mean={(sa + sb) / 2:.3f}", flush=True)


if __name__ == "__main__":
    main()

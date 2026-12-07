"""Evaluate each GLUE donor on its own task (and the parent's encoder under that donor's head is NOT meaningful),
and time a forward pass. Also recompute the encoder delta statistics with the LayerNorm names mapped properly.

    .venv/Scripts/python scripts/eval_bert_donors.py --cap 500
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertModel  # noqa: E402

from wma import bert_glue as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=500, help="max validation examples per task")
    ap.add_argument("--tasks", nargs="+", default=G.TASKS)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(G.BASE)
    base_sd = BertModel.from_pretrained(G.BASE).state_dict()  # HF maps the legacy gamma/beta names
    res = {}
    for t in args.tasks:
        a, b, y = G.load_val(t, args.cap)
        model = AutoModelForSequenceClassification.from_pretrained(G.DONOR.format(task=t)).eval()
        sd = model.state_dict()
        enc = {k[5:]: v for k, v in sd.items() if k.startswith("bert.")}
        keys = [k for k in base_sd if k in enc and base_sd[k].dtype.is_floating_point]
        dl = torch.cat([(enc[k] - base_sd[k]).flatten() for k in keys])
        bn = torch.cat([base_sd[k].flatten() for k in keys])
        missing = [k for k in base_sd if k not in enc]
        t0 = time.time()
        score = G.metric(t, G.predict(model, tok, a, b), y)
        dt = time.time() - t0
        res[t] = {"n": len(y), "score": score, "seconds": dt, "rel_norm": float(dl.norm() / bn.norm()),
                  "tensors_compared": len(keys), "unmatched_base_tensors": missing[:3]}
        print(f"{t:5s} n={len(y):4d} score={score:.3f} eval={dt:5.1f}s ({1000 * dt / len(y):.0f} ms/example) "
              f"rel_norm={res[t]['rel_norm']:.4f} tensors={len(keys)} unmatched={len(missing)}", flush=True)
    os.makedirs("runs", exist_ok=True)
    json.dump(res, open(f"runs/bert_donor_eval_{int(time.time())}.json", "w"), indent=2)


if __name__ == "__main__":
    main()

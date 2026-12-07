"""Download the eight GLUE bert-base-uncased fine-tunes and check they share one parent.

    .venv/Scripts/python scripts/verify_bert.py

Per donor: tensors that match / differ from bert-base-uncased, encoder delta magnitude (10th/90th
percentile of the change, as in the DARE paper's Table 6), relative norm, head shape. Donors are
loaded one at a time. Safetensors only (about 440 MB each).
"""
import json
import os
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

TASKS = ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte"]
BASE = "google-bert/bert-base-uncased"
PATTERNS = ["config.json", "model.safetensors", "tokenizer*", "vocab.txt", "special_tokens_map.json"]


def encoder_keys(state):
    """Encoder body: everything except the task head ('classifier.*') and the pooler stays with the body."""
    return [k for k in state if not k.startswith("classifier")]


def strip(k):
    return k[5:] if k.startswith("bert.") else k


def main():
    base_dir = snapshot_download(BASE, allow_patterns=PATTERNS)
    base = {strip(k): v for k, v in load_file(os.path.join(base_dir, "model.safetensors")).items()}
    print("base tensors:", len(base), "params:", sum(v.numel() for v in base.values()))
    rows = {}
    for t in TASKS:
        repo = f"JeremiahZ/bert-base-uncased-{t}"
        d = snapshot_download(repo, allow_patterns=PATTERNS)
        cfg = json.load(open(os.path.join(d, "config.json")))
        st = load_file(os.path.join(d, "model.safetensors"))
        head = {k: tuple(v.shape) for k, v in st.items() if k.startswith("classifier")}
        body = {strip(k): v for k, v in st.items() if not k.startswith("classifier")}
        common = [k for k in body if k in base]
        extra = [k for k in body if k not in base]
        missing = [k for k in base if k not in body]
        same_shape = all(body[k].shape == base[k].shape for k in common)
        dl = torch.cat([(body[k] - base[k]).flatten() for k in common if body[k].dtype.is_floating_point])
        bn = torch.cat([base[k].flatten() for k in common if body[k].dtype.is_floating_point])
        q10, q90 = np.quantile(dl.numpy()[::50], [0.1, 0.9])
        rows[t] = {"num_labels": len(cfg.get("id2label", {})), "problem_type": cfg.get("problem_type"), "head": head,
                   "common": len(common), "extra": extra[:3], "missing": missing[:3], "same_shape": same_shape,
                   "rel_norm": float(dl.norm() / bn.norm()), "q10": float(q10), "q90": float(q90),
                   "frac_unchanged": float((dl == 0).float().mean())}
        r = rows[t]
        print(f"{t:5s} labels={r['num_labels']} head={head} common={r['common']} extra={r['extra']} missing={r['missing']} "
              f"shape_ok={same_shape} rel_norm={r['rel_norm']:.4f} delta10/90=({q10:.2e},{q90:.2e}) unchanged={r['frac_unchanged']:.4f}", flush=True)
    os.makedirs("runs", exist_ok=True)
    json.dump(rows, open("runs/bert_verify.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()

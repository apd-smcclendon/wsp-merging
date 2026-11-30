"""Structural check of candidate merge donors, without downloading weights.

For each repo it fetches config.json and the safetensors header(s) (a few KB,
via HTTP Range requests) and compares architecture fields, tensor names,
shapes and dtypes against the parent. Stdlib only.

Usage:
    python scripts/verify_donors.py
    python scripts/verify_donors.py --parent Qwen/Qwen3-0.6B --donors a/b c/d
"""
import argparse
import json
import struct
import sys
import urllib.error
import urllib.request

PARENT = "Qwen/Qwen3-0.6B"
DONORS = [
    "suayptalha/Qwen3-0.6B-Code-Expert",
    "reaperdoesntknow/Qwen3-0.6B-Distilled-30B-A3B-Thinking-SFT",
]
CONFIG_KEYS = [
    "architectures", "model_type", "hidden_size", "intermediate_size",
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "head_dim", "vocab_size", "tie_word_embeddings", "torch_dtype",
]


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"User-Agent": "weight-merge-agent/0.1"})
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def resolve(repo, path):
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def try_get_json(repo, path):
    try:
        return json.loads(get(resolve(repo, path)))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def safetensors_header(repo, path):
    url = resolve(repo, path)
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    header = json.loads(get(url, (8, 8 + n - 1)))
    header.pop("__metadata__", None)
    return header


def tensor_table(repo):
    """Return {name: (dtype, shape)} from single-file or sharded safetensors."""
    index = try_get_json(repo, "model.safetensors.index.json")
    files = sorted(set(index["weight_map"].values())) if index else ["model.safetensors"]
    table = {}
    for f in files:
        for name, meta in safetensors_header(repo, f).items():
            table[name] = (meta["dtype"], tuple(meta["shape"]))
    return table


def numel(shape):
    p = 1
    for s in shape:
        p *= s
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default=PARENT)
    ap.add_argument("--donors", nargs="+", default=DONORS)
    args = ap.parse_args()

    repos = [args.parent] + args.donors
    cfgs, tabs = {}, {}
    for r in repos:
        print(f"fetching {r} ...", file=sys.stderr)
        cfgs[r] = try_get_json(r, "config.json") or {}
        tabs[r] = tensor_table(r)

    print("\n== config ==")
    width = max(len(k) for k in CONFIG_KEYS)
    for k in CONFIG_KEYS:
        vals = [str(cfgs[r].get(k)) for r in repos]
        flag = "" if len(set(vals)) == 1 else "   <-- differs"
        print(f"{k:<{width}}  " + " | ".join(vals) + flag)

    ptab = tabs[args.parent]
    print("\n== tensors vs parent ==")
    for r in repos:
        t = tabs[r]
        total = sum(numel(s) for _, s in t.values())
        print(f"{r}: {len(t)} tensors, {total:,} params")
        if r == args.parent:
            continue
        missing = sorted(set(ptab) - set(t))
        extra = sorted(set(t) - set(ptab))
        shape_diff = [n for n in set(t) & set(ptab) if t[n][1] != ptab[n][1]]
        dtype_diff = sorted({(ptab[n][0], t[n][0]) for n in set(t) & set(ptab) if t[n][0] != ptab[n][0]})
        print(f"  missing vs parent: {len(missing)} {missing[:5]}")
        print(f"  extra vs parent:   {len(extra)} {extra[:5]}")
        print(f"  shape mismatches:  {len(shape_diff)} {sorted(shape_diff)[:5]}")
        print(f"  dtype differences (parent, donor): {dtype_diff}")

    # note: tied embeddings can make lm_head.weight present in one repo only
    print("\nNote: a lone lm_head.weight difference usually means tied vs saved embeddings, not a")
    print("different architecture. Mergeable iff no shape mismatches and the same tensor names")
    print("(apart from lm_head). Next step: score each donor on its skill vs the parent.")


if __name__ == "__main__":
    main()

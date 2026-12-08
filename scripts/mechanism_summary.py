"""Structural analysis of what the no-tools model does to the weights; writes runs/mechanism_<tag>.json.

    .venv/Scripts/python scripts/mechanism_summary.py --tag raw_indep --glob "runs/notools_indep_*/reply_seed{seed}.txt" --seeds 0-14
    .venv/Scripts/python scripts/mechanism_summary.py --tag hide_classes --glob "runs/ablate_hide_classes_*/reply_seed{seed}.txt" --seeds 0-9

Per seed (independent-init donors rebuilt deterministically from the seed): how many returned hidden units are exact
copies of donor units, how many are modified, whether copied units write only to their own donor's classes, the
output biases, and scripted reconstructions of the structure (see docs/candidates.md).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wma import tiny  # noqa: E402

TOL = 0.02  # mean abs difference of incoming weights below which a returned unit counts as an exact copy
A_ROWS, B_ROWS = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]


def reply_path(pattern, seed):
    fs = [f for f in sorted(glob.glob(pattern.format(seed=seed))) if os.path.getsize(f) > 0]
    return fs[-1] if fs else None


def analyze_seed(path, seed, dataset, width):
    H, half = tiny.H, tiny.H // 2
    data = tiny.load_data(seed, dataset)
    m = tiny.build("indep", seed, data)
    q = {k: tiny.quantize(v) for k, v in m.items() if v is not None}
    A, B = q["A"], q["B"]
    out, err = tiny.parse(open(path, encoding="utf-8").read())
    if out is None:
        return {"seed": seed, "parsed": False, "error": err}
    kept = {"A": [], "B": []}  # (donor unit, returned unit)
    n_mod, mod_units = 0, []
    for i in range(H):
        r = out["w1"][i]
        dA, dB = (A["w1"] - r).abs().mean(1), (B["w1"] - r).abs().mean(1)
        a, b = int(dA.argmin()), int(dB.argmin())
        if min(dA[a], dB[b]) < TOL:
            kept["A" if dA[a] <= dB[b] else "B"].append((a if dA[a] <= dB[b] else b, i))
        else:
            n_mod += 1
            mod_units.append(i)
    # modified units: highest cosine similarity of the returned unit's incoming weights to any of the 2H donor units
    donor_w1 = torch.cat([A["w1"], B["w1"]])
    mod_cos = [float(torch.nn.functional.cosine_similarity(donor_w1, out["w1"][i][None], dim=1).max()) for i in mod_units]
    rows = {"A": (A, A_ROWS, B_ROWS), "B": (B, B_ROWS, A_ROWS)}
    copies = [(nm, j, i) for nm in "AB" for j, i in kept[nm]]
    zero_cross = [float(out["w2"][rows[nm][2], i].abs().max()) < 0.01 for nm, j, i in copies]
    rec = {"seed": seed, "parsed": True, "n_exact_A": len(kept["A"]), "n_exact_B": len(kept["B"]), "n_modified": n_mod,
           "modified_units_max_cosine_to_a_donor_unit_mean": float(np.mean(mod_cos)) if mod_cos else None,
           "modified_units_max_cosine_to_a_donor_unit_min": float(np.min(mod_cos)) if mod_cos else None,
           "copied_units_with_zero_cross_group_output": float(np.mean(zero_cross)) if zero_cross else None,
           "out_bias_mean_abs": float(out["b2"].abs().mean()),
           "donor_bias_mean_abs": float(torch.cat([A["b2"], B["b2"]]).abs().mean()),
           "model_score": tiny.score(out, data)[0]}
    norm = lambda p: p["w1"].norm(dim=1) * p["w2"].norm(dim=0)  # noqa: E731
    iA, iB = norm(A).topk(half).indices, norm(B).topk(half).indices

    def block(ia, ib, b2zero):
        s = tiny.stack_units(A, B, ia, ib)
        w2 = s["w2"].clone()
        w2[5:, :half] = 0
        w2[:5, half:] = 0
        s["w2"], s["b2"] = w2, torch.zeros(10) if b2zero else (A["b2"] + B["b2"]) / 2
        return s

    rec["recon_block_norm_pick"] = tiny.score(block(iA, iB, False), data)[0]
    rec["recon_block_norm_pick_b2zero"] = tiny.score(block(iA, iB, True), data)[0]
    if len(kept["A"]) == half and len(kept["B"]) == half:  # "clean" seeds: exactly half of each donor kept
        sel = {}
        for nm, P, g in (("A", A, A_ROWS), ("B", B, B_ROWS)):
            f = P["w1"].norm(dim=1) * P["w2"][g].norm(dim=0)
            sel[nm] = len(set(f.topk(half).indices.tolist()) & {j for j, _ in kept[nm]}) / half
        rec["norm_overlap"] = float(np.mean(list(sel.values())))
        # chance level: choosing `half` of H units at random overlaps a fixed set of `half` units by half / H in expectation
        rec["norm_overlap_chance_expected"] = half / H

        def rebuild(realloc):
            w1, b1, w2, c = [], [], torch.zeros(10, H), 0
            for nm, P, g in (("A", A, A_ROWS), ("B", B, B_ROWS)):
                k = [j for j, _ in kept[nm]]
                new = P["w2"][g][:, k].clone()
                if realloc:
                    feat = torch.nn.functional.normalize(torch.cat([P["w1"], P["b1"][:, None]], 1), dim=1)
                    for d in [j for j in range(H) if j not in set(k)]:
                        sims = feat[d] @ feat[k].T
                        t = int(sims.argmax())
                        new[:, t] += P["w2"][g][:, d] * float(sims[t].clamp(min=0))
                w1.append(P["w1"][k]); b1.append(P["b1"][k]); w2[g, c : c + len(k)] = new; c += len(k)  # noqa: E702
            return {"w1": torch.cat(w1), "b1": torch.cat(b1), "w2": w2, "b2": torch.zeros(10)}

        rec["recon_model_kept_unchanged_out"] = tiny.score(rebuild(False), data)[0]
        rec["recon_model_kept_realloc_out"] = tiny.score(rebuild(True), data)[0]
    return rec


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--glob", required=True, help="reply path pattern with {seed}")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--dataset", default="digits")
    ap.add_argument("--width", type=int, default=32)
    args = ap.parse_args()
    tiny.set_width(args.width)
    per = []
    for s in parse_seeds(args.seeds):
        p = reply_path(args.glob, s)
        if p:
            per.append(analyze_seed(p, s, args.dataset, args.width))
    ok = [r for r in per if r.get("parsed")]
    keys = sorted({k for r in ok for k in r if k not in ("seed", "parsed")})
    mean = {k: float(np.mean([r[k] for r in ok if r.get(k) is not None])) for k in keys
            if any(r.get(k) is not None for r in ok)}
    os.makedirs("runs", exist_ok=True)
    json.dump({"args": vars(args), "per_seed": per, "mean": mean,
               "n_clean_seeds": sum(r.get("n_exact_A") == tiny.H // 2 and r.get("n_exact_B") == tiny.H // 2 for r in ok)},
              open(f"runs/mechanism_{args.tag}.json", "w"), indent=2)
    print(args.tag, "seeds analyzed:", len(ok), {k: round(v, 3) for k, v in mean.items()})


if __name__ == "__main__":
    main()

"""What does the no-tools model do to the weights? Analyze saved replies (independent-init variant).

    .venv/Scripts/python scripts/analyze_notools.py
For every seed 0-14 (replies in runs/notools_indep_*/reply_seed<k>.txt), compare the returned network with the two
donors it was shown (quantized to 3 decimals as in the prompt):
  - each returned hidden unit: exact copy of a donor unit (same incoming weights), or modified (nearest donor unit
    by cosine, norm ratio, and whether it is the average of an A unit and a B unit)
  - output weights of copied units: unchanged, scaled, or other
  - output bias: relation to the donors' biases
  - which donor units were kept: importance (dev accuracy drop when the unit is zeroed) of kept vs dropped units
"""
import glob
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wma import tiny  # noqa: E402

TOL = 0.02  # mean abs difference for an "exact" copy (3-decimal rounding noise is far below this)


def reply_for(seed):
    for f in sorted(glob.glob(f"runs/notools_indep_*/reply_seed{seed}.txt")):
        if os.path.getsize(f) > 0:
            last = f
    return last


def main():
    agg = {"n_exact_A": [], "n_exact_B": [], "n_mod": [], "w2_same": [], "w2_scaled": [], "w2_other": [],
           "mod_is_avg": [], "mod_cos": [], "auc": [], "b2_avg_err": [], "b2_sum_err": []}
    for seed in range(15):
        data = tiny.load_data(seed)
        m = tiny.build("indep", seed, data)
        q = {k: tiny.quantize(v) for k, v in m.items() if v is not None}
        A, B = q["A"], q["B"]
        out, err = tiny.parse(open(reply_for(seed), encoding="utf-8").read())
        assert out is not None, (seed, err)
        info = []
        used = {"A": set(), "B": set()}
        for i in range(tiny.H):
            r = out["w1"][i]
            dA = (A["w1"] - r).abs().mean(1)
            dB = (B["w1"] - r).abs().mean(1)
            a, b = int(dA.argmin()), int(dB.argmin())
            if dA[a] < TOL and dA[a] <= dB[b]:
                info.append(("A", a)); used["A"].add(a)
            elif dB[b] < TOL:
                info.append(("B", b)); used["B"].add(b)
            else:
                info.append(("mod", i))
        ex_a = sum(k == "A" for k, _ in info); ex_b = sum(k == "B" for k, _ in info); mod = sum(k == "mod" for k, _ in info)
        agg["n_exact_A"].append(ex_a); agg["n_exact_B"].append(ex_b); agg["n_mod"].append(mod)
        # output weights of exactly copied units
        same = scaled = other = 0
        for i, (k, j) in enumerate(info):
            if k == "mod":
                continue
            src = (A if k == "A" else B)["w2"][:, j]
            col = out["w2"][:, i]
            if (col - src).abs().mean() < TOL:
                same += 1
            else:
                s = float((col @ src) / (src @ src + 1e-9))
                if (col - s * src).abs().mean() < TOL:
                    scaled += 1
                else:
                    other += 1
        n_copy = ex_a + ex_b
        # modified units: average of an A unit and a B unit?
        avg_hits, cos_list = 0, []
        for i, (k, _) in enumerate(info):
            if k != "mod":
                continue
            r = out["w1"][i]
            allw = torch.cat([A["w1"], B["w1"]])
            cos = torch.nn.functional.cosine_similarity(allw, r[None], dim=1)
            cos_list.append(float(cos.max()))
            avgs = (A["w1"][:, None, :] + B["w1"][None, :, :]) / 2  # 32 x 32 x 64
            d = (avgs - r).abs().mean(-1)
            if float(d.min()) < TOL:
                avg_hits += 1
        agg["mod_is_avg"].append(avg_hits / mod if mod else float("nan"))
        agg["mod_cos"].append(float(np.mean(cos_list)) if cos_list else float("nan"))
        agg["w2_same"].append(same / max(n_copy, 1)); agg["w2_scaled"].append(scaled / max(n_copy, 1))
        agg["w2_other"].append(1 - (same + scaled) / max(n_copy, 1))
        agg["b2_avg_err"].append(float((out["b2"] - (A["b2"] + B["b2"]) / 2).abs().mean()))
        agg["b2_sum_err"].append(float((out["b2"] - (A["b2"] + B["b2"])).abs().mean()))
        # importance of kept vs dropped donor units (dev accuracy drop on own group when the unit is zeroed)
        aucs = []
        for name, p, grp in (("A", A, "A"), ("B", B, "B")):
            imp = tiny.unit_importance(p, data, grp)
            kept = np.array([j in used[name] for j in range(tiny.H)])
            if kept.any() and (~kept).any():
                pos, neg = imp[torch.tensor(kept)], imp[torch.tensor(~kept)]
                aucs.append(float((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()))
        agg["auc"].append(float(np.mean(aucs)) if aucs else float("nan"))
        print(f"seed {seed:2d}: exact A={ex_a:2d} B={ex_b:2d} modified={mod:2d}  w2 same/scaled(of copies)={same}/{scaled}  "
              f"modified~avg(A,B)={agg['mod_is_avg'][-1]:.2f} mod max-cos={agg['mod_cos'][-1]:.2f}  "
              f"b2 err avg/sum={agg['b2_avg_err'][-1]:.3f}/{agg['b2_sum_err'][-1]:.3f}  kept-vs-dropped importance AUC={agg['auc'][-1]:.2f}")
    print("\nmeans:", {k: round(float(np.nanmean(v)), 3) for k, v in agg.items()})


if __name__ == "__main__":
    main()

"""Rebuild results.json for an ablation run that crashed after some replies were saved (e.g. credits ran out).

    .venv/Scripts/python scripts/recover_ablation.py runs/ablate_w16_<time> --width 16 [--dataset digits]
Reads reply_seed<k>.txt files, re-parses and scores them, recomputes the baselines deterministically from the seed.
Token usage was not saved for these trials, so it is recorded as null.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wma import tiny  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--dataset", default="digits")
ap.add_argument("--tag", default=None)
args = ap.parse_args()
tiny.set_width(args.width)
recs = []
for f in sorted(glob.glob(os.path.join(args.dir, "reply_seed*.txt"))):
    seed = int(re.search(r"reply_seed(\d+)", f).group(1))
    if os.path.getsize(f) == 0:
        continue
    data = tiny.load_data(seed, args.dataset)
    m = tiny.build("indep", seed, data)
    q = {k: (tiny.quantize(v) if v is not None else None) for k, v in m.items()}
    b, ceiling = tiny.baselines(q, data, "indep")
    rec = {"variant": "indep", "seed": seed, "ceiling": ceiling, "recovered": True, "usage": None,
           "baselines": {k: {"mean": v[0], "groups": v[1]} for k, v in b.items()}}
    params, err = tiny.parse(open(f, encoding="utf-8").read())
    rec["parsed"], rec["error"] = params is not None, err
    if params is not None:
        mean, groups = tiny.score(params, data)
        rec["model"] = {"mean": mean, "groups": groups}
    recs.append(rec)
json.dump(recs, open(os.path.join(args.dir, "results.json"), "w"), indent=2)
json.dump({"width": args.width, "dataset": args.dataset, "tag": args.tag or os.path.basename(args.dir).split("_")[1],
           "recovered_after_crash": True}, open(os.path.join(args.dir, "args.json"), "w"), indent=2)
for r in recs:
    print(r["seed"], "parsed" if r["parsed"] else "PARSE FAIL", round(r["model"]["mean"], 3) if r["parsed"] else r["error"][:60],
          "zipit", round(r["baselines"]["zipit"]["mean"], 3), "rebasin_w", round(r["baselines"]["aligned_average"]["mean"], 3), "ceiling", round(r["ceiling"], 3))

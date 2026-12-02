"""Run the baseline merges on the toy setting across seeds at a fixed forward-pass budget.

    .venv/Scripts/python scripts/run_baselines_toy.py --seeds 0 1 2 3 4 --budget 48

Needs models built by scripts/build_toy.py. Reports held-out test accuracy per task, the
mean over the two skill tasks, and the gap to the ceiling (each donor on its own skill).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma import baselines  # noqa: E402
from wma.toy import TOY_SETTINGS, load_cifar10, load_toy_workspace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="toy-animals-vehicles", choices=sorted(TOY_SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--budget", type=int, default=48, help="forward passes per method (each candidate costs one per skill task)")
    args = ap.parse_args()

    st = TOY_SETTINGS[args.setting]
    donors = list(st["donors"])
    skills = st["skills"]
    skill_tasks = [skills[d] for d in donors]
    all_tasks = list(st["tasks"])
    data = load_cifar10()

    methods = {**baselines.METHODS, "scripted_transplant": None}
    results = {}  # seed -> method -> record
    for seed in args.seeds:
        root = os.path.join("models", args.setting, f"seed{seed}")
        fresh = lambda: load_toy_workspace(root, args.setting, data, forward_budget=args.budget)  # noqa: E731
        ws = fresh()
        rec = {"base": {t: ws.eval_model("base", t, "test")["acc"] for t in all_tasks}}
        rec["ceiling"] = {skills[d]: ws.eval_model(d, skills[d], "test")["acc"] for d in donors}
        for name, fn in methods.items():
            t0 = time.time()
            w = fresh()
            if name == "scripted_transplant":
                r = baselines.scripted_transplant(w, donors, skills, skill_tasks)
            else:
                r = fn(w, donors, skill_tasks)
            # the dogcat task is not part of the search objective; report it as a side effect check
            r["test_all"] = {t: w.final_test(t)["acc"] for t in all_tasks}
            r["seconds"] = time.time() - t0
            rec[name] = r
        results[seed] = rec
        print(f"seed {seed} done", flush=True)

    def mean_skill(r):
        return float(np.mean([r[t] for t in skill_tasks]))

    print(f"\ntest accuracy, mean of seeds {args.seeds}, budget {args.budget} (mean skill = {skill_tasks})")
    print(f"{'method':22s}" + "".join(f"{t:>10s}" for t in all_tasks) + f"{'mean skill':>12s}{'+/- sd':>8s}{'gap closed':>12s}")
    rows = ["base", *methods]
    for name in rows:
        def acc(s):  # test accuracy per task for this method and seed
            return results[s][name]["test_all"] if name in methods else results[s]["base"]

        per_task = {t: np.mean([acc(s)[t] for s in args.seeds]) for t in all_tasks}
        skill_vals = [mean_skill(acc(s)) for s in args.seeds]
        base_vals = [mean_skill(results[s]["base"]) for s in args.seeds]
        ceil_vals = [float(np.mean(list(results[s]["ceiling"].values()))) for s in args.seeds]
        closed = [(v - b) / (c - b) for v, b, c in zip(skill_vals, base_vals, ceil_vals)]
        print(
            f"{name:22s}" + "".join(f"{per_task[t]:10.3f}" for t in all_tasks)
            + f"{np.mean(skill_vals):12.3f}{np.std(skill_vals):8.3f}{np.mean(closed):12.2f}"
        )
    ceil = np.mean([np.mean(list(results[s]["ceiling"].values())) for s in args.seeds])
    print(f"{'ceiling (donor on own)':22s}" + " " * (10 * len(all_tasks)) + f"{ceil:12.3f}")
    print("gap closed = (method - base) / (ceiling - base) on the mean skill accuracy")

    os.makedirs("runs", exist_ok=True)
    out = os.path.join("runs", f"baselines_{args.setting}_{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2, default=str)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

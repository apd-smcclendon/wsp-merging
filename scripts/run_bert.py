"""Directional test on GLUE BERT donors: standard merges vs the LLM agent, same forward-pass budget.

    .venv/Scripts/python scripts/run_bert.py refs
    .venv/Scripts/python scripts/run_bert.py baselines --budget 40
    .venv/Scripts/python scripts/run_bert.py agent --model <openai-model> --budget 40

Default tasks: cola sst2 mrpc rte. Score per task = metric / the task's own donor's metric on the same
held-out slice; the headline number is the mean over tasks. Dev and test are disjoint slices of the
GLUE validation split. Results go to runs/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma import baselines  # noqa: E402
from wma import merge_ops as ops  # noqa: E402
from wma.bert_ws import load_bert_workspace  # noqa: E402


def naive_average(ws, donors, tasks, keep=False):
    """Simple weight averaging of the donors (= base + mean of the deltas): one candidate, no tuning."""
    names, base, _, delta = baselines._tensors(ws, donors)
    tensors = {n: base[n] + sum(delta[d][n] for d in donors) / len(donors) for n in names}
    score, per = baselines._score(ws, tensors, tasks)
    res = {"dev": score, "config": "mean of donors", "tensors": tensors, "dev_tasks": per, "tried": 1}
    return baselines._finish(ws, res, tasks, keep)


METHODS = {"average": naive_average, "ta": baselines.task_arithmetic_search, "ties": baselines.ties_search,
           "dare": baselines.dare_search}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["refs", "baselines", "agent"])
    ap.add_argument("--tasks", nargs="+", default=["cola", "sst2", "mrpc", "rte"])
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--methods", nargs="+", default=["average", "ta", "ties", "dare"], choices=sorted(METHODS))
    ap.add_argument("--model")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-runs", type=int, default=100)
    args = ap.parse_args()
    stamp, tasks = int(time.time()), args.tasks
    os.makedirs("runs", exist_ok=True)

    if args.mode == "refs":
        ws = load_bert_workspace(tasks, 0)
        out = {"own_donor_test": {t: ws._ref[(t, "test")] for t in tasks}, "matrix_test": {}}
        for m in ["base", *tasks]:  # model m's encoder with each task's own head, test slice, relative to the specialist
            out["matrix_test"][m] = {t: ws.eval_model(m, t, "test")["score"] for t in tasks}
            print(f"{m:5s}", " ".join(f"{t}={v:.3f}" for t, v in out["matrix_test"][m].items()), "mean", round(np.mean(list(out['matrix_test'][m].values())), 3), flush=True)
        json.dump(out, open(f"runs/bert_refs_{stamp}.json", "w"), indent=2)
        return

    if args.mode == "baselines":
        results = {}
        for name in args.methods:
            ws = load_bert_workspace(tasks, args.budget)
            t0 = time.time()
            res = METHODS[name](ws, tasks, tasks)
            res["seconds"] = time.time() - t0
            results[name] = res
            print(f"{name}: tried={res['tried']} config={res['config']} dev={res['dev']:.3f} test_mean={res['test_mean']:.3f} "
                  f"test={ {k: round(v, 3) for k, v in res['test'].items()} } ({res['seconds'] / 60:.0f} min)", flush=True)
            json.dump(results, open(f"runs/bert_baselines_{stamp}.json", "w"), indent=2, default=str)
        return

    from wma.agent import OpenAIChat, load_env, run_agent

    load_env()
    ws = load_bert_workspace(tasks, args.budget)
    out_dir = os.path.join("runs", f"agent_bert_{'-'.join(tasks)}_{stamp}")
    t0 = time.time()
    res = run_agent(ws, OpenAIChat(args.model, args.reasoning_effort), tasks, args.max_turns, args.max_runs, out_dir)
    res["test_mean"] = float(np.mean([res["test"][t] for t in tasks]))
    res["seconds"] = time.time() - t0
    json.dump({**res, "args": vars(args)}, open(os.path.join(out_dir, "result.json"), "w"), indent=2, default=str)
    print(f"agent: ended={res['ended']} turns={res['turns']} runs={res['runs']} passes={res['budget']['used']}/{res['budget']['total']}")
    print(f"tokens={res['usage']} test={ {k: round(v, 3) for k, v in res['test'].items()} } test_mean={res['test_mean']:.3f} saved {out_dir}")


if __name__ == "__main__":
    main()

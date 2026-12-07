"""SmolLM2 'adapt to Swedish without forgetting' setting: baselines or the LLM agent, same budget.

    .venv/Scripts/python scripts/run_slm.py baselines --budget 30 --methods ta ties dare
    .venv/Scripts/python scripts/run_slm.py agent --model <openai-model> --budget 30

Dev slice 40 documents per task, test slice 100 (a pass costs minutes on CPU). Parent and donor NLL
used for normalization are measured once and cached in runs/slm_ref.json. Results go to runs/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from huggingface_hub import snapshot_download  # noqa: E402

from wma import baselines  # noqa: E402
from wma.llm_setting import OBJECTIVE_TASKS, REPORT_ONLY, NormWorkspace, objective  # noqa: E402
from wma.runtime import load_workspace  # noqa: E402
from wma.settings import get_setting  # noqa: E402
from wma.tasks import load_task  # noqa: E402

SETTING, N_DEV, N_TEST = "smollm2-code-math-sv", 40, 100
PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer*"]
REF = "runs/slm_ref.json"
METHODS = {"ta": baselines.task_arithmetic_search, "ties": baselines.ties_search, "dare": baselines.dare_search}


def make_ws(budget, log_path=None):
    st = get_setting(SETTING)
    repos = {st["parent"], st["donors"]["swedish"]}
    dirs = {r: snapshot_download(r, allow_patterns=PATTERNS) for r in repos}
    ws = load_workspace(dirs[st["parent"]], {"swedish": dirs[st["donors"]["swedish"]]},
                        lambda n, s: load_task(n, s, n_dev=N_DEV, n_test=N_TEST), forward_budget=budget, log_path=log_path)
    ws.__class__ = NormWorkspace
    if os.path.exists(REF):
        ws.ref = {t: tuple(v) for t, v in json.load(open(REF)).items()}
    else:
        ws.ref = None
        ref = ws.calibrate("swedish")
        os.makedirs("runs", exist_ok=True)
        json.dump(ref, open(REF, "w"))
    return ws


def reference_rows(ws):
    """Test-split J terms for the parent and the Swedish donor (uncharged)."""
    out = {}
    for m in ("base", "swedish"):
        per = {t: ws.eval_model(m, t, "test")["score"] for t in OBJECTIVE_TASKS}
        arc = ws.eval_model(m, REPORT_ONLY[0], "test")["acc"]
        out[m] = {"test": per, "J": objective(per), "arc_easy": arc}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baselines", "agent", "refs"])
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--methods", nargs="+", default=["ta", "ties", "dare"], choices=sorted(METHODS))
    ap.add_argument("--model")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-runs", type=int, default=100)
    args = ap.parse_args()
    stamp = int(time.time())
    os.makedirs("runs", exist_ok=True)

    if args.mode == "refs":
        ws = make_ws(0)
        out = reference_rows(ws)
        json.dump(out, open(f"runs/slm_refs_{stamp}.json", "w"), indent=2)
        for m, r in out.items():
            print(m, {k: round(v, 3) for k, v in r["test"].items()}, "J", round(r["J"], 3), "arc", r["arc_easy"])
        return

    if args.mode == "baselines":
        results = {}
        for name in args.methods:
            ws = make_ws(args.budget)
            t0 = time.time()
            res = METHODS[name](ws, ["swedish"], list(OBJECTIVE_TASKS))
            res["test"]["arc_easy"] = ws.final_test(REPORT_ONLY[0])["acc"]
            res["J_test"] = objective(res["test"])
            res["seconds"] = time.time() - t0
            results[name] = res
            print(f"{name}: tried={res['tried']} config={res['config']} dev J={res['dev']:.3f} test J={res['J_test']:.3f} "
                  f"test={ {k: round(v, 3) for k, v in res['test'].items()} } ({res['seconds'] / 60:.0f} min)", flush=True)
            json.dump(results, open(f"runs/slm_baselines_{stamp}.json", "w"), indent=2, default=str)
        return

    from wma.agent import OpenAIChat, load_env, run_agent

    load_env()
    ws = make_ws(args.budget)
    out_dir = os.path.join("runs", f"agent_slm_{stamp}")
    t0 = time.time()
    res = run_agent(ws, OpenAIChat(args.model, args.reasoning_effort), [*OBJECTIVE_TASKS, *REPORT_ONLY],
                    args.max_turns, args.max_runs, out_dir)
    res["J_test"] = objective(res["test"])
    res["seconds"] = time.time() - t0
    json.dump({**res, "args": vars(args)}, open(os.path.join(out_dir, "result.json"), "w"), indent=2, default=str)
    print(f"agent: ended={res['ended']} turns={res['turns']} runs={res['runs']} passes={res['budget']['used']}/{res['budget']['total']}")
    print(f"tokens: {res['usage']}  test={ {k: round(v, 3) for k, v in res['test'].items()} } J_test={res['J_test']:.3f}  saved {out_dir}")


if __name__ == "__main__":
    main()

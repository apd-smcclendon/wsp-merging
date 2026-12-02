"""Refinement experiment: the agent starts from tuned baseline merges and tries to improve on them.

    .venv/Scripts/python scripts/run_refine_toy.py --model gpt-6-astra --seeds 0 1 2 3 4 \
        --starts ties slerp --start-budget 48 --refine-budget 48

Per seed: (1) run each start method's coefficient search (start budget, own workspace);
(2) install the best by dev; (3) scripted control: coordinate search over per-group scales with the
refine budget; (4) the LLM agent with the candidates and the same refine budget. Held-out test
accuracy is reported for the start, the scripted control and the agent. The agent never sees
test scores. Key: OPENAI_API_KEY in the environment or a gitignored .env file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma import baselines, refine  # noqa: E402
from wma.agent import OpenAIChat, load_env, run_agent  # noqa: E402
from wma.toy import TOY_SETTINGS, load_cifar10, load_toy_workspace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--setting", default="toy-animals-vehicles", choices=sorted(TOY_SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--starts", nargs="+", default=["ties", "slerp"], choices=sorted(baselines.METHODS))
    ap.add_argument("--start-budget", type=int, default=48)
    ap.add_argument("--refine-budget", type=int, default=48)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--skip-agent", action="store_true", help="run only the starts and the scripted control (free)")
    args = ap.parse_args()

    load_env()
    st = TOY_SETTINGS[args.setting]
    donors = list(st["donors"])
    skills = [st["skills"][d] for d in donors]
    all_tasks = list(st["tasks"])
    data = load_cifar10()
    llm = None if args.skip_agent else OpenAIChat(args.model, args.reasoning_effort)

    stamp = int(time.time())
    results = {}
    for seed in args.seeds:
        root = os.path.join("models", args.setting, f"seed{seed}")
        make_ws = lambda b, root=root: load_toy_workspace(root, args.setting, data, forward_budget=b)  # noqa: E731
        ws0 = make_ws(1)
        rec = {
            "base": float(np.mean([ws0.eval_model("base", t, "test")["acc"] for t in skills])),
            "ceiling": float(np.mean([ws0.eval_model(d, st["skills"][d], "test")["acc"] for d in donors])),
        }
        cands = refine.make_candidates(make_ws, donors, skills, args.starts, args.start_budget)
        best = refine.best_by_dev(cands)
        rec["starts"] = {m: {"dev": c["dev"], "test_mean": c["test_mean"], "config": c["config"]} for m, c in cands.items()}
        rec["best_start"] = best

        w = make_ws(args.refine_budget)
        sr = refine.scripted_refine(w, cands[best]["tensors"], cands[best]["dev"], skills)
        rec["scripted"] = {"dev": sr["dev"], "test_mean": sr["test_mean"], "config": sr["config"], "tried": sr["tried"]}

        if llm:
            w = make_ws(args.refine_budget)
            out_dir = os.path.join("runs", f"refine_{args.setting}_seed{seed}_{stamp}")
            res = run_agent(w, llm, all_tasks, max_turns=args.max_turns, out_dir=out_dir,
                            candidates=refine.candidates_view(cands), init_best=best)
            rec["agent"] = {**res, "test_mean": float(np.mean([res["test"][t] for t in skills]))}
        results[seed] = rec
        line = f"seed {seed}: start({best}) {cands[best]['test_mean']:.3f}  scripted {sr['test_mean']:.3f}"
        if llm:
            line += f"  agent {rec['agent']['test_mean']:.3f} (turns {rec['agent']['turns']}, passes {rec['agent']['budget']['used']})"
        print(line, flush=True)

    rows = {"start (best by dev)": lambda r: r["starts"][r["best_start"]]["test_mean"], "scripted refine": lambda r: r["scripted"]["test_mean"]}
    for m in args.starts:
        rows[f"  start: {m}"] = lambda r, m=m: r["starts"][m]["test_mean"]
    if llm:
        rows["AGENT refine"] = lambda r: r["agent"]["test_mean"]
    print(f"\ntest mean skill accuracy over seeds {args.seeds} (starts {args.starts}, refine budget {args.refine_budget})")
    base = np.array([results[s]["base"] for s in args.seeds])
    ceil = np.array([results[s]["ceiling"] for s in args.seeds])
    start_v = np.array([rows["start (best by dev)"](results[s]) for s in args.seeds])
    print(f"{'method':24s}{'mean':>8s}{'sd':>8s}{'gap closed':>12s}{'vs start':>10s}")
    for name, f in rows.items():
        v = np.array([f(results[s]) for s in args.seeds])
        print(f"{name:24s}{v.mean():8.3f}{v.std():8.3f}{((v - base) / (ceil - base)).mean():12.2f}{(v - start_v).mean():+10.3f}")
    print(f"{'base':24s}{base.mean():8.3f}\n{'ceiling':24s}{ceil.mean():8.3f}")
    if llm:
        a = np.array([rows['AGENT refine'](results[s]) for s in args.seeds])
        sc = np.array([rows['scripted refine'](results[s]) for s in args.seeds])
        print("agent - scripted per seed:", np.round(a - sc, 3), " agent - start per seed:", np.round(a - start_v, 3))

    os.makedirs("runs", exist_ok=True)
    out = os.path.join("runs", f"refine_{args.setting}_{stamp}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2, default=str)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

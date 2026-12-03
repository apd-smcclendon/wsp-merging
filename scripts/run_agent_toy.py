"""Run the LLM merging agent on a toy seed and compare with the baselines at the same budget.

    .venv/Scripts/python scripts/run_agent_toy.py --model <openai-model> --seed 0 --budget 48

The API key is read from OPENAI_API_KEY or from a gitignored .env file in the repo root
(one line: OPENAI_API_KEY=sk-...). Transcript, access log and result go to runs/agent_*/.
Needs the toy models from scripts/build_toy.py and (for the comparison table) a baselines run.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma.agent import OpenAIChat, load_env, run_agent  # noqa: E402
from wma.toy import TOY_SETTINGS, load_cifar10, load_toy_workspace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="OpenAI model name (you choose; no default)")
    ap.add_argument("--reasoning-effort", default=None, help="passed through if set (reasoning models)")
    ap.add_argument("--setting", default="toy-animals-vehicles", choices=sorted(TOY_SETTINGS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=48, help="forward passes (match the baselines)")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-runs", type=int, default=100)
    ap.add_argument("--rich", action="store_true", help="forward/ablate also return per-class accuracy, confusion, mean logits")
    args = ap.parse_args()

    load_env()
    st = TOY_SETTINGS[args.setting]
    skills = [st["skills"][d] for d in st["donors"]]
    root = os.path.join("models", args.setting, f"seed{args.seed}")
    ws = load_toy_workspace(root, args.setting, load_cifar10(), forward_budget=args.budget)
    ws.rich = args.rich
    llm = OpenAIChat(args.model, args.reasoning_effort)

    out_dir = os.path.join("runs", f"agent{'rich' if args.rich else ''}_{args.setting}_seed{args.seed}_{int(time.time())}")
    t0 = time.time()
    res = run_agent(ws, llm, list(st["tasks"]), args.max_turns, args.max_runs, out_dir)
    res["seconds"] = time.time() - t0
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump({**res, "args": vars(args)}, f, indent=2)

    agent_mean = float(np.mean([res["test"][t] for t in skills]))
    print(f"\nagent: ended={res['ended']} turns={res['turns']} runs={res['runs']} passes={res['budget']['used']}/{res['budget']['total']}")
    print(f"tokens: prompt={res['usage']['prompt']:,} completion={res['usage']['completion']:,}")
    print("agent test acc: " + " ".join(f"{t}={a:.3f}" for t, a in res["test"].items()) + f"  mean skill={agent_mean:.3f}")

    files = sorted(glob.glob(f"runs/baselines_{args.setting}_*.json"))
    if files:
        b = json.load(open(files[-1]))["results"].get(str(args.seed))
        if b:
            print(f"\nsame seed, baselines at budget {json.load(open(files[-1]))['args']['budget']} (test accuracy):")
            base = np.mean([b["base"][t] for t in skills])
            ceil = np.mean(list(b["ceiling"].values()))
            rows = {"base": base}
            for m, r in b.items():
                if m not in ("base", "ceiling"):
                    rows[m] = np.mean([r["test_all"][t] for t in skills])
            rows["AGENT"] = agent_mean
            for m, v in rows.items():
                print(f"  {m:22s} mean skill={v:.3f}  gap closed={(v - base) / (ceil - base):.2f}")
            print(f"  {'ceiling':22s} mean skill={ceil:.3f}")
    print(f"\nsaved {out_dir}")


if __name__ == "__main__":
    main()

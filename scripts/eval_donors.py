"""Score the parent and both donors on code, math and a retention task (log-likelihood only).

Downloads the three models (about 1.5 GB each in bf16) into the HF cache on first run.

    .venv/Scripts/python scripts/eval_donors.py --n 100
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from huggingface_hub import snapshot_download  # noqa: E402

from wma.runtime import load_workspace  # noqa: E402
from wma.tasks import load_task  # noqa: E402

PARENT = "Qwen/Qwen3-0.6B"
CODE_DONOR = "suayptalha/Qwen3-0.6B-Code-Expert"
MATH_DONOR = "reaperdoesntknow/Qwen3-0.6B-Distilled-30B-A3B-Thinking-SFT"
PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="items per task (dev split)")
    ap.add_argument("--tasks", nargs="+", default=["gsm8k", "mbpp", "arc_easy"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    args = ap.parse_args()

    dirs = {m: snapshot_download(m, allow_patterns=PATTERNS) for m in (PARENT, CODE_DONOR, MATH_DONOR)}
    ws = load_workspace(
        dirs[PARENT],
        {"code": dirs[CODE_DONOR], "math": dirs[MATH_DONOR]},
        task_loader=lambda name, split: load_task(name, split),
        batch_size=args.batch_size,
        max_len=args.max_len,
    )

    results = {}
    for model_id in ("base", "code", "math"):
        results[model_id] = {}
        for task in args.tasks:
            t0 = time.time()
            m = ws.eval_model(model_id, task, "dev", args.n)
            results[model_id][task] = m
            key = "nll" if "nll" in m else "acc"
            print(f"{model_id:5s} {task:9s} {key}={m[key]:.4f}  n={m['n']}  ({time.time() - t0:.0f}s)", flush=True)

    print("\n== does each donor beat the parent on its own skill? ==")
    checks = [("code", "mbpp", "nll", "lower"), ("math", "gsm8k", "nll", "lower")]
    for donor, task, key, better in checks:
        if task not in results["base"]:
            continue
        b, d = results["base"][task][key], results[donor][task][key]
        ok = d < b if better == "lower" else d > b
        print(f"{donor:5s} on {task}: parent {b:.4f} -> donor {d:.4f}  {'BETTER' if ok else 'NOT better'}")
    if "arc_easy" in results["base"]:
        print("retention (arc_easy acc): " + ", ".join(f"{m}={results[m]['arc_easy']['acc']:.3f}" for m in results))
    print("\nNote: NLL on reference solutions is a proxy. Donors tuned for chat/thinking formats may look")
    print("worse here than their task accuracy would show. Treat 'NOT better' as a prompt to check, not proof.")

    os.makedirs("runs", exist_ok=True)
    out = os.path.join("runs", f"eval_donors_{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

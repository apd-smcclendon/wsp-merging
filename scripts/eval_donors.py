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
from wma.tasks import gsm8k_fewshot_prefix, load_task  # noqa: E402

PARENT = "Qwen/Qwen3-0.6B"
CODE_DONOR = "suayptalha/Qwen3-0.6B-Code-Expert"
MATH_DONOR = "reaperdoesntknow/Qwen3-0.6B-Distilled-30B-A3B-Thinking-SFT"
PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="items per task (dev split)")
    ap.add_argument("--acc-n", type=int, default=48, help="GSM8K items for generation accuracy (0 to skip)")
    ap.add_argument("--acc-max-new", type=int, default=256, help="max new tokens for generation accuracy")
    ap.add_argument("--acc-batch", type=int, default=16, help="generation batch size")
    ap.add_argument("--shots", type=int, default=4, help="few-shot examples in the generation prompt")
    ap.add_argument("--models", nargs="+", default=["base", "code", "math"])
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

    prefix = gsm8k_fewshot_prefix(args.shots) if args.acc_n and args.shots else ""
    results = {}
    for model_id in args.models:
        results[model_id] = {}
        for task in args.tasks:
            t0 = time.time()
            m = ws.eval_model(model_id, task, "dev", args.n)
            results[model_id][task] = m
            key = "nll" if "nll" in m else "acc"
            print(f"{model_id:5s} {task:9s} {key}={m[key]:.4f}  n={m['n']}  ({time.time() - t0:.0f}s)", flush=True)
        if args.acc_n:
            t0 = time.time()
            a = ws.eval_gsm8k_accuracy(
                model_id, args.acc_n, max_new_tokens=args.acc_max_new, batch_size=args.acc_batch, prefix=prefix
            )
            results[model_id]["gsm8k_gen_acc"] = a
            print(
                f"{model_id:5s} gsm8k_gen  acc={a['acc']:.3f}  n={a['n']}  no_answer={a['no_answer']}"
                f"  shots={args.shots} max_new={args.acc_max_new}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
            s0 = a["samples"][0]
            print(f"      sample: gold={s0['gold']} pred={s0['pred']} text={s0['text'][:160]!r}", flush=True)

    def have(*ms):
        return all(m in results for m in ms)

    print("\n== does each donor beat the parent on its own skill? (NLL, lower is better) ==")
    for donor, task in [("code", "mbpp"), ("math", "gsm8k")]:
        if have("base", donor) and task in results["base"]:
            b, d = results["base"][task]["nll"], results[donor][task]["nll"]
            print(f"{donor:5s} on {task}: parent {b:.4f} -> donor {d:.4f}  {'BETTER' if d < b else 'NOT better'}")

    if have("base", "code", "math") and "gsm8k" in args.tasks and "mbpp" in args.tasks:
        print("\n== specificity: NLL gain over parent (positive = improved) ==")
        print(f"{'':6s}{'on gsm8k':>10s}{'on mbpp':>10s}")
        for donor in ("code", "math"):
            g = results["base"]["gsm8k"]["nll"] - results[donor]["gsm8k"]["nll"]
            c = results["base"]["mbpp"]["nll"] - results[donor]["mbpp"]["nll"]
            print(f"{donor:6s}{g:10.4f}{c:10.4f}")
        print("complementary donors should each gain most on their own task (math on gsm8k, code on mbpp).")

    if "arc_easy" in args.tasks:
        print("\nretention (arc_easy acc): " + ", ".join(f"{m}={results[m]['arc_easy']['acc']:.3f}" for m in results))
    if args.acc_n:
        print("gsm8k generation accuracy: " + ", ".join(f"{m}={results[m]['gsm8k_gen_acc']['acc']:.3f}" for m in results))
    print("\nNote: NLL on reference solutions is a proxy. Donors tuned for chat/thinking formats may look")
    print("worse here than their task accuracy would show. Treat 'NOT better' as a prompt to check, not proof.")

    os.makedirs("runs", exist_ok=True)
    out = os.path.join("runs", f"eval_donors_{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

"""Score a setting's parent and donors on each skill task plus a retention task (log-likelihood).

Settings (parent + donors + skills) are defined in src/wma/settings.py. Models are downloaded into
the HF cache on first run.

    .venv/Scripts/python scripts/eval_donors.py --setting qwen3-code-thinking --n 200
    .venv/Scripts/python scripts/eval_donors.py --list
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from huggingface_hub import snapshot_download  # noqa: E402

from wma.runtime import load_workspace  # noqa: E402
from wma.settings import SETTINGS, get_setting  # noqa: E402
from wma.tasks import gsm8k_fewshot_prefix, load_task  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "tokenizer*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="qwen3-code-thinking")
    ap.add_argument("--list", action="store_true", help="list settings and exit")
    ap.add_argument("--n", type=int, default=200, help="items per task (dev split)")
    ap.add_argument("--acc-n", type=int, default=None, help="GSM8K generation items (default: per setting; 0 skips)")
    ap.add_argument("--acc-max-new", type=int, default=256, help="max new tokens for generation accuracy")
    ap.add_argument("--acc-batch", type=int, default=16, help="generation batch size")
    ap.add_argument("--shots", type=int, default=4, help="few-shot examples in the generation prompt")
    ap.add_argument("--models", nargs="+", default=None, help="subset of: base and the setting's donors")
    ap.add_argument("--tasks", nargs="+", default=None, help="override the setting's tasks")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    args = ap.parse_args()

    if args.list:
        for name, s in SETTINGS.items():
            print(f"{name}: parent={s['parent']} donors={s['donors']} tasks={s['tasks']}")
        return

    st = get_setting(args.setting)
    tasks = args.tasks or st["tasks"]
    models = args.models or ["base", *st["donors"]]
    acc_n = st.get("acc_n", 0) if args.acc_n is None else args.acc_n
    do_gen = bool(acc_n) and "gsm8k" in tasks

    dirs = {m: snapshot_download(m, allow_patterns=PATTERNS) for m in {st["parent"], *st["donors"].values()}}
    ws = load_workspace(
        dirs[st["parent"]],
        {d: dirs[repo] for d, repo in st["donors"].items()},
        task_loader=lambda name, split: load_task(name, split),
        batch_size=args.batch_size,
        max_len=args.max_len,
    )

    prefix = gsm8k_fewshot_prefix(args.shots) if do_gen and args.shots else ""
    results = {}
    for model_id in models:
        results[model_id] = {}
        for task in tasks:
            t0 = time.time()
            m = ws.eval_model(model_id, task, "dev", args.n)
            results[model_id][task] = m
            key = "nll" if "nll" in m else "acc"
            print(f"{model_id:8s} {task:13s} {key}={m[key]:.4f}  n={m['n']}  ({time.time() - t0:.0f}s)", flush=True)
        if do_gen:
            t0 = time.time()
            a = ws.eval_gsm8k_accuracy(
                model_id, acc_n, max_new_tokens=args.acc_max_new, batch_size=args.acc_batch, prefix=prefix
            )
            results[model_id]["gsm8k_gen_acc"] = a
            print(
                f"{model_id:8s} gsm8k_gen      acc={a['acc']:.3f}  n={a['n']}  no_answer={a['no_answer']}"
                f"  shots={args.shots} max_new={args.acc_max_new}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
            s0 = a["samples"][0]
            print(f"         sample: gold={s0['gold']} pred={s0['pred']} text={s0['text'][:160]!r}", flush=True)

    nll_tasks = [t for t in tasks if "nll" in results[models[0]][t]]
    donors = [m for m in models if m != "base"]

    if "base" in results and donors:
        print("\n== does each donor beat the parent on its own skill? (NLL, lower is better) ==")
        for d in donors:
            task = st["skills"].get(d)
            if task in nll_tasks:
                b, x = results["base"][task]["nll"], results[d][task]["nll"]
                print(f"{d:8s} on {task}: parent {b:.4f} -> donor {x:.4f}  {'BETTER' if x < b else 'NOT better'}")

        print("\n== specificity: NLL gain over parent (positive = improved; * = donor's own skill) ==")
        print(f"{'':9s}" + "".join(f"{t:>14s}" for t in nll_tasks))
        for d in donors:
            cells = []
            for t in nll_tasks:
                g = results["base"][t]["nll"] - results[d][t]["nll"]
                cells.append(f"{g:13.4f}" + ("*" if st["skills"].get(d) == t else " "))
            print(f"{d:9s}" + "".join(cells))
        print("clean specialists gain most on their own (*) column; similar gains everywhere means overlap or")
        print("a generic prompt-format effect rather than skill.")

    for t in tasks:
        if t not in nll_tasks:
            print(f"\n{t} (acc): " + ", ".join(f"{m}={results[m][t]['acc']:.3f}" for m in results))
    if do_gen:
        print("gsm8k generation accuracy: " + ", ".join(f"{m}={results[m]['gsm8k_gen_acc']['acc']:.3f}" for m in results))
    print("\nNote: NLL on reference text is a proxy. Donors tuned for chat/thinking formats may look worse")
    print("here than their task accuracy would show. Treat 'NOT better' as a prompt to check, not proof.")

    os.makedirs("runs", exist_ok=True)
    out = os.path.join("runs", f"eval_{args.setting}_{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump({"setting": args.setting, "args": vars(args), "results": results}, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

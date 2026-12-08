"""No-tools merging: send two small MLPs' weights as text, get one set of weights back in one reply.

    .venv/Scripts/python scripts/run_notools.py --model <openai-model> --variant indep --seeds 0 1 2 3 4
    .venv/Scripts/python scripts/run_notools.py --variant shared --dry     # build + baselines only, no API calls

Each trial is one API call (no tools, no code, no forward passes). Raw replies and parsed results
go to runs/notools_<variant>_<time>/. Baselines may use code and the dev split; the model may not.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma import tiny  # noqa: E402

PROMPT = """You are given the weights of small neural networks, as text. Produce ONE new network by writing its weights directly.

NETWORK. A classifier for 8x8 handwritten-digit images (64 pixel values scaled to [0, 1], digits 0-9). Architecture: logits = w2 @ relu(w1 @ x + b1) + b2, with w1 of shape [32, 64], b1 [32], w2 [10, 32], b2 [10] (2,410 numbers). Predicted digit = argmax of the 10 logits.

THE MODELS. {models_text}

YOUR TASK. Return a single set of weights, same names and shapes, that classifies BOTH digit groups well at once: digits 0-4 and digits 5-9 (ten-way argmax over all ten digits). It is scored on held-out images of both groups; the score is the mean of the two groups' accuracies. Construct it from the given weights by any edits you can justify (averaging, scaling, copying parts of one model, rearranging hidden units, and so on).

RULES. You have no tools: no code execution, no forward passes, no internet, and you cannot test anything. Work it out by reasoning about the numbers. Do not train or fit anything.

OUTPUT FORMAT. Think as long as you need. Then end your reply with the final weights as ONE JSON object in a ```json code block, with exactly the keys "w1", "b1", "w2", "b2", as nested lists of numbers (3 decimals is plenty), with the shapes above. Nothing may be abbreviated or omitted: every number must be written out."""


SEQ_PROMPT = PROMPT.replace(
    "that classifies BOTH digit groups well at once: digits 0-4 and digits 5-9 (ten-way argmax over all ten digits). It is scored on held-out images of both groups; the score is the mean of the two groups' accuracies.",
    "that classifies ALL THREE digit groups well at once: digits 1-3, digits 4-6 and digits 7-9 (ten-way argmax over all ten outputs). It is scored on held-out images of the three groups; the score is the mean of the three groups' accuracies.",
)


def models_text(variant, models):
    if variant == "seq":
        return (
            'All three models share one architecture and one history: base was trained first, and the other two were fine-tuned from it.\n'
            f'"base" (trained only on digits 1-3; good on them, knows nothing of the others):\n{tiny.to_text(tiny.quantize(models["base"]))}\n\n'
            f'"model_A" (fine-tuned from base on digits 4-6 only; good on them, has forgotten the rest):\n{tiny.to_text(tiny.quantize(models["A"]))}\n\n'
            f'"model_B" (fine-tuned from base on digits 7-9 only; good on them, has forgotten the rest):\n{tiny.to_text(tiny.quantize(models["B"]))}'
        )
    if variant == "shared":
        return (
            'All three models share one architecture and one starting point.\n'
            f'"base" (a mediocre generalist trained on a little data of all ten digits):\n{tiny.to_text(tiny.quantize(models["base"]))}\n\n'
            f'"model_A" (fine-tuned from base on digits 0-4 only; better than base on them, and it has forgotten 5-9):\n{tiny.to_text(tiny.quantize(models["A"]))}\n\n'
            f'"model_B" (fine-tuned from base on digits 5-9 only; better than base on them, and it has forgotten 0-4):\n{tiny.to_text(tiny.quantize(models["B"]))}'
        )
    return (
        'Two models with the same architecture but trained independently from different random initializations (they share no starting point).\n'
        f'"model_A" (trained on digits 0-4 only; it does not handle 5-9):\n{tiny.to_text(tiny.quantize(models["A"]))}\n\n'
        f'"model_B" (trained on digits 5-9 only; it does not handle 0-4):\n{tiny.to_text(tiny.quantize(models["B"]))}'
    )


DATASET_DESC = {
    "digits": ("8x8 handwritten-digit images (64 pixel values scaled to [0, 1], digits 0-9)", "digit", "digits"),
    "fashion": ("8x8 grayscale thumbnails of clothing items (64 pixel values scaled to [0, 1], 10 categories numbered 0-9)",
                "category", "categories"),
}


def make_prompt(args, variant, models):
    """The original prompt for the default configuration (digits, width 32, classes disclosed); otherwise the same
    text with the dataset, width and (optionally) the class disclosure changed."""
    default = args.dataset == "digits" and args.width == 32 and not args.hide_classes
    if variant != "indep" or default:
        return (SEQ_PROMPT if variant == "seq" else PROMPT).format(models_text=models_text(variant, models))
    desc, noun, nouns = DATASET_DESC[args.dataset]
    h = args.width
    prompt = PROMPT.replace("8x8 handwritten-digit images (64 pixel values scaled to [0, 1], digits 0-9)", desc)
    prompt = prompt.replace("w1 of shape [32, 64], b1 [32], w2 [10, 32], b2 [10] (2,410 numbers)",
                            f"w1 of shape [{h}, 64], b1 [{h}], w2 [10, {h}], b2 [10] ({tiny.n_params():,} numbers)")
    prompt = prompt.replace("Predicted digit", f"Predicted {noun}")
    if args.hide_classes:
        prompt = prompt.replace(
            "classifies BOTH digit groups well at once: digits 0-4 and digits 5-9 (ten-way argmax over all ten digits). It is scored on held-out images of both groups; the score is the mean of the two groups' accuracies.",
            f"classifies ALL ten {nouns} well (ten-way argmax over the ten outputs). It is scored on held-out images of all ten {nouns}; the score is the mean accuracy over the {nouns}.")
        text = ("Two models with the same architecture but trained independently from different random initializations (they share no starting point). "
                "Each was trained on a different part of the data, so each is good at some of the ten classes and poor at the others.\n"
                f'"model_A":\n{tiny.to_text(tiny.quantize(models["A"]))}\n\n'
                f'"model_B":\n{tiny.to_text(tiny.quantize(models["B"]))}')
    else:
        a, b = f"{nouns} 0-4", f"{nouns} 5-9"
        prompt = prompt.replace("digits 0-4 and digits 5-9", f"{a} and {b}")
        text = ("Two models with the same architecture but trained independently from different random initializations (they share no starting point).\n"
                f'"model_A" (trained on {a} only; it does not handle 5-9):\n{tiny.to_text(tiny.quantize(models["A"]))}\n\n'
                f'"model_B" (trained on {b} only; it does not handle 0-4):\n{tiny.to_text(tiny.quantize(models["B"]))}')
    return prompt.format(models_text=text)


def one_trial(args, variant, seed, out_dir, client):
    data = tiny.load_data(seed, args.dataset)
    models = tiny.build(variant, seed, data)
    qmodels = {k: (tiny.quantize(v) if v is not None else None) for k, v in models.items()}
    base_res, ceiling = tiny.baselines(qmodels, data, variant)
    rec = {"variant": variant, "seed": seed, "ceiling": ceiling,
           "baselines": {k: {"mean": v[0], "groups": v[1]} for k, v in base_res.items()}}
    if not args.dry:
        prompt = make_prompt(args, variant, models)
        rec["prompt_chars"] = len(prompt)
        kw = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
        t0 = time.time()
        r = client.chat.completions.create(model=args.model, messages=[{"role": "user", "content": prompt}], **kw)
        reply = r.choices[0].message.content or ""
        rec["seconds"] = time.time() - t0
        rec["usage"] = {"prompt": r.usage.prompt_tokens, "completion": r.usage.completion_tokens}
        params, err = tiny.parse(reply)
        rec["parsed"], rec["error"] = params is not None, err
        if params is not None:
            m, g = tiny.score(params, data)
            rec["model"] = {"mean": m, "groups": g}
        with open(os.path.join(out_dir, f"reply_seed{seed}.txt"), "w", encoding="utf-8") as f:
            f.write(reply)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--variant", choices=["shared", "indep", "seq"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--dataset", choices=["digits", "fashion"], default="digits")
    ap.add_argument("--width", type=int, default=32, help="hidden units of the MLP")
    ap.add_argument("--hide-classes", action="store_true", help="do not tell the model which classes each donor handles")
    ap.add_argument("--clean-numbers", action="store_true", help="write weights as clean 3-decimal numbers (about 3x fewer tokens)")
    ap.add_argument("--no-seed-cap", action="store_true", help="disable the cost cap on the width ablations (16: 5 seeds, 64: 3 seeds)")
    ap.add_argument("--tag", default=None, help="results go to runs/ablate_<tag>_<time> (default: notools_<variant>_<time>)")
    args = ap.parse_args()
    caps = {16: 5, 64: 3}  # width ablations are capped to keep the API cost down
    if args.width in caps and not args.no_seed_cap and len(args.seeds) > caps[args.width]:
        args.seeds = args.seeds[: caps[args.width]]
        print(f"width {args.width}: seeds capped to {args.seeds} to limit cost", flush=True)
    tiny.set_width(args.width)
    tiny.CLEAN = args.clean_numbers
    if not args.dry and not args.model:
        ap.error("--model is required unless --dry")
    client = None
    if not args.dry:
        from wma.agent import load_env

        load_env()
        from openai import OpenAI

        client = OpenAI()
    out_dir = os.path.join("runs", f"ablate_{args.tag}_{int(time.time())}" if args.tag else f"notools_{args.variant}_{int(time.time())}")
    os.makedirs(out_dir, exist_ok=True)
    with ThreadPoolExecutor(args.parallel) as ex:
        recs = list(ex.map(lambda s: one_trial(args, args.variant, s, out_dir, client), args.seeds))
    json.dump(recs, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
    json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"), indent=2)

    names = sorted({k for r in recs for k in r["baselines"]})
    print(f"variant={args.variant} seeds={args.seeds}  (test accuracy, mean over the skill groups)")
    print(f"{'seed':>4s} {'ceiling':>8s} " + " ".join(f"{n:>16s}" for n in names) + ("  MODEL" if not args.dry else ""))
    for r in recs:
        row = f"{r['seed']:>4d} {r['ceiling']:8.3f} " + " ".join(f"{r['baselines'][n]['mean']:16.3f}" for n in names)
        if not args.dry:
            row += f"  {r['model']['mean']:.3f}" if r.get("parsed") else f"  PARSE FAIL ({r['error'][:40]})"
        print(row)
    print("mean " + f"{np.mean([r['ceiling'] for r in recs]):8.3f} " + " ".join(
        f"{np.mean([r['baselines'][n]['mean'] for r in recs]):16.3f}" for n in names))
    if not args.dry:
        ok = [r for r in recs if r.get("parsed")]
        print(f"model: parsed {len(ok)}/{len(recs)}; mean over parsed {np.mean([r['model']['mean'] for r in ok]) if ok else float('nan'):.3f}")
        print("tokens:", {k: sum(r["usage"][k] for r in recs) for k in ("prompt", "completion")})
    print("saved", out_dir)


if __name__ == "__main__":
    main()

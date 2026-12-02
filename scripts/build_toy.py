"""Train the toy CIFAR-10 parent and donors, then print each model's accuracy per task.

    .venv/Scripts/python scripts/build_toy.py --seeds 0 1 2

Weights go to models/<setting>/seed<k>/<model>/model.safetensors (gitignored). The CIFAR-10
download is cached in data/ (gitignored).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wma.toy import TOY_SETTINGS, build_toy, load_cifar10, load_toy_workspace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="toy-animals-vehicles", choices=sorted(TOY_SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--parent-per-class", type=int, default=1000)
    ap.add_argument("--parent-epochs", type=int, default=10)
    ap.add_argument("--donor-epochs", type=int, default=3)
    ap.add_argument("--reuse-parent", default=None, help="setting whose seed<k>/base parent to reuse")
    args = ap.parse_args()

    st = TOY_SETTINGS[args.setting]
    data = load_cifar10()
    tasks = list(st["tasks"])
    allres = {}
    for seed in args.seeds:
        root = os.path.join("models", args.setting, f"seed{seed}")
        t0 = time.time()
        parent_state = None
        if args.reuse_parent:  # share the parent of an already built setting (same seed)
            from safetensors.torch import load_file

            parent_state = load_file(os.path.join("models", args.reuse_parent, f"seed{seed}", "base", "model.safetensors"))
        build_toy(root, args.setting, seed, data, args.parent_per_class, args.parent_epochs, args.donor_epochs,
                  log=lambda m: None, parent_state=parent_state)
        ws = load_toy_workspace(root, args.setting, data)
        res = {m: {t: ws.eval_model(m, t, "dev")["acc"] for t in tasks} for m in ["base", *st["donors"]]}
        allres[seed] = res
        print(f"\nseed {seed} ({time.time() - t0:.0f}s), dev accuracy (* = donor's own skill)")
        print(f"{'':10s}" + "".join(f"{t:>10s}" for t in tasks))
        for m, row in res.items():
            print(f"{m:10s}" + "".join(f"{row[t]:9.3f}" + ("*" if st['skills'].get(m) == t else " ") for t in tasks))

    os.makedirs("runs", exist_ok=True)
    out = os.path.join("runs", f"toy_{args.setting}_{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "results": allres}, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

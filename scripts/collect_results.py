"""Collect every experiment result into one file, results/paper_results.json.

    .venv/Scripts/python scripts/collect_results.py

Reads the raw outputs under runs/ (and nothing else), recomputes summaries and paired bootstrap intervals, and
records provenance (source files, git commit). Rerun after any experiment changes. Numbers in the paper must
come from this file. Needs runs/mechanism_*.json (scripts/mechanism_summary.py) and runs/indep_baselines_cache.json
(scripts/bootstrap_stats.py) to exist.
"""
import glob
import json
import os
import subprocess
import time

import numpy as np
from scipy.stats import wilcoxon

RNG = np.random.RandomState(0)
OUT = {}


def jl(path):
    return json.load(open(path))


def latest(pattern):
    fs = sorted(glob.glob(pattern))
    return fs[-1] if fs else None


def paired(a, b, seeds):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    boots = d[RNG.randint(0, len(d), (20000, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    try:
        p = float(wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    except ValueError:
        p = None
    return {"n": len(d), "mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)], "wins": w, "ties": len(d) - w - l,
            "losses": l, "wilcoxon_p": p, "per_seed_diff": {str(s): float(x) for s, x in zip(seeds, d)}}


def notools_recs(pattern):
    """seed -> record (parsed trials only), from every matching results.json (later files override earlier)."""
    recs, files = {}, []
    for f in sorted(glob.glob(pattern)):
        files.append(f)
        for r in jl(f):
            if r.get("parsed"):
                recs[r["seed"]] = r
    return recs, files


def summarize_notools(recs, baseline_of, compare, label):
    seeds = sorted(recs)
    out = {"seeds": seeds, "model": {str(s): recs[s]["model"]["mean"] for s in seeds},
           "ceiling": {str(s): recs[s]["ceiling"] for s in seeds}, "baselines": {}, "comparisons": {}}
    names = sorted({k for s in seeds for k in baseline_of(recs[s]) })
    for k in names:
        vals = {str(s): baseline_of(recs[s]).get(k) for s in seeds if baseline_of(recs[s]).get(k) is not None}
        out["baselines"][k] = vals
    out["means"] = {"model": float(np.mean(list(out["model"].values()))), "ceiling": float(np.mean(list(out["ceiling"].values()))),
                    **{k: float(np.mean(list(v.values()))) for k, v in out["baselines"].items() if len(v) == len(seeds)}}
    for k in compare:
        if k in out["baselines"] and len(out["baselines"][k]) == len(seeds):
            out["comparisons"][f"model_minus_{k}"] = paired([out["model"][str(s)] for s in seeds],
                                                            [out["baselines"][k][str(s)] for s in seeds], seeds)
    usage = [recs[s].get("usage") for s in seeds if recs[s].get("usage")]
    if usage:
        out["tokens_per_trial"] = {"prompt": float(np.mean([u["prompt"] for u in usage])),
                                   "completion": float(np.mean([u["completion"] for u in usage]))}
    out["description"] = label
    return out


# ---- no-tools, independent init: main result (float32-artifact number format) ----------------------------------------
def indep_main():
    recs, files = notools_recs("runs/notools_indep_*/results.json")
    cache = jl("runs/indep_baselines_cache.json")
    out = summarize_notools(recs, lambda r: cache.get(str(r["seed"]), {}), ["zipit", "aligned_average", "rebasin_activation", "average"],
                            "No tools. Two 64-32-10 MLPs trained from independent initializations, one on digits 0-4 and one on 5-9; "
                            "the model returns a merged network. Prompt weights written as raw float32 expansions.")
    out["baseline_names"] = {"aligned_average": "Git Re-Basin weight matching", "rebasin_activation": "Git Re-Basin activation matching",
                             "zipit": "ZipIt (own one-layer reimplementation)", "average": "plain average",
                             "stack_by_norm": "own diagnostic, not a published method", "stack_by_ablation": "own diagnostic, not a published method"}
    out["sources"] = files + ["runs/indep_baselines_cache.json"]
    out["format"] = "raw float32 numbers"
    return out


# ---- ablations (clean number format) ---------------------------------------------------------------------------------
def ablations():
    out = {}
    for d in sorted(glob.glob("runs/ablate_*")):
        if not os.path.exists(d + "/results.json"):
            out[os.path.basename(d)] = {"status": "no results.json (run did not finish)"}
            continue
        a = jl(d + "/args.json")
        recs, _ = notools_recs(d + "/results.json")
        tag = a.get("tag") or os.path.basename(d).split("_")[1]
        s = summarize_notools(recs, lambda r: {k: v["mean"] for k, v in r["baselines"].items()},
                              ["zipit", "aligned_average", "rebasin_activation", "average"], f"ablation {tag}")
        s["args"] = {k: a.get(k) for k in ("dataset", "width", "hide_classes", "clean_numbers", "tag", "recovered_after_crash")}
        s["source"] = d
        out[tag] = s
    if "control_clean" in out and "hide_classes" in out and "model" in out["control_clean"]:
        c, h = out["control_clean"], out["hide_classes"]
        common = sorted(set(c["model"]) & set(h["model"]), key=int)
        out["hide_classes"]["comparisons"]["hidden_minus_disclosed_same_seeds"] = paired(
            [h["model"][s] for s in common], [c["model"][s] for s in common], common)
    return out


# ---- no-tools, same parent ('seq') -----------------------------------------------------------------------------------
def seq():
    recs, files = notools_recs("runs/notools_seq_*/results.json")
    out = summarize_notools(recs, lambda r: {k: v["mean"] for k, v in r["baselines"].items()},
                            ["task_arithmetic", "ties", "dare", "average"],
                            "No tools. Parent trained on digits 1-3, donor A fine-tuned on 4-6, donor B on 7-9; score = mean accuracy over "
                            "the three groups.")
    out["sources"] = files
    return out


# ---- same parent, two groups (baselines only; the model was not run here) --------------------------------------------
def shared_two_group(seeds=(0, 1, 2, 3, 4)):
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from wma import tiny

    per, ceil = {}, {}
    for sd in seeds:
        data = tiny.load_data(sd)
        m = tiny.build("shared", sd, data)
        q = {k: (tiny.quantize(v) if v is not None else None) for k, v in m.items()}
        b, c = tiny.baselines(q, data, "shared")
        per[str(sd)] = {k: v[0] for k, v in b.items()}
        ceil[str(sd)] = c
    names = sorted({k for v in per.values() for k in v})
    return {"seeds": list(seeds), "per_seed": per, "ceiling": ceil,
            "means": {**{k: float(np.mean([per[s][k] for s in per])) for k in names}, "ceiling": float(np.mean(list(ceil.values())))},
            "description": "Parent trained on a little data of all ten digits; donors fine-tuned on digits 0-4 and 5-9 (same parent). "
                           "Baselines only: the no-tools model was NOT run on this variant. Baselines tuned on the dev split; 5 seeds.",
            "model_run": False}


# ---- tool-using agent on the toy CNN ----------------------------------------------------------------------------------
def toy():
    out = {}
    skills = ("animals", "vehicles")
    for setting, prefix, label in (("toy-animals-vehicles", "agent", "tool agent, toy CNN (CIFAR-10 animals / vehicles)"),
                                   ("toy-animals-vehicles", "agentrich", "tool agent with per-class feedback, toy CNN"),
                                   ("toy-localized", "agent", "tool agent, localized toy CNN (donors change 40% of channels)")):
        bfile = latest(f"runs/baselines_{setting}_*.json")
        bl = jl(bfile)["results"]
        agent, tokens = {}, {}
        for f in sorted(glob.glob(f"runs/{prefix}_{setting}_seed*_*/result.json")):
            r = jl(f)
            agent[r["args"]["seed"]] = float(np.mean([r["test"][t] for t in skills]))
            tokens[r["args"]["seed"]] = r["usage"]
        seeds = sorted(s for s in agent if str(s) in bl)
        entry = {"seeds": seeds, "agent": {str(s): agent[s] for s in seeds}, "baselines": {}, "comparisons": {},
                 "base": {str(s): float(np.mean([bl[str(s)]["base"][t] for t in skills])) for s in seeds},
                 "ceiling": {str(s): float(np.mean(list(bl[str(s)]["ceiling"].values()))) for s in seeds},
                 "tokens_per_run": {"prompt": float(np.mean([tokens[s]["prompt"] for s in seeds])),
                                    "completion": float(np.mean([tokens[s]["completion"] for s in seeds]))},
                 "baselines_source": bfile, "description": label}
        for m in ("task_arithmetic", "task_arithmetic_2d", "ties", "dare", "slerp", "scripted_transplant"):
            entry["baselines"][m] = {str(s): float(np.mean([bl[str(s)][m]["test_all"][t] for t in skills])) for s in seeds}
        for m in ("task_arithmetic", "slerp", "ties", "dare"):
            entry["comparisons"][f"agent_minus_{m}"] = paired([entry["agent"][str(s)] for s in seeds],
                                                              [entry["baselines"][m][str(s)] for s in seeds], seeds)
        entry["means"] = {"agent": float(np.mean(list(entry["agent"].values()))), "base": float(np.mean(list(entry["base"].values()))),
                          "ceiling": float(np.mean(list(entry["ceiling"].values()))),
                          **{m: float(np.mean(list(v.values()))) for m, v in entry["baselines"].items()}}
        out[f"{setting}:{prefix}"] = entry
    rf = latest("runs/refine_toy-animals-vehicles_1*.json")
    if rf:
        rr = jl(rf)["results"]
        per = {}
        for s, r in rr.items():
            ag = r.get("agent") or {}
            per[s] = {"base": r["base"], "ceiling": r["ceiling"], "start_best": r["best_start"],
                      "start_test": r["starts"][r["best_start"]]["test_mean"], "scripted_test": r["scripted"]["test_mean"],
                      "agent_test": float(np.mean([ag["test"][t] for t in skills])) if ag.get("test") else None}
        out["refinement"] = {"source": rf, "per_seed": per, "description": "agent / scripted search refining the best tuned TIES or SLERP merge"}
    return out


# ---- LLM and BERT settings (single runs) ------------------------------------------------------------------------------
def llm_and_bert():
    out = {}
    f = latest("runs/agent_slm_*/result.json")
    if f:
        r = jl(f)
        out["smollm2_swedish_retention"] = {
            "source": f, "agent_test_J": r.get("J_test"), "agent_test_terms": r["test"], "usage": r["usage"], "turns": r["turns"],
            "refs": jl(latest("runs/slm_refs_*.json")),
            "baselines": "not completed (background runs were killed for memory); no baseline numbers exist for this setting",
            "note": "J = mean of normalized Swedish gain and GSM8K / MBPP retention; parent 0.593, Swedish donor 0.267 on the test slice"}
    f = latest("runs/bert_baselines_1796664413.json")
    g = latest("runs/agent_bert_cola-rte_*/result.json")
    if f and g:
        bb, ag = jl(f), jl(g)
        out["bert_cola_rte"] = {
            "sources": [f, g], "units": "task metric / the task's own specialist on the same test slice (CoLA 400 ex., RTE 177 ex.)",
            "baselines": {k: {"test": v["test"], "test_mean": v["test_mean"], "config": v["config"], "candidates_tried": v["tried"]}
                          for k, v in bb.items()},
            "agent": {"test": ag["test"], "test_mean": ag["test_mean"], "usage": ag["usage"], "turns": ag["turns"]},
            "not_run": ["dare (background run killed for memory)"], "replication": "single run"}
    f = latest("runs/bert_refs_*.json")
    if f:
        out["bert_four_task_matrix"] = {"source": f, **jl(f)}
    return out


def main():
    mech = {os.path.basename(f)[len("mechanism_"):-5]: jl(f) for f in sorted(glob.glob("runs/mechanism_*.json"))}
    OUT["meta"] = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                   "note": "Generated by scripts/collect_results.py from runs/. Bootstrap: 20,000 resamples of seeds, percentile 95% CI, "
                           "two-sided Wilcoxon signed-rank. No multiple-comparison correction. Model: gpt-6-astra (closed, not deterministic)."}
    OUT["no_tools_independent_init"] = indep_main()
    OUT["no_tools_ablations"] = ablations()
    OUT["no_tools_same_parent"] = seq()
    OUT["same_parent_two_group_baselines_only"] = shared_two_group()
    OUT["mechanism"] = mech
    OUT["tool_agent_toy_cnn"] = toy()
    OUT["tool_agent_llm_and_bert"] = llm_and_bert()
    os.makedirs("results", exist_ok=True)
    json.dump(OUT, open("results/paper_results.json", "w"), indent=1)
    # headline printout
    m = OUT["no_tools_independent_init"]
    print("main (15 seeds): model %.3f  zipit %.3f  rebasin_w %.3f  ceiling %.3f" % (
        m["means"]["model"], m["means"]["zipit"], m["means"]["aligned_average"], m["means"]["ceiling"]))
    for k, v in OUT["no_tools_ablations"].items():
        if "means" in v:
            c = v["comparisons"].get("model_minus_zipit", {})
            print(f"ablation {k:14s} n={len(v['seeds']):2d}  model {v['means']['model']:.3f}  zipit {v['means'].get('zipit', float('nan')):.3f}  "
                  f"ceiling {v['means']['ceiling']:.3f}  diff vs zipit {c.get('mean_diff', float('nan')):+.3f} CI {c.get('ci95')}")
        else:
            print("ablation", k, v)
    print("written results/paper_results.json")


if __name__ == "__main__":
    main()

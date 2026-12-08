# Brief for the paper-writing session

Goal: write a complete, honest, arXiv-ready draft of a paper on the results in this repository. Speed matters
more than polish. Deliver the files listed under "Deliverable" and nothing else outside `paper/`.

## Ground rules (hard)

1. **Every number in the paper comes from `results/paper_results.json`.** Do not use numbers from memory or from
   `docs/candidates.md`. If you need a number that is not in the JSON, do not compute it from raw files and do not
   write it: add a `% TODO(authors): need <number>` comment and tell the authors in your final message. (The
   same-parent two-group baselines, claim C2, are in the JSON under `same_parent_two_group_baselines_only`.)
2. **Never claim more than `results/claims.md` allows.** Respect each claim's status (SUPPORTED / NEUTRAL /
   SUGGESTIVE / UNTESTED / NOT SUPPORTED) and carry its caveats into the text. Section E of that file must appear in
   the limitations.
3. **What the paper claims (use this wording, not stronger).** Title, abstract and introduction must say that the
   model's merged networks beat **our reimplementations** of ZipIt, Git Re-Basin (weight and activation matching) and
   plain averaging, on small one-hidden-layer MLPs. Do not write "beats published methods", "state of the art" or
   "outperforms ZipIt" without that qualifier. Say once, in the main text, that our ZipIt is a one-hidden-layer
   reimplementation and the original may score higher.
4. **Headline results are A1 and A4** (main comparison and the Fashion-MNIST replication). A2, A3 and A5 are
   robustness checks and should be described as such, for example: "the result is unchanged when the class split is
   not disclosed". The same-parent no-tools result and all tool-agent results are secondary and **neutral**; report
   them as such and include D5 ("LLM-agent merging beats tuned coefficient search with tools: not supported") plainly.
5. **Novelty wording:** "to our knowledge, we found no prior work that ..." and nothing stronger. The prior-work
   search was shallow (see `claims.md` E.7). In the limitations, mention the forward-only optimization argument of
   Yao (2026) as a baseline a reader may ask for and that we did not run.
6. **Label every table with n and number format.** The headline A1 numbers are 15 seeds in the raw-float32 prompt
   format; the ablations (A2-A5) are 10 seeds (width 16: 3 seeds) in the clean 3-decimal format; B5's model score
   (0.883) is on the 8 "clean" seeds (exactly 16 + 16 units kept) and therefore differs from A1's 0.892 on all 15
   seeds. State this next to the B5 table so it does not read as an inconsistency. Never pool seeds or formats.
7. **Statistics:** seeds are the unit; intervals are 95% percentile bootstrap over seeds; p-values are two-sided
   Wilcoxon. The JSON contains 37 paired comparisons and there is **no multiple-comparison correction**, including for
   A1's p = 0.003. State this once in the methods and again in the limitations. Report W/T/L exactly as in the JSON,
   including unflattering ones (A3: 6/4 against ZipIt; C1: 5/5 against task arithmetic). With 5 seeds a Wilcoxon test
   cannot go below p = 0.0625; say so where it applies.
8. **Derived values must be marked.** Any number not read directly from the JSON (a difference, a percentage like
   "about 26% of the gap", a count) is written in the LaTeX source followed by `% derived: <how>`.
9. Do not run experiments, call any API, or read `.env`, `api key.txt` or any key file. If something needs a rerun,
   say so in your final message.
10. **Citations:** use `paper/refs.bib` (entries verified against arXiv abstract pages; the entry marked UNVERIFIED
    must be checked). Cite the baselines: ZipIt, Git Re-Basin, task arithmetic, model soups, TIES, DARE, Fisher merging,
    RegMean, evolutionary merging, permutation invariance, the weight-space programming blog, WEBench and Yao (2026).
    Datasets (scikit-learn digits, Fashion-MNIST, CIFAR-10, GLUE, BERT) are not in the .bib: look them up if you can
    and mark each citation `verified` or `% TODO(authors): verify` in a comment. Do not invent references.

## Deliverable

A `paper/` folder containing:
- `main.tex`: plain `article` class, standard packages only (booktabs, graphicx, amsmath, hyperref, and at most natbib
  or cite), so it compiles on Overleaf and arXiv without a custom style.
- `refs.bib`: extend the existing file; keep its verification notes.
- `figures/*.pdf` and `figures/make_figures.py`: figures generated from `results/paper_results.json` only.
- Author block: `% TODO(authors)` placeholders for names, affiliations and arXiv category (suggest cs.LG, with
  cs.AI as cross-list). Do not invent authors.
- Do not assume LaTeX or matplotlib is installed. If you cannot compile, say so in your final message and avoid
  exotic packages. If matplotlib is missing, provide the figure data as `.csv` files and describe the intended plot.

## Suggested structure

1. Abstract: the claim and its scope (tiny MLPs, one closed model, our reimplemented baselines), A1 and A4 numbers,
   neutral results stated.
2. Introduction: weight-space programming (the blog), model merging, the question, contributions.
3. Setting and method: networks, tasks, how weights are given to the model (prompt text is generated by
   `scripts/run_notools.py`; replies are in `results/replies/`), scoring, baselines (explicit that ZipIt and Re-Basin
   are our reimplementations), seeds and statistics.
4. Results: main table (A1); ablations (A2-A5, A7) with the width-16 and width-64 caveats; per-seed figure.
5. What the model does: B1-B5; be clear about what is not explained (B6).
6. Same-parent and tool-using results (C, D): short, neutral framing, include D5.
7. Related work: `claims.md` Section F plus the bib entries.
8. Limitations and threats to validity: `claims.md` Section E in full, plus point 5 above.
9. Reproducibility: what is released (scripts, replies, `results/`) and how to rerun `scripts/collect_results.py`.

## Figures and tables (build from the JSON; if a panel cannot be built from the JSON, stop and ask: do not read `runs/`)

- Table 1: main comparison, 15 seeds, raw format (mean, paired-difference CI vs ZipIt, W/T/L).
- Figure 1: per-seed paired differences, model minus ZipIt, for digits (A1), digits with hidden classes (A3) and
  Fashion-MNIST (A4).
- Table 2: ablations (control, hidden classes, Fashion-MNIST, width 16 with its 3-seed caveat).
- Table 3: mechanism decomposition (block-diagonal reconstructions vs model; 8 clean seeds).
- Table 4: same-parent no-tools results and tool-agent results (neutral), with the two-group same-parent baselines (C2).

## After drafting

Extract every number from the draft and confirm it appears in `results/paper_results.json` or is marked `% derived:`.
List any number you could not match. A second, independent reviewer session should repeat the check and read the draft
against `claims.md`.

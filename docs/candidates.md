# Candidate donor pairs

Collected 2026-11-30 from the Hugging Face model API (base claims from `cardData.base_model` or `base_model:` tags; README prose and config.json mostly not read). Download counts as of that date. Not verified that any donor improves on its parent.

## Chosen: Qwen3-0.6B pair

- Parent: `Qwen/Qwen3-0.6B` (post-trained chat model, 751,632,384 params BF16; its own base is `Qwen/Qwen3-0.6B-Base`)
- Donor A (code): `suayptalha/Qwen3-0.6B-Code-Expert` (SFT on nvidia/OpenCodeReasoning, full weights, Apache-2.0)
- Donor B (math/physics CoT): `reaperdoesntknow/Qwen3-0.6B-Distilled-30B-A3B-Thinking-SFT` (full weights, Apache-2.0)

Structural check (`scripts/verify_donors.py`, run 2026-11-30, headers only): all three share architecture (Qwen3ForCausalLM, 28 layers, hidden 1024, vocab 151,936) and every tensor has the same name, shape and dtype, so they are mergeable. Code-Expert's smaller param count (596,049,920 vs 751,632,384) is only because it does not save `lm_head.weight` (tied to the embedding; gap = 151,936 x 1,024).

Merge caveat: the math donor config sets `tie_word_embeddings: false` and saves its own `lm_head.weight`, which may differ from its `embed_tokens`. The parent and Code-Expert are tied. The harness must decide how to treat `lm_head` (merge it separately, or tie it to the merged embedding). Check whether the math donor's `lm_head` actually differs from its embedding.

## Other candidates

| Base | Pair | Skills | Notes |
|---|---|---|---|
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B-Instruct` + `Qwen/Qwen2.5-Coder-0.5B` | chat, code | Clean and official. Coder was (from memory, unverified) continued-pretrained, so its delta may be large. No verified math partner. |
| SmolLM2-360M | `HuggingFaceTB/SmolLM2-360M-Instruct` + `ShadyAdham0/smol-sft-test` | chat, math | Smallest. Math model weak (self-reported GSM8K 0.20, unverified). |
| Qwen3.5-0.8B-Base | `Qwen/Qwen3.5-0.8B` + `DJLougen/Qwen3.5-0.8B-Math-Tutor` (+ `philipjohnbasile/Wisp-2-0.8B`) | chat, math, code | Multimodal, ~1.75 GB each. Partners verified by tags only. |
| SmolLM2-135M | `SmolLM2-135M-Instruct` + `knight7561/SmolLM2_python_coder` | chat, code | Tiny. Code model unlicensed. |

Side option: `JonathanColetti/Qwen3.5-0.8B-Astra-WeightEdit`, a WSP edit of Qwen3.5-0.8B with a tiny delta (child of the instruct model, not a sibling).

Avoid: `reaperdoesntknow/Symbiotic-Beta` (declares a 0.5B base but its safetensors total ~3.6B params).

## To verify before use

1. Architecture/shape match with the parent (`python scripts/verify_donors.py`).
2. Each donor beats the parent on its own skill, using log-likelihood evals on a small dev set. If a donor does not, there is nothing to merge.
3. Licenses (all Apache-2.0 per metadata, re-check cards).

## First donor eval (2026-11-30, dev split, n=40 per task, log-likelihood)

| model | gsm8k NLL (lower better) | mbpp NLL | arc_easy acc |
|---|---|---|---|
| parent Qwen3-0.6B | 1.258 | 1.255 | 0.525 |
| Code-Expert | 1.085 | 1.126 | 0.525 |
| Thinking-SFT (math) | 1.117 | 1.217 | 0.425 |

Both donors beat the parent on their own skill by NLL. Caveats:
- The skills are not cleanly separated by this metric: Code-Expert has lower NLL on gsm8k (1.085) than the math donor (1.117). Both donors may just fit raw-text prompting better than the chat-tuned parent.
- n=40 is small. The math donor's arc_easy drop (0.525 to 0.425) is 4 items, within noise.
- NLL on reference solutions is a proxy. Need a skill-specific metric (e.g. final-answer accuracy on a subset) and larger n before treating this as complementary donors.
- Cost: about 40-70 s per 40-item eval on CPU, so n=200 is about 5 min per eval.

## Validation settings (multiple examples)

The method is validated across several named settings (`src/wma/settings.py`), not one pair. List them with `python scripts/eval_donors.py --list`.

| Setting | Parent | Donors | Role |
|---|---|---|---|
| `qwen3-code-thinking` | Qwen3-0.6B | Code-Expert, Distilled-30B-A3B-Thinking-SFT (math) | overlapping skills; first eval run (in progress) |
| `qwen3-code-math` | Qwen3-0.6B | Code-Expert, Math-Expert (same author and SFT recipe) | overlapping skills, cleaner siblings |
| `smollm2-code-math-sv` | SmolLM2-360M-Instruct | SmolLCoder-360M-Instruct (code), lewtun/SmolLM2-360M-OpenMathReasoning (math), jekunz/...-fineweb-swedish (language CPT) | disjoint skills: a language donor next to code and math |

Structural check (headers only, 2026-12-01): all three settings share architecture, tensor names and shapes with their parent. Only dtypes differ (F16/F32 donors vs a BF16 parent), which the store converts to float32.

Language task: `fineweb2_swe` scores NLL on held-out text from the FineWeb-2 `swe_Latn` test split (confirmed to exist, as do dan/nob/isl). Each document is cut into a 120-character prompt and a 600-character continuation. The Swedish donor's README says "work in progress, about 15% of Swedish FineWeb-2 seen, no evals reported", so treat it as unproven. 360M-parameter models are weak at math, so the SmolLM2 setting skips GSM8K generation accuracy and scores math by NLL only.

Why several settings: an agent that only beats baselines on one hand-picked pair proves little. Overlapping skills (math and code are both quantitative) and disjoint skills (language) stress different failure modes, such as interference between donors.

## Eval results, n=200 dev items (2026-12-01/02)

NLL gain over parent (positive = better; * = donor's own skill). Qwen3-0.6B parent, both runs share parent and code donor.

| setting | donor | gsm8k | mbpp | arc_easy acc |
|---|---|---|---|---|
| (parent) | | | | 0.490 |
| both | code | 0.176 | 0.130* | 0.550 |
| qwen3-code-thinking | math (thinking-SFT) | 0.148* | 0.031 | 0.535 |
| qwen3-code-math | math (Math-Expert) | 0.126* | 0.071 | 0.530 |

Few-shot GSM8K generation accuracy (n=48, SE about 7 points), qwen3-code-thinking only: parent 0.396, code 0.312, thinking-SFT 0.375.

Reading: the code skill separates cleanly (MBPP gain is much larger for the code donor). The math skill does not: the code donor gains more on GSM8K NLL than either math donor, and the thinking-SFT donor shows no accuracy gain over the parent. Most of the GSM8K NLL gain looks like a generic raw-prompt-format effect. ARC-Easy differences are within noise at n=200. Math/code on post-trained Qwen3 is therefore a weak test of complementary skills; the SmolLM2 setting (disjoint language skill) and a toy classifier setting are the cleaner tests.

## Toy setting: CIFAR-10 CNN (2026-12-02)

`src/wma/toy.py`, `scripts/build_toy.py`. A 115k-parameter CNN (GroupNorm, no buffers) is trained on all 10 classes with 1000 images per class as the parent. Two donors are fine-tuned from it on the full data for one class group each (animals: 6 classes; vehicles: 4 classes). `ToyWorkspace` reuses the LLM harness (store, merge tensors, budget, log, Kernel) with accuracy scoring and `L{i}` / `L{i}.ch{c}` ablation. Dev/test are disjoint seeded slices of the CIFAR test set. Build takes about 8 minutes per seed on this laptop while another job runs.

Seed 0, dev accuracy (10-way logits; dogcat restricts to cat/dog):

| model | animals | vehicles | dogcat |
|---|---|---|---|
| parent | 0.656 | 0.805 | 0.712 |
| animals donor | 0.736 | 0.020 | 0.750 |
| vehicles donor | 0.026 | 0.882 | 0.723 |
| task arithmetic s=0.5 | 0.675 | 0.818 | 0.742 |
| task arithmetic s=0.7 | 0.683 | 0.810 | 0.752 |
| TIES density 0.2 | 0.626 | 0.803 | 0.712 |

Reading: separation is clean (each donor gains about 8 points on its group), but forgetting of the other group is extreme (about 2%, because the donor never predicts the other group's labels). Naive merges keep both skills but recover only a small part of the donor gains (about +2 and +1 points against +8), so there is headroom for a smarter merge. One seed only; the plan is several seeds.

## Toy baselines, 5 seeds, budget 48 forward passes (2026-12-02)

`scripts/run_baselines_toy.py`; held-out test accuracy, mean over seeds 0-4. Search objective is mean dev accuracy on the animals and vehicles tasks (two passes per candidate). Gap closed = (method - base) / (ceiling - base) on mean skill accuracy, where the ceiling lets each donor answer only its own group (a single merged model may not reach it).

| method | animals | vehicles | dogcat | mean skill | sd over seeds | gap closed |
|---|---|---|---|---|---|---|
| base | 0.661 | 0.785 | 0.755 | 0.723 | 0.005 | 0 |
| task arithmetic (shared scale) | 0.693 | 0.798 | 0.778 | 0.746 | 0.004 | 0.27 |
| SLERP | 0.678 | 0.810 | 0.772 | 0.744 | 0.003 | 0.25 |
| task arithmetic (per-donor scales) | 0.689 | 0.798 | 0.773 | 0.743 | 0.004 | 0.24 |
| DARE + task arithmetic | 0.681 | 0.795 | 0.771 | 0.738 | 0.004 | 0.18 |
| TIES | 0.665 | 0.804 | 0.766 | 0.734 | 0.007 | 0.14 |
| scripted transplant (no LLM, first version) | 0.679 | 0.783 | 0.768 | 0.731 | 0.005 | 0.10 |
| ceiling | | | | 0.807 | | 1 |

Reading: tuned standard merges close about a quarter of the gap; differences among the top three are within seed noise. The scripted ablation-guided control is weaker than task arithmetic in this first version (keep top half of channel groups per layer; may be too crude). Headroom is about 6 points of accuracy.

## First agent runs, toy setting (2026-12-02)

`scripts/run_agent_toy.py`, model `gpt-6-astra`, prompt adapted from the blog's Experiment 8 (`src/wma/agent_prompt.py`), budget 48 passes, one run per seed (seed 0 was a 3-turn smoke run that completed its plan). Held-out test accuracy, mean of animals and vehicles:

| seed | base | task arithmetic | SLERP | agent | ceiling |
|---|---|---|---|---|---|
| 0 | 0.716 | 0.742 | 0.742 | 0.739 | 0.806 |
| 1 | 0.719 | 0.741 | 0.739 | 0.744 | 0.803 |
| 2 | 0.731 | 0.747 | 0.747 | 0.746 | 0.809 |
| 3 | 0.723 | 0.750 | 0.744 | 0.744 | 0.811 |
| 4 | 0.724 | 0.748 | 0.749 | 0.749 | 0.808 |
| mean | 0.723 | 0.746 | 0.744 | 0.744 | 0.807 |

Gap closed: agent 0.26, task arithmetic 0.27, SLERP 0.25. Agent minus task arithmetic per seed: -0.003, +0.003, -0.001, -0.006, +0.001. Cost about 35-50k tokens per run, 7-9 turns, all 48 passes used.

Reading: the agent matches tuned task arithmetic and does not beat it. Its transcripts show sensible behaviour (compare deltas, ablate channel groups, conclude skills are distributed, test classifier-row variants, adopt a candidate only for a gain of at least one point, usually submit the plain average). No evidence yet that agentic merging beats coefficient search on this toy; the toy's skills are not localized, which is the case where per-component decisions have least to offer.

## Localized toy (`toy-localized`), baselines vs agent, 5 seeds (2026-12-02)

Donors may change only a random 40% of the channels of blocks 1 and 2 (block 0 frozen, classifier trainable), so each donor's change is exactly sparse; donor quality matches the original toy (about +7-8 points on own group). Budget 48, held-out test, mean skill accuracy:

| method | mean | sd | gap closed |
|---|---|---|---|
| base | 0.723 | | 0 |
| task arithmetic | 0.745 | 0.003 | 0.28 |
| SLERP | 0.744 | 0.003 | 0.26 |
| task arithmetic (per-donor) | 0.743 | 0.003 | 0.25 |
| TIES | 0.741 | 0.003 | 0.23 |
| scripted transplant | 0.739 | 0.002 | 0.20 |
| DARE | 0.737 | 0.003 | 0.18 |
| **agent (gpt-6-astra, from scratch)** | **0.747** | 0.004 | **0.31** |
| oracle ceiling | 0.803 | | 1 |

Agent minus task arithmetic per seed: -0.002, +0.002, +0.009, +0.002, 0.000 (mean +0.002, not significant). Agent beats every other baseline on 4-5 of 5 seeds by 0.3-1.4 points. Cost 54-84k tokens, 9-11 turns per run.

The agent noticed the localization in all 5 seeds (block 0 unchanged, sparse, nearly disjoint channel updates, low sign-conflict) and used it, yet gained almost nothing over a tuned task arithmetic. Interpretation: sparse disjoint deltas already sum well, so localization is not the bottleneck; the remaining loss looks like classifier calibration between the two groups. A single joint-trained model (seed 0, all classes, full data) reaches animals 0.720 / vehicles 0.832 (mean 0.776), so true headroom for a merge is about 3 points, not the 6 implied by the oracle ceiling.

Refinement from TIES/SLERP starts (original toy, 5 seeds): agent +0.000 over start, scripted local search +0.001.

## Richer feedback (agent, `--rich`), toy-animals-vehicles, budget 48, 5 seeds
`forward`/`ablate` also return per-class accuracy, confusion matrix and mean logit per class. Test mean skill accuracy: agent 0.744, 0.746, 0.746, 0.744, 0.749 (mean 0.746); task arithmetic 0.742, 0.741, 0.747, 0.750, 0.748 (mean 0.746); SLERP mean 0.744. Agent minus task arithmetic per seed: +0.002, +0.005, -0.001, -0.006, +0.001. Tie. Richer feedback did not move the agent off the baseline (previous agent mean 0.744). Cost 45k-64k tokens per run.

## No-tools merging, tiny MLPs on digits (`scripts/run_notools.py`, `src/wma/tiny.py`)
Two 64-32-10 MLPs (2,410 numbers each) sent as text, one API call, no tools; the model returns one weight set as JSON. Groups: digits 0-4 and 5-9, score = mean group test accuracy.
`indep` variant (donors from independent inits), 15 seeds, gpt-6-astra: model 0.891 (parsed 15/15); aligned average 0.731; plain average 0.633; stack-16-units-each by norm 0.753; ceiling 0.985. Model beat the best of these baselines on every seed. Seeds 0-4 only: TIES 0.602, DARE 0.347 (zero base), stack-by-ablation 0.543. Tokens about 43k prompt + 14k completion per trial.
Seeds 0-4: in 2 seeds the model kept exactly 16 hidden units from each donor and stacked them; in the other 3, 7-9 exact units from each and 17 modified ones. `shared` variant (same parent) baselines: average 0.934, TA 0.932, TIES 0.925, DARE 0.922, parent 0.914, ceiling 0.983; model not run there. No tuned stacking baseline (dev-driven unit selection of the combined network) yet.

### No-tools, same parent (`seq` variant): base trained on digits 1-3, donor A fine-tuned on 4-6, donor B on 7-9
Score = mean accuracy over the three digit groups (10-way argmax), 10 seeds, test split. Model gets all three weight sets as text, one call, no tools, no data. Baselines tune on the dev split.
Mean: ceiling 0.973; MODEL 0.497 (parsed 10/10); task arithmetic 0.474; TIES 0.440; DARE 0.398; average of three 0.327; base 0.328. Model minus TA per seed: -0.116, -0.077, +0.082, +0.106, -0.005, 0.000, -0.043, +0.247, -0.010, +0.038 (4 wins, 5 losses, 1 tie; mean +0.022, not significant). Model beats TIES (+0.056) on 7 of 10 seeds and DARE (+0.099) on 9 of 10. The model closes about 26% of the gap from base to ceiling. About 65k prompt + 16k completion tokens per trial.

### No-tools, independent init, vs published methods only (`scripts/compare_notools.py`), 15 seeds
Mean test accuracy: MODEL 0.892; ZipIt 0.844; Git Re-Basin weight matching 0.731; Re-Basin activation matching 0.652; plain average 0.632; ceiling 0.985. Model above the best published method on 12 of 15 seeds (losses on seeds 0, 2, 10); vs ZipIt mean +0.048. ZipIt here is my own one-hidden-layer reimplementation (greedy correlation pairing over the 64 pooled units, within-model pairs allowed, output heads combined as the mean of the two donors' logits); the paper's version may differ. Stack-by-norm / stack-by-ablation (0.753 / 0.549) are my own diagnostics, not published methods, and are excluded from this comparison.

## BERT GLUE donors (same-parent, matches TIES/DARE benchmarks): JeremiahZ/bert-base-uncased-{cola,sst2,mrpc,stsb,qqp,mnli,qnli,rte}
All eight share google-bert/bert-base-uncased (199 encoder tensors match, 0 unmatched once the legacy LayerNorm gamma/beta names are mapped). Encoder delta size: 10th/90th percentile of the weight change about +-0.0004 (CoLA, STS-B, RTE) to +-0.0026 (QQP, MNLI); relative norm 0.008-0.049. Heads differ in shape (STS-B 1 output, MNLI 3, rest 2), so only the encoder is merged and each task keeps its own fine-tuned head.
Own-task validation re-evaluated here (up to 500 examples, MCC for CoLA, Spearman for STS-B, accuracy otherwise): CoLA 0.613, SST-2 0.924, MRPC 0.858, STS-B 0.880, QQP 0.916, MNLI 0.842, QNLI 0.912, RTE 0.690. These match the model cards (0.588, 0.932, 0.858, 0.884, 0.910, 0.850, 0.913, 0.690). CPU eval cost: 30-170 ms per example (about 15-75 s for 500 examples).

## BERT GLUE, two-task merge CoLA + RTE (`scripts/run_bert.py`, `src/wma/bert_ws.py`), budget 40 passes, one run
Chosen by a pilot (naive average of each donor pair on dev: CoLA+RTE 0.520 was the clearest conflict, CoLA+SST-2 0.687). Score = task metric / own specialist's metric on the same test slice (CoLA 400 ex., RTE 177 ex.).
Test, CoLA / RTE / mean: naive average 0.413 / 0.927 / 0.670; task arithmetic (20 scales, best 0.93) 0.961 / 0.902 / 0.932; TIES (density 0.4, lambda 1.2) 0.938 / 0.911 / 0.924; DARE not run (memory kills); agent (gpt-6-astra) 0.953 / 0.902 / 0.928. Agent final merge: full task arithmetic with CoLA's lower-layer attention updates halved and the pooler averaged; its dev mean was 1.001 vs 0.941 for plain full task arithmetic, but the test mean was 0.928, i.e. the dev gain did not transfer (RTE dev has only 100 examples). 9 turns, 54k prompt + 3k completion tokens. Tie with the best baseline.

## What the no-tools model does on independent-init networks (15 replies; scripts/analyze_notools.py, explain_*.py)
Structure of its replies: it keeps about half of each donor's hidden units with their incoming weights and biases copied exactly (16+16 units in 8 of 15 seeds; 6-11 per donor plus 12-17 modified, near-copies with cosine about 0.9 to a donor unit, in the other 7). It rewrites the output layer so every kept unit writes only to its own donor's classes (the other group's rows are exactly 0.00) and sets the output bias near zero (donors' biases of about -0.1 on the other group's classes are removed). Own-class output weights are not copies: their norm is 1.2-1.6x the donor's, non-uniformly.
Selection of kept units overlaps the top-16 by ||w1|| x ||w2 own rows|| at 0.79 (||w1|| alone 0.78, random 0.48), i.e. high-weight-norm units, on the 8 clean seeds.
Scripted reconstructions (test accuracy, same 15 seeds unless noted): block heads with norm-based unit pick 0.789 (vs the model 0.892, ZipIt 0.844); with the model's own kept units (8 seeds): output weights unchanged 0.857, uniformly rescaled 0.852, dropped units' output weights transferred to their most similar kept unit 0.880, model 0.883. A 64-wide block network (all units of both donors, not a valid 32-wide model) 0.892. So the model's choice of which units to keep matters (+0.07 over the norm rule) and reallocating the dropped units' output weights adds about +0.02-0.03; the remainder is not explained.
Important disclosure for any claim: the prompt tells the model which digit group each donor handles, which makes the block structure possible; the baselines do not use that information. An ablation without the class description is needed.

## Paired bootstrap statistics (scripts/bootstrap_stats.py; output in runs/bootstrap_stats.txt)
95% percentile bootstrap CIs over seeds (20,000 resamples), mean paired differences. No-tools independent init (15 seeds, float32-artifact prompt format): model minus ZipIt +0.047 [+0.025, +0.071], 12/0/3 wins/ties/losses, Wilcoxon p 0.0034; minus Re-Basin weight matching +0.160 [+0.141, +0.181]; minus Re-Basin activation +0.240; minus plain average +0.260 (all 15/0/0). No-tools same parent (10 seeds): minus task arithmetic +0.022 [-0.035, +0.088] 5/0/5 p 0.85; minus TIES +0.056 [+0.011, +0.106] p 0.065; minus DARE +0.099 [+0.056, +0.143] p 0.004. Tool agent on toy CNN (5 seeds): vs task arithmetic -0.001 [-0.004, +0.001], vs SLERP +0.000, vs TIES +0.010 [+0.007, +0.015] (n=5 cannot give Wilcoxon p below 0.0625); rich feedback and localized variants similar. No multiple-comparison correction.

## No-tools ablations, independent init (clean number format, 10 seeds unless noted; results/paper_results.json)
Control (classes disclosed): model 0.896, ZipIt 0.847, ceiling 0.986; model minus ZipIt +0.049 [+0.021, +0.077], 8 wins 2 losses. Classes hidden: model 0.890; minus ZipIt +0.042 [+0.014, +0.073] (6/4); hidden minus disclosed on the same seeds -0.006 [-0.025, +0.009] (no measurable effect). Structure persists without class information: 80% of copied units still write only to one donor's output rows (vs 100% when disclosed); fewer exact copies (16.8 of 32 vs 25.0) and more modified units (15.2 vs 7.0). Fashion-MNIST 8x8 (categories 0-4 / 5-9): model 0.543, ZipIt 0.446, ceiling 0.850; +0.098 [+0.034, +0.171], 8/2. Width 16, only 3 seeds (OpenAI credits ran out; results recovered from the saved replies by scripts/recover_ablation.py): model 0.879, ZipIt 0.765. Width 64: not run (credits). Clean number format costs about 20k prompt + 15k completion tokens per trial vs about 44k + 15k for the raw format; the two formats give 0.896 vs 0.898 on seeds 0-9.

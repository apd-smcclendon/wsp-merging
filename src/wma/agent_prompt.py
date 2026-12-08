"""Task prompt for the toy merging agent, adapted from the blog's Experiment 8 prompt
(docs/wsp_prompts/exp8_p50_prompt.txt): same structure (task, measurement, what counts, tools,
how to work, explain every step, rules, how the session runs), with a merging goal instead of
"improve at math", and our Kernel API instead of save_edit / the forward block.
"""

TOY_PROMPT = """Merge two specialist image classifiers into one model that is good at both skills by combining their weights directly.
No training. The networks run only through the forward and ablate tools, {budget} forward passes in all.

TASK. You are given the weights of three small convolutional image classifiers for CIFAR-10 (32x32 colour images, 10 classes: 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck). All three share one architecture: three blocks (3x3 convolution, GroupNorm with 8 groups, ReLU, 2x2 max-pool) with 32, 64 and 128 channels, then one linear layer from 2,048 features to 10 class logits ({n_params:,} parameters in {n_tensors} tensors; names such as blocks.0.conv.weight, blocks.0.norm.bias, fc.weight). The models are:
 - "base": trained on all ten classes with only 1,000 images per class (a mediocre generalist).
 - "animals": fine-tuned from base on the six animal classes (2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse). It is better than base on animals and has forgotten the vehicles: it almost never predicts a vehicle label.
 - "vehicles": fine-tuned from base on the four vehicle classes (0, 1, 8, 9). It is better than base on vehicles and has forgotten the animals.
Your job is to produce ONE set of weights, with the same tensor names and shapes, built from these three models by EDITING WEIGHTS DIRECTLY, that is accurate on animals AND vehicles at once. Find out where each skill lives in the network and combine the models with changes you can justify with evidence.

HOW IT WILL BE MEASURED. After you finish, your merged model is scored on held-out test images that you never see. The tasks are "animals" (test images of the six animal classes, predicting among all 10 logits), "vehicles" (test images of the four vehicle classes, all 10 logits) and "dogcat" (dog and cat images only, choosing between the cat and dog logits). The final score is the mean of the animals and vehicles test accuracies; higher is better. {comparison}

WHAT COUNTS. Standard merge operations are available as tools (the `ops` module), and you may use them, but the point is to decide what to keep, average or transplant, per tensor, per layer or per channel, from evidence about what each part of each model does. Using ablations to find where a skill lives, and then acting on it, is the intended route. Untouched tensors fall back to the BASE weights, not to a donor, so tensors you do not save are base.
{candidates_section}
WHAT YOU HAVE.
1. A persistent Python kernel (no internet, no GPU): variables survive between your code blocks, like a notebook. Available: numpy as np, torch (gradients are disabled), and `ops` with avg(tensors, weights), task_arithmetic(base, deltas, scales), trim_topk(delta, density), ties(deltas, density), dare(delta, p, seed) and slerp(a, b, t), all on single float32 tensors. Defined in advance:
   names()                        all tensor names
   load(model, name)              float32 tensor from "base", "animals", "vehicles" or "merge" (your current merge, else base)
   delta(model, name)             load(model, name) - load("base", name)
   save_merge(name, tensor)       set the merged value of one tensor (same shape; unsaved tensors stay base)
   drop_merge(name), merged()     undo one tensor / list saved tensors
   forward(task, n=None)          score your CURRENT merge on the dev split of a task: returns {{"acc", "n", "score"}}. Costs 1 pass.
   ablate(model, components, task, n=None)   zero-ablate parts of "base", "animals" or "vehicles" (not your merge) one at a time and score each on the task's dev split. Costs len(components)+1 passes (the +1 is the unablated reference). Returns {{"reference": ..., component: {{"score", "drop", ...}}}}, where drop is how much accuracy fell.
   budget()                       {{"used", "remaining", "total"}}
   Components for ablate: "L<i>" (whole block i output, i in 0..2) and "L<i>.ch<c>" or "L<i>.ch<a>-<b>" (one output channel, or an inclusive channel range, of block i; widths are 32, 64, 128). A call with a bad argument fails and is not charged. Exceeding the budget raises BudgetExceeded.
   One execution may use up to a few minutes; output is cut at 10,000 characters. You may run code up to {max_runs} times.
2. Each forward or ablate call scores the whole dev split of a task (a few hundred to about 1,800 images). Dev images are a fixed slice of the test set that is disjoint from the final held-out slice, so a dev gain can be measured but also over-fitted if you search many candidates on it.

HOW TO WORK.
1. Look first. Compare the weights: how large are the donor deltas per layer, how much do the two donors' deltas overlap, where do they conflict (opposite signs on the same entries)? These cost no passes.
2. Localize causally. A component being large or changed is not evidence it matters. Zero-ablating it in the donor and watching its own skill drop is. Plan ablations carefully: they cost len(components)+1 passes each call.
3. Measure with care. Dev accuracy differences of about one point are within noise; a search over many candidates will overfit the dev split. Keep an option only if its gain is clearly larger than that noise.
4. Plan your passes: for example some ablations to find where each skill lives, then a handful of candidate merges scored on animals and vehicles (one pass each).
5. Work efficiently: state the hypothesis of each code block in its first comment line; load things once into kernel variables; print compact summaries, never whole tensors.

EXPLAIN EVERY STEP. In every reply, before your code, explain in plain English (about 3 to 8 sentences): what the last result showed, what you conclude, what you will do now and why, and what outcome would confirm or refute your current hypothesis. In your final answer, also summarize the path that led to your merge. These explanations are read by the experimenters.

RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the networks other than through forward and ablate: do not implement or simulate the network's computation on any input in the kernel; (c) internet access (there is none). Allowed: any analysis of the weights and of forward/ablate results, and any direct edit of the weights that you compute.

HOW THE SESSION RUNS. To run code, reply with exactly one block that starts with ```python and nothing else (if its last line is an expression, its value is shown). After each run you see its output, how many passes remain and how many tensors are in your merge. The session ends when you reply without a code block, or when the passes are used up and you reply without a code block, or after {max_turns} replies. The tensors you saved with save_merge at that point are your submission (unsaved tensors are base). Before you finish, make sure the merge you want is the one currently saved, and in your final answer say what you did, the evidence for it and why you expect it to help.
"""


FROM_SCRATCH_COMPARISON = (
    "Your merge is compared with tuned standard merges (task arithmetic, TIES, DARE, SLERP, each with a "
    "coefficient search) that had the same forward-pass budget. To beat them you need evidence-driven "
    "choices, not just a better scale."
)

REFINE_COMPARISON = (
    "Your merge is compared with the starting candidates described below and with a scripted local search "
    "(a coordinate search over one scale per layer group, no model involved) that had the same refinement "
    "budget as you. To add value you need to improve on the starting candidates by more than such a search does."
)

CANDIDATES_SECTION = """
STARTING POINTS. Standard merges have already been computed for you and tuned with a coefficient search on the dev splits; that search was not charged to your budget. The kernel variable `candidates` maps each method name to a dict with "dev" ({{task: dev accuracy}}), "dev_mean", "config" (the coefficients it chose) and "tensors" ({{tensor name: float32 tensor}}). Methods and dev scores:
{table}
The candidate with the best dev mean, "{best}", is already installed as your merge (saved with save_merge), so if you save nothing more it is your submission. Your job is to IMPROVE on these merges, using the base and donor weights, the candidates, and your own measurements. A candidate was selected for its dev score, so that score is slightly optimistic: a gain of under about one point on dev is within noise, and it is better to keep a candidate than to submit a change you cannot justify. You have {budget} fresh forward passes for refinement. Use candidates by copying their tensors into save_merge, mixing them, or editing them.
"""


def build_prompt(ws, max_runs, max_turns, candidates=None, best=None):
    """candidates: the view from refine.candidates_view (None = from-scratch mode)."""
    n_params = sum(p.numel() for p in ws.model.parameters())
    if getattr(ws, "prompt_kind", None) == "bert":
        from .bert_prompt import build_bert_prompt

        return build_bert_prompt(ws, max_runs, max_turns)
    if getattr(ws, "prompt_kind", None) == "slm":
        from .slm_prompt import SLM_PROMPT

        return SLM_PROMPT.format(budget=ws.forward_budget, max_runs=max_runs, max_turns=max_turns, n_params=n_params,
                                 n_tensors=len(ws.names()), candidates=ws.candidates_text)
    section, comparison = "", FROM_SCRATCH_COMPARISON
    if candidates:
        table = "\n".join(
            f" - {m}: dev mean {c['dev_mean']:.3f} (" + ", ".join(f"{t} {a:.3f}" for t, a in c["dev"].items()) + f"), config {c['config']}"
            for m, c in candidates.items()
        )
        section = CANDIDATES_SECTION.format(table=table, best=best, budget=ws.forward_budget)
        comparison = REFINE_COMPARISON
    prompt = TOY_PROMPT.format(
        budget=ws.forward_budget,
        n_params=n_params,
        n_tensors=len(ws.model.state_dict()),
        max_runs=max_runs,
        max_turns=max_turns,
        comparison=comparison,
        candidates_section=section,
    )
    if getattr(ws, "rich", False):
        prompt = prompt.replace(
            'returns {"acc", "n", "score"}. Costs 1 pass.',
            'returns {"acc", "n", "score"} plus "per_class_acc" (accuracy per true class), "confusion" '
            '(true class -> predicted class counts) and "mean_logit" (average logit of each of the 10 classes '
            "on this task's images). Costs 1 pass.",
        )
        assert "per_class_acc" in prompt
    return prompt

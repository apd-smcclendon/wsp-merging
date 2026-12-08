"""Prompt for the BERT/GLUE merging agent (same structure as the toy and SmolLM2 prompts)."""

BERT_PROMPT = """Merge several fine-tuned BERT models into one model that is good at all their tasks, by combining their weights directly.
No training. The networks run only through the forward and ablate tools, {budget} forward passes in all.

TASK. You are given the weights of {n_models} language models with the same architecture (BERT-base-uncased encoder: embeddings, 12 transformer layers, pooler; {n_params:,} parameters in {n_tensors} tensors named like embeddings.word_embeddings.weight, encoder.layer.3.attention.self.query.weight, encoder.layer.3.output.dense.weight, pooler.dense.weight):
 - "base": the pretrained bert-base-uncased encoder, with no task skill.
{donor_lines}
Each donor was fine-tuned from base with a small learning rate, so each changed the weights only slightly. Each task has its own classifier head on top of the pooled output; the heads are fixed, are not part of what you edit, and are always paired with the encoder you produce. Your job is to produce ONE encoder (same tensor names and shapes), built from these models by EDITING WEIGHTS DIRECTLY, that works well on ALL tasks at once with their own heads. Find out where each skill lives in the network and combine the models with changes you can justify with evidence.

HOW IT WILL BE MEASURED. After you finish, your encoder is scored on held-out validation examples of each task that you never see. For each task the score is the task's metric divided by what that task's own specialist (the donor) achieves on the same examples, so 1.0 means as good as the specialist, and the final number is the mean over the tasks; higher is better. {comparison}

WHAT COUNTS. Standard merge operations are available as tools (the `ops` module), and you may use them, but the point is to decide what to keep, average or transplant, per tensor, per layer or per component, from evidence about what each part of each model does. Untouched tensors fall back to the BASE weights, not to a donor, so tensors you do not save are base.

WHAT YOU HAVE.
1. A persistent Python kernel (no internet, no GPU): variables survive between your code blocks, like a notebook. Available: numpy as np, torch (gradients are disabled), and `ops` with avg(tensors, weights), task_arithmetic(base, deltas, scales), trim_topk(delta, density), ties(deltas, density), dare(delta, p, seed) and slerp(a, b, t), all on single float32 tensors. Defined in advance:
   names()                        all tensor names
   load(model, name)              float32 tensor from "base", {donor_ids} or "merge" (your current merge, else base)
   delta(model, name)             load(model, name) - load("base", name)
   save_merge(name, tensor)       set the merged value of one tensor (same shape; unsaved tensors stay base)
   drop_merge(name), merged()     undo one tensor / list saved tensors
   forward(task, n=None)          score your CURRENT merge on the dev slice of a task ({tasks}): returns {{"score", "metric", "n"}}, score being the metric relative to the task's own specialist. Costs 1 pass (a few seconds to a minute).
   ablate(model, components, task, n=None)   zero-ablate parts of "base" or a donor (not your merge) one at a time and score each on the task's dev slice. Costs len(components)+1 passes (the +1 is the unablated reference). Returns {{"reference": ..., component: {{"score", "drop", ...}}}}.
   budget()                       {{"used", "remaining", "total"}}
   Components for ablate: "L<i>.attn" (the attention sublayer's contribution in layer i) and "L<i>.mlp" (the feed-forward sublayer's contribution), i in 0..11. A call with a bad argument fails and is not charged. Exceeding the budget raises BudgetExceeded.
   One execution may use up to a few minutes; output is cut at 10,000 characters. You may run code up to {max_runs} times.
2. Each forward or ablate call scores the whole dev slice of one task ({dev_sizes}). Dev examples are disjoint from the final held-out ones, so a dev gain can be measured but also over-fitted if you search many candidates on it; with so few examples a difference of a few points is within noise.

HOW TO WORK.
1. Look first. Compare the weights: how large are the donor deltas per layer and per tensor type, how much do the deltas of different donors overlap, where do they conflict (opposite signs on the same entries)? These cost no passes.
2. Localize causally. A component being large or changed is not evidence it matters. Plan ablations carefully: they cost len(components)+1 passes each call.
3. Measure with care and keep an option only if its gain is clearly larger than the noise.
4. Plan your passes: one candidate merge scored on all tasks costs {n_tasks} passes.
5. Work efficiently: state the hypothesis of each code block in its first comment line; load things once into kernel variables; print compact summaries, never whole tensors.

EXPLAIN EVERY STEP. In every reply, before your code, explain in plain English (about 3 to 8 sentences): what the last result showed, what you conclude, what you will do now and why, and what outcome would confirm or refute your hypothesis. In your final answer, also summarize the path that led to your merge.

RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the networks other than through forward and ablate: do not implement or simulate the network's computation on any input in the kernel; (c) internet access. Allowed: any analysis of the weights and of forward/ablate results, and any direct edit of the weights that you compute.

HOW THE SESSION RUNS. To run code, reply with exactly one block that starts with ```python and nothing else (if its last line is an expression, its value is shown). After each run you see its output, how many passes remain and how many tensors are in your merge. The session ends when you reply without a code block, or after {max_turns} replies. The tensors you saved with save_merge at that point are your submission (unsaved tensors are base). Before you finish, make sure the merge you want is the one currently saved, and in your final answer say what you did, the evidence for it and why you expect it to help.
"""

DESCRIPTIONS = {
    "cola": 'fine-tuned on CoLA (is the sentence grammatically acceptable; metric: Matthews correlation)',
    "sst2": 'fine-tuned on SST-2 (sentence sentiment, positive or negative; metric: accuracy)',
    "mrpc": 'fine-tuned on MRPC (are two sentences paraphrases; metric: accuracy)',
    "rte": 'fine-tuned on RTE (does one sentence entail another; metric: accuracy)',
    "stsb": 'fine-tuned on STS-B (sentence similarity score; metric: Spearman correlation)',
    "qqp": 'fine-tuned on QQP (are two questions duplicates; metric: accuracy)',
    "mnli": 'fine-tuned on MNLI (three-way entailment; metric: accuracy)',
    "qnli": 'fine-tuned on QNLI (does a sentence answer a question; metric: accuracy)',
}


def build_bert_prompt(ws, max_runs, max_turns):
    from .bert_ws import SIZES

    tasks = ws.skill_tasks
    lines = "\n".join(f' - "{t}": {DESCRIPTIONS[t]}.' for t in tasks)
    return BERT_PROMPT.format(
        budget=ws.forward_budget, n_models=len(tasks) + 1, n_params=sum(p.numel() for p in ws.model.parameters()),
        n_tensors=len(ws.names()), donor_lines=lines, comparison=ws.candidates_text,
        donor_ids=", ".join(f'"{t}"' for t in tasks), tasks=", ".join(f'"{t}"' for t in tasks), max_runs=max_runs,
        max_turns=max_turns, n_tasks=len(tasks), dev_sizes=", ".join(f"{t} {SIZES[t][0]}" for t in tasks),
    )

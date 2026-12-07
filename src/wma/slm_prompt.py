"""Prompt for the SmolLM2 'adapt to Swedish without forgetting' agent (same structure as the toy prompt)."""

SLM_PROMPT = """Adapt a language model to Swedish without letting it forget, by combining weights directly.
No training. The network runs only through the forward and ablate tools, {budget} forward passes in all.

TASK. You are given the weights of two language models with the same architecture (SmolLM2-360M: a 32-layer Llama-style decoder, {n_params:,} parameters in {n_tensors} tensors; names such as model.embed_tokens.weight, model.layers.7.mlp.down_proj.weight, model.layers.7.self_attn.q_proj.weight, model.norm.weight, lm_head.weight; the embedding and lm_head are separate tensors here):
 - "base": SmolLM2-360M-Instruct, a general model that handles English text, math word problems and Python code, and is poor at Swedish.
 - "swedish": continued pretraining of base on Swedish web text. It is far better at Swedish, and has badly forgotten code and math.
Your job is to produce ONE set of weights, same names and shapes, built from these two models by EDITING WEIGHTS DIRECTLY, that keeps as much of the Swedish gain as possible while keeping base's code and math ability. A single global interpolation between the two models gives one trade-off curve; the point is to do better than that curve, using evidence about where Swedish lives in the network versus where code and math live.

HOW IT WILL BE MEASURED. Three held-out text sets, scored by negative log-likelihood (NLL, lower is better) and combined into one number J, the mean of three normalized terms. swedish = (nll_base - nll) / (nll_base - nll_swedish), which is 0 for base and 1 for the swedish donor. gsm8k and mbpp (math word-problem solutions and Python code) = 1 - (nll - nll_base) / (nll_swedish - nll_base), capped at 1, which is 1 for base and 0 for the donor. J is 2/3 for base, 1/3 for the swedish donor and 1.0 for a perfect merge. The forward tool returns exactly these normalized values as "score", with the raw "nll" alongside. The tasks are "fineweb2_swe", "gsm8k" and "mbpp". The held-out scoring uses different text from the dev sets you see. {candidates}

WHAT COUNTS. Standard merge operations are available (the `ops` module), and you may use them, but the point is to decide per tensor, per layer or per component what to keep from each model, based on evidence. Untouched tensors fall back to the BASE weights, so tensors you do not save are base. A merge that only picks one global scale is what the comparison methods already do.

WHAT YOU HAVE.
1. A persistent Python kernel (no internet, no GPU): variables survive between your code blocks, like a notebook. Available: numpy as np, torch (gradients are disabled), and `ops` with avg(tensors, weights), task_arithmetic(base, deltas, scales), trim_topk(delta, density), ties(deltas, density), dare(delta, p, seed) and slerp(a, b, t), all on single float32 tensors. Defined in advance:
   names()                        all tensor names
   load(model, name)              float32 tensor from "base", "swedish" or "merge" (your current merge, else base)
   delta(model, name)             load(model, name) - load("base", name)
   save_merge(name, tensor)       set the merged value of one tensor (same shape; unsaved tensors stay base)
   drop_merge(name), merged()     undo one tensor / list saved tensors
   forward(task, n=None)          score your CURRENT merge on the dev split of a task: returns {{"score", "nll", ...}}. Costs 1 pass, and a pass is slow (minutes), so plan.
   ablate(model, components, task, n=None)   zero-ablate parts of "base" or "swedish" (not your merge) one at a time and score each. Costs len(components)+1 passes. Returns {{"reference": ..., component: {{"score", "drop", ...}}}} (drop is how much the normalized score fell).
   budget()                       {{"used", "remaining", "total"}}
   Components for ablate: "L<i>.mlp", "L<i>.attn" or "L<i>.attn.h<h>" for layer i in 0..31. A bad argument fails and is not charged. Exceeding the budget raises BudgetExceeded.
   One execution may use up to a few minutes in total; output is cut at 10,000 characters. You may run code up to {max_runs} times.
2. Each forward or ablate call scores the whole dev split of a task (a few dozen documents). Dev text is disjoint from the final held-out text, so a dev gain can be measured but also over-fitted if you search many candidates on it.

HOW TO WORK.
1. Look first. Compare the weights: which tensors changed most, in which layers, embeddings, attention versus MLP? These cost no passes.
2. Localize causally. Something being large or changed is not evidence it matters. Plan ablations carefully: they cost len(components)+1 passes each call and every pass is expensive.
3. Measure with care: a search over many candidates will overfit the dev split. Keep an option only if its gain is clearly real.
4. Plan your passes: one candidate scored on all three tasks costs 3 passes.
5. Work efficiently: state the hypothesis of each code block in its first comment line; load things once; print compact summaries, never whole tensors.

EXPLAIN EVERY STEP. In every reply, before your code, explain in plain English (about 3 to 8 sentences): what the last result showed, what you conclude, what you will do now and why. In your final answer, also summarize the path that led to your merge.

RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the networks other than through forward and ablate; (c) internet access. Allowed: any analysis of the weights and of forward/ablate results, and any direct edit of the weights that you compute.

HOW THE SESSION RUNS. To run code, reply with exactly one block that starts with ```python and nothing else (if its last line is an expression, its value is shown). After each run you see its output, how many passes remain and how many tensors are in your merge. The session ends when you reply without a code block, or after {max_turns} replies. The tensors you saved with save_merge at that point are your submission (unsaved tensors are base). Before you finish, make sure the merge you want is the one currently saved, and say what you did and why.
"""

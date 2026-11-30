# weight-merge-agent

Agentic model merging in weight space. Instead of applying a fixed merge rule (TIES, DARE, SLERP, task arithmetic) to every tensor, an LLM agent works in a Python kernel with both models' weights loaded. It reads and ablates components, uses a budgeted forward-pass tool to measure a target ability and a retention set, and chooses which elements to keep, average or transplant. Standard merge algorithms are available as tools, not as the method.

Status: idea stage. See `docs/design.md` (harness and experiment plan) and `docs/compute.md` (what this costs on a laptop vs rented GPU).

## Context

- Weight-space programming (WSP): Takehi et al., https://rikiyat.github.io/blog/weight-space-programming/
- Recursive Language Models (REPL over a large input): arXiv 2512.24601
- Existing WSP harnesses/benchmarks to reuse: OpenWSP (arXiv 2611.36676), WeightBench (arXiv 2611.18553), 2611.09382
- Reading weights with a trained LM: Weight Oracles (arXiv 2610.07334)

IDs above were collected from a literature pass on 2026-11-30; several were only partly read (HTML versions, PDFs were unreadable). Re-verify before citing.

## Key question

Does an agent with weight-reading and component-ablation tools beat a strong merge-coefficient search at an equal forward-pass budget, and does it beat a scripted (LLM-free) ablation-guided transplant? If not, there is no paper.

## Layout

- `docs/design.md`: harness spec, baselines, evaluation protocol
- `docs/compute.md`: compute, disk and cost estimates
- `docs/candidates.md`: donor pairs; chosen pair is Qwen3-0.6B + Code-Expert + Thinking-SFT
- `src/wma/`: `store.py` (lazy safetensors access), `scoring.py` (log-likelihood evals), `tasks.py` (gsm8k, mbpp, arc_easy), `merge_ops.py` (avg, task arithmetic, TIES, DARE, SLERP), `runtime.py` (`Workspace`, `Kernel`)
- `scripts/verify_donors.py`: structural check from safetensors headers (no weight download)
- `scripts/eval_donors.py`: score parent and donors on their skills
- `tests/`: harness tests on tiny random Qwen3 models (no network)
- `models/`, `runs/`: gitignored (weights and logs)

## Setup (Windows, Python 3.10, CPU)

    py -3.10 -m venv .venv
    .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python -m pytest
    .venv\Scripts\python scripts\eval_donors.py --n 100

## Harness notes

- The `Workspace` keeps one float32 model resident and swaps tensors in place (the parent's `lm_head` is untied so donors with their own `lm_head` are representable).
- Agent-facing tools live in the `Kernel` namespace; `eval_model` and `final_test` (held-out test split) are harness-only.
- `forward` costs 1 pass; `ablate` costs `len(components) + 1`. Every read, write and pass is logged for access-pattern analysis.
- The kernel does not enforce a time limit or the "no gradient training / no reimplementing the forward pass" rules yet.

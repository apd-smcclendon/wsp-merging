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
- `models/`, `runs/`: gitignored (weights and logs)

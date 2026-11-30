# Compute and storage estimate

Rough, order-of-magnitude numbers, written 2026-11-30. Not benchmarked.

## Local machine (as detected)

- GPU: NVIDIA GTX 1050, 3 GB (nvidia-smi reports 3072 MiB)
- Free disk: ~151 GB on C: (931 GB total, 84% used)
- RAM: not checked, assumed 8-16 GB. Confirm.

## Model footprint (0.8B-class, e.g. Qwen3.5-0.8B)

- bf16/fp16 weights: ~1.6 GB per model; fp32: ~3.2 GB
- Base + 2 donors: ~5 GB on disk. Do not store every candidate merge: store only the final merge or the diff.
- Disk is fine. Total with caches and a smaller dev model: ~10-20 GB.

## What fits on the 3 GB GPU

- 0.8B in fp16 is ~1.6 GB plus activations: inference with small batches is possible but tight.
- Pascal consumer GPUs have very slow fp16 and no bf16, so the GPU is of marginal use. Plan on CPU for most work.
- Fine-tuning a 0.8B model (Adam ~16 bytes/param, ~13 GB) does not fit. Use existing public fine-tunes of one base, or fine-tune in the cloud.

## Cost per forward pass (0.8B, ~1.6 GFLOP/token)

- Log-likelihood scoring, 200 items x ~300 tokens = 60k tokens ~ 100 TFLOP: roughly 5-15 min on a laptop CPU.
- Generation is memory-bound: a few tokens/s per stream on CPU. MATH-500-style generation with long thinking (32k token cap) is infeasible locally. Use log-likelihood or short non-thinking generation.
- Agent budget of 25-50 forward passes: ~2-10 hours per run locally.
- Ablation sweeps (24 layers x ~9 components) cost hundreds of evals unless batched or run on tiny dev subsets (~50 items).

## Full study (4+ methods x seeds x tasks, dozens of runs)

- Local only: hundreds of laptop-hours. Not practical.
- Rented single 24 GB GPU (L4/A10/4090 class, ~$0.4-1/hr): ~50-150 GPU-hours, roughly $30-150. Order of magnitude.
- Agent API cost: OpenWSP reports ~$0.1-4.4 per run for frontier agents; 100-200 runs is ~$100-600.

## Recommended path

1. Laptop pilot: small same-base model pair (~0.5B or smaller, e.g. a Qwen2.5-0.5B-family pair; verify donors share a base), log-likelihood evals on 50-200 item dev sets, CPU. Validates the harness and the scripted-localization baseline.
2. Cloud for the real sweep: rent one GPU, serve evals with vLLM/HF, keep the agent loop on the laptop.
3. Keep `models/` and `runs/` on disk but out of git.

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

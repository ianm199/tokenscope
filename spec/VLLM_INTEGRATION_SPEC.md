# TokenScope × vLLM Integration Specification (`v0.2.0`)

> **Status: Verified Live on `vLLM 0.35.0` (NVIDIA L4, Archived in [`vectors/wave2_vllm_l4.json`](../vectors/wave2_vllm_l4.json), Reproducible via [`scripts/run_vllm_parity.py`](../scripts/run_vllm_parity.py)).** `TokenScopeVllmQwen2ForCausalLM` (`tokenscope/vllm_plugin.py`) registers out-of-tree via `vllm.ModelRegistry.register_model("Qwen2ForCausalLM", ...)` with zero vLLM source patches. Under its current constraints (`max_num_seqs=1`, `enforce_eager=True`, `dtype="float32"`, `generation_config="vllm"`, `max_model_len <= 4096`, greedy `temperature=0.0`, raw unfolded exact-`INT8` weights), it serves `Qwen/Qwen2.5-1.5B-Instruct` inside a live `vllm.LLM` engine at `103.89 tok/s` output speed (`0.62 s` across two 32-token prompts) and matches standalone `replay_verify_completion` across `64/64` generated tokens (`all_tokens_exact_match = true`, `33.45–34.25 ms` replay audit).

## Why a Model-Level Adapter

Stock vLLM runs `RMSNorm`, `RoPE`, `SiLU`, and `PagedAttention` in `BF16`/`FP16`. Replacing only linear projections leaves floating-point non-associativity in normalization and attention, breaking `0`-bit parity between decode and single-pass prefill replay.

`tokenscope/vllm_plugin.py` provides an out-of-tree `Qwen2ForCausalLM` model adapter (`build_vllm_exact_model_class()`) plus an out-of-band replay sidecar:

1. **Out-of-Tree Model Registration (`TokenScopeVllmQwen2ForCausalLM`):**
   - Sets `is_attention_free = True` so vLLM's V1 engine delegates KV-cache storage to TokenScope's contiguous integer `ExactKVCache`.
   - `load_weights(weights)` streams safetensors from vLLM's loader, restores tied embeddings (`lm_head.weight = model.embed_tokens.weight` when `tie_word_embeddings=True`), validates zero missing or unexpected checkpoint keys, quantizes all weights via canonical CPU IEEE-754 `float64` (`quantize_weight_per_channel`, yielding the exact same `model_digest` as standalone `AutoModelForCausalLM`), allocates `ExactKVCache` (asserting `max_model_len <= 4096`), eagerly captures the decode CUDA Graph (`ensure_decode_graph`), and drops all floating-point weights immediately.
   - `forward(input_ids, positions)` bounds-checks every position against `[0, max_seq)`, dispatches prefill (`positions[0] == 0`) to `forward_fused_prefill(..., logits_start=n-1)` and decode steps to CUDA-Graph `decode_step_batch`, returning exact `float32` logits (`24`-bit mantissa represents every `Q14 int32` logit in `[-2^24, 2^24)` with `0` rounding bits).
2. **Current vLLM Adapter Constraints (Explicit):**
   - **Single-sequence only (`max_num_seqs=1`):** Uses a contiguous `batch_size=1` `ExactKVCache` (`max_model_len <= 4096`). Multi-sequence continuous batching with integer-exact PagedAttention inside vLLM's V1 `forward_context` is planned for `v0.3`. TokenScope's standalone engine already supports `0`-bit batch-invariant `B=1..32` CUDA-Graph serving via `generate_batch`.
   - **Eager mode (`enforce_eager=True`):** Disables vLLM's outer `torch.compile`/CUDAGraph capture while keeping TokenScope's internal decode CUDA Graph active.
   - **Exact logit dtype (`dtype="float32"`):** Zero weight memory penalty because `ExactInt8QwenModel` keeps weights in `INT8`; prevents vLLM from rounding `Q14` logits into 7-bit `bfloat16` mantissas.
   - **Greedy decoding (`generation_config="vllm"`, `temperature=0.0`):** Prevents HuggingFace `generation_config.json` from silently applying hidden `repetition_penalty`. Deterministic seeded `T > 0, top_p` sampling currently runs on TokenScope's standalone engine and `tokenscope.server` (`vLLM` uses its own sampler for `T > 0`).
   - **Raw weights:** Verified with raw unfolded exact-`INT8` weights (`digest 56f95d1e6d815df9...`).
3. **Bounded TTL Ring Buffer & FastAPI Replay Sidecar (`TokenScopeRequestRingBuffer`, `TokenScopeReplaySidecar`, `mount_fastapi_replay_route`):**
   - `TokenScopeVllmQwen2ForCausalLM.record_completed_request(...)` records `(prompt_tokens, gen_tokens, temp_q10, top_p_q14, client_seed, eos_token_id, max_new_tokens, finish_reason)` in a bounded LRU+TTL ring buffer for local self-test replay via `POST /v1/audit/replay`. Independent production auditing runs `replay_verify_completion` on the auditor's own GPU with client-held prompts and tokenizer.

## Measured Live Verification (`vectors/wave2_vllm_l4.json`)

| Metric | Live `vLLM 0.35.0` on NVIDIA L4 (`Qwen2.5-1.5B-Instruct`, Raw Weights) |
|---|---|
| Registration API | `vllm.ModelRegistry.register_model("Qwen2ForCausalLM", TokenScopeVllmQwen2ForCausalLM)` |
| `model_digest` vs. standalone `ExactInt8QwenModel` | Exact match (`56f95d1e6d815df9...`, `0` bits across 1.5B weights) |
| Live output speed (`2` prompts × `32` tok, `B=1`) | `103.89 tok/s` output (`58.44 tok/s` input, `0.62 s` total) |
| Standalone replay audit (`Prompt 1`, `S=52`) | **`ACCEPTED`** (`32/32` exact token match, `34.25 ms`, matches standalone `gen_tokens`) |
| Standalone replay audit (`Prompt 2`, `S=46`) | **`ACCEPTED`** (`32/32` exact token match, `33.45 ms`) |
| Full-logit SHA-256 parity (`7,900,672` int32 logits) | Verified `0`-bit identical across NVIDIA L4 (`SM 8.9`) and T4 (`SM 7.5`) in `vectors/cross_gpu_parity.json` |

# TokenScope Roadmap

## Shipped in v0.2.0 — Production Deterministic Exact-INT8 Replay & Composed `TS02` Reference Verifier
- [x] **Fused CUDA-Graph exact-`INT8` engine (`tokenscope/quant_engine.py`, `tokenscope/cuda_exact_ops.py`):** 9 fused NVRTC/CuPy kernels, `0`-bit batch invariance (`B=1..32 == prefill`), `114.0–1,777.0 tok/s` (`1.5B`) and `31.6–340.5 tok/s` (`7B`) on NVIDIA L4, `S=64..8,192` context scaling without OOM, and canonical CPU IEEE-754 `float64` weight quantization verified `0`-bit identical across NVIDIA L4 (`SM 8.9`) and NVIDIA T4 (`SM 7.5`) (`7,900,672` logits).
- [x] **Quality evaluation (`vectors/wave1_l4_results.json`, `vectors/wave1_7b_quality.json`):** Full 297,984-token WikiText-2 test perplexity (`1.5B` `+3.26%`, `7B` `+3.65%` default SmoothQuant / `+3.82%` `sq_a0.70_novo`) and MMLU 500-question accuracy (`7B` `351/500 = 70.2%` vs. `360/500 = 72.0%` `BF16`).
- [x] **Deterministic `T > 0` + `top_p` integer sampling & replay auditor (`tokenscope/replay_auditor.py`, `tokenscope/server.py`):** Enforces EOS termination, `finish_reason` allowlist, `max_new_tokens` truncation checks, and token-ID bounds; `v0.2.0` red-team suite verified across multiple prompts on NVIDIA L4.
- [x] **Live out-of-tree `vLLM 0.35.0` adapter (`tokenscope/vllm_plugin.py`):** Registered via `vllm.ModelRegistry.register_model("Qwen2ForCausalLM", ...)` for single-sequence (`max_num_seqs=1`), eager (`enforce_eager=True`), `dtype="float32"`, greedy (`temperature=0.0`) raw-weight serving with bit-exact token parity against standalone replay (`vectors/wave2_vllm_l4.json`).
- [x] **Composed `TS02` reference verifier over $\mathbb{F}_{(2^{61}-1)^2}$ (`tokenscope/ts02_protocol.py`, `crates/tokenscope-core`, `webgpu/wasm/tokenscope_core.wasm`):** Full backward GKR + Sumcheck + LogUp-PIOP + rate-$1/8$ Ligero Merkle PCS with fixed `t=128` column queries ($\ge 106$ provable unique-decoding bits; field-limited under Johnson-bound proximity gaps), zero-dependency Rust verifier compiled to native CLI and WebAssembly, verified on a 2-layer (`D=16, D_ffn=32, H=2, H_kv=1, V=32, S=4`) reference Transformer.

## v0.3 — Continuous Batching in vLLM & Multi-Architecture Support
- [ ] **Multi-sequence continuous batching & PagedAttention inside vLLM V1:** Extend `TokenScopeVllmQwen2ForCausalLM` beyond `max_num_seqs=1` / `enforce_eager=True` to use vLLM's `forward_context` slot mappings with an integer-exact paged KV cache and seeded `T > 0` sampling inside vLLM.
- [ ] **Additional model families:** Add exact-`INT8` adapters for Llama-3, Mistral, and Gemma architectures with published SmoothQuant calibration scripts and folded checkpoints.
- [ ] **Expanded cross-architecture parity matrix:** Verify `0`-bit logit parity on NVIDIA A100 (`SM 8.0`), H100 (`SM 9.0`), and AMD ROCm GPUs across multi-prompt long-context transcripts.

## v0.4 — GPU-Accelerated & Sublinear-Verifier `TS02`
- [ ] **CUDA prover for `TS02`:** Port the $\mathbb{F}_{p^2}$ NTT, Sumcheck, and Ligero PCS prover to CUDA to benchmark realistic proof generation latency on `0.5B–7B` models.
- [ ] **Pre-committed public-weight PCS:** Commit public weights once offline into a reusable Merkle/polynomial commitment so verifiers check `O(log N)` weight openings instead of hashing and opening all public weights per bundle.
- [ ] **Clamped-domain support & arbitrary sequence lengths:** Add explicit clamping gadgets for extreme outlier activations and arbitrary (non-power-of-two) sequence lengths in `TS02`.

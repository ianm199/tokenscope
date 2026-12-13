# TokenScope × vLLM Integration Specification

## Design Goal: Zero vLLM Fork
Forking vLLM breaks within weeks because upstream merges dozens of PRs per day. TokenScope integrates as an **out-of-tree vLLM plugin** (`pip install tokenscope`) using vLLM's official `vllm.general_plugins` entry point, adding one CLI flag:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --quantization tokenscope_int8 \
  --tokenscope-audit-ttl 60
```

## Exact Split Between Hot Serving Path and Out-of-Band Auditor

```
Client / OpenRouter
  │
  ├── 100% of traffic (0% proving overhead, CUDAGraphs + PagedAttention intact)
  │     POST /v1/chat/completions
  │       └─► vLLM Engine (Exact-INT8 QuantizationConfig plugin)
  │             ├─► Fused CUTLASS int8×int8→int32 + Q22 epilogue (associative!)
  │             ├─► Deterministic 16-bit LUT RMSNorm / SiLU / Softmax + Q14 RoPE
  │             └─► Completion hook saves (req_id, prompt_ids, gen_ids) in 60s RingBuffer
  │       ◄── 200 OK + text + X-TokenScope-Digest + X-TokenScope-Request-Id
  │
  └── 1% unannounced post-hoc challenges (within 60 s after receiving tokens)
        POST /v1/audit/prove {"request_id": "..."}
          └─► TokenScope Audit Sidecar (separate CUDA stream or dedicated audit GPU)
                ├─► Reads (prompt_ids, gen_ids) from RingBuffer
                ├─► Runs 1 parallel causal-prefill pass (0-bit identical to KV-cache decode!)
                └─► Runs 28-layer F_{2^61-1} TS01 prover -> ~676–722 KB binary proof
          ◄── 200 OK + proof_b64
        Router runs zero-trust `tokenscope-verify` / GPU verifier against public weights -> ACCEPT / SLASH
```

## Four Concrete Integration Seams

1. **Out-of-Tree Quantization Plugin (`tokenscope_int8`):**
   - Registers via `vllm.model_executor.layers.quantization.register_quantization_config("tokenscope_int8")`.
   - Implements `LinearMethodBase.process_weights_after_loading` (deterministic per-channel `INT8` + `Q22` integer multiplier) and `LinearMethodBase.apply` (associative `int8 × int8 → int32` MMA + `Q22` shift epilogue).
   - Reference implementation: `tokenscope/vllm_plugin.py::TokenScopeLinearMethod` + `register()` via `[project.entry-points."vllm.general_plugins"]` (verified `0`-bit identical across continuous batching `B=1..16` on NVIDIA L4).
2. **Deterministic Non-Linear & Attention Ops:**
   - Registers fixed-point `Q14` `RMSNorm`, `RoPE`, `SiLU`, and batched exact-`INT8` `QK^T` / `PV` kernels under `torch.ops.tokenscope.*`.
   - Guarantees `0`-bit difference between continuous-batched KV-cache decode (`B=1..64`) and single-pass causal prefill replay (`B=1, S=L`).
3. **Completed-Request Ring Buffer (`TokenScopeRequestRingBuffer`):**
   - Hooks `AsyncLLMEngine` completion events to retain `(request_id, prompt_token_ids, output_token_ids)` for `60 s` (`<5 MB` RAM for 4,096 concurrent turns).
   - Emits `X-TokenScope-Version: TS01`, `X-TokenScope-Digest: <sha256>`, and `X-TokenScope-Request-Id: <id>` on every `/v1/chat/completions` response.
4. **Out-of-Band Audit Endpoint (`POST /v1/audit/prove`):**
   - Mounted as a FastAPI route on vLLM's OpenAI API server via `mount_fastapi_audit_route(app, TokenScopeAuditSidecar(...))`.
   - Executes on a separate CUDA stream (or a dedicated audit GPU sharing read-only quantized weights) so 99% of serving traffic sees zero jitter.
   - Measured end-to-end on `Qwen2.5-7B-Instruct` (NVIDIA L4, `TS01` hardened): `240.7 ms` prefill replay + `751.2 ms` prover = **`995.7 ms`** total (`722.5 KB` raw zero-zlib proof, **`221.6 ms`** GPU zero-trust verify with `build_eq_gpu`, **`7.3 ms`** pure-Rust CPU transcript + LogUp verify on `1.5B`).

## OpenRouter Slashing & SLA Policy
- **Challenge window:** Router challenges `1%` of completed responses randomly within `60 s` of completion.
- **Proof deadline:** Provider must return a valid proof within `5 s` (1% always-cheating provider is caught with `99%` probability within `459` requests).
- **Automatic de-routing:** Any `REJECT` (silent `INT4`, checkpoint swap, LoRA, 1-bit tamper, or output-token edit) or missed audit SLA immediately removes the provider from routing.

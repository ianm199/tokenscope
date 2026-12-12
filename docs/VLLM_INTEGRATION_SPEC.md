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
                └─► Runs 28-layer F_{2^61-1} prover -> ~300 KB binary proof
          ◄── 200 OK + proof_b64
        Router runs zero-trust `tokenscope verify` against its own public weights -> ACCEPT / SLASH
```

## Four Concrete Integration Seams

1. **Out-of-Tree Quantization Plugin (`tokenscope_int8`):**
   - Registers via `vllm.model_executor.layers.quantization.register_quantization_config("tokenscope_int8")`.
   - Implements `LinearMethodBase.process_weights_after_loading` (deterministic per-channel `INT8` + `Q22` integer multiplier) and `LinearMethodBase.apply` (associative `int8 × int8 → int32` MMA + `Q22` shift epilogue).
   - Reference implementation: `tokenscope/vllm_integration.py::ExactInt8PoILinearMethod` (verified `bit_exact=True` on NVIDIA L4).
2. **Deterministic Non-Linear & Attention Ops:**
   - Registers fixed-point `Q14` `RMSNorm`, `RoPE`, `SiLU`, and batched exact-`INT8` `QK^T` / `PV` kernels under `torch.ops.tokenscope.*`.
   - Guarantees `0`-bit difference between continuous-batched KV-cache decode (`B=1..64`) and single-pass causal prefill replay (`B=1, S=L`).
3. **Completed-Request Ring Buffer (`PoIRequestRingBuffer`):**
   - Hooks `AsyncLLMEngine` completion events to retain `(request_id, prompt_token_ids, output_token_ids)` for `60 s` (`<5 MB` RAM for 4,096 concurrent turns).
   - Emits `X-TokenScope-Version: TS01`, `X-TokenScope-Digest: <sha256>`, and `X-TokenScope-Request-Id: <id>` on every `/v1/chat/completions` response.
4. **Out-of-Band Audit Endpoint (`POST /v1/audit/prove`):**
   - Mounted as a FastAPI route on vLLM's OpenAI API server via `PoIAuditSidecar`.
   - Executes on a separate CUDA stream (or a dedicated audit GPU sharing read-only quantized weights) so 99% of serving traffic sees zero jitter.
   - Measured end-to-end on `Qwen2.5-7B-Instruct` (L4): `249 ms` prefill replay + `1,748 ms` prover = `0.31%` fleet compute at 1% spot-auditing (`300.0 KB` proof, `847 ms` zero-trust verify; drops to `~60 ms` verify once `eq_table` runs on GPU).

## OpenRouter Slashing & SLA Policy
- **Challenge window:** Router challenges `1%` of completed responses randomly within `60 s` of completion.
- **Proof deadline:** Provider must return a valid proof within `5 s` (1% always-cheating provider is caught with `99%` probability within `459` requests).
- **Automatic de-routing:** Any `REJECT` (silent `INT4`, checkpoint swap, LoRA, 1-bit tamper, or output-token edit) or missed audit SLA immediately removes the provider from routing.

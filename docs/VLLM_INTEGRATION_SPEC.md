# TokenScope × vLLM Integration Design Sketch (Prototype Seam)

> **Status: Design Sketch / Unintegrated Prototype.** `tokenscope/vllm_plugin.py` demonstrates the quantization method interface, completed-request ring buffer, and FastAPI `/v1/audit/prove` route seam in isolation. It has **not** yet been run inside a live `vllm serve` engine because stock vLLM passes floating-point hidden states between layers, uses merged QKV/gate-up `weight_loader` hooks, and keeps `RMSNorm`, `RoPE`, `SiLU`, and `PagedAttention` in floating point.

## Goal: Out-of-Tree Deterministic Exact-INT8 Serving for vLLM

To enable 0-bit deterministic replay auditing inside vLLM without maintaining a fork, an integration requires four concrete seams:

1. **Exact-INT8 Linear Quantization Method (`tokenscope/vllm_plugin.py`):**
   - Implements per-channel `INT8` + `Q22` linear projection (`int8 x int8 -> int32`).
   - Still required for stock vLLM runtime: support vLLM's merged-weight `weight_loader`, accept/propagate `Q14 int32` residual tensors cleanly through model layers, and wrap the warp-parallel `__dp4a` GEMV kernel as a C++ `torch.ops` operator compatible with `CUDAGraphs`.
2. **Deterministic Integer Non-Linear & Attention Ops:**
   - Replace floating-point `RMSNorm`, `RoPE`, `SiLU`, and `PagedAttention` kernels with the canonical exact-`INT8` / 65,536-entry LUT ops in `tokenscope/quant_engine.py` so continuous-batched KV-cache decode matches single-pass causal prefill replay bit-for-bit.
3. **Completed-Request Ring Buffer (`TokenScopeRequestRingBuffer`):**
   - Stores `(request_id, prompt_token_ids, output_token_ids)` for 60 seconds (`<5 MB` RAM for 4,096 concurrent turns) so a router can audit a random fraction of turns post-hoc.
4. **Post-Hoc Deterministic Replay Auditing (Zero Provider Proving Cost):**
   - With deterministic exact-`INT8` serving, the **provider needs no proof endpoint at all** for sound replay auditing: the router already has `(prompt_token_ids, output_token_ids)` and runs a single parallel causal-prefill pass (`tokenscope/replay_auditor.py`) on its own auditor GPU (`197.0 ms` at `S=64`, `213.6 ms` at `S=52` on 7B on NVIDIA L4) with `0` soundness error.
   - An optional out-of-band `POST /v1/audit/prove` sidecar (`mount_fastapi_audit_route`) is reserved for future batched `TS02` GKR proofs when amortizing verification across many turns.

# vLLM & OpenRouter Proof-of-Inference Integration Spec (`POI1`)

## 1. Why Post-Hoc Prefill Replay Unlocks Production Serving
In floating-point `BF16`, batch-size reduction order causes autoregressive decode (`B=1`) and parallel prefill (`S=256`) to diverge (`E4`). In `POI1` exact integer arithmetic (`int8 x int8 -> int32` linear projections + `Q14` residuals + deterministic 65,536-entry integer LUTs for `RMSNorm`, `SiLU`, and `Softmax`), addition is strictly associative and commutative.

Consequence verified on `Qwen2.5-1.5B-Instruct` and `Qwen2.5-7B-Instruct` (`B1-1`):
- **Bit-exact equivalence:** `max_int32_diff = 0` across every generated token and all `151,936` vocab logits between live autoregressive KV-cache decode and one single parallel causal-prefill pass over `[prompt + generated[:-1]]`.
- **Zero hot-path tax:** 99% of requests serve at full native speed with zero proving hooks inside decode.
- **Unannounced post-hoc challenges:** Providers commit to output tokens first; OpenRouter randomly challenges 1% of completed `request_id`s within `60 s`.

## 2. Three Integration Seams in vLLM
1. **Quantization Backend (`tokenscope/vllm_integration.py::ExactInt8PoILinearMethod`):** Register `quantization="poi_exact_int8"` in vLLM's `QuantizationConfig` using associative `int8 x int8 -> int32` MMA (`torch._int_mm` / CUTLASS `W8A8` with `Q22` integer shift epilogue) and deterministic 16-bit LUT nonlinearities.
2. **Completed-Request Ring Buffer (`PoIRequestRingBuffer`):** Hook vLLM's `AsyncLLMEngine` completion callback to retain `(request_id, prompt_token_ids, output_token_ids)` in RAM for `60 s` (`<5 MB` for 4,096 requests).
3. **Out-of-Band Audit Endpoint (`POST /v1/audit/prove`):** Run `PoIAuditSidecar.prove_request(request_id)` asynchronously (on a spare stream or dedicated audit worker) returning a serialized `POI1` `.proof` binary (`~250 KB` raw, `<100 KB` for sumchecks + compact LogUp).

## 3. OpenRouter HTTP Wire Protocol
- **Response headers on `POST /v1/chat/completions`:**
  - `X-TokenScope-Version: POI1`
  - `X-TokenScope-Model-Digest: <sha256 hex of public quantized weights + LUTs>`
  - `X-TokenScope-Request-Id: <req-id>`
- **Post-hoc challenge (1% random sample):**
  - Router sends `POST /v1/audit/prove` with `{"request_id": "<req-id>"}` within `60 s`.
  - Provider returns `proof_b64` (`POI1` binary).
  - Router runs zero-trust standalone verifier (`tokenscope/cli.py`) against its own public copy of the weights, verifying all `28` layers (`197` weight openings, `197` Requantize Scale-Binds, `84` attention sumchecks, `3` global LogUps, `28` residual wirings, and `151,936`-vocab `argmax` non-negativity).
- **Slashing / de-routing rule:** Any `REJECT` (silent `INT4` downgrade, model swap, 1-step LoRA, 1-bit weight tamper, or post-generation token forgery) or missed audit SLA triggers immediate provider suspension.

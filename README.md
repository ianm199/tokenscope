# TokenScope

Cryptographic Proof-of-Inference for public-weight LLMs — an exact-`INT8` serving engine, 28-layer `F_{2^61-1}` prover, zero-trust standalone verifier, vLLM integration seam, and live WebGPU browser demo.

TokenScope proves that every token returned by an untrusted inference API came from running the exact public model weights across all layers (`197` weight matrices, nonlinearities, and `151,936`-vocab `argmax`) at **`0.31%` fleet overhead** on `Qwen2.5-7B-Instruct` (`1%` unannounced post-hoc spot-audits) — **~100× faster than zero-knowledge ML (`zkLLM` / `DeepProve`)** because open-weight models and audited checkpoints have public weights.

## Measured Results (NVIDIA L4 & Desktop/Mac WebGPU)

| System | Model | Runtime / Cost | Proof Size | Zero-Trust Verify | Result |
|---|---|---:|---:|---:|---|
| **Full 28-Layer `tokenscope` (`Qwen2.5-7B`)** | 28L, `197` matrices | `2.03 s` post-hoc prove (`0.31%` fleet tax at 1% audit) | `300.0 KB` | `846.7 ms` (`43 ms` transcript + `754 ms` W-fold) | `ACCEPTED` (`0`-bit KV=prefill; `41.78` vs `43.07` `BF16` PPL) |
| **Full 28-Layer `tokenscope` (`Qwen2.5-1.5B`)** | 28L, `197` matrices | `1.79 s` post-hoc prove (`0.28%` fleet tax at 1% audit) | `254.1 KB` | `908.4 ms` (separate OS CLI subprocess) | `ACCEPTED` (`0`-bit KV=prefill; `0.9833` logit cos) |
| **Live Browser WebGPU (`webgpu/`)** | `SmolLM2-135M` (`30L`) | `22.3 tok/s` exact-`INT8` + `214 ms` `62`-bit layer proof | `~4 KB` / layer | `19.8 ms` independent JS verifier | Catches `60/60` layers on `0.6%` ±1 cheat (`BF16` blind) |

## Live 5-Cheat Red-Team Suite (`Qwen2.5-1.5B` & `7B`)

Every adversarial provider below ran real serving and **spoofed the honest `SHA-256` model digest header**, forcing deep algebraic verification to catch the cheat:

| Provider Cheat | Header Digest | Caught By Zero-Trust Verifier | Exact Failing Check |
|---|---|---|---|
| **1. Silent `INT4` downgrade** (Layer 5 `gate_proj`) | Spoofed (passed) | Public-weight sumcheck opening | `L5:gate_proj:public_weight_mismatch` |
| **2. Model checkpoint swap** (Layer 0 `q_proj`) | Spoofed (passed) | Public-weight sumcheck opening | `L0:q_proj:public_weight_mismatch` |
| **3. 1-step covert LoRA** (rank-4 ±1 on Layer 10) | Spoofed (passed) | Public-weight sumcheck opening | `L10:up_proj:public_weight_mismatch` |
| **4. Deep 1-bit tamper** (`L17 down_proj[0,0] += 1`, 1 weight / 7B) | Spoofed (passed) | Public-weight sumcheck opening | `L17:down_proj:public_weight_mismatch` |
| **5. Last-token forgery** (100% honest weights, edit final token) | Honest (passed) | `151,936`-vocab `argmax` proof | `argmax_violation` (`13k–121k` higher logits) |

## How It Works

1. **Associative Exact-`INT8` Serving (`tokenscope/quant_engine.py`):** Every linear layer runs exact `int8 × int8 → int32` integer MMA (`Q14` residual stream, `Q22` scales, deterministic `65,536`-entry integer lookup tables for `RMSNorm`, `SiLU`, and `Softmax`). Because integer addition is associative, autoregressive KV-cache decode and one single parallel causal-prefill pass over `[prompt + generated[:-1]]` produce **`0`-bit identical `int32` logits**.
2. **Zero Hot-Path Tax via Post-Hoc Prefill Replay (`tokenscope/server.py`):** 99% of user requests run at full native speed with zero proving hooks. After receiving the output tokens, a router (such as OpenRouter) challenges 1% of completed `request_id`s via `POST /v1/audit/prove`. The provider replays the completed turn in one parallel pass (`31.7×` faster than 32-step decode) and emits a serialized binary proof (`~250–300 KB`).
3. **Zero-Trust Verification (`tokenscope/verifier.py`, `tokenscope/cli.py`):** A separate verifier process with zero access to the server's GPU recomputes every `SHA-256` Fiat-Shamir challenge over `F_{2^61-1}`, checks all `197` linear sumchecks and public weight openings against its own copy of the weights, checks `197` fixed-point Requantize Scale-Binds, `84` attention sumchecks, `3` global LogUp lookup tables, `28` residual wirings, and the `151,936`-vocab `argmax` non-negativity proof.

## Quickstart

### 1. Run the Live Browser WebGPU Demo (runs on your own laptop GPU)
Requires Node 20+ and Chrome/Edge with WebGPU enabled:
```bash
node webgpu/prepare_model.mjs   # downloads & quantizes SmolLM2-135M (~135 MB)
node webgpu/server.mjs          # opens http://127.0.0.1:8765
```
For static hosting (GitHub Pages / Cloudflare Pages), pass `?modelBase=https://<your-cdn-or-hf-url>` to stream `manifest.json`, `tokenizer.json`, and `model_q8.bin` from object storage.

### 2. Run the Interactive 28-Layer Auditor UI (zero GPU required)
```bash
node auditor-ui/server.mjs      # opens http://127.0.0.1:8788 using sample_l4_session.json
```
To connect the UI to a live CUDA GPU running `tokenscope/demo_daemon.py`, set `LIVE_GPU=1`.

### 3. Run the Full CUDA Prover, Zero-Trust CLI & 5-Cheat Suite (NVIDIA GPU)
```bash
pip install torch cupy-cuda12x transformers numpy
python3 tokenscope/tests/test_engine_equivalence.py
python3 tokenscope/tests/test_end_to_end_5cheats.py
python3 tokenscope/tests/test_vllm_seam.py
```
Standalone zero-trust verifier CLI:
```bash
python3 tokenscope/cli.py --model Qwen/Qwen2.5-1.5B-Instruct --proof turn.proof
```

## Architecture & Files

- `tokenscope/quant_engine.py` — Deterministic exact-`INT8` Qwen2.5 engine (`0`-bit KV-cache == prefill).
- `tokenscope/cuda_m61.py` & `tokenscope/transcript.py` — `F_{2^61-1}` CUDA Sumcheck, LogUp, Scale-Bind, `argmax`, and `SHA-256` Fiat-Shamir transcript.
- `tokenscope/prover.py`, `tokenscope/verifier.py`, `tokenscope/proof_format.py`, `tokenscope/cli.py` — Prover, zero-trust verifier, zero-pickle binary format, and standalone CLI.
- `tokenscope/server.py` & `tokenscope/vllm_integration.py` — OpenAI-compatible HTTP server, post-hoc `/v1/audit/prove`, and drop-in vLLM linear + sidecar seams (see `docs/VLLM_INTEGRATION_SPEC.md`).
- `webgpu/` — Zero-dependency browser WebGPU `SmolLM2-135M` engine, `62`-bit `2×M31` WGSL prover, and JS verifier.
- `auditor-ui/` — Interactive 28-layer verification dashboard with an archived live L4 session receipt.

## FAQ

- **Why is this ~100× faster than ZKML (`zkLLM` / `DeepProve`)?** ZKML pays `70×–341×` overhead to commit to private weights with zero-knowledge polynomial commitments. Open-weight models and audited checkpoints have public weights, so the verifier folds the weights directly in `F_{2^61-1}`.
- **Why use cryptographic proofs alongside or without hardware TEEs (H100 Confidential Computing)?** Hardware TEEs rely on vendor enclave trust and specific datacenter SKUs. TokenScope is pure arithmetic verifiable by any client on any GPU with zero hardware trust assumptions.
- **What about non-zero sampling temperature (`T > 0`)?** Greedy decode (`T = 0`) locks the exact output string via the `argmax` proof. At `T > 0`, the proof locks the exact `151,936`-vocab logits, and a client-supplied PRNG seed (or top-k logprob check) prevents cherry-picking rare tokens.
- **What does TokenScope leave open?** It proves the exact tokens you received came from the exact public weights on your prompt. Bounding whether a chip owner also runs separate jobs on spare GPUs or spare cycles requires hardware metering.

## License

MIT

# TokenScope

**[Live Site](https://ianm199.github.io/tokenscope/) · [Live Browser WebGPU Demo](https://ianm199.github.io/tokenscope/demo/) · [Formal Paper (HTML)](https://ianm199.github.io/tokenscope/paper/) · [Paper PDF](https://ianm199.github.io/tokenscope/paper/tokenscope.pdf) · [28-Layer Auditor UI](https://ianm199.github.io/tokenscope/auditor/) · [TS01 Spec](docs/SPEC.md)**

Cryptographic Proof-of-Inference (`TS01`) for public-weight LLMs — a deterministic exact-`INT8` serving engine, 28-layer `F_{2^61-1}` CUDA prover, GPU zero-trust verifier, zero-dependency pure-Rust verifier CLI, out-of-tree vLLM plugin, and live WebGPU browser demo.

TokenScope proves that the tokens returned by an untrusted inference API came from running the exact public model weights across all `28` layers (`197` weight matrices, nonlinearities, `16`-bit limb range proofs, and `151,936`-vocab `argmax`) in **under 1 second** on `Qwen2.5-7B-Instruct` (**`995.7 ms`** total post-hoc proving, **`221.6 ms`** GPU zero-trust verification, **`7.3 ms`** pure-Rust CPU transcript + LogUp verification).

### Exact Security Scope (`TS01`)

- **What `TS01` proves cryptographically:** Eliminates all trusted scalar flags (`bad_rem_count`, `neg_cnt`), enforces an unbroken `28`-layer residual chain (`embed -> L0 -> ... -> L27`), opens all `197` public weight matrices on GPU against the verifier's own copy of the weights, and proves all `197` Scale-Bind remainders and `151,936`-vocab `argmax` gaps via `16`-bit limb LogUp (`range_u16`). Full backward GKR reduction of each linear Sumcheck's activation opening `fu` through `RMSNorm`/`RoPE`/`SiLU`/`Attention` is tracked for `TS02` ([`ROADMAP.md`](ROADMAP.md)).
- **GPU verifier vs. Rust CPU CLI:** `tokenscope/verifier.py` verifies the full `TS01` transcript, `embed_eval`, all `197` public weight openings, and all `4` global LogUps (`221.6 ms` on `7B`). `crates/tokenscope-core` (`tokenscope-verify`) verifies the wire format, SHA-256 Fiat-Shamir transcript, all `281` Sumchecks, residual chain, Scale-Bind identities, `argmax` limbs, and all `4` canonical LogUp tables on CPU in `7.3 ms` (`weight_openings_verified: false`).
- **Software vs. hardware boundary:** Proof-of-inference certifies that the returned tokens came from exact public weights on your prompt. Bounding whether a chip owner simultaneously runs separate training jobs on spare GPUs or idle cycles requires hardware metering.

---

## Measured Results (`TS01` Hardened — NVIDIA L4 & Desktop CPU / WebGPU)

| System | Model | Prover / Serving | Proof Size | Zero-Trust Verify | Verified Outcome |
|---|---|---:|---:|---:|---|
| **`TS01` CUDA Prover + GPU Verifier** | `Qwen2.5-7B-Instruct` (`28L`, `197` matrices) | **`995.7 ms`** (`240.7 ms` replay + `751.2 ms` crypto) | `722.5 KB` (raw, zero `zlib`) | **`221.6 ms`** (`35.0 ms` transcript + `156.5 ms` W-fold) | `ACCEPTED`; `0`-bit `__dp4a` == Tensor Core; last-token cheat caught via `range_u16` LogUp |
| **`TS01` CUDA Prover + GPU Verifier** | `Qwen2.5-1.5B-Instruct` (`28L`, `197` matrices) | **`1,121.9 ms`** (`0.186%` fleet tax at 1% audit) | `676.0 KB` (raw, zero `zlib`) | **`283.3 ms`** (`31.7 ms` transcript + `95.1 ms` W-fold) | `ACCEPTED`; `4/4` hardened attacks + `5/5` live server cheats caught; `0`-bit `B=1..16` vLLM batching |
| **Pure-Rust CLI (`crates/tokenscope-core`)** | `Qwen2.5-1.5B-Instruct` (`vectors/honest_1.5b.proof`) | Zero external crates, zero Python, zero GPU | `676.0 KB` | **`7.31 ms`** (`281` sumchecks, `4` LogUps, canonical LUTs) | `ACCEPTED` on honest proof; `REJECTED` (`8.04 ms`) on `cheat_last_token_1.5b.proof` |
| **Live Browser WebGPU (`webgpu/`)** | `SmolLM2-135M` (`30L`) | `22.3 tok/s` exact-`INT8` + `214 ms` `62`-bit layer proof | `~4 KB` / layer | `19.8 ms` independent JS verifier | Catches `60/60` layers on `0.6%` ±1 cheat (`BF16` blind) |

Empirical notes from our L4 measurements (`vectors/result.json`):
- **Fused `__dp4a` GEMV parity:** `fused_dp4a_exact_linear_q14` matches padded Tensor Core `torch._int_mm` with **`0`-bit difference** on both `1.5B` and `7B`. Running it inside an eager Python/CuPy loop is launch-bound (`5.3 tok/s` at `M=1`); wrapping it in a C++ extension / CUDA Graph inside vLLM removes per-op Python launch overhead.
- **Weight-only SmoothQuant falsification:** On `Qwen2.5-1.5B`, plain exact-`INT8` scored `28.41` PPL vs `24.94` `BF16` (and `41.78` vs `43.07` `BF16` on `7B`). Applying weight-only `SmoothQuant(alpha=0.35)` without paired `RMSNorm` inverse-scale absorption degraded `1.5B` PPL to `30.91`, confirming that SmoothQuant requires folding `1/s` into the preceding `RMSNorm` weights.
- **Deterministic `T > 0` sampling:** `sample_deterministic_i32` (`SHA-256` counter PRNG + exact `exp_q14` integer CDF) passed `0`-bit reproducibility at `T = 0.7`, `top_p = 0.9`.

---

## Adversarial Suite (`TS01` Hardened — Zero Trusted Scalar Flags)

Every provider cheat below spoofs the honest `SHA-256` model digest header so verification must catch it cryptographically:

| Attack | Target | Caught By | Exact `TS01` Failure |
|---|---|---|---|
| **Silent `INT4` downgrade** | Layer 5 `gate_proj` | Public-weight Sumcheck opening | `L5:gate_proj:public_weight_mismatch` |
| **Model checkpoint swap** | Layer 0 `q_proj` | Public-weight Sumcheck opening | `L0:q_proj:public_weight_mismatch` |
| **1-step covert LoRA** | Layer 10 `up_proj` (rank-4 ±1) | Public-weight Sumcheck opening | `L10:up_proj:public_weight_mismatch` |
| **Deep 1-bit tamper** | Layer 17 `down_proj[0,0] += 1` | Public-weight Sumcheck opening | `L17:down_proj:public_weight_mismatch` |
| **Last-token forgery** | Honest weights, 1 altered output token | `16`-bit limb `range_u16` LogUp (zero `neg_cnt` flag) | `range_u16_logup_violation (scale_overflow_or_argmax_forgery)` |
| **Broken residual wire** | Malicious prover tampers `L13 res_in_eval` | Unbroken `28`-layer residual chain | `L13:inter_layer_chain_broken` |
| **Forged Scale-Bind limb** | Malicious prover tampers `L7 o_proj` remainder | Algebraic `num == q*2^22 + rhi*65536 + rlo` check | `L7:o_proj:scale_bind_identity_mismatch` |

---

## How `TS01` Works

1. **Associative Exact-`INT8` Serving (`tokenscope/quant_engine.py`):** Every linear layer runs exact `int8 x int8 -> int32` MMA (`Q14` residual stream, `Q22` scales, deterministic `65,536`-entry lookup tables for `RMSNorm`, `SiLU`, and `Softmax`). Integer addition is associative, so autoregressive KV-cache decode and one parallel causal-prefill pass over `prompt + gen[:-1]` produce `0`-bit identical `int32` logits.
2. **Post-Hoc Prefill Replay (`tokenscope/server.py`, `tokenscope/vllm_plugin.py`):** 99% of requests run with zero proving work on the hot path. After returning tokens, an auditor challenges a random 1% of `request_id`s via `POST /v1/audit/prove`. The server replays the completed turn in one parallel pass (`~240 ms` on `7B`) and emits a `~676–722 KB` `TS01` binary proof.
3. **Zero-Trust Verification (`tokenscope/verifier.py`, `crates/tokenscope-core`):** An independent verifier checks the unbroken `28`-layer residual chain, all `281` Sumchecks (`197` linear + `84` attention), `197` public weight openings on GPU (`build_eq_gpu`), `197` Scale-Bind algebraic identities, the `151,936`-vocab `argmax` 16-bit limb identity, and all `4` global LogUp lookup tables (`inv_rms`, `silu`, `exp`, `range_u16`). Full protocol equations and frozen LUT SHA-256 digests live in [`docs/SPEC.md`](docs/SPEC.md).

---

## vLLM Out-of-Tree Plugin (Zero Fork)

TokenScope registers via Python entry points (`[project.entry-points."vllm.general_plugins"]` in [`pyproject.toml`](pyproject.toml)) so you can attach it to stock `vLLM` without maintaining a fork:

```bash
pip install -e .
vllm serve Qwen/Qwen2.5-7B-Instruct --quantization tokenscope_int8
```

Inside [`tokenscope/vllm_plugin.py`](tokenscope/vllm_plugin.py):
- `register()` registers `tokenscope_int8` (`TokenScopeInt8Config` + `TokenScopeLinearMethod`) into `vllm.model_executor.layers.quantization.register_quantization_config`.
- `TokenScopeLinearMethod` runs exact-`INT8` `W8A8` + `Q22` requantization (`0`-bit identical under continuous batching `B=1..16`).
- `TokenScopeRequestRingBuffer` (60 s TTL, `<5 MB` RAM) + `TokenScopeAuditSidecar` + `mount_fastapi_audit_route(app, sidecar)` attach `POST /v1/audit/prove` to vLLM's FastAPI OpenAI server.

See [`docs/VLLM_INTEGRATION_SPEC.md`](docs/VLLM_INTEGRATION_SPEC.md) for the exact call flow and deployment diagram.

---

## Quickstart

### 1. Pure-Rust Zero-Dependency Verifier CLI (runs on any CPU in `~7 ms`)
```bash
cd crates/tokenscope-core
cargo test --release
cargo run --release -- ../../vectors/honest_1.5b.proof
cargo run --release -- ../../vectors/cheat_last_token_1.5b.proof   # exits 2 (REJECTED)
```

### 2. Live Browser WebGPU Demo (runs on your own laptop GPU)
Requires Node 20+ and Chrome/Edge/Arc with WebGPU enabled:
```bash
node webgpu/prepare_model.mjs   # downloads & quantizes SmolLM2-135M (~135 MB)
node webgpu/server.mjs          # opens http://127.0.0.1:8765
```
Pass `?modelBase=https://<cdn-or-hf-url>` for static hosting on GitHub Pages / Cloudflare Pages.

### 3. Interactive 28-Layer Auditor UI (zero GPU required)
```bash
node auditor-ui/server.mjs      # opens http://127.0.0.1:8788 using sample_l4_session.json
```

### 4. Full CUDA `TS01` Suite (NVIDIA GPU)
```bash
pip install -e ".[cuda]"
python3 tokenscope/tests/test_hardened_ts01.py
python3 tokenscope/tests/test_end_to_end_5cheats.py
python3 tokenscope/cli.py --model Qwen/Qwen2.5-1.5B-Instruct --proof vectors/honest_1.5b.proof
```

---

## Repository Layout

- `tokenscope/quant_engine.py` — Exact-`INT8` engine, fused `__dp4a` GEMV, deterministic `T > 0` sampler, canonical LUTs.
- `tokenscope/cuda_m61.py` & `tokenscope/transcript.py` — `F_{2^61-1}` GPU Sumcheck, GPU `build_eq_gpu`, LogUp, hardened Scale-Bind, `argmax` limbs, `SHA-256` transcript.
- `tokenscope/prover.py`, `tokenscope/verifier.py`, `tokenscope/proof_format.py`, `tokenscope/cli.py` — `TS01` prover, GPU zero-trust verifier, zero-zlib wire codec, CLI.
- `tokenscope/vllm_plugin.py` & `tokenscope/server.py` — Out-of-tree `vllm.general_plugins` plugin, FastAPI `/v1/audit/prove`, OpenAI-compatible server.
- `crates/tokenscope-core/` — Pure-Rust zero-dependency `TS01` verifier library, CLI (`tokenscope-verify`), and golden conformance tests.
- `docs/SPEC.md` & `docs/VLLM_INTEGRATION_SPEC.md` — Frozen `TS01` specification and vLLM deployment spec.
- `paper/` — Formal academic paper in HTML + KaTeX (`paper/index.html`), compiled PDF (`paper/tokenscope.pdf`), LaTeX source (`paper/tokenscope.tex`), and verified BibTeX (`paper/references.bib`).
- `site/` & `scripts/deploy_pages.sh` — GitHub Pages landing page and static bundle builder (chunks `SmolLM2-135M` into 4×`<=34 MiB` same-origin parts onto orphan branch `gh-pages`).
- `vectors/` — Frozen `golden_v1.json` LUT digests, L4 benchmark results (`result.json`), and real L4 `.proof` test vectors.
- `webgpu/` & `auditor-ui/` — Browser WebGPU `SmolLM2-135M` prover/verifier and 28-layer interactive auditor dashboard.

### 5. Build & Deploy GitHub Pages (Demo + Auditor + Formal Paper)
```bash
bash scripts/deploy_pages.sh        # builds _site/ and updates local orphan branch gh-pages
git push -u origin main
git push -f origin gh-pages         # enable Pages from branch: gh-pages / (root)
```

---

## References

- Justin Thaler, *Proofs, Arguments, and Zero-Knowledge*, Foundations and Trends in Privacy and Security (2022).
- Ulrich Haböck, *Multivariate lookups based on logarithmic derivatives* (LogUp), IACR ePrint 2022/1530 (2022).
- Haochen Sun, Jason Li, Hongyang Zhang, *zkLLM: Zero Knowledge Proofs for Large Language Models*, ACM CCS 2024 (arXiv:2404.16109).
- Lagrange Labs, *DeepProve: Scalable Zero-Knowledge Proofs for ML Inference* (2025).
- Jack Ong et al. (Prime Intellect), *TOPLOC: A Locality Sensitive Hashing Scheme for Trustless Verifiable Inference* (arXiv:2501.16007, 2025).
- Guangxuan Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, ICML 2023 (arXiv:2211.10438).
- Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM), SOSP 2023.

## License

MIT

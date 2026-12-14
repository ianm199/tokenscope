# TokenScope Roadmap

## Shipped & Sound Today (v0.1 — Deterministic Exact-INT8 Replay Auditing)
- [x] **Associative exact-`INT8` engine (`tokenscope/quant_engine.py`):** `0`-bit parity between KV-cache decode and single-pass causal-prefill replay on `Qwen2.5-1.5B` and `Qwen2.5-7B`; full parameter `model_digest` hashing weights, `Q22` scales, biases, `RMSNorm` gains, `RoPE` tables, and canonical LUTs.
- [x] **Real WikiText-2 quality up to 1,024 tokens:** `Qwen2.5-7B` `6.164` vs. `5.742` `BF16` at 1,024 tokens; `Qwen2.5-1.5B` `7.587` vs. `6.830` `BF16`.
- [x] **Deterministic `T > 0` + `top_p` integer sampling:** Verified `0`-bit reproducible and distinct from greedy decode (`golden_v1.json`).
- [x] **Zero-soundness-error replay auditor (`tokenscope/replay_auditor.py`):** Catches `8/8` live attacks (`INT4`, real `Qwen2.5-0.5B` swap, real 1-step SGD LoRA, 1-bit `L17` tamper, `L5` bias edit, zeroed `final_ln_gamma`, last-token forgery, and seeded `T=0.7, top_p=0.9` forgery) in `~197–234 ms` with `0%` provider proving overhead.
- [x] **Parser & wire hardening (`proof_format.py`, `crates/tokenscope-core`):** Rejects non-canonical `>= P` field elements, duplicate JSON header keys, invalid layer counts, duplicate sparse LogUp indices, and zero denominators; documents known `TS01` all-zero forgery openly in unit tests.

## v0.2 — Serving Speed & Real vLLM Runtime Integration
- [ ] **C++ / `CUDAGraph`-compatible decode kernels (`torch.ops.tokenscope.*`):** Move the eager Python/CuPy `__dp4a` GEMV wrapper into a C++ extension so `M=1` exact-`INT8` decode runs at full hardware memory bandwidth.
- [ ] **End-to-end `vLLM` integration:** Support vLLM's merged QKV/gate-up `weight_loader`, propagate `Q14 int32` activations through `RMSNorm`/`RoPE`/`SiLU`/`PagedAttention`, and run a live `vllm serve` continuous-batching equivalence test.
- [ ] **14-bit attention weights (`p_hi, p_lo`):** Optional higher-precision exact integer softmax for ultra-long contexts (`4k–32k` tokens).

## v0.3 — Composed Batched GKR Proof System (`TS02`)
Only economically useful where batched cryptographic verification beats deterministic replay (e.g., folding 64–256 audited turns in one weight pass, or verifying without holding weights):
- [ ] **Full backward GKR activation wiring:** Compose every linear Sumcheck's `fu` backward through `quantize_act`, `RMSNorm`, `RoPE`, `SiLU`, and `Attention` to `embed_q14[seq]` and bind LogUp input/output columns via LogUp-GKR (Papini & Haböck 2023).
- [ ] **Explicit `gen_tokens` logit binding:** Enforce `logits[g, gen_tokens[g]] == claimed_max_logits[g]` with strict tie-breaking.
- [ ] **Full parameter constraints & $\mathbb{F}_{p^2}$ Fiat–Shamir challenges:** Constrain biases, `mult_w`, `RMSNorm` gains, and `RoPE` inside the circuit; absorb all LogUp histograms before squeezing challenges; lift challenges to $\mathbb{F}_{(2^{61}-1)^2}$ for $>90$-bit non-interactive soundness under Fiat–Shamir.
- [ ] **Direct `rhi` range lookup (`[0..63]`):** Replace `rhi * 1024` over the field with a direct 6-bit range check.
- [ ] **Rust `safetensors` weight opening & `wasm32` target:** Allow CPU/browser verifiers to open public weights directly.

# TokenScope Roadmap — From Prototype to Production Library

## P0 — Cryptographic Soundness Hardening (Full Malicious-Prover GKR)
- [ ] **Real 16-bit limb LogUp range proofs:** Replace `bad_rem_count == 0` and `neg_cnt == 0` scalar counters with `val = hi * 65536 + lo` (`hi, lo in [0, 65535]`) LogUp range checks so a custom malicious prover cannot forge zero counts.
- [ ] **Unified MatMul → Scale-Bind evaluation point:** Bind `Y_i32(r_row, r_col)` directly into `y_i32 * step_x * mult_w` via a degree-3 sumcheck reducing to `Y_q14(r_row, r_col)`.
- [ ] **Backward GKR activation chaining (`fu` wiring):** Reduce each projection's `fu = X_i8(r_row, r_k)` backward through `quantize_act` → `RMSNorm` / `SiLU` / `RoPE` / `Attention` → previous layer `Y_q14` → public `embed_tokens[seq]`.
- [ ] **LogUp-GKR input/output wiring:** Bind lookup `(x_i, y_i)` pairs directly to circuit activation multilinear evaluations.
- [ ] **Deterministic `T > 0` sampling spec:** Counter-based PRNG (`Philox`/`ChaCha20` keyed by `client_seed`) + exact integer CDF lookup over quantized softmax probabilities.

## P1 — First-Class Out-of-Tree vLLM Plugin (Zero Fork)
- [ ] **`vllm.general_plugins` entry point:** Package `pip install tokenscope` so `vllm serve <model> --quantization tokenscope_int8` registers cleanly with zero vLLM fork maintenance.
- [ ] **Fused CUTLASS `W8A8` + `Q22` epilogue (`torch.ops.tokenscope.*`):** Replace eager PyTorch padding/epilogue ops with a fused CUDA extension compatible with vLLM PagedAttention and `CUDAGraphs` (`60–120+ tok/s` decode).
- [ ] **OpenAI middleware + `/v1/audit/prove` sidecar:** Mount completion ring buffer (`60 s` TTL, `<5 MB` RAM), emit `X-TokenScope-Digest` / `X-TokenScope-Request-Id` headers, and serve out-of-band post-hoc proofs on a dedicated audit stream or worker GPU.
- [ ] **Live vLLM integration test:** Run real `vllm serve Qwen/Qwen2.5-1.5B-Instruct --quantization tokenscope_int8` under continuous batching (`B=1..16`), verify `0`-bit equivalence vs single-pass replay, and pass the 5-cheat suite.

## P2 — Core Architecture, Spec & Speed
- [ ] **Frozen `SPEC.md` + Golden Conformance Vectors (`vectors/`):** Canonical rounding, `Q14`/`Q22` shifts, `65,536`-entry LUT digests, and `TS01` binary framing verified across CUDA, Rust CPU, and WebGPU.
- [ ] **GPU-native `eq_table` generation:** Move multilinear `eq(r)` construction from CPU NumPy onto GPU (cuts `7B` verification from `847 ms` to `~60 ms` and proving from `1.75 s` to `~500 ms`).
- [ ] **SmoothQuant offline channel scales:** Store public channel migration scales `s_c` alongside `mult_w_q22` to keep `1.5B` PPL drift `<0.2` with zero decode cost.
- [ ] **Rust `tokenscope-core` (`CLI` + `PyO3` + `WASM`):** Zero-dependency parser, `SHA-256`/`BLAKE3` transcript, native `tokenscope verify` binary, PyPI wheel, and browser/edge WASM verifier.

## P3 — Distribution & Public Citations
- [ ] **Static `$0` WebGPU deployment:** Host `135 MB` quantized `SmolLM2-135M` on Hugging Face Hub and deploy `webgpu/` on GitHub Pages with `?modelBase=` streaming + fallback demo video for non-WebGPU browsers.
- [ ] **Full literature grounding:** Cite Thaler (2022) Sumcheck, Haböck (2022) LogUp, `zkLLM` (Sun et al., CCS 2024), `DeepProve`, `TOPLOC` (2025), `SmoothQuant` (Xiao et al., ICML 2023), and vLLM CUTLASS `W8A8`.

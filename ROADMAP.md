# TokenScope Roadmap — Hardening Status (`TS01` → `TS02`)

## P0 — Cryptographic Soundness Hardening
- [x] **Real 16-bit limb LogUp range proofs (`TS01`):** Eliminated `bad_rem_count` and `neg_cnt` scalar flags; all `197` Scale-Bind remainders and `151,936`-vocab `argmax` gaps decompose into `16`-bit limbs proven via global `range_u16` LogUp.
- [x] **Unified MatMul → Scale-Bind evaluation point (`TS01`):** Scale-Bind evaluates at the exact Sumcheck `(r_row, r_col)` point and checks `num_eval == q_eval * 2^22 + rhi_eval * 65536 + rlo_eval mod P`.
- [x] **Unbroken 28-layer residual wiring chain (`TS01`):** Shared `(r_ws, r_wd)` chains `embed_eval == L0.res_in_eval` and `L{l}.res_out_eval == L{l+1}.res_in_eval` across all 28 layers.
- [x] **Deterministic `T > 0` sampling (`TS01`):** Implemented `sample_deterministic_i32` (`SHA-256` counter PRNG + exact `exp_q14` integer CDF), verified `0`-bit reproducible at `T = 0.7`.
- [ ] **Full backward GKR activation wiring (`TS02`):** Reduce each projection's `fu = X_i8(r_row, r_k)` backward through `quantize_act` → `RMSNorm` / `SiLU` / `RoPE` / `Attention` and wire LogUp `(x_i, y_i)` directly to circuit multilinear evaluations.

## P1 — Out-of-Tree vLLM Plugin (Zero Fork)
- [x] **`vllm.general_plugins` entry point:** Registered `tokenscope_int8` in `pyproject.toml` and `tokenscope/vllm_plugin.py` (`TokenScopeInt8Config`, `TokenScopeLinearMethod`, `TokenScopeRequestRingBuffer`, `TokenScopeAuditSidecar`, `mount_fastapi_audit_route`).
- [x] **Fused `__dp4a` exact-`INT8` GEMV + `Q22` epilogue:** Verified `0`-bit identical to `torch._int_mm` on `Qwen2.5-1.5B` and `7B`; verified `0`-bit continuous batching `B=1..16`.
- [ ] **C++/PyTorch custom op (`torch.ops.tokenscope.*`) for CUDA Graphs:** Move the eager Python/CuPy launch wrapper into a C++ extension so `M=1` decode runs at full hardware memory bandwidth inside vLLM `CUDAGraphs`.

## P2 — Core Architecture, Spec & Speed
- [x] **Frozen `docs/SPEC.md` + Golden Conformance Vectors (`vectors/golden_v1.json`):** Canonical rounding, `Q14`/`Q22` shifts, frozen LUT SHA-256 digests, and zero-zlib `TS01` binary framing verified bit-exact across CUDA and Rust.
- [x] **GPU-native `eq_table` generation (`build_eq_gpu`):** Cut `Qwen2.5-7B` verification from `846.7 ms` to **`221.6 ms`** (`3.8x` faster) and proving from `2.03 s` to **`995.7 ms`** (`2.0x` faster).
- [x] **Pure-Rust zero-dependency verifier (`crates/tokenscope-core`):** Zero external crates; verifies real L4 `honest_1.5b.proof` in **`7.31 ms`** and catches `cheat_last_token_1.5b.proof` in **`8.04 ms`**.
- [ ] **Paired `RMSNorm`-absorbed SmoothQuant + Rust `safetensors` weight-fold / WASM build:** Fold `1/s` into `RMSNorm` weights (our L4 test confirmed weight-only smoothing without `RMSNorm` absorption hurts PPL) and add optional `safetensors` mmap weight opening + `wasm32` target to `tokenscope-core`.

## P3 — Distribution & Citations
- [x] **Full literature grounding:** Cited Thaler (2022), Haböck (2022), `zkLLM`, `DeepProve`, `TOPLOC`, `SmoothQuant`, and vLLM in `docs/SPEC.md` and `README.md`.
- [x] **Non-WebGPU fallback banner & `?modelBase=` static streaming:** Ready in `webgpu/index.html` and `webgpu/engine.js`.
- [ ] **Publish `SmolLM2-135M` quantized weights to Hugging Face Hub + GitHub Pages deploy.**

# TokenScope Roadmap

## Primary North Star — Real Attached-Proof Demo (`TS03` on `SmolLM2-135M-Instruct`)

**Target User Experience:** A GPU server runs a real English-speaking open model (**`SmolLM2-135M-Instruct`**, 30 layers, `135M` parameters; then **`Qwen2.5-0.5B-Instruct`**) and attaches a **~1–3 MB cryptographic proof** (generated in seconds on one GPU). Any browser tab—with **zero GPU and zero downloaded model weights**—verifies the proof in **under 100 ms** in Rust WebAssembly against a pinned 32-byte public weight commitment root, catching `INT4` downgrades, 1-bit deep weight edits, model swaps, and forged output tokens mathematically.

---

### Shipped Baseline (`v0.2.0`)
- [x] **Deterministic Exact-`INT8` CUDA Engine & Replay (`7B` scale):** 9 fused NVRTC/CuPy kernels (`0`-bit parity with pure-integer CPU reference), `0`-bit cross-GPU parity (`NVIDIA L4 SM 8.9 == T4 SM 7.5` across `7.9M` logits), `114–1,777 tok/s` (`1.5B`) and `31.6–340.5 tok/s` (`7B`) offline batched decode, `17.7–42.9 ms` (`S=64`) replay, and live single-sequence `vLLM 0.35.0` integration.
- [x] **Audited Composed Reference Proof (`TS02`, 2-layer toy):** End-to-end GKR + Sumcheck + 2-phase LogUp-PIOP + rate-$1/8$ Ligero PCS (`t=128` fixed queries, $\ge 106$ provable unique-decoding bits under BCIKS20) verified in `21.7 ms` native Rust and `33.6 ms` `243 KB` browser WASM on a 2-layer `D=16, V=32, S=4` Transformer (`1,269 KB` bundle including weights; `33.9 s` Python CPU prover).

---

### Milestone 1 (`TS03-M1`) — BaseFold Polylog PCS & Pre-Committed Public Weights
*Solves the linear-in-weights verifier wall (`7.26 GB` / `155 MB` bundled weights), `O(sqrt(N))` Ligero proof bloat, and `O(K · N)` K-to-1 batching.*
- [x] **Local-slice `eq` scattering (`O(N)` K-to-1 batching):** Accumulate each claim's local slice `eq` table onto `[offset : offset + len]` (`tokenscope/ts02_pcs.py`: `TS02` 2-layer CPU prove cut `33.91 s -> 11.82 s` with bit-exact vector parity).
- [x] **BaseFold / FRI-Sumcheck PCS over `M61` base field + $\mathbb{F}_{p^2}$ challenges:** Implemented rate-$1/8$ BaseFold (`tokenscope/ts03_basefold.py`, fixed `t=128` queries, 8-to-1 coset grouping, deduplicated SHA-256 Merkle multi-proofs, `M61` base witness).
- [x] **Offline Pre-Committed Public Weight Root (`32 bytes`):** Implemented `PublicWeightCommitment` (`tokenscope/ts03_weights.py`) pinning arch + BaseFold weight root into a canonical 32-byte `model_weight_digest`; `TS03B` bundles carry **0 bytes of bundled weights**.
- [x] **Rust/WASM `TS03` verifier:** Implemented zero-dependency `crates/tokenscope-core/src/{basefold.rs,ts03.rs}` (`wasm32` + CLI `--expected-digest`).
- **Exit Gate (Verified):** 2-layer reference bundle dropped from `1,269.1 KB` (`TS02B`) to **`443.85 KB`** (`TS03B`, `2.86×` smaller; `op_inv` accounts for `~157 KB` until M2's GKR-LogUp removes `W_inv`) with **0 bytes of bundled weights**, verified in **`21.45 ms`** native Rust and **`33.09 ms`** in `439 KB` WebAssembly against the pinned 32-byte weight digest, rejecting **22/22 dual (Python + Rust) + 3/3 binary adversarial attacks** (`9/9` Cargo release tests pass).

---

### Milestone 2 (`TS03-M2`) — Witness Compression & Real-Model Completeness
*Cuts `SmolLM2-135M` witness footprint to `1.00 GiB` (`30L S=16`, `0.25 GiB` `4L S=16`) and achieves 100% completeness on real trained activations.*
- [x] **GKR-LogUp (eliminate `W_inv` PCS commitment):** Implemented depth-$\log N$ projective rational-sum binary tree (`tokenscope/ts03_gkr_logup.py`, `crates/tokenscope-core/src/ts03.rs`, GPU kernel in `tokenscope/ts03_cuda_pcs.py`: `0.33 s` for `2^24`, `0.92 s` for `2^26` on L4), completely deleting `W_inv` and `op_inv`.
- [x] **Virtual range-check complements & general GQA:** Deleted all `_c` slices via virtual 4th GKR-LogUp tree `gkr:u16c` over `B[i] - U16_POOL[i]` (`tokenscope/ts03_layout.py`, `eval_u16_bounds_mle`), and generalized attention QK/PV/scale-bind Sumchecks to arbitrary non-power-of-two GQA ratios (`gqa = 3, 6, 7`, including `SmolLM2-135M` `H=9, H_kv=3`).
- [x] **Runtime-exact clamping gadgets, real-model bounds & arbitrary `S`:** Added boolean `exp_diff = min(mask*(max_s - score), 65535)` clamping gadget (`ed_clamped`, `ed_ov_lo/hi`), widened real-model bounds (`|h_q12| < 2^30`, `|H| < 2^30`, 2-limb `step_m1`/`qrem_p`/`qrem_m`), and supported arbitrary non-power-of-two `2 <= S <= rope_max_pos`.
- **Exit Gate (Verified):** Proved real **4-layer truncated `SmolLM2-135M-Instruct`** (`D=576, D_ffn=1536, H=9, H_kv=3, V=49,152, S=16`) on real trained weights and real English tokens (`vectors/honest_smollm2_4l.ts03b`, `1,069.9 KB`, **0 bytes of bundled weights**, `5,009` witness + `99` weight claims) on 1× L4 GPU (`1.76 s` commit, `0.96 s` 4× GKR-LogUp, `1.25 s` witness open), verified in **`44.64 ms`** native Rust and **`79.32 ms`** in `457 KB` WebAssembly against the pinned 32-byte weight digest (`25/25` dual Python+Rust attacks + `3/3` binary attacks + `3/3` honest regimes + `9/9` Cargo tests pass).

---

### Milestone 3 (`TS03-M3`) — CUDA GPU Prover for Full 30-Layer `SmolLM2-135M-Instruct`
*Moves `TS03` proving from Python CPU to NVIDIA GPU so full 30-layer `SmolLM2-135M-Instruct` (`134.5M` params) proves end-to-end on 1× 23 GiB L4 GPU and verifies in browser WebAssembly with zero downloaded weights.*
- [x] **CUDA `M61`/`F_{p^2}` prover kernels (`tokenscope/ts03_cuda_pcs.py`, `tokenscope/ts03_cuda_sumcheck.py`):** 5-NTT conjugate-symmetric coset-streamed rate-1/8 RS encoder with 512 KB L2-cached factored twiddles (`8×` lower VRAM, `37.5%` fewer NTTs), GPU SHA-256 coset Merkle tree with sequential 8-residue GPU interleaving, GPU GKR-LogUp tree (`0.92 s` for `2^26` on L4), and CUDA matmul / degree-4 scale-bind / degree-3 bilinear Sumcheck accelerators.
- [x] **Full 30-layer `SmolLM2-135M-Instruct` offline weight commitment:** Pre-committed all `134,515,008` exact-`INT8` parameters (`2^29` `M61` arena = `4.29B` RS codeword points) once on 1× L4 GPU (`123.45 s`) to canonical 32-byte digest `8729e7b6316047e91a1610132a56962c935dfc785e6deb47dc115de4182ec926`.
- [x] **64-bit-safe `wasm32` BaseFold verifier (`crates/tokenscope-core/src/{basefold.rs,fp2.rs}`):** Fixed 32-bit `usize` codeword overflow at `2^32` RS length (`N = 2^29`), hoisted per-layer inverse roots of unity, and eliminated per-claim heap allocations across `37,342` claims.
- **Exit Gate (Verified):** Proved real 12-token English completion (`"The capital of France is"` -> `" Paris.\n\nThe capital of France is Paris.\n"`, `S=16`) from full 30-layer **`SmolLM2-135M-Instruct`** on 1× L4 GPU (`vectors/honest_smollm2_30l.ts03b`, **`2.38 MiB` (`2,496,739 B`)**, **0 bytes of bundled weights**, `36,724` witness + `619` weight claims = `37,343` total including embedded `eval_fp`), verified in **`194.93 ms`** native Rust and **`297.7 ms`** warm in `472 KB` WebAssembly against the pinned 32-byte digest (`t=128` rate-1/8 queries: `~106`-bit query soundness, `~85`-bit BCIKS20 fold-phase soundness at `N=2^29` over `F_{p^2}`), rejecting wrong-digest/model-swap, 1-bit bundle flip, forged word (`"Paris"` mutation), live 1-bit `L17` (`down_proj_w[0,351] ^= 1`, changing `344,051/786,432` logits), and live `INT4` downgrade (`" the Latin Kingdom of France.\nsystem\n"`).

---

### Milestone 4 (`TS03-M4`) — Commit-and-Prove Receipts, Browser Demo & Audits
*Turns Milestone 3 into an economically deployable commit-and-prove protocol and self-evident public demo, hardened before release.*
- [x] **Commit-and-prove signed receipts (`eval_fp` + Ed25519):** Implemented `tokenscope/ts03_receipt.py` signing `256`-byte RFC 8032 Ed25519 receipts over `eval_fp = MLE(logits_q14)(r_fp)` (verified bit-exact against RFC 8032 Section 7.1 Test Vector #1, rejecting small-order keys/nonces and integer/JSON malleability), embedded `lm_head:y_q14(r_fp) == eval_fp` directly inside every `TS03` proof (returned natively by Rust/WASM), and built a self-contained fraud-proof adjudicator that runs the real `TS03` verifier on the challenger's `.ts03b` bundle.
- [x] **Live Browser Attached-Proof Demo (`webgpu/ts03.html` + GitHub Pages `/ts03/`):** Interactive zero-GPU, zero-weight browser demo verifying full 30-layer `SmolLM2-135M-Instruct` (`2.38 MiB`, `37,343` claims) in `472 KB` Rust WebAssembly against a hardcoded 32-byte weight digest, plus 4 live proof tamper buttons and live browser WebCrypto `Ed25519` receipt verification against WASM's proven `eval_fp` (catching live 1-bit `L17` edits and secret `INT4` downgrades).
- [x] **Gate 2 + Gate 5 Audits:** Completed both an active red-team subagent with executable PoCs and an independent high-effort Fable 5.2 cryptographic audit across the full `TS03` Python + Rust/WASM + `TS03R` stack. Zero breaks in BaseFold, GKR-LogUp, virtual `_c` bounds, or arithmetic gadgets; all critical/high/medium/low integration findings (unconditional autoregressive `seq_tokens`/`gen_tokens` binding, embedded `eval_fp` claim + real verifier inside fraud adjudicator, mandatory digest pinning by default, checked `usize` layout math, strict Ed25519 small-order rejection, and accurate BCIKS20 fold-phase security bounds) fixed and verified (`10/10` Cargo release tests + `29/29` dual Python+Rust attacks + `TS03R` hardening suite + live Chromium CDP checks).

---

### Milestone 5 (`TS03-M5`) — Scale to `Qwen2.5-0.5B` / `1.5B` & Production Replay Track
- [ ] **Scale `TS03` to `Qwen2.5-0.5B-Instruct` (`24L`) and `1.5B` (`28L`):** Reuse the Milestone 3 GPU prover directly on larger models; add batched multi-turn folding (`B=16..32`) to amortize public weight openings.
- [ ] **Production Replay Track (`7B–70B` OpenRouter workloads):** Upgrade deterministic serving from per-channel `INT8` (`+3.65%` PPL) to block-32 `MXINT8` (`E8M0`) + `int64` superaccumulator (`<0.1%` PPL, zero calibration), add continuous-batched `PagedAttention` to `vllm_plugin.py`, and add exact integer `AllReduce` for `TP=2..8` and MoE models.

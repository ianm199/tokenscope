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
*Cuts `SmolLM2-135M` (`S=32`) witness footprint from `16 GB` to `~1.5 GB` and achieves 100% completeness on real trained activations.*
- [ ] **GKR-LogUp (eliminate `W_inv` PCS commitment):** Replace the committed `W_inv` inverse witness arena with a depth-$\log N$ binary-tree GKR rational-sum layer (Papini & Haböck 2023), cutting witness RAM and commitment work in half.
- [ ] **Virtual range-check complements & tight packing:** Evaluate complement bounds (`C - x`) virtually inside LogUp leaves without committing duplicate columns, and remove per-slice power-of-two padding waste (`36%` savings).
- [ ] **Runtime-exact clamping gadgets & arbitrary `S`:** Add boolean clamp indicator gadgets for `exp_diff` (`[0, 65535]`), `silu_idx`, and positive `denom`, plus clean sequence-padding masks for arbitrary non-power-of-two `S`.
- **Exit Gate:** Prove a real **4-layer truncated `SmolLM2-135M-Instruct`** (`D=576, D_ffn=1536, V=49,152, S=16`) on real trained weights and real English tokens with zero clamping assertion failures and `0` bytes of bundled weights, verified in Rust/WASM.

---

### Milestone 3 (`TS03-M3`) — CUDA GPU Prover for Full 30-Layer `SmolLM2-135M-Instruct`
*Moves `TS03` proving from Python CPU to NVIDIA GPU so real 16–32 token English completions prove in seconds.*
- [ ] **CUDA `M61`/`F_{p^2}` prover kernels (`tokenscope/ts03_cuda_prover.py` / CUDA C++):** GPU-accelerated Radix-2 NTT, BaseFold folding, streaming Merkle hashing (SHA-256 / BLAKE3), GKR-LogUp tree, and fused matmul Sumchecks (building on `tokenscope/cuda_m61.py`).
- [ ] **Full 30-layer `SmolLM2-135M-Instruct` offline weight commitment:** Pre-commit all `135M` exact-`INT8` parameters once on GPU to produce the canonical 32-byte `SmolLM2-135M` commitment root.
- **Exit Gate:** Generate a real 16–32 token English completion from full 30-layer **`SmolLM2-135M-Instruct`** on GPU (L4/H100), produce a **~1–3 MB attached `TS03` proof in seconds**, verify it in **`< 100 ms` in Rust/WASM** with 0 bytes of weights, and reject live `INT4`, 1-bit `L17` tamper, model swap, and 1-word output forgery attacks.

---

### Milestone 4 (`TS03-M4`) — Commit-and-Prove Receipts, Browser Demo & Audits
*Turns Milestone 3 into an economically deployable commit-and-prove protocol and self-evident public demo, hardened before release.*
- [ ] **Commit-and-prove signed receipts (`eval_fp` + Ed25519):** At serving time (`< 0.1 ms`, `~200 bytes` per response, `0` stored witness bytes), sign `(model_root, prompt_hash, sampling_seed, output_tokens, eval_fp)` where `eval_fp = MLE(logits_q14)(r_fp)` binds exact bit-level logits and proves as one free claim inside on-demand `TS03` proofs or third-party fraud proofs.
- [ ] **Live Browser Attached-Proof Demo (`webgpu/` + GitHub Pages):** Interactive UI showing real `SmolLM2-135M-Instruct` English completions paired with attached `~1–2 MB` `TS03` proofs (and on-demand challenged receipts) verified live in `< 100 ms` in browser WebAssembly (zero GPU, zero downloaded weights), plus one-click tamper modes (`INT4`, 1-bit `L17`, model swap, edited word).
- [ ] **Gate 2 + Gate 5 Audits:** Active red-team subagent with executable PoCs + independent high-effort Fable 5.2 audit across the entire `TS03` Python, CUDA, and Rust/WASM stack.

---

### Milestone 5 (`TS03-M5`) — Scale to `Qwen2.5-0.5B` / `1.5B` & Production Replay Track
- [ ] **Scale `TS03` to `Qwen2.5-0.5B-Instruct` (`24L`) and `1.5B` (`28L`):** Reuse the Milestone 3 GPU prover directly on larger models; add batched multi-turn folding (`B=16..32`) to amortize public weight openings.
- [ ] **Production Replay Track (`7B–70B` OpenRouter workloads):** Upgrade deterministic serving from per-channel `INT8` (`+3.65%` PPL) to block-32 `MXINT8` (`E8M0`) + `int64` superaccumulator (`<0.1%` PPL, zero calibration), add continuous-batched `PagedAttention` to `vllm_plugin.py`, and add exact integer `AllReduce` for `TP=2..8` and MoE models.

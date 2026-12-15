# TokenScope Protocol Specification (`TS03` + `TS03R` + Deterministic Exact-`INT8` Engine)

Version: `v0.3.0`

This document specifies the four components of TokenScope:
1. **Deterministic Exact-`INT8` Arithmetic** (`quant_engine.py`, `cuda_exact_ops.py`, `cpu_reference.py`)
2. **`TS03` Zero-Weight Proof of Inference** (`ts03_*.py`, `crates/tokenscope-core/src/{basefold.rs,ts03.rs}`)
3. **`TS03R` Commit-and-Prove Signed Receipts & Fraud Adjudication** (`ts03_receipt.py`)
4. **Deterministic Single-Pass Replay Auditing** (`replay_auditor.py`)

---

## 1. Deterministic Exact-`INT8` Arithmetic

Every Transformer forward pass executes in associative fixed-point integer arithmetic so autoregressive KV-cache decode (`B=1..32`), single-pass causal-prefill replay, pure-integer CPU execution, live single-sequence `vLLM 0.35.0`, and distinct GPU microarchitectures (verified `0`-bit identical across NVIDIA Ada Lovelace L4 `SM 8.9` and Turing Tesla T4 `SM 7.5`) produce identical `int32` logits:

- **Residual stream:** Signed `Q14` `int32` (`Q_BITS = 14`, `Q_SCALE = 16384`).
- **Per-token activation quantization (`quantize_act_per_token_q14`):**
  - `amax = max_j |x[i, j]|`, `step_x = max(1, (amax + 126) // 127)`.
  - `half = step_x // 2`; `num = x + half` if `x >= 0` else `x - half`.
  - `x_i8[i, j] = clamp(trunc_div(num, step_x), -127, 127)` (unique round-half-away-from-zero).
- **Per-output-channel offline weight quantization (`quantize_weight_per_channel`):**
  - Executed in canonical CPU IEEE-754 `float64` (eliminating CUDA `float32` reciprocal rounding drift):
  - `amax = clamp(max_k |W[n, k]|, min=1e-7)`, `sc = amax / 127.0`.
  - `W_i8[n, k] = clamp(round(W[n, k] / sc), -127, 127)` (`int8`, range `[-128, 127]`).
  - `mult_w_q22[n] = clamp(round(sc * 2^22), 1, 2^30 - 1)` (`SHIFT_W = 22`).
  - Optional bias: `b_q14[n] = round(b[n] * 2^14)`.
- **Exact linear layer (`M x K` by `N x K`):**
  - `acc_i32[m, n] = sum_k int32(x_i8[m, k]) * int32(W_i8[n, k])` (no `int32` overflow for `K <= 131,072`).
  - `y_q14[m, n] = int32(((int64(acc_i32[m, n]) * step_x[m] * mult_w_q22[n]) + 2^21) >> 22) + b_q14[n]`.
- **14-bit Flash-style $O(S)$ causal integer attention:**
  - `qk_i32[h, sq, sk] = sum_d q_i8[sq, h, d] * k_i8[sk, h // gqa, d]`.
  - `t1 = (qk_i32 * q_step * k_step) >> 16`, `score = (t1 * inv_sqrt_hd_q14) >> 14`.
  - `max_s = max_{sk <= sq} score`, `diff = clamp(max_s - score, 0, 65535)`, `w = exp_q14[diff]`.
  - `denom = max(1, sum_{sk <= sq} w)`, `attn_out = round_half_away(sum_{sk <= sq} w * v_q14 / denom)`.
- **Canonical 40-digit `Decimal` LUTs & RoPE (`canonical_luts.py`):**
  - Generated with zero `libm` dependency (`canonical_luts_ts02.zlib`, `188.8 KB`) and checked against pinned SHA-256 digests in Python and Rust:
    - `inv_rms_q14`: `7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44`
    - `silu_q9`: `a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460`
    - `exp_q14`: `9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475`
    - `id_u16`: `4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7`

---

## 2. `TS03` Zero-Weight Proof of Inference

### 2.1 Field, Transcript & BaseFold PCS (`ts03_basefold.py`, `basefold.rs`)
- **Field:** Prime $p = 2^{61} - 1$ (`M61`) and quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[u]/(u^2 + 1)$ ($|\mathbb{F}_{p^2}| \approx 2^{122}$, exact $2^{62}$-th roots of unity via canonical `ROOT_2_62 = (1649274078120318132, 1985410294053884626)`). Non-canonical elements ($\ge p$ or $< 0$) are rejected everywhere in Python and Rust.
- **Rate-`1/8` BaseFold PCS (Zeilberger–Chen–Fisch, CRYPTO '24):**
  - Base witness arenas live in $\mathbb{F}_p$ (`8 B/elem`) and encode via bit-reversed Radix-2 NTT with `BASEFOLD_BLOWUP = 8`.
  - All $K$ multilinear evaluation claims batch in $O(N)$ via local-slice `eq` scattering and fold via interleaved MSB-first degree-2 Sumcheck directly inside the FRI folding loop.
  - Coset Merkle trees group `8` evaluations per leaf (`BASEFOLD_FOLD_LOG = 3`, leaf hash `TS03-BF-LEAF:` + `u32_le(coset_idx)`, node hash `TS03-BF-NODE:`) with deduplicated bottom-up SHA-256 multi-proofs (`BASEFOLD_MIN_STOP_LOG = 4`).
  - **Fixed query count & BCIKS20 soundness:** `BASEFOLD_NUM_QUERIES = 128` at rate $\rho = 1/8$ gives $\approx 106$-bit query soundness in the unique-decoding regime ($\delta = 7/16$, $-128 \log_2(9/16) = 106.25$ bits) and $\approx 85$-bit provable BCIKS20 fold-phase soundness at $N = 2^{29}$ ($8N = 2^{32}$) over $|\mathbb{F}_{p^2}| = 2^{122}$.
- **Domain-separated Fiat–Shamir transcript:** Initialized with `TOKENSCOPE-TS03-M2-BASEFOLD`, absorbing `computed_digest`, `weight_root`, architecture header, `seq_tokens`, `gen_tokens`, `claimed_max`, and `root_main` before squeezing any challenge.

### 2.2 Offline 32-Byte Public Weight Commitment (`ts03_weights.py`)
- All public weights (`embed_q14`, `cos_q14`, `sin_q14`, every layer's `in_ln_gamma`, `post_ln_gamma`, `{q,k,v,o,gate,up,down}_proj_{w,mw,b}`, `final_ln_gamma`, `lm_head_{w,mw}`) are range-validated before `M61` packing (rejecting out-of-range values rather than wrapping mod $p$), packed into a deterministic power-of-two weight arena `WGT`, and committed once offline via BaseFold to `weight_root` (`32 B`).
- Canonical 32-byte pinned digest:
  `model_weight_digest = SHA256("TS03-WEIGHT-COMMIT:" || arch_32B || weight_root)`
  where `arch_32B = u32_le[n_layers, D, D_ffn, H, H_kv, vocab_size, rope_max_pos, bias_mask]`.
- Every `TS03B` proof bundle contains **0 bytes of model weights**. Both Rust (`verify_ts03_bundle`, CLI, WASM) and Python (`verify_ts03_inference`) **require an explicit pinned `expected_weight_digest` by default** (unpinned verification is rejected with `expected_weight_digest_required`).

### 2.3 Witness Compression: GKR-LogUp & Virtual Upper Bounds (`ts03_gkr_logup.py`, `ts03_layout.py`)
- **Zero inverse witness (`W_inv` eliminated):** Four Papini–Haböck projective rational-sum GKR binary trees (`gkr:u16`, `gkr:u16c`, `gkr:silu`, `gkr:exp`) prove $\sum_x 1/(\beta - (k(x) + \alpha v(x))) = \sum_t M(t)/(\beta - (t + \alpha T[t]))$ with explicit non-zero root-denominator checks (`q_root != 0`).
- **Virtual `_c` complements:** Upper-bound range checks $x \in [0, B_s]$ per witness slice $s$ are proved without storing $B_s - x$ in `MAIN`. Tree `gkr:u16c` opens `U16_POOL` virtually via the closed-form bound multilinear extension `eval_u16_bounds_mle(u16_inner, u16_bounds, pt) - v`, forcing `0` on unused pool padding.

### 2.4 Full Transformer Algebraic Constraints (`ts03_protocol.py`, `ts03.rs`)
- **Header & unconditional autoregression:** Enforces `1 <= n_layers <= 256`, `D >= 2`, `D_ffn >= 2`, `1 <= H <= 128`, `H_kv >= 1`, `vocab >= 2`, `hd >= 2` pow2, `D % H == 0`, `H % H_kv == 0`, `rmp >= 2` pow2, `bias_mask & ~0x7F == 0`, `2 <= S <= rmp`, `S == prompt_len + Sg - 1`, and unconditionally `seq_tokens[prompt_len + i] == gen_tokens[i]` for all `0 <= i < Sg - 1`. All Rust arena layout calculations use checked `usize` arithmetic (`checked_mul`, `checked_add`, `checked_next_power_of_two`).
- **Linear + Scale-Bind with arbitrary `S`:** `Y_i32 = X_i8 @ W^T` + degree-4 Zerocheck for `Q22` requantization with rank-1 valid-row bias binding `b_mat[:S, :]` via `eval_lt_const(r_s, S)` so padded rows `s >= S` stay exact zero.
- **ActQuant (`2D` `(S_p, H_p)` layout):** Enforces `x_i8 in [-127..127]`, `|H| <= 127 * step`, unique round-half-away-from-zero tie-breaking via boolean sign `s_neg`, minimal `step` via `imax`, and 2-limb bounds (`|H| < 2^30`, `step <= 2^24`).
- **RMSNorm, RoPE, General GQA Attention & Clamping:**
  - `RMSNorm`: `4 * h_q12 + r_q12 == res`, degree-3 `sum_sq` Sumcheck, exact boolean-point `inv_rms_q14` lookup check, bounded `normed` and `out_q14`.
  - `RoPE`: Half-swap identity + degree-3 Zerocheck opening pre-committed `cos_q14` and `sin_q14`.
  - `General GQA (H / H_kv = gqa, arbitrary integer)`: Degree-2 grouped QK and PV Sumchecks plus `sc1_kst_kv` KV-head step binding (verified on `SmolLM2-135M` `H=9, H_kv=3, gqa=3`).
  - `Causal Softmax Clamping`: Closed-form $O(\log H + \log S)$ causal mask MLE + boolean clamping gadget (`ed_clamped`, `ed_ov_lo/hi`) proving `exp_diff = min(mask * (max_s - score), 65535)` bit-for-bit identically to runtime clamping, followed by exact division Zerocheck with unique tie-breaking.
- **SwiGLU, Residuals, Strict Argmax & Embedded `eval_fp`:**
  - `gate -> silu_idx` bit-shift link, cross-layer `silu_link`/`exp_link` pool bindings, SwiGLU Zerocheck, residual additions, and strict lowest-ID argmax gap checks.
  - **Embedded `eval_fp` claim:** Derives $r_{\mathrm{fp}} = r_v \parallel r_s$ from `TS02Transcript(b"TOKENSCOPE-TS03-RECEIPT-FP")` over `(computed_digest, prompt_tokens, gen_tokens, (S, V))`, absorbs `eval_fp`, appends `("lm_head:y_q14", r_fp, eval_fp)` into `bf:main`, and outputs the verified `eval_fp` in `Ts03VerifyResult`, CLI JSON, and WASM JSON.

### 2.5 Wire Format (`TS03B`, `ts03_codec.py`)
Little-endian binary bundle starting with magic `b"TS03B\x00\x00\x01"`, containing: 32-byte `arch`, `weight_root` (`32 B`), `model_weight_digest` (`32 B`), token header, `root_main` (`32 B`), embedding/layer/norm/lm_head/argmax/LUT-link transcripts, 4 GKR-LogUp proofs, `eval_fp` (`16 B`), and both BaseFold openings (`op_main`, `op_wgt`). Zero trailing bytes permitted.

---

## 3. `TS03R` Commit-and-Prove Receipts & Fraud Adjudication (`ts03_receipt.py`)

- **Serving payload (`MAGIC_TS03R = b"TS03R\x00\x00\x01"`):** Canonical little-endian bytes `(magic, model_weight_digest_32B, prompt_sha256_32B, prompt_len_u32, gen_len_u32, gen_tokens_i32[], sampling_seed_u64, eval_fp_2xu64, timestamp_ms_u64)` signed with RFC 8032 Ed25519 (`256 B` wire size for 12 generated tokens; interoperable with browser WebCrypto `crypto.subtle.verify("Ed25519", ...)`).
- **Strict verification (`verify_signed_receipt`):** Requires pinned `expected_weight_digest` and `expected_pubkey_hex`; rejects identity and all 8-torsion Ed25519 public keys and nonces (`[8]P == O`); enforces canonical `0 <= sampling_seed, timestamp_ms < 2^64`, `0 <= eval_fp < P`, and exact parity of `prompt_len`, `prompt_sha256`, and `eval_fp_str`.
- **Self-contained fraud adjudicator (`verify_fraud_proof_against_receipt`):** Verifies the signed receipt against pinned digest and provider pubkey, decodes and executes the real `TS03` verifier on the challenger's `.ts03b` bundle against pinned digest and prompt, enforces equal completion lengths `len(rcpt_gen) == len(proof_gen)`, and convicts when greedy `gen_tokens` disagree (`sampling_seed == 0`) or when matching tokens carry `receipt.eval_fp != verified_proof.eval_fp`.

---

## 4. Deterministic Single-Pass Replay Auditing (`replay_auditor.py`)

Given public model `M`, `(prompt_tokens, gen_tokens)`, optional `(client_seed, temp_q10, top_p_q14)`, and optional `(eos_token_id, max_new_tokens, claimed_finish_reason)`:
1. Validate token ranges, EOS termination, and truncation bounds.
2. Execute one parallel causal-prefill pass `M.forward_fused_prefill(prompt_tokens + gen_tokens[:-1], logits_start=len(prompt_tokens) - 1)`.
3. Evaluate deterministic `sample_deterministic_i32` (greedy `argmax` or `SHA-256`-counter integer nucleus sampling) and assert exact equality on every generated token (`0` soundness error, `0%` provider proving work).

---

*Note on archived test fixtures:* Earlier reference formats (`TS02B` Ligero linear-in-weights verifier and `TS01` experimental uncomposed parser) remain in `crates/tokenscope-core/src/{ts02.rs,ts01.rs}` strictly for regression coverage (`test_cpu_suite.py`, `cargo test --release`); `TS01` is rejected by default by `tokenscope-verify`.

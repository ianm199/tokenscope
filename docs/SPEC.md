# TokenScope Protocol Specification (`TS01`)

Status:
- **Sections 1–3 (Deterministic Exact-INT8 Arithmetic & Single-Pass Replay Auditing):** Sound today (`0` soundness error under exact re-execution on public weights; `0`-bit parity between KV-cache decode and single-pass causal prefill replay).
- **Sections 4–6 (`TS01` Sumcheck / LogUp Binary Format):** **Experimental, uncomposed prototype.** `TS01` checks individual Sumcheck transcripts, public weight openings, residual sums, Scale-Bind limb identities, and LogUp RHS values without backward GKR activation wiring across layers. It is **not sound against a custom malicious prover** (an all-zero witness with valid `fv` passes both verifiers; see `test_known_ts01_uncomposed_all_zero_forgery` in `crates/tokenscope-core/src/ts01.rs`).

---

## 1. Deterministic Exact-INT8 Arithmetic (`tokenscope/quant_engine.py`)

Every transformer forward pass executes in fixed-point integer arithmetic so that autoregressive KV-cache decode and one parallel causal-prefill pass over `seq_tokens = prompt_tokens + gen_tokens[:-1]` produce `0`-bit identical `int32` logits:

- **Residual stream:** `Q14` signed `int32` (`Q_BITS = 14`, `Q_SCALE = 16384`).
- **Activation quantization (per-token row, `quantize_act_per_token_q14`):**
  - `amax = max_j |x[i, j]|`, `step_x = max(1, (amax + 126) // 127)`.
  - `half = step_x // 2`; `num = x + half` if `x >= 0` else `x - half`.
  - `x_i8[i, j] = clamp(trunc_div(num, step_x), -127, 127)`.
- **Weight quantization (per-output-channel, offline public, `quantize_weight_per_channel`):**
  - `amax = clamp(max_k |W[n, k]|, min=1e-7)`, `sc = amax / 127.0`.
  - `W_i8[n, k] = clamp(round(W[n, k] / sc), -127, 127)`.
  - Public `Q22` multiplier (`SHIFT_W = 22`): `mult_w_q22[n] = clamp(round(sc * 2^22), 1, 2^30 - 1)`.
  - Public bias (when present): `b_q14[n] = round(b[n] * 2^14)`.
- **Exact Linear Layer (`M x K` by `N x K`, `exact_linear_q14`):**
  - Integer accumulator: `acc_i32[m, n] = sum_k int32(x_i8[m, k]) * int32(W_i8[n, k])`.
  - Requantization (`Q22` right-shift with half-up bias):
    - `prod[m, n] = int64(acc_i32[m, n]) * int64(step_x[m]) * int64(mult_w_q22[n])`
    - `y_q14[m, n] = int32((prod[m, n] + 2^21) >> 22) + b_q14[n]`.
  - For `M <= 8` and `K % 4 == 0` (non-traced path), a warp-parallel `__dp4a` CUDA kernel computes the exact same `y_q14`. For `M > 8` or traced passes, padded `torch._int_mm` computes `acc_i32` with `0`-bit difference.
- **Canonical 65,536-Entry Public Lookup Tables (`build_public_luts`, `u in [0..65535]`, IEEE-754 `round_ties_even`):**
  - `inv_rms_q14[u] = clamp(rint((1.0 / sqrt(max(u, 1.0) / 16384.0)) * 16384.0), 1, 2^20 - 1)`
    - Frozen SHA-256 (LE `int32`): `7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44`
  - `silu_q9[u] = rint(((u - 32768.0) / 512.0) / (1.0 + exp(-clamp((u - 32768.0) / 512.0, -40.0, 40.0))) * 512.0)`
    - Frozen SHA-256 (LE `int32`): `a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460`
  - `exp_q14[u] = clamp(rint(exp(-(u / 4096.0)) * 16384.0), 0, 16384)`
    - Frozen SHA-256 (LE `int32`): `9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475`
  - `id_u16[u] = u`
    - Frozen SHA-256 (LE `int32`): `4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7`
  - Note: For strict cross-platform portability across libm implementations of `exp`, production verifiers should load serialized table bytes verified against these SHA-256 digests.
- **Full Model Parameter Digest (`model_digest`):**
  - Single running `SHA-256` over: architecture header string (`n_layers, D, D_ffn, H, H_kv, vocab_size, SHIFT_W, rope_theta`), all 4 LUTs, canonical `cos_q14[:min(1024, max_seq_len)]`, `sin_q14[:min(1024, max_seq_len)]`, `embed_q14`, every layer's `in_ln_gamma`, `post_ln_gamma`, `{proj}_w`, `{proj}_mw`, bias presence byte + `{proj}_b`, `final_ln_gamma`, `lm_head_w`, and `lm_head_mw` (independent of runtime `max_seq_len >= 1024`).
  - Vocabulary sizes: `151,936` for `Qwen2.5-1.5B-Instruct`, `152,064` for `Qwen2.5-7B-Instruct`.

---

## 2. Deterministic Token Sampling (`sample_deterministic_i32`)

- **Greedy (`temp_q10 == 0`):** `argmax(logits_row_q14)` (lowest index breaks ties deterministically).
- **Seeded Non-Greedy (`temp_q10 > 0`, `top_p_q14 in (0, 16384]`):**
  1. `diff_q12 = clamp(((max_l - logits_row_q14) * 256) // temp_q10, 0, 65535)`.
  2. `weights = exp_q14[diff_q12]` (`int64`).
  3. If `0 < top_p_q14 < 16384`: stable descending sort of `weights`, keep smallest prefix whose cumulative mass `>= ceil(total * top_p_q14 / 16384)`.
  4. Draw `u64 = u64_le(SHA256(b"TS01-SAMPLE:" || client_seed || u32_le(step_idx))[0..8])`.
  5. Select token at `searchsorted(cumsum(weights), u64 % total_mass, right=True)`.

---

## 3. Sound Deterministic Replay Auditing (`tokenscope/replay_auditor.py`)

Given public model `M`, `(prompt_tokens, gen_tokens)`, and optional `(client_seed, temp_q10, top_p_q14)`:
1. Auditor runs one single parallel causal-prefill pass `M.forward_tokens(prompt_tokens + gen_tokens[:-1])`.
2. For every `g in 0..len(gen_tokens)-1`, auditor evaluates `sample_deterministic_i32` on `logits[len(prompt_tokens) - 1 + g]` and asserts exact equality with `gen_tokens[g]`.
3. **Guarantee:** Zero soundness error (`0`-bit exact re-execution), zero proof generation work on the serving provider, zero proof bytes, and full coverage of weights, scale multipliers, biases, `RMSNorm` gains, `RoPE` tables, LUTs, and token selection.

---

## 4. Experimental `TS01` Field & Fiat-Shamir Transcript (`tokenscope/transcript.py`, `crates/tokenscope-core/src/m61.rs`)

- **Prime Field:** Mersenne-61 prime $p = 2^{61} - 1 = \texttt{0x1fffffffffffffff}$. All serialized field elements must satisfy `v < P` (non-canonical `v >= P` is rejected by both Python and Rust decoders).
- **Running Hasher:** Single `SHA-256` state initialized with `u32_le(len(domain)) || domain`, where `domain = b"TOKENSCOPE-TS01-M61"`.
- **Absorb (`absorb_bytes`):** Updates the running hasher with `b"B" || u32_le(len(label)) || u32_le(len(data)) || label || data` and resets counter `ctr = 0`.
  - `absorb_u64`: packs each value as `u64_le(v % P)` and calls `absorb_bytes`.
  - `absorb_i32`: packs each value as `i32_le(v)` and calls `absorb_bytes`.
- **Squeeze (`squeeze_m61`):** Clones the running hasher, updates the clone with `b"S" || u32_le(len(label)) || u32_le(ctr) || label`, increments `ctr`, reads `val = u64_le(digest[0..8]) & P`, and loops until `1 <= val < P`.

---

## 5. Experimental `TS01` Binary Wire Format (`tokenscope/proof_format.py`, `crates/tokenscope-core/src/ts01.rs`)

All integers are little-endian with zero compression dependencies:
1. Magic `b"TS01"` (4 bytes).
2. `u32` header length + flat UTF-8 JSON object (duplicate keys rejected by both Python and Rust) containing `model_id`, `model_digest`, `n_layers` (`1..=256`), `hidden_size`, `intermediate_size`, `num_heads`, `num_kv_heads`, `vocab_size`, `prompt_len`, `seq_tokens`, `gen_tokens`, `claimed_max_logits`.
3. `u64` `embed_eval` (`< P`).
4. For each layer `0..n_layers-1`:
   - `4 x u64`: `(res_in_eval, o_eval, down_eval, res_out_eval)`.
   - `7 x (Sumcheck, ScaleBind)` in order `(q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)`:
     - `Sumcheck`: `u64 claimed_eval`, `u64 fu`, `u64 fv`, `u16 n_rounds`, followed by `n_rounds x (u64 s0, u64 s1, u64 s2)`.
     - `ScaleBind`: `4 x u64 (num_eval, q_eval, rhi_eval, rlo_eval)`.
   - `3 x Sumcheck`: `(attn_qk, attn_pv_hi, attn_pv_lo)`.
5. `lm_head`: `Sumcheck` + `ScaleBind`.
6. `4 x LogUp` in order `(inv_rms, silu, exp, range_u16)`:
   - `u64 lhs`, `u64 rhs`, `u8 mode`:
     - `mode = 0` (sparse): `u32 count` (`<= 65536`), `count x u16 nz_idx` (no duplicates), `count x u32 nz_cnt`.
     - `mode = 1` (dense): `65536 x u32 counts`.
   - LogUp RHS formula: $\sum_t m_t \cdot (\alpha - (t + \beta \cdot T[t]))^{-1} \bmod p$ (Rust rejects zero denominators explicitly; the experimental CUDA kernel uses Fermat inversion `pow_m61(den, P-2)` which maps `0 -> 0`).
7. `Argmax`: `4 x u64 (logits_eval, max_eval, hi_eval, lo_eval)`.

---

## 6. Known Uncomposed Gaps in Experimental `TS01` (Tracked for `TS02`)

`TS01` is intentionally labeled `experimental_uncomposed` in both verifiers because:
1. Sub-proofs are not yet algebraically composed (`claimed_eval` is not linked to `num_eval`, `q_eval` is not linked to residual/next-layer inputs, `logits_eval` is not linked to `lm_head`, and `LogUp lhs` is not bound to circuit activations), allowing an all-zero proof with valid `fv` to pass.
2. `gen_tokens` is not yet bound via an opening `logits[g, gen_tokens[g]] == claimed_max_logits[g]`.
3. `alpha_rng, beta_rng` for `range_u16` are squeezed before absorbing the `range_u16` multiplicity histogram, and a single 61-bit field requires quadratic extension challenges ($\mathbb{F}_{p^2}$) under Fiat–Shamir.
4. Non-weight parameters (biases, `mult_w`, `RMSNorm` gains, `RoPE` tables) are committed in `model_digest` and verified by deterministic replay, while `TS01` checks only weight matrix openings `W_pub(r_col, r_k)`.
5. On short turns (`S ≈ 52–64`) on an auditor GPU holding public weights, deterministic exact-`INT8` prefill replay (`202.8 ms` at `S=64`, `219.3 ms` at `S=52` on 7B, `0` soundness error, `0` provider proving cost) beats single-turn experimental `TS01` Sumcheck (`227.3 ms` GPU verify + `983.6 ms` prove at `S=52`). At long contexts (`S=1,024`, where unoptimized replay takes `3,996.8 ms`), Sumcheck verification is dominated by the `197` weight folds whose size does not scale with `S`. Full composed GKR (`TS02`) becomes advantageous for long-context turns or when amortizing one weight fold across large audit batches.

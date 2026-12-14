# TokenScope Protocol Specification (`TS02` + Legacy `TS01`)

Status (`v0.2.0`):
- **Sections 1–3 (Deterministic Exact-INT8 Arithmetic, 14-Bit Flash Attention, & Single-Pass Replay Auditing):** Sound (`0` soundness error under exact re-execution on public weights when the independent auditor holds the prompt, canonical tokenizer, chat template, and sampling parameters; `0`-bit parity verified across KV-cache decode `B=1..32`, single-pass causal prefill replay, CUDA kernels vs. pure-integer CPU reference, live single-sequence `vLLM 0.35.0`, and distinct GPU architectures NVIDIA Ada Lovelace L4 `SM 8.9` and Turing Tesla T4 `SM 7.5`).
- **Section 4 (`TS02` Composed $\mathbb{F}_{p^2}$ + Ligero Merkle PCS Reference Protocol & Rust/WASM Verifier):** End-to-end composed proof protocol verified by both Python (`tokenscope/ts02_protocol.py`) and zero-dependency Rust (`crates/tokenscope-core/src/ts02.rs`, zero `unsafe` in verifier core; only 2 raw-pointer FFI `unsafe` blocks in `wasm.rs`). Binds every layer operation (embedding, `RMSNorm`, `ActQuant` with `|H| <= 127 * step` and unique round-half-away-from-zero tie-breaking, `QKV`/`O`/`Gate`/`Up`/`Down`/`lm_head` matmuls + `Q22` Scale-Bind, `RoPE`, 14-bit causal attention with bounded `t1`/`score`/`max_s` and unique tie-breaking, `SwiGLU`, and strict lowest-ID `Argmax`), hashes and opens all bundled public weights, proves all 3 Sound 2-Phase LogUp-PIOPs, and opens both rate-$1/8$ Reed-Solomon Ligero SHA-256 Merkle PCS commitments at fixed protocol constant `t = 128` column queries ($\ge 106$ provable bits under unique-decoding analysis; field-limited at $\approx 122$ bits under Johnson-bound proximity gaps). Currently implemented and benchmarked on a 2-layer synthetic reference Transformer (`D=16, D_ffn=32, H=2, H_kv=1, V=32, S=4`); because the `.ts02b` bundle ships all public weights, verifier work is linear in parameter count.
- **Section 5 (Legacy `TS01` Experimental Uncomposed Prototype):** Retained only for backwards-compatible inspection of archived `v0.1` `.proof` vectors (rejected by default by `tokenscope-verify` unless `--allow-legacy-ts01` is passed); explicitly flagged `experimental_uncomposed` and **not sound against a custom malicious prover**.

---

## 1. Deterministic Exact-INT8 Arithmetic (`tokenscope/quant_engine.py`, `tokenscope/cuda_exact_ops.py`, `tokenscope/cpu_reference.py`)

Every transformer forward pass executes in associative integer arithmetic so autoregressive KV-cache decode (`B=1..32`), single-pass causal prefill replay, live `vLLM` serving, and distinct GPU architectures produce **`0`-bit identical `int32` logits**:

- **Residual stream:** `Q14` signed `int32` (`Q_BITS = 14`, `Q_SCALE = 16384`).
- **Activation quantization (per-token row, `quantize_act_per_token_q14`):**
  - `amax = max_j |x[i, j]|`, `step_x = max(1, (amax + 126) // 127)`.
  - `half = step_x // 2`; `num = x + half` if `x >= 0` else `x - half`.
  - `x_i8[i, j] = clamp(trunc_div(num, step_x), -127, 127)` (unique round-half-away-from-zero).
- **Weight quantization (per-output-channel, canonical offline public, `quantize_weight_per_channel`):**
  - Executed in canonical CPU IEEE-754 `float64` (`double`) to guarantee `0`-bit identical `W_i8` and `mult_w_q22` across CPU, NVIDIA L4 (`SM 8.9`), NVIDIA T4 (`SM 7.5`), and `vLLM` loaders regardless of CUDA `float32` reciprocal optimizations:
  - `amax = clamp(max_k |W[n, k]|, min=1e-7)`, `sc = amax / 127.0`.
  - `W_i8[n, k] = clamp(round(W[n, k] / sc), -127, 127)`.
  - Public `Q22` multiplier (`SHIFT_W = 22`): `mult_w_q22[n] = clamp(round(sc * 2^22), 1, 2^30 - 1)`.
  - Public bias (when present): `b_q14[n] = round(b[n] * 2^14)`.
- **Zero-Runtime-Cost SmoothQuant Folding (`tokenscope/smoothquant.py`):**
  - Migrates activation outliers into adjacent weights offline prior to quantization across `in_norm -> qkv`, `post_norm -> gate/up`, `up -> down`, `final_norm -> lm_head` (untied when needed), and optionally GQA-grouped `v -> o`. Adds `0` runtime operations and commits the folded integer weights directly into `model_digest` (reproducible via `tokenscope-verify-gpu --smoothquant`).
- **Exact Linear Layer (`M x K` by `N x K`):**
  - Integer accumulator: `acc_i32[m, n] = sum_k int32(x_i8[m, k]) * int32(W_i8[n, k])`.
  - Requantization (`Q22` right-shift with half-up bias):
    - `prod[m, n] = int64(acc_i32[m, n]) * int64(step_x[m]) * int64(mult_w_q22[n])`
    - `y_q14[m, n] = int32((prod[m, n] + 2^21) >> 22) + b_q14[n]`.
  - All 9 fused CuPy/NVRTC `__global__` kernels in `tokenscope/cuda_exact_ops.py` are verified `0`-bit identical to pure-integer `cpu_reference.py` (`scripts/run_v02_gpu_verification.py`).
- **Exact 14-Bit Flash-Style `O(S)` Integer Attention (`fused_exact_flash_attn` / `fused_exact_flash_attn_q4`):**
  - `qk_i32[h, sq, sk] = sum_d q_i8[sq, h, d] * k_i8[sk, h//gqa, d]` (exact integer dot product).
  - `t1 = (qk_i32 * q_step * k_step) >> 16`, `score = (t1 * inv_sqrt_hd_q14) >> 14`.
  - `max_s = max_{sk <= sq} score`, `diff = clamp(max_s - score, 0, 65535)`, `w = exp_q14[diff]` (full 14-bit `0..16384` weights).
  - `denom = max(1, sum_{sk <= sq} w)`, `acc_v = sum_{sk <= sq} w * v_q14[sk, h//gqa, d]`.
  - `attn_out = round_half_away(acc_v / denom)` (`int32`).
  - Streams keys/values in `O(1)` shared memory per query (`O(S)` HBM total, zero `O(S^2)` attention matrix materialization), supporting contexts up to `S = 8,192+` on 24 GB GPUs.
- **Canonical 65,536-Entry Public Lookup Tables & Decimal RoPE (`tokenscope/canonical_luts.py`, `tokenscope/data/canonical_luts_ts02.zlib`):**
  - Generated via 40-digit Python `decimal.Decimal` (`ROUND_HALF_EVEN`) with zero `libm` dependency, shipped as a 188.8 KB zlib asset verified on load against pinned SHA-256 digests in both Python and Rust (`crates/tokenscope-core/src/ts02.rs`):
    - `inv_rms_q14`: `7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44`
    - `silu_q9`: `a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460`
    - `exp_q14`: `9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475`
    - `id_u16`: `4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7`
- **Full Model Parameter Digest (`model_digest`):**
  - Single running `SHA-256` over architecture header (`TS02:n_layers:D:D_ffn:H:H_kv:vocab:SHIFT_W:rope_theta`; fixed `rope_theta = 1000000.0` in the `TS02B` wire format), all 4 LUTs, canonical `cos_q14[:min(1024, max_seq_len)]`, `sin_q14[:min(1024, max_seq_len)]`, `embed_q14`, every layer's `in_ln_gamma`, `post_ln_gamma`, `{proj}_w`, `{proj}_mw`, bias presence byte + `{proj}_b`, `final_ln_gamma`, `lm_head_w`, and `lm_head_mw`.

---

## 2. Deterministic Token Sampling (`sample_deterministic_i32`)

- **Greedy (`temp_q10 == 0`):** `argmax(logits_row_q14)` (lowest index breaks ties deterministically).
- **Seeded Non-Greedy (`temp_q10 > 0`, `top_p_q14 in (0, 16384]`):**
  1. Widen logits to `int64` before differencing: `diff_q12 = clamp(((max_l_i64 - logits_i64) * 256) // temp_q10, 0, 65535)`.
  2. `weights = exp_q14[diff_q12]` (`int64`).
  3. If `0 < top_p_q14 < 16384`: stable descending sort of `weights`, keep smallest prefix with cumulative mass `>= ceil(total * top_p_q14 / 16384)`.
  4. Draw `u64 = u64_le(SHA256(b"TS01-SAMPLE:" || client_seed || u32_le(step_idx))[0..8])`.
  5. Select token at `searchsorted(cumsum(weights), u64 % total_mass, right=True)`.

---

## 3. Sound Deterministic Replay Auditing (`tokenscope/replay_auditor.py`)

**Precondition:** The independent auditor holds the public model `M`, the client's raw prompt text, the canonical tokenizer, the chat template, and the requested sampling parameters (`client_seed`, `temp_q10`, `top_p_q14`, `max_new_tokens`, `eos_token_id`), and re-tokenizes the prompt locally before auditing the provider's returned `gen_tokens` and `finish_reason`. (`POST /v1/audit/replay` on `tokenscope/server.py` is strictly a local self-test/debug route.)

Given public model `M`, `(prompt_tokens, gen_tokens)`, optional `(client_seed, temp_q10, top_p_q14)`, and optional `(eos_token_id, max_new_tokens, claimed_finish_reason)`:
1. Validate `claimed_finish_reason in (None, "stop", "length")`, require `max_new_tokens` whenever `claimed_finish_reason == "length"`, validate every prompt and generated token is in `[0, vocab_size)`, and enforce EOS & early-truncation rules (rejecting continued generation past EOS, `finish_reason="stop"` without EOS, `finish_reason="length"` on EOS, and premature truncation `len(gen_tokens) < max_new_tokens` without EOS).
2. Run one parallel causal-prefill pass `M.forward_fused_prefill(prompt_tokens + gen_tokens[:-1], logits_start=len(prompt_tokens) - 1)` (computing `lm_head` only over generated positions in 512-row chunks).
3. For every `g in 0..len(gen_tokens)-1`, evaluate `sample_deterministic_i32` on `gen_logits[g]` and assert exact equality with `gen_tokens[g]`.
4. **Guarantee:** `0` soundness error on token equality, `0%` provider proving work, `0` proof bytes.

---

## 4. Composed `TS02` Reference Protocol (`tokenscope/ts02_*.py`, `crates/tokenscope-core/src/ts02.rs`)

### 4.1 Quadratic Extension Field & Radix-2 NTT (`ts02_field.py`, `fp2.rs`)
- Base prime $p = 2^{61} - 1 \equiv 3 \pmod 4$. Quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[u]/(u^2 + 1)$ gives $|\mathbb{F}_{p^2}| = p^2 \approx 2^{122}$ ($\approx 122$-bit field size for Schwartz–Zippel and Sumcheck rounds).
- Group order $|\mathbb{F}_{p^2}^\times| = (2^{61}-1)^2 - 1 = 2^{62} \cdot (2^{60} - 1)$ supplies exact Radix-2 NTT roots of unity up to $2^{62}$ using canonical primitive $2^{62}$-th root `ROOT_2_62 = (1649274078120318132, 1985410294053884626)`.
- Non-canonical field elements ($\ge p$) are rejected in every deserialized round, final evaluation, direct claim value, and PCS element in both Python and Rust.

### 4.2 Reed-Solomon Ligero SHA-256 Merkle PCS (`ts02_pcs.py`, `fp2.rs`)
- Witness arena of size $N = m \cdot n$ (both powers of 2) is encoded row-wise via rate-$\rho = 1/8$ Radix-2 NTT (`RS_BLOWUP = 8`) and column-hashed into a domain-separated SHA-256 Merkle tree (`TS02-LEAF:` + `u32_le(col_idx)`, `TS02-NODE:`) with strict path depth verification (`len(path) == log2(8 * n)`).
- K-to-1 batching reduces all $K$ multilinear claims $\{(r_k, v_k)\}$ to one evaluation $(r^*, w^*)$ via a degree-2 Sumcheck over $\mathbb{F}_{p^2}$; the verifier independently recomputes $g^* = \sum_k \gamma_k \cdot \text{eq}(r_k, r^*)$ and checks $m \cdot n = \text{expected\_arena\_total}$ and `w_prox`/`w_eval` lengths before allocating buffers.
- **Fixed Query Count & Soundness:** Both Python and Rust enforce the fixed protocol constant `PCS_NUM_QUERIES = 128` (absorbed into the transcript before squeezing column indices) over the Ligero-style rate-$\rho = 1/8$ Reed–Solomon column commitment (Ames et al., CCS '17):
  - **Provable unique-decoding proximity-gap soundness (BCIKS20, FOCS '20):** Up to the unique-decoding radius $\delta = (1 - \rho)/2 = 7/16$, acceptance probability per query is at most $1 - 7/16 = 9/16$, yielding $-128 \log_2(9/16) = 106.25$ provable bits ($\ge 106$ bits).
  - **Johnson-bound proximity-gap soundness (BCIKS20, FOCS '20):** Up to $\delta_J = 1 - \sqrt{\rho} = 1 - 1/\sqrt{8} \approx 0.6464$, the query term is $(1/\sqrt{8})^{128} = 2^{-192}$, so soundness is limited by the $\mathbb{F}_{p^2}$ field size ($\approx 122$ bits minus $\log_2$ of protocol degree and rounds).

### 4.3 Sound 2-Phase LogUp-PIOP (`ts02_sumcheck.py`, `ts02.rs`)
- **Phase 1:** Commit all witness arrays (including `U16_POOL`, `silu_q_*`, `exp_q_*`, and multiplicity histograms `m_u16`, `m_silu`, `m_exp`) in `root_main`, absorb `root_main`, then squeeze $(\alpha, \beta)$ for all three tables.
- **Phase 2:** Commit inverse witness arrays (`hw_*`, `ht_*`) in `root_inv` (rejecting zero denominators explicitly via `ZeroDivisionError`), then prove:
  1. $\sum_x H_w(x) = \sum_t H_t(t)$ via two degree-1 Sumchecks,
  2. $H_w(x) \cdot (\beta - (k(x) + \alpha v(x))) - 1 = 0$ via degree-3 Zerocheck,
  3. $H_t(t) \cdot (\beta - (t + \alpha T[t])) - M(t) = 0$ via degree-3 Zerocheck opening the public table $T$.

### 4.4 Composed Transformer Constraints & Domain Scope
Every intermediate tensor is committed in `W_main` and algebraically linked end-to-end with bounded limbs to preclude `M61` modular wraparound:
- **Header, Sequence Length & Autoregression:** Enforces power-of-two sequence length `2 <= S <= 1024`, `Sg >= 1`, `prompt_len >= 1`, `prompt_len - 1 + Sg <= S`, `0 <= tok < vocab`, `hd >= 2` power-of-2, `gqa` power-of-2, `claimed_max` in `int32`, and `seq_tokens[prompt_len + i] == gen_tokens[i]` for `0 <= i < Sg - 1`.
- **LUT-Domain Scope (vs. Runtime Clamping):** `TS02` proves traces whose attention differences (`max_s - score`), `SiLU` inputs, and positive attention denominators stay inside the unclamped 16-bit LUT domain. The runtime GPU engine clamps extreme outliers outside `[0, 65535]`; proving traces that trigger outlier clamping requires additional clamping gadgets (deferred to `v0.4`).
- **Embedding:** Direct public MLE opening of `embed_q14[seq_tokens]` bound to `res_0`.
- **RMSNorm:** `4 * h_q12 + r_q12 == res` with `r_q12 in [0..3]` and 2-limb `h_q12 in [-2^23, 2^23 - 1]` (guaranteeing `sum_d h_q12^2 < 2^60 < P` for `D <= 16,384`); degree-3 Sumcheck for `sum_sq`; exact $O(S)$ boolean-point `sum_sq -> inv_rms` verification against `inv_rms_q14`; degree-3 Zerochecks for `normed` (range-checked to `[-2^30, 2^30 - 1]` via 2 `U16` limbs) and `out_q14` opening public `gamma_q14`.
- **ActQuant:** `x_i8 in [-127..127]`, `step in [1..32768]`, boolean sign `s_neg in {0,1}` with `sgn = 1 - 2*s_neg` and `abs_h = sgn * H in [0, 2^24)`, `127 * step - abs_h >= 0` (`|H| <= 127 * step`), unique round-half-away-from-zero bounds `step - s_neg + 2*qrem >= 0` and `step - 1 + s_neg - 2*qrem >= 0`, degree-3 Zerocheck `H - qrem == x_i8 * step`, and boolean-point `imax` witness proving minimal `step`.
- **Linear + Scale-Bind:** `Y_i32 = X_i8 @ W_pub^T` opening public `W_pub`; degree-4 Zerocheck for `Q22` requantization opening public `mult_w` and `bias` with `y_q14 in [-2^30, 2^30 - 1]` and `rem in [0, 2^22 - 1]`.
- **RoPE:** Exact half-swap linear relation + degree-3 Zerocheck opening public `cos_q14` and `sin_q14`.
- **14-Bit Causal Attention:** `qaq`/`kaq` ActQuant -> `qk_i32` Sumcheck -> `t1` degree-4 Zerocheck with 2-limb `t1 in [-2^30, 2^30 - 1]` -> `score` linear check with 2-limb `score in [-2^30, 2^30 - 1]` -> zero-allocation $O(\log H + \log S)$ closed-form causal mask MLE `M[h,sq,sk] = 1[h < H and sq < S and sk <= sq]` -> causal `k_argmax <= sq` openings with `max_s in [-2^30, 2^30)` -> `denom` Sumcheck -> `acc_v` Sumcheck -> exact division Zerocheck with sign bit `s_neg_a` and unique round-half-away-from-zero `r_attn` bounds.
- **SwiGLU & Residuals:** Exact `gate -> silu_idx` bit-shift link, cross-pool `silu_link`/`exp_link` bindings (`len == n_layers`), SwiGLU degree-3 Zerocheck, and residual additions `res_l + o_proj == res_mid`, `res_mid + down_proj == res_{l+1}`.
- **Strict Lowest-ID Argmax:** Boolean-point openings `lm_head:y_q14[g0 + i, gen_tokens[i]] == claimed_max[i]` + gap decomposition `claimed_max[i] - logit[g0 + i, v] - 1[v < gen_tokens[i]] in [0, 2^30)`.

### 4.5 Wire Format (`TS02B`, `ts02_codec.py`)
Self-contained little-endian bundle starting with magic `b"TS02B\x00\x00\x01"`, containing all public model parameters followed by the proof transcript and both Ligero PCS openings. Both native Rust (`tokenscope-verify --expected-digest <hex>`) and browser WASM (`ts_verify_ts02_bundle_with_digest`) recompute `model_digest` from the bundled public parameters, check it against the pinned expected digest, and verify all claims.

On the reference 2-layer synthetic Transformer (`D=16, D_ffn=32, H=2, H_kv=1, V=32, S=4`, `vectors/honest_2layer_ts02.ts02b`, generated by `scripts/generate_ts02_vector.py`):
- **Claims verified:** `1,043` main claims + `12` inverse claims (`t = 128` PCS queries).
- **Bundle size:** `1,299,545` B (`1,269.1 KB`) = `13,218` B (`12.9 KB`) public weights + `1,286,327` B (`1,256.2 KB`) proof payload.
- **Timing:** `33.9 s` Python CPU prover; `21.7 ms` native Rust CLI; `33.6 ms` WASM (`243.1 KB` binary).

---

## 5. Legacy Experimental `TS01` Prototype (`prover.py`, `verifier.py`, `ts01.rs`)

Retained solely for historical comparison with archived `v0.1` proofs (`vectors/honest_1.5b.proof`, `vectors/cheat_last_token_1.5b.proof`). `TS01` lacks backward algebraic composition and accepts a crafted all-zero proof (`test_known_ts01_uncomposed_all_zero_forgery`). `tokenscope-verify` rejects legacy `TS01` files by default (exit code `3`) unless `--allow-legacy-ts01` is explicitly supplied. Production deployments MUST use deterministic replay auditing (Section 3) or composed `TS02` (Section 4).

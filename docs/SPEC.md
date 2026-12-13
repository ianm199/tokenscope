# TokenScope Protocol Specification (`TS01`)

Status: Frozen v1 (`TS01`) with golden conformance vectors in [`vectors/golden_v1.json`](../vectors/golden_v1.json).

---

## 1. Field & Fiat-Shamir Transcript

- **Prime Field:** Mersenne-61 prime $p = 2^{61} - 1 = \texttt{0x1fffffffffffffff}$.
- **Signed Integer Embedding:** For $x \in \mathbb{Z}$, $\text{embed}(x) = x \bmod p \in [0, p-1]$. Negative values map to $p - ((-x) \bmod p)$.
- **Transcript Hash:** Domain-separated FIPS 180-4 `SHA-256` (`tokenscope/transcript.py`, `crates/tokenscope-core/src/sha256.rs`).
- **Domain String:** `TOKENSCOPE-TS01-M61`.
- **Absorb:** `state = SHA256(state || b"A" || u32_le(len(label)) || label || u32_le(len(data)) || data)`.
- **Squeeze (`F_{2^61-1}`):** `h = SHA256(state || b"S" || u32_le(len(label)) || label || u32_le(idx))`; take `u64_le(h[0..8]) & ((1 << 61) - 1)` and reject `v == P` (incrementing counter).

---

## 2. Deterministic Exact-INT8 Arithmetic

Every transformer forward pass uses strictly integer arithmetic so that autoregressive KV-cache decode and one parallel causal-prefill replay over `seq_tokens = prompt + gen[:-1]` produce `0`-bit identical `int32` logits:

- **Residual stream:** `Q14` signed `int32` (`1.0 == 16384`).
- **Activation quantization (per-token row):**
  - `amax = max_j |x[i, j]|`, `step_x = max(1, (amax + 126) // 127)`.
  - `x_i8[i, j] = clamp(round_half_away_from_zero(x[i, j] / step_x), -127, 127)`.
- **Weight quantization (per-output-channel, offline public):**
  - `w_max = max_k |W[n, k]|`, `W_i8[n, k] = clamp(round(W[n, k] / (w_max / 127)), -127, 127)`.
  - Public `Q22` multiplier: `mult_w_q22[n] = round((w_max / 127) * 2^22)`.
  - Public bias: `b_q14[n] = round(b[n] * 2^14)`.
- **Exact Linear Layer (`M x K` by `N x K`):**
  - Integer accumulator: `acc_i32[m, n] = sum_k int32(x_i8[m, k]) * int32(W_i8[n, k])`.
  - Fixed-point requantization (`Q22` floor division):
    - `num[m, n] = int64(acc_i32[m, n]) * int64(step_x[m]) * int64(mult_w_q22[n]) + 2^21`
    - `q[m, n] = floor(num[m, n] / 2^22)`
    - `rem[m, n] = num[m, n] - q[m, n] * 2^22`, with `0 <= rem < 2^22`.
    - Output: `Y_q14[m, n] = int32(q[m, n]) + b_q14[n]`.
  - **Kernel parity:** `fused_dp4a_exact_linear_q14` (`__dp4a` warp-parallel GEMV for `M <= 8`) and `exact_linear_q14` (padded `torch._int_mm` Tensor Cores for `M > 8`) compute identical `acc_i32`, `q`, `rem`, and `Y_q14` (`0`-bit diff across `Qwen2.5-1.5B` and `7B`).

---

## 3. Canonical Public Lookup Tables (`65,536` Entries Each)

All rounding uses IEEE-754 `round_ties_even` (`rint` / `f64::round_ties_even` / `np.rint`). Cross-implementation SHA-256 digests (little-endian `int32` bytes) are frozen in `vectors/golden_v1.json` and enforced by unit tests in both Python and Rust (`crates/tokenscope-core`):

| Table | Domain `idx in [0..65535]` | Formula | Frozen SHA-256 (`golden_v1.json`) |
|---|---|---|---|
| `inv_rms_q14` | `m_norm = 1.0 + 3.0 * (idx / 65535.0)` | `rint(16384.0 / sqrt(m_norm))` | `7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44` |
| `silu_q9` | `x = -16.0 + 32.0 * (idx / 65535.0)` | `rint((x / (1 + exp(-x))) * 512.0)` | `a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460` |
| `exp_q14` | `d = -16.0 * (idx / 65535.0)` | `rint(exp(d) * 16384.0)` | `9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475` |
| `id_u16` | `idx` | `idx` | `4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7` |

---

## 4. `TS01` Cryptographic Argument (Zero Trusted Scalar Flags)

Given public `model_digest`, `seq_tokens` (length $S$), `gen_tokens` (length $S_g$), and `claimed_max_logits` (length $S_g$):

1. **Shared Inter-Layer Residual Chain:**
   - Sample a single shared residual point $(r_{ws}, r_{wd})$ once from the transcript.
   - Verifier evaluates `embed_eval = MLE(embed_q14[seq_tokens])(r_ws, r_wd)` against its own public embedding table.
   - For each layer $\ell \in [0, L-1]$:
     - `L[l].res_in_eval == prev_res_out` (starting from `embed_eval`),
     - `(res_in_eval + o_eval + down_eval) mod p == res_out_eval`.
2. **All `197` Linear Projections (`7 * 28 + lm_head`) + `84` Attention Matmuls (`QK`, `PV_hi`, `PV_lo`):**
   - Degree-2 Sumcheck over $F_{2^{61}-1}$ (Thaler 2022) reducing $Y(r_{\text{row}}, r_{\text{col}}) = \sum_k A(r_{\text{row}}, k) \cdot W(r_{\text{col}}, k)$ to $(f_u, f_v)$.
   - For all `197` weight projections, the GPU verifier independently evaluates $W_{\text{pub}}(r_{\text{col}}, r_k)$ against its own public weight matrix and enforces `ver_fv == fv`.
3. **Unified Scale-Bind + 16-Bit Limb `range_u16` LogUp:**
   - At the exact Sumcheck point $(r_{\text{row}}, r_{\text{col}})$, decompose `0 <= rem < 2^22` into two 16-bit limbs:
     - `rlo = rem & 0xffff` (proven $\in [0, 65535]$),
     - `rhi = rem >> 16`, with `rhi_scaled = rhi * 1024` (proven $\in [0, 65535]$, which forces `0 <= rhi <= 63` and hence `0 <= rem < 2^22`).
   - Verifier checks the field identity:
     `num_eval == (q_eval * 2^22 + rhi_eval * 65536 + rlo_eval) mod p`.
   - Every `(rlo, rhi_scaled)` limb across all `197` projections is accumulated into the global `range_u16` LogUp table (`id_u16`).
4. **151,936-Vocab `argmax` Limb Proof (Zero Trusted `neg_cnt` Flag):**
   - For every generated position $g \in [0, S_g-1]$ and vocab index $v \in [0, V-1]$, form `gap[g, v] = claimed_max_logits[g] - logits[g, v]`.
   - Decompose `gap = hi * 65536 + lo` and feed both `hi` and `lo` into the global `range_u16` LogUp table (`id_u16`). Any negative gap wraps in `u32` and fails `range_u16` LogUp (`LHS != RHS`).
   - Verifier directly computes `ver_max_eval = (sum_v eq(r_av, v)) * (sum_g eq(r_ag, g) * claimed_max_logits[g]) mod p`, verifies `ver_max_eval == max_eval`, and verifies `(max_eval - logits_eval) mod p == (hi_eval * 65536 + lo_eval) mod p`.
5. **Four Global LogUp Lookup Arguments (`inv_rms`, `silu`, `exp`, `range_u16`):**
   - Haböck (2022) logarithmic derivative identity over $F_{2^{61}-1}$:
     $$\sum_i \frac{1}{\alpha + x_i + \beta y_i} = \sum_{j \in \text{table}} \frac{m_j}{\alpha + j + \beta T[j]}$$
   - Verifier independently recomputes the RHS from the canonical public table $T$ and the prover's serialized multiplicity histogram $(j, m_j)$ using Montgomery batch inversion.

---

## 5. `TS01` Binary Wire Format (Zero Compression Dependencies)

All multi-byte integers are little-endian:
1. Magic: `b"TS01"` (4 bytes).
2. `u32` header length + UTF-8 JSON header containing `v`, `model_id`, `model_digest`, `n_layers`, `hidden_size`, `intermediate_size`, `num_heads`, `num_kv_heads`, `vocab_size`, `seq_tokens`, `gen_tokens`, `claimed_max_logits`.
3. `u64` `embed_eval`.
4. For each layer `0..n_layers-1`:
   - `4 x u64`: `(res_in_eval, o_eval, down_eval, res_out_eval)`.
   - `7 x (Sumcheck, ScaleBind)` in canonical order `(q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)`.
     - `Sumcheck`: `u64 claimed_eval`, `u16 n_rounds`, `n_rounds x (3 x u64)`, `2 x u64 (fu, fv)`.
     - `ScaleBind`: `4 x u64 (num_eval, q_eval, rhi_eval, rlo_eval)`.
   - `3 x Sumcheck`: `(attn_qk, attn_pv_hi, attn_pv_lo)`.
5. `lm_head`: `Sumcheck` + `ScaleBind`.
6. `4 x LogUp` in order `(inv_rms, silu, exp, range_u16)`:
   - `u64 lhs`, `u64 rhs`, `u8 mode`:
     - `mode = 0` (sparse): `u32 count`, `count x u16 nz_idx`, `count x u32 nz_cnt`.
     - `mode = 1` (dense): `65536 x u32 counts` (zero-copy encoding for high-occupancy `range_u16`).
7. `Argmax`: `4 x u64 (logits_eval, max_eval, hi_eval, lo_eval)`.

No `zlib`, `pickle`, or external codecs are used, enabling zero-dependency verification in Rust (`crates/tokenscope-core`) and WebAssembly.

---

## 6. Deterministic `T > 0` Sampling (`sample_deterministic_i32`)

For non-greedy decoding with temperature $T > 0$, `top_p`, and client-supplied `seed`:
1. Compute exact integer `exp_q14` probabilities from `logits_i32` scaled by `T` using the canonical `exp_q14` LUT.
2. Apply deterministic `top_p` nucleus cutoff on cumulative `int64` mass.
3. Draw `u64` uniform value from `SHA256(b"TOKENSCOPE-SAMPLE-V1" || seed || u64_le(step_idx))`.
4. Map `target = u64_rand % total_mass` via exact integer CDF search (`searchsorted`).

Both prover and verifier reproduce the exact sampled token ID with `0`-bit drift.

---

## 7. Verifier Boundaries & Roadmap

- **GPU Full Verifier (`tokenscope/verifier.py`, `221.6 ms` on `Qwen2.5-7B`):** Verifies the full `TS01` transcript, `embed_eval` against public embeddings, all `197` public weight openings $W_{\text{pub}}(r_{\text{col}}, r_k) == f_v$, all `197` Scale-Binds, `28`-layer residual chain, `151,936`-vocab `argmax` limbs, and all `4` global LogUps.
- **Pure-Rust CPU Verifier (`crates/tokenscope-core`, `7.3 ms` on `Qwen2.5-1.5B`):** Zero external crates; verifies `TS01` wire framing, SHA-256 Fiat-Shamir transcript, all `281` Sumchecks, `28`-layer residual chain, `197` Scale-Binds, `151,936`-vocab `argmax` limbs, and all `4` global LogUp RHS sums against canonical LUTs. Checking the `197` weight openings $W_{\text{pub}}(r_{\text{col}}, r_k)$ requires streaming the `1.5–7.6 GB` public weight files (handled by the GPU verifier or a future `safetensors` mmap pass).
- **Remaining GKR wiring (tracked in `ROADMAP.md`):** Backward activation chaining of Sumcheck `fu` through `RMSNorm`/`SiLU`/`RoPE`/`Attention` and LogUp-GKR input/output multilinear wiring will close custom malicious-prover witness-consistency gaps in `TS02`.

---

## 8. Primary References

1. Justin Thaler, *Proofs, Arguments, and Zero-Knowledge*, Foundations and Trends in Privacy and Security (2022) — Sumcheck & GKR protocols.
2. Ulrich Haböck, *Multivariate lookups based on logarithmic derivatives* (LogUp), IACR ePrint 2022/1530 (2022).
3. Haochen Sun, Jason Li, Hongyang Zhang, *zkLLM: Zero Knowledge Proofs for Large Language Models*, ACM CCS 2024 (arXiv:2404.16109).
4. Lagrange Labs, *DeepProve: Scalable Zero-Knowledge Proofs for ML Inference* (2025).
5. Jack Ong et al. (Prime Intellect), *TOPLOC: A Locality Sensitive Hashing Scheme for Trustless Verifiable Inference* (arXiv:2501.16007, 2025).
6. Guangxuan Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, ICML 2023 (arXiv:2211.10438).
7. Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM), SOSP 2023 — out-of-tree plugin architecture & CUTLASS `W8A8` kernels.

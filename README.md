# TokenScope (`v0.3.0`)

**Zero-Weight Cryptographic Proof of LLM Inference (`TS03`), 256-Byte Commit-and-Prove Receipts (`TS03R`), and Deterministic Exact-`INT8` Execution**

[![Live 30L TS03 Verifier](https://img.shields.io/badge/Live_30L_WASM_Verifier-SmolLM2--135M-0b726b)](https://ianm199.github.io/tokenscope/ts03/)
[![Technical Paper v0.3.0](https://img.shields.io/badge/Paper_v0.3.0-HTML_%26_PDF-186b45)](https://ianm199.github.io/tokenscope/paper/)
[![Protocol Spec](https://img.shields.io/badge/Spec-TS03_%2B_TS03R-186b45)](docs/SPEC.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

When an AI API returns text, a client cannot tell from the output alone whether the server ran the advertised weights, silently quantized to `INT4`, swapped to a smaller checkpoint, or injected covert weight edits. TokenScope solves public-weight inference verification through three composable layers:

1. **Deterministic Exact-`INT8` Execution (`7B` scale):** Associative fixed-point integer CUDA kernels (`Q14` residual stream, 14-bit Flash-style $O(S)$ integer attention, 40-digit `Decimal` canonical LUTs, CPU `float64` weight quantization) produce **`0`-bit identical `int32` logits** across batch sizes `B=1..32`, pure-integer CPU reference, live single-sequence `vLLM 0.35.0`, and distinct NVIDIA GPU architectures (`Ada Lovelace L4 SM 8.9 == Turing T4 SM 7.5` across `7,900,672` logits).
2. **Zero-Weight Cryptographic Proof (`TS03`):** Pre-commits all model weights offline into one 32-byte BaseFold root (`0 bytes` of bundled weights) and proves every Transformer layer over $\mathbb{F}_{(2^{61}-1)^2}$ using rate-`1/8` BaseFold PCS, 4 GKR-LogUp projective rational-sum trees, virtual upper-bound complements, general GQA, and runtime-exact softmax clamping. On full 30-layer **`HuggingFaceTB/SmolLM2-135M-Instruct`** (`134,515,008` parameters), a **`2.38 MiB`** proof verifies all **`37,343` claims** in **`194.9 ms` native Rust** or **`297.7 ms` in `472 KB` browser WebAssembly** with zero GPU and zero downloaded weights.
3. **Commit-and-Prove Signed Receipts (`TS03R`):** Signs a **`256`-byte** RFC 8032 Ed25519 receipt on every serving call binding `eval_fp = MLE(logits_q14)(r_fp)` (`< 1 ms`, `0` stored witness bytes). Every `TS03` proof natively opens `lm_head:y_q14(r_fp) == eval_fp`, letting any third party convict secret `INT4` downgrades or 1-bit deep weight edits on demand.

- **Live 30-Layer Browser Verifier (Zero GPU, Zero Weights):** https://ianm199.github.io/tokenscope/ts03/
- **Technical Paper (`v0.3.0`, HTML / PDF / LaTeX):** https://ianm199.github.io/tokenscope/paper/ · [`paper/tokenscope.pdf`](paper/tokenscope.pdf)
- **Project Homepage:** https://ianm199.github.io/tokenscope/
- **Specs & Roadmap:** [`docs/SPEC.md`](docs/SPEC.md) · [`docs/VLLM_INTEGRATION_SPEC.md`](docs/VLLM_INTEGRATION_SPEC.md) · [`ROADMAP.md`](ROADMAP.md)

---

## Verified Empirical Results (Archived in `vectors/`)

### 1. Zero-Weight `TS03` Proofs & Commit-and-Prove `TS03R` Receipts

| Model & Artifact | Footprint | Prove Time | Verifier Speed (Zero GPU) | Verified Scope |
|---|---|---|---|---|
| **30L `SmolLM2-135M-Instruct`** (`honest_smollm2_30l.ts03b`, `134.5M` params, `S=16`) | **`2.38 MiB`** (`0 B` weights) · `256 B` receipt | `655.6 s` (1× L4; `112.0 s` offline weight commit) | **`194.9 ms`** Rust CLI · **`297.7 ms`** WASM (`472 KB`) | `36,724` witness + `619` weight claims (`37,343` total) against pinned digest `8729e7b6...182ec926` |
| **4L `SmolLM2-135M-Instruct`** (`honest_smollm2_4l.ts03b`, `44.3M` params, `S=16`) | **`1.04 MiB`** (`0 B` weights) | `50.6 s` (1× L4; `45.7 s` offline commit) | **`51.3 ms`** Rust CLI · **`79.3 ms`** WASM | `5,010` witness + `99` weight claims (`GQA 9:3`, real English tokens) |
| **2L Reference Model** (`honest_2layer_ts03.ts03b`, `D=16, V=32, S=4`) | **`361.9 KB`** (`0 B` weights) | `27.6 s` (CPU) | **`18.7 ms`** Rust CLI | `940` witness + `53` weight claims + `29/29` dual Python/Rust attack rejections |
| **Live 30L Fraud Proofs** (`smollm2_30l_receipts_and_attacks.json`) | **`256 B`** wire receipt (`0 B` witness) | `< 1 ms` GPU issue | **`0.40 ms`** WebCrypto Ed25519 | Convicts live 1-bit `L17` flip (`344,051/786,432` logits shifted, identical text) & secret `INT4` downgrade |

### 2. Deterministic Exact-`INT8` Engine, Cross-GPU Parity & Replay (`Qwen2.5-1.5B` & `7B`)

| Benchmark | Measured Ground Truth (NVIDIA L4 & T4) |
|---|---|
| **`Qwen2.5-1.5B-Instruct` Offline Batched Decode** (SmoothQuant `04999f20`) | `114.0` (`B=1`), `714.7` (`B=8`), `1,112.2` (`B=16`), **`1,777.0 tok/s`** (`B=32`) vs. eager PyTorch `BF16` `30.0` (`B=1`) / `234.2 tok/s` (`B=8`); **`0`-bit batch parity** |
| **`Qwen2.5-7B-Instruct` Offline Batched Decode** (SmoothQuant `a614453a`) | `31.6` (`B=1`), `209.5` (`B=8`), **`340.5 tok/s`** (`B=16`) vs. eager PyTorch `BF16` `17.1` (`B=1`) / `127.1 tok/s` (`B=8`); **`0`-bit batch parity** |
| **Single-Pass Causal-Prefill Replay** | **`1.5B`:** `17.7 ms` (`S=64`), `78.0 ms` (`S=512`), `231.3 ms` (`S=1024`), `9.25 s` (`S=8192`) · **`7B`:** `42.9 ms` (`S=64`), `214.5 ms` (`S=512`), `558.7 ms` (`S=1024`), `22.03 s` (`S=8192`) |
| **Cross-GPU Architecture Parity** (`cross_gpu_parity.json`, `1.5B`) | **Ada Lovelace L4 (`SM 8.9`) == Turing Tesla T4 (`SM 7.5`):** `0`-bit identical `model_digest` and `logits_sha256` across all `7,900,672` `int32` logits |
| **Quality (Full 297,984-tok WikiText-2 & 500-Q MMLU)** | **WT-2:** `11.057` vs. `10.707` `BF16` (`+3.26%`, `1.5B`); `8.623` vs. `8.319` `BF16` (`+3.65%`, `7B`) · **MMLU (`7B` `sq_a0.70_novo`):** `351/500` (`70.2%`) vs. `360/500` (`72.0%` `BF16`) |
| **Live `vLLM 0.35.0` Out-of-Tree Plugin** (`vllm_plugin.py`) | `103.89 tok/s` (`max_num_seqs=1`, eager, greedy, `dtype="float32"`), `64/64` tokens matched standalone replay (`33.5–34.3 ms`) |
| **Replay Red-Team & Termination Enforcement** | `21/21` output-altering trials caught (`INT4`, `0.5B` swap, 1-step LoRA, bias edit, zeroed `final_ln_gamma`, greedy & seeded forgery) + `2/2` EOS/truncation cheats caught |

---

## Security Scope & Honest Boundaries

- **Cryptographic soundness:** Rate-`1/8` BaseFold with `t=128` fixed queries delivers `~106`-bit query soundness in the unique-decoding regime and `~85`-bit BCIKS20 fold-phase soundness at `N = 2^29` over `F_{p^2}` (`|F_{p^2}| = 2^122`). Scaling past `N = 2^34` motivates upgrading challenges to `F_{p^3}` (`2^183`).
- **Deterministic engine opt-in & quantization:** Providers must run TokenScope's deterministic integer engine; standard `BF16` GPU servers drift across batch sizes. Per-channel `INT8` adds `+3.3%–3.7%` WikiText-2 perplexity; block-32 `MXINT8` (`<0.1%` perplexity) and continuous-batched `PagedAttention` are queued for Milestone 5.
- **Sovereign compute governance boundaries:** Software proofs certify which exact weights produced a served response. Bounding covert training on sovereign GPUs requires on-die hardware Tensor Core FLOP counters (wall-power meters fail due to a measured `139×` decode-vs-training `J/TFLOP` gap), Prefix-Trie receipt deduplication (closing `500×` prefix KV-cache FLOP inflation), hardware-bound freshness, and RL rollout oversight (measured `62.2%–96.3%` of RL step energy runs inside valid forward passes).

---

## Quickstart

### 1. Verify Full 30-Layer `SmolLM2-135M` Locally (Zero GPU, Zero Weights)

```bash
# Build & run zero-dependency Rust verifier CLI (10/10 release tests include full 30L verification)
cd crates/tokenscope-core
cargo test --release
cargo run --release --bin tokenscope-verify -- \
  ../../vectors/honest_smollm2_30l.ts03b \
  --expected-digest 8729e7b6316047e91a1610132a56962c935dfc785e6deb47dc115de4182ec926 \
  --expected-prompt 504,3575,282,4649,314

# Run 29-attack dual Python+Rust TS03 + TS03R hardening suite
cd ../..
python3 tokenscope/tests/test_ts03_suite.py
```

### 2. Re-Prove Full 30-Layer `SmolLM2-135M` on 1× NVIDIA L4 GPU

```bash
pip install -e ".[cuda]"
python3 scripts/prove_smollm2_l4.py
```

### 3. Deterministic Exact-`INT8` GPU Serving & Replay Auditing

```bash
# OpenAI-compatible exact-INT8 server (B=1 CUDA-Graph decode)
python3 -m tokenscope.server --model Qwen/Qwen2.5-1.5B-Instruct --port 8000

# Out-of-tree vLLM 0.35.0 registration (single-sequence, eager, greedy)
python3 scripts/run_vllm_parity.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| `tokenscope/ts03_basefold.py`, `ts03_gkr_logup.py`, `ts03_layout.py`, `ts03_weights.py` | Rate-`1/8` BaseFold PCS over `M61`/`F_{p^2}`, 4 GKR-LogUp trees, virtual `_c` bounds, offline 32-byte weight commitment |
| `tokenscope/ts03_protocol.py`, `ts03_codec.py`, `ts03_receipt.py` | Full Transformer `TS03` prover/verifier (general GQA, clamping, arbitrary `S`, embedded `eval_fp`), `TS03B` codec, `TS03R` Ed25519 receipts & fraud adjudicator |
| `tokenscope/ts03_cuda_pcs.py`, `ts03_cuda_sumcheck.py` | 1× L4 CUDA prover (5-NTT conjugate-symmetric RS encoding, GPU SHA-256 coset Merkle, GPU GKR-LogUp & Sumchecks) |
| `crates/tokenscope-core/` | Zero-dependency Rust verifier (`basefold.rs`, `ts03.rs`, `fp2.rs`, `wasm.rs`, `main.rs`; `472 KB` `wasm32` build; mandatory digest pinning by default) |
| `tokenscope/quant_engine.py`, `cuda_exact_ops.py`, `vllm_plugin.py`, `replay_auditor.py` | 9 fused exact-`INT8` CUDA kernels, `ExactKVCache`, single-sequence `vLLM` adapter, deterministic replay auditor & HTTP server |
| `webgpu/ts03.html`, `site/`, `paper/`, `docs/` | Live 30-layer browser WASM verifier (`/ts03/`), GitHub Pages homepage, `v0.3.0` paper (HTML/PDF/LaTeX/BibTeX), protocol specs |
| `vectors/` | Archived `honest_smollm2_30l.ts03b` (`2.38 MiB`), `honest_smollm2_4l.ts03b`, `smollm2_30l_receipts_and_attacks.json`, and 7B engine/replay benchmarks |

## License

MIT License — see [`LICENSE`](LICENSE).

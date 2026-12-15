# TokenScope

**Zero-Weight Cryptographic Proof of LLM Inference (`TS03`), Signed Receipts (`TS03R2`), and Deterministic Exact-`INT8` Execution**

[![Live 30L TS03 Verifier](https://img.shields.io/badge/Live_30L_WASM_Verifier-SmolLM2--135M-0b726b)](https://ianm199.github.io/tokenscope/ts03/)
[![Technical Paper v0.3.0](https://img.shields.io/badge/Paper_v0.3.0-HTML_%26_PDF-186b45)](https://ianm199.github.io/tokenscope/paper/)
[![Protocol Spec](https://img.shields.io/badge/Spec-TS03_%2B_TS03R-186b45)](docs/SPEC.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

TokenScope lets a client check a greedy answer against a pinned integer model. The client holds the prompt, decoding contract and provider key. A third party with the public weights can replay the answer. A browser can verify a disputed result from a proof without downloading those weights.

| Path | What it establishes | Tested scope |
|---|---|---|
| Exact INT8 replay | A second execution agrees on the chosen IDs. | Qwen2.5 through 7B. The archived L4 and T4 parity run covers 1.5B. |
| TS03 proof | The committed integer computation agrees with the prompt, greedy choices and fingerprint. | SmolLM2 135M, all 30 layers. The published example checks 12 generated IDs at 16 positions. |
| TS03R2 signed service | The pinned key signed the client nonce, model digest, prompt hash, fixed-length greedy reply and fingerprint. | SmolLM2 135M, 2–64 positions. The separate chat API provides replay data. |

A valid receipt can describe a cached result. A proof can be generated later on different hardware. Neither establishes the device, execution time, physical work, subsequent use of the output or completeness of a provider's logs.

- **Live 30-Layer Browser Verifier (Zero GPU, Zero Weights):** https://ianm199.github.io/tokenscope/ts03/
- **Technical Paper (`v0.3.0`, HTML / PDF / LaTeX):** https://ianm199.github.io/tokenscope/paper/ · [`paper/tokenscope.pdf`](paper/tokenscope.pdf)
- **Project Homepage:** https://ianm199.github.io/tokenscope/
- **Specs & Roadmap:** [`docs/SPEC.md`](docs/SPEC.md) · [`docs/VLLM_INTEGRATION_SPEC.md`](docs/VLLM_INTEGRATION_SPEC.md) · [`ROADMAP.md`](ROADMAP.md)

---

## Reproduce the one-bit experiment

Changing the lowest bit of a single layer 17 weight preserved all 12 greedy token IDs. It changed 344,051 of 786,432 prediction scores. The browser checks a test signature and compares the signed fingerprint against a proof of the original integer model. The CPU replay measures the changed scores and layer outputs.

```sh
node scripts/build_pages.mjs
python3 -m scripts.replay_one_bit ./smol --download
```

Open `_site/ts03/tokenscope.html` for the offline experiment. The Python command runs separately. It checks the pinned checkpoint, each greedy choice and the ten [recorded runs](webgpu/wasm/one-bit.json). The chart includes only positions with identical inputs. The eight edits cover one byte on one prompt. The public demo key lets anyone reproduce the receipts.

### Run your own prompt in the browser

The four built-in examples work immediately. France includes a proof and signed receipts. Japan, the cat and roses are recorded comparisons. A custom sentence runs on the visitor’s device after an optional 195 MB download. The worker generates 12 tokens per model. Prompts can contain up to 53 tokens. The UI clears the France proof when the prompt changes. A proof for a new prompt requires a separate prover run.

```sh
python3 -m scripts.pack_browser ./smol --download
node scripts/test_replay.mjs
node scripts/build_pages.mjs
python3 -m http.server 8000 --bind 127.0.0.1 --directory _site
```

Open [the local walkthrough](http://127.0.0.1:8000/ts03/). Custom prompts require a browser with WebAssembly SIMD, module workers and Web Crypto. The page requests the tokenizer and six weight files only after the visitor chooses to load them. It downloads up to two files at once and saves verified files in the browser cache when storage permits. A reload or retry rechecks the saved files before use. Node 24 can regenerate the three comparison examples with `node scripts/prompt_examples.mjs`.

The replay module uses the same integer tensors as the prover. The build stores the embeddings as signed 16-bit integers after checking that they fit exactly. The old WebGPU playground at `/demo/` uses a different arithmetic path. Rebuild the separate replay module with `bash scripts/build_replay.sh` using Clang and wasm-ld. Set `CC` and `WASM_LD` to override their paths.

## Verified Empirical Results (Archived in `vectors/`)

### 1. Zero-Weight `TS03` Proofs & Commit-and-Prove `TS03R` Receipts

| Model & Artifact | Footprint | Prove Time | Verifier Speed (Zero GPU) | Verified Scope |
|---|---|---|---|---|
| **30L `SmolLM2-135M-Instruct`** (`honest_smollm2_30l.ts03b`, `134.5M` params, `S=16`) | **`2.38 MiB`** (`0 B` weights) · `256 B` receipt | `655.6 s` (1× L4; `112.0 s` offline weight commit) | **`194.9 ms`** Rust CLI · **`297.7 ms`** WASM (`472 KB`) | `36,724` witness + `619` weight claims (`37,343` total) against pinned digest `8729e7b6...182ec926` |
| **4L `SmolLM2-135M-Instruct`** (`honest_smollm2_4l.ts03b`, `44.3M` params, `S=16`) | **`1.04 MiB`** (`0 B` weights) | `50.6 s` (1× L4; `45.7 s` offline commit) | **`51.3 ms`** Rust CLI · **`79.3 ms`** WASM | `5,010` witness + `99` weight claims (`GQA 9:3`, real English tokens) |
| **2L Reference Model** (`honest_2layer_ts03.ts03b`, `D=16, V=32, S=4`) | **`361.9 KB`** (`0 B` weights) | `27.6 s` (CPU) | **`18.7 ms`** Rust CLI | `940` witness + `53` weight claims + `29/29` dual Python/Rust attack rejections |
| **Archived 30L dispute examples** (`smollm2_30l_receipts_and_attacks.json`) | **`256 B`** wire receipt (`0 B` witness) | Legacy Python issuer | **`0.40 ms`** WebCrypto Ed25519 | Detects the example 1-bit `L17` flip (`344,051/786,432` logits shifted, identical text) & secret `INT4` downgrade |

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

## Assurance and limits

- The verifier needs an independently trusted digest and the intended prompt IDs. A public commitment alone does not establish privacy. The 128-query estimate and the folding analysis concern separate protocol components. A composed security bound remains open.
- The proof and serving loaders share the same per-family rounding implementation. The signed endpoint additionally checks each source file and the digest of all packed tensors. The pinned tokenizer defines how to interpret IDs. The signed statement is over IDs.
- The simulated accounting trial credits only independent observations of exclusive device time. The 139× energy ratio uses single-sequence T4 decode. Prefill produced a 1.06× ratio. The 96.3% rollout estimate is a projection. No cluster-wide limit follows from these experiments.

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

### 2. Check a live signed request

Install NumPy and cryptography for CPU mode. Run the following from the repository root. The first command fetches the pinned public checkpoint into a cache and runs a local end-to-end test. It checks the CPU server against the archived proof. The second command tests the separate CLI processes with an ephemeral key and saves their results under `build/live`.

```bash
export TS_MODEL_DIR="$HOME/.cache/tokenscope-audit/12fd25f7"
PYTHONPATH=. python3 scripts/check_ts03_gpu.py cpu --directory "$TS_MODEL_DIR"
bash scripts/check_live.sh
```

For a persistent service, keep a raw 32-byte signing key outside the repository. Distribute its public key to the client independently. Use a fresh key for a test deployment. The published fixture key is public.

```bash
# Provider terminal. Use --device cuda with the CUDA dependencies installed.
python3 -m tokenscope.server --ts03-dir "$TS_MODEL_DIR" --device cpu --signing-key "$KEY_FILE"

# Client terminal. PUBLIC_KEY_HEX is the pinned 64-digit public key.
python3 -m tokenscope.ts03_client --key "$PUBLIC_KEY_HEX" \
  --prompt 504,3575,282,4649,314 --count 12 \
  --proof vectors/honest_smollm2_30l.ts03b > record.json

# Independent CPU replay checks the signed IDs and all rows of the fingerprint.
python3 -m tokenscope.ts03_challenge record.json --directory "$TS_MODEL_DIR" --key "$PUBLIC_KEY_HEX"
```

Omit `--proof` for signature-only verification on a different request. Add `--prove new.ts03b` to the challenge command for fresh GPU proof generation. This can take several minutes and requires sufficient GPU memory, host memory and scratch disk. A fresh proof is optional for the archived Paris request. Paste the request, receipt and pinned public key into the browser verifier to check the same statement.

The wire size includes key and signature. TS03R2 uses 240 + 4G bytes for G generated IDs. Twelve IDs cost 288 bytes. JSON adds transport overhead. In 20 warm T4 requests the issuer took 0.86 ms at p50 and 1.04 ms at p95. The corresponding loopback HTTP times were 39.7 and 66.3 ms. See [raw times](vectors/ts03_t4_timings.json) and [contract](docs/SPEC.md).

### 3. Re-Prove Full 30-Layer `SmolLM2-135M` on 1× NVIDIA L4 GPU

```bash
pip install -e ".[cuda]"
python3 scripts/prove_smollm2_l4.py
```

### 4. Deterministic Exact-`INT8` GPU Serving & Replay Auditing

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

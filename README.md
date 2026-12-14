# TokenScope (`v0.3.0`)

**Zero-Weight Cryptographic Proof of LLM Inference (`TS03`), Commit-and-Prove Signed Receipts (`TS03R`), and Deterministic Exact-`INT8` Replay Auditing**

[![Live Site & Paper](https://img.shields.io/badge/Live_Demo_%26_Paper-GitHub_Pages-0b726b)](https://ianm199.github.io/tokenscope/)
[![Live 30L TS03 Verifier](https://img.shields.io/badge/Live_30L_TS03_WASM_Verifier-SmolLM2--135M-186b45)](https://ianm199.github.io/tokenscope/ts03/)
[![Spec TS02](https://img.shields.io/badge/Spec-TS02-186b45)](docs/SPEC.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

TokenScope pairs an associative exact-`INT8` / `Q14` Transformer engine with **`TS03`**, a zero-weight cryptographic proof-of-inference protocol built on rate-`1/8` BaseFold PCS over `M61`/`F_{p^2}` and 4 GKR-LogUp projective rational-sum trees. A single `2.38 MiB` `.ts03b` bundle (**`0 bytes` of bundled model weights**) proves all **30 layers** (`134,515,008` parameters, `37,343` algebraic claims) of real **`HuggingFaceTB/SmolLM2-135M-Instruct`** inference and verifies in **`194.9 ms` native Rust** or **`297.7 ms` in `472 KB` browser WebAssembly** against one pinned 32-byte offline weight digest. At serving time, **`TS03R`** signs a `256`-byte RFC 8032 Ed25519 receipt binding `eval_fp = MLE(logits_q14)(r_fp)` (embedded natively inside every `TS03` proof) so any third party can convict 1-bit deep weight tampering or `INT4` downgrades on demand.

- **Live 30-Layer Zero-Weight `TS03` Browser Verifier (Zero GPU, Zero Weights):** [https://ianm199.github.io/tokenscope/ts03/](https://ianm199.github.io/tokenscope/ts03/)
- **Live Website & Paper:** [https://ianm199.github.io/tokenscope/](https://ianm199.github.io/tokenscope/)
- **Interactive WebGPU Engine Demo:** [https://ianm199.github.io/tokenscope/demo/](https://ianm199.github.io/tokenscope/demo/)
- **Formal Technical Paper (HTML / PDF / LaTeX):** [https://ianm199.github.io/tokenscope/paper/](https://ianm199.github.io/tokenscope/paper/) · [`paper/tokenscope.pdf`](paper/tokenscope.pdf)
- **Archived 28-Layer Auditor UI:** [https://ianm199.github.io/tokenscope/auditor/](https://ianm199.github.io/tokenscope/auditor/)
- **Roadmap & Specs:** [`ROADMAP.md`](ROADMAP.md) · [`docs/SPEC.md`](docs/SPEC.md) · [`docs/VLLM_INTEGRATION_SPEC.md`](docs/VLLM_INTEGRATION_SPEC.md)

---

## Verified Empirical Results (All Archived in `vectors/`)

### 0. Zero-Weight `TS03` Proofs & Commit-and-Prove `TS03R` Receipts (`SmolLM2-135M-Instruct`)

| Artifact (Archived in `vectors/`) | Measured Ground Truth |
|---|---|
| **Full 30-Layer `SmolLM2-135M-Instruct` (`honest_smollm2_30l.ts03b`, 1× L4 GPU)** | `134,515,008` real params (`D=576, D_ffn=1536, H=9, H_kv=3, V=49,152, S=16`), prompt `"The capital of France is"` -> `" Paris.\n\nThe capital of France is Paris.\n"` (`12` tokens). Offline weight commit (`2^29` `M61` arena): `111.95 s` -> digest `8729e7b6316047e91a1610132a56962c935dfc785e6deb47dc115de4182ec926`. Proof: **`2.38 MiB` (`2,496,739 B`)**, **`0 B` bundled weights**, **`36,724` witness + `619` weight = `37,343` claims**, proved in `655.6 s` on 1× L4, verified in **`194.93 ms` native Rust** and **`297.7 ms` warm in `472 KB` WebAssembly**. |
| **4-Layer Truncated `SmolLM2-135M-Instruct` (`honest_smollm2_4l.ts03b`, 1× L4 GPU)** | `1,069.13 KB`, `0 B` bundled weights, `5,010` witness + `99` weight claims, proved in `50.59 s` on 1× L4, verified in **`51.29 ms` native Rust**. |
| **Commit-and-Prove `TS03R` Signed Receipts (`smollm2_30l_receipts_and_attacks.json`)** | `256 B` RFC 8032 Ed25519 receipt binding `eval_fp = MLE(logits_q14)(r_fp)` (embedded directly inside `TS03`). Live `L17` 1-bit flip (`down_proj_w[0,351] ^= 1`, `344,051/786,432` logits shifted) and live `INT4` downgrade (`" the Latin Kingdom of France.\nsystem\n"`) both **cryptographically convicted** in Python and in live browser WebCrypto Ed25519 against WASM's verified `eval_fp`. |
| **Soundness & Hardening Suites (`test_ts03_suite.py`, `cargo test --release`)** | Rate-`1/8` BaseFold (`t=128` queries: `~106`-bit query soundness in unique-decoding regime, `~85`-bit BCIKS20 fold-phase soundness at `N=2^29` over `F_{p^2}`). **`10/10` Cargo release tests** (including full 30L verification + 128-case parser fuzzing) and **`3/3` honest regimes + `29/29` dual Python+Rust attacks + `3/3` binary attacks + `TS03R` hardening suite** pass after Gate 2 red-team & Gate 5 Fable 5.2 audits. |

### 1. Throughput, Replay Scaling, and Cross-GPU Determinism

| Benchmark (Archived Vector & Config / Digest) | Measured Result |
|---|---|
| **`Qwen2.5-1.5B-Instruct` Decode (`wave1_l4_results.json`, SmoothQuant `04999f20...`, L4)** | `114.0` (`B=1`), `714.7` (`B=8`), `1,112.2` (`B=16`), **`1,777.0 tok/s`** (`B=32`, offline `generate_batch`); **`0`-bit batch invariance** (`B=1..32 == prefill`) vs. eager PyTorch `BF16` `30.0` (`B=1`, `3.79×`) / `234.2 tok/s` (`B=8`, `3.05×`, `v02_redteam_and_parity_l4.json`, 64 tok) |
| **`Qwen2.5-7B-Instruct` Decode (`wave1_l4_results.json`, SmoothQuant `a614453a...`, L4)** | `31.6` (`B=1`), `209.5` (`B=8`), **`340.5 tok/s`** (`B=16`, offline `generate_batch`); **`0`-bit batch invariance** vs. eager PyTorch `BF16` `17.1` (`B=1`, `1.85×`) / `127.1 tok/s` (`B=8`, `1.65×`, 32 tok in `benchmarks_l4.json`) |
| **Single-Pass Sound Replay (`wave1_l4_results.json`, L4)** | **`1.5B`:** `17.7 ms` (`S=64`), `78.0 ms` (`S=512`), `231.3 ms` (`S=1,024`), `2,531.6 ms` (`S=4,096`), `9,253.6 ms` (`S=8,192`) · **`7B`:** `42.9 ms` (`S=64`), `214.5 ms` (`S=512`), `558.7 ms` (`S=1,024`), `6,147.4 ms` (`S=4,096`), `22,031.9 ms` (`S=8,192`) |
| **Cross-GPU Architecture Parity (`cross_gpu_parity.json`, Raw `56f95d1e...`, 1.5B)** | **NVIDIA Ada Lovelace L4 (`SM 8.9`) == NVIDIA Turing Tesla T4 (`SM 7.5`):** `0`-bit identical `model_digest`, `0`-bit identical `logits_sha256` across all `7,900,672` `int32` logits (`52 × 151,936`), and cross-GPU replay `ACCEPTED` |
| **CUDA Kernels vs. CPU Reference (`v02_redteam_and_parity_l4.json`)** | **`0`-bit match** (both prefill and decode) between the 9 fused NVRTC/CuPy CUDA kernels and pure-integer `cpu_reference.py` (`2L, D=128, D_ffn=256, H=2, H_kv=1, V=64, S=8`) |
| **Live `vLLM 0.35.0` Parity (`wave2_vllm_l4.json`, Raw `56f95d1e...`, 1.5B, L4)** | Out-of-tree `vllm.ModelRegistry.register_model` (`max_num_seqs=1`, `enforce_eager=True`, `dtype="float32"`, `generation_config="vllm"`, greedy `temperature=0.0`): `103.89 tok/s` output (`0.62 s`), `64/64` tokens matched standalone replay (`33.45–34.25 ms`) |

*Note on serving batch sizes:* The shipped HTTP server (`tokenscope/server.py`) and vLLM adapter (`tokenscope/vllm_plugin.py`) currently serve `B=1` requests; `B=8..32` throughputs are measured via offline batched `ExactInt8QwenModel.generate_batch`.

### 2. Quality & Adversarial Detection

| Evaluation (Archived Vector & Config) | Result |
|---|---|
| **Full WikiText-2 Test (`297,984` tok, `wave1_l4_results.json`, default SmoothQuant)** | **`1.5B` (`04999f20...`):** `11.057` vs. `10.707` `BF16` (**`+3.26%`**) · **`7B` (`a614453a...`):** `8.623` vs. `8.319` `BF16` (**`+3.65%`**) |
| **MMLU 500-Question Eval (`wave1_7b_quality.json`, `7B` `sq_a0.70_novo`, WT-2 `8.637` / `+3.82%`)** | `BF16` `360/500` (`72.0%`, 95% CI `±3.9 pp`) vs. Exact-`INT8` **`351/500` (`70.2%`, 95% CI `±4.0 pp`)** |
| **`v0.2.0` Multi-Prompt Red-Team Replay (`v02_redteam_and_parity_l4.json`, 3 prompts × 8 attacks, 1.5B Raw `56f95d1e...`)** | **`21/21` caught across all 7 output-altering attacks** (`INT4` L5 `3/3`, real `Qwen2.5-0.5B` swap `3/3`, real 1-step SGD LoRA L10 `3/3`, `L5` bias edit `3/3`, zeroed `final_ln_gamma` `3/3`, last-token forgery `3/3`, seeded `T=0.7/top_p=0.9` forgery `3/3`). Single-LSB edit `4_deep_1bit_l17` (1 bit out of 1.54B weights) was **`0/3` caught by output-token replay** (output-invisible across all 3 prompts; max logit shift `40,700` Q14 on prompt 0 without flipping argmax). |
| **Live 7B Server EOS & Truncation (`wave1_7b_quality.json`)** | Honest EOS stop `ACCEPTED` (`39.79 ms`, `30.87 tok/s`), seeded `T=0.7/top_p=0.9` `ACCEPTED` (`47.55 ms`), `early_truncation` (`16 < 32`) & `claimed_stop_without_eos` `REJECTED` |

### 3. Composed `TS02` Reference Protocol (Small-Model Proof System + Rust/WASM Verifier)

- **Reference Model Dimensions:** `2` layers, `D=16`, `D_ffn=32`, `H=2`, `H_kv=1`, `vocab_size=32`, random weights (`seed=7`), `S=4` (`prompt_len=3`, `gen_tokens=[12, 7]`), reproducible via [`scripts/generate_ts02_vector.py`](scripts/generate_ts02_vector.py) (`vectors/ts02_reference_meta.json`).
- **Cryptographic Architecture:** Composed GKR + Sumcheck + 2-phase LogUp-PIOP over $\mathbb{F}_{(2^{61}-1)^2}$ + rate-$1/8$ Ligero-style Reed-Solomon SHA-256 Merkle PCS (Ames et al., CCS '17; `tokenscope/ts02_protocol.py`, `tokenscope/ts02_pcs.py`, `crates/tokenscope-core/src/{ts02.rs,fp2.rs}`). Fixed protocol constant `t = 128` column queries absorbed into the Fiat-Shamir transcript yields **$\ge 106$ provable bits** under unique-decoding proximity gaps ($\delta = (1-\rho)/2 = 7/16$, BCIKS20 FOCS '20) and **$\approx 122$-bit field-limited soundness** under Johnson-bound proximity gaps (BCIKS20).
- **Bundle Size, Prover Time, and Verifier Speed:** `1,299,545` B (`1,269.1 KB`) total = **`12.9 KB` public weights + `1,256.2 KB` proof payload** (`1,043` main + `12` inverse claims). Python CPU prover takes **`33.9 s`**; zero-dependency Rust verifier (`zero unsafe` in verifier core; `2` raw-pointer FFI blocks in `wasm.rs`) verifies in **`21.7 ms` native CLI** (`--expected-digest`) and **`33.6 ms` in WebAssembly** (`243.1 KB` `.wasm`). Because the `.ts02b` bundle ships all public weights, verifier cost is linear in parameter count.
- **Adversarial Suites:** `20/20` single-field & structural attacks rejected in Python (`tokenscope/tests/test_cpu_suite.py`, including non-pow2 `S=5` rejection and `n_layers=3` completeness); `7` Rust unit tests (`cargo test --release`) verify honest acceptance, digest pinning, 7 distinct bundle-tamper cases, and 200-case parser fuzzing.

---

## Security Scope & Honest Limitations

- **TokenScope-engine providers only:** Bit-exact replay auditing applies only to providers running the TokenScope exact-`INT8` engine. Stock `BF16` vLLM/SGLang endpoints are non-associative across batch sizes and cannot be replay-verified at `0` bits.
- **Independent auditor preconditions:** Sound replay requires an independent auditor holding the public model, the client's raw prompt text, canonical tokenizer, chat template, and requested sampling parameters (`POST /v1/audit/replay` on `server.py` is a local self-test/debug route).
- **Unaudited turns & privacy:** Spot-checking audits a random fraction $r$ of turns (`1 - (1-r)^N`); unaudited turns pass unless caught statistically, and replay auditing reveals prompt and completion tokens to the auditor (zero prompt/output privacy).
- **Output-invisible weight edits:** Output-only replay catches any weight or runtime tamper that flips at least one sampled token on an audited turn. A microscopic edit that never flips a sampled token (such as our `4_deep_1bit_l17` single-LSB test) is not detected by token-only replay and requires cryptographic weight proofs (`TS02`) or logit-hash commitments.
- **Parallel shadow hardware:** No software-only proof or replay protocol prevents a sovereign chip owner from running covert training on idle cycles or parallel GPUs; bounding total physical compute requires hardware metering.

---

## Quickstart

### 1. Zero-GPU Verification (CPU Suite + Native Rust CLI)

```bash
# Run TS03 zero-weight + TS03R receipt suite (29 dual attacks) and TS02 CPU suite
python3 tokenscope/tests/test_ts03_suite.py
python3 tokenscope/tests/test_cpu_suite.py

# Build & run zero-dependency Rust verifier CLI on full 30-layer SmolLM2-135M (0 B bundled weights)
cd crates/tokenscope-core
cargo test --release
cargo run --release --bin tokenscope-verify -- \
  ../../vectors/honest_smollm2_30l.ts03b \
  --expected-digest 8729e7b6316047e91a1610132a56962c935dfc785e6deb47dc115de4182ec926 \
  --expected-prompt 504,3575,282,4649,314
```

### 2. Production GPU Serving & Independent Replay Auditing

```bash
pip install -e ".[cuda]"

# Start exact-INT8 OpenAI-compatible HTTP server (B=1, CUDA-Graph decode, max_tokens capped)
python3 -m tokenscope.server --model Qwen/Qwen2.5-1.5B-Instruct --port 8000

# Independently replay-audit a transcript on an auditor GPU (0 soundness error)
tokenscope-verify-gpu \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --expected-prompt-json "$(python3 -c 'import json; print(json.dumps(json.load(open("vectors/golden_v1.json"))["prompt_tokens"]))')" \
  --expected-gen-json "$(python3 -c 'import json; print(json.dumps(json.load(open("vectors/golden_v1.json"))["gen_tokens"]))')"
```

### 3. Live Out-of-Tree `vLLM 0.35.0` Registration (Single-Sequence, Eager, Greedy)

```python
from vllm import LLM, SamplingParams, ModelRegistry
from tokenscope.vllm_plugin import build_vllm_exact_model_class

ModelRegistry.register_model("Qwen2ForCausalLM", build_vllm_exact_model_class())
llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    dtype="float32",           # preserves exact Q14 int32 logits; weights stay INT8
    max_model_len=1024,        # must be <= 4096
    max_num_seqs=1,            # current single-sequence ExactKVCache adapter
    enforce_eager=True,        # internal TokenScope decode CUDA Graph stays active
    generation_config="vllm",  # disables hidden HF repetition_penalty
)
outputs = llm.generate(["What is 17 * 23?"], SamplingParams(temperature=0.0, max_tokens=32))
```

Reproducible scripts: [`scripts/run_v02_gpu_verification.py`](scripts/run_v02_gpu_verification.py), [`scripts/run_vllm_parity.py`](scripts/run_vllm_parity.py), [`scripts/generate_ts02_vector.py`](scripts/generate_ts02_vector.py).

---

## Repository Layout

| Path | Description |
|---|---|
| `tokenscope/quant_engine.py`, `cuda_exact_ops.py` | 9 fused NVRTC/CuPy kernels, `ExactKVCache`, CUDA-Graph `B=1..32` decode, 14-bit Flash attention, CPU `float64` weight quantization |
| `tokenscope/replay_auditor.py`, `server.py`, `cli.py` | Sound single-pass replay auditor (EOS/truncation/bounds), `B=1` OpenAI-compatible HTTP server, CLI with `--smoothquant` |
| `tokenscope/vllm_plugin.py` | Out-of-tree `vLLM` `Qwen2ForCausalLM` adapter (`max_num_seqs=1`, eager, greedy) + TTL ring buffer sidecar |
| `tokenscope/smoothquant.py`, `canonical_luts.py`, `cpu_reference.py` | Offline SmoothQuant folding, 40-digit `Decimal` canonical LUTs (`188.8 KB` zlib), pure-integer NumPy CPU reference |
| `tokenscope/ts02_*.py` | Reference `TS02` prover/verifier over $\mathbb{F}_{p^2}$ + Ligero Merkle PCS (`t=128`) + 2-phase LogUp + `TS02B` codec |
| `crates/tokenscope-core/` | Zero-dependency Rust `TS02` verifier (native CLI `--expected-digest` + `wasm32` `243 KB` library; rejects legacy `TS01` by default) |
| `webgpu/`, `auditor-ui/`, `paper/`, `site/` | Browser WebGPU + Rust WASM demo, archived 28-layer Auditor UI, formal paper (HTML/PDF/LaTeX/BibTeX), GitHub Pages site |
| `vectors/` | Archived ground-truth JSONs (`wave1_l4_results.json`, `wave1_7b_quality.json`, `cross_gpu_parity.json`, `wave2_vllm_l4.json`, `v02_redteam_and_parity_l4.json`, `ts02_reference_meta.json`, `golden_v1.json`) and `honest_2layer_ts02.ts02b` |

## License

MIT License — see [`LICENSE`](LICENSE).

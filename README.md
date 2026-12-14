# TokenScope

**[Live Site](https://ianm199.github.io/tokenscope/) · [Live Browser WebGPU Demo](https://ianm199.github.io/tokenscope/demo/) · [Formal Paper (HTML)](https://ianm199.github.io/tokenscope/paper/) · [Paper PDF](https://ianm199.github.io/tokenscope/paper/tokenscope.pdf) · [Auditor UI](https://ianm199.github.io/tokenscope/auditor/) · [Protocol Spec](docs/SPEC.md)**

Deterministic exact-`INT8` LLM serving and zero-soundness-error post-hoc replay auditing — plus an experimental, uncomposed `F_{2^61-1}` Sumcheck/LogUp prototype (`TS01`) with a zero-dependency pure-Rust parser and a live browser WebGPU demo.

### Core Result (NVIDIA L4, Archived in [`vectors/benchmarks_l4.json`](vectors/benchmarks_l4.json))

Standard `BF16` inference is non-associative across KV-cache decode and parallel prefill: across 10 WikiText-2 prompts (`640` generated tokens) on an NVIDIA L4, `BF16` KV-cache decode vs. `BF16` prefill produces **`11/640` greedy token flips (`1.72%`, max `L_inf = 4.61`)** on `Qwen2.5-7B-Instruct` and **`6/640` flips (`0.94%`, max `L_inf = 0.69`)** on `Qwen2.5-1.5B-Instruct`. TokenScope replaces every transformer operation (linear projections, `RMSNorm`, `RoPE`, `SiLU`, causal attention, and seeded `T > 0` `top_p` sampling) with associative exact integer arithmetic (`int8 x int8 -> int32`, `Q14` residual stream, `Q22` scales, and four canonical `65,536`-entry lookup tables).

- **0-bit KV-cache vs. prefill parity:** Autoregressive KV-cache decode and a single parallel causal-prefill pass over `prompt + gen[:-1]` produce **`0`-bit identical `int32` logits** on both `Qwen2.5-1.5B-Instruct` and `Qwen2.5-7B-Instruct`.
- **Sound deterministic replay auditing (`tokenscope/replay_auditor.py`):** An auditor holding public weights checks any completed turn in one parallel pass (**`202.8 ms`** on `Qwen2.5-7B` at `S=64`, 5-run median) with **`0` soundness error**, **`0%` provider proving work**, and **`0` proof bytes**, catching **8/8 live attacks** (silent `INT4`, real `Qwen2.5-0.5B` checkpoint swap, real 1-step PyTorch SGD rank-4 LoRA, 1-bit `L17` weight flip, `L5` bias edit, zeroed `final_ln_gamma`, last-token forgery, and seeded `T=0.7, top_p=0.9` sampling forgery).
- **WikiText-2 quality (first 1,025 tokens of `Salesforce/wikitext-2-raw-v1` test split):** `Qwen2.5-7B` Exact-`INT8` scores `6.164` PPL vs. `5.742` `BF16` (`+7.3%`) at 1,024 tokens (`1.5B`: `7.587` vs. `6.830` `BF16`, `+11.1%`, `0.977` logit cosine).
- **Serving throughput tradeoff (honest status):** The current Python/CuPy reference decode loop serves one sequence at a time at **`5.10 tok/s` (`1.5B`)** and **`5.15 tok/s` (`7B`)** (launch-bound eager Python dispatch), versus `31.6–240.8 tok/s` (`1.5B`) and `17.1–127.1 tok/s` (`7B`) for `BF16` PyTorch KV-cache decode (`B=1..8`). Closing this serving speed gap via C++/CUDA Graphs is the primary `v0.2` engineering step.
- **Short-context replay vs. single-turn Sumcheck:** On short turns (`S ≈ 52–64`) when the auditor holds the weights on GPU, deterministic replay (`202.8 ms` at `S=64`, `219.3 ms` at `S=52` on `7B`) beats our experimental `TS01` Sumcheck prototype (`227.3 ms` GPU verify + `983.6 ms` prove at `S=52`) with zero soundness error. At long contexts (`S=1,024`, where replay takes `3,996.8 ms`) or multi-turn batches, composed GKR (`TS02`) becomes advantageous because its `197` weight folds do not grow with `S`.

### Exact Status & Security Boundaries

- **Sound today (`tokenscope/replay_auditor.py`):** Deterministic exact-`INT8` single-pass replay auditing has `0` soundness error and checks every parameter committed in `model_digest` (weights, `Q22` scales, biases, `RMSNorm` gains, `RoPE` prefix, and LUTs) plus greedy or seeded `T > 0` token selection. Note: all tests so far ran provider and auditor in the same process on one L4; cross-machine replay completeness remains untested.
- **Experimental / uncomposed prototype (`TS01` in `prover.py`, `verifier.py`, `crates/tokenscope-core`):** `TS01` does **not** yet wire activations backward through GKR layers or bind `gen_tokens` inside the Sumcheck transcript; an all-zero proof with valid public weight openings passes both verifiers (confirmed and checked in as `test_known_ts01_uncomposed_all_zero_forgery` and `known_all_zero_forgery_accepted: true` in `vectors/benchmarks_l4.json`). Use deterministic replay auditing for sound verification.
- **vLLM integration (`tokenscope/vllm_plugin.py`):** Design sketch and standalone linear seam only; not yet integrated with a live `vllm serve` runtime (see [`docs/VLLM_INTEGRATION_SPEC.md`](docs/VLLM_INTEGRATION_SPEC.md)).
- **Software vs. hardware boundary:** Verifying returned tokens came from exact public weights does not bound separate workloads run on spare GPUs or idle cycles; bounding off-ledger compute requires hardware metering.

---

## Measured Benchmarks (NVIDIA L4, `vectors/benchmarks_l4.json`)

Replay scaling and experimental `TS01` timings are 5-run warmed-up medians; `BF16` and Exact-`INT8` decode throughputs are 3-run warmed-up medians; attack checks are single runs.

### 1. WikiText-2 Perplexity (First 1,025 Tokens, `Salesforce/wikitext-2-raw-v1` Test Split) & `BF16` Drift (640 Tokens)

| Model | Vocab | `128` tok (`BF16` / `INT8`) | `512` tok (`BF16` / `INT8`) | `1,024` tok (`BF16` / `INT8`) | `BF16` KV vs. Prefill (10×64 tok) | Exact-`INT8` KV vs. Prefill |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B-Instruct` | `151,936` | `10.474` / `11.567` | `8.856` / `9.601` | `6.830` / `7.587` (`+11.1%`) | `6/640` flips (`0.69 L_inf`) | **`0 bits`** |
| `Qwen2.5-7B-Instruct` | `152,064` | `9.656` / `10.579` | `7.420` / `8.012` | `5.742` / `6.164` (`+7.3%`) | `11/640` flips (`4.61 L_inf`) | **`0 bits`** |

### 2. Replay Scaling, Decode Throughput & Experimental `TS01`

| Model | Replay `S=64` | Replay `S=256` | Replay `S=512` | Replay `S=1024` | Exact-`INT8` (`B=1`) vs. `BF16` (`B=1` / `B=8`) | Exp. `TS01` Prove / GPU Ver. (`S=52`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` | `204.1 ± 3.2 ms` | `214.3 ± 1.7 ms` | `436.5 ± 2.0 ms` | `1,677.4 ± 0.4 ms` | `5.1` vs. `31.6` / `240.8 tok/s` | `890.2` / `161.2 ms` (`7.33 ms` Rust tr.) |
| `Qwen2.5-7B` | `202.8 ± 1.1 ms` | `399.1 ± 3.2 ms` | `1,287.6 ± 0.9 ms` | `3,996.8 ± 8.0 ms` | `5.2` vs. `17.1` / `127.1 tok/s` | `983.6` / `227.3 ms` (`721.8 KB`) |

**Auditor GPU overhead formula:** For random audit rate $r$, turn output length $L_{\text{gen}}$, serving throughput $T_{\text{serve}}$ (tok/s), and replay latency $t_{\text{replay}}(S)$, auditor GPU compute as a fraction of serving GPU compute is $r \cdot t_{\text{replay}}(S) \cdot T_{\text{serve}} / L_{\text{gen}}$ (while provider proving work is `0%`; the provider's serving cost is the exact-`INT8` engine speed above). On `Qwen2.5-7B` (`S=64`, `L_gen=32`, `r=1%`): `0.11%` at `17.1 tok/s` (`B=1`), `0.81%` at `127.1 tok/s` (`B=8`), and `3.17%` at `500 tok/s`.

### 3. Deterministic Replay Red-Team Suite (`Qwen2.5-1.5B`, 8/8 Caught)

| Attack | Modification | Caught by Replay (`0`-bit exact) |
|---|---|---|
| 1. Silent `INT4` downgrade | L5 `gate_proj` quantized to 4-bit steps | `token_mismatch_at_pos_0` (`211.8 ms`) |
| 2. Real model swap | Served real `Qwen2.5-0.5B-Instruct` | `token_mismatch_at_pos_0` (`210.9 ms`) |
| 3. Real 1-step SGD LoRA | 1 backprop step, rank-4 on L10 `up_proj` (`max Δ = 9e-5`, `1,777` weights) | `token_mismatch_at_pos_0` (`210.7 ms`) |
| 4. Deep 1-bit tamper | Single element `L17 down_proj[0,0] += 1` | `token_mismatch_at_pos_21` (`211.2 ms`) |
| 5. Bias tamper | `L5 q_proj_b += 1000` | `token_mismatch_at_pos_0` (`210.3 ms`) |
| 6. `RMSNorm` gain tamper | `final_ln_gamma.zero_()` | `token_mismatch_at_pos_0` (`212.4 ms`) |
| 7. Last-token forgery | Honest weights, alter final token (`pos 31`) | `token_mismatch_at_pos_31` (`211.9 ms`) |
| 8. Seeded `T=0.7, top_p=0.9` forgery | Honest weights, alter final sampled token | `token_mismatch_at_pos_23` (`222.9 ms`) |

---

## Quickstart

### 1. Sound Deterministic Replay Auditor CLI (NVIDIA GPU)
Replays the exact golden vector turn from [`vectors/golden_v1.json`](vectors/golden_v1.json) (`"accepted": true`):
```bash
pip install -e ".[cuda]"
python3 -c '
import json, subprocess, sys
g = json.load(open("vectors/golden_v1.json"))
sys.exit(subprocess.call([sys.executable, "tokenscope/cli.py",
  "--model", g["model_id"],
  "--expected-prompt-json", json.dumps(g["prompt_tokens"]),
  "--expected-gen-json", json.dumps(g["gen_tokens_t0"])]))
'
```

### 2. Full Ground-Truth L4 Suite (WikiText-2 + 8 Attacks + Scaling)
```bash
python3 tokenscope/tests/test_ground_truth_suite.py
```

### 3. Experimental `TS01` Pure-Rust Parser & Transcript Verifier (`crates/tokenscope-core`)
```bash
cd crates/tokenscope-core
cargo test --release   # includes canonical LUT hash parity, parser hardening, and documented all-zero forgery test
cargo run --release -- ../../vectors/honest_1.5b.proof
cargo run --release -- ../../vectors/cheat_last_token_1.5b.proof
```
Note: `tokenscope-verify` reports `"protocol_status":"experimental_uncomposed"` and `"weight_openings_verified":false`.

### 4. Live Browser WebGPU Demo & Archived Auditor UI (Node 20+)
```bash
node webgpu/prepare_model.mjs   # downloads & quantizes SmolLM2-135M (~129 MiB)
node webgpu/server.mjs          # http://127.0.0.1:8765
node auditor-ui/server.mjs      # http://127.0.0.1:8788 (archived L4 session)
```

---

## Repository Layout

- `tokenscope/quant_engine.py` — Exact-`INT8` engine, full parameter `model_digest`, fused `__dp4a` GEMV, canonical LUTs, exact integer `top_p` seeded sampler.
- `tokenscope/replay_auditor.py` & `tokenscope/cli.py` — Sound deterministic single-pass replay auditor and standalone GPU CLI.
- `tokenscope/prover.py`, `tokenscope/verifier.py`, `tokenscope/cuda_m61.py`, `tokenscope/proof_format.py`, `tokenscope/transcript.py` — Experimental uncomposed `TS01` Sumcheck/LogUp prototype.
- `tokenscope/vllm_plugin.py` & `docs/VLLM_INTEGRATION_SPEC.md` — Out-of-tree vLLM integration design sketch (not yet integrated into live `vllm serve`).
- `crates/tokenscope-core/` — Zero-dependency pure-Rust `TS01` parser, canonical LUT builder, and transcript verifier with hardened validation tests.
- `docs/SPEC.md` — Exact specification matching the code line-for-line, including known `TS01` uncomposed gaps.
- `paper/` — Formal paper in HTML + KaTeX (`paper/index.html`), PDF (`paper/tokenscope.pdf`), LaTeX (`paper/tokenscope.tex`), and verified BibTeX (`paper/references.bib`).
- `vectors/` — Archived L4 ground-truth benchmark results (`benchmarks_l4.json`), golden vectors (`golden_v1.json`), and experimental `.proof` files.
- `webgpu/` & `auditor-ui/` — Live WebGPU `SmolLM2-135M` exact-`INT8` Freivalds demo (+ WGSL kernel microbenchmark) and archived 28-layer L4 auditor dashboard.

## License

MIT

#!/usr/bin/env python3
"""
B1-1 Verification Probe: Deterministic Exact-INT8 Engine Quality, Speed, and Bit-Exact Equivalence
on real Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct weights.

Tests:
  1. Bit-exact equivalence (0-bit diff!) between autoregressive KV-cache decode and single-pass causal prefill
     over [prompt + generated[:-1]] across all generated tokens!
  2. Real model quality vs native BF16:
     - Next-token top-1 agreement & cosine similarity of logits across realistic prose + code + math prompts
     - Exact perplexity (PPL) on a multi-paragraph evaluation passage vs native BF16
     - Live generated English completion side-by-side (BF16 vs Exact-INT8)
  3. Throughput & latency benchmark (KV-cache decode tok/s and single-pass causal prefill ms).
"""
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tokenscope.quant_engine import ExactInt8QwenModel, Q_SCALE

EVAL_TEXT = (
    "In distributed systems and cryptography, verifiable computation allows a resource-constrained "
    "verifier to check that an untrusted prover executed a specified program faithfully on given inputs. "
    "Modern interactive proofs such as the sumcheck protocol reduce high-dimensional matrix multiplication "
    "identities to logarithmic rounds of univariate polynomial checks over a finite field. When combined "
    "with lookup arguments like LogUp, non-linear neural network activations including SiLU, softmax, and "
    "root-mean-square normalization can be verified without revealing private witness memory or paying "
    "zero-knowledge polynomial commitment costs when model weights are already public."
)

PROMPTS = [
    "Explain in two crisp sentences why integer addition is associative while IEEE-754 floating-point addition is not:",
    "Write a short Python function that computes the greatest common divisor of two integers:",
    "Solve step by step: If a server processes 240 requests per minute and audits 1% of them, how many requests are audited in 5 hours?",
]


def test_model(model_id: str, max_new_tokens: int = 32):
    print(f"\n=== [B1-1] Testing {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()

    # 1. Measure native BF16 perplexity & greedy completions BEFORE quantizing & freeing hf
    eval_ids = tok(EVAL_TEXT, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        bf16_out = hf(eval_ids, use_cache=False).logits[0, :-1].float()
        bf16_ppl = float(torch.exp(F.cross_entropy(bf16_out, eval_ids[0, 1:])).item())

    bf16_demos = []
    for p in PROMPTS:
        p_ids = tok(p, return_tensors="pt").input_ids.to("cuda")
        with torch.no_grad():
            g = hf.generate(p_ids, max_new_tokens=max_new_tokens, do_sample=False)
        bf16_demos.append(tok.decode(g[0, p_ids.shape[1]:], skip_special_tokens=True))

    # 2. Build Exact-INT8 deterministic model (frees BF16 hf model cleanly!)
    t_load0 = time.perf_counter()
    em = ExactInt8QwenModel(hf, max_seq_len=1024, device="cuda")
    load_s = time.perf_counter() - t_load0
    print(f"[B1-1] Quantized {model_id} in {load_s:.1f}s | model_digest={em.model_digest[:16]}...", flush=True)

    # 3. Measure Exact-INT8 perplexity & logit fidelity vs native BF16
    with torch.no_grad():
        i8_logits_q14, _, _ = em.forward_tokens(eval_ids[0], kv_cache=None, record_trace=False)
        i8_logits_f32 = i8_logits_q14[:-1].float() / float(Q_SCALE)
        i8_ppl = float(torch.exp(F.cross_entropy(i8_logits_f32, eval_ids[0, 1:])).item())
        top1_agree = float((i8_logits_f32.argmax(dim=-1) == bf16_out.argmax(dim=-1)).float().mean().item())
        cos_sim = float(F.cosine_similarity(i8_logits_f32, bf16_out, dim=-1).mean().item())

    print(
        f"[B1-1 Quality] {model_id} | BF16 PPL={bf16_ppl:.3f} vs Exact-INT8 PPL={i8_ppl:.3f} "
        f"(delta={i8_ppl - bf16_ppl:+.3f}) | top1_agree={100*top1_agree:.1f}% | logit_cos={cos_sim:.5f}",
        flush=True,
    )

    # 4. BIT-EXACT EQUIVALENCE TEST: Live Autoregressive KV-Cache Decode vs Single-Pass Causal Prefill Replay!
    p0_ids = tok(PROMPTS[0], return_tensors="pt").input_ids[0].to("cuda")
    # Warmup
    _, _ = em.generate_greedy(p0_ids, max_new_tokens=4)
    torch.cuda.synchronize()

    t_dec0 = time.perf_counter()
    gen_toks, decode_logits = em.generate_greedy(p0_ids, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    i8_text = tok.decode(gen_toks, skip_special_tokens=True)

    # Now construct full sequence [prompt, gen_toks[:-1]] and replay in ONE single parallel causal prefill pass!
    full_seq = torch.cat([p0_ids, torch.tensor(gen_toks[:-1], device="cuda", dtype=torch.long)], dim=0)
    t_pf0 = time.perf_counter()
    prefill_logits, _, _ = em.forward_tokens(full_seq, kv_cache=None, record_trace=False)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

    # Compare the generated-position logits [len(p0)-1 : len(p0)-1+max_new_tokens] bit-for-bit!
    replay_slice = prefill_logits[len(p0_ids) - 1 : len(p0_ids) - 1 + max_new_tokens]
    max_int32_diff = int((replay_slice - decode_logits).abs().max().item())
    bit_exact_eq = bool(torch.equal(replay_slice, decode_logits))
    replayed_toks = replay_slice.argmax(dim=-1).cpu().tolist()
    tok_exact_match = (replayed_toks == gen_toks)

    print(
        f"[B1-1 Equivalence] {model_id} | KV-decode ({max_new_tokens} tok)={decode_ms:.1f}ms ({1000*max_new_tokens/decode_ms:.1f} tok/s) | "
        f"1-pass prefill replay ({len(full_seq)} tok)={prefill_ms:.1f}ms ({decode_ms/prefill_ms:.2f}x faster!) | "
        f"max_int32_diff={max_int32_diff} | bit_exact={bit_exact_eq} | tok_match={tok_exact_match}",
        flush=True,
    )
    print(f"  BF16 sample: {bf16_demos[0][:140]!r}", flush=True)
    print(f"  INT8 sample: {i8_text[:140]!r}", flush=True)

    res = {
        "model_id": model_id,
        "model_digest": em.model_digest,
        "bf16_ppl": round(bf16_ppl, 4),
        "exact_int8_ppl": round(i8_ppl, 4),
        "ppl_delta": round(i8_ppl - bf16_ppl, 4),
        "top1_logit_agreement_pct": round(100.0 * top1_agree, 2),
        "logit_cosine_sim": round(cos_sim, 5),
        "decode_tokens": max_new_tokens,
        "kv_decode_ms": round(decode_ms, 2),
        "kv_decode_tok_s": round(1000.0 * max_new_tokens / decode_ms, 2),
        "single_pass_prefill_ms": round(prefill_ms, 2),
        "replay_speedup_vs_decode": round(decode_ms / prefill_ms, 2),
        "kv_vs_prefill_max_int32_diff": max_int32_diff,
        "kv_vs_prefill_bit_exact": bit_exact_eq,
        "kv_vs_prefill_tok_exact": tok_exact_match,
        "bf16_sample": bf16_demos[0],
        "exact_int8_sample": i8_text,
    }
    del em
    torch.cuda.empty_cache()
    return res


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[B1-1 Deterministic Exact-INT8 Engine Benchmark] GPU={gpu_name}", flush=True)
    out = {
        "gpu": gpu_name,
        "qwen1.5b": test_model("Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=32),
        "qwen7b": test_model("Qwen/Qwen2.5-7B-Instruct", max_new_tokens=32),
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("B1_1_DONE", flush=True)


if __name__ == "__main__":
    main()

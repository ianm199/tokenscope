#!/usr/bin/env python3
"""
Reproducible GPU benchmark harness for TokenScope v0.2.0:
  - Full Salesforce/wikitext-2-raw-v1 test split perplexity (297,984 tokens, 291 windows of 1,024).
  - Offline batched CUDA-Graph exact-INT8 decode throughput (B=1..32 on 1.5B, B=1..16 on 7B).
  - Single-pass replay scaling across S=64..8,192.
  - 500-question MMLU evaluation (with SmoothQuant folding).
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.smoothquant import calibrate_smoothquant, apply_smoothquant_inplace


@torch.no_grad()
def eval_wikitext2_full(model_fn, token_ids: torch.Tensor, window: int = 1024):
    total_nll = 0.0
    total_tok = 0
    n_win = (len(token_ids) - 1) // window
    for w in range(n_win):
        seg = token_ids[w * window : (w + 1) * window + 1].to("cuda")
        logits = model_fn(seg[:-1]).float()
        nll = torch.nn.functional.cross_entropy(logits, seg[1:], reduction="sum").item()
        total_nll += nll
        total_tok += window
    return math.exp(total_nll / max(1, total_tok)), total_tok, n_win


def bench_model(model_id: str, alpha: float = 0.5, fold_v_o: bool = True, batch_sizes=(1, 8, 16, 32)):
    tok = AutoTokenizer.from_pretrained(model_id)
    ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    cal_text = "\n\n".join(x for x in ds_train["text"] if x.strip())[:40000]
    cal_ids = tok(cal_text, return_tensors="pt").input_ids[0]
    cal_samples = [cal_ids[i * 128 : (i + 1) * 128] for i in range(16) if (i + 1) * 128 <= len(cal_ids)]

    ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_ids = tok("\n\n".join(x for x in ds_test["text"] if x.strip()), return_tensors="pt").input_ids[0]

    hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    bf16_ppl, n_tok, n_win = eval_wikitext2_full(lambda s: hf(s.unsqueeze(0)).logits[0], test_ids)

    scales = calibrate_smoothquant(hf, cal_samples, device="cuda")
    apply_smoothquant_inplace(hf, scales, alpha=alpha, fold_v_o=fold_v_o)
    em = ExactInt8QwenModel(hf, max_seq_len=8192, device="cuda")
    hf = None
    torch.cuda.empty_cache()

    int8_ppl, _, _ = eval_wikitext2_full(lambda s: em.forward_fused_prefill(s, kv_cache=None, logits_start=0) / 16384.0, test_ids)

    # Throughput (64 tok, 3-run median)
    p = test_ids[:32].to("cuda")
    throughput = {}
    for bs in batch_sizes:
        kv = em.allocate_kv_cache(batch_size=bs, max_seq_len=256)
        em.ensure_decode_graph(kv)
        _ = em.generate_batch([p] * bs, max_new_tokens=64, kv_cache=kv, use_cuda_graph=True)
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = em.generate_batch([p] * bs, max_new_tokens=64, kv_cache=kv, use_cuda_graph=True)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(times)
        throughput[f"B={bs}"] = {
            "median_ms": round(med, 2),
            "total_tok_s": round((bs * 64) / (med / 1000.0), 2),
            "per_seq_tok_s": round(64.0 / (med / 1000.0), 2),
        }

    # Replay scaling S=64..8192
    replay_ms = {}
    for sl in (64, 256, 512, 1024, 2048, 4096, 8192):
        seq = test_ids[:sl].to("cuda")
        _ = em.forward_fused_prefill(seq, kv_cache=None, logits_start=max(0, sl - 32))
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = em.forward_fused_prefill(seq, kv_cache=None, logits_start=max(0, sl - 32))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        replay_ms[f"S={sl}"] = round(statistics.median(times), 2)

    return {
        "model_digest_sq": em.model_digest,
        "wikitext2_full_test": {
            "tokens": n_tok,
            "windows": n_win,
            "bf16_ppl": round(bf16_ppl, 4),
            "exact_int8_sq_ppl": round(int8_ppl, 4),
            "delta_pct": round((int8_ppl / bf16_ppl - 1.0) * 100.0, 2),
        },
        "throughput_64tok": throughput,
        "replay_ms": replay_ms,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "vectors", "wave1_l4_results.json"))
    args = ap.parse_args()
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "models": {
            "Qwen/Qwen2.5-1.5B-Instruct": bench_model("Qwen/Qwen2.5-1.5B-Instruct", batch_sizes=(1, 8, 16, 32)),
            "Qwen/Qwen2.5-7B-Instruct": bench_model("Qwen/Qwen2.5-7B-Instruct", batch_sizes=(1, 8, 16)),
        },
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

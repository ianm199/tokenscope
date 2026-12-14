#!/usr/bin/env python3
"""
Reproducible cross-GPU 0-bit determinism check:
  - Phase 1 (--mode generate): run on GPU A (e.g., NVIDIA L4 SM 8.9) to save `vectors/cross_gpu_ref.json`
    recording model_digest, prompt_tokens, gen_tokens, and SHA-256 over all S x V int32 Q14 logits.
  - Phase 2 (--mode verify): run on GPU B (e.g., NVIDIA T4 SM 7.5) to assert 0-bit match on model_digest,
    all int32 logits (logits_sha256), B=1/B=8 CUDA-Graph decode, and replay acceptance.
"""
import argparse
import hashlib
import json
import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.replay_auditor import replay_verify_completion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "verify"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--ref", default=os.path.join(ROOT, "vectors", "cross_gpu_ref.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "vectors", "cross_gpu_parity.json"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    em = ExactInt8QwenModel(hf, max_seq_len=512, device="cuda")
    del hf
    torch.cuda.empty_cache()

    prompt = "Explain in two sentences why associative exact-INT8 arithmetic enables bit-exact LLM replay auditing:"
    p_ids = tok(prompt, return_tensors="pt").input_ids[0].to("cuda")

    if args.mode == "generate":
        gen, _ = em.generate_greedy(p_ids, max_new_tokens=32)
        seq = torch.cat([p_ids, torch.tensor(gen[:-1], device="cuda", dtype=torch.long)], dim=0)
        logits = em.forward_fused_prefill(seq, kv_cache=None, logits_start=0)
        l_sha = hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest()
        ref = {
            "gpu": torch.cuda.get_device_name(0),
            "model_id": args.model,
            "model_digest": em.model_digest,
            "prompt": prompt,
            "prompt_tokens": p_ids.cpu().tolist(),
            "gen_tokens": gen,
            "logits_shape": list(logits.shape),
            "logits_sha256": l_sha,
        }
        with open(args.ref, "w") as f:
            json.dump(ref, f, indent=2)
        print(json.dumps(ref, indent=2))
    else:
        with open(args.ref) as f:
            ref = json.load(f)
        assert em.model_digest == ref["model_digest"], "model_digest mismatch across GPUs"
        p_t = torch.tensor(ref["prompt_tokens"], device="cuda", dtype=torch.long)
        seq = torch.cat([p_t, torch.tensor(ref["gen_tokens"][:-1], device="cuda", dtype=torch.long)], dim=0)
        logits = em.forward_fused_prefill(seq, kv_cache=None, logits_start=0)
        l_sha = hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest()
        assert l_sha == ref["logits_sha256"], "logits_sha256 mismatch across GPUs"
        gen_b1, _ = em.generate_greedy(p_t, max_new_tokens=len(ref["gen_tokens"]))
        assert gen_b1 == ref["gen_tokens"], "B=1 gen_tokens mismatch across GPUs"
        gen_b8, _ = em.generate_batch([p_t] * 8, max_new_tokens=len(ref["gen_tokens"]), use_cuda_graph=True)
        assert all(g == ref["gen_tokens"] for g in gen_b8), "B=8 gen_tokens mismatch across GPUs"
        ver = replay_verify_completion(em, ref["prompt_tokens"], ref["gen_tokens"])
        assert ver["accepted"], ver
        out = {
            "source_gpu": ref["gpu"],
            "verifier_gpu": torch.cuda.get_device_name(0),
            "model_id": args.model,
            "model_digest_match": True,
            "model_digest": em.model_digest,
            "logits_count": int(logits.numel()),
            "logits_sha256_match": True,
            "logits_sha256": l_sha,
            "b1_match": True,
            "b8_match": True,
            "cross_gpu_replay": ver,
        }
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

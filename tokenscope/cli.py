#!/usr/bin/env python3
"""
TokenScope GPU Replay CLI:
  1. replay (DEFAULT, 0 soundness error): runs single-pass exact-INT8 causal prefill replay on
     public weights to verify (prompt_tokens, gen_tokens) with zero proof bytes and optional
     EOS / early-truncation enforcement.
  2. ts01 (LEGACY EXPERIMENTAL, --proof): checks a legacy uncomposed TS01 proof file on GPU.
  For composed TS02B bundles, use the zero-dependency Rust CLI (`tokenscope-verify`).
"""
import argparse
import json
import os
import sys
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.replay_auditor import replay_verify_completion
from tokenscope.verifier import verify_proof


def main():
    ap = argparse.ArgumentParser(description="TokenScope Deterministic Replay & Proof Auditor CLI")
    ap.add_argument("--model", required=True, help="Public HuggingFace model ID")
    ap.add_argument("--proof", default=None, help="Path to legacy experimental TS01 .proof binary")
    ap.add_argument("--expected-prompt-json", default=None, help="JSON list of expected prompt token IDs")
    ap.add_argument("--expected-gen-json", default=None, help="JSON list of expected generated token IDs")
    ap.add_argument("--temp-q10", type=int, default=0, help="Fixed-point temperature Q10 (0 = greedy)")
    ap.add_argument("--top-p-q14", type=int, default=16384, help="Fixed-point nucleus top_p Q14 (16384 = 1.0)")
    ap.add_argument("--client-seed", default="", help="UTF-8 client seed for deterministic T>0 sampling")
    ap.add_argument("--eos-token-id", type=int, default=None, help="Enforce EOS termination and reject early truncation")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Requested max_new_tokens for truncation check")
    ap.add_argument("--finish-reason", default=None, choices=["stop", "length"], help="Claimed finish_reason")
    ap.add_argument("--max-seq-len", type=int, default=4096, help="Maximum sequence length for RoPE tables")
    ap.add_argument("--smoothquant", action="store_true", help="Apply deterministic WikiText-2 SmoothQuant folding before quantizing")
    ap.add_argument("--sq-alpha", type=float, default=0.5, help="SmoothQuant migration strength alpha (default 0.5)")
    ap.add_argument("--sq-samples", type=int, default=16, help="Number of WikiText-2 train calibration samples for SmoothQuant")
    ap.add_argument("--allow-unverified-tokens", action="store_true", help="Allow legacy TS01 check without expected tokens")
    args = ap.parse_args()

    exp_p = json.loads(args.expected_prompt_json) if args.expected_prompt_json else None
    exp_g = json.loads(args.expected_gen_json) if args.expected_gen_json else None

    if args.proof is None:
        if exp_p is None or exp_g is None:
            ap.error("Replay auditing requires --expected-prompt-json and --expected-gen-json")
    else:
        if (exp_p is None or exp_g is None) and not args.allow_unverified_tokens:
            ap.error("Provide --expected-prompt-json and --expected-gen-json (or pass --allow-unverified-tokens)")

    hf = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()
    if args.smoothquant:
        from transformers import AutoTokenizer
        from datasets import load_dataset
        from tokenscope.smoothquant import calibrate_smoothquant, apply_smoothquant_inplace
        tok = AutoTokenizer.from_pretrained(args.model)
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(x for x in ds["text"] if x.strip())[:40000]
        ids = tok(text, return_tensors="pt").input_ids[0]
        cal = [ids[i * 128 : (i + 1) * 128] for i in range(args.sq_samples) if (i + 1) * 128 <= len(ids)]
        scales = calibrate_smoothquant(hf, cal, device="cuda")
        apply_smoothquant_inplace(hf, scales, alpha=args.sq_alpha)
    pub_model = ExactInt8QwenModel(hf, max_seq_len=args.max_seq_len, device="cuda")

    if args.proof is None:
        verdict = replay_verify_completion(
            pub_model,
            exp_p,
            exp_g,
            temp_q10=args.temp_q10,
            top_p_q14=args.top_p_q14,
            client_seed=args.client_seed.encode("utf-8"),
            eos_token_id=args.eos_token_id,
            max_new_tokens=args.max_new_tokens,
            claimed_finish_reason=args.finish_reason,
        )
    else:
        with open(args.proof, "rb") as f:
            proof_bytes = f.read()
        verdict = verify_proof(pub_model, proof_bytes, expected_prompt_tokens=exp_p, expected_gen_tokens=exp_g)

    print(json.dumps(verdict, indent=2), flush=True)
    sys.exit(0 if verdict["accepted"] else 2)


if __name__ == "__main__":
    main()

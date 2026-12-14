#!/usr/bin/env python3
"""
TokenScope Standalone GPU Auditor CLI.

Supports two modes:
  1. replay (DEFAULT, 100% SOUND): runs single-pass exact-INT8 causal prefill replay on public
     weights to verify (prompt_tokens, gen_tokens) with zero soundness error and zero proof bytes.
  2. ts01 (EXPERIMENTAL, UNCOMPOSED): checks a serialized TS01 Sumcheck/LogUp proof file on GPU.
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
    ap = argparse.ArgumentParser(description="TokenScope Standalone GPU Auditor CLI")
    ap.add_argument("--model", required=True, help="Public HuggingFace model ID")
    ap.add_argument("--proof", default=None, help="Path to experimental TS01 .proof binary (if checking TS01)")
    ap.add_argument("--expected-prompt-json", default=None, help="JSON list of expected prompt token IDs")
    ap.add_argument("--expected-gen-json", default=None, help="JSON list of expected generated token IDs")
    ap.add_argument("--temp-q10", type=int, default=0, help="Fixed-point temperature Q10 (0 = greedy)")
    ap.add_argument("--top-p-q14", type=int, default=16384, help="Fixed-point nucleus top_p Q14 (16384 = 1.0)")
    ap.add_argument("--client-seed", default="", help="UTF-8 client seed for deterministic T>0 sampling")
    ap.add_argument("--allow-unverified-tokens", action="store_true", help="Allow TS01 check without expected prompt/gen tokens")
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
    pub_model = ExactInt8QwenModel(hf, max_seq_len=2048, device="cuda")

    if args.proof is None:
        verdict = replay_verify_completion(
            pub_model,
            exp_p,
            exp_g,
            temp_q10=args.temp_q10,
            top_p_q14=args.top_p_q14,
            client_seed=args.client_seed.encode("utf-8"),
        )
    else:
        with open(args.proof, "rb") as f:
            proof_bytes = f.read()
        verdict = verify_proof(pub_model, proof_bytes, expected_prompt_tokens=exp_p, expected_gen_tokens=exp_g)

    print(json.dumps(verdict, indent=2), flush=True)
    sys.exit(0 if verdict["accepted"] else 2)


if __name__ == "__main__":
    main()

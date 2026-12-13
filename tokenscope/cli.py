#!/usr/bin/env python3
"""
Zero-Trust Standalone Verifier CLI (Bucket 1 / B1-3).

Runs in a completely separate OS process from the inference server with zero access to server memory.
Usage:
  python3 tokenscope/cli.py --model Qwen/Qwen2.5-1.5B-Instruct --proof /path/to/turn.proof
"""
import argparse
import json
import os
import sys
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.verifier import verify_proof


def main():
    ap = argparse.ArgumentParser(description="Zero-Trust Standalone TokenScope (TS01) Proof Verifier")
    ap.add_argument("--model", required=True, help="Public HuggingFace model ID")
    ap.add_argument("--proof", required=True, help="Path to serialized .proof binary")
    ap.add_argument("--expected-prompt-json", default=None, help="Optional JSON list of expected prompt token IDs")
    ap.add_argument("--expected-gen-json", default=None, help="Optional JSON list of expected generated token IDs")
    args = ap.parse_args()

    hf = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()
    pub_model = ExactInt8QwenModel(hf, max_seq_len=1024, device="cuda")

    with open(args.proof, "rb") as f:
        proof_bytes = f.read()

    exp_p = json.loads(args.expected_prompt_json) if args.expected_prompt_json else None
    exp_g = json.loads(args.expected_gen_json) if args.expected_gen_json else None

    verdict = verify_proof(pub_model, proof_bytes, expected_prompt_tokens=exp_p, expected_gen_tokens=exp_g)
    print(json.dumps(verdict, indent=2), flush=True)
    sys.exit(0 if verdict["accepted"] else 2)


if __name__ == "__main__":
    main()

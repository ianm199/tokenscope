#!/usr/bin/env python3
"""
Reproducibly generate the reference 2-layer TS02B bundle (D=16, D_ffn=32, H=2, H_kv=1, V=32, S=4)
for Rust CLI, Cargo tests, and the browser WebAssembly verifier.
"""
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tokenscope.ts02_pcs import PCS_NUM_QUERIES
from tokenscope.ts02_protocol import ExactInt8CpuModel, prove_ts02_inference, verify_ts02_inference
from tokenscope.ts02_codec import serialize_ts02_bundle, MAGIC_TS02B


def main():
    m = ExactInt8CpuModel(n_layers=2, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=7)
    prompt = [3, 11, 5]
    w0 = m.forward_with_witness(prompt)
    t0 = int(np.argmax(w0["logits_q14"][-1]))
    w1 = m.forward_with_witness(prompt + [t0])
    t1 = int(np.argmax(w1["logits_q14"][-1]))
    gen = [t0, t1]

    t_start = time.perf_counter()
    proof = prove_ts02_inference(m, prompt, gen, num_queries=PCS_NUM_QUERIES)
    prove_s = time.perf_counter() - t_start
    ver = verify_ts02_inference(m, proof, expected_prompt_tokens=prompt, expected_gen_tokens=gen, num_queries=PCS_NUM_QUERIES)
    assert ver["accepted"], f"Self-verify failed: {ver}"

    bundle = serialize_ts02_bundle(m, proof)
    assert bundle[:8] == MAGIC_TS02B

    # Measure public-weight prefix vs proof payload bytes by locating the proof's model_digest
    digest_bytes = bytes.fromhex(proof["model_digest"])
    weight_section_bytes = bundle.index(digest_bytes, 8)
    proof_payload_bytes = len(bundle) - weight_section_bytes

    out_vec = os.path.join(ROOT, "vectors", "honest_2layer_ts02.ts02b")
    out_wasm = os.path.join(ROOT, "webgpu", "wasm", "honest_2layer_ts02.ts02b")
    os.makedirs(os.path.dirname(out_wasm), exist_ok=True)
    for p in (out_vec, out_wasm):
        with open(p, "wb") as f:
            f.write(bundle)

    meta = {
        "spec_version": "TS02",
        "arch": {"n_layers": 2, "D": 16, "D_ffn": 32, "H": 2, "H_kv": 1, "vocab_size": 32, "seed": 7},
        "prompt_tokens": prompt,
        "seq_tokens": prompt + gen[:-1],
        "gen_tokens": gen,
        "pcs_num_queries": PCS_NUM_QUERIES,
        "pcs_blowup": 8,
        "model_digest": proof["model_digest"],
        "main_claims_verified": ver["main_claims_verified"],
        "inv_claims_verified": ver["inv_claims_verified"],
        "bundle_bytes": len(bundle),
        "weight_section_bytes": weight_section_bytes,
        "proof_payload_bytes": proof_payload_bytes,
        "python_prove_s": round(prove_s, 2),
        "python_verify_ms": ver["verify_ms"],
    }
    meta_path = os.path.join(ROOT, "vectors", "ts02_reference_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

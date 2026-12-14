#!/usr/bin/env python3
"""
Reproducibly generate the reference 2-layer zero-weight TS03B bundle
(D=16, D_ffn=32, H=2, H_kv=1, V=32, S=4, BaseFold rate 1/8, t=128 queries,
8-to-1 coset Merkle multi-proofs, 0 bytes of bundled model weights)
for Rust CLI, Cargo tests, and the browser WebAssembly verifier.
"""
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tokenscope.ts02_protocol import ExactInt8CpuModel
from tokenscope.ts03_basefold import BASEFOLD_BLOWUP, BASEFOLD_FOLD_LOG, BASEFOLD_NUM_QUERIES
from tokenscope.ts03_weights import PublicWeightCommitment
from tokenscope.ts03_protocol import prove_ts03_inference, verify_ts03_inference
from tokenscope.ts03_codec import serialize_ts03_bundle, MAGIC_TS03B


def main():
    m = ExactInt8CpuModel(n_layers=2, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=7)
    prompt = [3, 11, 5]
    w0 = m.forward_with_witness(prompt)
    t0 = int(np.argmax(w0["logits_q14"][-1]))
    w1 = m.forward_with_witness(prompt + [t0])
    t1 = int(np.argmax(w1["logits_q14"][-1]))
    gen = [t0, t1]

    t_w = time.perf_counter()
    w_comm = PublicWeightCommitment(m)
    w_commit_s = time.perf_counter() - t_w

    t_start = time.perf_counter()
    proof = prove_ts03_inference(m, w_comm, prompt, gen, num_queries=BASEFOLD_NUM_QUERIES)
    prove_s = time.perf_counter() - t_start

    ver = verify_ts03_inference(
        proof,
        expected_weight_digest=w_comm.model_weight_digest,
        expected_prompt_tokens=prompt,
        expected_gen_tokens=gen,
        num_queries=BASEFOLD_NUM_QUERIES,
    )
    assert ver["accepted"], f"Self-verify failed: {ver}"

    bundle = serialize_ts03_bundle(proof)
    assert bundle[:8] == MAGIC_TS03B

    out_vec = os.path.join(ROOT, "vectors", "honest_2layer_ts03.ts03b")
    out_wasm = os.path.join(ROOT, "webgpu", "wasm", "honest_2layer_ts03.ts03b")
    os.makedirs(os.path.dirname(out_wasm), exist_ok=True)
    for p in (out_vec, out_wasm):
        with open(p, "wb") as f:
            f.write(bundle)

    meta = {
        "spec_version": "TS03",
        "arch": w_comm.arch,
        "seed": 7,
        "prompt_tokens": prompt,
        "seq_tokens": prompt + gen[:-1],
        "gen_tokens": gen,
        "pcs_scheme": "BaseFold-RS-M61-Fp2",
        "pcs_blowup": BASEFOLD_BLOWUP,
        "pcs_fold_log": BASEFOLD_FOLD_LOG,
        "pcs_num_queries": BASEFOLD_NUM_QUERIES,
        "weight_root": w_comm.weight_root.hex(),
        "model_weight_digest": w_comm.model_weight_digest,
        "bundled_weight_bytes": 0,
        "bundle_bytes": len(bundle),
        "bundle_kb": round(len(bundle) / 1024.0, 2),
        "main_claims_verified": ver["main_claims_verified"],
        "inv_claims_verified": ver["inv_claims_verified"],
        "weight_claims_verified": ver["weight_claims_verified"],
        "offline_weight_commit_s": round(w_commit_s, 3),
        "python_prove_s": round(prove_s, 2),
        "python_verify_ms": ver["verify_ms"],
    }
    meta_path = os.path.join(ROOT, "vectors", "ts03_reference_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

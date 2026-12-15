"""Independently reproduce a signed greedy response and optionally prove the reference result."""

import argparse
import json
from pathlib import Path

from tokenscope.ts03_model import POSITIONS, WEIGHT_DIGEST, load_reference
from tokenscope.ts03_receipt import (
    compute_logits_eval_fp,
    derive_receipt_fp_point,
    validate_request,
    verify_fraud_proof_against_receipt,
    verify_signed_receipt,
)


def replay(model, request, receipt, provider_key):
    """Screen every score on the claimed prefix and report the first divergent choice."""
    from tokenscope.ts03_protocol import forward_with_witness_ts03

    prompt, count = validate_request(request, model.vocab_size, POSITIONS)
    signed = verify_signed_receipt(
        receipt, prompt, WEIGHT_DIGEST, provider_key, expected_request=request
    )
    if not signed["accepted"]:
        raise ValueError(signed["failed_check"])
    tokens = receipt["gen_tokens"]
    scores = forward_with_witness_ts03(model, prompt + tokens[:-1])["logits_q14"]
    output = scores[len(prompt) - 1 :].argmax(axis=1).tolist()
    difference = next((i for i in range(count) if tokens[i] != output[i]), None)
    v, s, _ = derive_receipt_fp_point(WEIGHT_DIGEST, prompt, tokens, model.vocab_size)
    fingerprint = compute_logits_eval_fp(scores, v, s)
    return {"first_different_index": difference, "fingerprint_matches": fingerprint == signed["eval_fp"]}


def prove_reference(model, request, receipt, provider_key, output):
    from tokenscope.ts03_capacity import check_capacity
    from tokenscope.ts03_codec import serialize_ts03_bundle
    from tokenscope.ts03_layout import build_ts03_main_layout
    from tokenscope.ts03_protocol import prove_ts03_inference
    from tokenscope.ts03_service import greedy_reference
    from tokenscope.ts03_weights import PublicWeightCommitment, extract_ts03_arch

    prompt, count = validate_request(request, model.vocab_size, POSITIONS)
    layout, _, _ = build_ts03_main_layout(extract_ts03_arch(model), len(prompt) + count - 1, count)
    check_capacity(layout.total_pow2, True)
    # A mismatching choice changes every later context. Regenerate the entire suffix.
    generated, _ = greedy_reference(model, prompt, count)
    weights = PublicWeightCommitment(model, use_cuda=True)
    if weights.model_weight_digest != WEIGHT_DIGEST:
        raise ValueError("wrong commitment")
    proof = prove_ts03_inference(model, weights, prompt, generated, use_cuda=True, verbose=True)
    data = serialize_ts03_bundle(proof)
    result = verify_fraud_proof_against_receipt(
        receipt,
        prompt,
        WEIGHT_DIGEST,
        provider_key,
        ts03_bundle_bytes=data,
        expected_request=request,
    )
    if result["status"] not in ("consistent", "contradiction"):
        raise ValueError(result["reason"])
    with output.open("xb") as dst:
        dst.write(data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="JSON output from tokenscope.ts03_client")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--key", required=True, help="independently pinned provider public key")
    parser.add_argument("--prove", type=Path, help="generate a fresh CUDA proof at this path")
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    request, receipt = record["request"], record["receipt"]
    model = load_reference(args.directory)
    check = replay(model, request, receipt, args.key)
    print(json.dumps(check), flush=True)
    if args.prove:
        print(json.dumps(prove_reference(model, request, receipt, args.key, args.prove)))


if __name__ == "__main__":
    main()

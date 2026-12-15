"""Request and independently check a TS03R2 completion using client-held pins."""

import argparse
import json
import secrets
from pathlib import Path
from urllib.request import Request, urlopen

from tokenscope.ts03_model import POSITIONS, VOCAB_SIZE, WEIGHT_DIGEST
from tokenscope.ts03_receipt import (
    validate_request,
    verify_fraud_proof_against_receipt,
    verify_signed_receipt,
)


def fetch(url, request, key):
    prompt, _ = validate_request(request, VOCAB_SIZE, POSITIONS)
    call = Request(
        url.rstrip("/") + "/v1/ts03/completions",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(call, timeout=300) as response:
        receipt = json.load(response)
    result = verify_signed_receipt(receipt, prompt, WEIGHT_DIGEST, key, expected_request=request)
    if not result["accepted"]:
        raise ValueError(result["failed_check"])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key", required=True, help="independently pinned provider public key in hex")
    parser.add_argument("--prompt", required=True, help="comma-separated prompt IDs")
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--proof", type=Path, help="optional challenger TS03B bundle")
    args = parser.parse_args()
    request = {
        "prompt_tokens": [int(t) for t in args.prompt.split(",")],
        "max_tokens": args.count,
        "nonce": secrets.token_hex(32),
    }
    receipt = fetch(args.url, request, args.key)
    result = {"status": "signature_only"}
    if args.proof:
        result = verify_fraud_proof_against_receipt(
            receipt,
            request["prompt_tokens"],
            WEIGHT_DIGEST,
            args.key,
            ts03_bundle_bytes=args.proof.read_bytes(),
            expected_request=request,
        )
    print(json.dumps({"request": request, "receipt": receipt, "decision": result}, indent=2))
    if args.proof and result["status"] != "consistent":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

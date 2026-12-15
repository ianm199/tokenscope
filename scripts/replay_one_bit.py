"""Reproduce the browser experiment with the pinned SmolLM2 CPU checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.prove_smollm2_l4 import PROVIDER_SEED, quantize_model_int4_copy
from tokenscope.smollm2_loader import MinimalHFTokenizer
from tokenscope.ts03_model import WEIGHT_DIGEST, check_files, load_reference
from tokenscope.ts03_protocol import forward_with_witness_ts03
from tokenscope.ts03_receipt import issue_signed_receipt
from tokenscope.ts03_service import greedy_reference

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "webgpu/wasm/one-bit.json"


def trace(model, prompt, candidate):
    # A causal pass checks every choice on its own prefix. Regenerate divergent suffixes.
    witness = forward_with_witness_ts03(model, prompt + candidate[:-1])
    if witness["logits_q14"][len(prompt) - 1 :].argmax(1).tolist() != candidate:
        candidate, _ = greedy_reference(model, prompt, len(candidate))
        witness = forward_with_witness_ts03(model, prompt + candidate[:-1])
    scores = witness["logits_q14"]
    if scores[len(prompt) - 1 :].argmax(1).tolist() != candidate:
        raise ValueError("non-greedy continuation")
    return candidate, scores, np.stack([layer["res_out"] for layer in witness["layers"]])


def generate(directory):
    model = load_reference(directory)
    tok = MinimalHFTokenizer(directory / "tokenizer.json")
    meta = json.loads((ROOT / "vectors/honest_smollm2_30l_meta.json").read_text())
    archive = json.loads((ROOT / "vectors/smollm2_30l_receipts_and_attacks.json").read_text())
    prompt = meta["prompt_tokens"]
    tokens, ref, residuals = trace(model, prompt, meta["gen_tokens"])
    if tokens != meta["gen_tokens"]:
        raise ValueError("reference diverged from the proof")
    cases = {}
    # Cached IDs save repeated decoding. trace() checks all argmax choices before using them.
    cache = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}

    def record(name, run, tick, archived=None):
        ids, scores, hidden = run
        # The public test signer claims the original digest in every scenario.
        receipt = issue_signed_receipt(
            PROVIDER_SEED, WEIGHT_DIGEST, prompt, ids, scores, model.vocab_size,
            timestamp_ms=1797280000000 + tick,
        )
        if archived and receipt["signature_hex"] != archived["signature_hex"]:
            raise ValueError(f"{name} failed to reproduce the archived receipt")
        del receipt["issue_ms"]
        match = next((i for i, pair in enumerate(zip(ids, tokens)) if pair[0] != pair[1]), len(ids))
        # Compare positions through the first different choice, before the inputs diverge.
        n = min(len(prompt) + match, len(ref))
        # Stable sort preserves lowest-ID tie breaking at the decision boundary.
        rankings = []
        for row in scores[len(prompt) - 1 :]:
            best = np.argsort(-row, kind="stable")[:3]
            rankings.append([[int(i), tok.decode([i]), int(row[i])] for i in best])
        cases[name] = {
            "rankings": rankings,
            "receipt": receipt,
            "tokens": [tok.decode([token]) for token in ids],
            "layer_changes": np.count_nonzero(hidden[:, :n] != residuals[:, :n], axis=(1, 2)).tolist(),
            "score_changes": np.count_nonzero(scores[:n] != ref[:n], axis=1).tolist(),
        }
        print(name, ids, sum(cases[name]["score_changes"]), flush=True)

    record("original", (tokens, ref, residuals), 0, archive["honest_receipt"])
    weight = model.layers[17]["down_proj_w"].view(np.uint8)
    if weight[0, 351] != 0:
        raise ValueError("unexpected reference byte")
    for bit in range(8):
        weight[0, 351] = 1 << bit
        archived = archive["live_l17_1bit_tamper"]["receipt"] if bit == 0 else None
        candidate = cache.get(f"bit{bit}", {}).get("receipt", {}).get("gen_tokens", tokens)
        if len(candidate) != len(tokens):
            raise ValueError("wrong number of candidate IDs")
        record(f"bit{bit}", trace(model, prompt, candidate), 1 if bit == 0 else bit + 2, archived)
    weight[0, 351] = 0
    coarse = archive["live_int4_downgrade"]
    record("int4", trace(quantize_model_int4_copy(model), prompt, coarse["gen_tokens"]), 2,
           coarse["receipt"])
    return json.dumps(cases, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="SmolLM2 checkpoint directory")
    parser.add_argument("--download", action="store_true", help="fetch missing checkpoint files")
    parser.add_argument("--write", action="store_true", help="replace the browser fixtures")
    args = parser.parse_args()
    if args.download:
        check_files(args.directory, download=True)
    contents = generate(args.directory)
    if args.write:
        OUTPUT.write_text(contents)
    elif contents != OUTPUT.read_text():
        raise SystemExit("Replay differs from the browser fixtures")
    else:
        print("All records reproduced")

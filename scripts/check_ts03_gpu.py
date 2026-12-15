"""Exercise the published statement with a fresh CUDA commitment or serving run."""

import hashlib
import json
import time
from pathlib import Path

from tokenscope.ts03_model import WEIGHT_DIGEST, check_files, load_reference


def prove(model):
    from tokenscope.ts03_codec import serialize_ts03_bundle
    from tokenscope.ts03_protocol import prove_ts03_inference
    from tokenscope.ts03_weights import PublicWeightCommitment

    meta = json.loads(Path("vectors/honest_smollm2_30l_meta.json").read_text())
    start = time.perf_counter()
    weights = PublicWeightCommitment(model, use_cuda=True)
    print("Weight commitment", weights.model_weight_digest, time.perf_counter() - start, flush=True)
    assert weights.model_weight_digest == WEIGHT_DIGEST
    proof = prove_ts03_inference(
        model, weights, meta["prompt_tokens"], meta["gen_tokens"], use_cuda=True, verbose=True
    )
    data = serialize_ts03_bundle(proof)
    digest = hashlib.sha256(data).hexdigest()
    print("TS03 proof", len(data), digest, flush=True)
    assert digest == "5106fc645f3bc308613e2bd0513507062fd8f61ec7fab0fa10da0b5d8bdec9fd"


def check_commitment():
    """Force several chunks in a commitment small enough for the CPU oracle."""
    from unittest.mock import patch

    import numpy as np

    from tokenscope.ts03_basefold import BaseFoldCommitment
    from tokenscope.ts03_cuda_pcs import CudaBaseFoldCommitment

    for n in [16, 128, 4096]:
        values = np.random.default_rng(73).integers(0, 2**61 - 1, size=n, dtype=np.uint64)
        expected = BaseFoldCommitment(values)
        with patch("tokenscope.ts03_cuda_pcs.HASH_CHUNK", 256):
            gpu = CudaBaseFoldCommitment(values)
        assert gpu.root == expected.root, n
    print("CPU and CUDA commitment roots agree at 16, 128 and 4096 elements", flush=True)


def check_loader(directory, reference):
    """Load the original checkpoint through the Hugging Face serving constructor."""
    from types import SimpleNamespace

    import torch
    from safetensors.torch import load_file

    from tokenscope.quant_engine import ExactInt8QwenModel, quantize_weight_per_channel

    cfg = SimpleNamespace(**json.loads((directory / "config.json").read_text()))
    state = load_file(str(directory / "model.safetensors"))

    def module(name):
        return SimpleNamespace(weight=state[name + ".weight"], bias=state.get(name + ".bias"))

    def layer(i):
        prefix = f"model.layers.{i}."

        def block(group, names):
            return SimpleNamespace(**{k: module(prefix + group + "." + k) for k in names})

        return SimpleNamespace(
            input_layernorm=module(prefix + "input_layernorm"),
            post_attention_layernorm=module(prefix + "post_attention_layernorm"),
            self_attn=block("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            mlp=block("mlp", ["gate_proj", "up_proj", "down_proj"]),
        )

    hf = SimpleNamespace(
        config=cfg,
        model=SimpleNamespace(
            layers=[layer(i) for i in range(cfg.num_hidden_layers)],
            embed_tokens=module("model.embed_tokens"),
            norm=module("model.norm"),
        ),
        lm_head=module("model.embed_tokens"),
    )
    engine = ExactInt8QwenModel(hf, max_seq_len=64)
    assert engine.model_digest == reference.model_digest
    print("HF loader and CPU reference tensor digests agree", flush=True)
    source = state["model.embed_tokens.weight"][:256]
    w, scale = quantize_weight_per_channel(source, chunk_rows=33)
    f64 = source.double()
    step = f64.abs().amax(1).clamp(min=1e-7) / 127
    assert torch.equal(w, (f64 / step[:, None]).round().clamp(-127, 127).to(torch.int8))
    assert torch.equal(scale, (step * 2**22).round().clamp(1, 2**30 - 1).int())
    print("Qwen float64 control passed", flush=True)


def serve(model, device="cuda"):
    import secrets
    import urllib.request

    import numpy as np
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from tokenscope.server import start_server_thread
    from tokenscope.ts03_receipt import (
        verify_fraud_proof_against_receipt,
        verify_signed_receipt,
    )
    from tokenscope.ts03_service import ReceiptService

    svc = ReceiptService(model, Ed25519PrivateKey.generate(), device)
    pub = svc.health()["provider_pubkey_hex"]
    cases = json.loads(Path("vectors/smollm2_parity.json").read_text())
    assert len(cases) == 16
    ref = json.loads(Path("vectors/honest_smollm2_30l_meta.json").read_text())
    if device != "cpu":
        for case in cases:
            ids, scores = svc.generate(case["prompt"], len(case["gen"]))
            assert ids == case["gen"], case["prompt"]
            assert (
                hashlib.sha256(scores.cpu().numpy().astype("<i4").tobytes()).hexdigest()
                == case["sha256"]
            )
            req = {
                "prompt_tokens": case["prompt"],
                "max_tokens": len(ids),
                "nonce": secrets.token_hex(32),
            }
            receipt = svc.complete(req)
            from tokenscope.ts03_receipt import (
                compute_logits_eval_fp,
                derive_receipt_fp_point,
            )

            v, s, _ = derive_receipt_fp_point(WEIGHT_DIGEST, case["prompt"], ids, model.vocab_size)
            assert (
                list(map(str, compute_logits_eval_fp(scores.cpu().numpy(), v, s)))
                == receipt["eval_fp_str"]
            )
        for size in (2, 64):
            case = {"prompt_tokens": [504] * size, "max_tokens": 1, "nonce": secrets.token_hex(32)}
            receipt = svc.complete(case)
            ids, scores = svc.generate(case["prompt_tokens"], 1)
            v, s, _ = derive_receipt_fp_point(
                WEIGHT_DIGEST, case["prompt_tokens"], ids, model.vocab_size
            )
            assert scores.shape[0] == size
            assert (
                list(map(str, compute_logits_eval_fp(scores.cpu().numpy(), v, s)))
                == receipt["eval_fp_str"]
            )
        print("Minimum and maximum position fingerprints agree", flush=True)
        print(
            "All 16 completions, full score arrays and fingerprints match the CPU reference", flush=True
        )

    http, port = start_server_thread(svc)
    times = []
    issue = []
    try:
        for _ in range(1 if device == "cpu" else 20):
            request = {
                "prompt_tokens": ref["prompt_tokens"],
                "max_tokens": len(ref["gen_tokens"]),
                "nonce": secrets.token_hex(32),
            }
            start = time.perf_counter()
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/ts03/completions", json.dumps(request).encode(), timeout=300
            ) as response:
                receipt = json.load(response)
            times.append(1000 * (time.perf_counter() - start))
            issue.append(receipt["issue_ms"])
            assert receipt["gen_tokens"] == ref["gen_tokens"]
            assert receipt["eval_fp_str"] == ref["eval_fp_str"]
            assert verify_signed_receipt(
                receipt, ref["prompt_tokens"], WEIGHT_DIGEST, pub, expected_request=request
            )["accepted"]
    finally:
        http.shutdown()
        http.server_close()
    print("Times ms", json.dumps({"http": times, "issue": issue}), flush=True)
    print("Live receipt", json.dumps({"request": request, "receipt": receipt}), flush=True)
    print(
        "p50/p95 ms",
        {
            "http": np.percentile(times, [50, 95]).tolist(),
            "issue": np.percentile(issue, [50, 95]).tolist(),
        },
        flush=True,
    )
    if device == "cpu":
        result = verify_fraud_proof_against_receipt(
            receipt,
            ref["prompt_tokens"],
            WEIGHT_DIGEST,
            pub,
            ts03_bundle_bytes=Path("vectors/honest_smollm2_30l.ts03b").read_bytes(),
            expected_request=request,
        )
        assert result["reason"] == "receipt_consistent_with_verified_ts03_proof", result
        print(result, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["serve", "prove", "cpu"])
    parser.add_argument("--directory", type=Path, default=Path("smol"))
    args = parser.parse_args()
    if args.mode != "cpu":
        import cupy as cp

        print(cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
    check_files(args.directory, download=True)
    model = load_reference(args.directory)
    print("Tensor digest", model.model_digest, flush=True)
    if args.mode == "prove":
        prove(model)
    else:
        if args.mode == "serve":
            check_commitment()
            check_loader(args.directory, model)
        serve(model, "cpu" if args.mode == "cpu" else "cuda")

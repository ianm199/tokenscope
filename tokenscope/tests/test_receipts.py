"""Regression tests for the pinned TS03 receipt and client contract."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tokenscope.server import start_server_thread
from tokenscope.ts03_capacity import commitment_bytes
from tokenscope.ts03_client import fetch
from tokenscope.ts03_model import WEIGHT_DIGEST
from tokenscope.ts03_receipt import (
    P,
    issue_greedy_receipt,
    validate_request,
    verify_fraud_proof_against_receipt,
    verify_signed_receipt,
)
from tokenscope.ts03_service import ReceiptService
from tokenscope.weight_quantization import quantize_rows

VECTORS = Path(__file__).resolve().parents[2] / "vectors"
DEMO = json.loads((VECTORS / "smollm2_30l_receipts_and_attacks.json").read_text())["honest_receipt"]
PROMPT = [504, 3575, 282, 4649, 314]
REQUEST = {"prompt_tokens": [3, 2], "max_tokens": 2, "nonce": "ab" * 32}


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.private = Ed25519PrivateKey.generate()
        self.scores = np.arange(24, dtype=np.int32).reshape(3, 8)
        self.receipt = self.issue(REQUEST)
        self.key = self.receipt["provider_pubkey_hex"]

    def issue(self, request):
        return issue_greedy_receipt(self.private, WEIGHT_DIGEST, request, [7, 7], self.scores, 8)

    def check(self, receipt, request=REQUEST):
        return verify_signed_receipt(
            receipt, request["prompt_tokens"], WEIGHT_DIGEST, self.key, expected_request=request
        )["accepted"]

    def test_request_binding(self):
        self.assertTrue(self.check(self.receipt))
        self.assertEqual(self.receipt["receipt_wire_bytes"], 248)
        for change in (
            {"prompt_tokens": [1, 2]},
            {"max_tokens": 3},
            {"nonce": "bb" * 32},
            {"temperature": 0},
            {"seed": 0},
            {"stop_on_eos": False},
            {"top_p": 1},
        ):
            self.assertFalse(self.check(self.receipt, REQUEST | change))
        self.assertFalse(
            verify_signed_receipt(self.receipt, [3, 2], WEIGHT_DIGEST, self.key)["accepted"]
        )
        self.assertFalse(
            verify_signed_receipt(
                DEMO, PROMPT, WEIGHT_DIGEST, DEMO["provider_pubkey_hex"], expected_request=REQUEST
            )["accepted"]
        )

    def test_cached_resigning_is_possible(self):
        second = REQUEST | {"nonce": "cd" * 32}
        self.assertFalse(self.check(self.receipt, second))
        self.assertTrue(self.check(self.issue(second), second))

    def test_malformed(self):
        fp = self.receipt["eval_fp_str"]
        for field, values in {
            "prompt_len": [2.0, True, "2"],
            "gen_tokens": [[7.0, 7], [True, 7], [7.25, 7], ["7", 7], [], None, {}, [-1, 7], [2**31, 7]],
            "nonce": [None, "", "01" * 32],
            "timestamp_ms": [float(self.receipt["timestamp_ms"]), 1 << 64, False],
            "sampling_seed": [False, 0.0, "0", 1, -1],
            "eval_fp_str": [["0" + fp[0], fp[1]], [str(P), "1"], [None, None], [1, 1], []],
            "eval_fp": [list(map(int, fp))],
            "provider_pubkey_hex": ["ff" * 32],
            "model_weight_digest": ["ff" * 32],
            "signature_hex": ["00" * 64, self.receipt["signature_hex"] + " ", None],
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    self.assertFalse(self.check(self.receipt | {field: value}))

    def test_legacy_requires_canonical_integers(self):
        def verify(r):
            return verify_signed_receipt(r, PROMPT, WEIGHT_DIGEST, DEMO["provider_pubkey_hex"])[
                "accepted"
            ]

        self.assertTrue(verify(DEMO))
        self.assertFalse(verify(DEMO | {"gen_tokens": [7042.25] + DEMO["gen_tokens"][1:]}))
        self.assertFalse(verify(DEMO | {"eval_fp": DEMO["eval_fp_str"]}))
        self.assertFalse(verify(DEMO | {"prompt_len": 5.5}))

    def test_verdict_states(self):
        def decide(receipt, proof):
            return verify_fraud_proof_against_receipt(
                receipt,
                [3, 2],
                WEIGHT_DIGEST,
                self.key,
                ts03_bundle_bytes=proof,
                expected_request=REQUEST,
            )["status"]

        self.assertEqual(decide(self.receipt, b"bad"), "inconclusive")
        self.assertEqual(decide(self.receipt, None), "inconclusive")
        self.assertEqual(decide(self.receipt | {"nonce": "ab"}, None), "rejected")

    def test_dimensions(self):
        for change in (
            {"max_tokens": 0},
            {"max_tokens": 1.0},
            {"max_tokens": 64},
            {"prompt_tokens": [8]},
            {"prompt_tokens": []},
            {"nonce": "XY" * 32},
        ):
            with self.assertRaises(ValueError):
                validate_request(REQUEST | change, 8, 64)
        with self.assertRaises(ValueError):
            self.issue(REQUEST | {"max_tokens": 3})
        with self.assertRaises(ValueError):
            issue_greedy_receipt(self.private, WEIGHT_DIGEST, REQUEST, [7, 7], self.scores[1:], 8)

    def test_http(self):
        from types import SimpleNamespace

        with patch("tokenscope.ts03_service.MANIFEST", {"tensor_digest": "test", "model": "fixture"}):
            ref = SimpleNamespace(vocab_size=8, compute_digest=lambda: "test")
            service = ReceiptService(ref, self.private, "cpu")
            service.generate = lambda prompt, count: ([7, 7], self.scores)
            server, port = start_server_thread(service)
            base = f"http://127.0.0.1:{port}"
            try:
                self.assertTrue(self.check(fetch(base, REQUEST, self.key)))
                with self.assertRaises(ValueError):
                    fetch(base, REQUEST, "00" * 32)
                for invalid in [
                    b'{"nonce":"x","nonce":"y"}',
                    b"{",
                    b"[]",
                    json.dumps(REQUEST | {"seed": 0}).encode(),
                ]:
                    with self.assertRaises(HTTPError) as error:
                        urlopen(base + "/v1/ts03/completions", invalid, timeout=3)
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
            finally:
                server.shutdown()
                server.server_close()

    def test_wrong_model(self):
        from tokenscope.ts02_protocol import ExactInt8CpuModel

        model = ExactInt8CpuModel(n_layers=2, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=7)
        with patch("tokenscope.ts03_service.MANIFEST", {"tensor_digest": model.compute_digest()}):
            ReceiptService(model, self.private, "cpu")
            model.layers[0]["q_proj_mw"][0] += 1
            with self.assertRaises(ValueError):
                ReceiptService(model, self.private, "cpu")

    def test_capacity(self):
        self.assertEqual(commitment_bytes(1 << 29), (12 << 30) + (64 << 20))
        for n in [0, 3, 1 << 32, 1 << 34]:
            with self.assertRaises(ValueError):
                commitment_bytes(n)

    def test_rounding(self):
        values = np.array([[0.0, 0.0, 0.0], [0.5, -0.5, 1.0]], dtype=np.float32)
        for family in ("llama", "qwen2"):
            q, scale = quantize_rows(values, model_type=family)
            self.assertEqual(q.tolist(), [[0, 0, 0], [64, -64, 127]])
            self.assertEqual(scale.tolist(), [1, 33026])

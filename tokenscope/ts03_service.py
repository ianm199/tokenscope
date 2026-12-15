"""Fixed-length greedy TS03 serving for the pinned public checkpoint."""

from threading import Lock

from tokenscope.ts03_model import MANIFEST, POSITIONS, WEIGHT_DIGEST
from tokenscope.ts03_receipt import issue_greedy_receipt, validate_request


def greedy_reference(model, prompt, count):
    from tokenscope.ts03_protocol import forward_with_witness_ts03

    output = []
    for _ in range(count):
        scores = forward_with_witness_ts03(model, prompt + output)["logits_q14"]
        output.append(int(scores[-1].argmax()))
    return output, scores


class ReceiptService:
    def __init__(self, reference, key, device="cuda"):
        if reference.compute_digest() != MANIFEST["tensor_digest"]:
            raise ValueError("unexpected serving tensors")
        self.key = key
        self.lock = Lock()
        self.cpu = device == "cpu"
        if self.cpu:
            self.model = reference
        else:
            from tokenscope.quant_engine import ExactInt8QwenModel

            self.model = ExactInt8QwenModel.from_reference(reference, device)
            self.cache = self.model.allocate_kv_cache(1, POSITIONS)
            self.model.ensure_decode_graph(self.cache)

    def generate(self, prompt, count):
        if self.cpu:
            return greedy_reference(self.model, prompt, count)

        generated, _, rows = self.model.generate_batch(
            [prompt],
            max_new_tokens=count,
            kv_cache=self.cache,
            return_logits=True,
            include_prompt_logits=True,
        )
        return generated[0], rows[0]

    def complete(self, request):
        prompt, count = validate_request(request, self.model.vocab_size, POSITIONS)
        with self.lock:
            generated, logits = self.generate(prompt, count)
            return issue_greedy_receipt(
                self.key, WEIGHT_DIGEST, request, generated, logits, self.model.vocab_size
            )

    def health(self):
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        return {
            "status": "ok",
            "model": MANIFEST["model"],
            "model_weight_digest": WEIGHT_DIGEST,
            "provider_pubkey_hex": self.key.public_key()
            .public_bytes(Encoding.Raw, PublicFormat.Raw)
            .hex(),
            "max_positions": POSITIONS,
            "spec_version": "TS03R2",
        }

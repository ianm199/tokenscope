"""
Drop-In vLLM Integration Seam & OpenRouter Post-Hoc Audit Protocol (Bucket 1 / B1-5).

Demonstrates the exact 3 seams needed to add 1%-cost cryptographic Proof-of-Inference to vLLM
without touching the hot decode loop or CUDAGraphs:
  1. ExactInt8PoILinearMethod — associative int8 x int8 -> int32 linear layer matching TS01 spec
  2. PoIRequestRingBuffer     — bounded ring buffer holding completed (request_id, prompt_ids, gen_ids)
                                for 60 s so OpenRouter can issue unannounced post-hoc audit challenges
  3. PoIAuditSidecar          — out-of-band prover worker running 1 single parallel causal-prefill
                                replay + TS01 prover on challenged requests (0% tax on unaudited traffic!)
"""
import base64
import collections
import threading
import time
import torch
from tokenscope.quant_engine import exact_linear_q14, quantize_weight_per_channel
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.prover import prove_completion


class ExactInt8PoILinearMethod:
    """
    Matches vLLM's LinearMethodBase interface (`process_weights_after_loading`, `apply`)
    so vLLM serves exact-INT8 associative numerics bit-identical to single-pass causal prefill.
    """
    def __init__(self, layer_name: str):
        self.layer_name = layer_name
        self.w_i8 = None
        self.mult_w_q22 = None
        self.bias_q14 = None

    def process_weights_after_loading(self, weight: torch.Tensor, bias: torch.Tensor = None):
        self.w_i8, self.mult_w_q22 = quantize_weight_per_channel(weight)
        if bias is not None:
            self.bias_q14 = torch.round(bias.detach().float() * 16384.0).to(torch.int32).to(weight.device).contiguous()

    def apply(self, x_q14: torch.Tensor) -> torch.Tensor:
        return exact_linear_q14(x_q14, self.w_i8, self.mult_w_q22, self.bias_q14)


class PoIRequestRingBuffer:
    """Bounded TTL cache of completed request trajectories awaiting unannounced post-hoc challenges."""
    def __init__(self, max_entries: int = 4096, ttl_seconds: float = 60.0):
        self._lock = threading.Lock()
        self._max = max_entries
        self._ttl = ttl_seconds
        self._store = collections.OrderedDict()

    def record(self, request_id: str, prompt_tokens: list, gen_tokens: list):
        now = time.monotonic()
        with self._lock:
            self._store[request_id] = (now, list(prompt_tokens), list(gen_tokens))
            self._store.move_to_end(request_id)
            while len(self._store) > self._max:
                self._store.popitem(last=False)
            self._evict_expired(now)

    def get(self, request_id: str):
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            item = self._store.get(request_id)
            if item is None:
                return None
            return item[1], item[2]

    def _evict_expired(self, now: float):
        while self._store:
            k, (ts, _, _) = next(iter(self._store.items()))
            if now - ts > self._ttl:
                self._store.popitem(last=False)
            else:
                break


class PoIAuditSidecar:
    """
    Out-of-band audit worker attached to vLLM's OpenAI API server.
    Handles POST /v1/audit/prove {request_id} on ~1% of completed requests using one parallel prefill pass.
    """
    def __init__(self, exact_model, ring_buffer: PoIRequestRingBuffer):
        self.model = exact_model
        self.ring = ring_buffer
        self.engine = CudaM61Engine(max_k_pad=32768)
        self._lock = threading.Lock()

    def prove_request(self, request_id: str) -> dict:
        entry = self.ring.get(request_id)
        if entry is None:
            raise KeyError(f"request_id {request_id} expired or unknown")
        prompt_tokens, gen_tokens = entry
        with self._lock:
            proof_bytes, stats = prove_completion(self.model, prompt_tokens, gen_tokens, engine=self.engine)
        return {
            "request_id": request_id,
            "model_digest": self.model.model_digest,
            "proof_format": "TS01",
            "proof_b64": base64.b64encode(proof_bytes).decode("ascii"),
            "stats": stats,
        }

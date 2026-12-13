"""
Out-of-Tree vLLM Plugin for TokenScope (Zero vLLM Fork Required).

Registered via pyproject.toml entry point:
  [project.entry-points."vllm.general_plugins"]
  tokenscope = "tokenscope.vllm_plugin:register"

Usage once installed alongside vLLM:
  vllm serve Qwen/Qwen2.5-7B-Instruct --quantization tokenscope_int8
"""
import base64
import collections
import threading
import time
import torch
from tokenscope.quant_engine import exact_linear_q14, quantize_weight_per_channel
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.prover import prove_completion


class TokenScopeLinearMethod:
    """Drop-in vLLM LinearMethodBase using associative exact int8xint8->int32 + Q22 epilogue."""
    def __init__(self, quant_config=None):
        self.quant_config = quant_config

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype, **extra):
        total_out = sum(output_partition_sizes)
        layer.register_parameter("weight", torch.nn.Parameter(torch.empty(total_out, input_size_per_partition, dtype=params_dtype), requires_grad=False))

    def process_weights_after_loading(self, layer):
        w_i8, mw = quantize_weight_per_channel(layer.weight.data)
        layer.ts_w_i8 = w_i8
        layer.ts_mw_q22 = mw
        if getattr(layer, "bias", None) is not None:
            layer.ts_bias_q14 = torch.round(layer.bias.data.float() * 16384.0).to(torch.int32).to(w_i8.device).contiguous()
        else:
            layer.ts_bias_q14 = None

    def apply(self, layer, x_q14: torch.Tensor, bias=None) -> torch.Tensor:
        b = getattr(layer, "ts_bias_q14", None)
        return exact_linear_q14(x_q14, layer.ts_w_i8, layer.ts_mw_q22, b)


class TokenScopeRequestRingBuffer:
    """Bounded TTL cache storing completed (request_id, prompt_ids, gen_ids) for post-hoc audits."""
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
            self._evict(now)

    def get(self, request_id: str):
        now = time.monotonic()
        with self._lock:
            self._evict(now)
            item = self._store.get(request_id)
            return None if item is None else (item[1], item[2])

    def _evict(self, now: float):
        while self._store:
            _, (ts, _, _) = next(iter(self._store.items()))
            if now - ts > self._ttl:
                self._store.popitem(last=False)
            else:
                break


class TokenScopeAuditSidecar:
    """Out-of-band prover mounted at POST /v1/audit/prove on vLLM's OpenAI FastAPI app."""
    def __init__(self, exact_model, ring: TokenScopeRequestRingBuffer):
        self.model = exact_model
        self.ring = ring
        self.engine = CudaM61Engine(max_k_pad=32768)
        self._lock = threading.Lock()

    def prove_request(self, request_id: str) -> dict:
        entry = self.ring.get(request_id)
        if entry is None:
            raise KeyError(f"Unknown or expired request_id: {request_id}")
        prompt_tokens, gen_tokens = entry
        with self._lock:
            proof_bytes, stats = prove_completion(self.model, prompt_tokens, gen_tokens, engine=self.engine)
        return {
            "request_id": request_id,
            "version": "TS01",
            "model_digest": self.model.model_digest,
            "proof_b64": base64.b64encode(proof_bytes).decode("ascii"),
            "stats": stats,
        }


def mount_fastapi_audit_route(app, sidecar: TokenScopeAuditSidecar):
    """Mounts POST /v1/audit/prove directly onto vLLM's FastAPI OpenAI API server."""
    @app.post("/v1/audit/prove")
    async def tokenscope_audit_prove(payload: dict):
        return sidecar.prove_request(payload["request_id"])


def register():
    """
    vLLM general_plugins entry point. Registers `--quantization tokenscope_int8`
    if vLLM is installed in the current environment; no-op otherwise.
    """
    try:
        from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
        from vllm.model_executor.layers.quantization import register_quantization_config

        @register_quantization_config("tokenscope_int8")
        class TokenScopeInt8Config(QuantizationConfig):
            def get_name(self) -> str:
                return "tokenscope_int8"

            def get_supported_act_dtypes(self):
                return [torch.int8, torch.int32, torch.bfloat16]

            @classmethod
            def get_min_capability(cls) -> int:
                return 75  # Turing+ INT8 Tensor Cores & __dp4a

            @staticmethod
            def get_config_filenames():
                return []

            @classmethod
            def from_config(cls, config):
                return cls()

            def get_quant_method(self, layer, prefix: str):
                return TokenScopeLinearMethod(self)

        return True
    except ImportError:
        return False

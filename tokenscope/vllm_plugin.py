"""
Out-of-Tree vLLM Integration for TokenScope Exact-INT8 Deterministic Serving.

Why a full model-level wrapper (not only a LinearMethod):
  Stock vLLM's Qwen2ForCausalLM executes RMSNorm, RoPE, SiLU, and PagedAttention in
  floating point (BF16/FP16). To preserve 0-bit parity with TokenScope's deterministic
  single-pass causal-prefill replay auditor, every layer operation must execute in
  exact TS02 integer arithmetic.

This module provides:
  1. TokenScopeQwen2VllmAdapter — runs exact-INT8 TS02 prefill/decode inside a vLLM
     serving process and returns exact representable float32 logits (logits_q14 / 16384.0)
     whose argmax is 0-bit identical to int32 logits.
  2. TokenScopeLinearMethod     — exact int8 x int8 -> int32 + Q22 linear op matching
     vLLM's LinearMethodBase interface for standalone linear parity testing.
  3. TokenScopeReplaySidecar    — bounded TTL ring buffer + POST /v1/audit/replay route
     for unannounced post-hoc deterministic replay auditing on a vLLM FastAPI app.
"""
import collections
import threading
import time
import torch
from tokenscope.quant_engine import ExactInt8QwenModel, exact_linear_q14, quantize_weight_per_channel
from tokenscope.replay_auditor import replay_verify_completion


class TokenScopeLinearMethod:
    """Exact int8 x int8 -> int32 + Q22 linear layer matching vLLM's LinearMethodBase shape."""
    def __init__(self, quant_config=None):
        self.quant_config = quant_config

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype, **extra):
        total_out = sum(output_partition_sizes)
        layer.register_parameter(
            "weight",
            torch.nn.Parameter(torch.empty(total_out, input_size_per_partition, dtype=params_dtype), requires_grad=False),
        )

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
    """Bounded TTL cache storing completed request transcripts for post-hoc replay audits."""
    def __init__(self, max_entries: int = 4096, ttl_seconds: float = 300.0):
        self._lock = threading.Lock()
        self._max = max_entries
        self._ttl = ttl_seconds
        self._store = collections.OrderedDict()

    def record(
        self,
        request_id: str,
        prompt_tokens: list,
        gen_tokens: list,
        temp_q10: int = 0,
        top_p_q14: int = 16384,
        client_seed: bytes = b"",
        eos_token_id: int = None,
        max_new_tokens: int = None,
        finish_reason: str = None,
    ):
        now = time.monotonic()
        with self._lock:
            self._store[request_id] = {
                "ts": now,
                "prompt_tokens": list(prompt_tokens),
                "gen_tokens": list(gen_tokens),
                "temp_q10": int(temp_q10),
                "top_p_q14": int(top_p_q14),
                "client_seed": client_seed,
                "eos_token_id": eos_token_id,
                "max_new_tokens": max_new_tokens,
                "finish_reason": finish_reason,
            }
            self._store.move_to_end(request_id)
            while len(self._store) > self._max:
                self._store.popitem(last=False)
            self._evict(now)

    def get(self, request_id: str):
        now = time.monotonic()
        with self._lock:
            self._evict(now)
            return self._store.get(request_id)

    def _evict(self, now: float):
        while self._store:
            _, rec = next(iter(self._store.items()))
            if now - rec["ts"] > self._ttl:
                self._store.popitem(last=False)
            else:
                break


class TokenScopeReplaySidecar:
    """Out-of-band sound deterministic replay auditor mounted at POST /v1/audit/replay."""
    def __init__(self, exact_model: ExactInt8QwenModel, ring: TokenScopeRequestRingBuffer):
        self.model = exact_model
        self.ring = ring
        self._lock = threading.Lock()

    def verify_request(self, request_id: str) -> dict:
        rec = self.ring.get(request_id)
        if rec is None:
            raise KeyError(f"Unknown or expired request_id: {request_id}")
        with self._lock:
            return replay_verify_completion(
                self.model,
                prompt_tokens=rec["prompt_tokens"],
                gen_tokens=rec["gen_tokens"],
                temp_q10=rec["temp_q10"],
                top_p_q14=rec["top_p_q14"],
                client_seed=rec["client_seed"],
                eos_token_id=rec["eos_token_id"],
                max_new_tokens=rec["max_new_tokens"],
                claimed_finish_reason=rec["finish_reason"],
            )


def mount_fastapi_replay_route(app, sidecar: TokenScopeReplaySidecar):
    """Mount POST /v1/audit/replay onto a FastAPI / vLLM OpenAI API server."""
    @app.post("/v1/audit/replay")
    async def tokenscope_audit_replay(payload: dict):
        return sidecar.verify_request(payload["request_id"])


def build_vllm_exact_model_class():
    """
    Construct a vLLM-compatible Qwen2ForCausalLM nn.Module backed by ExactInt8QwenModel.
    Can be registered out-of-tree via `vllm.ModelRegistry.register_model("Qwen2ForCausalLM", cls)`.
    """
    import torch.nn as nn

    class TokenScopeVllmQwen2ForCausalLM(nn.Module):
        is_attention_free = True

        def __init__(self, *, vllm_config=None, prefix: str = "", hf_config=None, **kwargs):
            super().__init__()
            self.vllm_config = vllm_config
            cfg = hf_config or (vllm_config.model_config.hf_config if vllm_config is not None else None)
            if cfg is None:
                raise ValueError("TokenScopeVllmQwen2ForCausalLM requires vllm_config or hf_config")
            self.config = cfg
            self.vocab_size = int(cfg.vocab_size)
            self.exact_model = None
            self._kv_cache = None
            self.ring = TokenScopeRequestRingBuffer()
            if vllm_config is not None:
                sched = getattr(vllm_config, "scheduler_config", None)
                max_seqs = getattr(sched, "max_num_seqs", 1) if sched is not None else 1
                if int(max_seqs) != 1:
                    raise ValueError(
                        f"TokenScopeVllmQwen2ForCausalLM requires max_num_seqs=1 (got {max_seqs}); "
                        "multi-sequence continuous batching is deferred to v0.3."
                    )
            max_len = int(vllm_config.model_config.max_model_len) if vllm_config is not None else getattr(cfg, "max_position_embeddings", 4096)
            if max_len > 4096:
                raise ValueError(
                    f"TokenScopeVllmQwen2ForCausalLM supports max_model_len <= 4096 (got {max_len}); "
                    "pass max_model_len=4096 or lower to vllm.LLM."
                )
            self._max_seq = max_len

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return input_ids

        def load_weights(self, weights):
            """
            Receive streamed HF (name, tensor) weights from vLLM's model loader, materialize
            an ExactInt8QwenModel on GPU (preserving tied embeddings), and drop float weights.
            """
            from transformers import Qwen2ForCausalLM
            state = {}
            loaded_names = set()
            for name, loaded_w in weights:
                loaded_names.add(name)
                state[name] = loaded_w.detach().to(dtype=torch.bfloat16, device="cpu")
            if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
                state["lm_head.weight"] = state["model.embed_tokens.weight"]
            hf_tmp = Qwen2ForCausalLM(self.config).to(dtype=torch.bfloat16)
            missing, unexpected = hf_tmp.load_state_dict(state, strict=False)
            unexpected_real = [k for k in unexpected if not k.endswith(".rotary_emb.inv_freq")]
            missing_real = [k for k in missing if not k.endswith(".rotary_emb.inv_freq")]
            if missing_real or unexpected_real:
                raise RuntimeError(
                    f"TokenScope vLLM weight mismatch: missing={missing_real[:5]}, unexpected={unexpected_real[:5]}"
                )
            if getattr(self.config, "tie_word_embeddings", False):
                hf_tmp.tie_weights()
            del state
            hf_tmp.eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.exact_model = ExactInt8QwenModel(hf_tmp, max_seq_len=self._max_seq, device=dev)
            self._kv_cache = self.exact_model.allocate_kv_cache(batch_size=1, max_seq_len=self._max_seq)
            if dev == "cuda":
                self.exact_model.ensure_decode_graph(self._kv_cache)
            del hf_tmp
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return loaded_names

        def record_completed_request(
            self,
            request_id: str,
            prompt_tokens: list,
            gen_tokens: list,
            *,
            temp_q10: int = 0,
            top_p_q14: int = 16384,
            client_seed: bytes = b"",
            eos_token_id=None,
            max_new_tokens=None,
            finish_reason: str = None,
        ):
            self.ring.record(
                request_id,
                prompt_tokens,
                gen_tokens,
                temp_q10=temp_q10,
                top_p_q14=top_p_q14,
                client_seed=client_seed,
                eos_token_id=eos_token_id,
                max_new_tokens=max_new_tokens,
                finish_reason=finish_reason,
            )

        def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs) -> torch.Tensor:
            """
            Single-sequence eager exact-INT8 Q14 forward pass for vLLM (requires max_num_seqs=1,
            enforce_eager=True, dtype="float32", generation_config="vllm", temperature=0.0).
            """
            assert self.exact_model is not None, "ExactInt8QwenModel not loaded"
            ids_1d = input_ids.reshape(-1).to(torch.long)
            pos_1d = positions.reshape(-1).to(torch.long)
            n = int(ids_1d.shape[0])
            if n == 0:
                return torch.empty((0, self.vocab_size), dtype=torch.float32, device=ids_1d.device)
            max_p = int(pos_1d.max().item())
            if max_p >= self._max_seq or int(pos_1d.min().item()) < 0:
                raise ValueError(f"Position out of ExactKVCache bounds [0, {self._max_seq}): max_pos={max_p}")
            if n > 1 and int(pos_1d[-1].item()) == 0:
                return torch.zeros((n, self.vocab_size), dtype=torch.float32, device=ids_1d.device)
            if int(pos_1d[0].item()) == 0:
                if n > 1 and int((pos_1d == 0).sum().item()) != 1:
                    raise ValueError(
                        "TokenScopeVllmQwen2ForCausalLM detected multiple concurrent prefills (pos==0); "
                        "pass max_num_seqs=1 to vllm.LLM."
                    )
                logits_q14 = self.exact_model.forward_fused_prefill(
                    ids_1d, kv_cache=self._kv_cache, seq_idx=0, logits_start=n - 1
                )
                out = torch.zeros((n, self.vocab_size), dtype=torch.float32, device=ids_1d.device)
                out[-1] = logits_q14[0].float() / 16384.0
                return out
            if n == 1:
                logits_q14 = self.exact_model.decode_step_batch(
                    ids_1d, pos_1d, kv_cache=self._kv_cache
                )
                return logits_q14.float() / 16384.0
            raise NotImplementedError(f"Chunked continuation not yet supported: n={n}, pos0={int(pos_1d[0])}")

        def compute_logits(self, hidden_states: torch.Tensor, sampling_metadata=None) -> torch.Tensor:
            return hidden_states

    return TokenScopeVllmQwen2ForCausalLM

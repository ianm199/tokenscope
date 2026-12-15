"""
TokenScope OpenAI-Compatible Deterministic Exact-INT8 Inference Server.

Exposes:
  POST /v1/ts03/completions  — Signed greedy token IDs in TS03 mode.
  POST /v1/chat/completions  — Fast CUDA-Graph exact-INT8 serving with chat templates,
                               EOS stopping, deterministic temperature/top_p/seed, and
                               X-TokenScope-Model-Digest header.
  POST /v1/audit/replay      — Sound deterministic single-pass causal-prefill replay audit
                               for any logged request_id or explicit (prompt_tokens, gen_tokens).
  GET  /health               — Readiness, model_id, and public model_digest.
"""
import collections
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tokenscope.ts03_service import ReceiptService


class BoundedAuditRingBuffer:
    """Thread-safe TTL + capacity-bounded ring buffer for recent completed requests."""
    def __init__(self, max_entries: int = 4096, ttl_seconds: float = 300.0):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entries = collections.OrderedDict()

    def _evict_locked(self, now: float):
        cutoff = now - self.ttl_seconds
        while self._entries:
            _, rec = next(iter(self._entries.items()))
            if rec["ts"] < cutoff or len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            else:
                break

    def put(self, req_id: str, record: dict):
        now = time.monotonic()
        rec = dict(record)
        rec["ts"] = now
        with self._lock:
            self._entries[req_id] = rec
            self._entries.move_to_end(req_id)
            self._evict_locked(now)

    def get(self, req_id: str):
        now = time.monotonic()
        with self._lock:
            self._evict_locked(now)
            return self._entries.get(req_id)


class VerifiableInferenceService:
    def __init__(
        self,
        model,
        tokenizer,
        cheat_mode: str = None,
        spoof_digest: str = None,
        max_history: int = 4096,
        ttl_seconds: float = 300.0,
        max_tokens_cap: int = 512,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.cheat_mode = cheat_mode
        self.spoof_digest = spoof_digest
        self.max_tokens_cap = int(max_tokens_cap)
        self.serve_lock = threading.Lock()
        self.history = BoundedAuditRingBuffer(max_entries=max_history, ttl_seconds=ttl_seconds)
        self._kv_b1 = self.model.allocate_kv_cache(batch_size=1, max_seq_len=min(2048, self.model.max_seq_len))
        self.model.ensure_decode_graph(self._kv_b1)

    def _tokenize_request(self, payload: dict):
        messages = payload.get("messages")
        if messages and hasattr(self.tokenizer, "apply_chat_template"):
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            if hasattr(ids, "get") and "input_ids" in ids:
                ids = ids["input_ids"]
            elif hasattr(ids, "input_ids"):
                ids = ids.input_ids
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]
        prompt = payload.get("prompt")
        if prompt is None and messages:
            prompt = "\n".join(str(m.get("content", "")) for m in messages)
        prompt = prompt or ""
        return [int(x) for x in self.tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()]

    def handle_chat(
        self,
        prompt: str = None,
        messages: list = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: str = "",
        stop_on_eos: bool = True,
    ):
        import torch

        req_id = f"req-{uuid.uuid4().hex[:12]}"
        payload = {"prompt": prompt, "messages": messages}
        prompt_tokens = self._tokenize_request(payload)
        p_t = torch.tensor(prompt_tokens, device=self.model.device, dtype=torch.long)

        temp_q10 = max(0, int(round(float(temperature) * 1024.0)))
        top_p_q14 = max(1, min(16384, int(round(float(top_p) * 16384.0))))
        client_seed = str(seed or "").encode("utf-8")
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if stop_on_eos else None

        max_tokens = int(max_tokens)
        if max_tokens < 1 or max_tokens > self.max_tokens_cap:
            raise ValueError(f"max_tokens must be in [1, {self.max_tokens_cap}], got {max_tokens}")
        needed = len(prompt_tokens) + max_tokens + 2
        if needed > self._kv_b1.max_seq_len:
            raise ValueError(
                f"prompt_tokens ({len(prompt_tokens)}) + max_tokens ({max_tokens}) exceeds "
                f"server max_seq_len ({self._kv_b1.max_seq_len})"
            )

        with self.serve_lock:
            kv = self._kv_b1
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_seqs, finish_reasons = self.model.generate_batch(
                [p_t],
                max_new_tokens=int(max_tokens),
                client_seeds=[client_seed],
                temp_q10=temp_q10,
                top_p_q14=top_p_q14,
                eos_token_id=eos_id,
                kv_cache=kv,
                use_cuda_graph=True,
                return_logits=False,
            )
            torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - t0) * 1000.0

        gen_toks = list(gen_seqs[0])
        finish_reason = finish_reasons[0]

        returned_gen = list(gen_toks)
        if self.cheat_mode == "output_token_forgery" and len(returned_gen) >= 1:
            returned_gen[-1] = (returned_gen[-1] + 137) % self.model.vocab_size
        elif self.cheat_mode == "early_truncation" and len(returned_gen) >= 4:
            returned_gen = returned_gen[: len(returned_gen) // 2]

        text = self.tokenizer.decode(returned_gen, skip_special_tokens=True)
        tok_per_sec = len(returned_gen) / max(decode_ms / 1000.0, 1e-6)
        audit_rec = {
            "prompt_tokens": prompt_tokens,
            "gen_tokens": returned_gen,
            "temp_q10": temp_q10,
            "top_p_q14": top_p_q14,
            "client_seed": client_seed.decode("utf-8", errors="replace"),
            "eos_token_id": eos_id,
            "max_new_tokens": int(max_tokens),
            "finish_reason": finish_reason,
            "decode_ms": round(decode_ms, 2),
            "tok_per_sec": round(tok_per_sec, 2),
        }
        self.history.put(req_id, audit_rec)

        return {
            "id": req_id,
            "object": "chat.completion",
            "model": self.model.model_id,
            "tokenscope_model_digest": self.spoof_digest or self.model.model_digest,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_tokens),
                "completion_tokens": len(returned_gen),
                "total_tokens": len(prompt_tokens) + len(returned_gen),
            },
            "tokenscope_audit": audit_rec,
        }

    def handle_audit_replay(self, payload: dict):
        """
        Local self-test and debugging replay endpoint.
        Independent auditing MUST run `replay_verify_completion` on the auditor's own GPU
        using client-held prompt text, tokenizer, chat template, and sampling parameters.
        """
        from tokenscope.replay_auditor import replay_verify_completion

        if "request_id" in payload:
            rec = self.history.get(payload["request_id"])
            if rec is None:
                raise KeyError(f"Unknown or expired request_id: {payload['request_id']}")
        else:
            rec = payload

        with self.serve_lock:
            return replay_verify_completion(
                self.model,
                prompt_tokens=rec["prompt_tokens"],
                gen_tokens=rec["gen_tokens"],
                temp_q10=int(rec.get("temp_q10", 0)),
                top_p_q14=int(rec.get("top_p_q14", 16384)),
                client_seed=str(rec.get("client_seed", "")).encode("utf-8"),
                eos_token_id=rec.get("eos_token_id"),
                max_new_tokens=rec.get("max_new_tokens"),
                claimed_finish_reason=rec.get("finish_reason"),
            )


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate request field")
    return obj


def start_server_thread(service: VerifiableInferenceService | ReceiptService, host="127.0.0.1", port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code, obj, extra_headers=None):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health" and isinstance(service, ReceiptService):
                self._send_json(200, service.health())
            elif self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": service.model.model_id,
                        "model_digest": service.spoof_digest or service.model.model_digest,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                if not 0 < ln <= 1 << 20:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(ln), object_pairs_hook=_unique_fields)
                if not isinstance(payload, dict):
                    raise ValueError("expected JSON object")
                if isinstance(service, ReceiptService):
                    if self.path != "/v1/ts03/completions":
                        self._send_json(404, {"error": "not found"})
                        return
                    self._send_json(200, service.complete(payload))
                    return
                if self.path == "/v1/chat/completions":
                    res = service.handle_chat(
                        prompt=payload.get("prompt"),
                        messages=payload.get("messages"),
                        max_tokens=int(payload.get("max_tokens", 64)),
                        temperature=float(payload.get("temperature", 0.0)),
                        top_p=float(payload.get("top_p", 1.0)),
                        seed=str(payload.get("seed", "")),
                        stop_on_eos=bool(payload.get("stop_on_eos", True)),
                    )
                    self._send_json(
                        200,
                        res,
                        extra_headers={"X-TokenScope-Model-Digest": res["tokenscope_model_digest"]},
                    )
                elif self.path == "/v1/audit/replay":
                    verdict = service.handle_audit_replay(payload)
                    self._send_json(200, verdict)
                else:
                    self._send_json(404, {"error": "not found"})
            except (ValueError, TypeError, KeyError) as e:
                self._send_json(400, {"error": str(e)})
            except Exception:
                import logging
                logging.exception("Completion failed")
                self._send_json(500, {"error": "inference failed"})


    srv = ThreadingHTTPServer((host, port), Handler)
    actual_port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, actual_port


def main():
    import argparse

    ap = argparse.ArgumentParser(description="TokenScope OpenAI-Compatible Exact-INT8 Inference Server (B=1)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Public HuggingFace Qwen2.5 model ID")
    mode.add_argument("--ts03-dir", help="Directory containing the pinned TS03 checkpoint")
    ap.add_argument("--signing-key", help="Path to the provider's raw 32-byte Ed25519 seed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--max-tokens-cap", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.ts03_dir:
        if not args.signing_key:
            ap.error("--ts03-dir requires --signing-key")
        from pathlib import Path
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from tokenscope.ts03_model import load_reference

        key = Ed25519PrivateKey.from_private_bytes(Path(args.signing_key).read_bytes())
        svc = ReceiptService(load_reference(args.ts03_dir), key, args.device)
    else:
        if args.signing_key:
            ap.error("--signing-key requires --ts03-dir")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from tokenscope.quant_engine import ExactInt8QwenModel

        tok = AutoTokenizer.from_pretrained(args.model)
        hf = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map=args.device)
        hf.eval()
        exact_model = ExactInt8QwenModel(hf, max_seq_len=args.max_seq_len, device=args.device)
        del hf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        svc = VerifiableInferenceService(exact_model, tok, max_tokens_cap=args.max_tokens_cap)
    srv, actual_port = start_server_thread(svc, host=args.host, port=args.port)
    print(f"TokenScope listening on http://{args.host}:{actual_port} model={svc.model.model_id}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()

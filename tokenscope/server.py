"""
Live OpenAI-Compatible Verifiable Inference Server (Bucket 1 / B1-4).

Exposes:
  POST /v1/chat/completions  — Fast exact-INT8 KV-cache serving with ZERO proving overhead on the hot path!
                               Returns completion + request_id + X-TokenScope-Model-Digest header.
  POST /v1/audit/prove       — Unannounced post-hoc OpenRouter audit endpoint!
                               Accepts {"request_id": "..."}, replays [prompt + generated] in ONE single
                               parallel causal-prefill pass, generates the complete 28-layer TS01 binary
                               proof (~676-722 KB), and returns it with exact timing metadata.
  GET  /health               — Readiness & public model digest.
"""
import base64
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.prover import prove_completion


class VerifiableInferenceService:
    def __init__(self, model, tokenizer, cheat_mode: str = None, spoof_digest: str = None):
        self.model = model
        self.tokenizer = tokenizer
        self.cheat_mode = cheat_mode
        self.spoof_digest = spoof_digest  # Allows red-team cheat modes to spoof honest header digest
        self.engine = CudaM61Engine(max_k_pad=32768)
        self.lock = threading.Lock()
        self.history = {}  # request_id -> {prompt_tokens, gen_tokens, decode_ms}

    def handle_chat(self, prompt: str, max_tokens: int = 32):
        req_id = f"req-{uuid.uuid4().hex[:12]}"
        p_ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0].to(self.model.device)
        with self.lock:
            t0 = time.perf_counter()
            gen_toks, _ = self.model.generate_greedy(p_ids, max_new_tokens=max_tokens)
            torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - t0) * 1000.0

        # Cheat 5 (output forgery): serve honestly, then tamper the LAST output token (outside seq_tokens!)
        # so the forgery must be caught by the cryptographic 151,936-vocab argmax proof, not seq_tokens!
        returned_gen = list(gen_toks)
        if self.cheat_mode == "output_token_forgery" and len(returned_gen) >= 1:
            returned_gen[-1] = (returned_gen[-1] + 137) % self.model.vocab_size

        text = self.tokenizer.decode(returned_gen, skip_special_tokens=True)
        self.history[req_id] = {
            "prompt_tokens": p_ids.detach().cpu().tolist(),
            "true_gen_tokens": list(gen_toks),
            "returned_gen_tokens": returned_gen,
            "decode_ms": round(decode_ms, 2),
        }
        return {
            "id": req_id,
            "model": self.model.model_id,
            "poi_model_digest": self.spoof_digest or self.model.model_digest,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": int(p_ids.numel()), "completion_tokens": len(returned_gen)},
            "poi_meta": {
                "prompt_tokens": self.history[req_id]["prompt_tokens"],
                "gen_tokens": returned_gen,
                "decode_ms": round(decode_ms, 2),
            },
        }

    def handle_audit_prove(self, req_id: str):
        rec = self.history.get(req_id)
        if rec is None:
            raise KeyError(f"Unknown request_id: {req_id}")
        with self.lock:
            orig_digest = self.model.model_digest
            if self.spoof_digest is not None:
                self.model.model_digest = self.spoof_digest
            try:
                override_gen = rec["returned_gen_tokens"] if self.cheat_mode == "output_token_forgery" else None
                proof_bytes, stats = prove_completion(
                    self.model,
                    rec["prompt_tokens"],
                    rec["true_gen_tokens"],
                    engine=self.engine,
                    override_gen_tokens=override_gen,
                )
            finally:
                self.model.model_digest = orig_digest

        return {
            "request_id": req_id,
            "proof_b64": base64.b64encode(proof_bytes).decode("ascii"),
            "stats": stats,
            "decode_ms": rec["decode_ms"],
        }


def start_server_thread(service: VerifiableInferenceService, host="127.0.0.1", port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model_digest": service.spoof_digest or service.model.model_digest})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
            try:
                if self.path == "/v1/chat/completions":
                    msgs = payload.get("messages", [])
                    prompt = msgs[-1]["content"] if msgs else payload.get("prompt", "")
                    max_tok = int(payload.get("max_tokens", 32))
                    self._send_json(200, service.handle_chat(prompt, max_tokens=max_tok))
                elif self.path == "/v1/audit/prove":
                    self._send_json(200, service.handle_audit_prove(payload["request_id"]))
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as e:
                self._send_json(500, {"error": str(e)})

    srv = ThreadingHTTPServer((host, port), Handler)
    actual_port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, actual_port

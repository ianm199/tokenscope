#!/usr/bin/env python3
"""
Persistent Live L4 GPU Daemon for the End-to-End Proof-of-Inference Video Demo.

Keeps real ExactInt8QwenModel (Qwen2.5-1.5B-Instruct) warm on NVIDIA L4 and exposes:
  GET  /status  — live nvidia-smi GPU info, UUID, VRAM, public model_digest
  POST /chat    — real exact-INT8 KV-cache serving with optional live cheat mode
                  (honest | cheat_int4_l5 | cheat_1bit_l17 | cheat_last_token)
  POST /audit   — unannounced post-hoc 1-pass causal prefill replay + 28-layer SHA-256 prover
                  + independent TS01 verification returning per-layer pass/fail breakdown!
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cupy as cp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.prover import prove_completion
from tokenscope.proof_format import deserialize_proof
from tokenscope.transcript import FiatShamirTranscript, P, INV2
from tokenscope.verifier import _verify_sumcheck_transcript


def gpu_telemetry():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in out.split(",")]
    return {
        "gpu_name": p[0],
        "gpu_uuid": p[1],
        "vram_used_mb": int(float(p[2])),
        "vram_total_mb": int(float(p[3])),
        "temp_c": int(float(p[4])),
        "power_w": round(float(p[5]), 1),
    }


def verify_proof_detailed(model, proof_bytes: bytes, expected_prompt_tokens, expected_gen_tokens, engine: CudaM61Engine):
    """
    Independent TS01 verification returning per-layer status for live UI visualization
    (embed, L0..L27 unbroken residual chain, lm_head, 151,936-vocab argmax limbs, 4 global LogUps).
    """
    t0 = time.perf_counter()
    proof = deserialize_proof(proof_bytes)
    layer_trace = []
    out = {
        "accepted": False,
        "failed_check": None,
        "failed_layer": None,
        "failed_stage": None,
        "header_digest_matched": (proof["model_digest"] == model.model_digest),
        "embed_ok": False,
        "layers": layer_trace,
        "lm_head_ok": None,
        "logups_ok": None,
        "argmax_ok": None,
        "proof_kb": round(len(proof_bytes) / 1024.0, 2),
        "proof_sha256": hashlib.sha256(proof_bytes).hexdigest(),
        "proof_hex_preview": proof_bytes[:32].hex(),
    }
    if not out["header_digest_matched"]:
        out["failed_check"] = "model_digest_mismatch"
        out["failed_stage"] = "header"
        return out
    if expected_prompt_tokens is not None:
        exp_seq = list(expected_prompt_tokens) + list((expected_gen_tokens or proof["gen_tokens"])[:-1])
        if proof["seq_tokens"] != exp_seq:
            out["failed_check"] = "prompt_or_seq_tokens_mismatch"
            out["failed_stage"] = "header"
            return out
    if expected_gen_tokens is not None and proof["gen_tokens"] != list(expected_gen_tokens):
        out["failed_check"] = "gen_tokens_mismatch"
        out["failed_stage"] = "header"
        return out

    seq_tokens = proof["seq_tokens"]
    gen_tokens = proof["gen_tokens"]
    claimed_max_logits = proof["claimed_max_logits"]
    S = len(seq_tokens)
    Sg = len(gen_tokens)
    s_bits = max(1, (S - 1).bit_length())
    d_bits = max(1, (model.D - 1).bit_length())

    tr = FiatShamirTranscript(b"TOKENSCOPE-TS01-M61")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", gen_tokens)
    tr.absorb_i32(b"claimed_max_logits", claimed_max_logits)

    # Shared residual stream point chaining embed -> L0 -> ... -> L27
    r_ws = tr.squeeze_vec(b"res:s", s_bits)
    r_wd = tr.squeeze_vec(b"res:d", d_bits)
    eq_ws = engine.build_eq_gpu(r_ws, S, slot=0)
    eq_wd = engine.build_eq_gpu(r_wd, model.D, slot=1)
    seq_t = torch.tensor(seq_tokens, device=model.device, dtype=torch.long)
    ver_embed = engine.eval_mle_i32(model.embed_q14[seq_t], eq_ws, eq_wd)
    if ver_embed != proof["embed_eval"]:
        out["failed_check"] = "embed_lookup_mismatch"
        out["failed_stage"] = "embed"
        return out
    out["embed_ok"] = True
    tr.absorb_u64(b"emb:eval", proof["embed_eval"])

    alpha_rng = tr.squeeze_m61(b"rng:alpha")
    beta_rng = tr.squeeze_m61(b"rng:beta")

    prev_res_out = proof["embed_eval"]
    for l_idx in range(model.n_layers):
        tl0 = time.perf_counter()
        ld = model.layers[l_idx]
        lp = proof["layers"][l_idx]
        ltag = f"L{l_idx}".encode()

        if lp["res_in_eval"] != prev_res_out:
            fc = f"L{l_idx}:inter_layer_chain_broken"
            layer_trace.append({"layer": l_idx, "status": "fail", "detail": fc})
            out["failed_check"] = fc
            out["failed_layer"] = l_idx
            out["failed_stage"] = "layer"
            out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return out
        if (lp["res_in_eval"] + lp["o_eval"] + lp["down_eval"]) % P != lp["res_out_eval"]:
            layer_trace.append({"layer": l_idx, "status": "fail", "detail": "residual_wiring_mismatch"})
            out["failed_check"] = f"L{l_idx}:residual_wiring_mismatch"
            out["failed_layer"] = l_idx
            out["failed_stage"] = "layer"
            out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return out
        prev_res_out = lp["res_out_eval"]
        tr.absorb_u64(ltag + b":wire", (lp["res_in_eval"], lp["o_eval"], lp["down_eval"], lp["res_out_eval"]))

        for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            W_pub = ld[f"{pname}_w"]
            N, K = W_pub.shape
            n_bits = max(1, (N - 1).bit_length())
            k_bits = max(1, (K - 1).bit_length())
            ptag = ltag + b":" + pname.encode()
            ok, msg, r_col, r_k = _verify_sumcheck_transcript(lp["linears"][pname], tr, ptag, s_bits, n_bits, k_bits)
            if not ok:
                layer_trace.append({"layer": l_idx, "status": "fail", "detail": msg})
                out["failed_check"] = msg
                out["failed_layer"] = l_idx
                out["failed_stage"] = "layer"
                out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            eq_c = engine.build_eq_gpu(r_col, N, slot=0)
            eq_k = engine.build_eq_gpu(r_k, K, slot=1)
            ver_fv = engine.eval_mle_i8(W_pub, eq_c, eq_k)
            if ver_fv != lp["linears"][pname]["fv"]:
                fc = f"L{l_idx}:{pname}:public_weight_mismatch"
                layer_trace.append({"layer": l_idx, "status": "fail", "detail": fc, "failed_proj": pname})
                out["failed_check"] = fc
                out["failed_layer"] = l_idx
                out["failed_stage"] = "layer"
                out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

            sb = lp["scale_binds"][pname]
            tr.absorb_u64(ptag + b":sb", (sb["num_eval"], sb["q_eval"], sb["rhi_eval"], sb["rlo_eval"]))
            if sb["num_eval"] != ((sb["q_eval"] << 22) + (sb["rhi_eval"] << 16) + sb["rlo_eval"]) % P:
                fc = f"L{l_idx}:{pname}:scale_bind_identity_mismatch"
                layer_trace.append({"layer": l_idx, "status": "fail", "detail": fc})
                out["failed_check"] = fc
                out["failed_layer"] = l_idx
                out["failed_stage"] = "layer"
                out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return out

        ok, msg, _, _ = _verify_sumcheck_transcript(lp["attn_qk"], tr, ltag + b":attn_qk", s_bits, s_bits, d_bits)
        if not ok:
            out["failed_check"] = msg
            return out
        _ = tr.squeeze_m61(ltag + b":h_sel")
        hd_bits = max(1, (model.hd - 1).bit_length())
        ok, msg, _, _ = _verify_sumcheck_transcript(lp["attn_pv_hi"], tr, ltag + b":pv_hi", s_bits, hd_bits, s_bits)
        if not ok:
            out["failed_check"] = msg
            return out
        ok, msg, _, _ = _verify_sumcheck_transcript(lp["attn_pv_lo"], tr, ltag + b":pv_lo", s_bits, hd_bits, s_bits)
        if not ok:
            out["failed_check"] = msg
            return out

        layer_trace.append({"layer": l_idx, "status": "pass", "ms": round((time.perf_counter() - tl0) * 1000.0, 1)})

    # lm_head
    V, D = model.lm_head_w.shape
    v_bits = max(1, (V - 1).bit_length())
    ok, msg, r_col_lm, r_k_lm = _verify_sumcheck_transcript(proof["lm_head_sc"], tr, b"lm_head", s_bits, v_bits, d_bits)
    if not ok:
        out["lm_head_ok"] = False
        out["failed_check"] = msg
        out["failed_stage"] = "lm_head"
        return out
    eq_clm = engine.build_eq_gpu(r_col_lm, V, slot=0)
    eq_klm = engine.build_eq_gpu(r_k_lm, D, slot=1)
    ver_fv_lm = engine.eval_mle_i8(model.lm_head_w, eq_clm, eq_klm)
    if ver_fv_lm != proof["lm_head_sc"]["fv"]:
        out["lm_head_ok"] = False
        out["failed_check"] = "lm_head:public_weight_mismatch"
        out["failed_stage"] = "lm_head"
        return out
    sb_lm = proof["lm_head_sb"]
    tr.absorb_u64(b"lm_head:sb", (sb_lm["num_eval"], sb_lm["q_eval"], sb_lm["rhi_eval"], sb_lm["rlo_eval"]))
    if sb_lm["num_eval"] != ((sb_lm["q_eval"] << 22) + (sb_lm["rhi_eval"] << 16) + sb_lm["rlo_eval"]) % P:
        out["lm_head_ok"] = False
        out["failed_check"] = "lm_head:scale_bind_identity_mismatch"
        out["failed_stage"] = "lm_head"
        return out
    out["lm_head_ok"] = True

    # 151,936-vocab argmax limb decomposition
    sg_bits = max(1, (Sg - 1).bit_length())
    r_ag = tr.squeeze_vec(b"am:g", sg_bits)
    r_av = tr.squeeze_vec(b"am:v", v_bits)
    eq_ag_np = engine.build_eq_gpu(r_ag, Sg, slot=0).get()
    eq_av_np = engine.build_eq_gpu(r_av, V, slot=1).get()
    sum_eq_v = sum(int(x) for x in eq_av_np) % P
    dot_max = 0
    for i in range(Sg):
        ml = int(claimed_max_logits[i])
        ml_f = ml % P if ml >= 0 else (P - (-ml % P)) % P
        dot_max = (dot_max + int(eq_ag_np[i]) * ml_f) % P
    ver_max_eval = (sum_eq_v * dot_max) % P
    am = proof["argmax_proof"]
    tr.absorb_u64(b"am:res", (am["logits_eval"], am["max_eval"], am["hi_eval"], am["lo_eval"]))
    if ver_max_eval != am["max_eval"] or (am["max_eval"] - am["logits_eval"]) % P != ((am["hi_eval"] << 16) + am["lo_eval"]) % P:
        out["argmax_ok"] = False
        out["failed_check"] = "argmax_limb_identity_mismatch"
        out["failed_stage"] = "argmax"
        out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out
    out["argmax_ok"] = True

    # 4 global LogUps (inv_rms, silu, exp, range_u16)
    lut_map = {"inv_rms": model.luts["inv_rms_q14"], "silu": model.luts["silu_q9"], "exp": model.luts["exp_q14"]}
    for k in ("inv_rms", "silu", "exp"):
        lu = proof["global_logups"][k]
        tag = f"lu:{k}".encode()
        tr.absorb_bytes(tag + b":h_idx", lu["nz_idx"].tobytes())
        tr.absorb_bytes(tag + b":h_cnt", lu["nz_cnt"].tobytes())
        alpha = tr.squeeze_m61(tag + b":alpha")
        beta = tr.squeeze_m61(tag + b":beta")
        ver_rhs = engine.eval_logup_rhs_from_sparse(lu["nz_idx"], lu["nz_cnt"], lut_map[k], alpha, beta)
        tr.absorb_u64(tag + b":res", (lu["lhs"], lu["rhs"]))
        if ver_rhs != lu["lhs"] or lu["lhs"] != lu["rhs"]:
            out["logups_ok"] = False
            out["failed_check"] = f"logup_{k}_mismatch"
            out["failed_stage"] = "logups"
            return out

    lu_rng = proof["global_logups"]["range_u16"]
    ver_rng_rhs = engine.eval_logup_rhs_from_sparse(lu_rng["nz_idx"], lu_rng["nz_cnt"], model.luts["id_u16"], alpha_rng, beta_rng)
    tr.absorb_u64(b"lu:range_u16", (lu_rng["lhs"], lu_rng["rhs"]))
    if ver_rng_rhs != lu_rng["lhs"] or lu_rng["lhs"] != lu_rng["rhs"]:
        out["logups_ok"] = False
        out["argmax_ok"] = False
        out["failed_check"] = "range_u16_logup_violation (scale_overflow_or_argmax_forgery)"
        out["failed_stage"] = "argmax"
        out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out
    out["logups_ok"] = True

    out["accepted"] = True
    out["verify_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out


class DemoState:
    def __init__(self, model_id="Qwen/Qwen2.5-1.5B-Instruct"):
        t0 = time.perf_counter()
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
        hf.eval()
        self.model = ExactInt8QwenModel(hf, max_seq_len=1024, device="cuda")
        self.honest_digest = self.model.model_digest
        self.load_s = round(time.perf_counter() - t0, 2)
        self.engine = CudaM61Engine(max_k_pad=32768)
        self.lock = threading.Lock()
        self.history = {}

        # Keep clean backups of target weights for instant cheat toggle & restore
        self.orig_l5_gate = self.model.layers[5]["gate_proj_w"].clone()
        self.orig_l17_val = int(self.model.layers[17]["down_proj_w"][0, 0].item())

        # Warmup once so timings are clean
        p0 = self.tok("Hi", return_tensors="pt").input_ids[0].to("cuda")
        _, _ = self.model.generate_greedy(p0, max_new_tokens=4)
        torch.cuda.synchronize()
        print(f"[DEMO DAEMON READY] model={model_id} digest={self.honest_digest[:16]} load={self.load_s}s", flush=True)

    def _apply_cheat(self, mode):
        if mode == "cheat_int4_l5":
            w = self.orig_l5_gate
            self.model.layers[5]["gate_proj_w"] = ((w.to(torch.int16) // 16) * 16).clamp(-127, 127).to(torch.int8).contiguous()
            self.model.refresh_stacked_weights()
        elif mode == "cheat_1bit_l17":
            self.model.layers[17]["down_proj_w"][0, 0] = self.orig_l17_val + (1 if self.orig_l17_val < 127 else -1)
            self.model.refresh_stacked_weights()

    def _restore_honest(self):
        self.model.layers[5]["gate_proj_w"] = self.orig_l5_gate
        self.model.layers[17]["down_proj_w"][0, 0] = self.orig_l17_val
        self.model.refresh_stacked_weights()

    def chat(self, prompt: str, max_tokens: int = 24, mode: str = "honest"):
        req_id = f"req-{uuid.uuid4().hex[:10]}"
        p_ids = self.tok(prompt, return_tensors="pt").input_ids[0].to("cuda")
        with self.lock:
            self._apply_cheat(mode)
            try:
                t0 = time.perf_counter()
                gen_toks, decode_logits = self.model.generate_greedy(p_ids, max_new_tokens=max_tokens)
                torch.cuda.synchronize()
                decode_ms = (time.perf_counter() - t0) * 1000.0

                # Check bit-exactness against 1-pass prefill replay on the active serving weights!
                full_seq = torch.cat([p_ids, torch.tensor(gen_toks[:-1], device="cuda", dtype=torch.long)], dim=0)
                pf_logits, _, _ = self.model.forward_tokens(full_seq, kv_cache=None, record_trace=False)
                replay_slice = pf_logits[len(p_ids) - 1 : len(p_ids) - 1 + max_tokens]
                max_diff = int((replay_slice - decode_logits).abs().max().item())
            finally:
                self._restore_honest()

        returned_gen = list(gen_toks)
        edited_tok_info = None
        if mode == "cheat_last_token" and len(returned_gen) >= 1:
            orig_id = returned_gen[-1]
            fake_id = (orig_id + 137) % self.model.vocab_size
            returned_gen[-1] = fake_id
            edited_tok_info = {
                "orig_token": self.tok.decode([orig_id]),
                "forged_token": self.tok.decode([fake_id]),
                "orig_id": orig_id,
                "forged_id": fake_id,
            }

        text = self.tok.decode(returned_gen, skip_special_tokens=True)
        self.history[req_id] = {
            "mode": mode,
            "prompt": prompt,
            "prompt_tokens": p_ids.detach().cpu().tolist(),
            "true_gen_tokens": list(gen_toks),
            "returned_gen_tokens": returned_gen,
            "decode_ms": round(decode_ms, 1),
            "kv_vs_prefill_diff": max_diff,
        }
        return {
            "request_id": req_id,
            "mode": mode,
            "text": text,
            "prompt_tokens_n": int(p_ids.numel()),
            "gen_tokens_n": len(returned_gen),
            "decode_ms": round(decode_ms, 1),
            "kv_vs_prefill_diff": max_diff,
            "header_model_digest": self.honest_digest,
            "header_spoofed": mode in ("cheat_int4_l5", "cheat_1bit_l17"),
            "edited_tok_info": edited_tok_info,
            "gpu": gpu_telemetry(),
        }

    def audit(self, req_id: str):
        rec = self.history[req_id]
        mode = rec["mode"]
        with self.lock:
            # Prover runs on whatever weights the untrusted server ACTUALLY used (spoofing honest_digest!)
            self._apply_cheat(mode)
            try:
                override_gen = rec["returned_gen_tokens"] if mode == "cheat_last_token" else None
                proof_bytes, p_stats = prove_completion(
                    self.model,
                    rec["prompt_tokens"],
                    rec["true_gen_tokens"],
                    engine=self.engine,
                    override_gen_tokens=override_gen,
                )
            finally:
                # Zero-trust verifier ALWAYS checks against the HONEST public weights!
                self._restore_honest()

            verdict = verify_proof_detailed(
                self.model,
                proof_bytes,
                rec["prompt_tokens"],
                rec["returned_gen_tokens"],
                engine=self.engine,
            )
            from tokenscope.replay_auditor import replay_verify_completion
            replay_verdict = replay_verify_completion(
                self.model,
                rec["prompt_tokens"],
                rec["returned_gen_tokens"],
            )

        return {
            "request_id": req_id,
            "mode": mode,
            "prove_stats": p_stats,
            "replay_verdict": replay_verdict,
            "verdict": verdict,
            "gpu": gpu_telemetry(),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    state = DemoState(args.model)

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/status":
                self._json(200, {
                    "ready": True,
                    "model_id": state.model_id,
                    "model_digest": state.honest_digest,
                    "n_layers": state.model.n_layers,
                    "projections": state.model.n_layers * 7 + 1,
                    "vocab_size": state.model.vocab_size,
                    "load_s": state.load_s,
                    "gpu": gpu_telemetry(),
                })
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode()) if ln else {}
            try:
                if self.path == "/chat":
                    self._json(200, state.chat(body["prompt"], int(body.get("max_tokens", 24)), body.get("mode", "honest")))
                elif self.path == "/audit":
                    self._json(200, state.audit(body["request_id"]))
                else:
                    self._json(404, {"error": "not found"})
            except Exception as e:
                self._json(500, {"error": str(e)})

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    print(f"[DEMO DAEMON LISTENING] http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

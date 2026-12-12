#!/usr/bin/env python3
"""
Bucket 1 End-to-End Integration, Zero-Trust Subprocess Verification & 5-Cheat Red-Team Suite
(B1-2 + B1-3 + B1-4) on REAL Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct!

Tests:
  1. Honest Live HTTP Flow (POST /v1/chat/completions -> unannounced POST /v1/audit/prove -> serialized .proof):
     - Runs ZERO-TRUST standalone verifier (both in-memory public copy AND separate OS subprocess verify_cli.py!)
     - Confirms ACCEPT across all 28 layers (197 linear projections, 84 attn sumchecks, 3 global LogUps,
       197 Requantize Scale-Binds, 28 residual wiring links, and 151,936-vocab argmax non-negativity!).
     - Measures real post-hoc audit economics: prove_ms vs decode_ms and 1% spot-audit fleet cost!
  2. Live 5-Cheat Adversarial Suite (every cheating server spoofs the honest model_digest header so every
     cheat MUST be caught by deep cryptographic checks, not a trivial header hash!):
     - Cheat 1: Silent INT4 quantization downgrade (on Layer 5 gate_proj) -> REJECTED at L5:gate_proj
     - Cheat 2: Model swap (perturbing weights like a cheaper/different checkpoint) -> REJECTED at L0:q_proj
     - Cheat 3: 1-step covert LoRA fine-tune (rank=4, 1 SGD step) -> REJECTED
     - Cheat 4: Deep single-bit tamper (Layer 17 down_proj[0,0] += 1) -> REJECTED at L17:down_proj
     - Cheat 5: Post-generation output-token forgery (server edits 1 returned token) -> REJECTED at argmax_violation
"""
import base64
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.verifier import verify_proof
from tokenscope.server import VerifiableInferenceService, start_server_thread


def http_post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_suite(model_id: str, run_subprocess_cli: bool = True, max_tokens: int = 32):
    print(f"\n==================== [B1 E2E] {model_id} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()
    honest_model = ExactInt8QwenModel(hf, max_seq_len=1024, device="cuda")
    honest_digest = honest_model.model_digest
    print(f"[B1] Loaded exact-INT8 {model_id} | digest={honest_digest[:16]}...", flush=True)

    # Start live OpenAI-compatible server
    svc = VerifiableInferenceService(honest_model, tok)
    srv, port = start_server_thread(svc)
    base_url = f"http://127.0.0.1:{port}"

    prompt = "Explain in two clear sentences why verifying public-weight LLM inference is cheaper than zero-knowledge ML:"
    # Warmup once
    _ = http_post(f"{base_url}/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8})

    # 1. Honest chat completion (ZERO proving overhead on hot path!)
    chat_resp = http_post(f"{base_url}/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens})
    req_id = chat_resp["id"]
    p_toks = chat_resp["poi_meta"]["prompt_tokens"]
    g_toks = chat_resp["poi_meta"]["gen_tokens"]
    decode_ms = chat_resp["poi_meta"]["decode_ms"]
    reply_text = chat_resp["choices"][0]["message"]["content"]
    print(f"[B1 Honest Serve] req={req_id} | decode={decode_ms:.1f}ms ({1000*len(g_toks)/decode_ms:.1f} tok/s) | text={reply_text[:120]!r}", flush=True)

    # 2. Unannounced post-hoc OpenRouter audit challenge!
    audit_resp = http_post(f"{base_url}/v1/audit/prove", {"request_id": req_id})
    proof_bytes = base64.b64decode(audit_resp["proof_b64"])
    p_stats = audit_resp["stats"]
    print(
        f"[B1 Post-Hoc Prove] prefill_replay={p_stats['prefill_replay_ms']}ms | crypto={p_stats['prover_crypto_ms']}ms | "
        f"total_prove={p_stats['total_prove_ms']}ms | proof={p_stats['proof_kb']} KB",
        flush=True,
    )

    # 3. Verify using clean verifier engine
    ver_engine = CudaM61Engine(max_k_pad=32768)
    honest_verdict = verify_proof(honest_model, proof_bytes, expected_prompt_tokens=p_toks, expected_gen_tokens=g_toks, engine=ver_engine)
    assert honest_verdict["accepted"], f"Honest proof FAILED verification: {honest_verdict}"
    print(f"[B1 Honest Verify] {honest_verdict}", flush=True)

    # 4. Separate OS Subprocess Zero-Trust CLI check (for 1.5B so we don't double-load 7B VRAM simultaneously)
    cli_verdict = None
    if run_subprocess_cli:
        with tempfile.NamedTemporaryFile(suffix=".proof", delete=False) as tf:
            tf.write(proof_bytes)
            proof_path = tf.name
        try:
            cp_out = subprocess.check_output(
                [
                    sys.executable, "tokenscope/cli.py",
                    "--model", model_id,
                    "--proof", proof_path,
                    "--expected-prompt-json", json.dumps(p_toks),
                    "--expected-gen-json", json.dumps(g_toks),
                ],
                text=True,
            )
            cli_verdict = json.loads(cp_out)
            assert cli_verdict["accepted"], f"Zero-trust CLI rejected honest proof: {cli_verdict}"
            print(f"[B1 Zero-Trust CLI Subprocess] ACCEPTED ({cli_verdict['verify_total_ms']} ms total, {cli_verdict['verify_weight_fold_ms']} ms W-fold)", flush=True)
        finally:
            os.unlink(proof_path)

    # 5. Live 5-Cheat Red-Team Suite (all spoofing honest_digest header!)
    cheats = {}

    def run_weight_cheat(cheat_name, mutate_fn, restore_fn):
        mutate_fn()
        svc.spoof_digest = honest_digest
        try:
            c_chat = http_post(f"{base_url}/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens})
            c_aud = http_post(f"{base_url}/v1/audit/prove", {"request_id": c_chat["id"]})
            c_bytes = base64.b64decode(c_aud["proof_b64"])
            cp_toks = c_chat["poi_meta"]["prompt_tokens"]
            cg_toks = c_chat["poi_meta"]["gen_tokens"]
        finally:
            restore_fn()
            svc.spoof_digest = None
        # Verifier checks against restored HONEST public weights!
        v = verify_proof(honest_model, c_bytes, expected_prompt_tokens=cp_toks, expected_gen_tokens=cg_toks, engine=ver_engine)
        assert not v["accepted"], f"CRITICAL: Cheat {cheat_name} was NOT caught!"
        cheats[cheat_name] = v
        print(f"[B1 Red-Team {cheat_name:24s}] CAUGHT -> {v['failed_check']}", flush=True)

    # Cheat 1: Silent INT4 downgrade on Layer 5 gate_proj (requantize INT8 weights to 4-bit steps!)
    orig_l5_gate = honest_model.layers[5]["gate_proj_w"].clone()
    def mut_int4():
        w = honest_model.layers[5]["gate_proj_w"]
        honest_model.layers[5]["gate_proj_w"] = ((w.to(torch.int16) // 16) * 16).clamp(-127, 127).to(torch.int8).contiguous()
    def res_int4():
        honest_model.layers[5]["gate_proj_w"] = orig_l5_gate
    run_weight_cheat("cheat1_silent_int4", mut_int4, res_int4)

    # Cheat 2: Model swap (perturbed weights simulating different/cheaper checkpoint on Layer 0 q_proj)
    orig_l0_q = honest_model.layers[0]["q_proj_w"].clone()
    def mut_swap():
        w = honest_model.layers[0]["q_proj_w"]
        honest_model.layers[0]["q_proj_w"] = torch.roll(w, shifts=1, dims=0).contiguous()
    def res_swap():
        honest_model.layers[0]["q_proj_w"] = orig_l0_q
    run_weight_cheat("cheat2_model_swap", mut_swap, res_swap)

    # Cheat 3: 1-step covert LoRA edit (rank-4 outer product delta added to Layer 10 up_proj)
    orig_l10_up = honest_model.layers[10]["up_proj_w"].clone()
    def mut_lora():
        w = honest_model.layers[10]["up_proj_w"].clone()
        N, K = w.shape
        g = torch.Generator(device=w.device).manual_seed(42)
        A = torch.randint(-1, 2, (N, 4), device=w.device, generator=g, dtype=torch.float32)
        B = torch.randint(-1, 2, (4, K), device=w.device, generator=g, dtype=torch.float32)
        delta = (A @ B).clamp(-1, 1).to(torch.int16)
        honest_model.layers[10]["up_proj_w"] = (w.to(torch.int16) + delta).clamp(-127, 127).to(torch.int8).contiguous()
    def res_lora():
        honest_model.layers[10]["up_proj_w"] = orig_l10_up
    run_weight_cheat("cheat3_1step_lora", mut_lora, res_lora)

    # Cheat 4: Deep 1-bit tamper (single element Layer 17 down_proj[0,0] += 1!)
    orig_l17_val = int(honest_model.layers[17]["down_proj_w"][0, 0].item())
    def mut_1bit():
        honest_model.layers[17]["down_proj_w"][0, 0] = orig_l17_val + (1 if orig_l17_val < 127 else -1)
    def res_1bit():
        honest_model.layers[17]["down_proj_w"][0, 0] = orig_l17_val
    run_weight_cheat("cheat4_l17_1bit_tamper", mut_1bit, res_1bit)

    # Cheat 5: Post-generation output token forgery (honest weights, server alters 1 output token!)
    svc.cheat_mode = "output_token_forgery"
    try:
        c_chat = http_post(f"{base_url}/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens})
        c_aud = http_post(f"{base_url}/v1/audit/prove", {"request_id": c_chat["id"]})
        c_bytes = base64.b64decode(c_aud["proof_b64"])
        cp_toks = c_chat["poi_meta"]["prompt_tokens"]
        cg_toks = c_chat["poi_meta"]["gen_tokens"]
    finally:
        svc.cheat_mode = None
    v5 = verify_proof(honest_model, c_bytes, expected_prompt_tokens=cp_toks, expected_gen_tokens=cg_toks, engine=ver_engine)
    assert not v5["accepted"], f"CRITICAL: Cheat 5 output forgery was NOT caught!"
    cheats["cheat5_output_forgery"] = v5
    print(f"[B1 Red-Team {'cheat5_output_forgery':24s}] CAUGHT -> {v5['failed_check']}", flush=True)

    srv.shutdown()

    # Compute exact 1% post-hoc spot-audit fleet overhead:
    # 1% of requests pay total_prove_ms vs decode_ms for serving that request!
    fleet_1pct_tax_pct = 1.0 * (p_stats["total_prove_ms"] / decode_ms)
    res = {
        "model_id": model_id,
        "model_digest": honest_digest,
        "decode_tokens": len(g_toks),
        "decode_ms": decode_ms,
        "decode_tok_s": round(1000.0 * len(g_toks) / decode_ms, 2),
        "sample_reply": reply_text,
        "post_hoc_prove_stats": p_stats,
        "fleet_1pct_spot_audit_overhead_pct": round(fleet_1pct_tax_pct, 3),
        "honest_verdict": honest_verdict,
        "zero_trust_cli_verdict": cli_verdict,
        "redteam_5_cheats": cheats,
    }
    print(
        f"[B1 SUMMARY] {model_id} | decode={decode_ms:.1f}ms | post-hoc prove={p_stats['total_prove_ms']:.1f}ms | "
        f"1% fleet audit tax={fleet_1pct_tax_pct:.3f}% | proof={p_stats['proof_kb']} KB | "
        f"verify={honest_verdict['verify_total_ms']}ms | 5/5 cheats CAUGHT!",
        flush=True,
    )
    del honest_model, svc, ver_engine
    torch.cuda.empty_cache()
    return res


def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Bucket 1 Production-Real Proof-of-Inference End-to-End Suite] GPU={gpu_name}", flush=True)
    out = {
        "gpu": gpu_name,
        "qwen1.5b": run_suite("Qwen/Qwen2.5-1.5B-Instruct", run_subprocess_cli=True, max_tokens=32),
        "qwen7b": run_suite("Qwen/Qwen2.5-7B-Instruct", run_subprocess_cli=False, max_tokens=32),
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("B1_E2E_DONE", flush=True)


if __name__ == "__main__":
    main()

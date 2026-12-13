#!/usr/bin/env python3
"""
Targeted verification of:
  1. Hard Cheat 5 (last-token forgery outside seq_tokens -> must trip cryptographic argmax_violation!)
  2. vLLM integration seam (ExactInt8PoILinearMethod, PoIRequestRingBuffer, PoIAuditSidecar) -> ACCEPT!
"""
import base64
import json
import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tokenscope.quant_engine import ExactInt8QwenModel, exact_linear_q14
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.verifier import verify_proof
from tokenscope.server import VerifiableInferenceService, start_server_thread
from tokenscope.vllm_integration import ExactInt8PoILinearMethod, PoIRequestRingBuffer, PoIAuditSidecar
import urllib.request


def http_post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def main():
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()

    # 1. Verify vLLM ExactInt8PoILinearMethod matches exact_linear_q14 bit-for-bit!
    w0 = hf.model.layers[0].self_attn.q_proj.weight.detach().clone()
    b0 = hf.model.layers[0].self_attn.q_proj.bias.detach().clone()
    lin_method = ExactInt8PoILinearMethod("layers.0.self_attn.q_proj")
    lin_method.process_weights_after_loading(w0, b0)

    em = ExactInt8QwenModel(hf, max_seq_len=1024, device="cuda")
    x_test = torch.randint(-8000, 8000, (16, em.D), device="cuda", dtype=torch.int32)
    y_vllm = lin_method.apply(x_test)
    y_ref = exact_linear_q14(x_test, em.layers[0]["q_proj_w"], em.layers[0]["q_proj_mw"], em.layers[0]["q_proj_b"])
    vllm_bit_exact = bool(torch.equal(y_vllm, y_ref))
    assert vllm_bit_exact, "vLLM linear seam mismatch!"

    # 2. Verify PoIRequestRingBuffer + PoIAuditSidecar end-to-end!
    ring = PoIRequestRingBuffer(max_entries=128, ttl_seconds=60.0)
    sidecar = PoIAuditSidecar(em, ring)
    p_ids = tok("State one reason public-weight inference proofs are fast:", return_tensors="pt").input_ids[0].to("cuda")
    g_toks, _ = em.generate_greedy(p_ids, max_new_tokens=16)
    ring.record("vllm-req-001", p_ids.cpu().tolist(), g_toks)
    sidecar_resp = sidecar.prove_request("vllm-req-001")
    ver_eng = CudaM61Engine(max_k_pad=32768)
    v_sidecar = verify_proof(em, base64.b64decode(sidecar_resp["proof_b64"]), p_ids.cpu().tolist(), g_toks, engine=ver_eng)
    assert v_sidecar["accepted"], f"vLLM sidecar proof rejected: {v_sidecar}"
    print(f"[B1-5 vLLM Seam] bit_exact={vllm_bit_exact} | sidecar_verify=ACCEPTED ({v_sidecar['verify_total_ms']}ms, {v_sidecar['proof_kb']} KB)", flush=True)

    # 3. Verify HARD Cheat 5 (tamper LAST token only -> seq_tokens matches -> MUST trip argmax_violation!)
    svc = VerifiableInferenceService(em, tok, cheat_mode="output_token_forgery")
    srv, port = start_server_thread(svc)
    try:
        chat = http_post(f"http://127.0.0.1:{port}/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello world"}], "max_tokens": 16})
        aud = http_post(f"http://127.0.0.1:{port}/v1/audit/prove", {"request_id": chat["id"]})
        v5 = verify_proof(em, base64.b64decode(aud["proof_b64"]), chat["poi_meta"]["prompt_tokens"], chat["poi_meta"]["gen_tokens"], engine=ver_eng)
    finally:
        srv.shutdown()

    assert not v5["accepted"] and (
        "argmax" in v5["failed_check"] or "range_u16" in v5["failed_check"]
    ), f"Expected argmax/range_u16 violation, got: {v5}"
    print(f"[B1 Hard Cheat 5 (Last-Token Forgery)] CAUGHT -> {v5['failed_check']}", flush=True)

    out = {
        "vllm_linear_bit_exact": vllm_bit_exact,
        "vllm_sidecar_verdict": v_sidecar,
        "hard_cheat5_last_token_verdict": v5,
    }
    out_path = os.path.join(os.environ.get("RUN_DIR", "."), "result.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("B1_5_DONE", flush=True)


if __name__ == "__main__":
    main()

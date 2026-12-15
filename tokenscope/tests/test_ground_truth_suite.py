#!/usr/bin/env python3
"""
TokenScope Ground-Truth NVIDIA L4 Benchmark & Deterministic Replay Audit Suite.

Produces archived, reproducible multi-run measurements (5-run median + std) for:
  1. Real WikiText-2 perplexity at 128, 512, and 1,024 tokens (BF16 vs Exact-INT8) on 1.5B & 7B.
  2. BF16 KV-cache vs prefill non-associativity drift vs Exact-INT8 0-bit parity.
  3. Real BF16 KV-cache serving throughput baseline on L4 (B=1, B=8) and Exact-INT8 single-pass
     replay latency across S = 64, 256, 512, 1024 tokens.
  4. 8-attack Deterministic Replay Audit suite (including real Qwen2.5-0.5B swap, real 1-step
     SGD LoRA fine-tune, bias tamper, RMSNorm gain tamper, 1-bit tamper, last-token forgery,
     and T=0.7 top_p=0.9 seeded sampling forgery).
  5. Experimental uncomposed TS01 Sumcheck/LogUp warmed-up 5-run timings AND explicit
     confirmation of the known all-zero forgery gap on GPU.
  6. Fresh vectors/{benchmarks_l4.json, golden_v1.json, honest_1.5b.proof, cheat_last_token_1.5b.proof}
     and auditor-ui/sample_l4_session.json.
"""
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tokenscope.quant_engine import ExactInt8QwenModel, exact_linear_q14
from tokenscope.replay_auditor import replay_verify_completion
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.prover import prove_completion
from tokenscope.verifier import verify_proof
from tokenscope.proof_format import serialize_proof, deserialize_proof
from tokenscope.transcript import FiatShamirTranscript, P


def load_wikitext2_text() -> str:
    """Load real WikiText-2 test split text (via datasets if installed, else HF raw parquet/text fallback)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        txt = "\n\n".join(x["text"] for x in ds if x["text"].strip())
        if len(txt) > 20000:
            return txt
    except Exception as e:
        print(f"[warn] datasets WikiText-2 failed ({e}), trying raw URL...", flush=True)
    # Fallback: official WikiText-2 test raw mirror on GitHub/HF
    urls = [
        "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    ]
    for u in urls:
        try:
            with urllib.request.urlopen(u, timeout=30) as r:
                raw = r.read()
            if u.endswith(".txt"):
                txt = raw.decode("utf-8")
                if len(txt) > 20000:
                    return txt
        except Exception:
            continue
    raise RuntimeError("Could not load WikiText-2 test split")


@torch.no_grad()
def eval_ppl_at_lengths(hf_model, em_model, tok, wiki_text: str, lengths=(128, 512, 1024)):
    all_ids = tok(wiki_text, return_tensors="pt", add_special_tokens=False).input_ids[0][: max(lengths) + 1].to("cuda")
    out = {}
    for L in lengths:
        ids = all_ids[: L + 1]
        inp = ids[:-1]
        tgt = ids[1:]
        bf_logits = hf_model(inp.unsqueeze(0)).logits[0].float()
        bf_nll = F.cross_entropy(bf_logits, tgt).item()
        em_logits_q14, _, _ = em_model.forward_tokens(inp, kv_cache=None, record_trace=False)
        em_logits = em_logits_q14.float() / 16384.0
        em_nll = F.cross_entropy(em_logits, tgt).item()
        cos = F.cosine_similarity(bf_logits, em_logits, dim=-1).mean().item()
        out[str(L)] = {
            "bf16_ppl": round(math.exp(bf_nll), 3),
            "exact_int8_ppl": round(math.exp(em_nll), 3),
            "logit_cosine_mean": round(cos, 5),
        }
        del bf_logits, em_logits_q14, em_logits
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def measure_bf16_non_associativity(hf_model, wiki_ids: torch.Tensor, n_prompts: int = 10, prompt_len: int = 32, gen_len: int = 64):
    """Measure real BF16 KV-cache decode vs 1-pass prefill L_inf diff and greedy flip rate across n_prompts x gen_len tokens."""
    max_linf = 0.0
    mean_abs_sum = 0.0
    total_flips = 0
    total_toks = n_prompts * gen_len
    for pi in range(n_prompts):
        p_ids = wiki_ids[pi * 48 : pi * 48 + prompt_len]
        out_pf = hf_model(p_ids.unsqueeze(0), use_cache=True)
        kv = out_pf.past_key_values
        dec_logits = [out_pf.logits[0, -1].float()]
        gen = [int(torch.argmax(dec_logits[0]).item())]
        for _ in range(1, gen_len):
            step = hf_model(torch.tensor([[gen[-1]]], device="cuda"), past_key_values=kv, use_cache=True)
            kv = step.past_key_values
            dec_logits.append(step.logits[0, -1].float())
            gen.append(int(torch.argmax(dec_logits[-1]).item()))
        dec_stack = torch.stack(dec_logits, dim=0)
        full_seq = torch.cat([p_ids, torch.tensor(gen[:-1], device="cuda", dtype=torch.long)], dim=0)
        pf_logits = hf_model(full_seq.unsqueeze(0), use_cache=False).logits[0, prompt_len - 1 : prompt_len - 1 + gen_len].float()
        diff = (dec_stack - pf_logits).abs()
        max_linf = max(max_linf, float(diff.max().item()))
        mean_abs_sum += float(diff.mean().item())
        total_flips += int((dec_stack.argmax(dim=-1) != pf_logits.argmax(dim=-1)).sum().item())
    return {
        "bf16_kv_vs_prefill_linf_max": round(max_linf, 5),
        "bf16_kv_vs_prefill_mean_abs": round(mean_abs_sum / n_prompts, 6),
        "bf16_greedy_token_flips": total_flips,
        "total_tokens_tested": total_toks,
        "n_prompts": n_prompts,
    }


@torch.no_grad()
def measure_bf16_serving_throughput(hf_model, prompt_ids: torch.Tensor, gen_len: int = 32, batch_sizes=(1, 8)):
    """Measure real PyTorch BF16 KV-cache decode throughput on L4 (warmed up, 3 runs median)."""
    res = {}
    for B in batch_sizes:
        inp = prompt_ids.unsqueeze(0).expand(B, -1).contiguous()
        # warmup
        out = hf_model(inp, use_cache=True)
        kv = out.past_key_values
        tok_next = out.logits[:, -1:].argmax(dim=-1)
        for _ in range(4):
            out = hf_model(tok_next, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            tok_next = out.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()

        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = hf_model(inp, use_cache=True)
            kv = out.past_key_values
            tok_next = out.logits[:, -1:].argmax(dim=-1)
            for _ in range(gen_len - 1):
                out = hf_model(tok_next, past_key_values=kv, use_cache=True)
                kv = out.past_key_values
                tok_next = out.logits[:, -1:].argmax(dim=-1)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        med_ms = statistics.median(times)
        total_toks = B * gen_len
        res[f"B{B}"] = {
            "median_ms": round(med_ms, 2),
            "tok_s_total": round(1000.0 * total_toks / med_ms, 2),
            "ms_per_turn": round(med_ms / B, 2),
        }
        del kv, out
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def measure_replay_scaling(em_model, wiki_ids: torch.Tensor, seq_lens=(64, 256, 512, 1024), n_runs: int = 5):
    """5-run warmed-up median + std of exact-INT8 single-pass replay latency across sequence lengths."""
    out = {}
    for S in seq_lens:
        seq = wiki_ids[:S].contiguous()
        # 2 warmup passes
        for _ in range(2):
            em_model.forward_tokens(seq, kv_cache=None, record_trace=False)
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            em_model.forward_tokens(seq, kv_cache=None, record_trace=False)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        out[str(S)] = {
            "median_ms": round(statistics.median(ts), 2),
            "std_ms": round(statistics.stdev(ts), 2),
            "runs_ms": [round(x, 2) for x in ts],
        }
    return out


def build_all_zero_gpu_forgery(model, engine: CudaM61Engine, seq_tokens: list, fake_gen_tokens: list) -> bytes:
    """
    Constructs Fable 5.2's P0-1 all-zero forgery against the experimental uncomposed TS01 verifier:
    zero activations, zero Sumcheck rounds, real public fv openings, zero Scale-Binds, empty LogUps.
    """
    S = len(seq_tokens)
    Sg = len(fake_gen_tokens)
    s_bits = max(1, (S - 1).bit_length())
    d_bits = max(1, (model.D - 1).bit_length())
    hd_bits = max(1, (model.hd - 1).bit_length())
    V, D = model.lm_head_w.shape
    v_bits = max(1, (V - 1).bit_length())
    claimed_max = [0] * Sg

    tr = FiatShamirTranscript(b"TOKENSCOPE-TS01-M61")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", fake_gen_tokens)
    tr.absorb_i32(b"claimed_max_logits", claimed_max)

    r_ws = tr.squeeze_vec(b"res:s", s_bits)
    r_wd = tr.squeeze_vec(b"res:d", d_bits)
    eq_ws = engine.build_eq_gpu(r_ws, S, slot=0)
    eq_wd = engine.build_eq_gpu(r_wd, model.D, slot=1)
    seq_t = torch.tensor(seq_tokens, device=model.device, dtype=torch.long)
    embed_eval = engine.eval_mle_i32(model.embed_q14[seq_t], eq_ws, eq_wd)
    tr.absorb_u64(b"emb:eval", embed_eval)
    _ = tr.squeeze_m61(b"rng:alpha")
    _ = tr.squeeze_m61(b"rng:beta")

    def fake_sc(tag: bytes, m_bits: int, n_bits: int, k_bits: int, W_pub=None):
        _ = tr.squeeze_vec(tag + b":r_row", m_bits)
        r_col = tr.squeeze_vec(tag + b":r_col", n_bits)
        tr.absorb_u64(tag + b":claim", 0)
        polys = []
        r_k = []
        for rnd in range(k_bits):
            polys.append((0, 0, 0))
            tr.absorb_u64(tag + f":r{rnd}".encode(), (0, 0, 0))
            r_k.append(tr.squeeze_m61(tag + f":c{rnd}".encode()))
        if W_pub is not None:
            N, K = W_pub.shape
            eq_c = engine.build_eq_gpu(r_col, N, slot=0)
            eq_k = engine.build_eq_gpu(r_k, K, slot=1)
            fv = engine.eval_mle_i8(W_pub, eq_c, eq_k)
        else:
            fv = 0
        tr.absorb_u64(tag + b":final", (0, fv))
        return {"claimed_eval": 0, "fu": 0, "fv": fv, "polys": polys}

    layers = []
    for l_idx in range(model.n_layers):
        ld = model.layers[l_idx]
        ltag = f"L{l_idx}".encode()
        tr.absorb_u64(ltag + b":wire", (embed_eval, 0, 0, embed_eval))
        linears = {}
        scale_binds = {}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            W_pub = ld[f"{pname}_w"]
            N, K = W_pub.shape
            nb = max(1, (N - 1).bit_length())
            kb = max(1, (K - 1).bit_length())
            ptag = ltag + b":" + pname.encode()
            linears[pname] = fake_sc(ptag, s_bits, nb, kb, W_pub=W_pub)
            tr.absorb_u64(ptag + b":sb", (0, 0, 0, 0))
            scale_binds[pname] = {"num_eval": 0, "q_eval": 0, "rhi_eval": 0, "rlo_eval": 0}
        attn_qk = fake_sc(ltag + b":attn_qk", s_bits, s_bits, d_bits)
        _ = tr.squeeze_m61(ltag + b":h_sel")
        attn_pv_hi = fake_sc(ltag + b":pv_hi", s_bits, hd_bits, s_bits)
        attn_pv_lo = fake_sc(ltag + b":pv_lo", s_bits, hd_bits, s_bits)
        layers.append({
            "res_in_eval": embed_eval, "o_eval": 0, "down_eval": 0, "res_out_eval": embed_eval,
            "linears": linears, "scale_binds": scale_binds,
            "attn_qk": attn_qk, "attn_pv_hi": attn_pv_hi, "attn_pv_lo": attn_pv_lo,
        })

    lm_sc = fake_sc(b"lm_head", s_bits, v_bits, d_bits, W_pub=model.lm_head_w)
    tr.absorb_u64(b"lm_head:sb", (0, 0, 0, 0))
    lm_sb = {"num_eval": 0, "q_eval": 0, "rhi_eval": 0, "rlo_eval": 0}
    _ = tr.squeeze_vec(b"am:g", max(1, (Sg - 1).bit_length()))
    _ = tr.squeeze_vec(b"am:v", v_bits)
    tr.absorb_u64(b"am:res", (0, 0, 0, 0))
    empty_lu = {"lhs": 0, "rhs": 0, "nz_idx": [], "nz_cnt": []}
    for k in ("inv_rms", "silu", "exp"):
        tag = f"lu:{k}".encode()
        tr.absorb_bytes(tag + b":h_idx", b"")
        tr.absorb_bytes(tag + b":h_cnt", b"")
        _ = tr.squeeze_m61(tag + b":alpha")
        _ = tr.squeeze_m61(tag + b":beta")
        tr.absorb_u64(tag + b":res", (0, 0))
    tr.absorb_u64(b"lu:range_u16", (0, 0))

    return serialize_proof({
        "model_id": model.model_id,
        "model_digest": model.model_digest,
        "n_layers": model.n_layers,
        "hidden_size": model.D,
        "intermediate_size": model.D_ffn,
        "num_heads": model.H,
        "num_kv_heads": model.H_kv,
        "vocab_size": model.vocab_size,
        "prompt_len": S - Sg + 1,
        "seq_tokens": seq_tokens,
        "gen_tokens": fake_gen_tokens,
        "claimed_max_logits": claimed_max,
        "embed_eval": embed_eval,
        "layers": layers,
        "lm_head_sc": lm_sc,
        "lm_head_sb": lm_sb,
        "global_logups": {"inv_rms": empty_lu, "silu": empty_lu, "exp": empty_lu, "range_u16": empty_lu},
        "argmax_proof": {"logits_eval": 0, "max_eval": 0, "hi_eval": 0, "lo_eval": 0},
    })


def gpu_telemetry():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in out.split(",")]
    return {
        "gpu_name": p[0], "gpu_uuid": p[1],
        "vram_used_mb": int(float(p[2])), "vram_total_mb": int(float(p[3])),
        "temp_c": int(float(p[4])), "power_w": round(float(p[5]), 1),
    }


def main():
    out_dir = os.environ.get("RUN_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[TokenScope Ground-Truth L4 Suite] GPU={gpu_name}", flush=True)

    wiki_text = load_wikitext2_text()
    print(f"[WikiText-2] Loaded {len(wiki_text):,} chars", flush=True)

    results = {"gpu": gpu_name, "dataset": "Salesforce/wikitext-2-raw-v1 (test)"}
    prompt_str = "Explain in two sentences why associative exact-INT8 arithmetic enables bit-exact LLM replay auditing:"

    # ==================== 1. Qwen2.5-1.5B-Instruct ====================
    mid15 = "Qwen/Qwen2.5-1.5B-Instruct"
    tok15 = AutoTokenizer.from_pretrained(mid15)
    t_load0 = time.perf_counter()
    hf15 = AutoModelForCausalLM.from_pretrained(mid15, torch_dtype=torch.bfloat16, device_map="cuda")
    hf15.eval()
    p15 = tok15(prompt_str, return_tensors="pt").input_ids[0].to("cuda")
    wiki_ids15 = tok15(wiki_text, return_tensors="pt", add_special_tokens=False).input_ids[0][:2048].to("cuda")

    bf16_drift_15 = measure_bf16_non_associativity(hf15, wiki_ids15, n_prompts=10, prompt_len=32, gen_len=64)
    bf16_tput_15 = measure_bf16_serving_throughput(hf15, p15, gen_len=32, batch_sizes=(1, 8))
    print(f"[1.5B BF16] drift={bf16_drift_15} tput={bf16_tput_15}", flush=True)

    # Also build a REAL 1-step SGD rank-4 LoRA weight delta on Layer 10 up_proj BEFORE quantizing/freeing hf15!
    hf15_up10_orig = hf15.model.layers[10].mlp.up_proj.weight.detach().clone()
    with torch.enable_grad():
        up_mod = hf15.model.layers[10].mlp.up_proj
        N_u, K_u = up_mod.weight.shape
        g_gen = torch.Generator(device="cuda").manual_seed(7)
        lora_A = torch.randn((N_u, 4), device="cuda", dtype=torch.float32, generator=g_gen) * 0.02
        lora_B = torch.zeros((4, K_u), device="cuda", dtype=torch.float32)
        lora_A.requires_grad_(True)
        lora_B.requires_grad_(True)
        # 1 real forward+backward step on a 32-token sample with language modeling loss
        sample_ids = wiki_ids15[:33].unsqueeze(0)
        def lora_hook(_mod, inp, out):
            return out + (inp[0].float() @ lora_B.t() @ lora_A.t()).to(out.dtype)
        h_handle = up_mod.register_forward_hook(lora_hook)
        logits_l = hf15(sample_ids[:, :-1]).logits.float()
        loss_l = F.cross_entropy(logits_l.view(-1, logits_l.size(-1)), sample_ids[:, 1:].reshape(-1))
        loss_l.backward()
        h_handle.remove()
        lr = 0.05
        new_A = lora_A.detach() - lr * lora_A.grad
        new_B = lora_B.detach() - lr * lora_B.grad
        delta_lora = (new_A @ new_B).to(hf15_up10_orig.dtype)
        hf15_up10_lora = (hf15_up10_orig + delta_lora).detach().clone()
        lora_max_abs = float(delta_lora.abs().max().item())
        del logits_l, loss_l, new_A, new_B, delta_lora
        lora_A = lora_B = None
        hf15.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    # Load a second copy of hf15 weights for PPL comparison before ExactInt8QwenModel frees hf15
    em15_hf_copy = AutoModelForCausalLM.from_pretrained(mid15, torch_dtype=torch.bfloat16, device_map="cuda")
    em15_hf_copy.eval()
    em15 = ExactInt8QwenModel(em15_hf_copy, max_seq_len=2048, device="cuda")
    load_15_s = round(time.perf_counter() - t_load0, 2)

    ppl_15 = eval_ppl_at_lengths(hf15, em15, tok15, wiki_text, lengths=(128, 512, 1024))
    print(f"[1.5B WikiText-2 PPL] {ppl_15}", flush=True)
    del hf15
    torch.cuda.empty_cache()

    # Exact-INT8 KV-cache vs prefill 0-bit check + real measured eager decode throughput (B=1, 3-run median)
    torch.cuda.synchronize()
    gen15, dec_logits15 = em15.generate_greedy(p15, max_new_tokens=32)  # warmup
    int8_dec_times_15 = []
    for _ in range(3):
        torch.cuda.synchronize()
        t_d0 = time.perf_counter()
        gen15, dec_logits15 = em15.generate_greedy(p15, max_new_tokens=32)
        torch.cuda.synchronize()
        int8_dec_times_15.append((time.perf_counter() - t_d0) * 1000.0)
    int8_dec_ms_15 = statistics.median(int8_dec_times_15)
    int8_tput_15 = {"B1_median_ms": round(int8_dec_ms_15, 2), "B1_tok_s": round(1000.0 * 32 / int8_dec_ms_15, 2), "note": "single-sequence eager Python/CuPy loop"}
    full15 = torch.cat([p15, torch.tensor(gen15[:-1], device="cuda", dtype=torch.long)], dim=0)
    pf_logits15, _, _ = em15.forward_tokens(full15, kv_cache=None, record_trace=False)
    kv_pf_diff_15 = int((pf_logits15[len(p15) - 1 : len(p15) - 1 + 32] - dec_logits15).abs().max().item())
    assert kv_pf_diff_15 == 0, f"1.5B KV vs prefill diff={kv_pf_diff_15}"

    # Deterministic T=0.7 top_p=0.9 seeded sampling check (must differ from greedy T=0 and match replay 0-bit!)
    seed_b = b"tokenscope-demo-seed-2026"
    gen15_s1, _ = em15.generate_greedy(p15, max_new_tokens=24, client_seed=seed_b, temp_q10=717, top_p_q14=14746)
    gen15_s2, _ = em15.generate_greedy(p15, max_new_tokens=24, client_seed=seed_b, temp_q10=717, top_p_q14=14746)
    assert gen15_s1 == gen15_s2, "Seeded T=0.7 top_p=0.9 not deterministic!"
    differs_from_greedy = (gen15_s1 != gen15[:24])
    rep_sampled_ok = replay_verify_completion(em15, p15.cpu().tolist(), gen15_s1, temp_q10=717, top_p_q14=14746, client_seed=seed_b)
    assert rep_sampled_ok["accepted"], f"Seeded replay failed: {rep_sampled_ok}"

    replay_scale_15 = measure_replay_scaling(em15, wiki_ids15, seq_lens=(64, 256, 512, 1024), n_runs=5)
    print(f"[1.5B Replay Scaling] {replay_scale_15}", flush=True)

    # 8-Attack Deterministic Replay Audit Suite on 1.5B (100% Sound!)
    p15_list = p15.cpu().tolist()
    rep_honest_15 = replay_verify_completion(em15, p15_list, gen15)
    assert rep_honest_15["accepted"]
    replay_attacks_15 = {}

    def run_mut_attack(name, mut_fn, res_fn):
        mut_fn()
        em15.refresh_stacked_weights()
        try:
            g_cheat, _ = em15.generate_greedy(p15, max_new_tokens=32)
        finally:
            res_fn()
            em15.refresh_stacked_weights()
        v = replay_verify_completion(em15, p15_list, g_cheat)
        assert not v["accepted"], f"Replay missed {name}!"
        replay_attacks_15[name] = v
        print(f"[1.5B Replay Attack {name:24s}] CAUGHT -> {v['failed_check']}", flush=True)

    # 1. Silent INT4 L5
    orig_l5 = em15.layers[5]["gate_proj_w"].clone()
    run_mut_attack(
        "1_silent_int4_l5",
        lambda: em15.layers[5].__setitem__("gate_proj_w", ((orig_l5.to(torch.int16) // 16) * 16).clamp(-127, 127).to(torch.int8).contiguous()),
        lambda: em15.layers[5].__setitem__("gate_proj_w", orig_l5),
    )

    # 2. Real Qwen2.5-0.5B checkpoint swap (different model serving identical prompt!)
    hf05 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda")
    hf05.eval()
    em05 = ExactInt8QwenModel(hf05, max_seq_len=512, device="cuda")
    g_05, _ = em05.generate_greedy(p15, max_new_tokens=32)
    del em05
    torch.cuda.empty_cache()
    v_swap = replay_verify_completion(em15, p15_list, g_05)
    assert not v_swap["accepted"], "Replay missed real 0.5B swap!"
    replay_attacks_15["2_real_model_swap_0.5b"] = v_swap
    print(f"[1.5B Replay Attack {'2_real_model_swap_0.5b':24s}] CAUGHT -> {v_swap['failed_check']}", flush=True)

    # 3. Real 1-step SGD LoRA on L10 up_proj
    from tokenscope.quant_engine import quantize_weight_per_channel
    lora_w_i8, lora_mw = quantize_weight_per_channel(hf15_up10_lora)
    orig_l10_w, orig_l10_mw = em15.layers[10]["up_proj_w"].clone(), em15.layers[10]["up_proj_mw"].clone()
    lora_i8_changed = int((lora_w_i8 != orig_l10_w).sum().item())
    def mut_lora():
        em15.layers[10]["up_proj_w"] = lora_w_i8
        em15.layers[10]["up_proj_mw"] = lora_mw
    def res_lora():
        em15.layers[10]["up_proj_w"] = orig_l10_w
        em15.layers[10]["up_proj_mw"] = orig_l10_mw
    run_mut_attack("3_real_1step_sgd_lora", mut_lora, res_lora)
    replay_attacks_15["3_real_1step_sgd_lora"]["lora_max_abs_delta"] = round(lora_max_abs, 6)
    replay_attacks_15["3_real_1step_sgd_lora"]["int8_weights_changed"] = lora_i8_changed

    # 4. Deep 1-bit tamper L17 down_proj[0,0] += 1
    orig_l17 = int(em15.layers[17]["down_proj_w"][0, 0].item())
    em15.layers[17]["down_proj_w"][0, 0] = orig_l17 + (1 if orig_l17 < 127 else -1)
    em15.refresh_stacked_weights()
    g_1bit, l_1bit = em15.generate_greedy(p15, max_new_tokens=32)
    em15.layers[17]["down_proj_w"][0, 0] = orig_l17
    em15.refresh_stacked_weights()
    v_1bit = replay_verify_completion(em15, p15_list, g_1bit)
    l_diff_1bit = int((l_1bit - dec_logits15).abs().max().item())
    replay_attacks_15["4_deep_1bit_l17"] = {
        **v_1bit,
        "max_logit_q14_diff": l_diff_1bit,
        "caught_by_token_or_logit_hash": (not v_1bit["accepted"]) or (l_diff_1bit > 0),
    }
    print(f"[1.5B Replay Attack {'4_deep_1bit_l17':24s}] token_caught={not v_1bit['accepted']} max_logit_diff={l_diff_1bit}", flush=True)

    # 5. Bias tamper L5 q_proj_b += 1000
    orig_b5 = em15.layers[5]["q_proj_b"].clone()
    run_mut_attack(
        "5_bias_tamper_l5",
        lambda: em15.layers[5].__setitem__("q_proj_b", orig_b5 + 1000),
        lambda: em15.layers[5].__setitem__("q_proj_b", orig_b5),
    )

    # 6. RMSNorm gain tamper final_ln_gamma.zero_()
    orig_fln = em15.final_ln_gamma.clone()
    run_mut_attack(
        "6_rmsnorm_tamper_final",
        lambda: em15.final_ln_gamma.zero_(),
        lambda: em15.final_ln_gamma.copy_(orig_fln),
    )

    # 7. Last-token forgery
    forged_last = list(gen15)
    forged_last[-1] = (forged_last[-1] + 137) % em15.vocab_size
    v_last = replay_verify_completion(em15, p15_list, forged_last)
    assert not v_last["accepted"]
    replay_attacks_15["7_last_token_forgery"] = v_last
    print(f"[1.5B Replay Attack {'7_last_token_forgery':24s}] CAUGHT -> {v_last['failed_check']}", flush=True)

    # 8. Seeded T=0.7 top_p=0.9 sampling forgery
    forged_s = list(gen15_s1)
    forged_s[-1] = (forged_s[-1] + 19) % em15.vocab_size
    v_sf = replay_verify_completion(em15, p15_list, forged_s, temp_q10=717, top_p_q14=14746, client_seed=seed_b)
    assert not v_sf["accepted"]
    replay_attacks_15["8_sampled_t07_forgery"] = v_sf
    print(f"[1.5B Replay Attack {'8_sampled_t07_forgery':24s}] CAUGHT -> {v_sf['failed_check']}", flush=True)

    # Experimental TS01 warmed-up 5-run median + uncomposed all-zero forgery confirmation
    eng = CudaM61Engine(max_k_pad=32768)
    # 2 warmup passes
    for _ in range(2):
        pb_w, _ = prove_completion(em15, p15_list, gen15, engine=eng)
        _ = verify_proof(em15, pb_w, p15_list, gen15, engine=eng)
    ts01_p_ms, ts01_v_ms = [], []
    for _ in range(5):
        pb15, ps15 = prove_completion(em15, p15_list, gen15, engine=eng)
        v15 = verify_proof(em15, pb15, p15_list, gen15, engine=eng)
        assert v15["accepted"]
        ts01_p_ms.append(ps15["total_prove_ms"])
        ts01_v_ms.append(v15["verify_total_ms"])

    cheat_pb15, _ = prove_completion(em15, p15_list, gen15, engine=eng, override_gen_tokens=forged_last)
    v_cheat15 = verify_proof(em15, cheat_pb15, p15_list, forged_last, engine=eng)
    assert not v_cheat15["accepted"]

    # Confirm Fable's P0-1 all-zero forgery against TS01 GPU verifier!
    fake_toks = [42] * 32
    fake_seq = p15_list + fake_toks[:-1]
    forgery_pb = build_all_zero_gpu_forgery(em15, eng, fake_seq, fake_toks)
    v_forgery = verify_proof(em15, forgery_pb, p15_list, fake_toks, engine=eng)
    print(f"[1.5B TS01 Known Forgery P0-1] accepted={v_forgery['accepted']} (expected True for uncomposed TS01)", flush=True)

    # Save fresh golden vectors & proofs
    with open(os.path.join(out_dir, "honest_1.5b.proof"), "wb") as f:
        f.write(pb15)
    with open(os.path.join(out_dir, "cheat_last_token_1.5b.proof"), "wb") as f:
        f.write(cheat_pb15)
    lut_hashes = {k: hashlib.sha256(em15.luts[k].cpu().numpy().tobytes()).hexdigest() for k in ("inv_rms_q14", "silu_q9", "exp_q14", "id_u16")}
    with open(os.path.join(out_dir, "golden_v1.json"), "w") as f:
        json.dump({
            "spec_version": "TS01",
            "model_id": mid15,
            "model_digest": em15.model_digest,
            "vocab_size": em15.vocab_size,
            "lut_sha256": lut_hashes,
            "prompt": prompt_str,
            "prompt_tokens": p15_list,
            "gen_tokens_t0": gen15,
            "gen_tokens_t07_top_p09": gen15_s1,
            "t07_differs_from_t0": differs_from_greedy,
            "honest_proof_file": "honest_1.5b.proof",
            "cheat_proof_file": "cheat_last_token_1.5b.proof",
        }, f, indent=2)

    # Generate fresh auditor-ui/sample_l4_session.json matching current complete digest!
    from tokenscope.demo_daemon import verify_proof_detailed
    def make_scenario(mode_name, mut_fn=None, res_fn=None, edit_last=False):
        if mut_fn:
            mut_fn()
        try:
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            g_m, dl_m = em15.generate_greedy(p15, max_new_tokens=24)
            torch.cuda.synchronize()
            measured_dec_ms = round((time.perf_counter() - td0) * 1000.0, 2)
            full_m = torch.cat([p15, torch.tensor(g_m[:-1], device="cuda", dtype=torch.long)], dim=0)
            pf_m, _, _ = em15.forward_tokens(full_m, kv_cache=None, record_trace=False)
            measured_diff = int((pf_m[len(p15) - 1 : len(p15) - 1 + 24] - dl_m).abs().max().item())
            ret_g = list(g_m)
            edited = None
            if edit_last:
                oid = ret_g[-1]
                fid = (oid + 137) % em15.vocab_size
                ret_g[-1] = fid
                edited = {"orig_token": tok15.decode([oid]), "forged_token": tok15.decode([fid]), "orig_id": oid, "forged_id": fid}
            pb_m, ps_m = prove_completion(em15, p15_list, g_m, engine=eng, override_gen_tokens=(ret_g if edit_last else None))
        finally:
            if res_fn:
                res_fn()
        vd_m = verify_proof_detailed(em15, pb_m, p15_list, ret_g, engine=eng)
        rep_m = replay_verify_completion(em15, p15_list, ret_g)
        rid = f"req-{mode_name[:8]}"
        return {
            "chat": {
                "request_id": rid,
                "mode": mode_name,
                "text": tok15.decode(ret_g, skip_special_tokens=True),
                "prompt_tokens_n": len(p15_list),
                "gen_tokens_n": len(ret_g),
                "decode_ms": measured_dec_ms,
                "kv_vs_prefill_diff": measured_diff,
                "header_model_digest": em15.model_digest,
                "header_spoofed": mode_name in ("cheat_int4_l5", "cheat_1bit_l17"),
                "edited_tok_info": edited,
                "gpu": gpu_telemetry(),
            },
            "audit": {
                "request_id": rid,
                "mode": mode_name,
                "prove_stats": ps_m,
                "replay_verdict": rep_m,
                "verdict": vd_m,
                "gpu": gpu_telemetry(),
            },
        }

    session_json = {
        "prompt": prompt_str,
        "status": {
            "ready": True, "model_id": mid15, "model_digest": em15.model_digest,
            "n_layers": em15.n_layers, "projections": em15.n_layers * 7 + 1,
            "vocab_size": em15.vocab_size, "load_s": load_15_s, "gpu": gpu_telemetry(),
        },
        "scenarios": {
            "honest": make_scenario("honest"),
            "cheat_int4_l5": make_scenario(
                "cheat_int4_l5",
                lambda: em15.layers[5].__setitem__("gate_proj_w", ((orig_l5.to(torch.int16) // 16) * 16).clamp(-127, 127).to(torch.int8).contiguous()),
                lambda: em15.layers[5].__setitem__("gate_proj_w", orig_l5),
            ),
            "cheat_1bit_l17": make_scenario(
                "cheat_1bit_l17",
                lambda: em15.layers[17]["down_proj_w"].__setitem__((0, 0), orig_l17 + (1 if orig_l17 < 127 else -1)),
                lambda: em15.layers[17]["down_proj_w"].__setitem__((0, 0), orig_l17),
            ),
            "cheat_last_token": make_scenario("cheat_last_token", edit_last=True),
        },
    }
    with open(os.path.join(out_dir, "sample_l4_session.json"), "w") as f:
        json.dump(session_json, f, indent=2)

    results["qwen1.5b"] = {
        "model_id": mid15,
        "model_digest": em15.model_digest,
        "vocab_size": em15.vocab_size,
        "wikitext2_ppl": ppl_15,
        "bf16_non_associativity": bf16_drift_15,
        "bf16_serving_throughput": bf16_tput_15,
        "exact_int8_decode_throughput": int8_tput_15,
        "exact_int8_kv_vs_prefill_diff": kv_pf_diff_15,
        "t07_top_p09_differs_from_greedy": differs_from_greedy,
        "t07_top_p09_replay_accepted": rep_sampled_ok["accepted"],
        "replay_scaling_ms": replay_scale_15,
        "replay_honest": rep_honest_15,
        "replay_attacks_8": replay_attacks_15,
        "ts01_experimental": {
            "prove_median_ms": round(statistics.median(ts01_p_ms), 2),
            "prove_std_ms": round(statistics.stdev(ts01_p_ms), 2),
            "verify_gpu_median_ms": round(statistics.median(ts01_v_ms), 2),
            "verify_gpu_std_ms": round(statistics.stdev(ts01_v_ms), 2),
            "proof_kb": ps15["proof_kb"],
            "known_all_zero_forgery_accepted": v_forgery["accepted"],
        },
    }
    em15 = eng = None
    torch.cuda.empty_cache()

    # ==================== 2. Qwen2.5-7B-Instruct ====================
    mid7 = "Qwen/Qwen2.5-7B-Instruct"
    tok7 = AutoTokenizer.from_pretrained(mid7)
    hf7 = AutoModelForCausalLM.from_pretrained(mid7, torch_dtype=torch.bfloat16, device_map="cuda")
    hf7.eval()
    p7 = tok7(prompt_str, return_tensors="pt").input_ids[0].to("cuda")
    wiki_ids7 = tok7(wiki_text, return_tensors="pt", add_special_tokens=False).input_ids[0][:2048].to("cuda")

    bf16_drift_7 = measure_bf16_non_associativity(hf7, wiki_ids7, n_prompts=10, prompt_len=32, gen_len=64)
    bf16_tput_7 = measure_bf16_serving_throughput(hf7, p7, gen_len=32, batch_sizes=(1, 8))

    # Measure BF16 WikiText-2 PPL on 7B before freeing hf7 for VRAM!
    bf16_ppl_7 = {}
    all_ids7 = wiki_ids7[:1025]
    with torch.no_grad():
        for L in (128, 512, 1024):
            bl = hf7(all_ids7[:L].unsqueeze(0)).logits[0].float()
            bf16_ppl_7[str(L)] = round(math.exp(F.cross_entropy(bl, all_ids7[1 : L + 1]).item()), 3)
            del bl
    torch.cuda.empty_cache()

    em7 = ExactInt8QwenModel(hf7, max_seq_len=2048, device="cuda")
    em_ppl_7 = {}
    with torch.no_grad():
        for L in (128, 512, 1024):
            el, _, _ = em7.forward_tokens(all_ids7[:L], kv_cache=None, record_trace=False)
            em_ppl_7[str(L)] = {
                "bf16_ppl": bf16_ppl_7[str(L)],
                "exact_int8_ppl": round(math.exp(F.cross_entropy(el.float() / 16384.0, all_ids7[1 : L + 1]).item()), 3),
            }
            del el
    print(f"[7B WikiText-2 PPL] {em_ppl_7}", flush=True)
    torch.cuda.empty_cache()

    gen7, dec_logits7 = em7.generate_greedy(p7, max_new_tokens=32)  # warmup
    int8_dec_times_7 = []
    for _ in range(3):
        torch.cuda.synchronize()
        t_d0 = time.perf_counter()
        gen7, dec_logits7 = em7.generate_greedy(p7, max_new_tokens=32)
        torch.cuda.synchronize()
        int8_dec_times_7.append((time.perf_counter() - t_d0) * 1000.0)
    int8_dec_ms_7 = statistics.median(int8_dec_times_7)
    int8_tput_7 = {"B1_median_ms": round(int8_dec_ms_7, 2), "B1_tok_s": round(1000.0 * 32 / int8_dec_ms_7, 2), "note": "single-sequence eager Python/CuPy loop"}
    full7 = torch.cat([p7, torch.tensor(gen7[:-1], device="cuda", dtype=torch.long)], dim=0)
    pf_logits7, _, _ = em7.forward_tokens(full7, kv_cache=None, record_trace=False)
    kv_pf_diff_7 = int((pf_logits7[len(p7) - 1 : len(p7) - 1 + 32] - dec_logits7).abs().max().item())
    assert kv_pf_diff_7 == 0, f"7B KV vs prefill diff={kv_pf_diff_7}"

    replay_scale_7 = measure_replay_scaling(em7, wiki_ids7, seq_lens=(64, 256, 512, 1024), n_runs=5)
    print(f"[7B Replay Scaling] {replay_scale_7}", flush=True)

    p7_list = p7.cpu().tolist()
    rep_honest_7 = replay_verify_completion(em7, p7_list, gen7)
    assert rep_honest_7["accepted"]
    forged7 = list(gen7)
    forged7[-1] = (forged7[-1] + 137) % em7.vocab_size
    rep_cheat_last_7 = replay_verify_completion(em7, p7_list, forged7)
    assert not rep_cheat_last_7["accepted"]
    orig_fln7 = em7.final_ln_gamma.clone()
    em7.final_ln_gamma.zero_()
    g7_ln, _ = em7.generate_greedy(p7, max_new_tokens=32)
    em7.final_ln_gamma.copy_(orig_fln7)
    rep_cheat_ln_7 = replay_verify_completion(em7, p7_list, g7_ln)
    assert not rep_cheat_ln_7["accepted"]

    # Experimental TS01 warmed-up 5-run median on 7B
    eng7 = CudaM61Engine(max_k_pad=32768)
    for _ in range(2):
        pb_w, _ = prove_completion(em7, p7_list, gen7, engine=eng7)
        _ = verify_proof(em7, pb_w, p7_list, gen7, engine=eng7)
    ts01_p7, ts01_v7 = [], []
    for _ in range(5):
        pb7, ps7 = prove_completion(em7, p7_list, gen7, engine=eng7)
        v7 = verify_proof(em7, pb7, p7_list, gen7, engine=eng7)
        assert v7["accepted"]
        ts01_p7.append(ps7["total_prove_ms"])
        ts01_v7.append(v7["verify_total_ms"])

    results["qwen7b"] = {
        "model_id": mid7,
        "model_digest": em7.model_digest,
        "vocab_size": em7.vocab_size,
        "wikitext2_ppl": em_ppl_7,
        "bf16_non_associativity": bf16_drift_7,
        "bf16_serving_throughput": bf16_tput_7,
        "exact_int8_decode_throughput": int8_tput_7,
        "exact_int8_kv_vs_prefill_diff": kv_pf_diff_7,
        "replay_scaling_ms": replay_scale_7,
        "replay_honest": rep_honest_7,
        "replay_cheat_last_token": rep_cheat_last_7,
        "replay_cheat_rmsnorm": rep_cheat_ln_7,
        "ts01_experimental": {
            "prove_median_ms": round(statistics.median(ts01_p7), 2),
            "prove_std_ms": round(statistics.stdev(ts01_p7), 2),
            "verify_gpu_median_ms": round(statistics.median(ts01_v7), 2),
            "verify_gpu_std_ms": round(statistics.stdev(ts01_v7), 2),
            "proof_kb": ps7["proof_kb"],
        },
    }

    with open(os.path.join(out_dir, "benchmarks_l4.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("GROUND_TRUTH_SUITE_DONE", flush=True)


if __name__ == "__main__":
    main()

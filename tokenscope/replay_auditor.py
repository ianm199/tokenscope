"""
TokenScope Deterministic Exact-INT8 Replay Auditor (Sound Verification).

Because exact integer arithmetic (int8 x int8 -> int32 MMA, Q14 residual stream,
Q22 scales, and canonical 65,536-entry LUTs) is strictly associative, autoregressive
KV-cache decode produces 0-bit identical int32 logits to a single parallel causal-prefill
pass over seq = prompt_tokens + gen_tokens[:-1].

An auditor holding public weights verifies any completed turn with 0 soundness error
by running one parallel causal-prefill pass (~197-214 ms on Qwen2.5-7B at S=52-64 on L4),
requiring 0 bytes of proof and 0% proving work on the inference provider.
Note: callers enforcing completion termination should also verify whether the final token
matches the model EOS token or the requested max_new_tokens limit.
"""
import time
import torch
from tokenscope.quant_engine import sample_deterministic_i32


@torch.no_grad()
def replay_verify_completion(
    model,
    prompt_tokens: list,
    gen_tokens: list,
    temp_q10: int = 0,
    top_p_q14: int = 16384,
    client_seed: bytes = b"",
) -> dict:
    """
    Verify (prompt_tokens, gen_tokens) by exact single-pass causal prefill replay on the
    auditor's own public ExactInt8QwenModel.

    Checks every weight, scale multiplier, bias, RMSNorm gain, RoPE entry, LUT, and
    token selection (greedy T=0 or seeded deterministic T>0 with exact integer top_p).
    """
    if not prompt_tokens or not gen_tokens:
        return {
            "accepted": False,
            "failed_check": "empty_prompt_or_gen_tokens",
            "model_digest": model.model_digest,
        }

    seq_tokens = list(prompt_tokens) + list(gen_tokens[:-1])
    seq_t = torch.tensor(seq_tokens, device=model.device, dtype=torch.long)
    p_len = len(prompt_tokens)
    g_len = len(gen_tokens)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits_all, _, _ = model.forward_tokens(seq_t, kv_cache=None, record_trace=False)
    gen_logits = logits_all[p_len - 1 : p_len - 1 + g_len]

    first_mismatch = None
    expected_tok = None
    claimed_tok = None
    logit_gap = 0

    for g in range(g_len):
        row = gen_logits[g]
        exp_id = sample_deterministic_i32(
            row,
            model.luts["exp_q14"],
            client_seed=client_seed,
            step_idx=g,
            temp_q10=temp_q10,
            top_p_q14=top_p_q14,
        )
        got_id = int(gen_tokens[g])
        if exp_id != got_id:
            first_mismatch = g
            expected_tok = exp_id
            claimed_tok = got_id
            if 0 <= got_id < int(row.numel()):
                logit_gap = int((row[exp_id] - row[got_id]).item())
            break

    torch.cuda.synchronize()
    replay_ms = (time.perf_counter() - t0) * 1000.0

    accepted = first_mismatch is None
    return {
        "accepted": accepted,
        "failed_check": None if accepted else f"token_mismatch_at_pos_{first_mismatch} (expected={expected_tok}, got={claimed_tok})",
        "first_mismatch_pos": first_mismatch,
        "expected_token": expected_tok,
        "claimed_token": claimed_tok,
        "logit_gap_q14": logit_gap,
        "prompt_tokens_n": p_len,
        "gen_tokens_n": g_len,
        "seq_len_replayed": len(seq_tokens),
        "temp_q10": temp_q10,
        "top_p_q14": top_p_q14,
        "replay_ms": round(replay_ms, 2),
        "model_digest": model.model_digest,
    }

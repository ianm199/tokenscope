"""
TokenScope Deterministic Exact-INT8 Replay Auditor (Sound Verification).

Because exact integer arithmetic (int8 x int8 -> int32 MMA, Q14 residual stream,
Q22 scales, canonical Decimal 65,536-entry LUTs, and exact 14-bit Flash-style integer
attention) is strictly associative, autoregressive KV-cache decode (at any batch size
B=1..32+) produces 0-bit identical int32 logits to a single parallel causal-prefill
pass over seq = prompt_tokens + gen_tokens[:-1].

An auditor holding public weights verifies any completed turn with 0 soundness error,
0 bytes of proof, and 0% proving work on the inference provider, including EOS and
truncation enforcement.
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
    eos_token_id: int = None,
    max_new_tokens: int = None,
    claimed_finish_reason: str = None,
) -> dict:
    """
    Verify (prompt_tokens, gen_tokens) by exact single-pass causal prefill replay on the
    auditor's own public ExactInt8QwenModel.

    Checks every returned token (greedy T=0 or seeded deterministic T>0 with exact integer
    top_p) and optional EOS / early-truncation termination rules against the exact public
    model. Weight edits that leave all audited output tokens unchanged are outside the scope
    of token-only replay.
    """
    if not prompt_tokens or not gen_tokens:
        return {
            "accepted": False,
            "failed_check": "empty_prompt_or_gen_tokens",
            "model_digest": model.model_digest,
        }

    p_len = len(prompt_tokens)
    g_len = len(gen_tokens)

    # 1. Termination / EOS / truncation checks (fast, before GPU replay)
    if max_new_tokens is not None and g_len > max_new_tokens:
        return {
            "accepted": False,
            "failed_check": f"exceeded_max_new_tokens (got={g_len}, max={max_new_tokens})",
            "model_digest": model.model_digest,
        }

    if claimed_finish_reason not in (None, "stop", "length"):
        return {
            "accepted": False,
            "failed_check": f"invalid_finish_reason ({claimed_finish_reason!r})",
            "model_digest": model.model_digest,
        }

    vocab_size = int(model.vocab_size)
    for idx, t in enumerate(prompt_tokens):
        ti = int(t)
        if ti < 0 or ti >= vocab_size:
            return {
                "accepted": False,
                "failed_check": f"prompt_token_out_of_vocab_at_{idx} ({ti})",
                "model_digest": model.model_digest,
            }
    for idx, t in enumerate(gen_tokens):
        ti = int(t)
        if ti < 0 or ti >= vocab_size:
            return {
                "accepted": False,
                "failed_check": f"gen_token_out_of_vocab_at_{idx} ({ti})",
                "model_digest": model.model_digest,
            }

    if eos_token_id is not None:
        for i in range(g_len - 1):
            if int(gen_tokens[i]) == int(eos_token_id):
                return {
                    "accepted": False,
                    "failed_check": f"continued_past_eos_at_pos_{i}",
                    "first_mismatch_pos": i,
                    "model_digest": model.model_digest,
                }
        ended_with_eos = int(gen_tokens[-1]) == int(eos_token_id)
        if claimed_finish_reason == "stop" and not ended_with_eos:
            return {
                "accepted": False,
                "failed_check": "claimed_stop_without_eos",
                "model_digest": model.model_digest,
            }
        if claimed_finish_reason == "length":
            if ended_with_eos:
                return {
                    "accepted": False,
                    "failed_check": "claimed_length_on_eos_token",
                    "model_digest": model.model_digest,
                }
            if max_new_tokens is None:
                return {
                    "accepted": False,
                    "failed_check": "claimed_length_requires_max_new_tokens",
                    "model_digest": model.model_digest,
                }
            if g_len < max_new_tokens:
                return {
                    "accepted": False,
                    "failed_check": f"early_truncation (got={g_len}, expected_max={max_new_tokens})",
                    "model_digest": model.model_digest,
                }
        if claimed_finish_reason is None and max_new_tokens is not None:
            if not ended_with_eos and g_len < max_new_tokens:
                return {
                    "accepted": False,
                    "failed_check": f"early_truncation (got={g_len} < max={max_new_tokens} without EOS)",
                    "model_digest": model.model_digest,
                }
    else:
        if claimed_finish_reason == "stop":
            return {
                "accepted": False,
                "failed_check": "claimed_stop_without_eos_token_id",
                "model_digest": model.model_digest,
            }
        if claimed_finish_reason == "length" and max_new_tokens is None:
            return {
                "accepted": False,
                "failed_check": "claimed_length_requires_max_new_tokens",
                "model_digest": model.model_digest,
            }
        if max_new_tokens is not None and g_len < max_new_tokens:
            return {
                "accepted": False,
                "failed_check": f"early_truncation (got={g_len}, expected_max={max_new_tokens})",
                "model_digest": model.model_digest,
            }

    # 2. Exact single-pass causal prefill replay (computing lm_head only on [p_len-1 : S])
    seq_tokens = list(prompt_tokens) + list(gen_tokens[:-1])
    seq_t = torch.tensor(seq_tokens, device=model.device, dtype=torch.long)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if hasattr(model, "forward_fused_prefill"):
        gen_logits = model.forward_fused_prefill(seq_t, kv_cache=None, logits_start=p_len - 1)
    else:
        logits_all, _, _ = model.forward_tokens(seq_t, kv_cache=None, record_trace=False)
        gen_logits = logits_all[p_len - 1 : p_len - 1 + g_len]

    first_mismatch = None
    expected_tok = None
    claimed_tok = None
    logit_gap = None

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
        "all_tokens_exact_match": accepted,
        "prompt_tokens_n": p_len,
        "gen_tokens_n": g_len,
        "seq_len_replayed": len(seq_tokens),
        "temp_q10": temp_q10,
        "top_p_q14": top_p_q14,
        "eos_checked": eos_token_id is not None,
        "replay_ms": round(replay_ms, 2),
        "model_digest": model.model_digest,
    }

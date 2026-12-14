#!/usr/bin/env python3
"""
Reproducible live vLLM 0.35.0 integration & standalone replay parity test.
Requires an NVIDIA GPU with vLLM installed (`pip install vllm`).
"""
import json
import os
import sys
import time
import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tokenscope.quant_engine import ExactInt8QwenModel
from tokenscope.replay_auditor import replay_verify_completion
from tokenscope.vllm_plugin import build_vllm_exact_model_class


def main():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import vllm
    from vllm import LLM, SamplingParams, ModelRegistry

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    cls = build_vllm_exact_model_class()
    ModelRegistry.register_model("Qwen2ForCausalLM", cls)

    prompts = [
        "Explain in two sentences why associative exact-INT8 arithmetic enables bit-exact LLM replay auditing:",
        "What is 17 * 23? Show the answer directly:",
    ]

    llm = LLM(
        model=model_id,
        dtype="float32",
        max_model_len=1024,
        gpu_memory_utilization=0.5,
        max_num_seqs=1,
        enforce_eager=True,
        generation_config="vllm",
        disable_log_stats=True,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32))
    wall_s = time.perf_counter() - t0
    del llm
    torch.cuda.empty_cache()

    hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    ref_model = ExactInt8QwenModel(hf, max_seq_len=1024, device="cuda")
    del hf
    torch.cuda.empty_cache()

    total_out = sum(len(o.outputs[0].token_ids) for o in outputs)
    completions = []
    for o in outputs:
        p_ids = list(o.prompt_token_ids)
        g_ids = list(o.outputs[0].token_ids)
        v = replay_verify_completion(ref_model, p_ids, g_ids)
        assert v["accepted"], f"vLLM replay rejected: {v}"
        completions.append({
            "prompt": o.prompt,
            "prompt_tokens_n": len(p_ids),
            "gen_tokens_n": len(g_ids),
            "text": o.outputs[0].text,
            "replay_accepted": v["accepted"],
            "replay_ms": v["replay_ms"],
            "all_tokens_exact_match": v["all_tokens_exact_match"],
            "model_digest": ref_model.model_digest,
        })

    out = {
        "vllm_version": vllm.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "model_id": model_id,
        "registration_api": "vllm.ModelRegistry.register_model('Qwen2ForCausalLM', TokenScopeVllmQwen2ForCausalLM)",
        "vllm_wall_s": round(wall_s, 3),
        "vllm_output_toks_s": round(total_out / max(wall_s, 1e-6), 2),
        "all_replay_accepted": all(c["replay_accepted"] for c in completions),
        "completions": completions,
    }
    out_path = os.path.join(ROOT, "vectors", "wave2_vllm_l4.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

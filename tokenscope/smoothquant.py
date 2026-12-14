"""
Zero-runtime-overhead SmoothQuant calibration and folding for ExactInt8QwenModel.

Migrates activation outliers from per-token quantized activations into per-channel
quantized weights across all linear boundaries:
  1. in_ln_gamma -> (q_proj, k_proj, v_proj)
  2. v_proj rows/bias -> o_proj columns (shared per GQA KV head)
  3. post_ln_gamma -> (gate_proj, up_proj)
  4. up_proj rows/bias -> down_proj columns
  5. final_ln_gamma -> lm_head

Because every scale vector is absorbed statically into Q14 RMSNorm gains, Q14 biases,
and per-channel INT8 weights before model_digest hashing, runtime inference adds zero
operations and preserves 0-bit decode-prefill associativity.
"""
import torch


@torch.no_grad()
def collect_activation_scales(hf_model, calib_batches: list):
    """
    Run BF16 calibration sequences through hf_model and collect per-channel activation
    amax at every linear projection input boundary.
    """
    n_layers = hf_model.config.num_hidden_layers
    act_amax = {
        "in_norm": [None] * n_layers,
        "attn_out": [None] * n_layers,
        "post_norm": [None] * n_layers,
        "swiglu": [None] * n_layers,
        "final_norm": None,
    }
    hooks = []

    def _update(bucket, idx, x):
        vals = x.detach().float().abs().reshape(-1, x.shape[-1]).amax(dim=0).cpu()
        if idx is None:
            bucket["final_norm"] = vals if bucket["final_norm"] is None else torch.maximum(bucket["final_norm"], vals)
        else:
            prev = bucket[idx]
            bucket[idx] = vals if prev is None else torch.maximum(prev, vals)

    for l_idx, blk in enumerate(hf_model.model.layers):
        hooks.append(blk.self_attn.q_proj.register_forward_pre_hook(lambda m, inp, i=l_idx: _update(act_amax["in_norm"], i, inp[0])))
        hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(lambda m, inp, i=l_idx: _update(act_amax["attn_out"], i, inp[0])))
        hooks.append(blk.mlp.gate_proj.register_forward_pre_hook(lambda m, inp, i=l_idx: _update(act_amax["post_norm"], i, inp[0])))
        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(lambda m, inp, i=l_idx: _update(act_amax["swiglu"], i, inp[0])))

    hooks.append(hf_model.lm_head.register_forward_pre_hook(lambda m, inp: _update(act_amax, None, inp[0])))

    dev = next(hf_model.parameters()).device
    try:
        for ids in calib_batches:
            t = ids.to(dev) if isinstance(ids, torch.Tensor) else torch.tensor([ids], device=dev, dtype=torch.long)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            hf_model(t, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return act_amax


def _compute_s(act_max: torch.Tensor, w_max: torch.Tensor, alpha: float, clamp_min: float, clamp_max: float):
    a = act_max.float().clamp(min=1e-5)
    w = w_max.float().clamp(min=1e-5)
    s = (a.pow(alpha) / w.pow(1.0 - alpha)).clamp(min=clamp_min, max=clamp_max)
    return s


@torch.no_grad()
def apply_smoothquant_inplace(
    hf_model,
    act_amax: dict,
    alpha: float = 0.5,
    fold_v_o: bool = True,
    fold_up_down: bool = True,
    fold_lm_head: bool = True,
):
    """
    Fold SmoothQuant migration scales in-place into an HF Qwen2.5 model before
    ExactInt8QwenModel quantization.
    """
    cfg = hf_model.config
    n_layers = cfg.num_hidden_layers
    H = cfg.num_attention_heads
    H_kv = cfg.num_key_value_heads
    hd = cfg.hidden_size // H
    gqa = H // H_kv

    for l_idx in range(n_layers):
        blk = hf_model.model.layers[l_idx]
        dev = blk.input_layernorm.weight.device
        dt = blk.input_layernorm.weight.dtype

        # 1. in_layernorm -> (q_proj, k_proj, v_proj)
        w_qkv_max = torch.maximum(
            blk.self_attn.q_proj.weight.detach().float().abs().amax(dim=0),
            torch.maximum(
                blk.self_attn.k_proj.weight.detach().float().abs().amax(dim=0),
                blk.self_attn.v_proj.weight.detach().float().abs().amax(dim=0),
            ),
        ).cpu()
        s_in = _compute_s(act_amax["in_norm"][l_idx], w_qkv_max, alpha, 0.125, 32.0).to(dev)
        blk.input_layernorm.weight.data.copy_((blk.input_layernorm.weight.detach().float() / s_in).to(dt))
        for mod in (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj):
            mod.weight.data.copy_((mod.weight.detach().float() * s_in.unsqueeze(0)).to(mod.weight.dtype))

        # 2. v_proj -> o_proj (shared across GQA query heads mapping to same KV head)
        if fold_v_o:
            a_o = act_amax["attn_out"][l_idx].reshape(H, hd)
            w_o = blk.self_attn.o_proj.weight.detach().float().abs().amax(dim=0).cpu().reshape(H, hd)
            # Collapse across each GQA group so scaling v_proj[kv_h, d] matches all gqa heads
            a_kv = a_o.reshape(H_kv, gqa, hd).amax(dim=1)
            w_kv = w_o.reshape(H_kv, gqa, hd).amax(dim=1)
            s_kv = _compute_s(a_kv.reshape(-1), w_kv.reshape(-1), alpha, 0.25, 8.0).to(dev)
            s_o_full = s_kv.reshape(H_kv, 1, hd).expand(H_kv, gqa, hd).reshape(-1)
            blk.self_attn.v_proj.weight.data.copy_((blk.self_attn.v_proj.weight.detach().float() / s_kv.unsqueeze(1)).to(blk.self_attn.v_proj.weight.dtype))
            if blk.self_attn.v_proj.bias is not None:
                blk.self_attn.v_proj.bias.data.copy_((blk.self_attn.v_proj.bias.detach().float() / s_kv).to(blk.self_attn.v_proj.bias.dtype))
            blk.self_attn.o_proj.weight.data.copy_((blk.self_attn.o_proj.weight.detach().float() * s_o_full.unsqueeze(0)).to(blk.self_attn.o_proj.weight.dtype))

        # 3. post_attention_layernorm -> (gate_proj, up_proj)
        w_gu_max = torch.maximum(
            blk.mlp.gate_proj.weight.detach().float().abs().amax(dim=0),
            blk.mlp.up_proj.weight.detach().float().abs().amax(dim=0),
        ).cpu()
        s_post = _compute_s(act_amax["post_norm"][l_idx], w_gu_max, alpha, 0.125, 32.0).to(dev)
        blk.post_attention_layernorm.weight.data.copy_((blk.post_attention_layernorm.weight.detach().float() / s_post).to(dt))
        for mod in (blk.mlp.gate_proj, blk.mlp.up_proj):
            mod.weight.data.copy_((mod.weight.detach().float() * s_post.unsqueeze(0)).to(mod.weight.dtype))

        # 4. up_proj -> down_proj (SwiGLU = silu(gate) * up is linear in up!)
        if fold_up_down:
            w_down_max = blk.mlp.down_proj.weight.detach().float().abs().amax(dim=0).cpu()
            s_down = _compute_s(act_amax["swiglu"][l_idx], w_down_max, alpha, 0.25, 16.0).to(dev)
            blk.mlp.up_proj.weight.data.copy_((blk.mlp.up_proj.weight.detach().float() / s_down.unsqueeze(1)).to(blk.mlp.up_proj.weight.dtype))
            if blk.mlp.up_proj.bias is not None:
                blk.mlp.up_proj.bias.data.copy_((blk.mlp.up_proj.bias.detach().float() / s_down).to(blk.mlp.up_proj.bias.dtype))
            blk.mlp.down_proj.weight.data.copy_((blk.mlp.down_proj.weight.detach().float() * s_down.unsqueeze(0)).to(blk.mlp.down_proj.weight.dtype))

    # 5. final_norm -> lm_head
    if fold_lm_head and act_amax["final_norm"] is not None:
        dev = hf_model.model.norm.weight.device
        dt = hf_model.model.norm.weight.dtype
        # Handle tied embeddings cleanly: clone lm_head weight if tied to embed_tokens
        if hf_model.lm_head.weight.data_ptr() == hf_model.model.embed_tokens.weight.data_ptr():
            hf_model.lm_head.weight = torch.nn.Parameter(hf_model.lm_head.weight.detach().clone())
        w_lm_max = hf_model.lm_head.weight.detach().float().abs().amax(dim=0).cpu()
        s_lm = _compute_s(act_amax["final_norm"], w_lm_max, alpha, 0.25, 16.0).to(dev)
        hf_model.model.norm.weight.data.copy_((hf_model.model.norm.weight.detach().float() / s_lm).to(dt))
        hf_model.lm_head.weight.data.copy_((hf_model.lm_head.weight.detach().float() * s_lm.unsqueeze(0)).to(hf_model.lm_head.weight.dtype))

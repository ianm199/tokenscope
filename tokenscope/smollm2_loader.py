"""
Pure-NumPy loader for HuggingFaceTB/SmolLM2-135M-Instruct (and Llama/Qwen safetensors)
into TokenScope's Exact-INT8 CPU reference model.

Zero PyTorch or transformers dependency: parses `model.safetensors` directly (BF16/F16/F32),
quantizes per-output-channel weights into exact-INT8 + Q22 scales matching `ExactInt8QwenModel`
and `ExactInt8CpuModel` bit-for-bit, and supports loading either the full 30-layer model
or a truncated prefix (`max_layers=4`) for fast CPU/GPU proving milestones.
"""
import json
import math
import os
import struct
import numpy as np

from tokenscope.canonical_luts import Q_SCALE, build_canonical_luts_numpy, build_canonical_rope_numpy
from tokenscope.cpu_reference import SHIFT_W
from tokenscope.ts02_protocol import ExactInt8CpuModel


def load_safetensors_numpy(path: str) -> dict:
    """Read a safetensors file into {name: float32 ndarray} using pure stdlib + NumPy."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        raw = f.read()

    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(raw)[start:end]
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            u32 = u16.astype(np.uint32) << np.uint32(16)
            arr = u32.view(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
        tensors[name] = arr
    return tensors


def quantize_weight_per_channel_int8(w_f32: np.ndarray):
    """
    Exact per-output-channel symmetric INT8 quantization matching TokenScope's GPU engine:
      s_w[n] = max(|W[n, :]|) / 127.0
      w_i8[n, k] = clip(round(W[n, k] / s_w[n]), -127, 127)
      mw_q22[n] = round(s_w[n] * 2^22)
    """
    w = np.asarray(w_f32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    s_w = np.where(amax > 0.0, amax / 127.0, 1e-8)
    w_i8 = np.clip(np.rint(w / s_w[:, None]), -127, 127).astype(np.int8)
    mw = np.rint(s_w * float(1 << SHIFT_W)).astype(np.int32)
    mw = np.maximum(mw, 1)
    return w_i8, mw


def load_hf_exact_int8_cpu_model(
    model_dir: str,
    max_layers: int = None,
    max_seq_len: int = 128,
) -> ExactInt8CpuModel:
    """Load a HuggingFace Llama/Qwen safetensors directory into an ExactInt8CpuModel."""
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tensors = load_safetensors_numpy(os.path.join(model_dir, "model.safetensors"))

    n_layers_full = int(cfg["num_hidden_layers"])
    n_layers = n_layers_full if max_layers is None else min(int(max_layers), n_layers_full)
    D = int(cfg["hidden_size"])
    D_ffn = int(cfg["intermediate_size"])
    H = int(cfg["num_attention_heads"])
    H_kv = int(cfg["num_key_value_heads"])
    V = int(cfg["vocab_size"])
    rope_theta = float(cfg.get("rope_theta", 100000.0))

    m = object.__new__(ExactInt8CpuModel)
    m.model_id = f"{os.path.basename(model_dir)}-{n_layers}L"
    m.n_layers = n_layers
    m.D = D
    m.D_ffn = D_ffn
    m.H = H
    m.H_kv = H_kv
    m.hd = D // H
    m.D_kv = H_kv * m.hd
    m.gqa = H // H_kv
    m.vocab_size = V
    m.rope_theta = rope_theta
    m.inv_sqrt_hd_q14 = int(round((1.0 / math.sqrt(m.hd)) * Q_SCALE))

    m.luts = build_canonical_luts_numpy()
    m.cos_q14, m.sin_q14 = build_canonical_rope_numpy(max_seq_len, m.hd, f"{rope_theta:.1f}")

    emb_f32 = tensors["model.embed_tokens.weight"]
    m.embed_q14 = np.rint(emb_f32 * float(Q_SCALE)).astype(np.int32)

    m.layers = []
    for l in range(n_layers):
        p = f"model.layers.{l}"
        ld = {
            "in_ln_gamma": np.rint(tensors[f"{p}.input_layernorm.weight"] * float(Q_SCALE)).astype(np.int32),
            "post_ln_gamma": np.rint(tensors[f"{p}.post_attention_layernorm.weight"] * float(Q_SCALE)).astype(np.int32),
        }
        for short, hf_sub in [
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("gate_proj", "mlp.gate_proj"),
            ("up_proj", "mlp.up_proj"),
            ("down_proj", "mlp.down_proj"),
        ]:
            w_i8, mw = quantize_weight_per_channel_int8(tensors[f"{p}.{hf_sub}.weight"])
            ld[f"{short}_w"] = w_i8
            ld[f"{short}_mw"] = mw
            b_key = f"{p}.{hf_sub}.bias"
            ld[f"{short}_b"] = (
                np.rint(tensors[b_key] * float(Q_SCALE)).astype(np.int32)
                if b_key in tensors
                else None
            )
        m.layers.append(ld)

    m.final_ln_gamma = np.rint(tensors["model.norm.weight"] * float(Q_SCALE)).astype(np.int32)
    lm_w_f32 = tensors["lm_head.weight"] if "lm_head.weight" in tensors else emb_f32
    m.lm_head_w, m.lm_head_mw = quantize_weight_per_channel_int8(lm_w_f32)
    m.model_digest = m.compute_digest()
    return m


class MinimalHFTokenizer:
    """Minimal byte-level BPE decoder/encoder backed by HuggingFace `tokenizer.json`."""
    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["model"]["vocab"]
        self.id_to_tok = {int(v): k for k, v in self.vocab.items()}
        for tok in data.get("added_tokens", []):
            self.vocab[tok["content"]] = int(tok["id"])
            self.id_to_tok[int(tok["id"])] = tok["content"]
        # GPT-2 / Llama byte-to-unicode mapping
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.char_to_byte = {chr(c): b for b, c in zip(bs, cs)}
        self.byte_to_char = {b: chr(c) for b, c in zip(bs, cs)}
        merges_raw = data["model"].get("merges", [])
        self.bpe_ranks = {}
        for rank, item in enumerate(merges_raw):
            pair = tuple(item.split(" ")) if isinstance(item, str) else tuple(item)
            self.bpe_ranks[pair] = rank

    def decode(self, ids: list) -> str:
        out_bytes = bytearray()
        for tid in ids:
            tok = self.id_to_tok.get(int(tid), "")
            if tok.startswith("<|") and tok.endswith("|>"):
                out_bytes.extend(tok.encode("utf-8"))
                continue
            for ch in tok:
                if ch in self.char_to_byte:
                    out_bytes.append(self.char_to_byte[ch])
                else:
                    out_bytes.extend(ch.encode("utf-8"))
        return out_bytes.decode("utf-8", errors="replace")

    def encode_simple(self, text: str) -> list:
        """Greedy BPE encode of plain ASCII/UTF-8 text into token IDs."""
        # Split into GPT-2 style chunks (space-prefixed words)
        import re
        chunks = re.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", text)
        ids = []
        for ch in chunks:
            word = tuple(self.byte_to_char[b] for b in ch.encode("utf-8"))
            while len(word) > 1:
                pairs = [(self.bpe_ranks.get((word[i], word[i + 1]), 10**9), i) for i in range(len(word) - 1)]
                best_rank, idx = min(pairs)
                if best_rank >= 10**9:
                    break
                merged = word[idx] + word[idx + 1]
                word = word[:idx] + (merged,) + word[idx + 2 :]
            for sym in word:
                ids.append(self.vocab[sym])
        return ids

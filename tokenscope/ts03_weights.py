"""
TokenScope TS03 Offline Pre-Committed Public Weight Arena.

Packs every model-specific public parameter (embed_q14, cos_q14, sin_q14, all layer
RMSNorm gammas, exact-INT8 linear weight matrices W_i8, per-channel scales mw,
optional biases b, final_ln_gamma, lm_head_w, lm_head_mw) into one deterministic
power-of-two M61 vector committed ONCE offline via BaseFold.

The canonical 32-byte `model_weight_digest` binds BOTH the compact architecture
header and the BaseFold Merkle root:
  model_weight_digest = SHA256("TS03-WEIGHT-COMMIT:" || arch_header || weight_root)

Inference proofs (`TS03B`) carry ZERO bytes of model weights: the verifier rebuilds
the exact `WitnessArenaLayout` purely from the compact architecture header and opens
all weight/scale/bias/gamma/RoPE/embed claims against the pinned 32-byte digest.
"""
import hashlib
import struct
import numpy as np

from tokenscope.ts03_capacity import check_capacity
from tokenscope.ts02_field import P, FP2_ZERO, FP2_ONE
from tokenscope.ts02_sumcheck import WitnessArenaLayout, _next_pow2
from tokenscope.ts03_basefold import (
    BaseFoldCommitment,
    BASEFOLD_BLOWUP,
    BASEFOLD_FOLD_LOG,
)

PROJ_SPECS = (
    ("q_proj", 0),
    ("k_proj", 1),
    ("v_proj", 2),
    ("o_proj", 3),
    ("gate_proj", 4),
    ("up_proj", 5),
    ("down_proj", 6),
)


def extract_ts03_arch(model) -> dict:
    """Extract the compact architecture header (including rope_max_pos and bias_mask) from a model."""
    rope_max_pos = _next_pow2(min(1024, int(model.cos_q14.shape[0])))
    if int(model.cos_q14.shape[0]) < rope_max_pos:
        # Use largest power-of-two <= cos_q14.shape[0]
        n_pos = int(model.cos_q14.shape[0])
        rope_max_pos = 1 << (n_pos.bit_length() - 1)
    bias_mask = 0
    if model.n_layers > 0:
        ld0 = model.layers[0]
        for pname, bit in PROJ_SPECS:
            has_b = ld0[f"{pname}_b"] is not None
            for l in range(1, model.n_layers):
                assert (model.layers[l][f"{pname}_b"] is not None) == has_b, (
                    f"Inconsistent bias presence across layers for {pname}"
                )
            if has_b:
                bias_mask |= (1 << bit)
    return {
        "n_layers": int(model.n_layers),
        "D": int(model.D),
        "D_ffn": int(model.D_ffn),
        "H": int(model.H),
        "H_kv": int(model.H_kv),
        "vocab_size": int(model.vocab_size),
        "rope_max_pos": int(rope_max_pos),
        "bias_mask": int(bias_mask),
    }


def encode_ts03_arch_bytes(arch: dict) -> bytes:
    """Canonical 32-byte little-endian encoding of the TS03 architecture header."""
    return struct.pack(
        "<8I",
        int(arch["n_layers"]),
        int(arch["D"]),
        int(arch["D_ffn"]),
        int(arch["H"]),
        int(arch["H_kv"]),
        int(arch["vocab_size"]),
        int(arch["rope_max_pos"]),
        int(arch["bias_mask"]),
    )


def compute_ts03_weight_digest(arch: dict, weight_root: bytes) -> str:
    """Bind both the architecture header and the BaseFold weight Merkle root into one 32-byte hex digest."""
    assert len(weight_root) == 32
    return hashlib.sha256(
        b"TS03-WEIGHT-COMMIT:" + encode_ts03_arch_bytes(arch) + weight_root
    ).hexdigest()


def build_ts03_weight_layout(arch: dict) -> WitnessArenaLayout:
    """Deterministic public weight arena layout shared identically by offline committer, prover, and Rust/WASM verifier."""
    L = int(arch["n_layers"])
    D = int(arch["D"])
    D_ffn = int(arch["D_ffn"])
    H = int(arch["H"])
    H_kv = int(arch["H_kv"])
    V = int(arch["vocab_size"])
    rmp = int(arch["rope_max_pos"])
    bias_mask = int(arch["bias_mask"])

    assert L >= 1 and D >= 1 and D_ffn >= 1 and H >= 1 and H_kv >= 1 and V >= 1
    assert D % H == 0 and H % H_kv == 0
    assert rmp >= 2 and (rmp & (rmp - 1)) == 0
    hd = D // H
    D_kv = H_kv * hd

    D_p = _next_pow2(D)
    Dkv_p = _next_pow2(D_kv)
    Dffn_p = _next_pow2(D_ffn)
    V_p = _next_pow2(V)
    hd_p = _next_pow2(hd)

    specs = [
        ("cos_q14", rmp * hd_p),
        ("sin_q14", rmp * hd_p),
        ("embed_q14", V_p * D_p),
    ]
    proj_dims = (
        ("q_proj", D_p, D_p, 0),
        ("k_proj", Dkv_p, D_p, 1),
        ("v_proj", Dkv_p, D_p, 2),
        ("o_proj", D_p, D_p, 3),
        ("gate_proj", Dffn_p, D_p, 4),
        ("up_proj", Dffn_p, D_p, 5),
        ("down_proj", D_p, Dffn_p, 6),
    )
    for l in range(L):
        specs.append((f"L{l}:in_ln_gamma", D_p))
        specs.append((f"L{l}:post_ln_gamma", D_p))
        for pname, N_p, K_p, bit in proj_dims:
            specs.append((f"L{l}:{pname}:w", N_p * K_p))
            specs.append((f"L{l}:{pname}:mw", N_p))
            if (bias_mask >> bit) & 1:
                specs.append((f"L{l}:{pname}:b", N_p))
    specs.append(("final_ln_gamma", D_p))
    specs.append(("lm_head:w", V_p * D_p))
    specs.append(("lm_head:mw", V_p))
    return WitnessArenaLayout(specs)


def _i64_to_m61_u64(arr: np.ndarray, lo: int = -(1 << 31), hi: int = (1 << 31) - 1, name: str = "weight") -> np.ndarray:
    a = np.asarray(arr, dtype=np.int64)
    if a.size > 0:
        mn, mx = int(a.min()), int(a.max())
        if mn < lo or mx > hi:
            raise ValueError(f"{name}: value range [{mn}, {mx}] exceeds allowed [{lo}, {hi}]")
    r = np.remainder(a, P)
    return np.where(r < 0, r + P, r).astype(np.uint64)


def _pad_mat_m61(arr_2d: np.ndarray, R_p: int, C_p: int, lo: int = -(1 << 31), hi: int = (1 << 31) - 1, name: str = "mat") -> np.ndarray:
    R, C = arr_2d.shape
    out = np.zeros((R_p, C_p), dtype=np.uint64)
    out[:R, :C] = _i64_to_m61_u64(arr_2d, lo=lo, hi=hi, name=name)
    return out.reshape(-1)


def _pad_vec_m61(arr_1d: np.ndarray, L_p: int, lo: int = -(1 << 31), hi: int = (1 << 31) - 1, name: str = "vec") -> np.ndarray:
    L = int(arr_1d.shape[0])
    out = np.zeros(L_p, dtype=np.uint64)
    out[:L] = _i64_to_m61_u64(arr_1d, lo=lo, hi=hi, name=name)
    return out


class PublicWeightCommitment:
    """Offline pre-committed BaseFold weight oracle for a TokenScope Exact-INT8 model."""
    def __init__(
        self,
        model,
        blowup: int = BASEFOLD_BLOWUP,
        fold_log: int = BASEFOLD_FOLD_LOG,
        use_cuda: bool = False,
    ):
        self.arch = extract_ts03_arch(model)
        self.layout = build_ts03_weight_layout(self.arch)
        check_capacity(self.layout.total_pow2, use_cuda)

        D, D_ffn, H, H_kv, V = model.D, model.D_ffn, model.H, model.H_kv, model.vocab_size
        hd = model.hd
        D_kv = model.D_kv
        rmp = self.arch["rope_max_pos"]
        bias_mask = self.arch["bias_mask"]

        D_p, Dkv_p, Dffn_p, V_p, hd_p = (
            _next_pow2(D), _next_pow2(D_kv), _next_pow2(D_ffn), _next_pow2(V), _next_pow2(hd)
        )

        buf = np.zeros(self.layout.total_pow2, dtype=np.uint64)

        def _put(name: str, vals_u64: np.ndarray):
            info = self.layout.slices[name]
            assert vals_u64.ndim == 1 and vals_u64.shape[0] == info["raw_len"], (
                f"{name}: expected {info['raw_len']}, got {vals_u64.shape}"
            )
            off = info["offset"]
            buf[off : off + info["raw_len"]] = vals_u64

        _put("cos_q14", _pad_mat_m61(model.cos_q14[:rmp], rmp, hd_p, lo=-16384, hi=16384, name="cos_q14"))
        _put("sin_q14", _pad_mat_m61(model.sin_q14[:rmp], rmp, hd_p, lo=-16384, hi=16384, name="sin_q14"))
        _put("embed_q14", _pad_mat_m61(model.embed_q14, V_p, D_p, name="embed_q14"))

        proj_dims = (
            ("q_proj", D_p, D_p, 0),
            ("k_proj", Dkv_p, D_p, 1),
            ("v_proj", Dkv_p, D_p, 2),
            ("o_proj", D_p, D_p, 3),
            ("gate_proj", Dffn_p, D_p, 4),
            ("up_proj", Dffn_p, D_p, 5),
            ("down_proj", D_p, Dffn_p, 6),
        )
        for l in range(model.n_layers):
            ld = model.layers[l]
            _put(f"L{l}:in_ln_gamma", _pad_vec_m61(ld["in_ln_gamma"], D_p, name=f"L{l}:in_ln_gamma"))
            _put(f"L{l}:post_ln_gamma", _pad_vec_m61(ld["post_ln_gamma"], D_p, name=f"L{l}:post_ln_gamma"))
            for pname, N_p, K_p, bit in proj_dims:
                _put(f"L{l}:{pname}:w", _pad_mat_m61(ld[f"{pname}_w"], N_p, K_p, lo=-128, hi=127, name=f"L{l}:{pname}:w"))
                _put(f"L{l}:{pname}:mw", _pad_vec_m61(ld[f"{pname}_mw"], N_p, lo=0, hi=(1 << 31) - 1, name=f"L{l}:{pname}:mw"))
                if (bias_mask >> bit) & 1:
                    _put(f"L{l}:{pname}:b", _pad_vec_m61(ld[f"{pname}_b"], N_p, name=f"L{l}:{pname}:b"))

        _put("final_ln_gamma", _pad_vec_m61(model.final_ln_gamma, D_p, name="final_ln_gamma"))
        _put("lm_head:w", _pad_mat_m61(model.lm_head_w, V_p, D_p, lo=-128, hi=127, name="lm_head:w"))
        _put("lm_head:mw", _pad_vec_m61(model.lm_head_mw, V_p, lo=0, hi=(1 << 31) - 1, name="lm_head:mw"))

        if use_cuda:
            from tokenscope.ts03_cuda_pcs import CudaBaseFoldCommitment
            self.comm = CudaBaseFoldCommitment(buf, blowup=blowup, fold_log=fold_log)
        else:
            self.comm = BaseFoldCommitment(buf, blowup=blowup, fold_log=fold_log)
        self.use_cuda = use_cuda
        self.weight_root = self.comm.root
        self.model_weight_digest = compute_ts03_weight_digest(self.arch, self.weight_root)

    def eval_slice(self, name: str, r_local: list):
        pt, _ = self.layout.to_global_claim(name, r_local, FP2_ZERO)
        return self.comm.eval_mle(pt)

    def to_global_claim(self, name: str, r_local: list, val):
        return self.layout.to_global_claim(name, r_local, val)

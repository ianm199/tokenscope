"""Serialize the pinned TS03 tensors for the optional browser replay worker."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tokenscope.ts03_model import check_files, load_reference


def pack(model):
    # Layout matches the Model and Layer structs in replay.c, with row scales after each matrix.
    if not np.array_equal(model.embed_q14, model.embed_q14.astype("<i2")):
        raise ValueError("embedding needs more than 16 bits")
    yield model.embed_q14.astype("<i2")
    for name in ["inv_rms_q14", "exp_q14", "silu_q9"]:
        yield model.luts[name]
    yield model.cos_q14
    yield model.sin_q14
    for layer in model.layers:
        yield layer["in_ln_gamma"]
        yield layer["post_ln_gamma"]
        for key in ["q", "k", "v", "o", "gate", "up", "down"]:
            yield layer[key + "_proj_w"]
            yield layer[key + "_proj_mw"]
    yield model.final_ln_gamma
    yield model.lm_head_w
    yield model.lm_head_mw


def export(directory, dest):
    model = load_reference(directory)
    dest.mkdir(exist_ok=True, parents=True)
    parts = []
    data = b"".join(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes() for a in pack(model))
    chunk = 32 * 1024 * 1024
    for offset in range(0, len(data), chunk):
        block = data[offset : offset + chunk]
        digest = hashlib.sha256(block).hexdigest()
        (dest / f"{digest}.bin").write_bytes(block)
        parts.append(digest)
    tokenizer = (directory / "tokenizer.json").read_bytes()
    (dest / "tokenizer.json").write_bytes(tokenizer)
    manifest = {
        "parts": parts,
        "size": len(data),
        "tokenizer": hashlib.sha256(tokenizer).hexdigest(),
        "partSize": chunk,
        "tokenizerSize": len(tokenizer),
    }
    pin = Path("webgpu/replay-manifest.json")
    if pin.exists() and json.loads(pin.read_text()) != manifest:
        raise ValueError("unexpected browser model digest")
    pin.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Packed", len(data), "bytes in", len(parts), "parts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        check_files(args.directory, download=True)
    export(args.directory, Path("webgpu/replay-model"))

"""Pinned integer model shared by the TS03 prover and receipt service."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

MANIFEST = json.loads((Path(__file__).parent / "data/smollm2_ts03.json").read_text())
WEIGHT_DIGEST = MANIFEST["model_weight_digest"]
POSITIONS = MANIFEST["max_positions"]
VOCAB_SIZE = MANIFEST["vocab_size"]


def check_files(directory, *, download=False):
    directory = Path(directory)
    for name, expected in MANIFEST["files"].items():
        path = directory / name
        candidate = path
        if download and not path.exists():
            directory.mkdir(exist_ok=True, parents=True)
            url = f"https://huggingface.co/{MANIFEST['model']}/resolve/{MANIFEST['revision']}/{name}"
            candidate = path.with_suffix(path.suffix + ".part")
            urlretrieve(url, candidate)
        digest = hashlib.sha256()
        with candidate.open("rb") as src:
            for block in iter(lambda: src.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected checkpoint file {name}")
        if candidate != path:
            candidate.replace(path)


def load_reference(directory):
    from tokenscope.smollm2_loader import load_hf_exact_int8_cpu_model

    check_files(directory)
    model = load_hf_exact_int8_cpu_model(directory, max_seq_len=POSITIONS)
    if model.vocab_size != VOCAB_SIZE or model.model_digest != MANIFEST["tensor_digest"]:
        raise ValueError("TS03 integer tensors do not match the pinned model")
    model.model_id = MANIFEST["model"]
    return model

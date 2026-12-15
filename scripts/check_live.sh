#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${TS_MODEL_DIR:-"$HOME/.cache/tokenscope-audit/12fd25f7"}
out=${1:-build/live}
mkdir -p "$out"
scratch=$(mktemp -d)
key=$(python3 - "$scratch/key" <<'PY'
from pathlib import Path
import sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PrivateFormat,PublicFormat,NoEncryption
k=Ed25519PrivateKey.generate()
Path(sys.argv[1]).write_bytes(k.private_bytes(Encoding.Raw,PrivateFormat.Raw,NoEncryption()))
print(k.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex())
PY
)
python3 -m tokenscope.server --ts03-dir "$dir" --device cpu --port 0 --signing-key "$scratch/key" > "$scratch/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; unlink "$scratch/key"; unlink "$scratch/server.log"; rmdir "$scratch"' EXIT
for _ in $(seq 1 60); do
  if grep -q 'listening on' "$scratch/server.log"; then break; fi
  if ! kill -0 "$pid"; then cat "$scratch/server.log"; exit 1; fi
  sleep 1
done
url=$(awk '/listening on/ {print $4}' "$scratch/server.log")
test -n "$url"
python3 -m tokenscope.ts03_client --url "$url" --key "$key" --prompt 504,3575,282,4649,314 --count 12 --proof vectors/honest_smollm2_30l.ts03b > "$out/client.json"
python3 -m tokenscope.ts03_challenge "$out/client.json" --directory "$dir" --key "$key" > "$out/challenger.json"

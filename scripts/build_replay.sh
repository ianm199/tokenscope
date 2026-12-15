#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
obj=$(mktemp)
trap 'rm -f "$obj"' EXIT
"${CC:-clang}" --target=wasm32 -O3 -msimd128 -ffreestanding -fwrapv -Wall -Werror -c webgpu/replay.c -o "$obj"
"${WASM_LD:-wasm-ld}" --no-entry --strip-all --export=weights --export=weight_size \
   --export=hidden --export=scores --export=forward "$obj" -o webgpu/wasm/replay.wasm

#!/bin/bash
# arm-clang.sh: the ARMv8.0 kernels and engine as clang and lld build them
set -eu
cd "$(dirname "$0")/../../.."
flags=(--target=aarch64-linux-gnu -march=armv8-a -nostdlib -static -fuse-ld=lld -Wl,-z,noexecstack -x assembler)
out=shared/arm64/build
clang "${flags[@]}" shared/arm64/{test_math,math,matmul}.S -o "$out/test_math_clang"
python3 scripts/test_math.py qemu-aarch64 -cpu cortex-a72 "$out/test_math_clang"
python3 shared/arm64/test_edges.py qemu-aarch64 -cpu cortex-a72 "$out/test_math_clang"
phase1=01-qwen3-inference/arm64
clang "${flags[@]}" -I"$phase1" "$phase1"/{main,transformer,attention,syscalls}.S \
  shared/arm64/{math,matmul}.S -o "$out/asm-llm-clang"
python3 "$phase1/test_parity.py" --smoke qemu-aarch64 -cpu cortex-a72 "$out/asm-llm-clang"

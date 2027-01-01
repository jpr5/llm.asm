#!/bin/bash
# arm-inference.sh: the ARMv8.0 engine's tokens against the x86-64 engine's (Cortex-A72, QEMU)
set -eu
cd "$(dirname "$0")/../../.."
make inference
python3 scripts/test_export.py --work build/export-test --engine build/asm-llm
phase=01-qwen3-inference/arm64
make -C "$phase" TEXT=1 all build/text/test_logits
python3 "$phase/test_text.py" qemu-aarch64 -cpu cortex-a72 "$phase/build/text/asm-llm"
make -C 01-qwen3-inference/arm64 Q4=1 test-q4
make -C 01-qwen3-inference/arm64 Q4=1 DOTPROD=1 test-q4
make -C 01-qwen3-inference/arm64 test
phase=01-qwen3-inference/arm64
make -C "$phase" PREFILL=1 test
python3 "$phase/test_prefill.py" qemu-aarch64 -cpu cortex-a72 "$phase/build" "$phase/build/prefill"
make -C shared/arm64 DOTPROD=1 test
make -C 01-qwen3-inference/arm64 DOTPROD=1 test
aarch64-linux-gnu-objdump -d 01-qwen3-inference/arm64/build/dotprod/asm-llm | grep -w sdot
make -C 01-qwen3-inference/arm64 THREADS=1 test-threads

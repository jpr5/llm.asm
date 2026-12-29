#!/bin/sh
# test_ink_server.sh -- Inkling 2 on the GPU container's engine, without a GPU: tie-gpu
# of the nvidia-linux family linked against the tracing NVRM as on an A10G starts with a
# small file, and the ids of its prompts are the CPU engine's (gpu/vfio/front_test.py);
# then the real model's shape starts and records in both modes, and is refused without
# TIE_FAST=t or TIE_EXACT=t (tests/exact/gpu/test_gemma_shapes.py). x86-64 Linux; needs
# nasm, GNU ld, make, go, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=$top/build/gpu/ink
mkdir -p "$out"
make -s build/asm-llm build/asm-llm-qwen35 build/server/server
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu86 build/tie-gpu86
python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only synth-ink-g3.gguf > /dev/null
rc=0
TIE_FAST=t python3 gpu/vfio/front_test.py --server build/server/server --cpu build/asm-llm --cpu35 build/asm-llm-qwen35 \
	--front build/gpu/vfio/nvidia-linux/front --gpu build/tie-gpu86 "$out/synth-ink-g3.gguf" || rc=1
# (the same program: several requests at a time, no launch started twice: test_slots_again.sh)
python3 aarch64/tests/gen_gguf.py --out "$out" > /dev/null
QUIET=1 python3 scripts/gpu/test_slots_again.py build/tie-gpu86 "$out/synth-g4-turns.gguf" || rc=1
sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
python3 tests/exact/gpu/test_gemma_shapes.py --models inkling || rc=1
exit $rc

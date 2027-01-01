#!/bin/sh
# test_mamba_server.sh -- Nemotron 3, 3.5 and Granite 4.0-H on the GPU container's
# engine, without a GPU: tie-gpu of the nvidia-linux family linked against the
# tracing NVRM as on an A10G starts with each of five small files, and the ids of
# its prompts and of the no-OS image's chat are the CPU engine's
# (gpu/vfio/front_test.py). Then which of them the engine starts with without a
# switch, as on an A10G and as on an L4 (test_mamba_gate.py). x86-64 Linux; needs
# nasm, GNU ld, make, go, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=$top/build/gpu/mamba
mkdir -p "$out"
make -s build/asm-llm build/asm-llm-qwen35 build/server/server
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu86 build/tie-gpu86
rc=0
for m in synth-nm-g4 synth-nl-g4 synth-nl-g5 synth-gh-g4 synth-gh-g6; do
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only $m.gguf > /dev/null
	(cd "$out" && TIE_FAST=t python3 "$top/gpu/vfio/front_test.py" --server "$top/build/server/server" --cpu "$top/build/asm-llm" \
		--cpu35 "$top/build/asm-llm-qwen35" --front "$top/build/gpu/vfio/nvidia-linux/front" --gpu "$top/build/tie-gpu86" $m.gguf) || rc=1
done
python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only synth-nm-v8.gguf > /dev/null
sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_SMS=58 sh scripts/gpu/trace/link.sh ops "$out/tieops-58"
python3 scripts/gpu/test_mamba_gate.py "$out" build/tie-gpu86 "$out/tieops-58" || rc=1
exit $rc

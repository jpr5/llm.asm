#!/bin/sh
# test_choice.sh -- a schema (response_format), logprobs and logit_bias on the GPU container's engine against the CPU
# engine, without a GPU: gpu/vfio/choice_test.py, on small models with random weights.  Both engines are a test's builds:
# the CPU engine writes the logits that it chooses from into a file, and the null family (scripts/gpu/null_linux.sh)
# hands them to the GPU engine, in the place of a GPU's own.  Neither root nor a hugepage.
# CHOICE_MODELS="phi3-g4 ...": these of tests/exact/gpu/gen_fam_gguf.py's files only.
# Needs what bm.sh needs, go, and python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
make -s build/server/server tie
make -s BUILD=build/choice AFLAGS="-f elf64 -DFAST_Q8=1 -DAVX1=0 -DAVX_VNNI=0 -Ishared/ -DPICK_TEE" \
	Q35_AFLAGS="-f elf64 -DFAST_Q8=1 -DQWEN35=1 -Ishared/ -DPICK_TEE" build/choice/asm-llm build/choice/asm-llm-qwen35
# (null_model.inc: its GPU chooses a token by itself, too.  One that always said 0 would have its logits looked at, engine.asm choose)
OPS_TEST=-DNULL_MODEL BM_FAMFLAGS="-DNULL_LOGITS -DNULL_SMS=80" sh scripts/gpu/null_linux.sh
cp build/gpu/vfio/null-linux/tie-gpu build/choice/tie-gpu
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux	# (nothing of the test left in the objects)
python3 gpu/vfio/embed_width_test.py build/choice/tie-gpu --copied	# (and the numbers of an embedding model)
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
set --
for f in ${CHOICE_MODELS:-phi3-g4 gr-tools ll-tools q35-g4 gptoss q3-tools q35-tools mu-g16 gm-g16 gm-tools nl-tools}; do
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-$f.gguf
	set -- "$@" "$m/synth-$f.gguf"
done
if [ -z "${CHOICE_MODELS:-}" ]; then	# Qwen4, with its second file
	mkdir "$m/lib"; python3 tests/exact/models_test.py --lib-dir "$m/lib" --save "$m" --only qwen4-ud > /dev/null
	set -- "$@" "$m/qwen4-ud.gguf"
fi
# (Muse Glimmer's prompt with tools is longer than 2,048 tokens there)
python3 gpu/vfio/choice_test.py --ctx 4096 --server build/server/server --cpu build/choice/asm-llm --cpu35 build/choice/asm-llm-qwen35 --gpu build/choice/tie-gpu "$@"

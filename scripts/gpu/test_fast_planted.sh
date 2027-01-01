#!/bin/sh
# test_fast_planted.sh -- wrong kernels that test_fast_dense.sh has to find, planted into the engines that it built: a constant that is 7%
# off, activations with one bit less, codes of an embedding that are one too high, the last row but one in the last one's place.
# First the right ones, by the same calls.  After test_fast_dense.sh llama mistral (make test-gpu-fast-planted); x86-64 Linux, no GPU.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
f=$top/build/gpu/fdense plant=$top/tests/exact/gpu/plant.py rc=0
gpu=$f/tieops-trace cpu=$top/build/asm-llm
judge() { # MODEL GPU-ENGINE CPU-ENGINE: 0 if it's right
	case $1 in
	*g4) set -- "$@" --mean 1.25 $(cat "$f/many") ;;
	*) set -- "$@" "$f/ids3+1" "$f/ids40" ;;
	esac
	m=$1 g=$2 c=$3; shift 3
	python3 "$top/tests/exact/gpu/fast_prompts.py" "$g" "$c" "$f/$m.gguf" --kl 1e-3 --at-once "${JOBS:-4}" "$@" > "$f/planted.log" 2>&1
}
for m in synth-ll-g4 synth-ll-g4u; do
	judge $m "$gpu" "$cpu" || { cat "$f/planted.log"; echo "test_fast_planted: $m is red with nothing planted"; exit 1; }
done
# what | model | gpu: kernel OLD NEW, several with a comma between; cpu: object, the constant's name, NEW
while IFS='|' read -r what m kind plants; do
	cp "$gpu" "$f/planted-gpu"; cp "$cpu" "$f/planted-cpu"
	IFS=,
	for p in $plants; do
		unset IFS
		# shellcheck disable=SC2086
		set -- $p
		if [ "$kind" = gpu ]; then
			python3 "$plant" kernel "$f/planted-gpu" "$f/planted-new" "$@" && mv "$f/planted-new" "$f/planted-gpu"
		else
			python3 "$plant" constant "$f/planted-cpu" "$f/planted-new" "$top/build/$1" "$2" "$3" && mv "$f/planted-new" "$f/planted-cpu"
		fi
	done
	unset IFS
	if judge "$m" "$f/planted-gpu" "$f/planted-cpu"; then
		echo "FAIL $kind, $what: not found"; tail -3 "$f/planted.log"; rc=1
	elif grep -q '^fast_prompts: .* FAILED' "$f/planted.log"; then
		echo "ok   $kind, $what: found, $(grep -c '^FAIL' "$f/planted.log") lines.  $(grep '^FAIL.*geometric' "$f/planted.log" | cut -d: -f2- | head -1)"
	else
		echo "FAIL $kind, $what: the test itself broke"; tail -5 "$f/planted.log"; rc=1
	fi
done <<'E'
a prompt's activations 7% too coarse|synth-ll-g4|gpu|k_quant_q8_batch 127 118,k_rmsnorm_quant_q8_batch 127 118
a prompt's activations with one bit less|synth-ll-g4|gpu|k_quant_q8_batch 127 63 0x3c010204 0x3c820821,k_rmsnorm_quant_q8_batch 127 63 0x3c010204 0x3c820821,k_kq4_glu_128 127 63 0x3c010204 0x3c820821
a written token's activations 7% too coarse|synth-ll-g4|gpu|k_rmsnorm_q8_1 127 118
a written token's activations with one bit less|synth-ll-g4|gpu|k_rmsnorm_q8_1 127 63 0x3c010204 0x3c820821
an embedding's codes one too high|synth-ll-g4u|gpu|k_embed_batch_q4_k 0x4b400000 0x4b400001
the last row but one for the last|synth-ll-g4u|gpu|k_copy_last_x 0xffffffff 0xfffffffe
a prompt's activations 7% too coarse|synth-ll-g4|cpu|matmul.o q4kf_f127 118
the other matrices' activations 7% too coarse|synth-ll-g4|cpu|matmul.o q8_f127 118
E
rm -f "$f/planted-gpu" "$f/planted-cpu" "$f/planted-new"
[ $rc = 0 ] && echo "test_fast_planted: ok"
exit $rc

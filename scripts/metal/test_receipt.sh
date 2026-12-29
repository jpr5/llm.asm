#!/bin/sh
# test_receipt.sh cpu|mac|back DIR [null] -- replay receipts (docs/RECEIPTS.md) of the
# Apple GPU's engine against the CPU engine's. The two run on different systems, so
# each writes down what it answers, and the other compares and replays that:
#   cpu    on Linux: small models with random weights into DIR, the CPU engine's
#          answers to gpu/vfio/receipt_test.py's requests into DIR/cpu
#   mac    on a Mac, with that DIR: the PROMPT frames (gpu/metal/tests/frames_test.py),
#          files made to break the engine (hostile_test.py);
#          the same receipts byte for byte, replays, refusals; its own answers into DIR/mac
#   back   on Linux again, with that DIR: the Mac's receipts replayed on the CPU engine
# null: tie-metal without a GPU (scripts/metal/build.sh null), for Macs whose GPU can't
# run the kernels. Its tokens mean nothing, so the fingerprint of the output is left out,
# and there is nothing to take back. MODELS: some of synth-qwen3 synth-q35-g4
# synth-q35moe-g4 synth-qwen4 (with its second file) synth-gptoss, all without it.
# Linux needs make, Go, binutils, python3 with numpy; the Mac Go, Xcode's
# tools and python3, and without null its Metal toolchain and nasm.
set -eu
cd "$(dirname "$0")/../.."
usage() { echo "usage: test_receipt.sh cpu|mac|back DIR [null]" >&2; exit 2; }
[ $# -ge 2 ] || usage
what=$1 dir=$2 null=${3:-}
case $null in '' | null) ;; *) usage ;; esac
py=${PYTHON:-python3}
models=${MODELS:-synth-qwen3 synth-q35-g4 synth-q35moe-g4 synth-qwen4 synth-gptoss}
# receipts MODEL... with the options before --: each model with its own context
receipts() {
	rc=0
	for m in $models; do
		ctx=2048; [ "$m" != synth-qwen3 ] || ctx=8192           # (a prompt in two PROMPT frames)
		"$py" gpu/vfio/receipt_test.py --server build/server/server --tie build/tie "$@" --ctx $ctx "$dir/$m.gguf" || rc=1
	done
	return $rc
}
cpu_engine() {
	case $(uname -m) in
	aarch64 | arm64) make -s build/a64/dual/asm-llm build/server/server build/tie; set -- --cpu build/a64/dual/asm-llm ;;
	*) make -s build/asm-llm build/asm-llm-qwen35 build/server/server build/tie; set -- --cpu build/asm-llm --cpu35 build/asm-llm-qwen35 ;;
	esac
	cpu=$*
}
case $what in
cpu)
	# shellcheck disable=SC2086
	"$py" gpu/metal/tests/gen_models.py "$dir" $models
	cpu_engine
	# shellcheck disable=SC2086
	receipts $cpu --record "$dir/cpu" ;;
mac)
	make -s build/server/server build/tie
	rc=0
	sh scripts/metal/build.sh null
	"$py" gpu/metal/tests/frames_test.py --metal build/metal/null/tie-metal "$dir/synth-qwen3.gguf" --mutate 2000 || rc=1
	"$py" gpu/metal/tests/hostile_test.py --metal build/metal/null/tie-metal "$dir/synth-qwen3.gguf" || rc=1
	if [ -n "$null" ]; then
		receipts --gpu build/metal/null/tie-metal --recorded "$dir/cpu" || rc=1
	else
		sh scripts/metal/build.sh
		"$py" gpu/metal/tests/frames_test.py --metal build/metal/tie-metal "$dir/synth-qwen3.gguf" || rc=1
		receipts --gpu build/metal/tie-metal --recorded "$dir/cpu" --same || rc=1
		receipts --gpu build/metal/tie-metal --record "$dir/mac" || rc=1
	fi
	exit $rc ;;
back)
	cpu_engine
	# shellcheck disable=SC2086
	receipts $cpu --recorded "$dir/mac" --same ;;
*) usage ;;
esac

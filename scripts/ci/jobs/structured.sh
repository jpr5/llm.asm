#!/bin/bash
# structured.sh SIZE: answers with a schema.  The grammar code against its model, the worker's grammar block and the server on
# generated models (with 0.6b), then documents through the server on Qwen3: every answer parses and fits its schema, at 1 and
# 4 threads alike, and is the recorded one (tests/structured/SIZE.txt), so x86-64 and ARM64 give the same bytes
set -eu
cd "$(dirname "$0")/../../.."
SIZE=$1 MODEL=models/qwen3-$1-q8_0.asmbin
cat scripts/ci_fetch_model.sh scripts/export_weights.py scripts/merge_safetensors.py scripts/imatrix/*.npz > /dev/null      # (smoke.sh)
make && make build/server/server
if [ "$SIZE" = 0.6b ]; then
	case $(uname -m) in x86_64) make test-jgram-x86 ;; *) make test-jgram-a64 ;; esac
	make synth-models
	python3 aarch64/tests/worker_test.py --bin build/asm-llm --models build/synth --group grammar
	(cd server && ASMLLM_ENGINE=$PWD/../build/asm-llm ASMLLM_MODEL=$PWD/../build/synth/synth-s1-v2.asmbin python3 ../scripts/ci/skips.py go test -count=1 -run 'Structured|ResponseFormat|EncodeGrammar' .)
fi
[ -f "$MODEL" ] || scripts/ci_fetch_model.sh "$SIZE" q8_0
mkdir -p build/structured
make test-structured REAL_MODEL="$MODEL" STRUCTURED_OUT="build/structured/$SIZE.txt"
diff "tests/structured/$SIZE.txt" "build/structured/$SIZE.txt" && echo "Qwen3-$SIZE: the recorded answers"

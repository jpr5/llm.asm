#!/bin/bash
# mac.sh: the ARMv8.0 port on an Apple computer against the recorded x86-64 results
set -eu
cd "$(dirname "$0")/../../.."
T=$(mktemp -d); trap 'rm -rf "${T:?}"' EXIT
test "$(uname -m)" = arm64
python3 -m venv "$T/arm64"
source "$T/arm64/bin/activate"
python3 -m pip install numpy
phase=01-qwen3-inference/arm64
make -C "$phase" -f Makefile.macos THREADS=1 all build/macos/threads/test_logits
python3 "$phase/test_threads.py" "$phase/build/macos/threads/asm-llm"
make -C "$phase" -f Makefile.macos smoke build/macos/test_logits
make -C "$phase" -f Makefile.macos DOTPROD=1 smoke build/macos/dotprod/test_logits
make -C "$phase" -f Makefile.macos TEXT=1 all build/macos/text/test_logits
python3 "$phase/test_text.py" "$phase/build/macos/text/asm-llm"
otool -L "$phase/build/macos/asm-llm"
for dp in 0 1; do
  out=build/macos
  if [ "$dp" = 1 ]; then out=$out/dotprod; fi
  make -C "$phase" -f Makefile.macos DOTPROD=$dp Q4=1
  python3 "$phase/test_q4.py" --smoke "$phase/$out/q4/asm-llm"
  make -C "$phase" -f Makefile.macos DOTPROD=$dp PREFILL=1 all "$out/prefill/test_logits"
  python3 "$phase/test_prefill.py" "$phase/$out" "$phase/$out/prefill"
done
bash scripts/test_buildusb.sh

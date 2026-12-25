#!/bin/sh
# test_gb20x_cc.sh -- the no-OS Blackwell driver on a card in confidential mode, without a card
# (docs/GPU-CC.md, "Without NVIDIA's driver"; being built): as test_gb20x.sh, but the simulated
# card wants the session first, takes only sealed messages, and gives and takes its memory only
# through its firmware. A Go program has the card's keys (server/internal/gpucc/image_test.go).
set -eu
cd "$(dirname "$0")/../.."
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
rc=0
(cd server && go test -count=1 -tags ccimage -timeout 30m -v -run '^TestImage$' ./internal/gpucc) || rc=$?
rm -rf build/gpu/bm/nvidia-gb20x	# a test's image: not one for a card
exit $rc

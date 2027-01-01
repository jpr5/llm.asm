#!/bin/sh
# test_gb20x_cc.sh -- the no-OS Blackwell driver on a card in confidential mode, without a card
# (docs/GPU-CC.md, "Without NVIDIA's driver"; being built): as test_gb20x.sh, but the simulated
# card wants the session first, takes only sealed messages, and gives and takes its memory only
# through its firmware. A Go program has the card's keys and reads the page tables (server/internal/gpucc/image_test.go).
# GB20X_CC_PART=evidence: only the evidence, which takes longest; =rest: everything else.
# The model engine loads a model and answers a request, but no launch computes anything: that needs a card.
set -eu
cd "$(dirname "$0")/../.."
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
[ -f build/gguf/synth-q35-g4.gguf ] || python3 tests/exact/gpu/gen_fam_gguf.py --out build/gguf --only synth-q35-g4.gguf > /dev/null
rc=0
: "${TIE_CC_IMAGE:=}"
case ${GB20X_CC_PART:=all} in all | evidence | rest) ;; *) echo "test_gb20x_cc.sh: GB20X_CC_PART=$GB20X_CC_PART?" >&2; exit 2 ;; esac
export NOOS_HTTPS=${NOOS_HTTPS:-1}	# as image.sh makes them. NOOS_HTTPS=0 tests the image without HTTPS
for release in ${GB20X_CC:-595 610}; do	# NVIDIA's firmware releases that the image is built for
	export GB20X_CC=$release
	echo "test_gb20x_cc.sh: $release"
	[ $GB20X_CC_PART = evidence ] || (cd server && go test -count=1 -tags ccimage -timeout 45m -v -run '^TestImage$' ./internal/gpucc) || rc=$?
	# and its evidence, with a TPM of the reference's under QEMU (needs OpenSSL's headers)
	[ $GB20X_CC_PART = rest ] || (cd server && CGO_ENABLED=1 go test -count=1 -tags 'ccimage tpmsim' -timeout 45m -v -run '^TestGPUCCImage$' ./internal/attest/verify) || rc=$?
	# tie start google --gpu, tie verify and tie stop to their end with it
	[ "$NOOS_HTTPS$TIE_CC_IMAGE" != 1 ] || [ $GB20X_CC_PART = evidence ] || (cd server && TIE_GPUCC_START=1 CGO_ENABLED=1 go test -count=1 -tags tpmsim -timeout 60m -v -run '^TestStartGPUCCImage$' ./cmd/tie) || rc=$?
	export TIE_CC_IMAGE=start	# what is spoiled once in one release's
done
rm -rf build/gpu/bm/nvidia-gb20x build/gpu/bm/nvidia-gb20x-https	# a test's image: not one for a card
exit $rc

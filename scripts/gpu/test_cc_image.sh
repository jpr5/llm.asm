#!/bin/sh
# test_cc_image.sh ENGINE MODEL [CASE..] -- two images as cc-image.sh makes them,
# one with a self-test and MODEL in it and one plain, with keys made for the
# test (for AWS a third, with a changed model), then test_cc_image.py on them (make test-gpu-cc-image).
# CLOUD=aws: the image for AWS (make test-gpu-aws-image).
# CC_PYTHON: a Python with python3-virt-firmware (/usr/bin/python3).
set -eu
[ $# -ge 2 ] || { echo "usage: test_cc_image.sh ENGINE MODEL [CASE..]" >&2; exit 2; }
cd "$(dirname "$0")/../.."
engine=$1 model=$2; shift 2
: "${CLOUD:=gcp}"
base=build/gpu/cc-image
[ "$CLOUD" != aws ] || base=build/gpu/aws-image
out=$base-test plain=$base-plain
export CC_PYTHON="${CC_PYTHON:-/usr/bin/python3}"
export CLOUD KEYS=$out/keys ENGINE="$engine"
[ -f "$KEYS/db.key" ] || OUT=$out sh scripts/gpu/cc-image.sh keys
OUT=$out MODEL="$model" GPU=none SELFTEST=1 sh scripts/gpu/cc-image.sh build sign pack
OUT=$plain MODEL= sh scripts/gpu/cc-image.sh build sign pack
# the stand-in for NitroTPM, and the verifier on what the image serves
[ "$CLOUD" != aws ] || (cd server && CGO_ENABLED=0 go test -c -o "../$out/nitro.test" ./internal/attest/verify)
if [ "$CLOUD" = aws ]; then	# a third one, signed with the same keys, with one bit of the model changed
	mkdir -p "$base-changed"
	python3 -c 'import sys; b = bytearray(open(sys.argv[1], "rb").read()); b[-1000] ^= 1; open(sys.argv[2], "wb").write(b)' "$model" "$base-changed/model.${model##*.}"
	OUT=$base-changed MODEL="$base-changed/model.${model##*.}" GPU=none SELFTEST=1 sh scripts/gpu/cc-image.sh build sign pack
	export CHANGED="$base-changed"
fi
"$CC_PYTHON" scripts/gpu/test_cc_image.py "$out" "$plain" "$@"

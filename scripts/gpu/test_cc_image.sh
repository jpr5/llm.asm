#!/bin/sh
# test_cc_image.sh ENGINE MODEL [CASE..] -- two images as cc-image.sh makes them,
# one with a self-test and MODEL in it and one plain, with keys made for the
# test, then test_cc_image.py on both (make test-gpu-cc-image).
# CC_PYTHON: a Python with python3-virt-firmware (/usr/bin/python3).
set -eu
[ $# -ge 2 ] || { echo "usage: test_cc_image.sh ENGINE MODEL [CASE..]" >&2; exit 2; }
cd "$(dirname "$0")/../.."
engine=$1 model=$2; shift 2
out=build/gpu/cc-image-test plain=build/gpu/cc-image-plain
export KEYS=$out/keys ENGINE="$engine"
[ -f "$KEYS/db.key" ] || OUT=$out sh scripts/gpu/cc-image.sh keys
OUT=$out MODEL="$model" GPU=none SELFTEST=1 SERVER_ENV=TIE_EXACT=1 sh scripts/gpu/cc-image.sh build sign pack
OUT=$plain MODEL= sh scripts/gpu/cc-image.sh build sign pack
"${CC_PYTHON:-/usr/bin/python3}" scripts/gpu/test_cc_image.py "$out" "$plain" "$@"

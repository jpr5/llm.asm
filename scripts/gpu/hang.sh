#!/bin/sh
# hang.sh: the no-OS GPU image without a GPU, whose 100th kernel never ends (make test-baremetal-wd-gpu).
set -eu
cd "$(dirname "$0")/../.."
BM_FAMFLAGS=-DNULL_HANG_AT=100 exec sh scripts/gpu/bm.sh null

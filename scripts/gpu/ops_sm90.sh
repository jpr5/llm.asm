#!/bin/sh
# ops_sm90.sh -- the op runtime for Hopper (H100, H200): build/gpu/ops_sm90/tieops, a static Linux program on NVIDIA's
# driver, and tops.blob, which the container's engine carries. Blackwell's build (ops_sm120.sh) with Hopper's instruction
# forms, driver classes and launch descriptor: docs/GPU-OPS.md, "The SM90 build (Hopper)". No card has run it.
SM120_ISA=sm90 exec sh "$(dirname "$0")/ops_sm120.sh" "$@"

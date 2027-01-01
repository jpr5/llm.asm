#!/bin/sh
# cc.sh -- the server's engine for a Blackwell in confidential mode
# (docs/GPU-CC.md): build/gpu/cc/tie-gpu-cc, one static program: the Go program
# that owns the card (server/cmd/tie-gpu-cc) with TIE's GPU engine in it
# (vfio.sh nvidia-cc). Needs what vfio.sh needs, and Go.
# HOPPER=1: the same for an H100, for a test: Hopper's kernels, classes and
# launch page (build tag hopper). It refuses a Blackwell, and is in no release.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/cc
sh "$top/scripts/gpu/vfio.sh" nvidia-cc
tags=ccengine
[ "${HOPPER:-0}" = 0 ] || { tags=ccengine,hopper; sh "$top/scripts/gpu/cc_page.sh"; }
mkdir -p "$out"
in=$top/server/cmd/tie-gpu-cc/tie-gpu
trap 'rm -f "$in"' EXIT
cp "$top/build/gpu/vfio/nvidia-cc/tie-gpu" "$in"
(cd "$top/server" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -tags "$tags" -trimpath -buildvcs=false -ldflags "-s -w -buildid=" \
	-o "$out/tie-gpu-cc" ./cmd/tie-gpu-cc)
echo "cc: $out/tie-gpu-cc ($(wc -c < "$out/tie-gpu-cc" | tr -d ' ') bytes)"

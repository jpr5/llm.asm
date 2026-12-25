#!/bin/sh
# known-holes.sh [DIR] -- does our Go code reach a hole that is published, in Go itself or in a module?
# DIR: a checkout (default: this one).  govulncheck (Go's own) asks Go's database about DIR's code, for the
# version of Go that DIR's images and programs are built with.  Exit status 3 and the list when it finds one: then
# move `go` in server/go.mod and GO_IMAGE in the Dockerfile to the release that has the fix, or move the module.
# .github/workflows/holes.yml runs it for every change, and each night for main and for the newest release: a hole
# gets known without a change of ours.
set -eu
VERSION=v1.11.0
dir=$(cd "${1:-$(dirname "$0")/../..}" && pwd)
go=$(sed -n 's/^go //p' "$dir/server/go.mod")
# (up to v0.8.6 the Dockerfile had ARG GO_VERSION=)
image=$(sed -n -e 's/^ARG GO_IMAGE=golang:\([0-9.]*\)-.*/\1/p' -e 's/^ARG GO_VERSION=\([0-9.]*\).*/\1/p' "$dir/Dockerfile")
[ -n "$go" ] && [ "$go" = "$image" ] || {
	echo "known-holes: server/go.mod says Go '$go', and the Dockerfile builds with '$image'" >&2; exit 1; }
bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT
GOFLAGS= GOTOOLCHAIN=auto GOPROXY=https://proxy.golang.org GOSUMDB=sum.golang.org CGO_ENABLED=0 GOBIN="$bin" \
	go install "golang.org/x/vuln/cmd/govulncheck@$VERSION"
cd "$dir/server"
# with the very version, not a newer one that happens to be here: that one's fixes aren't in our images
export GOTOOLCHAIN="go$go"
echo "known-holes: $(go version), $dir"
rc=0
"$bin/govulncheck" ./... || rc=$?
"$bin/govulncheck" -tags attest . || rc=$?
exit $rc

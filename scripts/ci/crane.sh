#!/bin/sh
# crane.sh -- install crane on a hosted runner: into ~/.crane, which goes on the PATH of
# the job's later steps ($GITHUB_PATH).
#
# The jobs that push and sign use it, so it is one version, compiled here from its source.
# `go install` holds that source, and all that it needs, against Go's public checksum
# database, where the sums of a version can't change. The action setup-crane, which this
# replaces, took whatever GitHub had as the newest release, unchecked.
#
# To move to a new version: VERSION below, then a run of signing.yml.
set -eu
VERSION=v0.22.1
DIR="$HOME/.crane"
mkdir -p "$DIR"
sh "$(dirname "$0")/retry.sh" env -u GOPRIVATE -u GONOSUMDB -u GONOPROXY -u GOINSECURE GOFLAGS= GOENV=off GOTOOLCHAIN=auto \
	GOPROXY=https://proxy.golang.org GOSUMDB=sum.golang.org CGO_ENABLED=0 GOBIN="$DIR" \
	go install "github.com/google/go-containerregistry/cmd/crane@$VERSION"
[ -z "${GITHUB_PATH:-}" ] || echo "$DIR" >> "$GITHUB_PATH"
echo "crane $VERSION in $DIR"

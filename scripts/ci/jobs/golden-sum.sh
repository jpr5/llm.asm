#!/bin/sh
# golden-sum.sh PACK.tar.gz: one sum of the files in it, whatever their times and order
set -eu
t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT
tar xzf "$1" -C "$t"
(cd "$t" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done) | sha256sum | cut -c1-32

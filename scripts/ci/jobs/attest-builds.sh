#!/bin/bash
# attest-builds.sh: the server with and without attestation and the verifier build without cgo; the default server links no TPM code
# and no module outside the standard library
set -eu
cd "$(dirname "$0")/../../.."
T=$(mktemp -d); trap 'rm -rf "${T:?}"' EXIT
make build/server/server-linux-amd64 build/server/server-linux-arm64 \
  build/server/server-attest-linux-amd64 build/server/server-attest-linux-arm64 tie
(cd server && CGO_ENABLED=0 go vet ./... && CGO_ENABLED=0 go vet -tags attest ./...)
(cd server; for o in linux darwin windows; do for a in amd64 arm64; do GOOS=$o GOARCH=$a CGO_ENABLED=0 go build -trimpath -o /dev/null ./cmd/tie; done; done)
cd build/server
for a in amd64 arm64; do
  file server-linux-$a server-attest-linux-$a | tee /dev/stderr | grep -c "statically linked" | grep -qx 2
  if go version -m server-linux-$a | grep -E '^\s+dep\s'; then echo "server-linux-$a links modules" >&2; exit 1; fi
  go version -m server-attest-linux-$a | grep -qE '^\s+dep\s+github.com/google/go-tpm\s'
  go version -m server-attest-linux-$a | grep -qE '^\s+dep\s+github.com/google/go-sev-guest\s'
  ls -l server-linux-$a server-attest-linux-$a
done
cd ../../server
CGO_ENABLED=0 go build -trimpath -o $T/server .
n=$(go tool nm $T/server | grep -c -E 'go-tpm|go-sev-guest|internal/attest' || true)
echo "go-tpm / go-sev-guest / internal/attest symbols in the default server: $n"
test "$n" = 0
CGO_ENABLED=0 go build -trimpath -tags attest -o $T/server-attest .
n=$(go tool nm $T/server-attest | grep -c -E 'go-sev-guest/verify\.|go-tdx-guest|go-cose|internal/attest/verify' || true)
echo "verifier symbols in the attest server: $n"
test "$n" = 0

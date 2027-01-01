#!/bin/bash
# attest-builds.sh: the server with and without attestation and the verifier build without cgo; the default server links no TPM code
# and no module outside the standard library
set -eu
cd "$(dirname "$0")/../../.."
T=$(mktemp -d); trap 'rm -rf "${T:?}"' EXIT
make build/server/server-linux-amd64 build/server/server-linux-arm64 tie
make ATTESTATION=0 build/noattest/server/server-linux-amd64 build/noattest/server/server-linux-arm64
(cd server && CGO_ENABLED=0 go vet ./... && CGO_ENABLED=0 go vet -tags attest ./...)
(cd server; for o in linux darwin windows; do for a in amd64 arm64; do GOOS=$o GOARCH=$a CGO_ENABLED=0 go build -trimpath -o /dev/null ./cmd/tie; done; done)
cd build
for a in amd64 arm64; do
  file noattest/server/server-linux-$a server/server-linux-$a | tee /dev/stderr | grep -c "statically linked" | grep -qx 2
  go version -m noattest/server/server-linux-$a > $T/modules
  if grep -E '^\s+dep\s' $T/modules; then echo "noattest/server/server-linux-$a links modules" >&2; exit 1; fi
  go version -m server/server-linux-$a | grep -qE '^\s+dep\s+github.com/google/go-tpm\s'
  go version -m server/server-linux-$a | grep -qE '^\s+dep\s+github.com/google/go-sev-guest\s'
  ls -l noattest/server/server-linux-$a server/server-linux-$a
done
cd ../server
CGO_ENABLED=0 go build -trimpath -o $T/server .
go tool nm $T/server > $T/names      # (by itself: a failure in front of a | would be no name found)
n=$(grep -c -E 'go-tpm|go-sev-guest|internal/attest' $T/names || true)
echo "go-tpm / go-sev-guest / internal/attest symbols in the default server: $n"
test "$n" = 0
CGO_ENABLED=0 go build -trimpath -tags attest -o $T/server-attest .
go tool nm $T/server-attest > $T/names
n=$(grep -c -E 'go-sev-guest/verify\.|go-tdx-guest|go-cose|internal/attest/verify' $T/names || true)
echo "verifier symbols in the attest server: $n"
test "$n" = 0

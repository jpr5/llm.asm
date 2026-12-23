#!/bin/sh
# cosign.sh [VERSION] -- install cosign on a hosted runner (Linux on x86-64 or
# ARM64, macOS on ARM64), by the sha256 below: into ~/.cosign, which goes on
# the PATH of the job's later steps ($GITHUB_PATH).
#
# Without VERSION: the one the workflows sign and verify with, as `cosign`.
# With one of the other versions of the list: as `cosign-VERSION`; signing.yml
# checks with them what the pinned one signs.
#
# To move to a new version: its line for each platform (the digests are in the
# release's cosign_checksums.txt), VERSION below, docker/import/Dockerfile and
# scripts/site/models.rb (scripts/dist/test.sh checks that they agree), then a
# run of signing.yml.
set -eu
VERSION=3.1.7
pins() { cat <<'PINS'
3.1.7 linux-amd64 51c91de4d1a42872db0067b48518175e8cb08f6c1d53c21bdc8cb1c552f53afe
3.1.7 linux-arm64 c84ae4e7cf6e53144927a255cc74f160d737d916332d2e78eec681ec33b90977
3.1.7 darwin-arm64 b631fe3891235e5359c0564b789b958862b36cb16ef476954caac7e57c150522
3.1.3 linux-amd64 4629c757b7618056f8ddd7e2625ae9fdd94c0372a65049520bc7d9df9efc7f71
2.6.5 linux-amd64 c3b4f5410e608af03a5eb0aaac84a4313d8da131248e08ff1759ac70c79d1644
PINS
}
[ $# -le 1 ] || { echo "usage: cosign.sh [VERSION]" >&2; exit 2; }
WANT=${1:-$VERSION}
NAME=cosign
[ "$WANT" = "$VERSION" ] || NAME="cosign-$WANT"
case $(uname -s)-$(uname -m) in
Linux-x86_64) P=linux-amd64 ;;
Linux-aarch64|Linux-arm64) P=linux-arm64 ;;
Darwin-arm64) P=darwin-arm64 ;;
*) echo "cosign.sh: no pinned cosign for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac
SHA=$(pins | awk -v v="$WANT" -v p="$P" '$1 == v && $2 == p { print $3 }')
[ -n "$SHA" ] || { echo "cosign.sh: cosign $WANT for $P is not in the list of this script" >&2; exit 1; }
DIR="$HOME/.cosign"
mkdir -p "$DIR"
curl -fsSL --retry 6 --retry-delay 5 --retry-all-errors -o "$DIR/$NAME.part" \
	"https://github.com/sigstore/cosign/releases/download/v$WANT/cosign-$P"
if command -v sha256sum >/dev/null 2>&1; then GOT=$(sha256sum < "$DIR/$NAME.part"); else GOT=$(shasum -a 256 < "$DIR/$NAME.part"); fi
GOT=${GOT%% *}
if [ "$GOT" != "$SHA" ]; then
	rm -f "$DIR/$NAME.part"
	echo "cosign.sh: cosign $WANT for $P has sha256 $GOT, not $SHA" >&2
	exit 1
fi
chmod 755 "$DIR/$NAME.part"
mv "$DIR/$NAME.part" "$DIR/$NAME"
[ -z "${GITHUB_PATH:-}" ] || echo "$DIR" >> "$GITHUB_PATH"
echo "$NAME $WANT ($P, sha256 $SHA) in $DIR"

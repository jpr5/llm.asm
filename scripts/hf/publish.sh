#!/bin/sh
# publish.sh VERSION [--go | --public] [--only NAME ..] -- the Hugging Face pages of a release, once it's out:
#   publish.sh v0.9.4             writes the pages and says what would go up
#   publish.sh v0.9.4 --go        everything goes up, private
#   publish.sh v0.9.4 --public    makes it public, if all of it is there
# Before --go: `hf auth login` once, by whoever owns the account.  Room for the largest model file.
set -eu
cd "$(dirname "$0")/../.."
version=$1; shift
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
curl -fsS https://trustedinference.ai/images -o "$d/images"
grep -q "$version" "$d/images" || { echo "publish.sh: the list of published images has no $version yet" >&2; exit 1; }
python3 scripts/hf/pages.py --version "$version" --images "$d/images" "$d/out"
python3 scripts/hf/upload.py "$d/out" "$@"

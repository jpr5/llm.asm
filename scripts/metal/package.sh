#!/bin/sh
# scripts/metal/package.sh [MODEL.gguf] -- TIE on the Apple GPU as a native
# macOS program (docs/METAL.md "Packaging"): a directory OUT (default
# build/metal/tie-macos) and OUT.tar.gz holding
#   bin/tie-metal   the Apple GPU engine (scripts/metal/build.sh)
#   bin/server      TIE's Go server for darwin/arm64, the images' build flags
#   bin/tie-serve   starts the server on the engine (scripts/metal/tie-serve)
#   models.tsv      the models tie-serve downloads by name (ROWS), pinned by
#                   scripts/dist/pins: name, file, sha256, bytes, URL
#   model/          MODEL.gguf and its check file MODEL.gguf.crc, if a model is given;
#                   PLE=FILE.gguf (Qwen4's PLE table) goes to model/ple/; LINK=1 copies
#                   neither but writes their absolute paths (model/model.path,
#                   model/ple.path): for files too large to copy (Qwen4: 33.5 GB)
#   licenses/       TIE's licence, Go's, NOTICE.TXT and BUILD.JSON (VERSION, the
#                   commit, each file's sha256); with a model also all of licenses/
# The binaries carry only their linkers' ad-hoc signatures. No installer, no
# launchd job, nothing written outside OUT. Needs Xcode's command-line tools
# with the Metal toolchain, nasm, python3 and Go (GO=, default go).
# scripts/dist/mac.sh makes a release's download with it.
set -eu
cd "$(dirname "$0")/../.."
OUT=${OUT:-build/metal/tie-macos}
GO=${GO:-go}
PLE=${PLE:-}
LINK=${LINK:-0}
VERSION=${VERSION:-unknown}
ROWS=${ROWS:-qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m}
[ ! -e "$OUT" ] || [ -f "$OUT/bin/tie-serve" ] || { echo "package.sh: $OUT is there already, and no package of this script's: OUT= names a new folder" >&2; exit 1; }
sh scripts/metal/build.sh >/dev/null
rm -rf "$OUT" "$OUT.tar.gz"
mkdir -p "$OUT/bin" "$OUT/licenses"
A=$(cd "$OUT" && pwd)
cp scripts/metal/tie-serve build/metal/tie-metal "$OUT/bin/"
chmod 755 "$OUT/bin/tie-serve"
(cd server && CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 $GO build -trimpath -ldflags="-s -w" -o "$A/bin/server" .)
{
    printf '# name\tfile\tsha256\tbytes\tURL\n'
    for r in $ROWS; do
        awk -F '\t' -v r="$r" '!/^#/ && NF == 5 { n++
            printf "%s\t%s\t%s\t%s\thttps://huggingface.co/%s/resolve/%s/%s\n", r, $3, $4, $5, $1, $2, $3 }
            END { exit n != 1 }' "scripts/dist/pins/$r.tsv"
    done
} > "$OUT/models.tsv"
abspath() { (cd "$(dirname "$1")" && printf '%s/%s\n' "$(pwd)" "$(basename "$1")"); }
if [ $# -ge 1 ]; then
    mkdir -p "$OUT/model"
    if [ "$LINK" = 1 ]; then
        abspath "$1" > "$OUT/model/model.path"
        [ -z "$PLE" ] || abspath "$PLE" > "$OUT/model/ple.path"
    else
        cp "$1" "$OUT/model/"
        (cd server && $GO run ./cmd/tie-crc write "$A/model/$(basename "$1")")
        if [ -n "$PLE" ]; then
            mkdir -p "$OUT/model/ple"
            cp "$PLE" "$OUT/model/ple/"
        fi
    fi
    cp -R licenses/. "$OUT/licenses/"
fi
cp LICENSE "$OUT/licenses/MIT-LLMASM.TXT"
cp licenses/BSD-3-Clause-Go.txt "$OUT/licenses/GO-LICENSE.TXT"
{
    echo "TIE for Apple GPUs (tie-metal, server, tie-serve)"
    echo
    cat licenses/notices/engine.txt licenses/notices/server.txt
    echo
    cat licenses/notices/tools.txt
    echo
    echo "The models tie-serve downloads by name are not part of this package. Each has"
    echo "its own licence, on the Hugging Face page of its URL in models.tsv."
} | sed "s|@COPYRIGHT_NOTICE@|${COPYRIGHT_NOTICE:-see MIT-LLMASM.TXT}|" > "$OUT/licenses/NOTICE.TXT"
C=$(git rev-parse HEAD)$(git diff --quiet HEAD -- . 2>/dev/null || echo -dirty)
{
    printf '{\n  "form": "macos",\n  "engine": {"version": "%s", "revision": "%s"},\n  "files": {\n' "$VERSION" "$C"
    (cd "$OUT" && find bin model models.tsv -type f 2>/dev/null | sort | while read -r f; do
        printf '    "%s": "%s",\n' "$f" "$(shasum -a 256 "$f" | cut -d' ' -f1)"; done) | sed '$ s/,$//'
    printf '  }\n}\n'
} > "$OUT/licenses/BUILD.JSON"
# without the builder's user name and extended attributes
COPYFILE_DISABLE=1 tar -czf "$OUT.tar.gz" --uid 0 --gid 0 --uname '' --gname '' --no-xattrs -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "$OUT"

#!/bin/sh
# scripts/metal/package.sh [MODEL.gguf] -- TIE on the Apple GPU as a native
# macOS program (docs/METAL.md "Packaging"): a directory OUT (default
# build/metal/tie-macos) and OUT.tar.gz holding
#   bin/tie-metal   the Apple GPU engine (scripts/metal/build.sh)
#   bin/server      TIE's Go server for darwin/arm64, the images' build flags
#   bin/tie-serve   starts the server on the engine
#   model/          MODEL.gguf and its check file MODEL.gguf.crc, if a model is given;
#                   PLE=FILE.gguf (Qwen4's PLE table) goes to model/ple/; LINK=1 copies
#                   neither but writes their absolute paths (model/model.path,
#                   model/ple.path): for files too large to copy (Qwen4: 33.5 GB)
#   licenses/       LICENSE, licenses/ and BUILD.JSON (the commit, each file's sha256)
# The binaries carry only their linkers' ad-hoc signatures. No installer, no
# launchd job, nothing written outside OUT. Needs Xcode's command-line tools
# with the Metal toolchain, nasm, python3 and Go (GO=, default go).
set -eu
cd "$(dirname "$0")/../.."
OUT=${OUT:-build/metal/tie-macos}
GO=${GO:-go}
PLE=${PLE:-}
LINK=${LINK:-0}
sh scripts/metal/build.sh >/dev/null
rm -rf "$OUT" "$OUT.tar.gz"
mkdir -p "$OUT/bin" "$OUT/licenses"
cp build/metal/tie-metal "$OUT/bin/"
R=$(pwd)
(cd server && CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 $GO build -trimpath -ldflags="-s -w" -o "$R/$OUT/bin/server" .)
abspath() { (cd "$(dirname "$1")" && printf '%s/%s\n' "$(pwd)" "$(basename "$1")"); }
if [ $# -ge 1 ]; then
    mkdir -p "$OUT/model"
    if [ "$LINK" = 1 ]; then
        abspath "$1" > "$OUT/model/model.path"
        [ -z "$PLE" ] || abspath "$PLE" > "$OUT/model/ple.path"
    else
        cp "$1" "$OUT/model/"
        (cd server && $GO run ./cmd/tie-crc write "$R/$OUT/model/$(basename "$1")")
        if [ -n "$PLE" ]; then
            mkdir -p "$OUT/model/ple"
            cp "$PLE" "$OUT/model/ple/"
        fi
    fi
fi
cat > "$OUT/bin/tie-serve" <<'EOF'
#!/bin/sh
# tie-serve [MODEL.gguf] [server flags]: TIE's server with tie-metal as its
# engine, on 127.0.0.1:8080 unless LISTEN says otherwise; the model given, or
# MODEL_PATH, or the one in model/ (model/model.path: where it lies). A
# Qwen4 model's PLE table: TIE_PLE, or model/ple/, or model/ple.path. Fast
# mode unless TIE_EXACT=1 (exact mode: the CPU engines' bytes); the model's
# own context (CTX_LEN auto: up to 65,536 tokens) unless CTX_LEN says
# otherwise. Every other setting is the server's own (-help).
d=$(cd "$(dirname "$0")/.." && pwd)
m=${MODEL_PATH:-}
case "${1:-}" in *.gguf) m=$1; shift ;; esac
[ -n "$m" ] || m=$(ls "$d"/model/*.gguf 2>/dev/null | head -1)
[ -n "$m" ] || [ ! -f "$d/model/model.path" ] || m=$(cat "$d/model/model.path")
[ -n "$m" ] || { echo "tie-serve: no model (tie-serve MODEL.gguf, or MODEL_PATH)" >&2; exit 1; }
[ -f "$m" ] || { echo "tie-serve: $m: no such file (a drive not attached?)" >&2; exit 1; }
p=${TIE_PLE:-}
[ -n "$p" ] || p=$(ls "$d"/model/ple/*.gguf 2>/dev/null | head -1)
[ -n "$p" ] || [ ! -f "$d/model/ple.path" ] || p=$(cat "$d/model/ple.path")
[ -z "$p" ] || [ -f "$p" ] || { echo "tie-serve: $p: no such file (a drive not attached?)" >&2; exit 1; }
[ -z "$p" ] || export TIE_PLE="$p"
export ENGINE_PATH="$d/bin/tie-metal" MODEL_PATH="$m"
export SLOTS="${SLOTS:-1}" WORKERS="${WORKERS:-1}" LISTEN="${LISTEN:-127.0.0.1:8080}"
export CTX_LEN="${CTX_LEN:-auto}"
export BUILD_MANIFEST="${BUILD_MANIFEST:-$d/licenses/BUILD.JSON}"
exec "$d/bin/server" "$@"
EOF
chmod +x "$OUT/bin/tie-serve"
cp LICENSE "$OUT/licenses/"
cp -R licenses/. "$OUT/licenses/"
{
    printf '{\n  "form": "macos",\n  "commit": "%s%s",\n  "files": {\n' "$(git rev-parse HEAD)" "$(git diff --quiet HEAD -- . 2>/dev/null || echo -dirty)"
    (cd "$OUT" && find bin model -type f 2>/dev/null | sort | while read -r f; do
        printf '    "%s": "%s",\n' "$f" "$(shasum -a 256 "$f" | cut -d' ' -f1)"; done) | sed '$ s/,$//'
    printf '  }\n}\n'
} > "$OUT/licenses/BUILD.JSON"
tar -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "$OUT"

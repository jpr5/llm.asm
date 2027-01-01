#!/bin/sh
# scripts/metal/test-package.sh PACKAGE.tar.gz [MODEL.gguf NAME] -- the Mac
# package as a user has it: unpacked with tar into a temporary folder, its
# files against BUILD.JSON, the oldest macOS its programs name, and what it
# says without a model, with a wrong name and with a broken file. With a model
# (NAME: its name in tests/exact/answers/families.json) also the server on this Mac's GPU:
# an answer in fast mode, and exact mode's reference answers. PORT (18473).
# Where the GPU can't run the kernels (GitHub's virtual machines), tie-metal
# must say so and stop; NO_GPU=ok then takes that for a pass.
set -eu
R=$(cd "$(dirname "$0")/../.." && pwd)
P=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
MODEL=${2:-} NAME=${3:-}
PORT=${PORT:-18473}
T=$(mktemp -d "${TMPDIR:-/tmp}/tie-mac.XXXXXX")
S=
stop() { [ -z "$S" ] || { kill "$S" 2>/dev/null || :; wait "$S" 2>/dev/null || :; S=; }; }
trap 'stop; rm -rf "$T"' EXIT
fail() { echo "FAIL $*"; exit 1; }
ok() { echo "ok   $*"; }

tar xzf "$P" -C "$T"
D=$(ls -d "$T"/*/); D=${D%/}
python3 - "$D" <<'PY' || fail "files against BUILD.JSON"
import hashlib, json, os, sys
d = sys.argv[1]
want = json.load(open(d + "/licenses/BUILD.JSON"))["files"]
have = {os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs if not r.endswith("/licenses")}
assert have == set(want), have ^ set(want)
for f, h in want.items():
    assert hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() == h, f
PY
ok "every file is the one BUILD.JSON names"
for f in tie-metal server; do
    codesign -v "$D/bin/$f" || fail "$f: signature"
    V=$(otool -l "$D/bin/$f" | awk '/minos/ { print $2 }')
    [ "${V%%.*}" -le 26 ] || fail "$f needs macOS $V"
    ok "$f: ad-hoc signature valid, needs macOS $V"
done
# says RC WORDS CMD...: ends by itself with RC and says WORDS
says() {
    rc=$1 w=$2; shift 2
    r=0; "$@" > "$T/out" 2>&1 < /dev/null & S=$!
    n=0; while kill -0 "$S" 2>/dev/null && [ "$n" -lt 30 ]; do sleep 1; n=$((n + 1)); done
    [ "$n" -lt 30 ] || { cat "$T/out"; fail "$* does not stop by itself"; }
    wait "$S" || r=$?
    S=
    { [ "$r" = "$rc" ] && grep -q "$w" "$T/out"; } || { cat "$T/out"; fail "$* (exit $r, want $rc: $w)"; }
    ok "refuses, and says why: $(grep "$w" "$T/out" | tail -1 | sed "s|$T/||; s/^time=[^ ]* //" | cut -c1-170)"
}
says 1 'no model' "$D/bin/tie-serve"
says 1 'no model named' "$D/bin/tie-serve" nosuch
says 1 'no such file' "$D/bin/tie-serve" "$T/missing.gguf"
head -c 100000 /dev/zero > "$T/broken.gguf"
export TIE_LISTEN="127.0.0.1:$PORT"
says 1 'not a GGUF file' "$D/bin/tie-serve" "$T/broken.gguf"
says 2 'no token is set' env TIE_LISTEN=":$PORT" "$D/bin/tie-serve" "$T/broken.gguf"
[ -n "$MODEL" ] || exit 0

r=0; "$D/bin/tie-metal" -m "$MODEL" -c 512 --fast --ids 1,2,3 -n 4 > "$T/out" 2>&1 || r=$?
if [ "$r" != 0 ]; then
    cat "$T/out"
    { [ "$r" = 1 ] && [ "${NO_GPU:-}" = ok ] && grep -q "GPU cannot run the kernels" "$T/out"; } || fail "tie-metal (exit $r)"
    says 1 'GPU cannot run the kernels' "$D/bin/tie-serve" "$MODEL"
    echo "NOT RUN: no answer was made: this Mac's GPU can't run the kernels. Run this test on this very archive on a Mac with an M5"
    exit 0
fi
ok "tie-metal: $(tail -1 "$T/out")"
start() {   # start [NAME=VALUE ...]: tie-serve on MODEL, until it answers
    env "$@" TIE_CTX_LEN=4096 "$D/bin/tie-serve" "$MODEL" > "$T/log" 2>&1 &
    S=$!
    end=$(($(date +%s) + 120))
    until curl -sf -m 5 "http://127.0.0.1:$PORT/healthz" > /dev/null; do
        { [ "$(date +%s)" -lt $end ] && kill -0 "$S" 2>/dev/null; } || { cat "$T/log"; fail "tie-serve did not start"; }
        sleep 1
    done
}
start
A=$(curl -sf -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":200}')
case $A in *Paris*"\"model\":\"$(basename "$MODEL" .gguf)\""*) ok "an answer in fast mode, under the model's name" ;; *) echo "$A"; fail "the answer" ;; esac
stop
start TIE_EXACT=1
python3 "$R/tests/exact/answers.py" run --url "http://127.0.0.1:$PORT" --model "$NAME" || fail "reference answers"
ok "exact mode gives the reference answers"

#!/usr/bin/env bash
# steer_demo.sh -- steering with a proof, shown from start to end (docs/STEERING.md).
#
#   steer_demo.sh MODEL.gguf STEER.gguf OUT          answers with and without, receipts, a changed file, replays
#   steer_demo.sh --replay MODEL.gguf STEER.gguf OUT  the kept receipts again: on another machine, with another CPU
#   steer_demo.sh --attest MODEL.gguf STEER.gguf OUT  on an AWS machine with a NitroTPM, as somebody who may use it: what tie verify says
#
# STEER.gguf is made by scripts/steer_french.py.  Needs make, make server and make tie before (for
# --attest make server), curl and python3.
# It ends at the first thing that isn't as it should be.
set -euo pipefail
cd "$(dirname "$0")/.."
what=run
case "${1-}" in --replay|--attest) what=${1#--}; shift ;; esac
[ $# = 3 ] || { sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2; }
model=$1 steer=$2 out=$3 tie=build/tie port=${PORT:-18080} server=build/server/server
[ $what != attest ] || server=build/server/server-linux-$(uname -m | sed 's/x86_64/amd64/; s/aarch64/arm64/')
url=http://127.0.0.1:$port pid=
mkdir -p "$out"
trap '[ -z "$pid" ] || kill "$pid" 2>/dev/null || true' EXIT

say() { printf '\n== %s\n' "$*"; }
start() { # start [NAME=VALUE...]: the server, with these settings, until it answers
	env "$@" TIE_LISTEN=127.0.0.1:"$port" TIE_NO_API_KEY=1 TIE_MODEL_NAME="$(basename "$model" .gguf)" "$server" -engine build/asm-llm -model "$model" -exact > "$out/server.log" 2>&1 &
	pid=$!
	end=$(($(date +%s) + 120))
	while [ "$(date +%s)" -lt $end ]; do
		curl -fs "$url/readyz" > /dev/null 2>&1 && return
		kill -0 "$pid" 2>/dev/null || { cat "$out/server.log"; pid=; return 1; }
		sleep 0.2
	done
	echo "the server doesn't answer"; exit 1
}
stop() { kill "$pid"; wait "$pid" 2>/dev/null || true; pid=; }
ask() { # ask NAME: the request, its answer kept in OUT
	curl -fsS "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @"$out/request.json" -o "$out/$1.json"
	python3 -c 'import json, sys; print("   ", json.load(open(sys.argv[1]))["choices"][0]["message"]["content"])' "$out/$1.json"
}
fails() { # fails WHAT COMMAND...: it has to fail, and its last lines say why
	if "${@:2}" > "$out/last.log" 2>&1; then cat "$out/last.log"; echo "NOT refused: $1"; exit 1; fi
	tail -n "${LINES_OF:-3}" "$out/last.log" | cut -c1-400 | sed 's/^/    /'
}
replay() { "$tie" replay "$out/$1.json" "$out/request.json" --engine build/asm-llm --server "$server" --model "$model" "${@:2}"; }

[ $what = replay ] || printf '%s' '{"messages":[{"role":"user","content":"Translate to French: The weather is beautiful today and we are going to the beach."}],"temperature":0,"max_tokens":60,"receipt":true}' > "$out/request.json"
# what a build writes into an image: receipts and evidence name the engine by it.  A replay goes by the kept one: build the
# engine from the commit that it names, or from one with the same engine
sum() { python3 -c 'import hashlib, sys; print(hashlib.file_digest(open(sys.argv[1], "rb"), "sha256").hexdigest())' "$1"; }
export TIE_BUILD_MANIFEST=$PWD/$out/BUILD.JSON
case $out in /*) TIE_BUILD_MANIFEST=$out/BUILD.JSON ;; esac
[ $what = replay ] || printf '{"schema":"tie.build/v1","engine":{"version":"0.0.0-steer","revision":"%s"},"model":{"sha256":"%s"}}\n' "${REVISION:-$(git rev-parse HEAD)}" "$(sum "$model")" > "$TIE_BUILD_MANIFEST"

if [ $what = replay ]; then
	say "$(uname -m): the answers kept in $out, computed again here"
	[ ! -s "$out/plain.json" ] || replay plain
	[ ! -s "$out/steered.json" ] || replay steered --steer "$steer"
	[ ! -s "$out/attested.json" ] || replay attested --steer "$steer"
	exit
fi
# one byte of a direction, and one byte of a text that nothing is computed from
python3 - "$steer" "$out" <<'E'
import sys
b = open(sys.argv[1], "rb").read()
for name, at in (("vector", len(b) - 1000), ("text", b.index(b"takes the French out"))):
    c = bytearray(b); c[at] ^= 1
    open("%s/changed-%s.gguf" % (sys.argv[2], name), "wb").write(c)
E

if [ $what = attest ]; then
	say "$(uname -m): a steered server that proves what it runs"
	start TIE_ATTEST=1 TIE_STEERING=1 TIE_STEER="$steer"
	ask attested
	tie_verify() { "$tie" verify --attest "$url" --manifest "$TIE_BUILD_MANIFEST" --attest-platform nitrotpm "$@"; }
	say "tie verify, told which steering file to expect"
	tie_verify --steer "$steer" --save "$out/evidence" | cut -c1-240
	say "told nothing: a steered model doesn't pass unsaid"
	LINES_OF=100 fails "a steered model that nobody expected" tie_verify | grep FAIL
	say "told another file: one byte of a note in it is different"
	LINES_OF=100 fails "another steering file" tie_verify --steer "$out/changed-text.gguf" | grep FAIL
	stop
	say "a server that isn't steered, where the file is expected"
	start TIE_ATTEST=1
	LINES_OF=100 fails "a server without steering" tie_verify --steer "$steer" | grep FAIL
	stop
	say "the signed receipt of the steered answer, checked without the server"
	"$tie" verify --receipt "$out/attested.json" --evidence "$out/evidence" --request "$out/request.json" --manifest "$TIE_BUILD_MANIFEST" --attest-platform nitrotpm --steer "$steer" | grep -i 'steer\|receipt\|verified'
	say "and the answer computed again"
	replay attested --steer "$steer"
	exit
fi

say "$(uname -m): the steering file"
"$tie" steer "$steer"
say "without steering"
start
ask plain
stop
say "with TIE_STEERING=1 and TIE_STEER"
start TIE_STEERING=1 TIE_STEER="$steer"
ask steered
curl -fsS "http://127.0.0.1:$port/v1/models" | python3 -c 'import json, sys; print("    /v1/models:", json.dumps(json.load(sys.stdin)["data"][0]["steering"]))'
grep STEERED "$out/server.log" | sed 's/^/    log: /' | cut -c1-400
stop
say "one byte of a direction is changed: the server doesn't start"
fails "a changed direction" start TIE_STEERING=1 TIE_STEER="$out/changed-vector.gguf"
say "one byte of a note in the file is changed: it computes the same, and it is still another file"
fails "a replay with it" replay steered --steer "$out/changed-text.gguf"
say "the steered answer's receipt, without the file"
fails "a replay without it" replay steered
say "and with it"
replay steered --steer "$steer"
say "kept in $out: take it, the model and the steering file to a machine with another CPU, and: $0 --replay"

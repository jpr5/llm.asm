#!/bin/sh
# 5-http-test.sh -- the requests against the instance (through an IAP tunnel
# when it has no external address). With out/expected.txt the chat answer
# must equal, byte for byte after the JSON is decoded, what the Linux binary
# gave for the same model, prompt and length; without it (a prebuilt image
# given no TIE_EXPECTED=, the echo engine) any complete answer passes. If the
# port cannot be reached the serial console is fetched all the same: it
# shows how far the network card got. Exit status 0 only if everything passes.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
TOKEN=$(get token)
fail=0

if ! tunnel_open; then
	"$HERE/4-console.sh" 1 | grep -aE 'gvnic:|virtio-net:|net:|dhcp:|http:|serial console' | tail -n 40
	exit 1
fi
trap tunnel_close EXIT
console_pin || exit 1

code=$(anon "$OUT/healthz.txt" 20 /healthz)
if [ "$code" = 200 ] && [ "$(cat "$OUT/healthz.txt")" = ok ]; then echo "ok   /healthz"
else echo "FAIL /healthz ($code)"; fail=1; fi

if [ -n "$TOKEN" ]; then
	code=$(anon "$OUT/models-noauth.json" 20 /v1/models)
	if [ "$code" = 401 ]; then echo "ok   /v1/models without the token -> 401"
	else echo "FAIL /v1/models without the token ($code)"; fail=1; fi
fi

WANT=$(get model-name)
[ -f "$OUT/expected.txt" ] && [ -z "$WANT" ] && [ -n "$(get model-object)" ] && WANT=qwen3-0.6b
code=$(ask "$OUT/models.json" 20 /v1/models)
if [ "$code" = 200 ] && { [ -z "$WANT" ] || grep -q "\"id\":\"$WANT\"" "$OUT/models.json"; }; then echo "ok   /v1/models"
else echo "FAIL /v1/models ($code)"; fail=1; fi

BODY=$(PROMPT="$PROMPT" MAX_TOKENS="$MAX_TOKENS" python3 -c '
import json, os
print(json.dumps({"messages": [{"role": "user", "content": os.environ["PROMPT"]}],
                  "max_tokens": int(os.environ["MAX_TOKENS"])}))')
t0=$(date +%s)
code=$(ask "$OUT/chat.json" 600 /v1/chat/completions "$BODY")
t1=$(date +%s)
if [ -f "$OUT/expected.txt" ]; then
	if [ "$code" = 200 ] && python3 "$HERE/../compare.py" "$OUT/chat.json" "$OUT/expected.txt"; then
		echo "ok   chat completion equals the Linux binary's answer ($((t1 - t0)) s)"
	else
		echo "FAIL chat completion ($code): see $OUT/chat.json and $OUT/expected.txt"; fail=1
	fi
elif [ "$code" = 200 ] && python3 -c '
import json, sys
j = json.load(open(sys.argv[1], encoding="utf-8"))
c = j["choices"][0]
print("     answer %r, finish %s, usage %s" % (c["message"]["content"][:80], c["finish_reason"], j["usage"]))
sys.exit(0 if c["message"]["content"] else 1)' "$OUT/chat.json"; then
	echo "ok   chat completion answered (nothing to compare it with) ($((t1 - t0)) s)"
else
	echo "FAIL chat completion ($code): see $OUT/chat.json"; fail=1
fi

STREAM=$(printf '%s' "$BODY" | sed 's/}$/, "stream": true}/')
code=$(ask "$OUT/chat-stream.txt" 600 /v1/chat/completions "$STREAM")
if [ "$code" = 200 ] && grep -q '^data: \[DONE\]' "$OUT/chat-stream.txt"; then
	echo "ok   streamed completion ends with [DONE]"
else
	echo "FAIL streamed completion ($code)"; fail=1
fi
if [ "$fail" != 0 ]; then
	echo "---- the console on the network card:"
	"$HERE/4-console.sh" 1 | grep -aE 'gvnic:|virtio-net:|net:|dhcp:|http:|serial console' | tail -n 40
fi
exit $fail

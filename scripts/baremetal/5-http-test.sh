#!/bin/sh
# 5-http-test.sh -- the requests against the instance, and the chat answer
# compared with what the Linux binary gave for the same model, prompt and
# length on the helper (out/expected.txt, byte for byte after the JSON is
# decoded). Exit status 0 only if everything matches.
. "$(dirname "$0")/config.sh"
need ip 3-launch.sh
URL="http://$(get ip):$HTTP_PORT"
fail=0

code=$(anon "$OUT/healthz.txt" 20 /healthz)
if [ "$code" = 200 ] && [ "$(cat "$OUT/healthz.txt")" = ok ]; then echo "ok   /healthz"
else echo "FAIL /healthz ($code)"; fail=1; fi

code=$(anon "$OUT/models-noauth.json" 20 /v1/models)
if [ "$code" = 401 ]; then echo "ok   /v1/models without the token -> 401"
else echo "FAIL /v1/models without the token ($code)"; fail=1; fi

code=$(ask "$OUT/models.json" 20 /v1/models)
if [ "$code" = 200 ] && grep -q "\"id\":\"$MODEL_NAME\"" "$OUT/models.json"; then echo "ok   /v1/models"
else echo "FAIL /v1/models ($code)"; fail=1; fi

BODY=$(PROMPT="$PROMPT" MAX_TOKENS="$MAX_TOKENS" python3 -c '
import json, os
print(json.dumps({"messages": [{"role": "user", "content": os.environ["PROMPT"]}],
                  "max_tokens": int(os.environ["MAX_TOKENS"])}))')
t0=$(date +%s)
code=$(ask "$OUT/chat.json" 600 /v1/chat/completions "$BODY")
t1=$(date +%s)
if [ "$code" = 200 ] && python3 "$HERE/compare.py" "$OUT/chat.json" "$OUT/expected.txt"; then
	echo "ok   chat completion equals the Linux binary's answer ($((t1 - t0)) s)"
else
	echo "FAIL chat completion ($code): see $OUT/chat.json and $OUT/expected.txt"; fail=1
fi

STREAM=$(printf '%s' "$BODY" | sed 's/}$/, "stream": true}/')
code=$(ask "$OUT/chat-stream.txt" 600 /v1/chat/completions "$STREAM")
if [ "$code" = 200 ] && grep -q '^data: \[DONE\]' "$OUT/chat-stream.txt"; then
	echo "ok   streamed completion ends with [DONE]"
else
	echo "FAIL streamed completion ($code)"; fail=1
fi
exit $fail

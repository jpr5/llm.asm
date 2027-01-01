#!/bin/sh
# 5-http-test.sh -- the requests against the VM. TIE_IMAGE_ENGINE=echo: the answer must
# be the prompt in upper case. Otherwise the chat answer is compared, byte for
# byte, with TIE_EXPECTED=file (what the Linux binary printed for the same model,
# PROMPT and MAX_TOKENS; ../out/expected.txt of the EC2 rig is such a file)
# when that is given, and only printed when it is not. Exit status 0 only if
# every check passes.
. "$(dirname "$0")/config.sh"
need ip 3-launch.sh
URL="$SCHEME://$(get ip):$HTTP_PORT"
console_pin || exit 1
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
if [ "$code" != 200 ]; then
	echo "FAIL chat completion ($code): see $OUT/chat.json"; fail=1
elif [ "$ENGINE" = echo ]; then
	printf '%s\n' "$PROMPT" | tr '[:lower:]' '[:upper:]' > "$OUT/expected-echo.txt"
	if python3 "$HERE/../compare.py" "$OUT/chat.json" "$OUT/expected-echo.txt"; then
		echo "ok   chat completion is the prompt in upper case ($((t1 - t0)) s)"
	else
		echo "FAIL chat completion: see $OUT/chat.json"; fail=1
	fi
elif [ -n "${EXPECTED:-}" ]; then
	if python3 "$HERE/../compare.py" "$OUT/chat.json" "$EXPECTED"; then
		echo "ok   chat completion equals the Linux binary's answer ($((t1 - t0)) s)"
	else
		echo "FAIL chat completion differs from $EXPECTED: see $OUT/chat.json"; fail=1
	fi
else
	echo "ok   chat completion answered ($((t1 - t0)) s); not compared (no EXPECTED=file):"
	python3 -c 'import json, sys; j = json.load(open(sys.argv[1])); print("    ", j["usage"]); print("    ", j["choices"][0]["message"]["content"])' "$OUT/chat.json"
fi

STREAM=$(printf '%s' "$BODY" | sed 's/}$/, "stream": true}/')
code=$(ask "$OUT/chat-stream.txt" 600 /v1/chat/completions "$STREAM")
if [ "$code" = 200 ] && grep -q '^data: \[DONE\]' "$OUT/chat-stream.txt"; then
	echo "ok   streamed completion ends with [DONE]"
else
	echo "FAIL streamed completion ($code)"; fail=1
fi
exit $fail

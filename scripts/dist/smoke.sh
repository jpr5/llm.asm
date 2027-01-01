#!/bin/sh
# smoke.sh ROW URL -- one request that a running image of the row must
# answer, by what the model does:
#   embedding model   POST /v1/embeddings: three texts, unit vectors, the
#                     query nearer the passage that answers it
#   reranker          POST /v1/rerank: the document that answers the query
#                     ranked first, scored above 0.5
#   Kev row           GET /v1/models
#   gpt-oss, Muse Glimmer
#                     POST /v1/chat/completions with reasoning_effort low and
#                     256 tokens (they reason first): a non-empty answer. The
#                     no-OS images take no reasoning_effort: asked again
#                     without it, with 1,024 tokens
#   any other row     POST /v1/chat/completions: a non-empty answer
#   TAIL="N ..."      a row that chats, one that reasons first too: then a
#                     prompt of exactly N tokens for each. A GPU engine
#                     takes a prompt in chunks of 512, so 513 ends in a chunk
#                     of one token (gpu-amis.yml): v0.8.2's logits there were
#                     all 0 on an L4, which reads as an answer that starts
#                     with token 0, "!"; and 1025 passes position 1,024,
#                     where Qwen3.5's decode attention changes kernels: v0.8.2
#                     hung there
# URL is where the server listens, e.g. http://127.0.0.1:8080. While the
# image starts, tries again every 10 s, for WAIT seconds
# (default 600). A question that the server refuses (400) is
# an error at once: no wait changes that.
#   TOKEN   the bearer token, if the server wants one
#   PIN     https: the SHA-256 of the key that the server has to have, in base64, as curl's
#           --pinnedpubkey takes it. The token goes to no other (config.sh, prove and
#           console_pin, get it from the evidence or the console)
#   TAIL    the lengths in tokens of a chat row's further prompts (none if unset; refused for a row that doesn't chat)
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: smoke.sh ROW URL   (TOKEN, WAIT, TAIL)"
row "$1"
URL=${2%/}
: "${WAIT:=600}"
case $URL in https:*) [ -n "${PIN:-}" ] || die "PIN: the key that $URL has to have" ;; *) PIN="" ;; esac
need_tool curl
need_tool python3
OUT=$(mktemp "${TMPDIR:-/tmp}/smoke.XXXXXX")
trap 'rm -f "$OUT"' EXIT

case $R_KIND:$R_MODEL in
kev:*) WHAT=models ;;
*:*embedding*) WHAT=embeddings ;;
*:*reranker*) WHAT=rerank ;;
*:gpt-oss*|*:muse-glimmer*) WHAT=reasoning ;;   # they think before they answer: more tokens, low effort
*) WHAT=chat ;;
esac

ask() {
	set -- -fsS -m 120 -o "$OUT" -w '%{http_code}'
	[ -z "$PIN" ] || set -- "$@" -k --pinnedpubkey "sha256//$PIN"
	{ [ -z "${TOKEN:-}" ] || printf 'header = "Authorization: Bearer %s"\n' "$TOKEN"; } | request "$@" -K -   # (on no command line)
}
request() {
	case $WHAT in
	models) curl "$@" "$URL/v1/models" ;;
	embeddings) curl "$@" -H 'Content-Type: application/json' "$URL/v1/embeddings" \
		-d '{"input":["Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: capital of France","Paris is the capital of France.","Bananas are rich in potassium."]}' ;;
	rerank) curl "$@" -H 'Content-Type: application/json' "$URL/v1/rerank" \
		-d '{"query":"capital of France","documents":["Berlin is in Germany.","Paris is the capital of France.","Bananas are rich in potassium."]}' ;;
	chat) curl "$@" -H 'Content-Type: application/json' "$URL/v1/chat/completions" \
		-d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}' ;;
	tail) curl "$@" -H 'Content-Type: application/json' "$URL/v1/chat/completions" \
		-d "$(python3 -c 'import json, sys
print(json.dumps({"messages": [{"role": "user", "content": "Say hello." + " word" * int(sys.argv[1])}], "temperature": 0, **json.loads("{%s}" % sys.argv[2])}))' "$WORDS" "$ROOM")" ;;
	reasoning) curl "$@" -H 'Content-Type: application/json' "$URL/v1/chat/completions" \
		-d "{\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],$EFFORT}" ;;
	esac
}

check() {
	python3 - "$WHAT" "$OUT" <<'PY'
import json, math, sys
what, path = sys.argv[1], sys.argv[2]
r = json.load(open(path))
if what == "models":
    ids = [m.get("id") for m in r.get("data", [])]
    assert ids, "no model listed"
    print("models: %s" % " ".join(map(str, ids)))
elif what == "embeddings":
    v = [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    assert len(v) == 3, "%d vectors for 3 inputs" % len(v)
    n = len(v[0])
    assert n >= 64 and all(len(x) == n for x in v), "vector lengths %s" % [len(x) for x in v]
    for x in v:
        assert all(math.isfinite(a) for a in x), "a value is not finite"
        assert abs(math.sqrt(sum(a * a for a in x)) - 1) < 1e-3, "not unit length"
    cos = lambda a, b: sum(p * q for p, q in zip(a, b))
    near, far = cos(v[0], v[1]), cos(v[0], v[2])
    assert near > far, "query nearer the wrong passage: %.4f against %.4f" % (near, far)
    print("embeddings: %d values each; query to answer %.4f, to the other %.4f" % (n, near, far))
elif what == "rerank":
    res = r["results"]
    assert len(res) == 3, "%d results for 3 documents" % len(res)
    top = res[0]
    assert top["index"] == 1 and top["relevance_score"] > 0.5, "first: %s" % top
    print("rerank: %s" % " ".join("%d:%.4f" % (x["index"], x["relevance_score"]) for x in res))
else:
    c = r["choices"][0]["message"]["content"]
    assert c.strip(), "empty answer"
    if what == "tail":
        assert not c.startswith("!"), "the answer to %d tokens starts with token 0: %r" % (r["usage"]["prompt_tokens"], c)
    print("chat: %r" % c)
PY
}

EFFORT='"reasoning_effort":"low","max_tokens":256'

# tail: the prompt of TAIL tokens. " word" is one token to these models'
# tokenizers; the count the server gives back sets how many
tail_prompt() {
	if [ "$WHAT" = reasoning ]; then ROOM=$EFFORT; elif [ "$WHAT" = chat ]; then ROOM='"max_tokens":16'; fi     # (WHAT is tail from the second length on)
	WHAT=tail WORDS=$((TAIL - 50))
	for _ in 1 2 3 4; do
		ask > /dev/null || die "$ROW: no answer to a prompt of about $TAIL tokens"
		n=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens"])' "$OUT")
		if [ "$n" -eq "$TAIL" ]; then
			check || die "$ROW: a prompt of $TAIL tokens: the answer is wrong: $(head -c 400 "$OUT")"
			say "$ROW answered a prompt of $TAIL tokens"
			return
		fi
		WORDS=$((WORDS + TAIL - n))
	done
	die "$ROW: no prompt of $TAIL tokens found (the last had $n)"
}

say "smoke $ROW at $URL: $WHAT"
t0=$(date +%s) waited=0
while :; do
	if CODE=$(ask 2>/dev/null); then
		check || die "$ROW: $WHAT: the answer is wrong: $(head -c 400 "$OUT")"
		say "$ROW answered after $(( $(date +%s) - t0 )) s"
		[ -z "${TAIL:-}" ] || case $WHAT in
		chat|reasoning) for TAIL in $TAIL; do tail_prompt; done ;;
		*) die "$ROW: TAIL asks for longer prompts, and this row answers none" ;;
		esac
		exit 0
	fi
	if [ "$CODE" = 400 ]; then
		case $WHAT:$EFFORT in reasoning:*reasoning_effort*) EFFORT='"max_tokens":1024'; continue ;; esac
		die "$ROW: $URL refuses the question (400)"
	fi
	[ "$waited" -lt "$WAIT" ] && [ $(($(date +%s) - t0)) -lt "$WAIT" ] || die "$ROW: no answer from $URL in $WAIT s"
	sleep 10; waited=$((waited + 10))
done

#!/bin/sh
# v710-card.sh STEP -- the part of scripts/gpu/v710-check.sh that runs on the
# V710 machine (Ubuntu, as root), in the directory it is in. Beside it:
# kit.tgz (image_kit.py), image_kit.py, v710-host.sh, tie.
#   setup URL   (in the background, from the first boot on) Docker and the
#               assembler; the model from URL. Everything big stays in memory
#   probe       does this host let the card load AMD's firmware? The image's
#               own engine starts on a file with the model's header and nothing
#               else. The last line: TAKEN, REFUSED or UNKNOWN
#   run REPO COMMIT   the image itself: three chats, a stop and start, the
#               recorded answers in exact mode, a receipt replayed on the CPU
# Exit status of run: 0 when every check passed.
set -eu
cd "$(dirname "$0")"
W=$PWD
BDF=0002:00:00.0

setup() {
	mkdir -p /var/lib/docker /var/lib/containerd
	mount -t tmpfs -o size=24g tmpfs /var/lib/docker
	mount -t tmpfs -o size=24g tmpfs /var/lib/containerd
	curl -fsSL --retry 5 --retry-all-errors -r 0-16777215 -o head.bin "$1" && mv head.bin head.gguf
	(curl -fsSL --retry 5 --retry-all-errors -o model.part "$1" && mv model.part model.gguf) &
	export DEBIAN_FRONTEND=noninteractive
	for _ in 1 2 3 4 5; do
		apt-get -o DPkg::Lock::Timeout=120 update -qq && apt-get -o DPkg::Lock::Timeout=120 install -y -qq --no-install-recommends \
			docker.io nasm binutils make python3 > apt.log 2>&1 && { touch tools; break; }
		sleep 5
	done
	wait
}

waitfor() { # FILE SECONDS
	n=0
	while [ ! -e "$1" ]; do
		n=$((n + 1)); [ "$n" -le "$2" ] || { echo "no $1 after $2 s"; tail -5 apt.log 2>/dev/null; exit 1; }
		sleep 1
	done
}

host() {
	modprobe vfio-pci 2>/dev/null || apt-get install -y -qq "linux-modules-extra-$(uname -r)" > /dev/null
	sh v710-host.sh > host.log 2>&1 || { cat host.log; exit 1; }
}

probe() {
	host
	waitfor head.gguf 60
	mkdir -p files
	python3 -I image_kit.py files kit.tgz files
	bytes=$(python3 -I image_kit.py about kit.tgz | sed -n 's/.*"bytes": \([0-9]*\).*/\1/p')
	truncate -s "$bytes" head.gguf          # its header, then zeros
	rc=0
	TIE_FIRMWARE=$W/files/firmware TIE_AMDVF_BAR0=/sys/bus/pci/devices/$BDF/resource0_wc \
		timeout 90 files/tie-gpu -m head.gguf -c 512 -t 1 --fast --worker < /dev/null > /dev/null 2> probe.log || rc=$?
	tail -12 probe.log
	echo "the engine ended with $rc"
	if grep -q "does not let the card load AMD's firmware" probe.log; then echo REFUSED
	elif grep -q 'gpu: Radeon PRO V710 through VFIO' probe.log; then echo TAKEN
	else echo UNKNOWN; fi
}

run() {
	bad=0
	ok() { # WHAT COMMAND...
		_w=$1; shift
		if "$@" > step.log 2>&1; then echo "ok    $_w"; case $_w in chat*) cat step.log ;; esac; else bad=$((bad + 1)); echo "FAIL  $_w"; tail -25 step.log; fi
	}
	say() { echo "[$(($(date +%s) - $(stat -c %Y kit.tgz))) s] $*"; }
	waitfor tools 300
	waitfor model.gguf 300
	say "the tools and the model are here"
	docker info > /dev/null
	python3 -I image_kit.py load kit.tgz model.gguf | docker load > load.log 2>&1 || { cat load.log; exit 1; }
	IMG=$(sed -n 's/^Loaded image\( ID\)*: *//p' load.log | head -1)
	say "the image is loaded: $IMG, configuration $(python3 -I image_kit.py about kit.tgz | sed -n 's/.*"image": "\(.*\)".*/\1/p')"
	start() { # [docker's options]
		docker rm -f tie > /dev/null 2>&1 || true
		docker run -d --name tie -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 --read-only --cap-drop ALL --cap-add SYS_RAWIO \
			--device /dev/vfio/vfio --device /dev/vfio/noiommu-0 \
			--mount "type=bind,source=/sys/bus/pci/devices/$BDF/resource0_wc,target=/bar0" "$@" "$IMG" > /dev/null
	}
	ready() { # URL
		end=$(($(date +%s) + 180))
		while [ "$(date +%s)" -lt $end ]; do curl -fs -m 2 "$1/readyz" > /dev/null && return 0; sleep 0.5; done
		docker logs tie 2>&1 | tail -20; return 1
	}
	chat() { # QUESTION TOKENS PATTERN [FILE]: the answer has PATTERN
		python3 -I - "$@" <<'PY'
import json, re, sys, time, urllib.request
q, n, want = sys.argv[1], int(sys.argv[2]), sys.argv[3]
body = json.dumps({"messages": [{"role": "user", "content": q}], "max_tokens": n, "temperature": 0}).encode()
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=120))
s, u = r["choices"][0]["message"]["content"], r["usage"]
print(json.dumps(s)[:300], u, "%.1f s" % (time.time() - t))
if len(sys.argv) > 4:
    open(sys.argv[4], "w").write(s)
sys.exit(0 if re.search(want, s) else 1)
PY
	}
	call() { # the model calls a function, for two cities, and answers from what comes back
		python3 -I - <<'PY'
import json, sys, urllib.request
F = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.", "parameters": {"type": "object",
     "properties": {"city": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
def ask(messages, **more):
    body = json.dumps(dict(messages=messages, tools=F, max_tokens=300, temperature=0, **more)).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=120))
    return r["choices"][0]
m = [{"role": "user", "content": "What's the weather in Paris, and what's the weather in Oslo? Look up both."}]
c = ask(m, tool_choice="required")
calls = c["message"].get("tool_calls", [])
print(c["finish_reason"], [(x["function"]["name"], x["function"]["arguments"]) for x in calls])
if c["finish_reason"] != "tool_calls" or not calls or any(not json.loads(x["function"]["arguments"])["city"] for x in calls):
    sys.exit(1)
m += [c["message"]] + [{"role": "tool", "tool_call_id": x["id"], "content": "21 degrees, clear"} for x in calls]
c = ask(m)
print(c["finish_reason"], json.dumps(c["message"])[:300])
sys.exit(0 if c["message"].get("tool_calls") or "21" in (c["message"]["content"] or "") else 1)
PY
	}
	mode() { curl -fs http://127.0.0.1:8080/metrics | grep -q "asmllm_prompt_mode{mode=\"$1\"} 1"; }

	echo "== fast mode, as the image starts by itself"
	start
	ok "the container is ready" ready http://127.0.0.1:8080
	ok "in fast mode" mode fast
	docker logs tie 2>&1 | grep -o 'gpu: Radeon[^"]*\|gpu engine: ready[^"]*' | head -2
	ok "chat 1" chat "What is the capital of France?" 32 Paris
	ok "chat 2" chat "What is 17 + 25?  Answer with the number." 32 42
	ok "chat 3, 300 tokens" chat "Write 200 words about rivers." 300 '(?s).{400}' first.txt
	ok "chat with a function, the call and its result" call
	T=$(date +%s)
	ok "docker stop" docker stop tie
	ok "it took $(($(date +%s) - T)) s and the container ended with 0" test "$(docker inspect -f '{{.State.ExitCode}}' tie)" = 0
	ok "docker start" docker start tie
	ok "ready again" ready http://127.0.0.1:8080
	ok "chat 3 again" chat "Write 200 words about rivers." 300 '(?s).{400}' second.txt
	ok "the same answer as before the stop" cmp first.txt second.txt
	say "fast mode is done"

	echo "== exact mode"
	mkdir -p src
	curl -fsSL --retry 5 --retry-all-errors "https://codeload.github.com/$1/tar.gz/$2" | tar -xz -C src --strip-components=1
	start -e TIE_EXACT=1
	ok "the container is ready" ready http://127.0.0.1:8080
	ok "in exact mode" mode exact
	python3 src/tests/exact/answers.py run --url http://127.0.0.1:8080 > answers.log 2>&1 && rc=0 || rc=$?
	sed '/^not run:/d' answers.log
	ok "GitHub's recorded answers" test "$rc" = 0
	say "the recorded answers are done"
	printf '%s' '{"messages":[{"role":"user","content":"Name three rivers."}],"temperature":0.7,"seed":11,"max_tokens":60,"receipt":true}' > request.json
	ok "an answer with a receipt" curl -fsS -m 120 -o answer.json -H 'Content-Type: application/json' --data-binary @request.json http://127.0.0.1:8080/v1/chat/completions
	# the CPU engine of the same commit behind the image's own server
	ok "the CPU engine, built here" make -s -C src build/asm-llm
	[ -f files/server ] || python3 -I image_kit.py files kit.tgz files
	TIE_NO_API_KEY=1 TIE_LISTEN=127.0.0.1:8090 TIE_MODEL_PATH=$W/model.gguf TIE_ENGINE_PATH=$W/src/build/asm-llm TIE_BUILD_MANIFEST=$W/files/licenses/BUILD.JSON \
		TIE_EXACT=1 files/server > cpu.log 2>&1 &
	cpu=$!
	ok "the CPU server is ready" ready http://127.0.0.1:8090
	ok "the V710's receipt replays on the CPU" ./tie replay answer.json request.json --url http://127.0.0.1:8090
	cat step.log
	kill "$cpu"
	ok "docker stop" docker stop tie
	docker rm -f tie > /dev/null
	say "exact mode is done"
	[ "$bad" = 0 ] && echo "ALL PASSED" || echo "$bad FAILED"
	[ "$bad" = 0 ]
}

case ${1:-} in
setup) setup "$2" ;;
probe) probe ;;
run) run "$2" "$3" ;;
*) sed -n '2,15p' "$0"; exit 2 ;;
esac

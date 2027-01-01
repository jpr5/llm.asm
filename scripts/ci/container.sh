#!/bin/sh
# container.sh [cpu|gpu|all] -- the containers build whole on this machine, from generated models, and the server's answers:
#   cpu   image-server (started, one question), image-eval (one word), and the server that downloads its model
#   gpu   the GPU container's Go stages, with its model and with a download, around a stand-in for the GPU engine (that is made and
#         tested elsewhere: scripts/gpu/vfio.sh).  x86-64 only
# What a Dockerfile copies is named folder by folder, so a new import in the Go server can break it while every other build is well.
# Needs docker with BuildKit (DOCKER: how it's called), make, python3 with numpy, and what the engine needs.  Two minutes, seconds the
# second time.  Images and containers of this run have a name of their own and go at the end.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
what=${1:-all}; : "${DOCKER:=docker}"
t=$(mktemp -d); me=tie-check-$(basename "$t" | tr '[:upper:]' '[:lower:]' | tr -dc 'a-z0-9')
end() {
	rc=$?; trap - EXIT INT TERM
	$DOCKER rm -f "$me" > /dev/null 2>&1 || :          # (it may not be there)
	for i in $($DOCKER images -q "$me" 2> /dev/null); do $DOCKER rmi -f "$i" > /dev/null 2>&1 || :; done
	rm -rf "${t:?}"; exit $rc
}
trap end EXIT INT TERM
export BUILDX_GIT_INFO=false            # (else the commit's id goes beside the image: another one at each commit)
arch=$(uname -m)
case $what in cpu | all)
	mkdir "$t/m"
	python3 aarch64/tests/gen_synth_model.py --out "$t/synth" --shapes s1 > /dev/null
	cp "$t/synth/synth-s1-v2.asmbin" "$t/m/"
	make --no-print-directory image-server DOCKER="$DOCKER" WEIGHTS="$t/m" IMAGE="$me" TAG=t TIE_MODEL_NAME=check
	make --no-print-directory image-server SERVER_TARGET=server-fetch DOCKER="$DOCKER" WEIGHTS="$t/m" IMAGE="$me" TAG=fetch
	make --no-print-directory image-eval DOCKER="$DOCKER" WEIGHTS="$t/m" IMAGE="$me" TAG=t
	$DOCKER run --rm --read-only --cap-drop ALL "$me:t-eval" -p Hi -n 2 > "$t/said" || { cat "$t/said"; echo "container.sh: the engine alone says nothing" >&2; exit 1; }
	$DOCKER run -d --name "$me" -e TIE_NO_API_KEY=1 --read-only --cap-drop ALL -p 127.0.0.1::8080 "$me:t-server" > /dev/null
	port=$($DOCKER port "$me" 8080 | sed -n '1s/.*://p'); by=$(($(date +%s) + 120))
	until curl -fs -m 5 "http://127.0.0.1:$port/readyz" > /dev/null; do
		[ "$(date +%s)" -lt $by ] || { $DOCKER logs "$me"; echo "container.sh: the server isn't ready after 120 s" >&2; exit 1; }
		sleep 0.5
	done
	curl -fsS -m 120 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' > "$t/answer" ||
		{ $DOCKER logs "$me"; echo "container.sh: no answer" >&2; exit 1; }
	python3 -c 'import json, sys; a = json.load(open(sys.argv[1])); assert a["model"] == "check" and a["usage"]["completion_tokens"] > 0, a' "$t/answer"
	echo "container.sh: the server's container builds, starts and answers ($arch)" ;;
esac
case $what-$arch in gpu-x86_64 | all-x86_64)
	# (by its place: this folder comes first on the PATH, and a name would call itself for ever)
	mkdir "$t/bin"; first=${DOCKER%% *}; rest=${DOCKER#"$first"}
	printf '#!/bin/sh\nexec %s%s "$@"\n' "$(command -v "$first")" "$rest" > "$t/bin/docker"; chmod +x "$t/bin/docker"
	printf 'GGUF' > "$t/check.gguf"; dd if=/dev/zero bs=65536 count=2 >> "$t/check.gguf" 2> /dev/null; printf '\177ELF' > "$t/engine"; chmod +x "$t/engine"
	PATH="$t/bin:$PATH" GPU_PROGRAM="$t/engine" WEIGHTS="$t/check.gguf" sh scripts/gpu/container.sh nvidia-linux "$me:gpu"
	PATH="$t/bin:$PATH" GPU_PROGRAM="$t/engine" TIE_MODEL_URL=https://example.com/check.gguf TIE_MODEL_SHA256=$(printf %064d 1) TIE_MODEL_SIZE=1 MODEL_FILE=check.gguf \
		sh scripts/gpu/container.sh nvidia-linux "$me:gpufetch"
	for i in gpu gpufetch; do
		$DOCKER run --rm --entrypoint /server "$me:$i" -h > "$t/said" 2>&1 || { cat "$t/said"; echo "container.sh: the GPU container's server doesn't start" >&2; exit 1; }
	done
	echo "container.sh: the GPU container's stages build, and its server starts" ;;
esac

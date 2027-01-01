#!/bin/sh
# test_container_names.sh -- what container.sh takes from a file's name or a setting changes nothing in the Dockerfile but the
# value it is for.  No docker: a stand-in keeps the Dockerfile.  Run by scripts/dist/test.sh.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/container-names.XXXXXX")
trap 'rm -rf "${T:?}"' EXIT
mkdir "$T/bin" "$T/tree" "$T/m"
# a tree of its own: container.sh writes beside itself
for d in scripts/gpu gpu licenses server/internal; do mkdir -p "$T/tree/$d"; done
cp "$top/scripts/gpu/container.sh" "$T/tree/scripts/gpu/"
cp "$top/Dockerfile" "$T/tree/"
cp "$top/scripts/modules.sh" "$T/tree/scripts/"
cp -R "$top/server/internal/modules" "$T/tree/server/internal/"
printf '#!/bin/sh\nfor a in "$@"; do ctx=$a; done\n[ ! -f "$ctx/Dockerfile" ] || cp "$ctx/Dockerfile" "%s/Dockerfile"\n' "$T" > "$T/bin/docker"
printf '#!/bin/sh\n' > "$T/tie-gpu"
chmod +x "$T/bin/docker" "$T/tie-gpu"
bad=0
make_it() { # FILE [SETTING=VALUE ...]
	rm -f "$T/Dockerfile"
	f=$1; shift
	printf GGUF > "$T/m/$f"
	(cd "$T/m" && env PATH="$T/bin:$PATH" GPU_PROGRAM="$T/tie-gpu" WEIGHTS="$f" "$@" sh "$T/tree/scripts/gpu/container.sh" null t:t) > "$T/out" 2>&1
}
refused() { # WHAT FILE [SETTING=VALUE ...]
	w=$1; shift
	if make_it "$@" || [ -e "$T/Dockerfile" ] || ! grep -q '^container.sh: ' "$T/out"; then echo "FAIL $w: not refused"; bad=1; else echo "ok   $w: refused"; fi
}
made() { # WHAT NAME FILE [SETTING=VALUE ...]: one TIE_MODEL_NAME, and the settings are those of an ordinary file
	w=$1 n=$2; shift 2
	if make_it "$@" && grep -q " TIE_MODEL_NAME=$n TIE_CTX_LEN=auto TIE_SLOTS=1 TIE_WORKERS=1" "$T/Dockerfile" &&
		[ "$(sed "s|TIE_MODEL_NAME=$n |TIE_MODEL_NAME=X |" "$T/Dockerfile")" = "$(cat "$T/plain")" ]; then echo "ok   $w"; else echo "FAIL $w"; tail -3 "$T/out"; bad=1; fi
}
nl='
'
make_it X.gguf || { cat "$T/out"; echo "FAIL an ordinary name: no Dockerfile"; exit 1; }
cp "$T/Dockerfile" "$T/plain"
made "an ordinary name" Qwen3-4B-Q4_K_M Qwen3-4B-Q4_K_M.gguf
made "a name that a tool could take for an option" -n -n.gguf
made "any file's name, with TIE_MODEL_NAME" mine "a b.gguf" TIE_MODEL_NAME=mine
made "a backslash in the file's name, with TIE_MODEL_NAME" mine 'a\b.gguf' TIE_MODEL_NAME=mine
refused "a file's name with a space" "a B=c.gguf"
refused "a file's name with a new line" "a${nl}LABEL b=c.gguf"
refused "a file's name with a tab" "a	B=c.gguf"
refused "a file's name with a backslash" 'a\.gguf'
refused "a file's name with a dollar" 'a$PATH.gguf'
refused "a file's name with a quote" 'a".gguf'
refused "a file's name with a comment" 'a #.gguf'
refused "a TIE_MODEL_NAME with a space" X.gguf "TIE_MODEL_NAME=a B=c"
refused "a port with more in it" X.gguf "HTTP_PORT=80 B=c"
refused "a run's address with a new line" X.gguf "RUN_URL=https://x/1\"${nl}USER 0"
[ $bad = 0 ] && echo "test_container_names: ok"
exit $bad

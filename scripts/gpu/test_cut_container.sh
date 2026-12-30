#!/bin/sh
# test_cut_container.sh [MODEL ...] -- the NVIDIA container's engine for one model (MODEL= of scripts/gpu/vfio.sh) is the one with
# every model's code, for that model, without a GPU: small generated files (gen_fam_gguf.py), on the tracing driver as on an
# A10G, a V100 and a Blackwell card (gpu/vfio/cut_container_test.py).  vfio.sh has searched each program for what
# should be gone (cut.py check).  Needs what vfio.sh needs, and python3 with numpy; x86-64 Linux.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
[ $# -gt 0 ] || set -- synth-q3-tools synth-ll-g4 synth-q35-g4 synth-gptoss
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
for f in "$@"; do python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only "$f.gguf" > /dev/null; [ -s "$m/$f.gguf" ]; done
cards="86 70 120"
program() { # DIR [MODEL]: the program, and as on each card
	mkdir "$1"
	MODEL=${2:-} sh scripts/gpu/vfio.sh nvidia-linux > "$m/log" 2>&1 || { tail -5 "$m/log"; echo "FAIL ${2:-every model}: no program"; exit 1; }
	grep '^cut:' "$m/log" || :
	for c in $cards; do sh scripts/gpu/trace/link.sh "gpu$c" "$1/gpu$c" > /dev/null; done
	b=build/gpu/bm/nvidia-linux	# (the kernels' names, for the launches)
	cp $b/cut/tops.elf "$1/elf86"; cp $b/cut120/tops.elf "$1/elf120"; cp build/gpu/ops_sm70/tops.elf "$1/elf70"
	stat -c %s build/gpu/vfio/nvidia-linux/tie-gpu > "$1/bytes"
}
program "$m/whole"
rc=0
for f in "$@"; do
	program "$m/$f" "$m/$f.gguf"
	echo "$f: a program of $(cat "$m/$f/bytes") bytes, not $(cat "$m/whole/bytes")"
	python3 gpu/vfio/cut_container_test.py "$m/whole" "$m/$f" "$m/$f.gguf" || rc=1
done
[ $rc = 0 ] && echo "test_cut_container: ok"
exit $rc

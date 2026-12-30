#!/bin/sh
# bm_names.sh -- the numbers that the no-OS platform, the GPU engine and the GPU containers' worker share (platform/bm.inc and
# job.inc, x86-64 and ARM64): no name has two values.  The assemblers take the last one without a word, and then a file writes
# where another one reads something else.  Names inside of a condition or a macro aren't looked at.  Part of the build.
set -eu
cd "$(dirname "$0")/.."
bad=0
for d in x86 aarch64; do
	set --
	for f in "$d/baremetal/platform/bm.inc" "$d/baremetal/platform/job.inc"; do [ ! -f "$f" ] || set -- "$@" "$f"; done
	awk '
	{ sub(/\r$/, ""); sub(/[ \t]*(;|\/\/).*/, "") }
	$1 ~ /^(%if|%macro|\.if|\.macro)/ { deep++ }
	$1 ~ /^(%endif|%endmacro|\.endif|\.endm)/ { deep-- }
	deep == 0 && $1 ~ /^(%define|%xdefine|%assign|\.equ|\.set)$/ {
		name = $2; sub(/,$/, "", name)
		v = $0; sub(/^[ \t]*[^ \t]+[ \t]+[^ \t]+[ \t]*/, "", v); gsub(/[ \t]+/, " ", v)
		n++
		if (name in val && val[name] != v) { printf "%s:%d: %s is %s here and %s in %s\n", FILENAME, FNR, name, v, val[name], at[name]; bad = 1 }
		if (!(name in val)) { val[name] = v; at[name] = FILENAME ":" FNR }
	}
	END { if (deep || n < 100) { print "bm_names.sh: " n + 0 " names read, conditions left open: " deep + 0; bad = 1 } exit bad }' "$@" >&2 || bad=1
done
exit $bad

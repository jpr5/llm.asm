#!/bin/sh
# runtimes.sh -- the op runtimes with their kernel packs (scripts/gpu/ops.sh, ops_sm70.sh, ops_sm120.sh ..), assembled once.
# Assembling a pack takes minutes, and it is the same for every model: a release's jobs take it from one of them.
#   make NAME ..            build/gpu/NAME, unless what is there was made from the same files by the same nasm and ld
#   pack NAME OUT.tgz       the same, and what it came to as a file
#   take NAME IN.tgz        out of such a file: only if it was made from the files of this checkout, in a folder of this name, by
#                           the nasm and ld that are here. Otherwise it stays away with a word about it, and whoever needs it assembles
#   wait NAME [SECONDS]     take it out of the artifact runtime-NAME of this very run of the workflow, which only its own jobs can
#                           write, as soon as it is there (default: for 900 s). Needs gh with GH_TOKEN, GH_REPO, GITHUB_RUN_ID
# scripts/gpu/bm.sh reads this file for runtime_make.
top=${top:-$(cd "$(dirname "$0")/../.." && pwd)}

runtime_known() { case $1 in ops | ops_sm70 | ops_sm90 | ops_sm120 | ops_gfx11) ;; *) echo "runtimes.sh: no runtime $1" >&2; return 1 ;; esac; }

runtime_env() { case $1 in ops | ops_sm120 | ops_sm90) export OPS_PARTS=1 ;; *) unset OPS_PARTS ;; esac; }

# all that goes into it: nasm, ld, the settings, every file that a script of it reads, and the folder, whose name is in the objects
runtime_stamp() { # NAME
	{ nasm -v; ld --version | head -n 1; echo "$1 ${OPS_PARTS:-} ${OPS_TEST:-} ${STATE_HOST:-} ${PACK_DEFS:-} ${NVRM120_DOORBELL:-} ${NASMENV:-} $top"
		cd "$top" && find 00-engine/kernels 00-engine/baremetal/m3 gpu/bm gpu/arm64 gpu/upstream shared scripts/gpu scripts/nasm_split.py -type f ! -name '*.pyc' | LC_ALL=C sort | xargs sha256sum; } | sha256sum | cut -d' ' -f1
}

runtime_make() { # NAME [LOG]
	runtime_known "$1" || return 1
	runtime_env "$1"
	_d=$top/build/gpu/$1
	_s=$(runtime_stamp "$1")
	[ "$(cat "$_d/stamp" 2> /dev/null)" != "$_s" ] || return 0
	sh "$top/scripts/gpu/$1.sh" > "${2:-/dev/null}" || return 1
	echo "$_s" > "$_d/stamp"
}

runtime_take() { # NAME FILE
	runtime_known "$1" || return 1
	runtime_env "$1"
	_t=$(mktemp -d "$top/build/gpu/.take.XXXXXX") || return 1
	# into a folder of its own, and only its two folders from there: nothing that a name in the file says goes elsewhere
	if tar -xzf "$2" -C "$_t" --no-same-owner && [ -d "$_t/$1" ] && [ ! -L "$_t/$1" ] && [ -d "$_t/$1-src" ] && [ ! -L "$_t/$1-src" ] &&
		[ "$(cat "$_t/$1/stamp" 2> /dev/null)" = "$(runtime_stamp "$1")" ]; then
		rm -rf "$top/build/gpu/$1" "$top/build/gpu/$1-src"
		mv "$_t/$1" "$_t/$1-src" "$top/build/gpu/"
		rm -rf "$_t"
		echo "runtimes.sh: $1 taken, assembled from the files of this checkout"
	else
		rm -rf "$_t"
		echo "runtimes.sh: $1 is not taken: it isn't whole, or made from other files, elsewhere or by another nasm or ld. It is assembled here" >&2
	fi
}

runtime_wait() { # NAME SECONDS
	runtime_known "$1" || return 1
	_end=$(($(date +%s) + $2))
	_w=$(mktemp -d)
	while :; do
		if gh run download "$GITHUB_RUN_ID" -R "$GH_REPO" -n "runtime-$1" -D "$_w" 2> "$_w/err"; then
			runtime_take "$1" "$_w/$1.tgz"
			break
		fi
		rm -f "$_w/$1.tgz"
		[ "$(date +%s)" -lt "$_end" ] || { echo "runtimes.sh: no artifact runtime-$1 after $2 s ($(tail -n 1 "$_w/err")). It is assembled here" >&2; break; }
		sleep 10
	done
	rm -rf "$_w"
}

case ${0##*/} in runtimes.sh)
	set -eu
	usage() { sed -n '2,12s/^# \{0,1\}//p' "$0" >&2; exit 2; }
	[ $# -ge 2 ] || usage
	what=$1; shift
	mkdir -p "$top/build/gpu"
	case $what in
	make) for n; do runtime_make "$n" /dev/stdout; done ;;
	pack) [ $# = 2 ] || usage
		runtime_make "$1" /dev/stdout
		tar -czf "$2.new" -C "$top/build/gpu" "$1" "$1-src"
		mv "$2.new" "$2" ;;
	take) [ $# = 2 ] || usage; runtime_take "$1" "$2" ;;
	wait) runtime_wait "$1" "${2:-900}" ;;
	*) usage ;;
	esac ;;
esac

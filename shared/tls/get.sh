# get.sh -- how build.sh gets a file from outside. Read by build.sh and by tests/test_get.sh
#
#   get SHA256 FILE ADDRESS..   FILE from the first address that gives it. An address ARCHIVE#NAME is the file NAME in that .tar.gz
#
# Whatever an address gives counts only with that sha256. An address that has other bytes, or doesn't have the file (404, 410), isn't
# asked again. The others are asked in turns, with a longer pause after every turn, until TLS_FETCH_SECONDS are over (600).
#
# TLS_CACHE   a folder that keeps what was fetched, each file under its sha256, which is checked again when it's taken from there
# TLS_ARCHIVES  where the archives are kept (build.sh: BUILD/dl)
# shellcheck shell=sh

sha() { if command -v sha256sum > /dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

down() { # URL FILE: 1, and what came instead in $why
	why=
	code=$(curl -sSL --connect-timeout 20 --speed-limit 1000 --speed-time 60 -o "$2" -w '%{http_code}' "$1" 2> "$2.err") || why=$(head -n 1 "$2.err")
	rm -f "$2.err"
	[ -n "$why" ] || [ "$code" = 200 ] || why="the answer is $code"
	[ -z "$why" ]
}

one_address() { # ADDRESS FILE
	case $1 in
	*"#"*)
		archive=$TLS_ARCHIVES/$(printf %s "${1%%#*}" | tr -c 'A-Za-z0-9.' _)
		if [ ! -s "$archive" ]; then
			mkdir -p "$TLS_ARCHIVES"
			down "${1%%#*}" "$archive.part" || return 1
			mv "$archive.part" "$archive"
		fi
		tar -xOzf "$archive" "${1#*#}" > "$2" 2> /dev/null || { why="the file isn't in it" code=404; rm -f "$archive"; return 1; }
		;;
	*) down "$1" "$2" ;;
	esac
}

pause() { # after turn N: 5, 10, 20, 40, and then 60 seconds
	p=${TLS_FETCH_PAUSE:-5} k=1
	while [ "$k" -lt "$1" ] && [ "$p" -lt 60 ]; do p=$((p * 2)) k=$((k + 1)); done
	[ "$p" -le 60 ] || p=60
	sleep "$p"
}

get() ( # SHA256 FILE ADDRESS..: in a shell of its own, so that no variable of the caller changes
	want=$1 file=$2
	shift 2
	if [ -f "$file" ] && [ "$(sha "$file")" = "$want" ]; then exit 0; fi
	mkdir -p "$(dirname "$file")"
	if [ -n "${TLS_CACHE:-}" ] && [ -f "$TLS_CACHE/$want" ]; then
		cp "$TLS_CACHE/$want" "$file.part"
		if [ "$(sha "$file.part")" = "$want" ]; then mv "$file.part" "$file"; exit 0; fi
	fi
	until=$(($(date +%s) + ${TLS_FETCH_SECONDS:-600})) turn=0
	while :; do
		n=$# turn=$((turn + 1)) said=
		while [ "$n" -gt 0 ]; do
			address=$1 n=$((n - 1))
			shift
			if one_address "$address" "$file.part"; then
				if [ "$(sha "$file.part")" = "$want" ]; then
					mv "$file.part" "$file"
					if [ -n "${TLS_CACHE:-}" ]; then mkdir -p "$TLS_CACHE"; cp "$file" "$TLS_CACHE/$want.$$"; mv "$TLS_CACHE/$want.$$" "$TLS_CACHE/$want"; fi
					exit 0
				fi
				why="not the file that is pinned: its sha256 is another" code=404
			fi
			rm -f "$file.part"
			echo "tls/build.sh: $address: $why" >&2
			said="$said
  $address: $why"
			case $code in 404|410) ;; *) set -- "$@" "$address" ;; esac
		done
		[ $# -gt 0 ] || die "no address has $(basename "$file"):$said"
		[ "$(date +%s)" -lt "$until" ] || die "can't get $(basename "$file") in ${TLS_FETCH_SECONDS:-600} s:$said"
		pause "$turn"
	done
)

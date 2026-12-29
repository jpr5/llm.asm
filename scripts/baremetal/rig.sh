# rig.sh -- what the cloud test scripts have in common (sourced, POSIX sh): EC2, azure/ and gcp/ here,
# scripts/quality and scripts/load. The script that sources it has set STATE and OUT, both of its own user
# alone, and RIGS, this file's folder. Nothing here talks to a cloud by itself.

# what was created: one file each in STATE. A name goes in before the thing is made, and comes out when the
# cloud says that it is gone
put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
need() { [ -n "$(get "$1")" ] || { echo "missing $STATE/$1: run $2 first" >&2; exit 1; }; }

# new_run: a run number that no other run has, whoever starts one at the same second
new_run() {
	_n=$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')
	[ ${#_n} -eq 8 ] || { echo "no random number for the run" >&2; return 1; }
	printf '%s-%s\n' "$(date -u +%Y%m%d-%H%M%S)" "$_n"
}

# ---- names that somebody else chose, a model file's above all, are data: no shell, make or sed reads them ----

# fill TEMPLATE OUT NAME=VALUE...: a script for a machine, with each @NAME@ as one quoted word
fill() { python3 "$RIGS/rig.py" fill "$@"; }

# plain NAME VALUE: ends the script unless VALUE is one line of ordinary characters
plain() {
	[ "$2" = "$(printf '%s' "$2" | LC_ALL=C tr -d '\000-\037\177')" ] || { echo "$1 has a control character in it" >&2; exit 1; }
}
number() { case $2 in ''|*[!0-9]*) echo "$1 is a number, not '$2'" >&2; exit 1 ;; esac; }

# model_link FILE: OUT/model/model.asmbin leads to FILE, and MODEL_FILE is FILE's absolute path. The builds are
# given the link
model_link() {
	case $1 in /*) MODEL_FILE=$1 ;; *) MODEL_FILE=$(pwd)/$1 ;; esac
	[ -f "$MODEL_FILE" ] || { printf 'no model file %s\n' "$1" >&2; exit 1; }
	mkdir -p "$OUT/model"
	ln -sfn "$MODEL_FILE" "$OUT/model/model.asmbin"
}
# mount_of FILE PATH: docker's --mount value that shows FILE, read-only, as PATH (a line of CSV: any name goes)
mount_of() { printf 'type=bind,"source=%s",target=%s,readonly' "$(printf '%s' "$1" | sed 's/"/""/g')" "$2"; }

sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | cut -c 1-64; }

# ---- requests to the image. Only ask sends the token (rig.py has the rules) ----
URL="" SCHEME=http PIN="" TUNNEL=""
TOKEN_FILE="$STATE/token"

# transport: SCHEME and HTTP_PORT. HTTPS=1 is an image with HTTPS of its own, as the released ones are from
# v0.9.0 on. Whoever makes the image (RIG_FRESH) writes it down, and the later steps go by that
transport() {
	_h=""
	[ -n "${RIG_FRESH:-}" ] || _h=$(get https)
	: "${HTTPS:=${_h:-0}}"
	[ -z "$_h" ] || [ "$_h" = "$HTTPS" ] || { echo "HTTPS=$HTTPS, but this run's image was made with HTTPS=$_h" >&2; exit 1; }
	case $HTTPS in
	0) SCHEME=http; : "${HTTP_PORT:=8080}" ;;
	1) SCHEME=https; : "${HTTP_PORT:=8443}" ;;
	*) echo "HTTPS is 0 or 1" >&2; exit 1 ;;
	esac
}

# console_pin: PIN from the machine's console, where the image names the key of its HTTPS and only the cloud
# account reads it. 1 if there is none: then no request can have the token
console_pin() {
	[ "$SCHEME" = https ] || return 0
	for _ in 1 2 3 4 5 6 7 8; do
		PIN=$("$HERE/4-console.sh" 1 | python3 "$RIGS/rig.py" console-key)
		[ -z "$PIN" ] || return 0
		sleep "${PIN_WAIT:-15}"
	done
	echo "FAIL the console names no key" >&2
	return 1
}

# ask OUT SECONDS PATH [BODY]: a request with the token; prints the status (000: none), the answer is in OUT.
# anon: the same without the token
ask_exec() {
	export RIG_URL="$URL" RIG_PIN="$PIN" RIG_TUNNEL="$TUNNEL" RIG_BODY="${5:-}"
	exec python3 "$RIGS/rig.py" ask "$1" "$2" "$3" "$4"
}
ask() { ( ask_exec "$TOKEN_FILE" "$@" ) || :; }
anon() { ( ask_exec "" "$@" ) || :; }

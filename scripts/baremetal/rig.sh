# rig.sh -- what the cloud test scripts have in common (sourced, POSIX sh): EC2, azure/ and gcp/ here,
# scripts/quality and scripts/load. The script that sources it has set STATE and OUT, both of its own user
# alone (one that makes nothing in a cloud needs neither), and RIGS, this file's folder. Nothing here talks to a cloud by itself.

# shellcheck source=scripts/clock.sh
. "$RIGS/../clock.sh"

# what was created: one file each in STATE. A name goes in before the thing is made, and comes out when the
# cloud says that it is gone
put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
need() { [ -n "$(get "$1")" ] || { echo "missing $STATE/$1: run $2 first" >&2; exit 1; }; }

# vacant NAME [ID [SCRIPT]]: ends the script if NAME already has something else than ID written down: a second thing in its place
# would leave the first one with nobody who knows of it
vacant() {
	_v=$(get "$1")
	[ -z "$_v" ] || [ "$_v" = "${2:-}" ] || { echo "$1 $_v of an earlier run is written down: run ${3:-6-cleanup.sh} first" >&2; exit 1; }
}
# place WHERE NAME...: WHERE (account, region) the things under NAMEs are made. Anywhere else the cloud would say
# that they don't exist, so while one of them is written down the script ends when it is run for another place
place() {
	_w=$1; shift
	_was=$(get place)
	[ "$_was" != "$_w" ] || return 0
	if [ -n "$_was" ]; then
		for _k; do
			[ -z "$(get "$_k")" ] || { echo "$(get "$_k") was made for $_was, and this is $_w: use the settings of then" >&2; exit 1; }
		done
	fi
	put place "$_w"
}

# EC2: removed ARGS: aws ARGS, which deletes something: 0 if AWS did it or says that it doesn't exist.
# Any other failure (a login that ran out, no connection) is no such answer
removed() {
	_say=$(aws "$@" 2>&1 >/dev/null) && return 0
	printf '%s\n' "$_say" | grep -qE '\(Invalid[A-Za-z]+\.(NotFound|Unavailable)\)' && return 0
	printf '%s\n' "$_say" >&2
	return 1
}
# ended ID: terminates an instance and waits until AWS says that it is
ended() { removed ec2 terminate-instances --instance-ids "$1" && removed ec2 wait instance-terminated --instance-ids "$1"; }
LEFT=0
left() { echo "NOT deleted, or AWS does not say so: $1 (run ${2:-this script} again)" >&2; LEFT=1; }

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

# own_dir DIR...: folders to work in, with programs that will be run: made for this user alone. One that is
# there already has to be this user's, and closed to everybody else
own_dir() {
	for _d; do
		( umask 077; mkdir -p "$_d" ) && python3 "$RIGS/rig.py" own "$_d" ||
			{ echo "$_d: not used. Name another folder, or take away the others' rights to it" >&2; exit 1; }
	done
}

# ---- requests to the image. Only ask sends the token (rig.py has the rules) ----
URL="" SCHEME=http PIN="" TUNNEL=""
TOKEN_FILE="${STATE:-}/token"

# transport: SCHEME and HTTP_PORT. TIE_HTTPS=1 is an image with HTTPS of its own, as the released ones are from
# v0.9.0 on. Whoever makes the image (RIG_FRESH) writes it down, and the later steps go by that
transport() {
	_h=""
	[ -n "${RIG_FRESH:-}" ] || _h=$(get https)
	: "${HTTPS:=${_h:-0}}"
	[ -z "$_h" ] || [ "$_h" = "$HTTPS" ] || { echo "TIE_HTTPS=$HTTPS, but this run's image was made with TIE_HTTPS=$_h" >&2; exit 1; }
	case $HTTPS in
	0) SCHEME=http; : "${HTTP_PORT:=8080}" ;;
	1) SCHEME=https; : "${HTTP_PORT:=8443}" ;;
	*) echo "TIE_HTTPS is 0 or 1" >&2; exit 1 ;;
	esac
	number HTTP_PORT "$HTTP_PORT"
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

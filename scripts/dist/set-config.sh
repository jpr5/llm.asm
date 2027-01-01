#!/bin/sh
# set-config.sh [--dry-run] IMAGE.img [--token-file FILE | --no-token] [KEY=VALUE ...]
# Change LLM.CFG inside a raw disk image, in place. For a deployer who takes
# a released image (which has no token) and makes a private copy of it:
#   set-config.sh my.img --token-file /path/to/token      api_key=<first line>
#   set-config.sh my.img threads=8 ctx_len=4096                other keys of LLM.CFG
#   set-config.sh my.img --no-token                        remove api_key=
# then imports my.img into the own account (publish-*.sh VISIBILITY=private).
# A given key replaces the line with that key, or is added. The token is
# read from a file, never from the command line, and never printed.
# What the change leaves on the disk is overwritten (fat-rest.py): a token that was
# in LLM.CFG is no longer anywhere in the image.
# Needs mtools and python3. The image is the one mkimage.sh makes: GPT, the FAT
# partition at sector 2048.
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: set-config.sh [--dry-run] IMAGE.img [--token-file FILE | --no-token] [KEY=VALUE ...]"
IMG=$1; shift
[ -f "$IMG" ] || die "no such image: $IMG"
need_tool mcopy mtools
need_tool python3
set -f                          # (KEY=VALUE is words, not file names)
PART="$IMG@@1048576"
TOKEN_FILE=""; NO_TOKEN=""; SETS=""
while [ $# -gt 0 ]; do
	case $1 in
	--token-file) TOKEN_FILE=${2:?--token-file FILE}; shift ;;
	--no-token) NO_TOKEN=1 ;;
	api_key=*) die "the token is given with --token-file, not on the command line" ;;
	[a-z]*=*) case $1 in *" "*) die "no spaces in $1" ;; esac; cfg_value "${1%%=*}=" "${1#*=}"; SETS="$SETS $1" ;;
	*) die "not KEY=VALUE: $1" ;;
	esac
	shift
done
if [ -n "$TOKEN_FILE" ]; then
	[ -z "$NO_TOKEN" ] || die "--token-file and --no-token together"
fi

TMPD=$(mktemp -d "${TMPDIR:-/tmp}/llmcfg.XXXXXX")
trap 'rm -rf "${TMPD:?}"' EXIT
OLD=$TMPD/old TMP=$TMPD/LLM.CFG
( umask 077; MTOOLS_SKIP_CHECK=1 mcopy -n -i "$PART" ::/LLM.CFG "$OLD" >/dev/null 2>&1 ) || die "$IMG: no LLM.CFG on a FAT partition at sector 2048"
[ "$(LC_ALL=C tr -d '\t\n\r\040-\176\200-\377' < "$OLD" | wc -c | tr -d ' ')" = 0 ] || die "$IMG: a control character in LLM.CFG: not changed"
( umask 077
	# the lines as the image reads them: a CR alone ends one, too
	LC_ALL=C awk '{ sub(/\r$/, ""); gsub(/\r/, "\n"); print }' "$OLD" | while IFS= read -r LINE; do
		KEY=${LINE%%=*}
		DROP=""
		# a token that is commented out goes with the other one
		if [ -n "$TOKEN_FILE$NO_TOKEN" ] && printf '%s\n' "$LINE" | grep -q '^[#[:space:]]*api_key='; then DROP=1; fi
		case $LINE in "#"*|"") ;; *)
			for KV in $SETS; do [ "${KV%%=*}" != "$KEY" ] || DROP=1; done ;;
		esac
		[ -n "$DROP" ] || printf '%s\n' "$LINE"
	done
	for KV in $SETS; do printf '%s\n' "$KV"; done
	[ -z "$TOKEN_FILE" ] || cfg_token "$TOKEN_FILE"
) > "$TMP" || exit 1
cfg_known < "$TMP"

say "# LLM.CFG of $IMG $([ -n "$DRY_RUN" ] && echo 'would read' || echo 'now reads'):"
sed -e 's/api_key=..*/api_key=<set, not shown>/' -e 's/^/    /' "$TMP"
if [ -n "$DRY_RUN" ]; then exit 0; fi
MTOOLS_SKIP_CHECK=1 mcopy -o -i "$PART" "$TMP" ::/LLM.CFG
python3 "$DIST/fat-rest.py" clear "$IMG" || die "$IMG: the old LLM.CFG can still be read from the disk's free space: don't give this image to anybody"
if grep -q '^api_key=.' "$TMP"; then
	say "# this image now carries a secret: keep it private, and do not attach it to a release"
fi

#!/bin/sh
# ask-aws.sh ROW IP INSTANCE-ID -- a no-OS image of the row that runs on an AWS instance has to prove
# with NitroTPM that it is that image, on that instance (tie verify), and to answer
# (smoke.sh).  With HTTPS (amd64) the proof comes first, and the token goes only to
# the key that it names.
#
#   TOKEN     the instance's TIE_TOKEN (required); its user data have TIE_ATTEST_OPEN=1 too
#   TIE       the program tie (default build/tie)
#   EXPECT    IMG.expect.json, what the image has to prove (required)
#   RAW_ARCH  amd64 (default) or arm64;  NOOS_HTTPS=0: an amd64 image without HTTPS
#   WAIT      seconds until it answers (default 600);  TAIL: smoke.sh's
. "$(dirname "$0")/config.sh"
[ $# -eq 3 ] || die "usage: ask-aws.sh ROW IP INSTANCE-ID   (TOKEN, EXPECT, TIE, WAIT, TAIL)"
: "${RAW_ARCH:=amd64}" "${TIE:=build/tie}" "${WAIT:=600}"
need_var TOKEN "the token in the instance's user data"
need_var EXPECT "the image's IMG.expect.json"
noos_https
URL=$SCHEME://$2:$PORT PIN=""
export WAIT TOKEN PIN
if [ "$SCHEME" = https ]; then
	up "$URL" || die "$1: no answer from $URL in $WAIT s"
	prove nitrotpm "$3" "$URL"
	[ -n "$PIN" ] || die "$1: the evidence names no key"
fi
sh "$DIST/smoke.sh" "$1" "$URL"
[ "$SCHEME" = https ] || prove nitrotpm "$3" "$URL"

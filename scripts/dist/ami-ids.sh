#!/bin/sh
# ami-ids.sh list ROW:ARCH[:FAMILY]...             the ids of a release's AMIs, for gpu-amis.yml
# ami-ids.sh proved IDS OUTCOMES ROW:ARCH:FAMILY... has each of those very AMIs answered?
#
# An AMI's name can be given up and given to another image; its id can't, and neither can the
# snapshot behind it be changed. So the workflow looks the names up once, at its start. What it
# starts, what has to prove itself, and what public-amis.sh makes public (AMI_IDS) go by the ids.
#
# list     one line per AMI on stdout: REGION NAME AMI. In BOOT_REGION (default us-west-2), where
#          the workflow starts it, and in the other PUBLISH_REGIONS, where it has to be a copy of
#          that very AMI (AWS says which one a copy was made from). Anything else stops it
# proved   IDS is list's output, OUTCOMES the folder with what the boots wrote down, lines of
#          ROW FAMILY INSTANCE_TYPE RESULT AMI. Status 1 unless each row and family has the
#          result `answered` with the id that IDS has
. "$(dirname "$0")/config.sh"
[ $# -ge 2 ] || die "usage: ami-ids.sh list ROW:ARCH[:FAMILY]... | proved IDS OUTCOMES ROW:ARCH:FAMILY..."
WHAT=$1; shift
: "${BOOT_REGION:=us-west-2}"
: "${PUBLISH_REGIONS:=$BOOT_REGION}"
dist_names; dist_version

# name_of ROW:ARCH[:FAMILY]: NAME, as publish-aws.sh gives it; FAMILY_IS
_https=${NOOS_HTTPS:-} _port=${HTTP_PORT:-}
name_of() {
	NOOS_HTTPS=$_https HTTP_PORT=$_port
	case $1 in *:*) RAW_ARCH=${1#*:} ;; *) RAW_ARCH=arm64 ;; esac
	case $RAW_ARCH in *:*) GPU_FAMILY=${RAW_ARCH#*:} RAW_ARCH=${RAW_ARCH%%:*} ;; *) GPU_FAMILY="" ;; esac
	row "${1%%:*}"; gpu_family; raw_arch
	NAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH$GPU_SUFFIX"
}
# the one AMI of that name in a region, and what it was copied from
look() { # REGION NAME
	_l=$(aws ec2 describe-images --region "$1" --owners self --include-deprecated --filters "Name=name,Values=$2" \
	     --query 'Images[].[ImageId,SourceImageId]' --output text) || die "$1: cannot look up $2"
	[ "$(printf '%s\n' "$_l" | grep -c '^ami-')" = 1 ] || die "$1: there is not exactly one AMI named $2 ($_l)"
	ID=$(printf '%s\n' "$_l" | awk '{print $1}') FROM=$(printf '%s\n' "$_l" | awk '{print $2}')
}

case $WHAT in
list)
	need_tool aws "the AWS CLI"
	for ARG in "$@"; do
		name_of "$ARG"
		look "$BOOT_REGION" "$NAME"; HOME_ID=$ID
		printf '%s %s %s\n' "$BOOT_REGION" "$NAME" "$ID"
		for R in $PUBLISH_REGIONS; do
			[ "$R" != "$BOOT_REGION" ] || continue
			look "$R" "$NAME"
			[ "$FROM" = "$HOME_ID" ] || die "$R: $ID ($NAME) is not a copy of $HOME_ID ($FROM)"
			printf '%s %s %s\n' "$R" "$NAME" "$ID"
		done
	done ;;
proved)
	[ $# -ge 3 ] || die "usage: ami-ids.sh proved IDS OUTCOMES ROW:ARCH:FAMILY..."
	IDS=$1 OUTCOMES=$2; shift 2
	[ -s "$IDS" ] || die "no $IDS"
	for ARG in "$@"; do
		name_of "$ARG"
		ID=$(awk -v r="$BOOT_REGION" -v n="$NAME" '$1 == r && $2 == n { print $3 }' "$IDS")
		case $ID in ami-*) ;; *) die "$IDS has no id of $NAME in $BOOT_REGION" ;; esac
		cat "$OUTCOMES"/* | awk -v r="$ROW" -v f="$GPU_FAMILY" -v a="$ID" '$1 == r && $2 == f && $4 == "answered" && $5 == a { y = 1 } END { exit !y }' ||
			die "$ROW $GPU_FAMILY: $ID answered on none of its instance types: nothing made public. Without capacity: run its boot job again (the button beside the job, not \"failed jobs\"), and this one follows"
		say "$NAME: $ID answered"
	done ;;
*) die "list or proved, not $WHAT" ;;
esac

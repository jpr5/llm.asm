#!/bin/sh
# 2-cleanup.sh -- terminate the instance a run left behind (KEEP=1 or an interrupted 1-run.sh).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -f "$HERE/config.local.sh" ]; then . "$HERE/config.local.sh"
elif [ -f "$HERE/../quality/config.local.sh" ]; then . "$HERE/../quality/config.local.sh"
elif [ -f "$HERE/../baremetal/config.local.sh" ]; then . "$HERE/../baremetal/config.local.sh"; fi
: "${AWS_PROFILE:=default}" "${AWS_REGION:=us-west-2}"
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
STATE="$HERE/.state"; RIGS="$HERE/../baremetal"
. "$RIGS/rig.sh"
ID=$(get instance)
[ -n "$ID" ] || { echo "no instance recorded"; exit 0; }
place "$AWS_PROFILE in $AWS_REGION" instance
ended "$ID" || { left "$ID"; exit 1; }
del instance
echo "terminated $ID"

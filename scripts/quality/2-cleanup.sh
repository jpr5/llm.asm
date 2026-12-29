#!/bin/sh
# 2-cleanup.sh [--s3] -- terminate the instance of the last run if it is
# still recorded (1-run.sh was interrupted, or KEEP=1). With --s3 also delete
# what the last run wrote to S3 (s3://$BUCKET/$QPREFIX/<run>/: source
# archive, log, results); the model files are never touched. Safe to run twice.
. "$(dirname "$0")/config.sh"
ID=$(get instance)
if [ -n "$ID" ]; then
	ended "$ID" || { left "$ID"; exit 1; }
	T0=$(get instance-started)
	echo "terminated $ID${T0:+ (launched about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes ago)}"
	del instance
	del instance-started
else
	echo "no instance recorded"
fi
RUN=$(get run)
[ -n "$RUN" ] || exit 0
if [ "${1:-}" = --s3 ]; then
	aws s3 rm --recursive --only-show-errors "$S3/$RUN/"
	del run
	echo "deleted $S3/$RUN/"
else
	echo "left in S3: $S3/$RUN/ (--s3 deletes it); local copy: $OUT/$RUN/"
fi

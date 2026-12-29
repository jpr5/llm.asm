#!/bin/sh
# 6-cleanup.sh [--keep-ami] -- terminate the instance (and a leftover helper),
# deregister the AMI, delete its snapshot, a leftover volume and the security
# group: what is written down in .state/, and nothing else. What AWS doesn't say
# is gone stays written down. Safe to run twice; reports the instance's running time.
. "$(dirname "$0")/config.sh"
KEEP=${1:-}

for k in instance helper linux-instance linux-bake; do
	ID=$(get "$k")
	[ -n "$ID" ] || continue
	if ended "$ID"; then
		del "$k"
		echo "terminated $ID"
	else left "$ID"; fi
done
T0=$(get instance-started)
if [ -n "$T0" ] && [ -z "$(get instance)" ]; then
	echo "test instance ran about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes"
	del instance-started
	del ip
fi
VOL=$(get volume)
if [ -n "$VOL" ]; then
	if removed ec2 delete-volume --volume-id "$VOL"; then del volume; echo "deleted $VOL"; else left "$VOL"; fi
fi
SG=$(get sg)
if [ -n "$SG" ]; then
	# an instance that has only just terminated still holds the group
	i=0
	until removed ec2 delete-security-group --group-id "$SG"; do
		i=$((i + 1)); [ "$i" -le "${SG_TRIES:-18}" ] || break
		sleep 10
	done
	if [ "$i" -le "${SG_TRIES:-18}" ]; then del sg; echo "deleted $SG"; else left "$SG"; fi
fi
if [ "$KEEP" = --keep-ami ]; then
	echo "kept AMI $(get ami)"
	exit $LEFT
fi
drop_linux_ami
AMI=$(get ami)
if [ -n "$AMI" ]; then
	if removed ec2 deregister-image --image-id "$AMI"; then del ami; echo "deregistered $AMI"; else left "$AMI"; fi
fi
SNAP=$(get snapshot)
if [ -n "$SNAP" ]; then
	if removed ec2 delete-snapshot --snapshot-id "$SNAP"; then del snapshot; echo "deleted $SNAP"; else left "$SNAP"; fi
fi
echo "left in S3: $S3/$RUN/ (source, log, expected output)"
exit $LEFT

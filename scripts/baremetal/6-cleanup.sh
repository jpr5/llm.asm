#!/bin/sh
# 6-cleanup.sh [--keep-ami] -- terminate the instance (and a leftover helper),
# deregister the AMI, delete its snapshot, a leftover volume and the security
# group: what is written down in .state/, and nothing else. What AWS doesn't say
# is gone stays written down. Safe to run twice; reports the instance's running time.
. "$(dirname "$0")/config.sh"
KEEP=${1:-}

LEFT=0
left() { echo "NOT deleted, or AWS does not say so: $1 (run this script again)" >&2; LEFT=1; }

for k in instance helper linux-instance linux-bake; do
	ID=$(get "$k")
	[ -n "$ID" ] || continue
	if removed ec2 terminate-instances --instance-ids "$ID"; then
		aws ec2 wait instance-terminated --instance-ids "$ID" 2>/dev/null || true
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
LAMI=$(get linux-ami)
if [ -n "$LAMI" ]; then
	# its snapshots are written down before it goes: after that nothing says which they were
	if [ -z "$(get linux-snapshots)" ]; then
		SNAPS=$(aws ec2 describe-images --image-ids "$LAMI" \
		        --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text 2>/dev/null | tr '\t' ' ') || SNAPS=""
		case $SNAPS in snap-*) put linux-snapshots "$SNAPS" ;; esac
	fi
	if removed ec2 deregister-image --image-id "$LAMI"; then del linux-ami; echo "deregistered $LAMI"; else left "$LAMI"; fi
fi
if [ -z "$(get linux-ami)" ] && [ -n "$(get linux-snapshots)" ]; then
	REST=""
	for s in $(get linux-snapshots); do
		if removed ec2 delete-snapshot --snapshot-id "$s"; then echo "deleted $s"; else left "$s"; REST="$REST $s"; fi
	done
	if [ -n "$REST" ]; then put linux-snapshots "$REST"; else del linux-snapshots; fi
fi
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

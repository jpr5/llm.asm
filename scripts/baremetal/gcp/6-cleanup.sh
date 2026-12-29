#!/bin/sh
# 6-cleanup.sh [--keep-image] [--keep-bucket] -- delete what this run of the rig
# made: the test instance, a leftover helper or facts instance, an open IAP
# tunnel, the firewall rule, the image, the run's objects, the model if this run
# uploaded it, and the bucket if this run created it and nobody else has put
# anything in it. Only names that are written down in .state/, which have the run's
# own number in them: another run's are left, and those that are written down stay so until
# Google Cloud says that they are gone. Safe to run twice.
#   --keep-image    keep image, bucket and run id for another 3-launch.sh
#   --keep-bucket   keep the bucket (with the model in it) for the next run
. "$(dirname "$0")/config.sh"
KEEP_IMAGE=0
KEEP_BUCKET=0
for a in "$@"; do
	case "$a" in
	--keep-image) KEEP_IMAGE=1; KEEP_BUCKET=1 ;;
	--keep-bucket) KEEP_BUCKET=1 ;;
	*) echo "usage: 6-cleanup.sh [--keep-image] [--keep-bucket]" >&2; exit 2 ;;
	esac
done

tunnel_close

LEFT=0
for k in instance helper facts; do
	N=$(get "$k")
	[ -n "$N" ] || continue
	if gcloud compute instances delete "$N" --zone "$ZONE" >/dev/null 2>&1; then echo "deleted instance $N"; fi
	if gone instance "$N" --zone "$ZONE"; then del "$k"; else echo "NOT deleted, or Google Cloud does not say so: instance $N in $ZONE (run this script again)" >&2; LEFT=1; fi
done
T0=$(get instance-started)
if [ -n "$T0" ] && [ -z "$(get instance)" ]; then
	echo "test instance existed about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes"
	del instance-started
	del ip
fi

FW=$(get firewall)
if [ -n "$FW" ]; then
	gcloud compute firewall-rules delete "$FW" >/dev/null 2>&1 && echo "deleted firewall rule $FW"
	if gone firewall "$FW"; then del firewall; else echo "NOT deleted, or Google Cloud does not say so: firewall rule $FW (run this script again)" >&2; LEFT=1; fi
fi

if [ "$KEEP_IMAGE" = 1 ]; then
	echo "kept image $(get image), gs://$BUCKET and run $RUN"
	exit $LEFT
fi
IMG=$(get image)
if [ -n "$IMG" ]; then
	gcloud compute images delete "$IMG" >/dev/null 2>&1 && echo "deleted image $IMG"
	if gone image "$IMG"; then del image; else echo "NOT deleted, or Google Cloud does not say so: image $IMG (run this script again)" >&2; LEFT=1; fi
fi
[ "$LEFT" = 0 ] || exit 1      # (the run's number stays written down with them)

if [ -n "$RUN" ] && exists bucket "$BUCKET"; then
	gcloud storage rm -r "$GS/" >/dev/null 2>&1 && echo "deleted $GS/"
fi
if [ "$KEEP_BUCKET" = 1 ]; then
	exists bucket "$BUCKET" && echo "kept gs://$BUCKET (the model and the helper's service account binding stay)"
elif [ "$(get bucket-created)" = "$BUCKET" ]; then
	M=$(get model-uploaded)
	[ -z "$M" ] || { gcloud storage rm "gs://$BUCKET/$M" >/dev/null 2>&1 && echo "deleted gs://$BUCKET/$M"; }
	# (without -r: a bucket with anything of somebody else's in it stays)
	gcloud storage buckets delete "gs://$BUCKET" >/dev/null 2>&1 && echo "deleted bucket gs://$BUCKET"
	if gone bucket "$BUCKET"; then del bucket-created; del model-object; del model-sha256; del model-uploaded
	else echo "NOT deleted: gs://$BUCKET, which has other things in it, or Google Cloud does not say so" >&2; fi
elif exists bucket "$BUCKET"; then
	echo "left alone: gs://$BUCKET was not created by this rig (model under in/)"
fi
del run
del token
del https
del model-name
echo "local results stay in $OUT/"

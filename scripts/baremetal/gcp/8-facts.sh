#!/bin/sh
# 8-facts.sh [TYPE] -- what an Arm Linux instance of this cloud shows of its
# hardware: a stock Debian arm64 instance of TYPE (default c4a-standard-1)
# with no external address and no service account prints, on its serial
# console, its ACPI tables (SPCR: the console; DSDT: where the stop signal
# comes from), the gVNIC function's configuration space and the kernel's gve
# lines (the queue format Linux chose), then powers off. The output goes to
# out/facts-TYPE.txt, the tables to out/facts-TYPE/; the instance is deleted.
# Independent of the run: needs no image and no bucket.
. "$(dirname "$0")/config.sh"
TYPE=${1:-c4a-standard-1}
case $TYPE in *[!a-z0-9-]*) echo "no machine type: $TYPE" >&2; exit 1 ;; esac
[ -z "$(get facts)" ] || { echo "instance $(get facts) of an earlier run is written down: ./6-cleanup.sh first" >&2; exit 1; }
INST="llm-asm-bm-facts-$TYPE-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"      # another run's has another name
F="$OUT/facts-$TYPE.txt"

put facts "$INST"
gcloud compute instances create "$INST" --zone "$ZONE" --machine-type "$TYPE" \
	--image-family "$HELPER_IMAGE_FAMILY" --image-project "$HELPER_IMAGE_PROJECT" \
	--boot-disk-size 10GB --boot-disk-type "$(disk_type "$TYPE")" \
	--network-interface "network=$NETWORK,nic-type=GVNIC,no-address" \
	--no-service-account --no-scopes \
	--metadata-from-file "startup-script=$HERE/facts-startup.sh" \
	--labels rig=llm-asm-baremetal --max-run-duration=1800s --instance-termination-action=DELETE
i=0
while :; do
	gcloud compute instances get-serial-port-output "$INST" --zone "$ZONE" --port 1 > "$F.new" 2>/dev/null || true
	[ -s "$F.new" ] && mv "$F.new" "$F"
	if [ -f "$F" ] && grep -aq '==== llm-asm facts end' "$F"; then break; fi
	i=$((i + 1))
	if [ "$i" -gt 60 ]; then echo "no facts on the console after 10 minutes: see $F (the instance is deleted all the same)" >&2; break; fi
	sleep 10
done
rm -f "$F.new"
gcloud compute instances delete "$INST" --zone "$ZONE" && del facts

[ -f "$F" ] || exit 1
mkdir -p "$OUT/facts-$TYPE"
python3 "$RIGS/rig.py" tables "$F" "$OUT/facts-$TYPE"
echo "---- $F"
sed -n '/==== llm-asm facts start/,/== ACPI tables/p' "$F" | grep -a -i -e 'machine-types' -e spcr -e 'queue format' -e gve -e 'power button' -e ttyS -e ttyAMA -e 0x1ae0 |
	head -n 30 | LC_ALL=C tr -d '\000-\010\013-\037\177'

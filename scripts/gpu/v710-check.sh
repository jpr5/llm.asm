#!/bin/sh
# v710-check.sh RUN COMMIT -- the Radeon PRO V710's container on a real card,
# before the release's tag (docs/DISTRIBUTION.md, "Before the tag"): one Azure
# Standard_NV24ads_V710_v5 for about 20 minutes, then everything is deleted.
#   RUN      a run of gpu-container.yml or release.yml on COMMIT: the image it
#            built and checked is the one that runs here (its artifact
#            image-kit-gpu-amd-v710-ROW, image_kit.py; the model comes from its
#            pinned source). Or a kit file
#   COMMIT   the release's commit, all 40 digits: the image has to be of it
# Without GO=yes it checks what it can without a machine, prints the plan and
# stops: nothing is created.
#   SUBSCRIPTION   the Azure subscription that pays (required)
#   GH_REPO        OWNER/NAME on GitHub (required)
#   LOCATION       default westus
#   TRIES          machines at most, one after the other (default 4): a host
#                  may refuse AMD's firmware (docs/GPU-AMD.md); the first
#                  minute of each machine finds that out
#   MINUTES        from the first machine's start to the deletion's (default 23)
#   PRICE, CAP     dollars an hour (default 2.60), and dollars at most (default
#                  1.20): more minutes than CAP pays for are refused
#   LOG            what the machine said goes here too (default: the screen alone)
# The deadline holds three times: here, in a process of its own on this
# computer, and on the machine, whose identity may delete the resource group
# and nothing else. Port 22 is open to this computer's address alone, with a key
# made for the run; the machine's own key is made here too, and ssh takes no
# other. Needs az (signed in), gh, ssh and python3.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
die() { echo "v710-check.sh: $*" >&2; exit 1; }
say() { echo "$(date '+%-I:%M:%S %p') $*"; }
[ $# -eq 2 ] || { sed -n '2,31p' "$0"; exit 2; }
RUN=$1 COMMIT=$2
: "${SUBSCRIPTION:?the Azure subscription id}" "${GH_REPO:?OWNER/NAME on GitHub}" "${LOCATION:=westus}" "${TRIES:=4}" "${MINUTES:=23}" "${PRICE:=2.60}" "${CAP:=1.20}" "${LOG:=/dev/null}"
case $COMMIT in *[!0-9a-f]*) die "COMMIT is 40 hex digits" ;; esac
[ ${#COMMIT} -eq 40 ] || die "COMMIT is 40 hex digits"
SIZE=Standard_NV24ads_V710_v5
ROW=qwen3-4b-q4_k_m
for t in az gh ssh ssh-keygen curl tar python3; do command -v "$t" > /dev/null || die "$t is needed"; done
az_() { az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }
D=$(mktemp -d "${TMPDIR:-/tmp}/v710-check.XXXXXX")
RG='' BACKSTOP='' MADE='' BILLED=0 T0=''

billed() { # closes the machine that runs now
	[ -n "$MADE" ] || return 0
	BILLED=$((BILLED + $(date +%s) - MADE)); MADE=
}
finish() {
	rc=$?
	trap '' INT TERM
	set +e
	if [ -n "$RG" ]; then
		say "deleting $RG and everything in it"
		for _ in 1 2 3; do
			az_ group delete -n "$RG" --yes
			LEFT=$(az_ group exists -n "$RG")
			[ "$LEFT" = false ] && break
			sleep 10
		done
		billed
		if [ "$LEFT" = false ]; then
			[ -z "$BACKSTOP" ] || kill "$BACKSTOP" 2>/dev/null
			say "gone: the resource group, its machines, network and identity"
		else
			say "NOT CONFIRMED GONE: $RG ($LEFT). The backstop (process $BACKSTOP) and the machine's own timer still delete it"; rc=1
		fi
		N=$(az_ vm list --query "[?hardwareProfile.vmSize=='$SIZE'].id" -o tsv)
		[ -z "$N" ] || { say "machines of this size still in the subscription: $N"; rc=1; }
		python3 -c 'import sys; print("machine time %.1f min, about $%.2f" % (int(sys.argv[1]) / 60, int(sys.argv[1]) / 3600 * float(sys.argv[2]) + 0.03))' "$BILLED" "$PRICE"
	fi
	rm -rf "$D"
	exit $rc
}
trap finish EXIT
trap 'exit 130' INT TERM

# ---- before anything costs money
if [ -f "$RUN" ]; then cp "$RUN" "$D/kit.tgz"; else
	mkdir "$D/dl"
	# the labels say what the image says of itself; the run is what GitHub says of it
	case $RUN in ''|*[!0-9]*) die "RUN is the number of a run, or a kit file" ;; esac
	OF=$(gh api "repos/$GH_REPO/actions/runs/$RUN" --jq '[.head_sha, (.path | split("@")[0]), (.head_repository.id == .repository.id)] | map(tostring) | join(" ")') || die "cannot read run $RUN"
	case $OF in
	"$COMMIT .github/workflows/gpu-container.yml true"|"$COMMIT .github/workflows/release.yml true") ;;
	*) die "run $RUN is not one of gpu-container.yml or release.yml on $COMMIT in $GH_REPO: $OF" ;;
	esac
	gh run download "$RUN" -R "$GH_REPO" -n "image-kit-gpu-amd-v710-$ROW" -D "$D/dl" || die "run $RUN has no kit of the V710's image"
	mv "$D/dl/kit.tgz" "$D/kit.tgz"
fi
python3 "$top/scripts/gpu/image_kit.py" about "$D/kit.tgz" > "$D/about.json"
(cd "$top/server" && GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -o "$D/tie" ./cmd/tie) || die "tie does not build here (Go)"
python3 - "$D/about.json" "$COMMIT" "$top/scripts/dist/pins/$ROW.tsv" "$D/url" <<'PY' || die "not the image to check"
import json, sys
a, commit = json.load(open(sys.argv[1])), sys.argv[2]
l = a["labels"]
pin = next(x.rstrip("\n").split("\t") for x in open(sys.argv[3]) if x.strip() and not x.startswith("#"))
bad = []
if l.get("org.opencontainers.image.revision") != commit:
    bad.append("the image is of commit %s, not %s" % (l.get("org.opencontainers.image.revision"), commit))
if l.get("io.github.jpr5.tie.gpu-family") != "amd-v710":
    bad.append("the image is for %s" % l.get("io.github.jpr5.tie.gpu-family"))
if a["model"]["sha256"] != pin[3]:
    bad.append("its model is not the pinned file")
print("\n".join(bad), end="\n" if bad else "")
open(sys.argv[4], "w").write("https://huggingface.co/%s/resolve/%s/%s" % (pin[0], pin[1], pin[2]))
print("image     %s, %s\nengine    tie-gpu sha256 %s" % (a["image"], l.get("org.opencontainers.image.ref.name"), l.get("io.github.jpr5.tie.program-sha256")))
sys.exit(1 if bad else 0)
PY
URL=$(cat "$D/url")
az_ account show --query '{subscription:name}' -o tsv > "$D/account" || die "az is not signed in to $SUBSCRIPTION"
USED=$(az_ vm list-usage -l "$LOCATION" --query "[?contains(name.value, 'V710')].[currentValue, limit]" -o tsv)
[ -n "$USED" ] || die "no V710 quota in $LOCATION"
echo "$USED" | awk '$1 + 24 <= $2 { ok = 1 } END { exit !ok }' || die "V710 quota in $LOCATION: used and limit $USED, 24 needed"
MYIP=$(curl -fsS --retry 5 --retry-all-errors https://checkip.amazonaws.com)
case $MYIP in *[!0-9.]*|'') die "this computer's public address: '$MYIP'" ;; esac
echo "account   $(cat "$D/account"), $LOCATION, $SIZE; V710 quota used and limit: $(echo "$USED" | tr '\t\n' '/ ')"
python3 -c 'import sys
m, p, cap = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[4])
most = (m + 3) / 60 * p + 0.03
print("plan      at most %s machines, one at a time, deleted from minute %d on: about $%.2f at most, with 3 minutes for the deletion; cap $%.2f" % (sys.argv[3], m, most, cap))
sys.exit(most > cap)' "$MINUTES" "$PRICE" "$TRIES" "$CAP" || die "more than the cap: fewer MINUTES"
[ "${GO:-}" = yes ] || { echo "GO=yes starts it.  Nothing was created."; exit 0; }

# ---- what costs nothing or cents
NAME=tie-v710-check-$(date +%Y%m%d%H%M%S)-$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')      # no other run has it
# ("az group create" takes a group that is there for its own; from here on the group is deleted at the end)
[ "$(az_ group exists -n "$NAME")" = false ] || die "Azure does not say that $NAME is free"
RG=$NAME
say "resource group $RG"
az_ group create -n "$RG" -l "$LOCATION" --tags purpose=v710-check -o none
ssh-keygen -q -t rsa -b 3072 -N '' -f "$D/key"
ssh-keygen -q -t ed25519 -N '' -C '' -f "$D/host"
az_ network nsg create -g "$RG" -n nsg -o none
az_ network nsg rule create -g "$RG" --nsg-name nsg -n ssh --priority 1000 --access Allow --protocol Tcp --source-address-prefixes "$MYIP/32" --destination-port-ranges 22 -o none
az_ network vnet create -g "$RG" -n vnet --address-prefixes 10.0.0.0/24 --subnet-name s --subnet-prefixes 10.0.0.0/25 -o none
az_ network public-ip create -g "$RG" -n ip --sku Standard -o none
az_ network nic create -g "$RG" -n nic --vnet-name vnet --subnet s --network-security-group nsg --public-ip-address ip -o none
IP=$(az_ network public-ip show -g "$RG" -n ip --query ipAddress -o tsv)
echo "$IP $(cat "$D/host.pub")" > "$D/known"
az_ identity create -g "$RG" -n selfdelete -o none
WHO=$(az_ identity show -g "$RG" -n selfdelete --query principalId -o tsv)
ID=$(az_ identity show -g "$RG" -n selfdelete --query id -o tsv)
CLIENT=$(az_ identity show -g "$RG" -n selfdelete --query clientId -o tsv)
SCOPE=/subscriptions/$SUBSCRIPTION/resourceGroups/$RG
for n in 1 2 3 4 5 6; do
	az_ role assignment create --assignee-object-id "$WHO" --assignee-principal-type ServicePrincipal --role Contributor --scope "$SCOPE" -o none 2> "$D/role" && break
	[ "$n" -lt 6 ] || { cat "$D/role"; die "no role for the machine's own deadline"; }
	sleep 10
done

# ---- the deadline
T0=$(date +%s)
END=$((T0 + MINUTES * 60))
WORK=$((END - 60))                      # nothing new starts after this
nohup python3 -c 'import subprocess, sys, time
time.sleep(float(sys.argv[1]))
while subprocess.run(["az", "group", "delete", "-n", sys.argv[2], "--subscription", sys.argv[3], "--yes"]).returncode:
    time.sleep(20)' $((MINUTES * 60 + 60)) "$RG" "$SUBSCRIPTION" > /dev/null 2>&1 &
BACKSTOP=$!
say "the deadline is $(python3 -c 'import sys, time; print(time.strftime("%-I:%M:%S %p", time.localtime(int(sys.argv[1]))))' "$END"); backstop process $BACKSTOP"
cat > "$D/boot.sh" <<BOOT
#!/bin/sh
# the machine's own key, before anything else: until it is there nobody here talks to the machine
umask 077
cat > /etc/ssh/ssh_host_ed25519_key <<'K'
$(cat "$D/host")
K
umask 022
echo '$(cat "$D/host.pub")' > /etc/ssh/ssh_host_ed25519_key.pub
systemctl restart ssh
cat > /root/end.sh <<'E'
while :; do
	T=\$(curl -s -H Metadata:true 'http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=https%3A%2F%2Fmanagement.azure.com%2F&client_id=$CLIENT' | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
	printf 'header = "Authorization: Bearer %s"\n' "\$T" | curl -s -K - -X DELETE 'https://management.azure.com$SCOPE?api-version=2021-04-01'
	sleep 30
done
E
S=\$(($END + 90 - \$(date +%s))); [ "\$S" -gt 1 ] || S=1
systemd-run --on-active="\${S}s" --unit=tie-end sh /root/end.sh
mkdir -p /w && mount -t tmpfs -o size=40g tmpfs /w
chmod 0777 /w
BOOT

on() { ssh -i "$D/key" -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$D/known" -o GlobalKnownHostsFile=/dev/null -o HostKeyAlgorithms=ssh-ed25519 -o LogLevel=ERROR -o ConnectTimeout=5 -o ServerAliveInterval=10 "tie@$IP" "$@"; }
N=0
while :; do
	N=$((N + 1))
	[ "$N" -le "$TRIES" ] || die "$TRIES hosts tried, none took the firmware"
	[ $(($(date +%s) + 600)) -lt "$WORK" ] || die "less than 10 minutes left: no new machine"
	say "machine $N"
	MADE=$(date +%s)
	az_ vm create -g "$RG" -n "v$N" -l "$LOCATION" --size "$SIZE" --image Canonical:ubuntu-24_04-lts:server:latest --security-type Standard \
		--nics nic --os-disk-delete-option Delete --assign-identity "$ID" --admin-username tie --ssh-key-values "$D/key.pub" \
		--custom-data "$D/boot.sh" --no-wait -o none
	until on 'test -w /w' 2> /dev/null; do
		[ $(($(date +%s) - MADE)) -lt 300 ] || die "machine $N does not answer: $(az_ vm get-instance-view -g "$RG" -n "v$N" --query 'instanceView.statuses[].displayStatus' -o tsv | tr '\n' ' ')"
		sleep 3
	done
	say "it answers after $(($(date +%s) - MADE)) s"
	tar -cf - -C "$D" kit.tgz tie -C "$top/scripts/gpu" image_kit.py v710-card.sh v710-host.sh | on 'tar -xmf - -C /w'
	on "sudo systemd-run --quiet --unit=tie-setup sh /w/v710-card.sh setup '$URL'"
	on 'sudo sh /w/v710-card.sh probe' > "$D/probe" 2>&1 || true
	tee -a "$LOG" < "$D/probe"
	SAID=$(tail -1 "$D/probe")
	say "machine $N: $SAID, $(($(date +%s) - MADE)) s after the call that made it"
	case $SAID in
	TAKEN) break ;;
	REFUSED) az_ vm delete -g "$RG" -n "v$N" --yes -o none; billed ;;
	*) die "the probe says neither yes nor no" ;;
	esac
done
# the run itself ends at WORK, whatever it does
on "sudo timeout $((WORK - $(date +%s))) sh /w/v710-card.sh run '$GH_REPO' '$COMMIT'" > "$D/out" 2>&1 && RC=0 || RC=$?
tee -a "$LOG" < "$D/out"
[ "$RC" = 0 ] || die "the check did not pass (exit status $RC)"
say "the check passed"

#!/usr/bin/env bash
# test_buildusb.sh -- buildusb-writeusb.sh's drive guards and its write path,
# against stand-in disks only: lsblk, findmnt, sysfs and /dev (Linux) and
# diskutil (macOS) are fakes, the "disks" are regular files in a temporary
# directory. No real disk is read or written. --image writes an image built
# before, so nothing is built here either.
#   scripts/test_buildusb.sh     (the Linux cases need Linux: GNU dd; the macOS
#                                 cases run anywhere, with a stand-in plutil
#                                 where there is none)
set -euo pipefail
top=$(cd "$(dirname "$0")/.." && pwd)
usb=$top/buildusb-writeusb.sh
tmp=$(mktemp -d "${TMPDIR:-/tmp}/buildusb-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
fail=0 n=0

# --- the stand-ins ---------------------------------------------------------
mkdir -p "$tmp/bin" "$tmp/dev" "$tmp/sys/block"
{ echo "#!$(command -v python3)"; cat; } > "$tmp/bin/fake.py" <<'PY'
import json, os, plistlib, sys
fx = os.environ["FAKE"]
tool = os.path.basename(sys.argv[0]); args = sys.argv[1:]
def load(name):
    with open(os.path.join(fx, name)) as f:
        return json.load(f)
def log(line):
    with open(os.path.join(fx, "calls.log"), "a") as f:
        f.write(line + "\n")
if tool == "lsblk":
    disks = load("disks.json")             # name -> {type, size, tran, parent, mounts, vendor, model}
    cols = args[args.index("-o") + 1].split(",")
    dev = os.path.basename(args[-1]) if args[-1].startswith("/") else None
    if cols[-1] == "MOUNTPOINTS" and cols[0] != "NAME" and os.environ.get("NO_MOUNTS"):
        sys.exit(int(os.environ["NO_MOUNTS"]))   # it can't say what is mounted (0: says nothing, and that all is well)
    if cols[-1] == "SERIAL" and os.path.exists(os.path.join(fx, "swapped")):
        os.rename(os.path.join(fx, "swapped"), os.path.join(fx, "swapped-now"))      # another stick from the next time on
    elif cols[-1] == "SERIAL" and os.path.exists(os.path.join(fx, "swapped-now")):
        disks[dev]["model"] = "Other"
    flags = "".join(a[1:] for a in args if a.startswith("-") and a != "-o")
    if dev is not None and dev not in disks:
        sys.exit(0 if "s" in flags else 32)   # -s: a real device of this host (its swap), not one of ours
    def row(n):
        d = disks[n]
        v = {"NAME": n, "KNAME": n, "TYPE": d["type"], "SIZE": str(d["size"]) if "b" in flags else "%dG" % (d["size"] >> 30),
             "TRAN": d.get("tran", ""), "VENDOR": d.get("vendor", "Fake"), "MODEL": d.get("model", "Disk"),
             "SERIAL": "S" + n, "FSTYPE": d.get("fstype", ""), "LABEL": "", "MOUNTPOINTS": " ".join(d.get("mounts", []))}
        return " ".join(v[c] for c in cols)
    if dev is None:                        # every disk
        names = [n for n in disks if disks[n]["type"] == "disk"]
    elif "s" in flags:                     # the device and its ancestors
        names, n = [], dev
        while n:
            names.append(n); n = disks[n].get("parent")
    elif "d" in flags:                     # the device alone
        names = [dev]
    else:                                  # the device and its partitions
        names = [dev] + [n for n in disks if disks[n].get("parent") == dev]
    for n in names:
        print(row(n))
elif tool == "umount":                     # umount --all-targets DEV: the partition is no longer mounted
    log("umount " + " ".join(args))
    disks = load("disks.json")
    disks[os.path.basename(args[-1])]["mounts"] = []
    with open(os.path.join(fx, "disks.json"), "w") as f:
        json.dump(disks, f)
elif tool == "findmnt":
    src = load("mounts.json").get(args[-1])
    if src is None:
        sys.exit(1)
    print(src)
elif tool == "diskutil":
    disks = load("macdisks.json")         # id -> info dict ("/" too)
    if args[:2] == ["list", "-plist"]:
        ext = [d for d, i in disks.items() if d != "/" and i.get("WholeDisk") and not i.get("Internal")]
        sys.stdout.buffer.write(plistlib.dumps({"WholeDisks": sorted(ext)}))
    elif args[:2] == ["info", "-plist"]:
        d = args[2] if args[2] == "/" else os.path.basename(args[2])
        if d not in disks:
            sys.exit(1)
        sys.stdout.buffer.write(plistlib.dumps(disks[d]))
    elif args[0] == "list":
        print("/dev/%s (external, physical):" % os.path.basename(args[1]))
    elif args[0] in ("unmountDisk", "eject"):
        log("diskutil %s %s" % (args[0], args[1]))
        print("%s of %s successful" % (args[0], args[1]))
    else:
        sys.exit(2)
elif tool == "plutil":                     # plutil -extract KEYPATH raw -o - -
    v = plistlib.loads(sys.stdin.buffer.read())
    try:
        for k in args[1].split("."):
            v = v[int(k)] if isinstance(v, list) else v[k]
    except (KeyError, IndexError, ValueError):
        sys.exit(1)
    print(("true" if v else "false") if isinstance(v, bool) else v)
PY
for t in lsblk findmnt diskutil umount; do ln -s fake.py "$tmp/bin/$t"; done
command -v plutil >/dev/null 2>&1 || ln -s fake.py "$tmp/bin/plutil"
printf '#!/bin/sh\nexec "$@"\n' > "$tmp/bin/sudo"
chmod +x "$tmp/bin/"*
export FAKE=$tmp PATH="$tmp/bin:$PATH" USB_DEV_DIR=$tmp/dev USB_SYS_BLOCK=$tmp/sys/block

img=$tmp/tie-os-test.img
head -c $((2 << 20)) /dev/urandom > "$img"
G=$((1 << 30))

# run NAME EXPECT_RC PATTERN INPUT ARGS...: buildusb-writeusb.sh with INPUT on stdin
run() {
	local name=$1 want=$2 pat=$3 input=$4 rc=0
	shift 4
	n=$((n + 1))
	printf '%s\n' "$input" | "$usb" "$@" > "$tmp/out" 2>&1 || rc=$?
	if { [ "$want" = 0 ] && [ $rc -eq 0 ]; } || { [ "$want" != 0 ] && [ $rc -ne 0 ]; }; then
		if grep -q -- "$pat" "$tmp/out"; then echo "PASS $name"; return; fi
	fi
	echo "FAIL $name (rc $rc, wanted ${want/1/non-zero}, pattern '$pat'):"; sed 's/^/    /' "$tmp/out"; fail=1
}
blank() { rm -f "$tmp/dev/$1"; head -c $((4 << 20)) /dev/zero > "$tmp/dev/$1"; }
written() { cmp -s "$img" <(head -c "$(wc -c < "$img")" "$tmp/dev/$1"); }

# --- Linux -------------------------------------------------------------------
if [ "$(uname -s)" = Linux ]; then
	export USB_OS=Linux
	cat > "$tmp/disks.json" <<EOF
{"sda": {"type": "disk", "size": $((500 * G)), "tran": "sata"},
 "sda1": {"type": "part", "size": $G, "parent": "sda", "mounts": ["/boot/efi"]},
 "sda2": {"type": "part", "size": $((499 * G)), "parent": "sda", "mounts": ["/"]},
 "sdb": {"type": "disk", "size": $((32 * G)), "tran": "usb"},
 "sdb1": {"type": "part", "size": $((32 * G)), "parent": "sdb", "mounts": ["/media/u/STICK"]},
 "sdc": {"type": "disk", "size": $((128 * G)), "tran": "usb"},
 "sdd": {"type": "disk", "size": $((16 * G)), "tran": "usb"},
 "sde": {"type": "disk", "size": $((8 * G)), "tran": "usb"},
 "sde1": {"type": "part", "size": $((8 * G)), "parent": "sde", "mounts": ["/home"]},
 "sdf": {"type": "disk", "size": 1048576, "tran": "usb"}}
EOF
	echo '{"/": "/dev/sda2", "/boot": "/dev/sda2", "/boot/efi": "/dev/sda1", "/home": "/dev/sde1"}' > "$tmp/mounts.json"
	for d in sda sda1 sda2 sdb sdb1 sdc sdd sde sde1 sdf; do blank $d; done
	for d in sda:ata1/host0 sdb:usb2/2-1 sdc:usb2/2-2 sdd:ata2/host1 sde:usb3/3-1 sdf:usb3/3-2; do
		mkdir -p "$tmp/sys/devices/pci0000:00/${d#*:}/block/${d%%:*}"
		ln -s "../devices/pci0000:00/${d#*:}/block/${d%%:*}" "$tmp/sys/block/${d%%:*}"
	done
	run linux-list 0 'sdb ' '' --list
	if grep -qE '^  (sda|sdc) ' "$tmp/out"; then echo "FAIL linux-list offers sda or sdc"; fail=1; fi
	run linux-internal 1 'not a USB disk' '' --image "$img" sda --yes
	run linux-over-64g 1 'over 64 GB limit' '' --image "$img" sdc --yes
	run linux-partition 1 'not a whole disk' '' --image "$img" sdb1 --yes
	run linux-not-usb-bus 1 'not on a USB bus' '' --image "$img" sdd --yes
	run linux-system-disk 1 'holds the running system' '' --image "$img" sde --yes
	run linux-too-small 1 'larger than' '' --image "$img" sdf --yes
	run linux-bad-name 1 'not a drive name' '' --image "$img" ../sda --yes
	run linux-several 1 'found 4 USB drives' '' --image "$img" --yes
	run linux-not-confirmed 1 'not confirmed; nothing written' 'sdc' --image "$img" sdb
	if written sdb; then echo "FAIL linux-not-confirmed wrote sdb"; fail=1; fi
	for rc in 42 0; do
		NO_MOUNTS=$rc run linux-mounts-unknown-$rc 1 'could not find out what is mounted' 'sdb' --image "$img" sdb
		if written sdb; then echo "FAIL linux-mounts-unknown-$rc wrote sdb"; fail=1; fi
	done
	touch "$tmp/swapped"
	run linux-swapped 1 'is another drive now; nothing written' 'sdb' --image "$img" sdb
	if written sdb; then echo "FAIL linux-swapped wrote sdb"; fail=1; fi
	rm -f "$tmp/swapped-now"
	python3 - "$tmp/disks.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d["sdb1"]["mounts"] = ["/media/u/STICK"]; json.dump(d, open(sys.argv[1], "w"))
PY
	: > "$tmp/calls.log"
	run linux-write 0 'Done: .*/sdb holds' 'sdb' --image "$img" /dev/sdb
	written sdb && grep -q "umount --all-targets $tmp/dev/sdb1" "$tmp/calls.log" && echo "PASS linux-write wrote sdb, unmounted sdb1" ||
		{ echo "FAIL linux-write: sdb not the image or sdb1 not unmounted"; fail=1; }
	for d in sda sdc sdd sde sdf; do cmp -s "$tmp/dev/$d" <(head -c $((4 << 20)) /dev/zero) || { echo "FAIL $d was written"; fail=1; }; done
	# one USB disk plugged in: taken without naming it
	echo "{\"sda\": {\"type\": \"disk\", \"size\": $((500 * G)), \"tran\": \"sata\"}, \"sda2\": {\"type\": \"part\", \"size\": $G, \"parent\": \"sda\"}, \"sdb\": {\"type\": \"disk\", \"size\": $((32 * G)), \"tran\": \"usb\"}}" > "$tmp/disks.json"
	blank sdb
	run linux-only-one 0 'Done: .*/sdb holds' '' --image "$img" --yes
	written sdb || { echo "FAIL linux-only-one: sdb is not the image"; fail=1; }
	unset USB_OS
fi

# --- macOS -------------------------------------------------------------------
export USB_OS=Darwin
cat > "$tmp/macdisks.json" <<EOF
{"/": {"ParentWholeDisk": "disk3"},
 "disk0": {"WholeDisk": true, "Internal": true, "BusProtocol": "Apple Fabric", "Size": $((1000 * G)), "VirtualOrPhysical": "Physical"},
 "disk0s2": {"WholeDisk": false, "ParentWholeDisk": "disk0"},
 "disk3": {"WholeDisk": true, "Internal": true, "BusProtocol": "Apple Fabric", "Size": $((1000 * G)), "VirtualOrPhysical": "Virtual",
           "APFSPhysicalStores": [{"APFSPhysicalStore": "disk0s2"}, {"APFSPhysicalStore": "disk7s2"}]},
 "disk4": {"WholeDisk": true, "Internal": false, "BusProtocol": "USB", "Size": $((32 * G)), "VirtualOrPhysical": "Physical", "MediaName": "Fake Stick"},
 "disk4s1": {"WholeDisk": false, "Internal": false, "BusProtocol": "USB", "Size": $((32 * G)), "ParentWholeDisk": "disk4"},
 "disk5": {"WholeDisk": true, "Internal": false, "BusProtocol": "USB", "Size": $((128 * G)), "VirtualOrPhysical": "Physical"},
 "disk6": {"WholeDisk": true, "Internal": false, "BusProtocol": "Thunderbolt", "Size": $((16 * G)), "VirtualOrPhysical": "Physical"},
 "disk7": {"WholeDisk": true, "Internal": false, "BusProtocol": "USB", "Size": $((60 * G)), "VirtualOrPhysical": "Physical"},
 "disk7s2": {"WholeDisk": false, "ParentWholeDisk": "disk7"},
 "disk9": {"WholeDisk": true, "Internal": false, "BusProtocol": "USB", "Size": $((16 * G)), "VirtualOrPhysical": "Virtual"}}
EOF
for d in disk0 disk0s2 disk3 disk4 rdisk4 disk4s1 disk5 disk6 disk7 disk9; do blank $d; done
run mac-list 0 'disk4 .*Fake Stick' '' --list
if grep -qE '^  (disk0|disk3|disk5|disk6) ' "$tmp/out"; then echo "FAIL mac-list offers a disk it must not"; fail=1; fi
run mac-internal 1 'internal disk; refusing' '' --image "$img" disk0 --yes
run mac-partition 1 'not a whole disk' '' --image "$img" disk4s1 --yes
run mac-over-64g 1 'over 64 GB limit' '' --image "$img" disk5 --yes
run mac-not-usb 1 'not a USB disk' '' --image "$img" disk6 --yes
run mac-virtual 1 'virtual disk' '' --image "$img" disk9 --yes
run mac-system-disk 1 'holds the running system' '' --image "$img" disk7 --yes
run mac-several 1 'found 3 USB drives' '' --image "$img" --yes
run mac-not-confirmed 1 'not confirmed; nothing written' 'disk5' --image "$img" disk4
if written rdisk4; then echo "FAIL mac-not-confirmed wrote disk4"; fail=1; fi
: > "$tmp/calls.log"
run mac-write 0 'Done: .*/disk4 holds' 'disk4' --image "$img" /dev/disk4
written rdisk4 && grep -q "diskutil unmountDisk $tmp/dev/disk4" "$tmp/calls.log" && echo "PASS mac-write wrote the raw node, unmounted first" ||
	{ echo "FAIL mac-write: rdisk4 not the image or disk4 not unmounted"; fail=1; }
for d in disk0 disk3 disk4 disk5 disk6 disk7 disk9; do cmp -s "$tmp/dev/$d" <(head -c $((4 << 20)) /dev/zero) || { echo "FAIL $d was written"; fail=1; }; done

# --- arguments -----------------------------------------------------------------
run args-image-build-only 1 'builds one' '' --image "$img" --build-only
run args-bad-target 1 'target: os, x86' '' --target sparc m.asmbin --build-only
run args-help 0 'buildusb-writeusb.sh MODEL \[DRIVE\]' '' --help

[ $fail -eq 0 ] && echo "test_buildusb: all $n runs passed" || echo "test_buildusb: FAILED"
exit $fail

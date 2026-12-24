#!/bin/sh
# cc-image.sh STEP... -- the system image for a cloud VM with an NVIDIA GPU: a
# disk that starts one signed file and nothing else, and on which only TIE runs.
#   CLOUD=gcp   Google's G4, its GPU in confidential mode (docs/GPU-CC.md,
#               "The image for it"). The default
#   CLOUD=aws   an EC2 instance with an A10G, L4 or L40S (g5, g6, g6e) and
#               NitroTPM (docs/ATTESTATION.md, "AWS GPU instances")
#
#   lock    write the cloud's lock file anew from Ubuntu's current packages (on
#           Ubuntu 24.04): only for a new kernel or driver
#   keys    make the three Secure Boot keys in KEYS (RSA 2048, ten years). For
#           a real image do this away from the build machine, and give the
#           build machine only the six certificate files (.crt, .der)
#   build   everything but the signature: OUT/tie.unsigned.efi
#   sign    sign that file with KEYS/db.key: OUT/tie.signed.efi. With the key
#           elsewhere, take tie.unsigned.efi there, run
#             sbsign --key db.key --cert db.crt --output tie.signed.efi tie.unsigned.efi
#           and bring the result back
#   pack    the disk: OUT/NAME.img, its .sha256 and .json (what is inside, and
#           the PCR 4 and 7 to expect), and what the cloud takes: for Google
#           NAME.tar.gz, for AWS OUT/uefi-data, the keys for register-image
#
#   ENGINE=FILE     the engine's program for the image (build): for the card,
#                   build/gpu/cc/tie-gpu-cc (cc.sh); on AWS
#                   build/gpu/vfio/nvidia-linux/tie-gpu (vfio.sh nvidia-linux)
#   MODEL=FILE      a model to put into the image; without it the server gets
#                   the one that the instance's user data names (build)
#   SERVER=FILE     the server, built with -tags attest (default: built here)
#   SERVER_ENV="K=V ..."  the server's further settings, fixed in the image
#   KEYS=DIR        PK, KEK and db: .crt, .der, and .key where it is needed
#                   (default: OUT/keys)
#   OUT=DIR         default: build/gpu/cc-image
#   DEBS=DIR        where the packages are kept (default: build/gpu/cc-image-debs)
#   REVISION=...    the commit, for BUILD.JSON (default: this checkout's)
#   NAME=NAME       default: tie-g4 or tie-aws-gpu, with -test for the two
#                   settings below
#   CC_PYTHON=...   a Python with python3-virt-firmware, for AWS's uefi-data (python3)
#   GPU=none        for tests: an image that starts without a card. It gives no
#                   evidence. The setting is in the signed command line
#   SELFTEST=1      for tests: the image tries what must not work, and says so
#
# Runs on Linux with the tools of cc-image-tools.Dockerfile, elsewhere in a
# container made from it (Docker). Nothing here talks to a cloud.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
here=$top/scripts/gpu
die() { echo "cc-image.sh: $*" >&2; exit 1; }
say() { echo "cc-image.sh: $*"; }
[ $# -gt 0 ] || die "usage: cc-image.sh lock|keys|build|sign|pack ... (the head of this file says more)"
for s in "$@"; do case $s in lock|keys|build|sign|pack) ;; *) die "no step $s: lock, keys, build, sign, pack" ;; esac; done

: "${CLOUD:=gcp}"
case $CLOUD in
gcp) name=tie-g4 lock=$here/cc-image.lock out=cc-image nic=gve pretty="TIE, NVIDIA GPU in confidential mode" ;;
aws) name=tie-aws-gpu lock=$here/cc-image-aws.lock out=aws-image nic=ena pretty="TIE, NVIDIA GPU on AWS" ;;
*) die "CLOUD=gcp or aws" ;;
esac
: "${OUT:=$top/build/gpu/$out}" "${GPU:=}" "${SELFTEST:=}" "${MODEL:=}" "${SERVER:=}" "${ENGINE:=}" "${SERVER_ENV:=}"
case $GPU in ''|none) ;; *) die "GPU=none, or not set" ;; esac
case $SELFTEST in ''|1) ;; *) die "SELFTEST=1, or not set" ;; esac
: "${DEBS:=$top/build/gpu/cc-image-debs}"
mkdir -p "$OUT" "$DEBS"
OUT=$(cd "$OUT" && pwd) DEBS=$(cd "$DEBS" && pwd)
: "${KEYS:=$OUT/keys}"
test=; [ -z "$GPU$SELFTEST" ] || test=-test
: "${NAME:=$name$test}"
if [ -z "${REVISION:-}" ]; then
	REVISION=$(git -C "$top" rev-parse HEAD 2>/dev/null || true)
	[ -z "$(git -C "$top" status --porcelain --untracked-files=no 2>/dev/null)" ] || REVISION=$REVISION-dirty
fi
export SOURCE_DATE_EPOCH=1767225600 LC_ALL=C    # one time in all files: the same input gives the same image
umask 022

# The server and the first program are ours, built with the host's Go.
goprog() {
	command -v go >/dev/null 2>&1 || die "no go here: it builds $2"
	(cd "$top/server" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 GOTOOLCHAIN=local go build -trimpath -buildvcs=false -ldflags '-s -w' $3 -o "$1" "$2")
}
case " $* " in *" build "*)
	if [ -z "${CC_IMAGE_INSIDE:-}" ]; then
		[ -f "$ENGINE" ] || die "ENGINE=FILE: the engine's program"
		[ -z "$MODEL" ] || [ -f "$MODEL" ] || die "MODEL=$MODEL is not a file"
		goprog "$OUT/tie-boot" ./cmd/tie-boot ""
		if [ -z "$SERVER" ]; then
			goprog "$OUT/server" . "-tags attest"
		elif [ "$SERVER" != "$OUT/server" ]; then
			cp "$SERVER" "$OUT/server"
		fi
	fi ;;
esac

# On a host without the tools: all steps again in the container.
miss=
[ "$*" = lock ] || for t in curl dpkg-deb veritysetup mkfs.fat sgdisk mcopy mmd openssl python3 sbsign sbverify mksquashfs ukify zstd truncate; do
	command -v "$t" >/dev/null 2>&1 || miss="$miss $t"
done
if [ -n "$miss" ]; then
	[ -z "${CC_IMAGE_INSIDE:-}" ] || die "missing in the container:$miss"
	command -v docker >/dev/null 2>&1 || die "not installed here:$miss (or Docker)"
	say "not installed here:$miss: going on in a container"
	docker buildx build --quiet --load -t tie-cc-image-tools -f "$here/cc-image-tools.Dockerfile" "$here/../dist/pins" >/dev/null
	mkdir -p "$KEYS"
	KEYS=$(cd "$KEYS" && pwd)
	set -- docker run --rm --user "$(id -u):$(id -g)" -v "$top:$top" -v "$OUT:$OUT" -v "$KEYS:$KEYS" -v "$DEBS:$DEBS" \
		${ENGINE:+-v "$(cd "$(dirname "$ENGINE")" && pwd)/$(basename "$ENGINE"):/in/engine:ro" -e ENGINE=/in/engine} \
		${MODEL:+-v "$(cd "$(dirname "$MODEL")" && pwd):/in/model:ro" -e "MODEL=/in/model/$(basename "$MODEL")"} \
		-e CC_IMAGE_INSIDE=1 -e "CLOUD=$CLOUD" -e HOME=/tmp -e "OUT=$OUT" -e "KEYS=$KEYS" -e "DEBS=$DEBS" -e "NAME=$NAME" -e "REVISION=$REVISION" -e "GPU=$GPU" -e "SELFTEST=$SELFTEST" -e "SERVER_ENV=$SERVER_ENV" \
		tie-cc-image-tools sh "$here/cc-image.sh" "$@"
	exec "$@"
fi
# a key and its certificate; OpenSSL's rows of dots only when it fails
selfsigned() {
	(umask 077 && openssl req -new -x509 -newkey rsa:2048 -noenc -sha256 -days "$1" -subj "/CN=$2" -keyout "$3.key" -out "$3.crt" 2> "$tmp/openssl") ||
		{ cat "$tmp/openssl" >&2; die "openssl made no key"; }
}
py() { python3 "$here/cc_image.py" "$@"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
tmp=$(mktemp -d "$OUT/.tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# --- lock: which packages ---
do_lock() {
	command -v apt-cache >/dev/null 2>&1 || die "lock: on Ubuntu 24.04, after apt-get update"
	. /etc/os-release
	[ "$ID-$VERSION_ID" = ubuntu-24.04 ] || die "lock: Ubuntu 24.04 only, this is $PRETTY_NAME"
	dep() { apt-cache show "$1" | sed -n "s/^Depends:.*\($2[^ ,]*\).*/\1/p" | head -1; }
	module=$(dep linux-modules-nvidia-595-server-open-$CLOUD linux-modules-nvidia-595-server-open-[0-9])
	kver=${module#linux-modules-nvidia-595-server-open-}
	[ -n "$kver" ] || die "lock: Ubuntu has no NVIDIA module package for its $CLOUD kernel"
	fw=$(dep nvidia-kernel-common-595-server nvidia-firmware-595-server-)
	{
		echo "# The Ubuntu 24.04 packages in the image: SHA-256, bytes, place in the archive."
		echo "# Written by cc-image.sh lock. The kernel and NVIDIA's modules belong together."
		echo "# snapshot $(date -u +%Y%m%dT000000Z)"
		echo "# kernel $kver"
		for p in "linux-image-$kver" "linux-modules-$kver" "$module" "$fw" nvidia-compute-utils-595-server \
			libnvidia-cfg1-595-server nvidia-utils-595-server libnvidia-compute-595-server libc6 ca-certificates systemd-boot-efi; do
			apt-cache show --no-all-versions "$p" | awk '/^Filename:/ {f=$2} /^Size:/ {z=$2} /^SHA256:/ {s=$2} END {if (!s) exit 1; print s, z, f}' ||
				die "lock: no package $p"
		done
	} > "$tmp/lock"
	mv "$tmp/lock" "$lock"
	say "wrote $lock: kernel $kver"
}

# fetch: the packages, each checked against the lock file. Ubuntu's archive
# keeps only the newest version; its snapshots and Launchpad keep all.
fetch() {
	snap=$(sed -n 's/^# snapshot //p' "$lock")
	mkdir -p "$DEBS"
	grep -v '^#' "$lock" | while read -r want _ path; do
		f=$DEBS/$(basename "$path")
		if [ ! -f "$f" ] || [ "$(sha "$f")" != "$want" ]; then
			for u in "http://archive.ubuntu.com/ubuntu/$path" "https://snapshot.ubuntu.com/ubuntu/$snap/$path" \
				"https://launchpad.net/ubuntu/+archive/primary/+files/$(basename "$path")"; do
				if curl -fsSL --retry 3 -o "$f.part" "$u"; then break; fi
			done
			[ -f "$f.part" ] || die "$(basename "$path"): no source has it"
			[ "$(sha "$f.part")" = "$want" ] || die "$(basename "$path"): not the file that $(basename "$lock") names"
			mv "$f.part" "$f"
		fi
		dpkg-deb -x "$f" "$tmp/debs"
		dpkg-deb -W --showformat="\${Package} \${Version} $want\n" "$f" >> "$tmp/packages"
	done
	[ "$(grep -vc '^#' "$lock")" = "$(wc -l < "$tmp/packages" | tr -d ' ')" ] || die "not all packages are here"
}

do_keys() {
	mkdir -p "$KEYS"
	for k in PK KEK db; do
		[ ! -e "$KEYS/$k.crt" ] || die "$KEYS/$k.crt is there already"
	done
	for k in PK KEK db; do
		selfsigned 3650 "TIE Secure Boot $k" "$KEYS/$k"
		openssl x509 -in "$KEYS/$k.crt" -outform DER -out "$KEYS/$k.der"
		chmod 644 "$KEYS/$k.crt" "$KEYS/$k.der"
	done
	say "keys in $KEYS: keep the three .key files off the build machine"
}

# module NAME: the kernel's own module file of that name
module() {
	_m=$(find "$mods" -name "$1.ko.zst" | head -1)
	[ -n "$_m" ] || die "the kernel has no module $1"
	echo "$_m"
}

# modules DIR NAME...: with the list in the order to load
modules() {
	_d=$1; shift
	mkdir -p "$_d"
	for _n in "$@"; do
		cp "$(module "$_n")" "$_d/"
		echo "$_n.ko.zst" >> "$_d/load"
	done
}

do_build() {
	: > "$tmp/packages"
	mkdir "$tmp/debs" "$tmp/initrd" "$tmp/root"
	fetch
	kver=$(sed -n 's/^# kernel //p' "$lock")
	d=$tmp/debs mods=$tmp/debs/lib/modules/$kver nv=$tmp/debs/lib/modules/$kver/kernel/nvidia-595srv-open
	[ -f "$nv/nvidia.ko" ] || die "no NVIDIA module for kernel $kver"

	# the initrd: the first program, and dm-verity
	i=$tmp/initrd
	mkdir "$i/proc" "$i/sys" "$i/dev" "$i/root"
	install -m 755 "$OUT/tie-boot" "$i/init"
	modules "$i/modules" dm-bufio dm-verity

	# the system partition
	r=$tmp/root lib=usr/lib/x86_64-linux-gnu
	(cd "$r" && mkdir -p dev proc sys run tmp sbin etc/tie etc/ssl/certs var model licenses/packages lib/tie-nvidia usr/bin "$lib" lib/firmware/nvidia
		ln -s /run var/run; ln -s /run/resolv.conf etc/resolv.conf; ln -s usr/lib64 lib64; mkdir usr/lib64
		ln -s "../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2" usr/lib64/)
	install -m 755 "$OUT/tie-boot" "$r/sbin/tie-boot"
	install -m 755 "$OUT/server" "$r/server"
	install -m 755 "$ENGINE" "$r/engine"
	echo "127.0.0.1 localhost" > "$r/etc/hosts"
	for e in $SERVER_ENV; do
		case $e in API_KEY=*|TIE_ATTEST=*|ATTEST_*|TLS_*|LISTEN=*|ENGINE_PATH=*|LD_*) die "SERVER_ENV: $e is not for the build to set" ;; ?*=*) echo "$e" ;; *) die "SERVER_ENV: $e" ;; esac
	done > "$r/etc/tie/server.env"
	if [ -n "$MODEL" ]; then
		cp "$MODEL" "$r/model/model.${MODEL##*.}"
		[ ! -f "$MODEL.crc" ] || cp "$MODEL.crc" "$r/model/model.${MODEL##*.}.crc"
	fi
	cat "$d"/usr/share/ca-certificates/mozilla/*.crt > "$r/etc/ssl/certs/ca-certificates.crt"
	# network, AES in the CPU, and the signature code that NVIDIA's driver
	# checks the card with; it loads nothing by itself here
	modules "$r/lib/tie-modules" $nic aesni-intel ecdsa_generic
	cp "$nv/nvidia.ko" "$nv/nvidia-uvm.ko" "$r/lib/tie-nvidia/"
	drv=$(ls "$d/lib/firmware/nvidia")
	mkdir "$r/lib/firmware/nvidia/$drv"
	cp "$d/lib/firmware/nvidia/$drv/gsp_ga10x.bin" "$r/lib/firmware/nvidia/$drv/"  # also Blackwell's, by the driver's table
	cp "$d/usr/bin/nvidia-persistenced" "$d/usr/bin/nvidia-smi" "$r/usr/bin/"
	cp -P "$d/$lib/libnvidia-cfg.so.1" "$d/$lib/libnvidia-cfg.so.$drv" "$d/$lib/libnvidia-ml.so.1" "$d/$lib/libnvidia-ml.so.$drv" "$r/$lib/"
	for l in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1; do cp "$d/$lib/$l" "$r/$lib/"; done

	# whose work it is, and what went in
	for f in "$d"/usr/share/doc/*/copyright; do cp "$f" "$r/licenses/packages/$(basename "$(dirname "$f")").txt"; done
	cp "$top/LICENSE" "$r/licenses/LICENSE.txt"
	cp "$top/licenses/notices/server-attest.txt" "$top/licenses/notices/nvidia-open.txt" "$r/licenses/"
	python3 - "$r/licenses/BUILD.JSON" "$tmp/packages" "$REVISION" "$kver" "$drv" "$GPU" "$SELFTEST" "$r" "${MODEL##*.}" "$CLOUD" <<'PY'
import hashlib, json, os, sys
out, packages, rev, kver, drv, gpu, selftest, root, ext, cloud = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(os.path.join(root, p), "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()
m = {"form": {"gcp": "gpu-cc-image", "aws": "gpu-aws-image"}[cloud], "platform": "linux/amd64", "revision": rev, "kernel": kver, "nvidia_driver": drv,
     "server_sha256": sha("server"), "engine_sha256": sha("engine"), "boot_sha256": sha("sbin/tie-boot"),
     "packages": [dict(zip(("name", "version", "sha256"), l.split())) for l in open(packages)]}
if ext:
    m["model"] = {"sha256": sha("model/model." + ext)}
if gpu or selftest:
    m["test_image"] = True
with open(out, "w") as f:
    json.dump(m, f, indent=1)
    f.write("\n")
PY
	if [ -n "$SELFTEST" ]; then
		t=$r/test; mkdir "$t"
		zstd -qdc "$(module dummy)" > "$t/signed.ko"
		zstd -qdc "$(module ifb)" > "$t/signed2.ko"
		py unsign "$t/signed.ko" "$t/unsigned.ko"
		py unsign "$nv/nvidia.ko" "$t/nvidia-unsigned.ko"
		head -c 131072 /dev/urandom > "$t/page.dat"         # one whole block, which the test finds on the disk and changes
		selfsigned 2 nobody "$tmp/f"
		openssl cms -sign -binary -noattr -nocerts -md sha512 -outform DER -signer "$tmp/f.crt" -inkey "$tmp/f.key" -in "$t/unsigned.ko" -out "$tmp/f.sig"
		py resign "$t/signed.ko" "$t/foreign.ko" "$tmp/f.sig"
		python3 -c 'import sys; b = bytearray(open(sys.argv[1], "rb").read()); b[len(b) // 3] ^= 1; open(sys.argv[2], "wb").write(b)' "$t/signed.ko" "$t/changed.ko"
	fi

	find "$r" "$i" ! -type l -exec chmod u=rwX,go=rX {} +
	rm -f "$OUT/system.img"
	mksquashfs "$r" "$OUT/system.img" -quiet -no-progress -comp zstd -all-root -no-xattrs -noappend >/dev/null
	bytes=$(wc -c < "$OUT/system.img" | tr -d ' ')
	blocks=$(( (bytes + 4095) / 4096 ))
	truncate -s $((blocks * 4096)) "$OUT/system.img"
	# the salt is no secret; taken from the content, two builds agree
	salt=$(sha "$OUT/system.img")
	hash=$(veritysetup format --no-superblock --hash=sha256 --data-block-size=4096 --hash-block-size=4096 --data-blocks="$blocks" \
		--hash-offset=$((blocks * 4096)) --salt="$salt" "$OUT/system.img" "$OUT/system.img" | sed -n 's/^Root hash:[[:space:]]*//p')
	[ ${#hash} -eq 64 ] || die "veritysetup gave no root hash"
	printf '%s' "console=ttyS0,115200 tie.verity=$blocks:$hash:$salt module.sig_enforce=1 lockdown=integrity panic=10 oops=panic init_on_alloc=1$([ "$CLOUD" = gcp ] || echo " tie.cloud=$CLOUD")${GPU:+ tie.gpu=none}${SELFTEST:+ tie.selftest=1}" > "$OUT/cmdline"
	cp "$OUT/cmdline" "$i/cmdline"            # the first program compares the two
	py cpio "$tmp/initrd.cpio" "$i"
	printf 'ID=tie\nNAME=TIE\nPRETTY_NAME="%s"\n' "$pretty" > "$tmp/os-release"
	ukify build --linux="$d/boot/vmlinuz-$kver" --initrd="$tmp/initrd.cpio" --cmdline="@$OUT/cmdline" --os-release="@$tmp/os-release" \
		--uname="$kver" --stub="$d/usr/lib/systemd/boot/efi/linuxx64.efi.stub" --output="$OUT/tie.unsigned.efi" >/dev/null
	cp "$r/licenses/BUILD.JSON" "$OUT/BUILD.JSON"
	rm -f "$OUT/tie.signed.efi"
	say "$OUT/tie.unsigned.efi: Authenticode SHA-256 and SHA-384 $(py digest "$OUT/tie.unsigned.efi")"
	say "system partition: $((blocks * 4096)) bytes, root hash $hash"
}

do_sign() {
	[ -f "$KEYS/db.key" ] || die "no $KEYS/db.key here: sign where it is (the head of this file)"
	sbsign --key "$KEYS/db.key" --cert "$KEYS/db.crt" --output "$OUT/tie.signed.efi" "$OUT/tie.unsigned.efi" >/dev/null
	[ -f "$OUT/tie.signed.efi" ] || die "sbsign made no file"
}

do_pack() {
	[ -f "$OUT/tie.signed.efi" ] || die "no $OUT/tie.signed.efi: the sign step comes first"
	sbverify --cert "$KEYS/db.crt" "$OUT/tie.signed.efi" >/dev/null 2>&1 || die "tie.signed.efi is not signed with the key of $KEYS/db.crt"
	[ "$(py digest "$OUT/tie.signed.efi")" = "$(py digest "$OUT/tie.unsigned.efi")" ] || die "tie.signed.efi is not the file that was built"
	img=$OUT/$NAME.img
	sys=$(( ($(wc -c < "$OUT/system.img") + 511) / 512 ))
	esp=$(( (($(wc -c < "$OUT/tie.signed.efi") / 1048576) + 40) * 2048 ))     # sectors; FAT32 needs 33 MiB
	rm -f "$img" "$tmp/esp"
	truncate -s $((esp * 512)) "$tmp/esp"
	mkfs.fat -F 32 -s 1 -n TIE -i 54494547 --invariant "$tmp/esp" >/dev/null
	mmd -i "$tmp/esp" ::/EFI ::/EFI/BOOT
	touch -d "@$SOURCE_DATE_EPOCH" "$OUT/tie.signed.efi"
	mcopy -m -i "$tmp/esp" "$OUT/tie.signed.efi" ::/EFI/BOOT/BOOTX64.EFI
	at=$((2048 + esp))              # where the system partition starts, in sectors
	truncate -s $(( (at + (sys + 2047) / 2048 * 2048 + 2048) * 512 )) "$img"
	sgdisk --set-alignment=2048 --disk-guid=54494500-0000-4000-8000-000000000001 \
		-n "1:2048:$((at - 1))" -t 1:ef00 -c 1:tie-boot -u 1:54494500-0000-4000-8000-000000000002 \
		-n "2:$at:$((at + sys - 1))" -t 2:8300 -c 2:tie-system -u 2:54494500-0000-4000-8000-000000000003 "$img" >/dev/null
	dd if="$tmp/esp" of="$img" bs=1M seek=1 conv=notrunc status=none
	dd if="$OUT/system.img" of="$img" bs=512 seek=$at conv=notrunc status=none
	printf '%s  %s\n' "$(sha "$img")" "$NAME.img" > "$img.sha256"
	python3 - "$img" "$OUT" "$(py pcrs "$OUT/tie.signed.efi" "$KEYS")" "$(py digest "$OUT/tie.signed.efi")" "$(cut -d' ' -f1 "$img.sha256")" "$CLOUD" <<'PY'
import json, os, sys
img, out, pcrs, digest, sha, cloud = sys.argv[1:]
m = {"file": os.path.basename(img), "bytes": os.path.getsize(img), "sha256": sha, "arch": "amd64", "boot": "uefi",
     "command_line": open(out + "/cmdline").read(), "boot_file_authenticode_sha256": digest.split()[0],
     "pcrs": json.loads(pcrs),
     "pcrs_note": {"gcp": "PCR 7 for a machine on Google that was given PK.der, KEK.der, db.der and, as dbx, PK.der again",
                   "aws": "PCR 7 for an AMI that was registered with this uefi-data"}[cloud],
     "build": json.load(open(out + "/BUILD.JSON"))}
with open(img + ".json", "w") as f:
    json.dump(m, f, indent=1)
    f.write("\n")
PY
	for k in PK KEK db; do cp "$KEYS/$k.der" "$OUT/$k.der"; done
	size=$(wc -c < "$img" | tr -d ' ')
	if [ "$CLOUD" = aws ]; then
		"${CC_PYTHON:-python3}" "$here/cc_image.py" uefi-data "$KEYS" "$OUT/uefi-data"
		say "$img: $size bytes; it and uefi-data are for the AMI (docs/ATTESTATION.md)"
	else
		python3 "$top/scripts/baremetal/gcp/pack.py" "$img" "$OUT/$NAME.tar.gz" >/dev/null
		say "$img: $size bytes; $NAME.tar.gz and PK.der, KEK.der, db.der are for gcloud (docs/GPU-CC.md)"
	fi
	python3 -c 'import json, sys; p = json.load(open(sys.argv[1]))["pcrs"]; [print("  expect", a, "PCR", n, v) for a in p for n, v in p[a].items()]' "$img.json"
}

for s in "$@"; do "do_$s"; done

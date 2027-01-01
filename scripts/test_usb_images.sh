#!/bin/sh
# test_usb_images.sh -- the bare-metal servers' USB sticks as buildusb-writeusb.sh
# builds them (--target x86 and arm64, --build-only), booted under QEMU with
# UEFI firmware (OVMF / AAVMF) from an NVMe disk: a prompt from LLM.CFG is
# answered and the machine powers itself off. A synthetic model (make
# synth-models), TCG: behaviour, not speed. Nothing is written to a disk.
#   scripts/test_usb_images.sh [x86] [arm64]     (default: both)
# Needs what the two targets build with, qemu-system-x86 + ovmf and
# qemu-system-arm + qemu-efi-aarch64.
set -eu
top=$(cd "$(dirname "$0")/.." && pwd)
cd "$top"
archs=${*:-x86 arm64}
out=build/usb-test
rm -rf "$out"
mkdir -p "$out"
make -s synth-models
model=build/synth/synth-s1-v2.asmbin
printf 'mode=console\nmodel_path=MODEL.BIN\nthreads=2\nprompt=hello\ndefault_max_tokens=4\n' > "$out/LLM.CFG"
first() { for f in "$@"; do [ -f "$f" ] && { echo "$f"; return 0; }; done; return 1; }
fail=0
for a in $archs; do
	./buildusb-writeusb.sh "$model" --target "$a" --cfg "$out/LLM.CFG" --build-only --out "$out" > "$out/$a.build" 2>&1 ||
		{ cat "$out/$a.build"; echo "FAIL $a: build"; fail=1; continue; }
	img=$out/tie-$a-synth-s1-v2.img
	case $a in
	x86)
		code=$(first /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd)
		vars=$(first /usr/share/OVMF/OVMF_VARS_4M.fd /usr/share/OVMF/OVMF_VARS.fd)
		set -- qemu-system-x86_64 -M q35 -accel tcg,thread=multi -cpu max ;;
	arm64)
		code=$(first /usr/share/AAVMF/AAVMF_CODE.fd)
		vars=$(first /usr/share/AAVMF/AAVMF_VARS.fd)
		# Neoverse N2, not max: QEMU's max has FEAT_LPA2 (52-bit PA), and AAVMF
		# from edk2 2025.11 (Ubuntu 26.04) hangs on it before printing anything
		# past its banner (its early ID map in flash is not LPA2-capable, fixed
		# upstream in May 2026); with lpa2=off it faults on FEAT_LPA. N2 has
		# neither and the same features for the platform as max: dotprod i8mm
		# bf16 sve sve2, the il8mmla + q4r1 kernels.
		set -- qemu-system-aarch64 -M virt -accel tcg,thread=multi -cpu neoverse-n2 ;;
	*) echo "test_usb_images: x86 or arm64, not $a"; exit 2 ;;
	esac
	cp "$vars" "$out/$a-vars.fd"
	q_code=$(python3 scripts/qemu_file.py "$code") q_vars=$(python3 scripts/qemu_file.py "$out/$a-vars.fd") q_img=$(python3 scripts/qemu_file.py "$img")
	rc=0
	# a boot takes seconds; two that hang still end inside the CI job's 15 minutes
	timeout 300 "$@" -smp 2 -m 1G \
		-drive if=pflash,format=raw,readonly=on,file="$q_code" -drive if=pflash,format=raw,file="$q_vars" \
		-drive if=none,file="$q_img",format=raw,snapshot=on,id=d0 -device nvme,drive=d0,serial=usb0,bootindex=0 \
		-nic none -display none -serial file:"$out/$a.serial" -monitor none -no-reboot > "$out/$a.qemu" 2>&1 || rc=$?
	if [ $rc -eq 0 ] && grep -aq '^\[generate\]' "$out/$a.serial" && grep -aq '\[done status=0 ' "$out/$a.serial"; then
		echo "PASS $a: $(basename "$img") booted, answered the prompt and powered off"
	else
		echo "FAIL $a (qemu rc $rc):"; tail -40 "$out/$a.serial" | sed 's/^/    /'; fail=1
	fi
done
[ $fail -eq 0 ] && rm -rf "$out"
exit $fail

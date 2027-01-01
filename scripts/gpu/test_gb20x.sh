#!/bin/sh
# test_gb20x.sh -- the no-OS Blackwell image's start, without a GPU: the image
# built with upstream's simulated GPU (GB20X_SIM, scripts/gpu/bm.sh: a register
# model behind QEMU's edu device, made-up firmware) boots under QEMU. TIE's
# platform leaves the firmware first, so what is under test is the firmware
# that gpu/bm/gb20x/family.asm plays for upstream's driver, start to end.
#   start   chain of trust, GSP boot, RM objects, channels, a kernel, a copy;
#           then the family says it is ready and the model engine loads.  The
#           card has an RTX PRO 6000's 96 GB (GB20X_SIM_96G, bmb_gb20x.py)
#   fault   (GB20X_FAULT=27: the GPU ignores its doorbell) the driver unloads
#           by itself, the family says so, and the machine ends with status 2
#   FAULTS="2 13": those of the simulated GPU's faults alone (00-engine/baremetal/drivers/nvidia_gb20x/bmb_sim.inc names them; 2 and 13:
#           a card that still has what a start before this one left): a start that went wrong never says that it is ready.  (1 to 17,
#           19, 20, 24 to 28, 30 to 32 and 34 to 36 were run, December 30, 2026; 18 goes wrong behind the start, 29 and 33 are other cards)
# The simulated GPU does not run the model engine's launches: a launch, the
# engine HAL and a real chip need a card. Needs what bm.sh needs,
# qemu-system-x86_64 with OVMF, mtools or not (the disk is a directory).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
for d in /usr/share/OVMF /usr/share/edk2/ovmf; do
	[ -f "$d/OVMF_CODE_4M.fd" ] && code=$d/OVMF_CODE_4M.fd vars=$d/OVMF_VARS_4M.fd && break
	[ -f "$d/OVMF_CODE.fd" ] && code=$d/OVMF_CODE.fd vars=$d/OVMF_VARS.fd && break
done
[ -n "${code:-}" ] || { echo "test_gb20x: no OVMF" >&2; exit 1; }
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
t=$(mktemp -d)
q=
trap '[ -z "$q" ] || kill "$q" 2>/dev/null || :; rm -rf "$t"' EXIT
rc=0
want() { # NAME LINE...
	_n=$1
	shift
	for _l in "$@"; do
		if tr -d '\r' < "$t/serial" | grep -qF "$_l"; then echo "ok    $_n: $_l"; else echo "FAIL  $_n: no line \"$_l\""; rc=1; fi
	done
}
boot() { # FAULT UNTIL: build, boot, stop at a line or when the machine ends
	GB20X_SIM=1 GB20X_FAULT=$1 sh scripts/gpu/bm.sh nvidia-gb20x > "$t/build" 2>&1 || { tail -20 "$t/build"; exit 1; }
	rm -rf "$t/disk" "$t/serial"
	mkdir -p "$t/disk/EFI/BOOT"
	cp build/gpu/bm/nvidia-gb20x/BOOTX64.EFI "$t/disk/EFI/BOOT/"
	cp build/gpu/bm/nvidia-gb20x/GSP.DAT "$t/disk/"
	cp build/gguf/synth-g4-mix.gguf "$t/disk/MODEL.GGUF"
	printf 'mode=server\nmodel_path=MODEL.GGUF\n' > "$t/disk/LLM.CFG"
	cp "$vars" "$t/vars"
	: > "$t/serial"
	q_code=$(python3 scripts/qemu_file.py "$code") q_t=$(python3 scripts/qemu_file.py "$t")
	qemu-system-x86_64 -machine q35,accel=tcg -cpu max -m 3G -smp 1 -display none -monitor none -no-reboot \
		-drive "if=pflash,format=raw,readonly=on,file=$q_code" -drive "if=pflash,format=raw,file=$q_t/vars" \
		-drive "if=none,id=d0,format=raw,file=fat:rw:$q_t/disk" -device nvme,drive=d0,serial=bm0,bootindex=0 \
		-netdev user,id=n0 -device virtio-net-pci,netdev=n0 -device edu -serial "file:$t/serial" &
	q=$!
	n=0
	while [ $n -lt 240 ] && kill -0 "$q" 2>/dev/null && ! grep -qF "$2" "$t/serial"; do sleep 1; n=$((n + 1)); done
	sleep 2
	kill "$q" 2>/dev/null || :
	wait "$q" 2>/dev/null || :
	q=
}
if [ -n "${FAULTS:-}" ]; then
	for f in $FAULTS; do
		boot "$f" "[exit "
		if tr -d '\r' < "$t/serial" | grep -qF "nvidia-gb20x ready:"; then echo "FAIL  fault $f: it says that it is ready"; rc=1; fi
		want "fault $f" "gpu: nvidia-gb20x bring-up stopped" "[exit 2]"
	done
	rm -rf build/gpu/bm/nvidia-gb20x
	exit $rc
fi
export GB20X_SIM_96G=1
boot "" "ops: qwen3"
unset GB20X_SIM_96G
want start "FB region 0 base 0000000000000000 limit 00000017D393FFFF" "GSP.DAT read, length and CRC32 as pinned" "M2 ok: compute and copy channels, semaphores seen, hello kernel 256/256, copy 256/256." \
	"gpu: nvidia-gb20x ready: GSP-RM up" "ops: qwen3 on the op runtime, kernel pack sm120"
[ $rc = 0 ] || tail -30 "$t/serial"
boot 27 "[exit "
want fault "GSP halted, bus master off" "gpu: nvidia-gb20x bring-up stopped" "[exit 2]"
rm -rf build/gpu/bm/nvidia-gb20x        # a test's image: not one for a card
exit $rc

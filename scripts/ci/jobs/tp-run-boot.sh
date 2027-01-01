#!/bin/bash
# tp-run-boot.sh OVMF_CODE OVMF_VARS: the UEFI image that tests tp_run by itself, booted with four processors (TCG)
set -eu
cd "$(dirname "$0")/../../.."
ovmf_code=$1 ovmf_vars=$2
T=$(mktemp -d); trap 'rm -rf "${T:?}"' EXIT
make os UEFI_TP_SELFTEST=1
model="$T/tp-run-dummy.asmbin"
image="$T/tp-run-uefi.img"
log="$T/tp-run-uefi.log"
python3 - "$model" <<'PY'
import struct, sys
data = bytearray(128)
data[:4] = b"ASML"
struct.pack_into("<9I", data, 4, 1, 64, 128, 1, 4, 2, 16, 256, 128)
struct.pack_into("<f", data, 40, 1.0e-6)
struct.pack_into("<f", data, 44, 10000.0)
struct.pack_into("<Q", data, 104, len(data))
with open(sys.argv[1], "wb") as f:
    f.write(data)
PY
python3 scripts/mkuefi_img.py --loader build/uefi/BOOTX64.EFI \
  --kernel build/os-tp-run-selftest/asm-llm-os.elf64 \
  --model "$model" --out "$image"
test -s "$ovmf_code" && test -s "$ovmf_vars"
cp "$ovmf_vars" "$T/OVMF_VARS.fd"
q_code=$(python3 scripts/qemu_file.py "$ovmf_code") q_t=$(python3 scripts/qemu_file.py "$T")
set +e
timeout 90s qemu-system-x86_64 \
  -machine q35 -accel tcg,thread=multi -cpu max -m 2G -smp 4 \
  -drive if=pflash,format=raw,unit=0,file="$q_code",readonly=on \
  -drive if=pflash,format=raw,unit=1,file="$q_t/OVMF_VARS.fd" \
  -drive file="$q_t/tp-run-uefi.img",format=raw,if=virtio \
  -device isa-debug-exit,iobase=0xf4,iosize=0x04 \
  -display none -serial stdio -monitor none -no-reboot >"$log" 2>&1
rc=$?
set -e
cat "$log"
test "$rc" -eq 33
grep -Fq "TP_RUN UEFI self-test: PASS" "$log"

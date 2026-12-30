#!/bin/bash
# smoke.sh SIZE QUANT: the no-OS image with Qwen3 under QEMU with KVM, what its serial line says
set -eu
cd "$(dirname "$0")/../../.."
SIZE=$1 QUANT=$2 MODEL=models/qwen3-$1-$2.asmbin RAM=${RAM:-2G}; [ "$SIZE" != 1.7b ] || RAM=4G
case $SIZE in 1.7b) EXPECT_MODEL=Qwen3-1.7B ;; *) EXPECT_MODEL=Qwen3-0.6B ;; esac
case $QUANT in q4_0) EXPECT_QUANT=Q4_0 ;; q4_k) EXPECT_QUANT=Q4_K ;; *) EXPECT_QUANT=Q8_0 ;; esac
# Q8_0 must give the reference greeting; lossy Q4 quants only a sane reply
if [ "$QUANT" = q8_0 ]; then REPLY_CHECK="--expect-text assist"; else REPLY_CHECK=--sane-reply; fi
first() { [ "$SIZE $QUANT" = "0.6b q8_0" ]; }          # what one model shows is not shown again with the others
# (what the model's file is made by, whether it is here already or not: a record of this job has to have it)
cat scripts/ci_fetch_model.sh scripts/export_weights.py scripts/merge_safetensors.py scripts/imatrix/*.npz > /dev/null
[ -f "$MODEL" ] || scripts/ci_fetch_model.sh "$SIZE" "$QUANT"
missing=0; for f in avx2 fma f16c; do grep -m1 '^flags' /proc/cpuinfo | grep -qw "$f" || { echo "this processor has no $f"; missing=1; }; done; [ $missing = 0 ]
make os
mkdir -p build/ci-logs
# Banner test
python3 scripts/test_qemu_boot.py banner --accel kvm \
  --model "$MODEL" --ram "$RAM" --expect-model "$EXPECT_MODEL" \
  --expect-quant "$EXPECT_QUANT" \
  --log "build/ci-logs/banner-$SIZE-$QUANT.log"
if first; then      # Line history test (Up/Down over serial, no generation)
	python3 scripts/test_qemu_boot.py hist --accel kvm \
	  --model "$MODEL" --ram "$RAM" \
	  --log "build/ci-logs/hist-$SIZE.log"
fi
if first; then      # Console regression tests (keyboard and completion, no generation)
	set -o pipefail
	mkdir -p build/ci-logs/console
	make console-check CONSOLE_ACCEL=tcg \
	  MODEL="$MODEL" \
	  CONSOLE_LOG_DIR=build/ci-logs/console \
	  2>&1 | tee build/ci-logs/console/console-check.log
fi
# Generation test (batch prompt, 8 tokens)
python3 scripts/test_qemu_boot.py gen --accel kvm \
  --model "$MODEL" --ram "$RAM" --expect-model "$EXPECT_MODEL" \
  --expect-quant "$EXPECT_QUANT" \
  $REPLY_CHECK --max-tokens 8 --min-decode-toks 1.0 \
  --log "build/ci-logs/gen-$SIZE-$QUANT.log"
if first; then      # Sampling command test (no generation)
	python3 scripts/test_qemu_boot.py samp --accel kvm \
	  --model "$MODEL" --ram "$RAM" \
	  --log "build/ci-logs/samp-$SIZE.log"
fi
if first; then      # the images with a network and with a token log
	make os NET=1; make os TLOG=1; make os TLOG=1 NET=1
	make nettest test-nettest-screen
fi
if first; then      # Network test (NET=1 on a virtio-net card, DHCP lease from QEMU, /net output)
	python3 scripts/test_qemu_boot.py net --accel kvm --kernel build/asm-llm-os-net.elf \
	  --model "$MODEL" --ram "$RAM" --log "build/ci-logs/net-$SIZE.log"
fi
if first; then      # Network cards other than virtio (e1000, RTL8139 and a USB adapter on QEMU, DHCP and /net)
	for nic in e1000 rtl8139 usb; do
	  python3 scripts/test_qemu_boot.py net --accel kvm --nic "$nic" --kernel build/asm-llm-os-net.elf \
	    --model "$MODEL" --ram "$RAM" --log "build/ci-logs/net-$nic-$SIZE.log"
	done
fi
if first; then      # Token log over the network (/tlog send and /tlog load against tools/tokhost.py)
	python3 scripts/test_qemu_boot.py tlog --accel kvm --kernel build/asm-llm-os-tlog-net.elf \
	  --model "$MODEL" --ram "$RAM" --log "build/ci-logs/tlog-$SIZE.log"
fi
if first; then      # Build the GRUB ISO and boot it
	make os-iso MODEL="$MODEL"
	python3 scripts/test_qemu_boot.py banner --accel kvm \
	  --iso build/asm-llm-os.iso --ram "$RAM" --expect-model "$EXPECT_MODEL" \
	  --log "build/ci-logs/iso-banner-$SIZE.log"
fi
if first; then      # Build the USB stick images (buildusb-writeusb.sh --build-only) and boot them under OVMF
	./buildusb-writeusb.sh "$MODEL" --build-only
	./buildusb-writeusb.sh "$MODEL" --build-only --iso
	base=$(basename "$MODEL" .asmbin)
	# the UEFI disk (the OS behind its own loader), and the hybrid ISO as dd puts it on a stick
	for img in "build/usb/tie-os-$base.img" "build/usb/tie-os-$base.iso"; do
	  python3 scripts/test_qemu_boot.py banner --accel kvm --uefi-disk "$img" \
	    --ram "$RAM" --expect-model "$EXPECT_MODEL" --expect-quant "$EXPECT_QUANT" \
	    --log "build/ci-logs/usb-$(basename "$img").log"
	done
	rm -rf build/usb
fi

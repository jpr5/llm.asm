# Booting from a USB stick

`buildusb-writeusb.sh` (repository root) builds a bootable disk image of a
model and writes it to a USB stick. It writes only to a whole USB disk of at
most 64 GB, never to an internal disk or one that holds the running system,
and asks you to type the drive's name first. It can also just build the image
(`--build-only`), or write an image built before on another machine
(`--image`), which is how to make a stick on a Mac.

    ./buildusb-writeusb.sh MODEL [DRIVE] [--target os|x86|arm64|ga10x|ad10x|gb20x] [options]
    ./buildusb-writeusb.sh --image IMG [DRIVE]
    ./buildusb-writeusb.sh --list          # the USB disks it would write to

## What it builds

| `--target` | image | for | console | network |
|---|---|---|---|---|
| `os` (default) | the bare-metal OS ([02-baremetal-os](../02-baremetal-os/README.md)) behind its own UEFI loader (`02-baremetal-os/uefi_loader.asm`) on an MBR disk with one FAT32 EFI system partition (`scripts/mkuefi_img.py`); `--iso`: the GRUB hybrid ISO of `make os-iso` (`scripts/mkiso.sh`) | x86-64 PCs (AVX2, FMA, F16C) | the screen (GOP framebuffer) with a USB or PS/2 keyboard, and COM1 | `--net`: Intel e1000 / i219, Realtek r8169 / RTL8139, virtio-net, USB CDC-ECM (`/net`) |
| `x86` | TIE's x86-64 bare-metal server, `BOOTX64.EFI` ([BAREMETAL-X86.md](BAREMETAL-X86.md)), on a GPT disk with one FAT32 ESP: the amd64 raw image's layout (`aarch64/baremetal/mkimage.sh`) | x86-64 machines with a card it drives | serial (COM1 or SPCR); the prompt when there is no card | virtio-net, ENA, gVNIC, Hyper-V netvsc: the HTTP API |
| `arm64` | the same for ARM64, `BOOTAA64.EFI` ([BAREMETAL.md](BAREMETAL.md)) | ARM64 UEFI machines (ARMv8.2-A, dotprod, LSE) | serial (PL011 / SPCR) | the same cards |
| `ga10x`, `ad10x`, `gb20x` | the no-OS GPU image of `tie build --gpu` (`scripts/gpu/image.sh`): TIE's x86 platform with the GPU engine and NVIDIA's GSP firmware ([gpu/README.md](../gpu/README.md)) | GA102 (A10G, RTX 30xx) / AD102, AD104 (L4, L40S, RTX 40xx) / GB202, GB203 (RTX PRO 6000 Blackwell, RTX 5090; run on an RTX PRO 6000 and an RTX PRO 4500 in the cloud, not from a stick) | serial | as `x86` |

Why these: they are the images TIE ships or tests. The `os` image is the only
one with a screen and keyboard and drivers for the network cards of ordinary
PCs, so it is the default for a stick you plug into a desktop or laptop. The
`x86`, `arm64` and GPU images are the cloud images' bytes: on a physical
machine they serve the API only on the cards listed (a desktop's onboard
Intel or Realtek card is not one of them) and otherwise give the prompt on the
serial console, which the cloud images don't have ([BAREMETAL.md](BAREMETAL.md#the-prompt-at-the-serial-console)).

Models: `os` boots an `.asmbin` (Qwen3 v1 / v2, v4 Q4_0 / Q4_K; models over
4 GiB are split into `\LLM\MODEL.000`, `.001` ...); `--qwen35` (with `--iso`)
the Qwen3.5 kernel and a v3 `.asmbin`. `x86` and `arm64` read an `.asmbin` or a
GGUF file, stored as `MODEL.BIN` (from 4 GiB on in parts, `MODEL.BIN.2` ...)
with its check file `MODEL.CRC` (a stick that corrupts the model is refused at boot); `x86
--qwen35` is the Qwen3.5 build of the engine (the arm64 image holds both). The
GPU targets read GGUF files only ([gpu/README.md](../gpu/README.md), "What the images
serve"). Upstream's Qwen4-35B-A3B USB image (with its per-layer
embedding file) is not built here: the disk has no place for the PLE file
(`gpu/bm/engine.asm`).

Sizes: the `os` UEFI disk is at least 2 GiB (its FAT32 volume needs 65,525
clusters of 32 KiB), so use a stick of 4 GB or more; the other images are
about the model's size plus a few MiB.

Settings: `--cmdline "ctx=2048 threads=8"` for `os` (the kernel options of
[02-baremetal-os](../02-baremetal-os/README.md#multiboot-kernel-cmdline-options));
`--cfg FILE` for the others (`LLM.CFG`: [BAREMETAL.md](BAREMETAL.md#llmcfg)).
Without `--cfg` the stick gets `mode=server`, `model_path=MODEL.BIN`, `port=8080`,
`model_name=` (the file's name, or `--name`) and `engine_args=--exact` (x86) /
`--fast` (arm64), and no token: anyone on its network can use the API. Put
`api_key=` in your `--cfg` to set one (the script says the stick is then
private).

## Building

Building needs Linux (or the repository's container) and what each target's
own build needs:

    sudo apt install nasm binutils make python3 python3-numpy mtools dosfstools gdisk
    sudo apt install grub-pc-bin grub-efi-amd64-bin grub-common xorriso   # --iso
    sudo apt install binutils-aarch64-linux-gnu                           # arm64 on x86-64
    sudo apt install curl                                                 # GPU: firmware download

The image goes to `build/usb/tie-TARGET-MODEL.img` (`.iso` with `--iso`;
`--out DIR` to put it elsewhere). Examples:

    ./buildusb-writeusb.sh models/qwen3-0.6b-q8_0.asmbin --build-only
    ./buildusb-writeusb.sh models/qwen3-0.6b-q8_0.asmbin --build-only --iso
    ./buildusb-writeusb.sh models/qwen3-0.6b-q8_0.asmbin --build-only --cmdline 'prompt="Hello" max_tokens=32 shutdown=1'
    ./buildusb-writeusb.sh Qwen3-0.6B-Q8_0.gguf --target x86 --build-only
    ./buildusb-writeusb.sh Qwen3-0.6B-Q8_0.gguf --target arm64 --build-only
    ./buildusb-writeusb.sh Qwen3-4B-Q4_K_M.gguf --target ad10x --build-only

A GPU image downloads NVIDIA's driver package once (pinned, checked:
`scripts/gpu/firmware.sh`) and puts its GSP firmware and licence on the stick:
NVIDIA's terms, not this repository's, apply to those files.

## Writing

On Linux, name the disk as `lsblk` does (`sdb`), or leave it out when exactly
one USB disk of at most 64 GB is plugged in:

    ./buildusb-writeusb.sh --list
    ./buildusb-writeusb.sh models/qwen3-0.6b-q8_0.asmbin sdb      # build, then write
    ./buildusb-writeusb.sh --image build/usb/tie-os-qwen3-0.6b-q8_0.img sdb

On a Mac, build on Linux, copy the image over and write it with `--image`,
naming the disk as `diskutil list` does (`disk4`):

    ./buildusb-writeusb.sh --image tie-os-qwen3-0.6b-q8_0.img disk4

The checks, before the build (so a mistake fails at once) and again right
before writing (the stick could have been swapped): the drive is a whole disk,
not a partition; on USB (Linux: `lsblk`'s transport and the device's sysfs
path; macOS: `diskutil`'s bus protocol, not internal, not virtual); at most
64 GB; not a disk behind `/`, `/boot`, `/boot/efi`, `/home` or active swap
(Linux), or behind `/` and its APFS container (macOS); and as large as the
image. Then it shows the disk and its partitions and writes only after you
type the drive's name (`--yes` skips that). It unmounts the stick's
partitions, stops if it can't find out what is mounted or if the stick is
another one by now, writes the image with `dd` (Linux: `/dev/sdX`, direct I/O,
fsync; macOS: the raw node `/dev/rdiskN`), reads the whole image back and
compares it.

`scripts/test_buildusb.sh` checks every refusal and the write path against
stand-in disks (fake `lsblk`, `findmnt`, sysfs and `diskutil`; regular files
as the disks): CI runs it on Linux and macOS.

## Booting

Pick the stick in the firmware's boot menu (often F12, F11, F8 or Esc). All
images boot with UEFI; the `--iso` image also boots in BIOS (legacy / CSM)
mode. Turn Secure Boot off: none of the images is signed for it.

- `os`: the loader prints what it loads, then the kernel's banner and the
  `asm-llm>` prompt on the screen and on COM1.
- `x86`, `arm64`, GPU: the boot summary on the serial console; with a card,
  DHCP (or `ip=` / `gw=` in `LLM.CFG`) and the HTTP API on port 8080
  (`GET /readyz`, `POST /v1/chat/completions`), else the prompt on serial.

Under QEMU, before a real machine:

    # os (UEFI disk or ISO), x86-64, OVMF
    cp /usr/share/OVMF/OVMF_VARS_4M.fd /tmp/vars.fd
    qemu-system-x86_64 -M q35 -enable-kvm -cpu host -m 2G -smp 4 \
      -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
      -drive if=pflash,format=raw,file=/tmp/vars.fd \
      -drive if=virtio,format=raw,snapshot=on,file=build/usb/tie-os-qwen3-0.6b-q8_0.img \
      -nic none -nographic
    # or, checked: scripts/test_qemu_boot.py banner --uefi-disk build/usb/tie-os-qwen3-0.6b-q8_0.img

    # arm64, AAVMF, the API on 127.0.0.1:8080 (not -cpu max: AAVMF 2025.11,
    # Ubuntu 26.04's, hangs after its banner on QEMU's max CPU, FEAT_LPA2)
    cp /usr/share/AAVMF/AAVMF_VARS.fd /tmp/a64-vars.fd
    qemu-system-aarch64 -M virt -cpu neoverse-n2 -smp 4 -m 4G \
      -drive if=pflash,format=raw,readonly=on,file=/usr/share/AAVMF/AAVMF_CODE.fd \
      -drive if=pflash,format=raw,file=/tmp/a64-vars.fd \
      -drive if=none,file=build/usb/tie-arm64-Qwen3-0.6B-Q8_0.img,format=raw,id=d0 -device nvme,drive=d0,serial=usb0 \
      -netdev user,id=n0,hostfwd=tcp:127.0.0.1:8080-:8080 -device virtio-net-pci,netdev=n0 -nographic

(`x86` the same way as `os`, with `-device virtio-net-pci` in place of
`-nic none` for the API.) What was booted and seen is in
[TESTING.md](TESTING.md#usb-sticks). Not tried yet: a real machine booted from a
real stick.

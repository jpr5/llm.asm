#!/usr/bin/env python3
"""pager_test.py --efi BOOTX64.EFI [--mem 4G] MODEL.gguf

A model larger than the memory for it, in the no-OS GPU image (x86/baremetal/platform/pager.asm), under QEMU
without a GPU: the null family built with BM_GPU_FLAGS="-DPG_TEST_FRAMES=4 -DPG_TEST_WAIT=4000", so four
pieces of 2 MiB are in memory at a time, and the image waits four seconds between the first reading and the second.

  unchanged  it starts, and says how much it read again
  changed    one bit of the model changes on the disk in those four seconds: it stops, and says so
  header     the same in the file's first piece

scripts/gpu/test_receipt.sh runs it, and compares such an image's answers and receipts with the container's.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aarch64", "baremetal", "tests"))
import bm_test  # noqa: E402

READ_AGAIN = b"MiB will be read from the disk again"
WAITS = b"model: test: the disk may change now"
CHANGED = b"the model on the disk is not the one that was read at the start"
CFG = "mode=server\nmodel=model.bin\nport=8080\n"


def place_of(img, model, at):
    """the byte of the image that holds the model's byte `at`"""
    with open(model, "rb") as f:
        f.seek(at)
        want = f.read(4096)
    with open(img, "rb") as f:
        base, tail = 0, b""
        while True:
            b = f.read(1 << 24)
            if not b:
                raise SystemExit("the model is not on the disk")
            i = (tail + b).find(want)
            if i >= 0:
                return base - len(tail) + i
            base += len(b)
            tail = (tail + b)[-4096:]


def boot(a, change):
    m = bm_test.Machine(a, CFG, 1, a.model, net_port=bm_test.free_port())
    try:
        at = place_of(m.img, a.model, change) if change is not None else None
        end = time.time() + 300
        while WAITS not in m.serial() and time.time() < end and m.proc.poll() is None:
            time.sleep(0.05)
        if at is not None:
            with open(m.img, "r+b") as f:
                f.seek(at + 100)
                b = f.read(1)
                f.seek(at + 100)
                f.write(bytes([b[0] ^ 1]))
        while time.time() < end and m.proc.poll() is None:
            s = m.serial()
            if b"http: listening" in s or CHANGED in s:
                break
            time.sleep(0.2)
        time.sleep(0.5)
        return m.serial()
    finally:
        m.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--efi", required=True)
    p.add_argument("--mem", default="4G")
    p.add_argument("--qemu", default="qemu-system-x86_64")
    p.add_argument("--fw", default="/usr/share/OVMF/OVMF_CODE_4M.fd")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("model")
    a = p.parse_args()
    a.arch = "x86"
    os.environ.setdefault("IMAGE_MIB", "600")       # clusters of 4 KiB and more, as on the real disks
    size, bad = os.path.getsize(a.model), 0
    for name, change in (("unchanged", None), ("changed in the middle", size // 2), ("changed near the end", size - 300000), ("changed in the header", 64)):
        s = boot(a, change)
        good = READ_AGAIN in s and ((b"http: listening" in s) if change is None else (CHANGED in s and b"http: listening" not in s))
        bad += not good
        print("%s  %s" % ("ok  " if good else "FAIL", name) + ("" if good else "\n" + s.decode("latin1")[-1500:]), flush=True)
    print("pager_test: %s" % ("%d FAILED" % bad if bad else "all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

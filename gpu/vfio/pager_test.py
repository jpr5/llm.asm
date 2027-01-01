#!/usr/bin/env python3
"""pager_test.py --efi BOOTX64.EFI [--mem 4G] [--oem AMAZON] MODEL.gguf

A model larger than the memory for it, in the no-OS GPU image (x86/baremetal/platform/pager.asm), under QEMU
without a GPU: the null family built with BM_GPU_FLAGS="-DPG_TEST_FRAMES=4 -DPG_TEST_WAIT=4000", so four
pieces of 2 MiB are in memory at a time, and the image waits four seconds between the first reading and the second.

  unchanged  it starts, and says how much it read again
  changed    one bit of the model changes on the disk in those four seconds: it stops, and says so
  header     the same in the file's first piece
  unreadable (--oem AMAZON) the disk answers one read of the first reading with an error: it stops
  check      the disk has another file than MODEL.CRC says: it stops before the second reading

With --oem AMAZON the machine says that it is AWS's, and the image reads the file the first time after
ExitBootServices too (late.asm).

scripts/gpu/test_receipt.sh runs it, and compares such an image's answers and receipts with the container's.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "aarch64", "baremetal", "tests"))
import bm_test  # noqa: E402

READ_AGAIN = b"MiB will be read from the disk again"
WAITS = b"model: test: the disk may change now"
CHANGED = b"the model on the disk is not the one that was read at the start"
CFG = "mode=server\nmodel_path=model.bin\nport=8080\nmetadata=off\n"
LATE = b"model: reading "
CHECK = b"model check failed"
UNREAD = b"the model cannot be read from the disk"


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


def boot(a, change, crc=None, drive=None):
    m = bm_test.Machine(a, CFG, 1, a.model, net_port=bm_test.free_port(), crc=crc, drive=drive)
    try:
        at = place_of(m.img, a.model, change) if change is not None else None
        end = time.time() + 300
        while not any(x in m.serial() for x in (WAITS, CHECK, UNREAD)) and time.time() < end and m.proc.poll() is None:
            time.sleep(0.05)
        if at is not None:
            with open(m.img, "r+b") as f:
                f.seek(at + 100)
                b = f.read(1)
                f.seek(at + 100)
                f.write(bytes([b[0] ^ 1]))
        while time.time() < end and m.proc.poll() is None:
            s = m.serial()
            if any(x in s for x in (b"http: listening", CHANGED, CHECK, UNREAD)):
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
    p.add_argument("--oem")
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
        good = (LATE in s) == (a.oem == "AMAZON") and READ_AGAIN in s and ((b"http: listening" in s) if change is None else (CHANGED in s and b"http: listening" not in s))
        bad += not good
        print("%s  %s" % ("ok  " if good else "FAIL", name) + ("" if good else "\n" + s.decode("latin1")[-1500:]), flush=True)
    with tempfile.TemporaryDirectory() as d:
        other, crc = os.path.join(d, "m"), os.path.join(d, "m.crc")
        with open(a.model, "rb") as f:
            b = bytearray(f.read())
        b[size // 3] ^= 1
        with open(other, "wb") as f:
            f.write(b)
        subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "scripts", "tiecrc.py"), "write", "-o", crc, other], check=True, stdout=subprocess.DEVNULL)
        s = boot(a, None, crc)
        good = b"model.bin is damaged: the block at offset " in s and CHECK in s and READ_AGAIN not in s and b"http: listening" not in s
        bad += not good
        if a.oem == "AMAZON":
            def faulty(img):
                conf = os.path.join(d, "faults")
                with open(conf, "w") as f:
                    f.write('[inject-error]\nevent = "read_aio"\nerrno = "5"\nsector = "%d"\n' % (place_of(img, a.model, size // 2) // 512))
                return "driver=raw,file.driver=blkdebug,file.config=%s,file.image.driver=file,file.image.filename=%s" % (conf, img)
            e = boot(a, None, drive=faulty)
            ok = LATE in e and UNREAD in e and READ_AGAIN not in e and b"http: listening" not in e
            bad += not ok
            print("%s  %s" % ("ok  " if ok else "FAIL", "a read that fails") + ("" if ok else "\n" + e.decode("latin1")[-1500:]), flush=True)
        print("%s  %s" % ("ok  " if good else "FAIL", "another file than its check file says") + ("" if good else "\n" + s.decode("latin1")[-1500:]), flush=True)
    print("pager_test: %s" % ("%d FAILED" % bad if bad else "all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

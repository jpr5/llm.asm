#!/usr/bin/env python3
"""host_test.py --efi BOOTX64.EFI [--paged BOOTX64.EFI] MODEL.gguf

The no-OS GPU image on AWS with a disk that lies. Whoever runs the machine has the disk, and may answer the second
question for a block with other bytes than the first. The disk here is a program (NBD), the TPM is swtpm, whose log has
the measurements. What PCR 15 gets has to be the SHA-256 of the bytes that the image uses (x86/baremetal/platform/late.asm).

  honest     the model's own SHA-256, and every block of it read once (but for those at its ends, which the firmware
             reads too when they lie beside a file of its own)
  flipped    one bit differs in the only reading: the measurement is that of the changed file
  again      whatever is asked for a second time comes back changed: measured is what was served last
  checked    the same two with a check file: the image stops, and measures nothing
  two        the volume has two files of the model's name: one of them is used, and that one is measured
  tail       the disk has something after the file's end, in its last page: it's nowhere in memory
  odd parts  verify=0, and a check file with a part size that isn't whole pages: it starts all the same
With --paged, an image built with BM_GPU_FLAGS=-DPG_TEST_FRAMES=4, which has to read pieces again:
  second     a piece changes for the second reading: it stops
  third      one changes only for the third

Needs qemu-system-x86_64 with OVMF, swtpm, mtools, dosfstools, gdisk; no root.
"""
import argparse
import hashlib
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(TOP, "aarch64", "baremetal", "tests"))
import bm_test  # noqa: E402

PAGE = 4096
EDGE = 64                                   # pages: the firmware reads more than it's asked for, so what's beside another file too
CFG = "mode=server\nmodel_path=model.bin\nport=8080\nmetadata=off\n"
MARK = b"the host's own bytes, in no hash" * 2
LISTENS, CHANGED = b"http: listening", b"the model on the disk is not the one that was read at the start"
DAMAGED, UNREAD = b"model check failed", b"cannot be read from the disk"


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Disk:
    """An NBD server for the image. It knows where the model's pages are, and answers as `mode` says."""

    def __init__(self, img, sock, model, mode):
        self.f = open(img, "rb")
        self.size, self.mode, self.lock = os.path.getsize(img), mode, threading.Lock()
        self.served = bytearray(model)      # the model as the image has got it last
        self.pages = (len(model) + PAGE - 1) // PAGE
        self.at, self.reads = self.find(model), {}
        self.late = False                   # the image's own driver reads: the firmware never asks for the middle
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(sock)
        self.listener.listen(4)
        threading.Thread(target=self.accept, daemon=True).start()

    def find(self, model):
        """{place on the disk: page of the model}"""
        where = {}
        for i in range(self.pages):
            where.setdefault(model[i * PAGE:(i + 1) * PAGE].ljust(PAGE, b"\0"), []).append(i)
        out, at = {}, 0
        self.f.seek(0)
        while True:
            b = self.f.read(PAGE)
            if not b:
                break
            i = where.get(b)
            if i and len(i) == 1:           # (pages that are there twice, such as zeros, are left alone)
                out[at] = i[0]
            at += PAGE
        if self.mode != "honest" and (0 not in out.values() or self.pages - 1 not in out.values()):
            raise SystemExit("host_test: the model isn't on the disk in whole pages")
        return out

    def inside(self, page):
        return EDGE <= page < self.pages - EDGE

    def answer(self, off, n):
        self.f.seek(off)
        b = bytearray(self.f.read(n))
        for at in range(off & -PAGE, off + n, PAGE):
            page = self.at.get(at)
            if page is None:
                continue
            self.reads[page] = count = self.reads.get(page, 0) + 1
            lo, hi = max(at, off), min(at + PAGE, off + n)
            middle = page == self.pages // 2
            self.late = self.late or middle
            if (self.mode == "flipped" and middle) or (self.mode == "second" and middle and count == 2) or \
                    (self.mode == "third" and self.inside(page) and count == 3):
                b[lo - off] ^= 1
            if self.mode == "again" and count > 1 and page >= EDGE:    # (not the header: a bent one isn't served)
                b[lo - off] ^= 1
            if self.mode == "tail" and page == self.pages - 1 and self.late:
                end = at + len(self.served) % PAGE
                k = max(0, hi - max(lo, end))
                b[hi - off - k:hi - off] = (MARK * (PAGE // len(MARK) + 1))[:k]
            start = page * PAGE + lo - at
            stop = min(page * PAGE + hi - at, len(self.served))
            if stop > start:
                self.served[start:stop] = b[lo - off:lo - off + stop - start]
        return bytes(b)

    def accept(self):
        while True:
            c, _ = self.listener.accept()
            threading.Thread(target=self.client, args=(c,), daemon=True).start()

    def client(self, c):
        def get(n):
            b = b""
            while len(b) < n:
                x = c.recv(n - len(b))
                if not x:
                    raise EOFError
                b += x
            return b

        def reply(opt, kind, data=b""):
            c.sendall(struct.pack(">QIII", 0x3e889045565a9, opt, kind, len(data)) + data)

        try:
            c.sendall(b"NBDMAGIC" + b"IHAVEOPT" + struct.pack(">H", 3))
            get(4)
            while True:
                _, opt, n = struct.unpack(">QII", get(16))
                get(n)
                if opt == 1:                # EXPORT_NAME
                    c.sendall(struct.pack(">QH", self.size, 1))
                    break
                if opt in (6, 7):           # INFO, GO
                    reply(opt, 3, struct.pack(">HQH", 0, self.size, 1))
                    reply(opt, 1)
                    if opt == 7:
                        break
                elif opt == 2:
                    return
                else:
                    reply(opt, 0x80000001)
            while True:
                _, _, kind, handle, off, n = struct.unpack(">IHHQQI", get(28))
                data, err = b"", 0
                if kind == 0:
                    with self.lock:
                        data = self.answer(off, n)
                elif kind == 1:             # (nothing here writes)
                    get(n)
                    err = 1
                elif kind == 2:
                    return
                c.sendall(struct.pack(">IIQ", 0x67446698, err, handle) + data)
        except (EOFError, OSError):
            pass


def events(log):
    """what TPM2_PCR_Event has given PCR 15, from swtpm's log"""
    out, cmd = [], None
    for line in log.splitlines() + ["SWTPM_IO_Read"]:
        if "SWTPM_IO_" in line or "Ctrl" in line:
            if cmd and len(cmd) > 20 and cmd[6:10] == b"\0\0\1\x3c" and cmd[10:14] == b"\0\0\0\x0f":
                at = 18 + int.from_bytes(cmd[14:18], "big")
                n = int.from_bytes(cmd[at:at + 2], "big")
                out.append(bytes(cmd[at + 2:at + 2 + n]).hex())
            cmd = bytearray() if "SWTPM_IO_Read" in line else None
        elif cmd is not None:
            cmd += bytes(int(x, 16) for x in re.findall(r"\b[0-9A-F]{2}\b", line))
    return out


def two_names(img):
    """the file OTHER.BIN of the volume gets the name of the model"""
    with open(img, "r+b") as f:
        b = f.read(64 << 20)                # (the root folder is near its start)
        for name in (b"OTHER   BIN", b"MODEL   BIN"):
            if b.count(name) != 1:
                raise SystemExit("host_test: %d entries of %s" % (b.count(name), name.decode()))
        f.seek(b.index(b"OTHER   BIN"))
        f.write(b"MODEL   BIN")


def in_memory(path, what):
    """is it anywhere in the guest's memory?  (a sparse file)"""
    with open(path, "rb") as f:
        at, end, tail = 0, os.path.getsize(path), b""
        while at < end:
            try:
                at = os.lseek(f.fileno(), at, os.SEEK_DATA)
            except OSError:
                return False
            f.seek(at)
            b = f.read(1 << 24)
            if what in tail + b:
                return True
            tail = b[-len(what):]
            at += len(b)
    return False


def boot(a, efi, model, mode, crc=None, cfg=CFG, other=None):
    """-> what the console has, the measurements, the disk, and whether MARK is in memory"""
    # (the sockets, and what swtpm writes, in /tmp: a socket's path is short, and Ubuntu's AppArmor lets swtpm write there)
    with tempfile.TemporaryDirectory(prefix="host-") as d, tempfile.TemporaryDirectory(prefix="host-", dir="/tmp") as t:
        log, ram = os.path.join(t, "swtpm.log"), os.path.join(d, "ram")
        tpm = subprocess.Popen(["swtpm", "socket", "--tpm2", "--tpmstate", "dir=" + t, "--ctrl", "type=unixio,path=" + t + "/tpm",
                                "--log", "level=20,file=" + log, "--flags", "startup-clear"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        m = None
        try:
            for _ in range(100):
                if os.path.exists(t + "/tpm"):
                    break
                time.sleep(0.05)
            else:
                raise SystemExit("host_test: swtpm doesn't start")
            q = argparse.Namespace(**vars(a))
            q.efi = efi
            q.qemu += " -chardev socket,id=ct,path=%s/tpm -tpmdev emulator,id=t0,chardev=ct -device tpm-crb,tpmdev=t0" % t
            if mode == "tail":
                q.qemu += " -object memory-backend-file,id=ram,size=%s,mem-path=%s,share=on -machine memory-backend=ram" % (a.mem, ram)
            disk = []

            def drive(img):
                if other:
                    two_names(img)
                disk.append(Disk(img, t + "/nbd", model, mode))
                return "driver=raw,file.driver=nbd,file.server.type=unix,file.server.path=%s/nbd" % t
            path = os.path.join(d, "model")
            with open(path, "wb") as f:
                f.write(model)
            m = bm_test.Machine(q, cfg, 1, path, net_port=bm_test.free_port(), crc=crc, drive=drive,
                                tweak=[("OTHER.BIN", other)] if other else [])
            end = time.time() + a.timeout
            while time.time() < end and m.proc.poll() is None:
                if any(x in m.serial() for x in (LISTENS, CHANGED, DAMAGED, UNREAD)):
                    break
                time.sleep(0.2)
            time.sleep(0.5)
            found = mode == "tail" and in_memory(ram, MARK)
            serial = m.serial()
        finally:
            if m:
                m.close()
            tpm.terminate()
            tpm.wait()
        with open(log, errors="replace") as f:
            return serial, events(f.read()), disk[0], found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--efi", required=True)
    p.add_argument("--paged")
    p.add_argument("--mem", default="4G")
    p.add_argument("--qemu", default="qemu-system-x86_64")
    p.add_argument("--fw", default="/usr/share/OVMF/OVMF_CODE_4M.fd")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("model")
    a = p.parse_args()
    a.arch, a.oem = "x86", "AMAZON"
    if not shutil.which("swtpm"):
        raise SystemExit("host_test: needs swtpm")
    os.environ["IMAGE_MIB"] = "600"         # clusters of 4 KiB and more, as on the real disks
    with open(a.model, "rb") as f:
        model = f.read()
    model += b"\0" * (100 - len(model) % PAGE if len(model) % PAGE < 100 else 0)
    while len(model) % PAGE > PAGE - 200:   # (room after its end)
        model = model[:-32]
    bad = 0

    def case(name, good, serial):
        nonlocal bad
        bad += not good
        print("%s  %s" % ("ok  " if good else "FAIL", name) + ("" if good else "\n" + serial.decode("latin1")[-1500:]), flush=True)

    with tempfile.TemporaryDirectory() as d:
        crc = os.path.join(d, "m.crc")
        with open(os.path.join(d, "m"), "wb") as f:
            f.write(model)
        subprocess.run([sys.executable, os.path.join(TOP, "scripts", "tiecrc.py"), "write", "--part", str(8 << 20), "-o", crc, f.name],
                       check=True, stdout=subprocess.DEVNULL)
        s, ev, disk, _ = boot(a, a.efi, model, "honest")
        case("honest", LISTENS in s and len(ev) == 4 and ev[2] == sha(model) and
             {n for page, n in disk.reads.items() if disk.inside(page)} == {1}, s)
        for mode in ("flipped", "again"):
            s, ev, disk, _ = boot(a, a.efi, model, mode)
            case(mode, LISTENS in s and len(ev) == 4 and ev[2] == sha(disk.served) and (mode == "again" or ev[2] != sha(model)), s)
        other = bytearray(model)
        other[len(model) // 2] ^= 1
        with open(os.path.join(d, "other"), "wb") as f:
            f.write(other)
        s, ev, disk, _ = boot(a, a.efi, model, "honest", other=f.name)
        # (the pages that the two have in common are on the disk twice, and not followed)
        case("two", LISTENS in s and len(ev) == 4 and ev[2] in (sha(model), sha(other)), s)
        print("      it took the %s" % ("one with the other bytes" if ev[2:] and ev[2] == sha(other) else "first"))
        s, ev, _, _ = boot(a, a.efi, model, "honest", crc)
        case("honest, in parts, with a check file", LISTENS in s and len(ev) == 4 and ev[2] == sha(model), s)
        s, ev, _, _ = boot(a, a.efi, model, "flipped", crc)
        case("flipped, with a check file", DAMAGED in s and LISTENS not in s and not ev, s)
        s, ev, _, found = boot(a, a.efi, model, "tail")
        case("tail", LISTENS in s and len(ev) == 4 and ev[2] == sha(model) and not found, s)
        with open(crc, "r+b") as f:         # the part size of its header
            f.seek(24)
            f.write(struct.pack("<I", len(model) // 3 // 512 * 512 + 512))
        s, ev, _, _ = boot(a, a.efi, model, "honest", crc, CFG + "verify=0\n")
        case("odd parts", LISTENS in s and len(ev) == 4 and ev[2] == sha(model), s)
        if a.paged:
            for mode in ("honest", "second", "third"):
                s, ev, _, _ = boot(a, a.paged, model, mode)
                good = LISTENS in s if mode == "honest" else CHANGED in s and LISTENS not in s
                case("read again: " + mode, good and len(ev) == 4 and ev[2] == sha(model), s)
    print("host_test: %s" % ("%d FAILED" % bad if bad else "all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

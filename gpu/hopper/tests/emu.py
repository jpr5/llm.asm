#!/usr/bin/env python3
"""emu.py [--no-v4] [--silent N] [--flip N] [--audit] PROGRAM [ARGUMENT ...]

Runs a program that is linked with fake_gpu.c on a card that isn't there: its memory is a file that both have, and what
it submits runs on the SASS emulator (scripts/gpu/xemu), in Hopper's own bytes.  Written against NVIDIA's headers, not
against our encoder: the launch descriptor is read at clcbc0qmd.h's bits for QMD v04_00, the methods at clcbc0.h's
and the host's.  A descriptor of another version, more registers than a core has, a launch over memory that isn't
there: the card is silent from then on, as a real one is after an Xid.

--no-v4     a card that takes QMD v03_00 and no other
--silent N  the Nth launch never answers
--flip N    the Nth launch writes one wrong bit (into the first word it wrote)
--audit     the scoreboard and latency audit
"""
import ctypes
import mmap
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts", "gpu", "xemu"))
os.environ["XEMU_ARCH"], os.environ["XEMU_SCHED"] = "sm90", "sm120"
import sm90  # noqa: E402
import xemu  # noqa: E402

BASE, SIZE = 0x1000000000, 0x4000000000


class Dead(Exception):
    pass


class Card(xemu.Memory):
    """the file, as the emulator's memory: a chunk of 16 MB is a view of it"""
    bulk_read = True

    def __init__(self, fd):
        super().__init__()
        self.file = mmap.mmap(fd, SIZE, flags=mmap.MAP_SHARED | getattr(mmap, "MAP_NORESERVE", 0x4000))
        self.all = np.frombuffer(self.file, np.uint8)
        self.wrote = None

    def allocated(self, va, n):
        for c in range(va >> self.CHUNK, (va + n - 1 >> self.CHUNK) + 1):
            if c not in self.chunks:
                at = (c << self.CHUNK) - BASE
                b = self.all[at:at + (1 << self.CHUNK)]
                self.chunks[c] = {1: b, 2: b.view(np.uint16), 4: b.view(np.uint32), "mem": memoryview(b), "map": np.zeros((1 << self.CHUNK) // self.PAGE, bool)}
        for p in range(va >> 16, (va + n - 1 >> 16) + 1):
            ch = self.chunks[p >> self.CHUNK - 16]
            o = (p << 16) & (1 << self.CHUNK) - 1
            ch["map"][o >> 16] = True
            self.pages[p] = ch["mem"][o:o + self.PAGE]

    def _page(self, p):
        if p not in self.pages:
            raise Dead("a write to %#x, where no memory is" % (p << 16))
        return self.pages[p]

    def write(self, va, data):
        self.note(va)
        super().write(va, data)

    def scatter(self, va, n, val):
        if len(va):
            self.note(int(va[0]))
        super().scatter(va, n, val)

    def note(self, va):
        if self.wrote is None:
            self.wrote = va


class Code(dict):
    """a kernel's instructions, each read when it is run"""

    def __init__(self, table, mem, base):
        super().__init__()
        self.table, self.mem, self.base = table, mem, base

    def get(self, pc, other=None):
        if pc is None:
            return other
        if pc not in self:
            w = int.from_bytes(self.mem.read(self.base + pc, 16), "little")
            try:
                w = sm90.word(w)
            except sm90.NotSM90 as e:
                raise Dead("%#x: no instruction of Hopper's: %s" % (self.base + pc, e))
            i = self.table.decode(w, pc)
            if i.name == "?":
                raise Dead("%#x: an instruction that the emulator doesn't know" % (self.base + pc))
            self[pc] = i
        return self[pc]


class Gpu:
    def __init__(self, mem, a):
        self.mem, self.a, self.n, self.clock = mem, a, 0, 1 << 40
        self.kernels = {}
        self.table = xemu.MacroTable(xemu.MACRO_FILES)

    def kernel(self, va):
        if va not in self.kernels:
            k = xemu.Kernels.__new__(xemu.Kernels)
            k.table, k.syms, k.unknown, k.meta = self.table, {"e": 0}, set(), {}
            k.code = Code(self.table, self.mem, va)
            self.kernels[va] = k
        return self.kernels[va]

    def atomic(self, va):
        """whether the kernel has an atomic: its groups run one after the other"""
        for pc in range(0, 1 << 20, 16):
            w = int.from_bytes(self.mem.read(va + pc, 16), "little")
            if w & 0xfff == 0x9a8:
                return True
            if w & (1 << 64) - 1 == 0xfffffffc00fc7947:         # the branch to itself behind a kernel
                return False
        raise Dead("%#x: a kernel without an end" % va)

    def submit(self, va, words):
        d = struct.unpack("<%dI" % words, self.mem.read(va, 4 * words))
        i, root = 0, None
        while i < words:
            n, sub, m = d[i] >> 16 & 0x1fff, d[i] >> 13 & 7, (d[i] & 0xfff) << 2
            v = d[i + 1:i + 1 + n]
            if d[i] >> 29 != 1:
                raise Dead("a pushbuffer word %#x" % d[i])
            if (sub, m) == (0, 0x5c):                           # SEM_ADDR_LO .. SEM_EXECUTE
                if v[4] & 7 != 1:
                    raise Dead("SEM_EXECUTE %#x" % v[4])
                self.release(v[0] | v[1] << 32, v[2] | v[3] << 32, v[4] >> 25 & 1)
            elif (sub, m) == (1, 0x1698) and v[0] & 1:          # the instruction cache
                self.kernels.clear()
            elif (sub, m) == (1, 0x2b4):                        # SEND_PCAS_A
                root = v[0] << 8
            elif (sub, m) == (1, 0x2c0):                        # SEND_SIGNALING_PCAS2_B
                while root:
                    root = self.launch(root)
            elif (sub, m) not in ((1, 0x1698), (1, 0x298), (1, 0x110), (0, 0x20)):
                raise Dead("a method %#x of subchannel %d" % (m, sub))
            i += 1 + n

    def release(self, va, value, stamp):
        self.clock += 1000
        self.mem.write(va, struct.pack("<QQ", value, self.clock) if stamp else struct.pack("<Q", value))

    def launch(self, va):
        q = int.from_bytes(self.mem.read(va, 384), "little")

        def f(lo, w):
            return q >> lo & (1 << w) - 1
        version = f(580, 4)
        if self.a.no_v4 and version == 3:
            grid, block = (f(384, 32), f(416, 16), f(448, 16)), f(592, 16) * f(608, 16) * f(624, 16)
            code, regs, shared, bank, sass, kind = f(1536, 49), f(648, 9), f(544, 18), f(1024, 49), f(1656, 8), 2
            after, releases, valid = None, [], f(640, 1)
        elif version != 4 or self.a.no_v4:
            raise Dead("a launch descriptor of version %d" % version)
        else:
            grid, block = (f(1024, 32), f(1056, 16), f(1088, 16)), f(1152, 16) * f(1168, 16) * f(1184, 16)
            code, regs, shared, bank, sass, kind = f(1216, 57), f(1200, 9), f(584, 18), f(1536, 51) << 6, f(536, 8), f(23, 3)
            valid = f(416, 1)
            after = f(448, 32) << 8 if f(368, 1) else None
            releases = [(f(640 + 128 * i, 57), f(704 + 128 * i, 64), f(321 + 16 * i, 2) == 0) for i in (0, 1) if f(320 + 16 * i, 1)]
        self.n += 1
        if sass != 0x90 or kind != 2 or not valid or not block or 0 in grid:
            raise Dead("launch %d: shader version %#x, kind %d, bank 0 %d, grid %s, %d threads" % (self.n, sass, kind, valid, grid, block))
        if (regs + 7 & ~7) * block > 65536:
            raise Dead("launch %d: Out Of Range Register: %d for each of %d threads" % (self.n, regs, block))
        if self.n == self.a.silent:
            raise Dead("launch %d is to be silent" % self.n)
        self.mem.wrote = None
        cut = [(x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in range(min(grid[0], self.a.ctas or grid[0]))]
        k, bank = self.kernel(code), self.mem.read(bank + 0x160, 0x1a0)

        def run(ctas):
            k.launch("e", grid, block, bank, self.mem, shmem=max(shared, 0x400), regs=min(regs - 2, 255), ctas=ctas, audit=self.a.audit)
        jobs = 1 if self.atomic(code) else min(self.a.jobs, len(cut) // 4 + 1)
        if jobs == 1:
            run(cut)
        else:                                                   # (its workers write into the same file)
            kids = []
            for j in range(jobs):
                pid = os.fork()
                if not pid:
                    try:
                        run(cut[j::jobs])
                        os._exit(0)
                    except BaseException as e:
                        print("emu: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)
                        os._exit(1)
                kids.append(pid)
            if any([os.waitpid(pid, 0)[1] for pid in kids]):
                raise Dead("launch %d" % self.n)
            run(cut[:1]) if self.n == self.a.flip else None
        if self.n == self.a.flip and self.mem.wrote is not None:
            at = self.mem.wrote
            self.mem.write(at, bytes([self.mem.read(at, 1)[0] ^ 1]))
        for at, value, whole in releases:
            self.release(at, value, whole)
        return after


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-v4", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--silent", type=int)
    ap.add_argument("--flip", type=int)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--ctas", type=int, help="of a wide grid, only so many columns (a file with a real vocabulary)")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    fd = os.memfd_create("card")
    os.ftruncate(fd, SIZE)
    r, w = os.pipe()
    r2, w2 = os.pipe()

    def child():
        ctypes.CDLL(None).prctl(1, 9)                           # ends with this program
        for x in (fd, w, r2):
            os.set_inheritable(x, True)
        hold = [os.dup2(x, y + 100) for x, y in ((fd, 100), (w, 101), (r2, 102))]
        for x, y in zip(hold, (100, 101, 102)):
            os.dup2(x, y)
    p = subprocess.Popen(a.command, preexec_fn=child, close_fds=False)
    os.close(w)
    os.close(r2)
    gpu = Gpu(Card(fd), a)
    dead = False
    with os.fdopen(r, "rb") as f:
        while True:
            m = f.read(32)
            if len(m) < 32:
                break
            what, x, y, _ = struct.unpack("<4Q", m)
            try:
                if what == ord("A"):
                    gpu.mem.allocated(x, y)
                elif not dead:
                    gpu.submit(x, y)
            except (Dead, xemu.Hazard, MemoryError, RuntimeError, NotImplementedError) as e:
                print("emu: %s: %s: no answer any more" % (type(e).__name__, e), file=sys.stderr, flush=True)
                dead = True
            try:
                os.write(w2, b"x")
            except BrokenPipeError:
                break
    rc = p.wait()
    print("emu: %d launches" % gpu.n, file=sys.stderr)
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main())
